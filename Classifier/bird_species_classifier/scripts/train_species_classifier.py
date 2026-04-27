from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'src'))

from bird_species_classifier.config import FeatureConfig
from bird_species_classifier.data import (
    SpeciesDataset,
    build_label_map,
    clean_supervised_dataset,
    create_or_validate_splits,
    infer_label_column,
    save_label_map,
    set_seed,
)
from bird_species_classifier.model import SpectrogramResNet, BirdSEDModel
from bird_species_classifier.train_utils import EarlyStopping, ModelEMA, compute_basic_metrics, save_checkpoint, save_json, checkpoint_soup


# ---------------------------------------------------------------------------
# Focal Loss — down-weights easy examples (BirdCLEF 2023 1st / 2024 4th)
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification (single-label).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.0,
                 weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.weight = weight  # per-class weight tensor

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[-1]
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        if self.label_smoothing > 0:
            smooth = self.label_smoothing / num_classes
            one_hot = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
            one_hot = one_hot * (1.0 - self.label_smoothing) + smooth
        else:
            one_hot = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)

        focal_weight = (1.0 - probs) ** self.gamma
        loss = -one_hot * focal_weight * log_probs

        if self.weight is not None:
            w = self.weight.to(logits.device)
            loss = loss * w.unsqueeze(0)

        return loss.sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# CutMix — paste random rectangular region from another sample
# ---------------------------------------------------------------------------

def apply_cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float):
    """CutMix augmentation for spectrograms.

    Returns mixed_x, y_a, y_b, lam (effective label ratio).
    """
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    indices = torch.randperm(x.size(0), device=x.device)
    _, _, H, W = x.shape
    # Sample cut region
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)
    cy = np.random.randint(0, H)
    cx = np.random.randint(0, W)
    y1 = max(0, cy - cut_h // 2)
    y2 = min(H, cy + cut_h // 2)
    x1 = max(0, cx - cut_w // 2)
    x2 = min(W, cx + cut_w // 2)
    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[indices, :, y1:y2, x1:x2]
    # Adjust lambda to actual area ratio
    lam = 1.0 - (y2 - y1) * (x2 - x1) / (H * W)
    return mixed_x, y, y[indices], lam


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--audio-base', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--backbone', default='resnet34')
    p.add_argument('--no-balanced-sampler', dest='balanced_sampler', action='store_false')
    p.add_argument('--balanced-sampler', dest='balanced_sampler', action='store_true')
    p.add_argument('--rare-class-threshold', type=int, default=20)
    p.add_argument('--rare-class-boost', type=float, default=3.5)
    p.add_argument('--mixup-alpha', type=float, default=0.10)
    p.add_argument('--mixup-prob', type=float, default=0.40)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--warmup-epochs', type=int, default=0, help='Linear LR warmup epochs')
    p.add_argument('--grad-clip', type=float, default=0.0, help='Max gradient norm (0=disabled)')
    p.add_argument('--no-cache-features', action='store_true')
    p.add_argument('--feature-cache-dir', type=str, default=None, help='Override feature cache directory (default: output_dir/feature_cache)')
    p.add_argument('--preload', action='store_true', help='Preload all cached features into RAM (use with --num-workers 0)')
    p.add_argument('--train-subsample', type=float, default=1.0, help='Fraction of train data per epoch (0<x<=1, reduces epoch time)')
    p.add_argument('--freeze-epochs', type=int, default=0, help='Freeze backbone for first N epochs (head-only warmup, much faster)')
    p.add_argument('--label-smoothing', type=float, default=0.1, help='Label smoothing for cross-entropy loss')
    p.add_argument('--ema-decay', type=float, default=0.0, help='EMA decay rate (0=disabled, typical 0.998)')
    p.add_argument('--sed', action='store_true', help='Use SED (Sound Event Detection) model head')
    p.add_argument('--drop-path-rate', type=float, default=0.0, help='Stochastic depth drop path rate (SED/timm only)')
    p.add_argument('--soup-k', type=int, default=0, help='Checkpoint soup: average top-K checkpoints (0=disabled)')
    p.add_argument('--loss-fn', choices=['ce', 'focal'], default='ce', help='Loss function: ce (CrossEntropy) or focal (FocalLoss)')
    p.add_argument('--focal-gamma', type=float, default=2.0, help='Focal loss gamma (focusing parameter)')
    p.add_argument('--sampling-power', type=float, default=0.0, help='Power-law class sampling exponent (e.g. -0.5). 0=use threshold-based boosting')
    p.add_argument('--cutmix-alpha', type=float, default=0.0, help='CutMix Beta distribution alpha (0=disabled)')
    p.add_argument('--cutmix-prob', type=float, default=0.0, help='Probability of applying CutMix per batch')
    p.add_argument('--random-crop-prob', type=float, default=0.0, help='Probability of random crop instead of active-region crop during training')
    p.add_argument('--compile', action='store_true', help='Use torch.compile for faster training')
    p.add_argument('--amp', dest='amp', action='store_true')
    p.add_argument('--no-amp', dest='amp', action='store_false')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.set_defaults(amp=torch.cuda.is_available())
    p.set_defaults(balanced_sampler=True)
    return p.parse_args()


def apply_mixup(x: torch.Tensor, y: torch.Tensor, alpha: float):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    indices = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[indices]
    return mixed_x, y, y[indices], lam


def _make_autocast(device: torch.device, use_amp: bool):
    if use_amp and device.type == 'cuda':
        return torch.amp.autocast('cuda')
    if use_amp and device.type == 'cpu':
        return torch.amp.autocast('cpu', dtype=torch.bfloat16)
    return nullcontext()


def run_epoch(model, loader, criterion, optimizer, device, train=True, use_amp: bool = False, scaler=None,
              mixup_alpha: float = 0.0, mixup_prob: float = 0.0, grad_clip: float = 0.0, ema: ModelEMA | None = None,
              cutmix_alpha: float = 0.0, cutmix_prob: float = 0.0):
    model.train(train)
    all_true, all_pred = [], []
    losses = []
    for x, y, _meta in tqdm(loader, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with _make_autocast(device, use_amp):
                # Decide augmentation: CutMix, Mixup, or none
                do_cutmix = train and cutmix_alpha > 0 and np.random.rand() < cutmix_prob
                do_mixup = (not do_cutmix) and train and mixup_alpha > 0 and np.random.rand() < mixup_prob
                is_mixup = do_cutmix or do_mixup
                if do_cutmix:
                    mixed_x, y_a, y_b, lam = apply_cutmix(x, y, cutmix_alpha)
                    output = model(mixed_x)
                elif do_mixup:
                    mixed_x, y_a, y_b, lam = apply_mixup(x, y, mixup_alpha)
                    output = model(mixed_x)
                else:
                    output = model(x)
                    y_a, y_b, lam = y, y, 1.0
                # Handle both SED (dict) and standard (tensor) outputs
                if isinstance(output, dict):
                    logits = output['clipwise_logit']
                    frame_logit = output['framewise_logit'].max(dim=-1)[0]
                    if is_mixup:
                        clip_loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
                        frame_loss = lam * criterion(frame_logit, y_a) + (1 - lam) * criterion(frame_logit, y_b)
                    else:
                        clip_loss = criterion(logits, y)
                        frame_loss = criterion(frame_logit, y)
                    loss = 0.5 * clip_loss + 0.5 * frame_loss
                else:
                    logits = output
                    if is_mixup:
                        loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
                    else:
                        loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                if ema is not None:
                    ema.update(model)
        losses.append(float(loss.item()))
        preds = torch.argmax(logits.detach(), dim=1)
        all_true.extend(y.detach().cpu().numpy().tolist())
        all_pred.extend(preds.detach().cpu().numpy().tolist())
    metrics = compute_basic_metrics(all_true, all_pred)
    metrics['loss'] = float(np.mean(losses)) if losses else 0.0
    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.set_float32_matmul_precision('medium')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    label_col = infer_label_column(df)
    df, cleaning_summary = clean_supervised_dataset(df, label_col)
    df = create_or_validate_splits(df, label_col=label_col, seed=args.seed)

    label_map = build_label_map(df[label_col].astype(str))
    df['label_id'] = df[label_col].astype(str).map(label_map)
    df.to_csv(output_dir / 'dataset_with_splits.csv', index=False)
    save_label_map(label_map, output_dir / 'label_map.json')

    feature_cfg = FeatureConfig()
    feature_cfg.save_json(output_dir / 'feature_config.json')
    save_json(output_dir / 'data_summary.json', {
        'label_column': label_col,
        'cleaning_summary': cleaning_summary,
        'num_classes': len(label_map),
        'split_counts': df['split'].value_counts().to_dict(),
    })

    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'val'].reset_index(drop=True)

    feature_cache_dir = Path(args.feature_cache_dir) if args.feature_cache_dir else (output_dir / 'feature_cache' if not args.no_cache_features else None)
    preload = args.preload
    if preload:
        # On Windows, workers use spawn and would copy preloaded data; force single-process
        args.num_workers = 0
        print('Preload mode: setting num_workers=0 to avoid memory duplication.')
    train_ds = SpeciesDataset(train_df, args.audio_base, label_col, label_map, feature_cfg, train=True, feature_cache_dir=feature_cache_dir, preload=preload, random_crop_prob=args.random_crop_prob)
    val_ds = SpeciesDataset(val_df, args.audio_base, label_col, label_map, feature_cfg, train=False, feature_cache_dir=feature_cache_dir, preload=preload)

    sampler = None
    if args.balanced_sampler:
        class_counts = train_df['label_id'].value_counts().sort_index()
        total_count = int(class_counts.sum())
        if args.sampling_power != 0:
            # Power-law sampling (BirdCLEF 2023 1st: "SUPER IMPORTANT")
            class_weight_map = {cid: (cnt / total_count) ** args.sampling_power
                                for cid, cnt in class_counts.items()}
            print(f'Power-law sampling with exponent={args.sampling_power}')
        else:
            # Threshold-based rare-class boosting (legacy)
            class_weight_map = {}
            for cid, cnt in class_counts.items():
                w = 1.0 / cnt
                if cnt <= args.rare_class_threshold:
                    w *= args.rare_class_boost
                class_weight_map[cid] = w
        sample_weights = np.asarray([class_weight_map[lid] for lid in train_df['label_id']],
                                    dtype=np.float32)
        num_train_samples = len(sample_weights)
        if 0 < args.train_subsample < 1.0:
            num_train_samples = max(args.batch_size, int(num_train_samples * args.train_subsample))
            print(f'Subsampling: {num_train_samples}/{len(sample_weights)} samples per epoch ({args.train_subsample:.0%})')
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=num_train_samples,
            replacement=True,
        )

    loader_kwargs = {
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'pin_memory': args.device.startswith('cuda'),
    }
    if args.num_workers > 0:
        loader_kwargs['persistent_workers'] = True
        loader_kwargs['prefetch_factor'] = 4

    train_loader = DataLoader(train_ds, shuffle=(sampler is None), sampler=sampler, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    device = torch.device(args.device)
    model_type = 'sed' if args.sed else 'standard'
    if args.sed:
        model = BirdSEDModel(
            num_classes=len(label_map), pretrained=True,
            backbone_name=args.backbone, drop_path_rate=args.drop_path_rate,
        ).to(device)
        print(f'Using SED model with backbone={args.backbone}, drop_path_rate={args.drop_path_rate}')
    else:
        model = SpectrogramResNet(num_classes=len(label_map), pretrained=True, backbone_name=args.backbone).to(device)
    if args.compile and hasattr(torch, 'compile'):
        print('Compiling model with torch.compile ...')
        model = torch.compile(model)

    # Exponential Moving Average of model weights
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None:
        print(f'EMA enabled with decay={args.ema_decay}')

    # --- Loss function selection ---
    loss_class_weights = None
    if not args.balanced_sampler:
        class_counts_loss = train_df['label_id'].value_counts().sort_index()
        weights_arr = len(train_df) / (len(class_counts_loss) * class_counts_loss.values)
        loss_class_weights = torch.tensor(weights_arr, dtype=torch.float32, device=device)

    if args.loss_fn == 'focal':
        criterion = FocalLoss(
            gamma=args.focal_gamma,
            label_smoothing=args.label_smoothing,
            weight=loss_class_weights,
        )
        print(f'Using Focal Loss (gamma={args.focal_gamma}, smoothing={args.label_smoothing})')
    else:
        criterion = nn.CrossEntropyLoss(
            weight=loss_class_weights,
            label_smoothing=args.label_smoothing,
        )
    # Differential LR: head gets 10x backbone LR for faster convergence
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        is_backbone = name.startswith('backbone.')
        if is_backbone:
            backbone_params.append(param)
        else:
            head_params.append(param)
    optimizer = AdamW([
        {'params': backbone_params, 'lr': args.lr},
        {'params': head_params, 'lr': args.lr * 10},
    ], weight_decay=1e-4)
    if args.warmup_epochs > 0:
        warmup_sched = LinearLR(optimizer, start_factor=0.01, total_iters=args.warmup_epochs)
        cosine_sched = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup_epochs))
        scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[args.warmup_epochs])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    stopper = EarlyStopping(patience=args.patience, mode='max')
    use_amp = bool(args.amp and device.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # --- Freeze/unfreeze helpers for --freeze-epochs ---
    def _set_backbone_frozen(frozen: bool) -> None:
        for name, param in model.named_parameters():
            # For SpectrogramResNet the classifier head lives at backbone.fc.*
            if name.startswith('backbone.') and not name.startswith('backbone.fc.'):
                param.requires_grad = not frozen

    history = []
    best_path = output_dir / 'checkpoints' / 'best.pt'
    soup_dir = output_dir / 'checkpoints' / 'soup_candidates'
    if args.soup_k > 0:
        soup_dir.mkdir(parents=True, exist_ok=True)
    soup_paths: list[tuple[float, Path]] = []  # (score, path) sorted by score

    for epoch in range(1, args.epochs + 1):
        # Backbone freeze / unfreeze transition
        if args.freeze_epochs > 0:
            if epoch <= args.freeze_epochs:
                if epoch == 1:
                    _set_backbone_frozen(True)
                    print(f'Backbone FROZEN for epochs 1-{args.freeze_epochs} (head-only warmup)')
            elif epoch == args.freeze_epochs + 1:
                _set_backbone_frozen(False)
                print(f'Backbone UNFROZEN from epoch {epoch} onward (full fine-tuning)')

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train=True,
            use_amp=use_amp,
            scaler=scaler,
            mixup_alpha=args.mixup_alpha,
            mixup_prob=args.mixup_prob,
            grad_clip=args.grad_clip,
            ema=ema,
            cutmix_alpha=args.cutmix_alpha,
            cutmix_prob=args.cutmix_prob,
        )
        # Validate with EMA weights if available
        eval_model = model
        if ema is not None:
            ema.apply_shadow(model)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, train=False, use_amp=use_amp)
        if ema is not None:
            ema.restore(model)
        scheduler.step()
        row = {'epoch': epoch, 'train': train_metrics, 'val': val_metrics}
        history.append(row)
        print(json.dumps(row, indent=2))
        improved = stopper.step(val_metrics['macro_f1'])
        if improved:
            # Save EMA weights as model_state_dict when available (they generalise better)
            save_model = ema.shadow if ema is not None else model
            extra = {
                'label_map': label_map,
                'feature_config': feature_cfg.to_dict(),
                'label_column': label_col,
                'backbone_name': args.backbone,
                'model_type': model_type,
            }
            save_checkpoint(best_path, save_model, optimizer, epoch, val_metrics, extra)
            # Save soup candidate
            if args.soup_k > 0:
                soup_path = soup_dir / f'epoch_{epoch}.pt'
                save_checkpoint(soup_path, save_model, optimizer, epoch, val_metrics, extra)
                soup_paths.append((val_metrics['macro_f1'], soup_path))
                soup_paths.sort(key=lambda t: t[0], reverse=True)
                # Keep only top-K candidates
                while len(soup_paths) > args.soup_k:
                    _, old_path = soup_paths.pop()
                    old_path.unlink(missing_ok=True)
        if stopper.should_stop:
            print(f'Early stopping triggered at epoch {epoch}.')
            break

    save_json(output_dir / 'history.json', {'history': history})

    # --- Checkpoint soup: average top-K checkpoints ---
    if args.soup_k > 0 and len(soup_paths) >= 2:
        soup_ckpt_paths = [p for _, p in soup_paths]
        print(f'Building checkpoint soup from {len(soup_ckpt_paths)} candidates ...')
        soup_state = checkpoint_soup(soup_ckpt_paths, device=str(device))
        # Load best checkpoint as base, replace model weights with soup
        base_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        base_ckpt['model_state_dict'] = soup_state
        soup_path = output_dir / 'checkpoints' / 'best_soup.pt'
        torch.save(base_ckpt, soup_path)
        print(f'Checkpoint soup saved: {soup_path}')

    print(f'Best checkpoint: {best_path}')


if __name__ == '__main__':
    main()
