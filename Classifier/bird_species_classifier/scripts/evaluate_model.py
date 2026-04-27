from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import Dataset
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'src'))

from bird_species_classifier.config import FeatureConfig
from bird_species_classifier.data import clean_supervised_dataset, create_or_validate_splits, infer_label_column, set_seed
from bird_species_classifier.ensemble import checkpoint_weights, load_ensemble, weighted_average_logits
from bird_species_classifier.features import AudioFeatureExtractor
from bird_species_classifier.train_utils import compute_basic_metrics, save_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--audio-base', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--ensemble-checkpoints', nargs='*', default=[])
    p.add_argument('--ensemble-weight-metric', default='macro_f1')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--num-views', type=int, default=3)
    p.add_argument('--max-samples', type=int, default=None)
    p.add_argument('--feature-cache-dir', default=None, help='Directory for cached mel features (speeds up repeated evaluations)')
    p.add_argument('--temp-mean-power', type=float, default=1.0, help='Temperature mean power for multi-view aggregation (1=arithmetic, 2=BirdCLEF trick)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


class MultiViewEvalDataset(Dataset):
    def __init__(self, df: pd.DataFrame, audio_base: str | Path, label_col: str, label_map: dict[str, int],
                 feature_cfg: FeatureConfig, num_views: int, feature_cache_dir: str | Path | None = None):
        self.df = df.reset_index(drop=True)
        self.audio_base = Path(audio_base)
        self.label_col = label_col
        self.label_map = label_map
        self.extractor = AudioFeatureExtractor(feature_cfg)
        self.num_views = max(1, num_views)
        self.feature_cache_dir = Path(feature_cache_dir) if feature_cache_dir is not None else None
        self._cache_key = hashlib.sha1(json.dumps(feature_cfg.to_dict(), sort_keys=True).encode('utf-8')).hexdigest()[:12]
        if self.feature_cache_dir is not None:
            self.feature_cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.df)

    def _cache_path_for(self, filename: str, view_idx: int) -> Path:
        safe_name = Path(filename).stem
        return self.feature_cache_dir / f'{safe_name}_v{view_idx}_{self._cache_key}.npy'

    def _train_cache_path_for(self, filename: str) -> Path:
        """Fallback: training cache uses {stem}_{hash}.npy (no view index)."""
        safe_name = Path(filename).stem
        return self.feature_cache_dir / f'{safe_name}_{self._cache_key}.npy'

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        audio_path = self.audio_base / row['filename']

        if self.feature_cache_dir is not None:
            # Try loading all views from cache
            cached_views = []
            all_cached = True
            for vi in range(self.num_views):
                cp = self._cache_path_for(audio_path.name, vi)
                if cp.exists():
                    cached_views.append(np.load(cp, allow_pickle=False))
                elif vi == 0:
                    # Fallback: try training cache format (no view index)
                    tcp = self._train_cache_path_for(audio_path.name)
                    if tcp.exists():
                        cached_views.append(np.load(tcp, allow_pickle=False))
                    else:
                        all_cached = False
                        break
                else:
                    all_cached = False
                    break

            if all_cached:
                logmel_views = cached_views
            else:
                logmel_views = self.extractor.extract_views(
                    audio_path,
                    num_views=self.num_views,
                    source_duration_sec=self.extractor.cfg.clip_duration_sec,
                )
                for vi, lm in enumerate(logmel_views):
                    cp = self._cache_path_for(audio_path.name, vi)
                    tmp = cp.with_name(f'{cp.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npy')
                    np.save(tmp, lm)
                    os.replace(tmp, cp)
        else:
            logmel_views = self.extractor.extract_views(
                audio_path,
                num_views=self.num_views,
                source_duration_sec=self.extractor.cfg.clip_duration_sec,
            )
        x_views = []
        for logmel in logmel_views:
            x = torch.from_numpy(logmel).unsqueeze(0)
            x = (x - x.mean()) / (x.std() + 1e-6)
            x_views.append(x)
        x = torch.stack(x_views, dim=0)
        y = self.label_map[str(row[self.label_col])]
        meta = {'filename': row['filename'], 'label': str(row[self.label_col])}
        return x, y, meta


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    checkpoint_paths = [args.checkpoint, *args.ensemble_checkpoints]
    loaded_checkpoints = load_ensemble(checkpoint_paths, args.device)
    label_map = loaded_checkpoints[0].label_map
    label_col = loaded_checkpoints[0].label_column
    feature_cfg = loaded_checkpoints[0].feature_cfg
    inv_label_map = {v: k for k, v in label_map.items()}
    ensemble_weights = checkpoint_weights(
        [{'metrics': loaded.metrics} for loaded in loaded_checkpoints],
        metric_name=args.ensemble_weight_metric,
    )

    eval_df = df[df['split'] == args.split].reset_index(drop=True)
    if args.max_samples is not None:
        eval_df = eval_df.head(args.max_samples).reset_index(drop=True)
    ds = MultiViewEvalDataset(eval_df, args.audio_base, label_col, label_map, feature_cfg,
                               num_views=args.num_views, feature_cache_dir=args.feature_cache_dir)
    loader_kwargs = {
        'batch_size': 8,
        'shuffle': False,
        'num_workers': args.num_workers,
        'pin_memory': args.device.startswith('cuda'),
    }
    if args.num_workers > 0:
        loader_kwargs['persistent_workers'] = True
        loader_kwargs['prefetch_factor'] = 4
    loader = DataLoader(ds, **loader_kwargs)

    all_true, all_pred, all_meta = [], [], []
    for x, y, meta in tqdm(loader, leave=False):
        batch_size, num_views, channels, freq_bins, time_steps = x.shape
        x = x.view(batch_size * num_views, channels, freq_bins, time_steps).to(args.device)
        with torch.no_grad():
            model_logits = []
            for loaded in loaded_checkpoints:
                output = loaded.model(x)
                if isinstance(output, dict):
                    raw_logits = output['clipwise_logit']
                else:
                    raw_logits = output
                per_view = raw_logits.view(batch_size, num_views, -1)
                # Temperature mean: (pred^p).mean()^(1/p)  — BirdCLEF 2023 1st place trick
                p = args.temp_mean_power
                if p != 1.0 and num_views > 1:
                    probs = torch.softmax(per_view, dim=-1)
                    agg_probs = (probs ** p).mean(dim=1) ** (1.0 / p)
                    logits = torch.log(agg_probs.clamp(1e-7))
                else:
                    logits = per_view.mean(dim=1)
                model_logits.append(logits)
            if len(model_logits) == 1:
                logits = model_logits[0]
            else:
                logits = weighted_average_logits(model_logits, ensemble_weights)
            preds = torch.argmax(logits, dim=1).cpu().numpy().tolist()
        all_true.extend(y.numpy().tolist())
        all_pred.extend(preds)
        all_meta.extend(meta['filename'])

    metrics = compute_basic_metrics(all_true, all_pred)
    labels = list(range(len(inv_label_map)))
    report = classification_report(
        all_true,
        all_pred,
        labels=labels,
        target_names=[inv_label_map[i] for i in labels],
        output_dict=True,
        zero_division=0,
    )
    save_json(output_dir / 'metrics.json', metrics)
    save_json(output_dir / 'classification_report.json', report)

    cm = confusion_matrix(all_true, all_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, cmap='Blues')
    plt.title(f'Confusion matrix ({args.split})')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=150)
    plt.close()

    sample_rows = []
    for idx in range(min(10, len(all_true))):
        sample_rows.append({
            'filename': all_meta[idx],
            'true_label': inv_label_map[all_true[idx]],
            'pred_label': inv_label_map[all_pred[idx]],
        })
    pd.DataFrame(sample_rows).to_csv(output_dir / 'sanity_predictions.csv', index=False)
    print(metrics)


if __name__ == '__main__':
    main()
