from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score


class EarlyStopping:
    def __init__(self, patience: int = 5, mode: str = 'max'):
        self.patience = patience
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
        improved = False
        if self.best_score is None:
            improved = True
        elif self.mode == 'max' and score > self.best_score:
            improved = True
        elif self.mode == 'min' and score < self.best_score:
            improved = True

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return improved


def compute_basic_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro')),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted')),
    }


class ModelEMA:
    """Exponential Moving Average of model weights for better generalisation."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        import copy
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for ema_p, model_p in zip(self.shadow.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def state_dict(self):
        return self.shadow.state_dict()

    def apply_shadow(self, model: torch.nn.Module) -> None:
        """Copy EMA weights into *model*, saving the originals for later restore."""
        self._backup = {n: p.data.clone() for n, p in model.named_parameters()}
        for name, param in model.named_parameters():
            ema_param = dict(self.shadow.named_parameters())[name]
            param.data.copy_(ema_param.data)

    def restore(self, model: torch.nn.Module) -> None:
        """Restore original model weights saved by apply_shadow."""
        for name, param in model.named_parameters():
            param.data.copy_(self._backup[name])
        del self._backup


def save_checkpoint(path: str | Path, model, optimizer, epoch: int, metrics: dict, extra: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'metrics': metrics,
        **extra,
    }, path)


def save_json(path: str | Path, data: dict) -> None:
    Path(path).write_text(json.dumps(data, indent=2), encoding='utf-8')


def checkpoint_soup(checkpoint_paths: list[str | Path], device: str = 'cpu') -> dict[str, torch.Tensor]:
    """Average model weights from multiple checkpoints (model soup)."""
    states = [torch.load(str(p), map_location=device, weights_only=False) for p in checkpoint_paths]
    avg_state = {}
    for key in states[0]['model_state_dict']:
        avg_state[key] = torch.stack([s['model_state_dict'][key].float() for s in states]).mean(dim=0)
    return avg_state
