from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from bird_species_classifier.config import FeatureConfig
from bird_species_classifier.model import SpectrogramResNet, BirdSEDModel


@dataclass(frozen=True)
class LoadedCheckpoint:
    path: Path
    model: SpectrogramResNet | BirdSEDModel
    label_map: dict[str, int]
    label_column: str
    feature_cfg: FeatureConfig
    backbone_name: str
    metrics: dict


def load_checkpoint(path: str | Path, device: str | torch.device) -> dict:
    return torch.load(Path(path), map_location=device)


def build_model_from_checkpoint(ckpt: dict, device: str | torch.device) -> SpectrogramResNet | BirdSEDModel:
    label_map = ckpt['label_map']
    backbone_name = ckpt.get('backbone_name', 'resnet18')
    model_type = ckpt.get('model_type', 'standard')
    if model_type == 'sed':
        model = BirdSEDModel(num_classes=len(label_map), pretrained=False, backbone_name=backbone_name)
    else:
        model = SpectrogramResNet(num_classes=len(label_map), pretrained=False, backbone_name=backbone_name)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()
    return model


def _checkpoint_signature(ckpt: dict) -> tuple[dict[str, int], str, dict, str]:
    return (
        ckpt['label_map'],
        ckpt['label_column'],
        ckpt['feature_config'],
        ckpt.get('backbone_name', 'resnet18'),
    )


def validate_ensemble_compatibility(checkpoints: list[dict]) -> None:
    if not checkpoints:
        raise ValueError('At least one checkpoint is required for ensemble loading.')

    ref_label_map, ref_label_column, ref_feature_cfg, _ = _checkpoint_signature(checkpoints[0])
    for ckpt in checkpoints[1:]:
        label_map, label_column, feature_cfg, _ = _checkpoint_signature(ckpt)
        if label_map != ref_label_map:
            raise ValueError('All ensemble checkpoints must use the same label_map.')
        if label_column != ref_label_column:
            raise ValueError('All ensemble checkpoints must use the same label_column.')
        if feature_cfg != ref_feature_cfg:
            raise ValueError('All ensemble checkpoints must use the same feature_config.')


def load_ensemble(checkpoint_paths: list[str | Path], device: str | torch.device) -> list[LoadedCheckpoint]:
    loaded = []
    raw_checkpoints = []
    for path in checkpoint_paths:
        ckpt = load_checkpoint(path, device)
        raw_checkpoints.append(ckpt)
    validate_ensemble_compatibility(raw_checkpoints)

    for path, ckpt in zip(checkpoint_paths, raw_checkpoints):
        loaded.append(LoadedCheckpoint(
            path=Path(path),
            model=build_model_from_checkpoint(ckpt, device),
            label_map=ckpt['label_map'],
            label_column=ckpt['label_column'],
            feature_cfg=FeatureConfig(**ckpt['feature_config']),
            backbone_name=ckpt.get('backbone_name', 'resnet18'),
            metrics=ckpt.get('metrics', {}),
        ))
    return loaded


def average_logits(logit_tensors: list[torch.Tensor]) -> torch.Tensor:
    if not logit_tensors:
        raise ValueError('At least one tensor is required to average logits.')
    stacked = torch.stack(logit_tensors, dim=0)
    return stacked.mean(dim=0)


def weighted_average_logits(logit_tensors: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
    if not logit_tensors:
        raise ValueError('At least one tensor is required to average logits.')
    if len(logit_tensors) != len(weights):
        raise ValueError('logit_tensors and weights must have the same length.')
    weight_tensor = torch.tensor(weights, dtype=logit_tensors[0].dtype, device=logit_tensors[0].device)
    if torch.sum(weight_tensor) <= 0:
        raise ValueError('Ensemble weights must sum to a positive value.')
    normalized_weights = weight_tensor / torch.sum(weight_tensor)
    stacked = torch.stack(logit_tensors, dim=0)
    return torch.sum(stacked * normalized_weights.view(-1, *([1] * (stacked.ndim - 1))), dim=0)


def checkpoint_weight(ckpt: dict, metric_name: str = 'macro_f1') -> float:
    metrics = ckpt.get('metrics') or {}
    score = metrics.get(metric_name)
    if score is None:
        score = metrics.get('accuracy', 1.0)
    return float(score)


def checkpoint_weights(checkpoints: list[dict], metric_name: str = 'macro_f1') -> list[float]:
    weights = [checkpoint_weight(ckpt, metric_name=metric_name) for ckpt in checkpoints]
    if not any(weight > 0 for weight in weights):
        return [1.0 for _ in weights]
    return weights