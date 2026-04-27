from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json


@dataclass
class FeatureConfig:
    sample_rate: int = 32000
    n_mels: int = 128
    n_fft: int = 2048
    hop_length: int = 512
    fmin: int = 150
    fmax: int | None = None
    prop_decrease: float = 0.75
    apply_soft_isolation: bool = True
    soft_alpha: float = 0.3
    soft_smooth_width: int = 5
    adaptive_percentile_lo: float = 88.0
    adaptive_percentile_hi: float = 95.0
    clip_duration_sec: float = 3.0
    focus_on_active_region: bool = True
    focus_hop_length_sec: float = 0.25
    top_db: float = 80.0
    eps: float = 1e-9

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding='utf-8')

    @classmethod
    def load_json(cls, path: str | Path) -> 'FeatureConfig':
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return cls(**data)


@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 32
    num_workers: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    max_epochs: int = 30
    patience: int = 8
    label_smoothing: float = 0.05
    image_size: tuple[int, int] = (128, 313)
