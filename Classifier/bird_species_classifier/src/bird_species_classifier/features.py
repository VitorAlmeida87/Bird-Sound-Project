from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import librosa
import noisereduce as nr
import numpy as np
import scipy.signal as sps
from scipy.ndimage import median_filter

from .config import FeatureConfig


def preprocess_waveform(y: np.ndarray, sr: int, cfg: FeatureConfig) -> np.ndarray:
    target_num_samples = int(cfg.clip_duration_sec * sr)
    if len(y) < target_num_samples:
        y = pad_or_trim_waveform(y, target_num_samples)

    sos = sps.butter(4, cfg.fmin, btype='highpass', fs=sr, output='sos')
    y_hp = sps.sosfilt(sos, y)
    y_dn = nr.reduce_noise(y=y_hp, sr=sr, stationary=True, prop_decrease=cfg.prop_decrease)
    peak = np.max(np.abs(y_dn)) + cfg.eps
    return (y_dn / peak).astype(np.float32)


def adaptive_percentile(mel_db: np.ndarray, lo: float = 88.0, hi: float = 95.0) -> float:
    finite_values = mel_db[np.isfinite(mel_db)]
    q90 = np.percentile(finite_values, 90)
    q50 = np.percentile(finite_values, 50)
    spread = max(1e-6, q90 - q50)
    raw = 88.0 + 7.0 * np.clip((spread - 8.0) / 20.0, 0.0, 1.0)
    return float(np.clip(raw, lo, hi))


def isolate_top_intensity_soft(mel_db: np.ndarray, cfg: FeatureConfig, percentile: float | None = None):
    finite_values = mel_db[np.isfinite(mel_db)]
    if percentile is None:
        percentile = adaptive_percentile(
            mel_db,
            lo=cfg.adaptive_percentile_lo,
            hi=cfg.adaptive_percentile_hi,
        )
    threshold = np.percentile(finite_values, percentile)
    floor = np.min(finite_values)
    soft_mask = 1.0 / (1.0 + np.exp(-cfg.soft_alpha * (mel_db - threshold)))
    soft_mask = median_filter(soft_mask, size=(1, cfg.soft_smooth_width))
    isolated = mel_db * soft_mask + floor * (1.0 - soft_mask)
    return isolated.astype(np.float32), soft_mask.astype(np.float32), float(threshold), float(percentile)


def pad_or_trim_waveform(y: np.ndarray, target_num_samples: int) -> np.ndarray:
    if len(y) == target_num_samples:
        return y
    if len(y) > target_num_samples:
        return y[:target_num_samples]
    pad_width = target_num_samples - len(y)
    return np.pad(y, (0, pad_width), mode='constant')


def find_most_active_start(y: np.ndarray, target_num_samples: int, hop_num_samples: int) -> int:
    if len(y) <= target_num_samples:
        return 0

    hop_num_samples = max(1, hop_num_samples)
    energy = y.astype(np.float32) ** 2
    cumsum = np.concatenate(([0.0], np.cumsum(energy, dtype=np.float64)))
    window_energy = cumsum[target_num_samples:] - cumsum[:-target_num_samples]
    if len(window_energy) == 0:
        return 0

    if hop_num_samples > 1:
        candidate_starts = np.arange(0, len(window_energy), hop_num_samples, dtype=int)
        return int(candidate_starts[np.argmax(window_energy[candidate_starts])])
    else:
        return int(np.argmax(window_energy))


def crop_waveform_at(y: np.ndarray, start_num_samples: int, target_num_samples: int) -> np.ndarray:
    end_num_samples = start_num_samples + target_num_samples
    return pad_or_trim_waveform(y[start_num_samples:end_num_samples], target_num_samples)


def build_focus_starts(y: np.ndarray, target_num_samples: int, hop_num_samples: int, num_views: int) -> list[int]:
    best_start = find_most_active_start(y, target_num_samples, hop_num_samples)
    if num_views <= 1:
        return [best_start]

    max_start = max(0, len(y) - target_num_samples)
    if max_start == 0:
        return [best_start] * num_views

    offsets = np.linspace(-max_start / 2.0, max_start / 2.0, num_views)
    starts = [int(np.clip(round(best_start + offset), 0, max_start)) for offset in offsets]

    if len(starts) < num_views:
        starts.extend([best_start] * (num_views - len(starts)))

    return starts[:num_views]


class AudioFeatureExtractor:
    def __init__(self, cfg: FeatureConfig):
        self.cfg = cfg

    def load_audio(self, audio_file: str | Path, duration_sec: float | None = None) -> tuple[np.ndarray, int]:
        y, sr = librosa.load(str(audio_file), sr=self.cfg.sample_rate, mono=True)
        y = preprocess_waveform(y, sr, self.cfg)
        duration_sec = self.cfg.clip_duration_sec if duration_sec is None else duration_sec
        target_num_samples = int(duration_sec * sr)
        if self.cfg.focus_on_active_region:
            if duration_sec == self.cfg.clip_duration_sec:
                hop_num_samples = int(self.cfg.focus_hop_length_sec * sr)
                start_num_samples = find_most_active_start(y, target_num_samples, hop_num_samples)
                y = crop_waveform_at(y, start_num_samples, target_num_samples)
        y = pad_or_trim_waveform(y, target_num_samples)
        return y, sr

    def load_audio_views(self, audio_file: str | Path, num_views: int = 3, source_duration_sec: float = 5.0) -> tuple[list[np.ndarray], int]:
        y, sr = self.load_audio(audio_file, duration_sec=source_duration_sec)
        target_num_samples = int(self.cfg.clip_duration_sec * sr)
        hop_num_samples = int(self.cfg.focus_hop_length_sec * sr)
        starts = build_focus_starts(y, target_num_samples, hop_num_samples, num_views)
        views = [crop_waveform_at(y, start_num_samples, target_num_samples) for start_num_samples in starts]
        return views, sr

    def waveform_to_logmel(self, y: np.ndarray, sr: int) -> np.ndarray:
        n_fft_use = min(self.cfg.n_fft, len(y)) if len(y) > 0 else 256
        n_fft_use = max(256, n_fft_use)
        hop_length_use = min(self.cfg.hop_length, max(1, n_fft_use // 4))
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=n_fft_use,
            hop_length=hop_length_use,
            n_mels=self.cfg.n_mels,
            fmin=self.cfg.fmin,
            fmax=self.cfg.fmax,
            power=2.0,
        )
        mel_db = librosa.power_to_db(mel, ref=1.0, top_db=self.cfg.top_db)
        if self.cfg.apply_soft_isolation:
            mel_db, _, _, _ = isolate_top_intensity_soft(mel_db, self.cfg)
        return mel_db.astype(np.float32)

    def extract(self, audio_file: str | Path) -> dict[str, Any]:
        y, sr = self.load_audio(audio_file)
        logmel = self.waveform_to_logmel(y, sr)
        return {
            'waveform': y,
            'sample_rate': sr,
            'logmel': logmel,
            'feature_config': asdict(self.cfg),
        }

    def extract_random_crop(self, audio_file: str | Path) -> np.ndarray:
        """Extract logmel from a random position (not active-region focused)."""
        y, sr = librosa.load(str(audio_file), sr=self.cfg.sample_rate, mono=True)
        y = preprocess_waveform(y, sr, self.cfg)
        target_num_samples = int(self.cfg.clip_duration_sec * sr)
        if len(y) > target_num_samples:
            max_start = len(y) - target_num_samples
            start = np.random.randint(0, max_start + 1)
            y = y[start:start + target_num_samples]
        y = pad_or_trim_waveform(y, target_num_samples)
        return self.waveform_to_logmel(y, sr)

    def extract_views(self, audio_file: str | Path, num_views: int = 3, source_duration_sec: float = 5.0) -> list[np.ndarray]:
        views, sr = self.load_audio_views(audio_file, num_views=num_views, source_duration_sec=source_duration_sec)
        return [self.waveform_to_logmel(view, sr) for view in views]
