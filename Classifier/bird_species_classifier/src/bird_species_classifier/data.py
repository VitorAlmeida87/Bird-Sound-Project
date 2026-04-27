from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset

from .config import FeatureConfig
from .features import AudioFeatureExtractor


CANDIDATE_LABEL_COLUMNS = [
    'primary_label',
    'label',
    'species',
    'species_label',
    'target',
    'class_name',
    'common_name',
    'scientific_name',
]
CANDIDATE_SPLIT_COLUMNS = ['split', 'fold', 'set']


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_label_column(df: pd.DataFrame) -> str:
    for col in CANDIDATE_LABEL_COLUMNS:
        if col in df.columns:
            return col
    raise ValueError(f'No supported label column found. Candidates: {CANDIDATE_LABEL_COLUMNS}')


def find_split_column(df: pd.DataFrame) -> str | None:
    for col in CANDIDATE_SPLIT_COLUMNS:
        if col in df.columns:
            return col
    return None


def clean_supervised_dataset(df: pd.DataFrame, label_col: str) -> tuple[pd.DataFrame, dict]:
    summary = {
        'initial_rows': int(len(df)),
        'dropped_missing_filename': 0,
        'dropped_missing_label': 0,
        'dropped_duplicate_filename': 0,
    }
    out = df.copy()
    mask_filename = out['filename'].isna() | (out['filename'].astype(str).str.strip() == '')
    summary['dropped_missing_filename'] = int(mask_filename.sum())
    out = out.loc[~mask_filename].copy()

    mask_label = out[label_col].isna() | (out[label_col].astype(str).str.strip() == '')
    summary['dropped_missing_label'] = int(mask_label.sum())
    out = out.loc[~mask_label].copy()

    dupes = out.duplicated(subset=['filename'], keep='first')
    summary['dropped_duplicate_filename'] = int(dupes.sum())
    out = out.loc[~dupes].copy().reset_index(drop=True)
    summary['final_rows'] = int(len(out))
    return out, summary


def build_label_map(labels: Iterable[str]) -> dict[str, int]:
    unique_labels = sorted(pd.Series(list(labels)).astype(str).unique().tolist())
    return {label: idx for idx, label in enumerate(unique_labels)}


def create_or_validate_splits(df: pd.DataFrame, label_col: str, seed: int = 42,
                              valid_size: float = 0.15, test_size: float = 0.15) -> pd.DataFrame:
    split_col = find_split_column(df)
    out = df.copy()
    group_series = infer_group_series(out)
    out['_group_id'] = group_series.astype(str)
    if split_col is not None:
        out['split'] = out[split_col].astype(str).str.lower()
        valid_values = {'train', 'valid', 'val', 'validation', 'test'}
        if not set(out['split'].unique()).issubset(valid_values):
            raise ValueError(f'Unsupported split values in {split_col}: {sorted(out[split_col].unique().tolist())}')
        out['split'] = out['split'].replace({'valid': 'val', 'validation': 'val'})
        group_split_counts = out.groupby('_group_id')['split'].nunique()
        if not (group_split_counts > 1).any():
            return out.drop(columns=['_group_id'])
        print('Warning: detected source leakage across splits; rebuilding group-aware train/val/test splits.')

    group_labels = _group_majority_label(out, label_col, out['_group_id'])
    group_ids = group_labels.index.to_numpy()
    group_y = group_labels.to_numpy()

    out['split'] = 'train'
    if len(group_ids) == 0:
        return out.drop(columns=['_group_id'])

    counts = pd.Series(group_y).value_counts()
    rare_labels = counts[counts < 2].index.tolist()
    rare_mask = pd.Series(group_y).isin(rare_labels)
    if rare_mask.any():
        rare_summary = {label: int(counts[label]) for label in rare_labels}
        print(
            'Warning: keeping rare labels with fewer than 2 source groups in train only. '
            f'Counts: {rare_summary}'
        )

    eligible_group_ids = group_ids[~rare_mask.to_numpy()]
    eligible_group_y = group_y[~rare_mask.to_numpy()]

    if len(eligible_group_ids) == 0:
        return out.drop(columns=['_group_id'])

    eligible_counts = pd.Series(eligible_group_y).value_counts()
    if eligible_counts.min() < 2 or len(eligible_group_ids) < 3:
        return out.drop(columns=['_group_id'])

    test_split = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_val_rel_idx, test_rel_idx = next(test_split.split(eligible_group_ids, eligible_group_y))
    remaining_group_ids = eligible_group_ids[train_val_rel_idx]
    remaining_group_y = eligible_group_y[train_val_rel_idx]
    val_frac_of_remaining = valid_size / (1.0 - test_size)

    remaining_counts = pd.Series(remaining_group_y).value_counts()
    if remaining_counts.min() < 2 or len(remaining_group_ids) < 3:
        test_groups = set(eligible_group_ids[test_rel_idx].tolist())
        out.loc[out['_group_id'].isin(test_groups), 'split'] = 'test'
        return out.drop(columns=['_group_id'])

    val_split = StratifiedShuffleSplit(n_splits=1, test_size=val_frac_of_remaining, random_state=seed)
    train_rel_idx, val_rel_idx = next(val_split.split(remaining_group_ids, remaining_group_y))
    train_groups = set(remaining_group_ids[train_rel_idx].tolist())
    val_groups = set(remaining_group_ids[val_rel_idx].tolist())
    test_groups = set(eligible_group_ids[test_rel_idx].tolist())

    out.loc[out['_group_id'].isin(group_ids[rare_mask.to_numpy()].tolist()), 'split'] = 'train'
    out.loc[out['_group_id'].isin(train_groups), 'split'] = 'train'
    out.loc[out['_group_id'].isin(val_groups), 'split'] = 'val'
    out.loc[out['_group_id'].isin(test_groups), 'split'] = 'test'
    return out.drop(columns=['_group_id'])


def save_label_map(label_map: dict[str, int], path: str | Path) -> None:
    Path(path).write_text(json.dumps(label_map, indent=2), encoding='utf-8')


def infer_group_series(df: pd.DataFrame) -> pd.Series:
    if 'url' in df.columns:
        source_ids = df['url'].astype(str).str.extract(r'/sounds/(\d+)', expand=False)
        if source_ids.notna().any():
            fallback = df['filename'].astype(str) if 'filename' in df.columns else pd.Series(index=df.index, dtype=str)
            return source_ids.fillna(fallback)
    if 'filename' in df.columns:
        return df['filename'].astype(str).str.replace(r'\.[^.]+$', '', regex=True)
    return pd.Series(np.arange(len(df)), index=df.index, dtype=str)


def _group_majority_label(df: pd.DataFrame, label_col: str, group_series: pd.Series) -> pd.Series:
    grouped = df.assign(_group_id=group_series.astype(str)).groupby('_group_id')[label_col]
    return grouped.agg(lambda values: values.astype(str).mode().iat[0])


class SpectrogramAugment:
    def __init__(self, freq_mask_param: int = 24, time_mask_param: int = 48,
                 noise_std: float = 0.02, time_shift_pct: float = 0.25):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.noise_std = noise_std
        self.time_shift_pct = time_shift_pct

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        _, freq_bins, time_steps = x.shape
        # Random circular time-shift (zero cost, improves temporal invariance)
        if self.time_shift_pct > 0 and time_steps > 1:
            max_shift = int(time_steps * self.time_shift_pct)
            shift = np.random.randint(-max_shift, max_shift + 1)
            if shift != 0:
                x = torch.roll(x, shifts=shift, dims=-1)
        if self.freq_mask_param > 0 and freq_bins > 1:
            width = np.random.randint(0, min(self.freq_mask_param, freq_bins) + 1)
            if width > 0:
                start = np.random.randint(0, freq_bins - width + 1)
                x[:, start:start + width, :] = x.mean()
        if self.time_mask_param > 0 and time_steps > 1:
            width = np.random.randint(0, min(self.time_mask_param, time_steps) + 1)
            if width > 0:
                start = np.random.randint(0, time_steps - width + 1)
                x[:, :, start:start + width] = x.mean()
        if self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        return x


class SpeciesDataset(Dataset):
    def __init__(self, df: pd.DataFrame, audio_base: str | Path, label_col: str, label_map: dict[str, int],
                 feature_cfg: FeatureConfig, train: bool = False, feature_cache_dir: str | Path | None = None,
                 preload: bool = False, random_crop_prob: float = 0.0):
        self.df = df.reset_index(drop=True)
        self.audio_base = Path(audio_base)
        self.label_col = label_col
        self.label_map = label_map
        self.extractor = AudioFeatureExtractor(feature_cfg)
        self.train = train
        self.feature_cache_dir = Path(feature_cache_dir) if feature_cache_dir is not None else None
        self._cache_key = hashlib.sha1(json.dumps(feature_cfg.to_dict(), sort_keys=True).encode('utf-8')).hexdigest()[:12]
        if self.feature_cache_dir is not None:
            self.feature_cache_dir.mkdir(parents=True, exist_ok=True)
        self.augment = SpectrogramAugment() if train else None
        self.random_crop_prob = random_crop_prob if train else 0.0
        self._preloaded: list[np.ndarray] | None = None
        if preload:
            self._preload_all()

    def _preload_all(self) -> None:
        from tqdm import tqdm
        split_name = 'train' if self.train else 'val'
        print(f'Preloading {len(self.df)} {split_name} features into RAM ...')
        data = []
        for idx in tqdm(range(len(self.df)), desc=f'Preload {split_name}', leave=False):
            audio_path = self.audio_base / self.df.iloc[idx]['filename']
            data.append(self._load_logmel(audio_path))
        self._preloaded = data
        total_bytes = sum(a.nbytes for a in data)
        print(f'  Preloaded {len(data)} spectrograms ({total_bytes / 1e6:.0f} MB)')

    def _cache_path_for(self, filename: str) -> Path:
        safe_name = Path(filename).stem
        return self.feature_cache_dir / f'{safe_name}_{self._cache_key}.npy'

    def _load_logmel(self, audio_path: Path) -> np.ndarray:
        if self.feature_cache_dir is None:
            return self.extractor.extract(audio_path)['logmel']

        cache_path = self._cache_path_for(audio_path.name)
        if cache_path.exists():
            return np.load(cache_path, allow_pickle=False)

        logmel = self.extractor.extract(audio_path)['logmel']
        tmp_path = cache_path.with_name(f'{cache_path.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npy')
        np.save(tmp_path, logmel)
        os.replace(tmp_path, cache_path)
        return logmel

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        if self._preloaded is not None:
            logmel = self._preloaded[idx]
        else:
            audio_path = self.audio_base / row['filename']
            # Random crop: use random position instead of active-region crop
            if self.random_crop_prob > 0 and np.random.rand() < self.random_crop_prob:
                logmel = self.extractor.extract_random_crop(audio_path)
            else:
                logmel = self._load_logmel(audio_path)
        x = torch.from_numpy(logmel).unsqueeze(0)
        x = (x - x.mean()) / (x.std() + 1e-6)
        if self.augment is not None:
            x = self.augment(x)
        y = self.label_map[str(row[self.label_col])]
        meta = {'filename': row['filename'], 'label': str(row[self.label_col])}
        return x, y, meta
