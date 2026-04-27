from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'src'))

from bird_species_classifier.config import FeatureConfig
from bird_species_classifier.data import (
    SpeciesDataset,
    build_label_map,
    clean_supervised_dataset,
    create_or_validate_splits,
    infer_label_column,
    set_seed,
)
from bird_species_classifier.model import SpectrogramResNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--audio-base', required=True)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    df = pd.read_csv(args.csv)
    label_col = infer_label_column(df)
    df, cleaning_summary = clean_supervised_dataset(df, label_col)
    df = create_or_validate_splits(df, label_col=label_col, seed=args.seed)
    label_map = build_label_map(df[label_col].astype(str))

    tiny_df = (
        df.groupby(label_col, group_keys=False)
        .head(2)
        .reset_index(drop=True)
        .head(8)
    )
    ds = SpeciesDataset(tiny_df, args.audio_base, label_col, label_map, FeatureConfig(), train=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    x, y, meta = next(iter(loader))
    model = SpectrogramResNet(num_classes=len(label_map), pretrained=False)
    logits = model(x)
    print({
        'label_column': label_col,
        'cleaning_summary': cleaning_summary,
        'batch_shape': tuple(x.shape),
        'labels_shape': tuple(y.shape),
        'logits_shape': tuple(logits.shape),
        'filenames': meta['filename'][: min(3, len(meta['filename']))],
    })


if __name__ == '__main__':
    main()
