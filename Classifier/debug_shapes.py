import numpy as np, pandas as pd, hashlib, json
from pathlib import Path

df = pd.read_csv('bird_species_classifier/artifacts/dataset_with_splits.csv')
val_df = df[df['split'] == 'val']
cache_dir = Path('bird_species_classifier/artifacts/feature_cache')

with open('bird_species_classifier/artifacts/checkpoints/best.pt', 'rb') as f:
    pass  # skip loading model, just check features

# Get cache key from feature config
import torch
ckpt = torch.load('bird_species_classifier/artifacts/checkpoints/best.pt', map_location='cpu', weights_only=False)
fc = ckpt['feature_config']
cache_key = hashlib.sha1(json.dumps(fc, sort_keys=True).encode('utf-8')).hexdigest()[:12]
print(f'Cache key: {cache_key}')

# Check shapes for alpha vs numeric
alpha_df = val_df[~val_df['primary_label'].astype(str).str.isdigit()].head(10)
numeric_df = val_df[val_df['primary_label'].astype(str).str.isdigit()].head(10)

print("\nALPHA samples:")
for _, row in alpha_df.iterrows():
    stem = Path(row['filename']).stem
    cp = cache_dir / f'{stem}_{cache_key}.npy'
    if cp.exists():
        feat = np.load(cp)
        print(f'  {row["filename"]}: label={row["primary_label"]}, shape={feat.shape}, dtype={feat.dtype}')
    else:
        print(f'  {row["filename"]}: MISSING from cache')

print("\nNUMERIC samples:")
for _, row in numeric_df.iterrows():
    stem = Path(row['filename']).stem
    cp = cache_dir / f'{stem}_{cache_key}.npy'
    if cp.exists():
        feat = np.load(cp)
        print(f'  {row["filename"]}: label={row["primary_label"]}, shape={feat.shape}, dtype={feat.dtype}')
    else:
        print(f'  {row["filename"]}: MISSING from cache')
