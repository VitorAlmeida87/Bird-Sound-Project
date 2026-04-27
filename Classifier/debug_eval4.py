import torch, numpy as np, pandas as pd, sys, hashlib, json
from pathlib import Path
sys.path.append('bird_species_classifier/src')
from bird_species_classifier.ensemble import load_ensemble

loaded = load_ensemble(['bird_species_classifier/artifacts/checkpoints/best.pt'], 'cpu')
model = loaded[0].model
label_map = loaded[0].label_map
feature_cfg = loaded[0].feature_cfg
inv = {v: k for k, v in label_map.items()}
cache_key = hashlib.sha1(json.dumps(feature_cfg.to_dict(), sort_keys=True).encode('utf-8')).hexdigest()[:12]

df = pd.read_csv('bird_species_classifier/artifacts/dataset_with_splits.csv')
val_df = df[df['split'] == 'val']
cache_dir = Path('bird_species_classifier/artifacts/feature_cache')

# Test on alpha labeled species
val_alpha = val_df[~val_df['primary_label'].astype(str).str.isdigit()].head(50).reset_index(drop=True)

# Load all features into a batch
features = []
true_indices = []
labels = []
for _, row in val_alpha.iterrows():
    stem = Path(row['filename']).stem
    cp = cache_dir / f'{stem}_{cache_key}.npy'
    if not cp.exists():
        continue
    feat = np.load(cp)
    x = torch.from_numpy(feat).unsqueeze(0)
    x = (x - x.mean()) / (x.std() + 1e-6)
    features.append(x)
    true_indices.append(label_map[str(row['primary_label'])])
    labels.append(str(row['primary_label']))

# Run as a batch
batch = torch.stack(features, dim=0)
print(f'Batch shape: {batch.shape}')
with torch.no_grad():
    out = model(batch)
    if isinstance(out, dict):
        out = out['clipwise_logit']
preds = torch.argmax(out, dim=1).numpy()
true_arr = np.array(true_indices)
correct = (preds == true_arr).sum()
total = len(true_arr)
print(f'ALPHA val accuracy: {correct}/{total} = {correct/total:.4f}')

# Show first 5
for i in range(min(5, total)):
    status = "OK" if preds[i] == true_arr[i] else "WRONG"
    print(f'  true={labels[i]}(idx={true_arr[i]}) pred={inv[preds[i]]}(idx={preds[i]}) {status}')

# Now test on NUMERIC
val_numeric = val_df[val_df['primary_label'].astype(str).str.isdigit()].head(50).reset_index(drop=True)
features2 = []
true_indices2 = []
labels2 = []
for _, row in val_numeric.iterrows():
    stem = Path(row['filename']).stem
    cp = cache_dir / f'{stem}_{cache_key}.npy'
    if not cp.exists():
        continue
    feat = np.load(cp)
    x = torch.from_numpy(feat).unsqueeze(0)
    x = (x - x.mean()) / (x.std() + 1e-6)
    features2.append(x)
    true_indices2.append(label_map[str(row['primary_label'])])
    labels2.append(str(row['primary_label']))

batch2 = torch.stack(features2, dim=0)
with torch.no_grad():
    out2 = model(batch2)
    if isinstance(out2, dict):
        out2 = out2['clipwise_logit']
preds2 = torch.argmax(out2, dim=1).numpy()
true_arr2 = np.array(true_indices2)
correct2 = (preds2 == true_arr2).sum()
total2 = len(true_arr2)
print(f'\nNUMERIC val accuracy: {correct2}/{total2} = {correct2/total2:.4f}')
for i in range(min(5, total2)):
    status = "OK" if preds2[i] == true_arr2[i] else "WRONG"
    print(f'  true={labels2[i]}(idx={true_arr2[i]}) pred={inv[preds2[i]]}(idx={preds2[i]}) {status}')
