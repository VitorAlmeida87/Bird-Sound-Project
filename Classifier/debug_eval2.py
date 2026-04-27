"""Quick sanity check: load soup candidate epoch_27 and test on val samples."""
import torch, numpy as np, pandas as pd, sys, hashlib, json
from pathlib import Path
sys.path.append('bird_species_classifier/src')
from bird_species_classifier.ensemble import load_ensemble

# Try epoch_27 soup candidate
ckpt_path = 'bird_species_classifier/artifacts/checkpoints/soup_candidates/epoch_27.pt'
loaded = load_ensemble([ckpt_path], 'cpu')
model = loaded[0].model
label_map = loaded[0].label_map
feature_cfg = loaded[0].feature_cfg
inv = {v: k for k, v in label_map.items()}

cache_key = hashlib.sha1(json.dumps(feature_cfg.to_dict(), sort_keys=True).encode('utf-8')).hexdigest()[:12]
print(f'Cache key: {cache_key}')

# Also print a few label_map entries to verify
print(f'Total labels: {len(label_map)}')
# Check if numeric IDs and species codes have correct indices
numeric_labels = {k: v for k, v in label_map.items() if k.isdigit()}
alpha_labels = {k: v for k, v in label_map.items() if not k.isdigit()}
print(f'Numeric labels: {len(numeric_labels)}, Alpha labels: {len(alpha_labels)}')
print(f'Numeric index range: {min(numeric_labels.values())}-{max(numeric_labels.values())}')
print(f'Alpha index range: {min(alpha_labels.values())}-{max(alpha_labels.values())}')

df = pd.read_csv('bird_species_classifier/artifacts/dataset_with_splits.csv')
val_df = df[df['split']=='val'].head(20).reset_index(drop=True)
cache_dir = Path('bird_species_classifier/artifacts/feature_cache')

correct = 0
total = 0
for i, row in val_df.iterrows():
    fname = row['filename']
    true_label = str(row['primary_label'])
    true_idx = label_map[true_label]
    
    stem = Path(fname).stem
    cache_path = cache_dir / f'{stem}_{cache_key}.npy'
    if not cache_path.exists():
        continue
    
    logmel = np.load(cache_path, allow_pickle=False)
    x = torch.from_numpy(logmel).unsqueeze(0).unsqueeze(0)
    x = (x - x.mean()) / (x.std() + 1e-6)
    
    with torch.no_grad():
        out = model(x)
        if isinstance(out, dict):
            out = out['clipwise_logit']
    
    pred_idx = torch.argmax(out, dim=1).item()
    ok = pred_idx == true_idx
    correct += int(ok)
    total += 1
    
    if i < 10:
        print(f'{i}: true={true_label}(idx={true_idx}) pred={inv[pred_idx]}(idx={pred_idx}) {"OK" if ok else "WRONG"}')

print(f'\nAccuracy: {correct}/{total} = {correct/total:.4f}')
