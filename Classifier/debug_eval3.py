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

val_alpha = val_df[~val_df['primary_label'].astype(str).str.isdigit()].head(50).reset_index(drop=True)
val_numeric = val_df[val_df['primary_label'].astype(str).str.isdigit()].head(50).reset_index(drop=True)
cache_dir = Path('bird_species_classifier/artifacts/feature_cache')

for group_name, group_df in [('ALPHA', val_alpha), ('NUMERIC', val_numeric)]:
    correct = 0
    total = 0
    for i, row in group_df.iterrows():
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
        if total <= 3:
            status = "OK" if ok else "WRONG"
            print(f'  {group_name}: true={true_label}(idx={true_idx}) pred={inv[pred_idx]}(idx={pred_idx}) {status}')
    acc = correct / total if total > 0 else 0
    print(f'{group_name}: {correct}/{total} = {acc:.4f}')
    print()
