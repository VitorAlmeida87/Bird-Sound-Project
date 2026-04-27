import torch, numpy as np, sys, glob
sys.path.append('bird_species_classifier/src')
from bird_species_classifier.ensemble import load_ensemble

loaded = load_ensemble(['bird_species_classifier/artifacts/checkpoints/best.pt'], 'cpu')
model = loaded[0].model
label_map = loaded[0].label_map
inv = {v: k for k, v in label_map.items()}
print('label_map sample:', dict(list(label_map.items())[:5]))
print('inv sample:', dict(list(inv.items())[:5]))
print('label_map size:', len(label_map))
print()

cache_dir = 'bird_species_classifier/artifacts/feature_cache'
cache_files = glob.glob(f'{cache_dir}/*.npy')[:3]
for f in cache_files:
    feat = np.load(f, allow_pickle=False)
    x = torch.from_numpy(feat).unsqueeze(0).unsqueeze(0)
    x = (x - x.mean()) / (x.std() + 1e-6)
    with torch.no_grad():
        logits = model(x)
    if isinstance(logits, dict):
        logits = logits['clipwise_logit']
    probs = torch.softmax(logits, dim=-1)
    pred = torch.argmax(logits, dim=1).item()
    top5 = torch.topk(probs, 5)
    fname = f.split('\\')[-1]
    print(f'File: {fname}')
    print(f'  Pred index: {pred}, mapped to: {inv.get(pred, "MISSING")}')
    print(f'  Max logit: {logits.max():.4f}, min: {logits.min():.4f}')
    for i, v in zip(top5.indices[0], top5.values[0]):
        idx = i.item()
        print(f'    idx={idx} -> {inv.get(idx, "MISSING")}: {v.item():.4f}')
    print()
