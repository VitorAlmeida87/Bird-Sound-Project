import json, os, sys

out_path = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\_check_final_out.txt'
sys.stdout = open(out_path, 'w', encoding='utf-8')

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_log4.txt'
f = open(p, 'rb'); d = f.read(); f.close()
sz = os.path.getsize(p)
t = d.decode('utf-16-le', 'replace') if len(d) > 1 and d[0:2] == b'\xff\xfe' else d.decode('utf-8', 'replace')

# Extract all JSON blocks using brace counting
epochs = []
i = 0
while i < len(t):
    if t[i] == '{':
        depth = 0; start = i
        while i < len(t):
            if t[i] == '{': depth += 1
            elif t[i] == '}': depth -= 1
            if depth == 0:
                block = t[start:i+1]
                try:
                    j = json.loads(block)
                    if 'epoch' in j:
                        epochs.append(j)
                except:
                    pass
                break
            i += 1
    i += 1

lines = t.strip().split(chr(10))
print(f'File size: {sz} bytes, lines: {len(lines)}')
print(f'\n{"Ep":<4} {"train_loss":>10} {"train_acc":>10} {"val_loss":>10} {"val_acc":>10} {"val_f1":>10} {"val_wf1":>10}')
print('-' * 70)
best_e = None; best_vl = 999; best_va = 0; best_vf = 0; best_vwf = 0
for j in epochs:
    e = j['epoch']
    tl = j['train']['loss']; ta = j['train']['accuracy']
    vl = j['val']['loss']; va = j['val']['accuracy']; vf = j['val']['macro_f1']; vwf = j['val']['weighted_f1']
    print(f'{e:<4} {tl:>10.4f} {ta:>10.4f} {vl:>10.4f} {va:>10.4f} {vf:>10.4f} {vwf:>10.4f}')
    if vl < best_vl:
        best_vl = vl; best_e = e; best_va = va; best_vf = vf; best_vwf = vwf

print(f'\nBest epoch: {best_e} (val_loss={best_vl:.4f}, val_acc={best_va:.4f}, val_f1={best_vf:.4f}, val_wf1={best_vwf:.4f})')

print(f'\n---Status lines---')
for l in lines:
    ls = l.strip()
    if any(kw in ls.lower() for kw in ['best', 'saved', 'early', 'stopping', 'patience', 'training complete', 'done', 'unfrozen', 'frozen', 'checkpoint', 'training finished', 'error', 'exception', 'traceback']) and '|' not in ls and len(ls) > 3:
        print(ls[:200])

print(f'\n---LAST 20 LINES---')
for l in lines[-20:]:
    print(l.rstrip())
print(f'\nTotal lines: {len(lines)}, Epochs completed: {len(epochs)}/10')

# Check checkpoint
cp = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\bird_species_classifier\artifacts\checkpoints\best.pt'
if os.path.exists(cp):
    st = os.stat(cp)
    from datetime import datetime
    mt = datetime.fromtimestamp(st.st_mtime)
    print(f'\nCheckpoint: {st.st_size/1024/1024:.1f} MB, last modified: {mt}')
else:
    print('\nCheckpoint: NOT FOUND')

# Process check
import subprocess
r = subprocess.run(['powershell', '-Command', 'Get-Process -Id 7308 -ErrorAction SilentlyContinue'], capture_output=True, text=True)
if r.stdout.strip():
    print(f'\nProcess 7308: STILL RUNNING')
    print(r.stdout.strip())
else:
    print(f'\nProcess 7308: NOT RUNNING (exited)')

sys.stdout.close()
sys.stdout = sys.__stdout__
print(f'Written to {out_path}')
