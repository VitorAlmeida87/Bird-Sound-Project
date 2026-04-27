import sys, json, re

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_log4.txt'
with open(p, 'rb') as f:
    d = f.read()

if len(d) > 1 and d[0:2] == b'\xff\xfe':
    t = d.decode('utf-16-le', 'replace')
elif len(d) > 1 and d[0:2] == b'\xfe\xff':
    t = d.decode('utf-16-be', 'replace')
else:
    t = d.decode('utf-8', 'replace')

if t and t[0] == '\ufeff':
    t = t[1:]

lines = t.strip().split('\n')
print(f'Total lines: {len(lines)}')

# Extract all JSON epoch blocks
text = t
epochs = []
# Find JSON blocks that contain "epoch"
pattern = re.compile(r'\{[^{}]*"epoch"[^{}]*\{[^{}]*\}[^{}]*\{[^{}]*\}[^{}]*\}', re.DOTALL)
for m in pattern.finditer(text):
    try:
        obj = json.loads(m.group())
        epochs.append(obj)
    except:
        pass

print(f'\nCompleted epochs: {len(epochs)}')
print()

# Print all non-tqdm, non-empty lines (config, status messages)
print('=== CONFIG & STATUS LINES ===')
for l in lines:
    ls = l.strip()
    if not ls:
        continue
    # Skip tqdm progress bars and JSON blocks
    if '|#' in ls or ls.startswith('{') or ls.startswith('"') or ls.startswith('}'):
        continue
    if any(kw in ls for kw in ['Epoch', 'val_loss', 'train_loss', 'lr=', 'Backbone', 
                                 'patience', 'Best', 'Early', 'Using', 'Preloaded', 
                                 'Focal', 'Model', 'saved', 'New best', 'improvement',
                                 'Training complete', 'finished', 'EarlyStopping',
                                 'Warning', 'checkpoint', 'Scheduler', 'Learning',
                                 'batch', 'Total', 'speed', 'eta', 'Duration']):
        print(ls)

# Print epoch metrics table
if epochs:
    print()
    print('=== EPOCH METRICS TABLE ===')
    print(f'{"Epoch":>5} {"train_loss":>10} {"train_acc":>10} {"val_loss":>10} {"val_acc":>10} {"val_f1":>10} {"val_wf1":>10}')
    print('-' * 70)
    for e in epochs:
        ep = e.get('epoch', '?')
        tl = e.get('train', {}).get('loss', 0)
        ta = e.get('train', {}).get('accuracy', 0)
        vl = e.get('val', {}).get('loss', 0)
        va = e.get('val', {}).get('accuracy', 0)
        vf = e.get('val', {}).get('macro_f1', 0)
        vwf = e.get('val', {}).get('weighted_f1', 0)
        print(f'{ep:>5} {tl:>10.4f} {ta:>10.4f} {vl:>10.4f} {va:>10.4f} {vf:>10.4f} {vwf:>10.4f}')

print()
print('=== LAST 10 LINES ===')
for l in lines[-10:]:
    print(l.rstrip())
