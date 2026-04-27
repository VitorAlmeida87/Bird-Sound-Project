import re, json

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_run2.txt'
d = open(p, 'rb').read()
t = d.decode('utf-16-le', 'replace') if d[:2] == b'\xff\xfe' else d.decode('utf-8', 'replace')
lines = t.strip().split('\n')
print(f'Total lines: {len(lines)}')

# Find multi-line JSON epoch blocks - they have nested train/val dicts
# Look for blocks that start with { and "epoch": and end with }
text = t
# Use a state machine approach: find lines with "epoch": then collect until closing }
i = 0
epochs = []
while i < len(lines):
    ls = lines[i].strip()
    if '"epoch"' in ls:
        # Try to collect the full JSON block - go back to find opening {
        start = i
        while start > 0 and lines[start].strip() != '{':
            start -= 1
        # Now find the closing } at the same nesting level
        block_lines = []
        depth = 0
        for j in range(start, min(len(lines), start + 30)):
            bl = lines[j].strip()
            block_lines.append(bl)
            depth += bl.count('{') - bl.count('}')
            if depth == 0 and len(block_lines) > 1:
                break
        block = '\n'.join(block_lines)
        try:
            obj = json.loads(block)
            epochs.append(obj)
        except:
            # Try adding missing commas/braces
            pass
        i = start + len(block_lines)
    else:
        i += 1

print(f'\nCompleted epochs: {len(epochs)}')
for ep in epochs:
    e = ep.get('epoch', '?')
    ta = ep.get('train', {}).get('accuracy', 0)
    tf = ep.get('train', {}).get('macro_f1', 0)
    tl = ep.get('train', {}).get('loss', 0)
    va = ep.get('val', {}).get('accuracy', 0)
    vf = ep.get('val', {}).get('macro_f1', 0)
    vl = ep.get('val', {}).get('loss', 0)
    print(f'E{e}: train_acc={ta:.4f} train_f1={tf:.4f} train_loss={tl:.4f} | val_acc={va:.4f} val_f1={vf:.4f} val_loss={vl:.4f}')

# Show important events
print('\n--- Key events ---')
for l in lines:
    ls = l.strip()
    if any(k in ls.lower() for k in ['frozen', 'unfrozen', 'best', 'saved', 'early', 'patience', 'subsampling', 'focal']):
        if '%|' not in ls:  # skip progress bars
            print(ls[:150])

# Last 5 lines
print('\n--- Last 5 lines ---')
for l in lines[-5:]:
    print(l.strip()[:150])
