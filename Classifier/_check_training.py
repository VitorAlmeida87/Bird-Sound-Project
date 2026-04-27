import json, re

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_run2.txt'
d = open(p, 'rb').read()
t = d.decode('utf-16-le', 'replace') if d[:2] == b'\xff\xfe' else d.decode('utf-8', 'replace')
lines = t.strip().split('\n')
print('Total lines:', len(lines))

# Find nested JSON blocks with balanced braces
results = []
i = 0
while i < len(lines):
    ls = lines[i].strip()
    if ls == '{':
        # Collect lines until matching closing brace
        depth = 0
        block_lines = []
        for j in range(i, min(i + 30, len(lines))):
            block_lines.append(lines[j].strip())
            depth += lines[j].count('{') - lines[j].count('}')
            if depth == 0:
                break
        block = ' '.join(block_lines)
        try:
            obj = json.loads(block)
            if 'epoch' in obj and 'val' in obj:
                results.append(obj)
        except:
            pass
    i += 1

results.sort(key=lambda x: x['epoch'])
for j in results:
    ep = j['epoch']
    va = j['val']['accuracy']
    f1 = j['val']['macro_f1']
    wf1 = j['val']['weighted_f1']
    vl = j['val']['loss']
    tl = j['train']['loss']
    ta = j['train']['accuracy']
    print(f'E{ep}: va={va:.4f} f1={f1:.4f} wf1={wf1:.4f} vl={vl:.4f} tl={tl:.4f} ta={ta:.4f}')

print(f'\nCompleted epochs: {len(results)}')

# Show key events
for l in lines:
    ls = l.strip().lower()
    if any(k in ls for k in ['frozen', 'unfrozen', 'best', 'saved', 'early', 'patience']):
        if 'it/s' not in ls and 's/it' not in ls:
            print(f'> {l.strip()[:120]}')

print('--- Last 5 lines ---')
for l in lines[-5:]:
    print(l.strip()[:120])
