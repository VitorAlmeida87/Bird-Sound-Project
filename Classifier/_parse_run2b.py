import re

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_run2.txt'
d = open(p, 'rb').read()
t = d.decode('utf-16-le', 'replace') if d[:2] == b'\xff\xfe' else d.decode('utf-8', 'replace')
lines = t.strip().split(chr(10))
print(f'Total lines: {len(lines)}')

# Show lines that mention epoch, train, val, or important events (not progress bars)
for i, l in enumerate(lines):
    ls = l.strip()
    # Skip tqdm progress bars
    if '%|' in ls and '/195' in ls:
        continue
    if '%|' in ls and '/84' in ls:
        continue
    if any(k in ls.lower() for k in ['epoch', 'train', 'val', 'frozen', 'unfrozen', 'best', 'saved', 'lr', 'loss', 'acc', 'f1']):
        print(f'L{i}: {ls[:150]}')

print('\n--- Last 10 lines ---')
for l in lines[-10:]:
    print(l.strip()[:150])
