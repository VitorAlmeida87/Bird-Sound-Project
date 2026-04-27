import sys, os
os.environ['PYTHONIOENCODING'] = 'utf-8'
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_log4.txt'
with open(p, 'rb') as f:
    d = f.read()
if len(d) > 1 and d[0:2] == b'\xff\xfe':
    t = d.decode('utf-16-le', 'replace')
else:
    t = d.decode('utf-8', 'replace')
lines = t.strip().split('\n')
print(f'Total lines: {len(lines)}')
print('===NON-PROGRESS LINES===')
for i, l in enumerate(lines):
    ls = l.strip()
    # Skip tqdm progress bars and empty lines
    if not ls or '%|' in ls or ls.startswith('0%|'):
        continue
    print(f'[{i}] {ls}')
print('===LAST 5 LINES===')
for l in lines[-5:]:
    print(repr(l.rstrip()))
