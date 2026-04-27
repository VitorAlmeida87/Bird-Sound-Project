import os

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_log4.txt'
out = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\_check4.txt'

f = open(p, 'rb')
data = f.read()
f.close()

if len(data) > 1 and data[0:2] == b'\xff\xfe':
    text = data[2:].decode('utf-16-le', 'replace')
else:
    text = data.decode('utf-8', 'replace')

lines = text.strip().split('\n')

with open(out, 'w', encoding='utf-8') as g:
    g.write(f'Total lines: {len(lines)}\n')
    g.write(f'File size: {len(data)} bytes\n\n')
    g.write('=== LINES 530-860 (epoch results) ===\n')
    for i in range(530, min(860, len(lines))):
        g.write(f'{i}: {lines[i].rstrip()}\n')
    g.write('\n=== LAST 10 LINES ===\n')
    for l in lines[-10:]:
        g.write(l.rstrip() + '\n')

print(f'Written to {out}')
