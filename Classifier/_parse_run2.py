import json, re

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_run2.txt'
d = open(p, 'rb').read()
t = d.decode('utf-16-le', 'replace') if d[:2] == b'\xff\xfe' else d.decode('utf-8', 'replace')
lines = t.strip().split(chr(10))
print('Total lines:', len(lines))

# Find JSON blocks with val_acc (single-line)
pattern = r'\{[^{}]*val_acc[^{}]*\}'
matches = re.findall(pattern, t, re.DOTALL)
seen = set()
for m in matches:
    try:
        j = json.loads(m)
        e = j['epoch']
        if e not in seen:
            seen.add(e)
            print(f"E{e}: va={j['val_acc']:.4f} f1={j['val_macro_f1']:.4f} vl={j['val_loss']:.4f}")
    except:
        pass

# Also try multi-line JSON blocks
blocks = re.findall(r'\n\s*\{[^{}]*?\n\s*\}', t, re.DOTALL)
for b in blocks:
    try:
        j = json.loads(b.strip())
        if 'val_acc' in j and 'epoch' in j:
            e = j['epoch']
            if e not in seen:
                seen.add(e)
                print(f"E{e}: va={j['val_acc']:.4f} f1={j['val_macro_f1']:.4f} vl={j['val_loss']:.4f}")
    except:
        pass

if not seen:
    # Try to find epoch summary lines with different format
    for l in lines:
        ls = l.strip()
        if 'val_acc' in ls or 'Epoch' in ls:
            print('MATCH:', ls[:150])

print(f'\nTotal completed epochs found: {len(seen)}')
print('--- Last 5 lines ---')
for l in lines[-5:]:
    print(l.strip()[:120])
