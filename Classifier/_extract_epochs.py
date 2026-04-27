import json

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_log4.txt'
out = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\_check4.txt'

with open(p, 'rb') as f:
    d = f.read()

if len(d) > 1 and d[0:2] == b'\xff\xfe':
    t = d[2:].decode('utf-16-le', 'replace')
else:
    t = d.decode('utf-8', 'replace')

lines = t.split('\n')

results = []
i = 0
while i < len(lines):
    ls = lines[i].strip().replace('\r', '')
    if ls == '{':
        block = [ls]
        j = i + 1
        while j < len(lines):
            bl = lines[j].strip().replace('\r', '')
            block.append(bl)
            if bl == '}':
                break
            j += 1
        json_str = ' '.join(block)
        if 'epoch' in json_str:
            try:
                obj = json.loads(json_str)
                results.append(obj)
            except:
                pass
        i = j + 1
    else:
        if any(kw in ls.lower() for kw in ['best', 'saved', 'checkpoint', 'early stop', 'unfrozen', 'frozen']):
            results.append(('msg', ls))
        i += 1

with open(out, 'w') as f:
    for r in results:
        if isinstance(r, tuple):
            f.write(f'>> {r[1]}\n')
        else:
            e = r.get('epoch', '?')
            tl = r.get('train_loss', 0)
            vl = r.get('val_loss', 0)
            va = r.get('val_acc', 0)
            vf = r.get('val_macro_f1', 0)
            lr = r.get('lr', 0)
            f.write(f'Epoch {e}: train_loss={tl:.4f} val_loss={vl:.4f} val_acc={va:.4f} val_f1={vf:.4f} lr={lr}\n')
    f.write(f'\nTotal epochs: {sum(1 for r in results if isinstance(r, dict))}\n')
