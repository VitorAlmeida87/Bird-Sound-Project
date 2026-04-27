import json

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_log4.txt'
out = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\_epochs_result.txt'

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
        block_lines = [ls]
        j = i + 1
        brace = 1
        while j < len(lines) and brace > 0:
            bl = lines[j].strip().replace('\r', '')
            block_lines.append(bl)
            brace += bl.count('{') - bl.count('}')
            j += 1
        json_str = '\n'.join(block_lines)
        if '"epoch"' in json_str:
            try:
                obj = json.loads(json_str)
                results.append(('epoch', obj))
            except Exception as e:
                results.append(('error', str(e)))
        i = j
    else:
        if any(kw in ls.lower() for kw in ['best', 'saved', 'checkpoint', 'early stop', 'unfrozen', 'frozen']):
            results.append(('msg', ls))
        i += 1

with open(out, 'w') as f:
    for tag, val in results:
        if tag == 'msg':
            f.write(f'>> {val}\n')
        elif tag == 'error':
            f.write(f'ERROR: {val}\n')
        elif tag == 'epoch':
            e = val.get('epoch', '?')
            tr = val.get('train', {})
            vr = val.get('val', {})
            tl = tr.get('loss', 0)
            ta = tr.get('accuracy', 0)
            tf1 = tr.get('macro_f1', 0)
            vl = vr.get('loss', 0)
            va = vr.get('accuracy', 0)
            vf1 = vr.get('macro_f1', 0)
            f.write(f'Epoch {e}: train_loss={tl:.4f} train_acc={ta:.4f} train_f1={tf1:.4f} | val_loss={vl:.4f} val_acc={va:.4f} val_f1={vf1:.4f}\n')
    f.write(f'\nTotal epochs: {sum(1 for t,_ in results if t=="epoch")}\n')
