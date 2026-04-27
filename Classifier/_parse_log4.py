import json, os, sys

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_log4.txt'
out_path = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\_parse_log4_out.txt'

f = open(p, 'rb')
d = f.read()
f.close()
sz = os.path.getsize(p)
t = d.decode('utf-16-le', 'replace') if len(d) > 1 and d[0:2] == b'\xff\xfe' else d.decode('utf-8', 'replace')
lines = t.strip().split(chr(10))

out = []
out.append(f'File size: {sz} bytes, lines: {len(lines)}')

# Try to parse multi-line JSON blocks too
i = 0
epoch_data = []
while i < len(lines):
    ls = lines[i].strip()
    # Single-line JSON
    if ls.startswith('{') and 'epoch' in ls and ls.endswith('}'):
        try:
            j = json.loads(ls)
            epoch_data.append(j)
        except:
            pass
    # Multi-line JSON block starting with just {
    elif ls == '{':
        block = ls
        depth = 1
        for k in range(i+1, min(i+50, len(lines))):
            line_s = lines[k].strip()
            block += '\n' + line_s
            depth += line_s.count('{') - line_s.count('}')
            if depth == 0:
                try:
                    j = json.loads(block)
                    if 'epoch' in j:
                        epoch_data.append(j)
                        i = k
                except:
                    pass
                break
    # Check for checkpoint/save messages
    elif any(kw in ls.lower() for kw in ['best', 'saved', 'early', 'stopping', 'checkpoint', 'new best', 'improvement']):
        out.append(f'>> {ls}')
    i += 1

# Print epoch table
out.append(f'\nCompleted epochs: {len(epoch_data)}')
if epoch_data:
    out.append(f'{"Epoch":>5} {"train_loss":>10} {"train_acc":>10} {"val_loss":>10} {"val_acc":>10} {"val_f1":>10} {"val_wf1":>10}')
    out.append('-' * 70)
    for j in epoch_data:
        e = j.get('epoch', '?')
        train = j.get('train', {})
        val = j.get('val', {})
        tl = train.get('loss', j.get('train_loss', 0))
        ta = train.get('accuracy', j.get('train_acc', 0))
        vl = val.get('loss', j.get('val_loss', 0))
        va = val.get('accuracy', j.get('val_acc', 0))
        vf = val.get('macro_f1', j.get('val_macro_f1', 0))
        vwf = val.get('weighted_f1', j.get('val_weighted_f1', 0))
        out.append(f'{e:>5} {tl:>10.4f} {ta:>10.4f} {vl:>10.4f} {va:>10.4f} {vf:>10.4f} {vwf:>10.4f}')

out.append('\n---LAST 10 LINES---')
for l in lines[-10:]:
    out.append(l.rstrip())

result = '\n'.join(out)
with open(out_path, 'w', encoding='utf-8') as f:
    f.write(result)
print(f'Written to {out_path}')
