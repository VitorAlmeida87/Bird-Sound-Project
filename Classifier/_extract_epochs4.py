import json, os

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_log4.txt'
f = open(p, 'rb'); d = f.read(); f.close()
t = d.decode('utf-16-le', 'replace') if len(d) > 1 and d[0:2] == b'\xff\xfe' else d.decode('utf-8', 'replace')
lines = t.strip().split('\n')
print(f'File: {os.path.getsize(p)} bytes, {len(lines)} lines')

# Find epoch JSON blocks
epoch_lines = [i for i, l in enumerate(lines) if '"epoch"' in l]
results = []
for el in epoch_lines:
    start = el
    for s in range(el, max(el - 10, 0), -1):
        if lines[s].strip() == '{':
            start = s
            break
    end = el
    for e in range(el, min(el + 30, len(lines))):
        if lines[e].strip().startswith('}'):
            end = e
            break
    # Look for the OUTER closing brace (the block has nested {} for train and val)
    brace_depth = 0
    end = start
    for e in range(start, min(start + 50, len(lines))):
        for ch in lines[e]:
            if ch == '{': brace_depth += 1
            elif ch == '}': brace_depth -= 1
        if brace_depth == 0:
            end = e
            break
    block = '\n'.join(lines[start:end + 1])
    # Fix trailing commas before }
    import re
    block = re.sub(r',\s*}', '}', block)
    try:
        j = json.loads(block)
        results.append(j)
    except Exception as ex:
        print(f'PARSE ERROR at L{el}: {ex}')
        print(block[:500])

print(f'\nFound {len(results)} epoch records\n')

header = f'{"Epoch":>5} {"Train Loss":>10} {"Val Loss":>10} {"Val Acc":>10} {"Val Macro F1":>12} {"Val Wt F1":>10}'
print(header)
print('-' * len(header))
best_ep = None
best_f1 = -1
for r in results:
    ep = r.get('epoch', '?')
    tl = r.get('train', {}).get('loss', r.get('train_loss', '?'))
    vl = r.get('val', {}).get('loss', r.get('val_loss', '?'))
    va = r.get('val', {}).get('accuracy', r.get('val_acc', '?'))
    vmf = r.get('val', {}).get('macro_f1', r.get('val_macro_f1', '?'))
    vwf = r.get('val', {}).get('weighted_f1', r.get('val_weighted_f1', '?'))
    print(f'{ep:>5} {tl:>10.4f} {vl:>10.4f} {va:>10.4f} {vmf:>12.4f} {vwf:>10.4f}')
    if isinstance(vmf, (int, float)) and vmf > best_f1:
        best_f1 = vmf
        best_ep = ep

print(f'\nBest epoch by val_macro_f1: Epoch {best_ep} (macro_f1={best_f1:.4f})')

# Print key messages
print('\n=== KEY MESSAGES ===')
keywords = ['best', 'saved', 'checkpoint', 'early', 'stop', 'patience', 'frozen', 'unfrozen', 'focal', 'complete', 'training']
for i, l in enumerate(lines):
    ls = l.strip()
    if any(k in ls.lower() for k in keywords) and '"epoch"' not in ls and '"train"' not in ls and '"val"' not in ls:
        if not ls.startswith('{') and not ls.startswith('}') and not ls.startswith('"'):
            print(f'  L{i}: {ls}')

print('\n=== LAST 5 LINES ===')
for l in lines[-5:]:
    print(l.rstrip())
