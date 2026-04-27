import os

p = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\training_log2.txt'
out = r'C:\Projects\Pipelines\Pantanal_pipeline\Classifier\_check.txt'

sz = os.path.getsize(p)

# Read first 30 lines
f = open(p, 'rb')
data = f.read(8000).decode('utf-16-le', 'replace')
lines = data.strip().split('\n')
f.close()

# Read last 50 lines
f = open(p, 'rb')
f.seek(max(0, sz - 10000))
data2 = f.read().decode('utf-16-le', 'replace')
lines2 = data2.strip().split('\n')
f.close()

# Check keywords
full = open(p, 'rb').read().decode('utf-16-le', 'replace')
has_sed = 'SED' in full
has_specres = 'SpectrogramResNet' in full

with open(out, 'w', encoding='utf-8') as g:
    # Find config lines (lines containing "Using", "model", "backbone", "Loss", "Frozen", "Preloaded")
    all_lines = full.split('\n')
    g.write(f'=== TOTAL LINES: {len(all_lines)}, FILE SIZE: {sz} ===\n\n')
    
    g.write('=== CONFIG LINES (containing key terms) ===\n')
    for i, l in enumerate(all_lines):
        ls = l.strip()
        if any(k in ls for k in ['Using ', 'model', 'backbone', 'Loss', 'FROZEN', 'Preloaded', 'sampling', 'Subsampling', 'SpectrogramResNet', 'epoch', 'warmup']):
            g.write(f'  L{i}: {ls}\n')
    
    g.write('\n=== LAST 60 LINES ===\n')
    for l in all_lines[-60:]:
        g.write(l.rstrip() + '\n')
    
    g.write('\n=== KEYWORD CHECK ===\n')
    g.write(f'Contains "SED": {has_sed}\n')
    g.write(f'Contains "SpectrogramResNet": {has_specres}\n')

print('Done')
