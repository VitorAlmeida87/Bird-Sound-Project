"""Quick script to check training progress from training_run2.txt"""
import json, re, sys

LOG = "training_run4.txt"

d = open(LOG, "rb").read()
t = d.decode("utf-16-le", "replace") if d[:2] == b"\xff\xfe" else d.decode("utf-8", "replace")
lines = t.strip().split("\n")

# Parse multi-line JSON blocks
text = t
# Find JSON blocks by matching balanced braces
epochs = []
i = 0
chars = list(text)
while i < len(chars):
    if chars[i] == "{":
        depth = 1
        start = i
        i += 1
        while i < len(chars) and depth > 0:
            if chars[i] == "{":
                depth += 1
            elif chars[i] == "}":
                depth -= 1
            i += 1
        block = "".join(chars[start:i])
        try:
            j = json.loads(block)
            if "epoch" in j and "val" in j:
                epochs.append(j)
        except json.JSONDecodeError:
            pass
    else:
        i += 1

print(f"Log lines: {len(lines)}, Completed epochs: {len(epochs)}")
print()
print(f"{'Ep':>3} {'TrainAcc':>9} {'TrainF1':>8} {'TrLoss':>8} {'ValAcc':>8} {'ValF1':>8} {'ValLoss':>8}")
print("-" * 60)
for e in sorted(epochs, key=lambda x: x["epoch"]):
    ep = e["epoch"]
    ta = e["train"]["accuracy"]
    tf = e["train"]["macro_f1"]
    tl = e["train"]["loss"]
    va = e["val"]["accuracy"]
    vf = e["val"]["macro_f1"]
    vl = e["val"]["loss"]
    print(f"{ep:3d} {ta:9.4f} {tf:8.4f} {tl:8.4f} {va:8.4f} {vf:8.4f} {vl:8.4f}")

# Show last 3 non-empty lines
print()
print("Current progress:")
nonempty = [l.strip() for l in lines if l.strip()]
for l in nonempty[-3:]:
    print(f"  {l[:120]}")
