"""Quick smoke test for EfficientNet backbone integration."""
import sys, torch, tempfile, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))

from bird_species_classifier.model import SpectrogramResNet
from bird_species_classifier.train_utils import save_checkpoint
from bird_species_classifier.ensemble import build_model_from_checkpoint, load_checkpoint

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SpectrogramResNet(num_classes=206, pretrained=True, backbone_name='efficientnet_b1')
model = model.to(device)

x = torch.randn(4, 1, 128, 313, device=device)
logits = model(x)
print(f'Forward OK: {x.shape} -> {logits.shape}')

loss = logits.sum()
loss.backward()
print('Backward OK')

tmp = pathlib.Path(tempfile.mkdtemp()) / 'test.pt'
save_checkpoint(tmp, model, torch.optim.AdamW(model.parameters()), 1,
    {'accuracy': 0.5, 'macro_f1': 0.4},
    {'label_map': {str(i): i for i in range(206)}, 'feature_config': {}, 'label_column': 'primary_label', 'backbone_name': 'efficientnet_b1'})

ckpt = load_checkpoint(tmp, device)
m2 = build_model_from_checkpoint(ckpt, device)
out2 = m2(x)
print(f'Checkpoint reload OK: {out2.shape}')
print('backbone_name in ckpt:', ckpt.get('backbone_name'))
print('All checks passed!')
