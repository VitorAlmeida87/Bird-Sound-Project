from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / 'src'))

from bird_species_classifier.ensemble import checkpoint_weights, load_ensemble, weighted_average_logits
from bird_species_classifier.features import AudioFeatureExtractor


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--ensemble-checkpoints', nargs='*', default=[])
    p.add_argument('--ensemble-weight-metric', default='macro_f1')
    p.add_argument('--audio-file', required=True)
    p.add_argument('--num-views', type=int, default=3)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def main():
    args = parse_args()
    checkpoint_paths = [args.checkpoint, *args.ensemble_checkpoints]
    loaded_checkpoints = load_ensemble(checkpoint_paths, args.device)
    label_map = loaded_checkpoints[0].label_map
    inv_label_map = {v: k for k, v in label_map.items()}
    feature_cfg = loaded_checkpoints[0].feature_cfg

    extractor = AudioFeatureExtractor(feature_cfg)
    view_logmels = extractor.extract_views(args.audio_file, num_views=max(1, args.num_views))
    x_views = []
    for logmel in view_logmels:
        x = torch.from_numpy(logmel).unsqueeze(0)
        x = (x - x.mean()) / (x.std() + 1e-6)
        x_views.append(x)
    x = torch.stack(x_views, dim=0).to(args.device)

    with torch.no_grad():
        model_logits = []
        for loaded in loaded_checkpoints:
            output = loaded.model(x)
            if isinstance(output, dict):
                logits = output['clipwise_logit']
            else:
                logits = output
            model_logits.append(logits.mean(dim=0))
        if len(model_logits) == 1:
            ensemble_logits = model_logits[0]
        else:
            weights = checkpoint_weights(
                [{'metrics': loaded.metrics} for loaded in loaded_checkpoints],
                metric_name=args.ensemble_weight_metric,
            )
            ensemble_logits = weighted_average_logits(model_logits, weights)
        probs = torch.softmax(ensemble_logits, dim=0)
    conf, pred_idx = torch.max(probs, dim=0)
    pred_label = inv_label_map[int(pred_idx.item())]
    print({'predicted_species': pred_label, 'confidence': float(conf.item())})


if __name__ == '__main__':
    main()
