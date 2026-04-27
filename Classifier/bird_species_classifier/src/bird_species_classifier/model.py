from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

_TORCHVISION_BACKBONES = {'resnet18', 'resnet34'}


def _is_timm_backbone(backbone_name: str) -> bool:
    return backbone_name not in _TORCHVISION_BACKBONES


# ---------------------------------------------------------------------------
# Shared components for SED model
# ---------------------------------------------------------------------------

class GeM(nn.Module):
    """Generalized Mean Pooling over the frequency dimension."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T) → pool over F (dim=2) → (B, C, T)
        return x.clamp(min=self.eps).pow(self.p).mean(dim=2).pow(1.0 / self.p)


# ---------------------------------------------------------------------------
# SED model (Sound Event Detection) — based on BirdCLEF winning solutions
# ---------------------------------------------------------------------------

class BirdSEDModel(nn.Module):
    """Sound Event Detection model for bird species classification.

    Architecture proven by BirdCLEF 2024/2025 winning solutions:
    - Backbone extracts 2-D feature maps (B, D, F', T')
    - GEM pools over frequency → temporal features (B, D, T')
    - Attention-weighted sigmoid head produces clip & frame predictions
    - Input mel spectrograms are repeated to 3 channels for pretrained weights
    """

    def __init__(self, num_classes: int, pretrained: bool = True,
                 dropout: float = 0.3,
                 backbone_name: str = 'tf_efficientnet_b0.ns_jft_in1k',
                 drop_path_rate: float = 0.0,
                 blend_att_weight: float = 0.75):
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone_name
        self.blend_att_weight = blend_att_weight

        # --- backbone (feature extractor, no classifier) ---
        if backbone_name in _TORCHVISION_BACKBONES:
            self._init_torchvision_backbone(backbone_name, pretrained)
        else:
            self._init_timm_backbone(backbone_name, pretrained, drop_path_rate)

        # --- SED head ---
        self.gem_pool = GeM(p=3.0)
        self.fc1 = nn.Linear(self.feat_dim, self.feat_dim)
        self.dropout = nn.Dropout(dropout)
        self.att_conv = nn.Conv1d(self.feat_dim, num_classes, 1, bias=True)
        self.cla_conv = nn.Conv1d(self.feat_dim, num_classes, 1, bias=True)

    # ---- backbone initialisers ----

    def _init_torchvision_backbone(self, name: str, pretrained: bool) -> None:
        if name == 'resnet18':
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            bb = models.resnet18(weights=weights)
            self.feat_dim = bb.fc.in_features
        elif name == 'resnet34':
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            bb = models.resnet34(weights=weights)
            self.feat_dim = bb.fc.in_features
        else:
            raise ValueError(f'Unsupported torchvision backbone for SED: {name}')
        # Keep conv1 at 3 channels (input is repeated to 3ch)
        self.backbone = nn.Sequential(
            bb.conv1, bb.bn1, bb.relu, bb.maxpool,
            bb.layer1, bb.layer2, bb.layer3, bb.layer4,
        )

    def _init_timm_backbone(self, name: str, pretrained: bool, drop_path_rate: float) -> None:
        import timm
        self.backbone = timm.create_model(
            name, pretrained=pretrained, in_chans=3,
            num_classes=0, global_pool='',
            drop_path_rate=drop_path_rate,
        )
        with torch.no_grad():
            dummy = torch.randn(1, 3, 128, 128)
            out = self.backbone(dummy)
            self.feat_dim = out.shape[1]

    # ---- forward ----

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # Repeat 1-channel mel → 3 channels for pretrained backbone
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        # Backbone feature maps
        feat = self.backbone(x)           # (B, D, F', T')

        # GEM pool over frequency
        feat = self.gem_pool(feat)         # (B, D, T')

        # Dense layer + dropout
        feat = feat.transpose(1, 2)        # (B, T', D)
        feat = F.relu(self.fc1(feat))
        feat = self.dropout(feat)
        feat = feat.transpose(1, 2)        # (B, D, T')

        # Attention weights (softmax over time)
        att = torch.softmax(torch.tanh(self.att_conv(feat)), dim=-1)  # (B, C, T')

        # Frame-level raw logits
        framewise_logit = self.cla_conv(feat)        # (B, C, T')

        # Clip-level: attention-weighted sum of sigmoid frame probs
        clipwise_prob = (att * torch.sigmoid(framewise_logit)).sum(dim=-1)  # (B, C)

        # Blend attention clipwise with max-over-time framewise probs
        # (BirdCLEF 2023 1st: att_probs * 0.75 + max_framewise * 0.25)
        if not self.training and self.blend_att_weight < 1.0:
            max_framewise_prob = torch.sigmoid(framewise_logit).max(dim=-1)[0]  # (B, C)
            w = self.blend_att_weight
            clipwise_prob = w * clipwise_prob + (1.0 - w) * max_framewise_prob

        # Convert clip probs back to logit space for CrossEntropyLoss
        clipwise_logit = torch.logit(clipwise_prob.clamp(1e-7, 1 - 1e-7))

        return {
            'clipwise_logit': clipwise_logit,      # (B, num_classes)
            'framewise_logit': framewise_logit,     # (B, num_classes, T')
        }


# ---------------------------------------------------------------------------
# Original ResNet classifier (kept for backward compatibility)
# ---------------------------------------------------------------------------


class SpectrogramResNet(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.3, backbone_name: str = 'resnet34'):
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name in _TORCHVISION_BACKBONES:
            self._init_torchvision(num_classes, pretrained, dropout, backbone_name)
        else:
            self._init_timm(num_classes, pretrained, dropout, backbone_name)

    # ---------- torchvision path (backward compatible) ----------
    def _init_torchvision(self, num_classes: int, pretrained: bool, dropout: float, backbone_name: str) -> None:
        if backbone_name == 'resnet18':
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.resnet18(weights=weights)
        elif backbone_name == 'resnet34':
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.resnet34(weights=weights)
        else:
            raise ValueError(f'Unsupported torchvision backbone: {backbone_name}')

        old_conv = self.backbone.conv1
        new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                             stride=old_conv.stride, padding=old_conv.padding, bias=False)
        with torch.no_grad():
            if pretrained:
                new_conv.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)
        self.backbone.conv1 = new_conv
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    # ---------- timm path (EfficientNet, ConvNeXt, etc.) ----------
    def _init_timm(self, num_classes: int, pretrained: bool, dropout: float, backbone_name: str) -> None:
        import timm

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            in_chans=1,
            num_classes=num_classes,
            drop_rate=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
