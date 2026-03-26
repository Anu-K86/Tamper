from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torchvision import models


class ResNetBackbone(nn.Module):
    def __init__(self, name: str = "resnet18", pretrained: bool = True, out_dim: int = 512):
        super().__init__()
        if name == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            feat_dim = 512
        elif name == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
            feat_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {name}")

        self.features = nn.Sequential(*list(net.children())[:-1])  # pool output BxC×1×1
        self.proj = nn.Linear(feat_dim, out_dim) if feat_dim != out_dim else nn.Identity()
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        z = z.flatten(1)
        return self.proj(z)


@dataclass(frozen=True)
class FusionConfig:
    embed_dim: int = 512
    num_heads: int = 8
    depth: int = 2
    dropout: float = 0.1


class MultimodalFusionTransformer(nn.Module):
    """
    Token-based fusion:
      - each modality produces a single embedding token (CT/MRI/X-ray)
      - we add modality embeddings + a [CLS] token
      - TransformerEncoder aggregates; CLS -> classifier
    Missing modalities are handled via an attention mask.
    """

    def __init__(self, num_classes: int, cfg: FusionConfig, backbone_name: str = "resnet18"):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = cfg.embed_dim

        self.backbone = ResNetBackbone(name=backbone_name, pretrained=True, out_dim=cfg.embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.mod_embed = nn.Parameter(torch.zeros(1, 3, cfg.embed_dim))  # ct, mri, xray
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 3, cfg.embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.embed_dim * 4,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.depth)
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.head = nn.Linear(cfg.embed_dim, num_classes)

        self._init_params()

    def _init_params(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mod_embed, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _encode_modality(self, x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if x is None:
            return None
        return self.backbone(x)

    def forward(
        self,
        ct: Optional[torch.Tensor],
        mri: Optional[torch.Tensor],
        xray: Optional[torch.Tensor],
    ) -> torch.Tensor:
        encoded = [self._encode_modality(x) for x in [ct, mri, xray]]
        present = [z is not None for z in encoded]

        # Determine batch size from any present modality
        b = None
        for z in encoded:
            if z is not None:
                b = int(z.shape[0])
                break
        if b is None:
            raise ValueError("At least one modality tensor must be provided.")

        toks = []
        for z in encoded:
            if z is None:
                toks.append(torch.zeros((b, self.embed_dim), device=self.cls_token.device))
            else:
                toks.append(z)

        # stack tokens: Bx3xD
        tokens = torch.stack(toks, dim=1)

        # add modality embedding and position embedding
        tokens = tokens + self.mod_embed[:, :3, :] + self.pos_embed[:, 1:4, :]

        cls = self.cls_token.expand(b, -1, -1) + self.pos_embed[:, :1, :]
        x = torch.cat([cls, tokens], dim=1)  # Bx(1+3)xD

        # key padding mask: True = ignore token
        # we never mask CLS, then mask missing modality tokens
        device = x.device
        key_padding_mask = torch.tensor(
            [[False, (not present[0]), (not present[1]), (not present[2])]] * b,
            device=device,
        )

        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x)
        cls_out = x[:, 0]
        return self.head(cls_out)

