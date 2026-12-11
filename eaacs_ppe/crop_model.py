"""Stage C model: one timm backbone per body region + one 3-way head per item.

Head classes: 0 worn, 1 not_worn, 2 not_visible. Label -1 = unknown (ignored
in the loss), which is how partially labelled sources are handled here.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

# Backbones whose pretrained weights were checked to be commercially usable
# (HF model card licence, 11 Dec 2026). ConvNeXt-V2 weights are CC-BY-NC-4.0: NOT allowed.
ALLOWED_BACKBONES = {
    "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k": "mit",
    "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k": "mit",
    "eva02_small_patch14_336.mim_in22k_ft_in1k": "mit",
    "convnext_base.fb_in22k_ft_in1k_384": "apache-2.0",
    "convnext_large.fb_in22k_ft_in1k_384": "apache-2.0",
}
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "cc-by-4.0", "cc0-1.0"}


def check_backbone_licence(name: str, allow_noncommercial: bool = False) -> str:
    """Return the licence of the timm weights; refuse non-permissive ones.

    Known names are answered from ALLOWED_BACKBONES; others are looked up on
    the Hugging Face model card (timm/<name>).
    """
    if name in ALLOWED_BACKBONES:
        return ALLOWED_BACKBONES[name]
    lic = "unknown"
    try:
        from huggingface_hub import model_info

        info = model_info(f"timm/{name}")
        lic = (getattr(info, "card_data", None) or {}).get("license") or "unknown"
    except Exception as e:  # offline or not on the hub
        print(f"could not read licence for timm/{name}: {e}")
    if lic not in PERMISSIVE and not allow_noncommercial:
        raise SystemExit(f"backbone {name} weights licence is {lic!r}: not allowed for the product "
                         "(use --allow-noncommercial for an experiment only)")
    return lic


class PartClassifier(nn.Module):
    def __init__(self, backbone: str, items: list[str], pretrained: bool = True, drop_rate: float = 0.2):
        super().__init__()
        import timm

        self.backbone_name = backbone
        self.items = list(items)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, drop_rate=drop_rate)
        feat = self.backbone.num_features
        self.heads = nn.ModuleDict({i: nn.Linear(feat, 3) for i in self.items})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.backbone(x)
        return {i: h(f) for i, h in self.heads.items()}


def save_checkpoint(path: str, model: PartClassifier, region: str, data_cfg: dict[str, Any], extra: dict) -> None:
    torch.save({
        "region": region,
        "backbone": model.backbone_name,
        "items": model.items,
        "data_cfg": data_cfg,  # timm input_size / mean / std / interpolation / crop_pct
        "state_dict": model.state_dict(),
        **extra,
    }, path)


def load_checkpoint(path: str, device: str = "cpu") -> tuple[PartClassifier, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = PartClassifier(ckpt["backbone"], ckpt["items"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model, ckpt
