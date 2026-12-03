import timm
import torch.nn as nn

ARCHS = {"densenet121": "densenet121", "vit": "vit_small_patch16_224"}


def build_model(arch: str, num_classes: int, pretrained: bool = True, img_size: int = 224, drop: float = 0.2) -> nn.Module:
    name = ARCHS.get(arch, arch)
    kwargs = dict(pretrained=pretrained, num_classes=num_classes, drop_rate=drop)
    if name.startswith("vit"):
        kwargs["img_size"] = img_size
    return timm.create_model(name, **kwargs)
