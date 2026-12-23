"""PatchCore (Roth et al., CVPR 2022): anomaly detection from intact images only (Day 6 baseline).

A pretrained WideResNet-50 turns each image into patch features (layer2 + layer3, locally
averaged). The memory bank is a greedy coreset of the patches of intact training images: "what
normal looks like" for one product. A test patch's anomaly score is the distance to its nearest
normal patch; the image score is the highest patch score, the anomaly map is the upsampled,
smoothed patch scores. No damage labels anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

SIZE = 320  # input side; layer2 has stride 8 -> a 40 x 40 patch grid


@lru_cache
def _backbone() -> tuple[Any, str]:
    import torch
    from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).to(dev).eval()
    return net, dev


def _tensor(images: list[Any]) -> Any:
    import numpy as np
    import torch

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arrs = [
        (np.asarray(im.convert("RGB").resize((SIZE, SIZE)), dtype=np.float32) / 255 - mean) / std
        for im in images
    ]
    return torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2)


def features(images: list[Any]) -> Any:
    """(n, h*w, d) patch features: layer2 and upsampled layer3, each 3x3-averaged."""
    import torch
    import torch.nn.functional as F

    net, dev = _backbone()
    with torch.inference_mode():
        x = _tensor(images).to(dev)
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        l2 = net.layer2(net.layer1(x))
        l3 = net.layer3(l2)
        l2 = F.avg_pool2d(l2, 3, stride=1, padding=1)
        l3 = F.avg_pool2d(l3, 3, stride=1, padding=1)
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([l2, l3], dim=1)  # (n, 1536, h, w)
        n, d, h, w = f.shape
        return f.permute(0, 2, 3, 1).reshape(n, h * w, d), (h, w)


def coreset(x: Any, share: float, seed: int = 0) -> Any:
    """Greedy k-center subset (on a random projection to 128 dims, as in the paper)."""
    import torch

    k = max(1, int(share * len(x)))
    g = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn(x.shape[1], 128, generator=g).to(x.device, x.dtype)
    z = x @ proj
    picked = [int(torch.randint(len(x), (1,), generator=g))]
    dist = torch.cdist(z, z[picked[-1]][None]).squeeze(1)
    for _ in range(k - 1):
        i = int(torch.argmax(dist))
        picked.append(i)
        dist = torch.minimum(dist, torch.cdist(z, z[i][None]).squeeze(1))
    return x[picked]


@dataclass
class PatchCore:
    bank: Any
    grid: tuple[int, int]
    threshold: float = 0.0  # anomaly-map value above which a pixel counts as damaged

    @classmethod
    def fit(cls, normal: list[Any], share: float = 0.1, batch: int = 16) -> PatchCore:
        import torch

        parts, grid = [], (0, 0)
        for i in range(0, len(normal), batch):
            f, grid = features(normal[i : i + batch])
            parts.append(f.reshape(-1, f.shape[-1]).half())
        allf = torch.cat(parts)
        return cls(bank=coreset(allf.float(), share).half(), grid=grid)

    def save(self, path: Any) -> None:
        import torch

        torch.save({"bank": self.bank.cpu(), "grid": self.grid, "threshold": self.threshold}, path)

    @classmethod
    def load(cls, path: Any) -> PatchCore:
        import torch

        d = torch.load(path, map_location="cpu")
        _, dev = _backbone()
        return cls(bank=d["bank"].to(dev), grid=tuple(d["grid"]), threshold=d["threshold"])

    def score(self, image: Any) -> tuple[float, Any]:
        """(image score, anomaly map as an H x W numpy array at the image's own size)."""
        import torch
        import torch.nn.functional as F
        from torchvision.transforms.functional import gaussian_blur

        f, (h, w) = features([image])
        d = torch.cdist(f[0].half().float(), self.bank.float()).min(dim=1).values
        amap = d.reshape(1, 1, h, w)
        W, H = image.size
        amap = F.interpolate(amap, size=(H, W), mode="bilinear", align_corners=False)
        amap = gaussian_blur(amap, kernel_size=33, sigma=4.0)[0, 0]
        # Image score = the map's maximum, so "flagged" and "mask not empty" share one threshold.
        return float(amap.max()), amap.cpu().numpy()
