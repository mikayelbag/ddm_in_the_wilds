"""Frozen features from a CNN and a transformer over exactly the same images.

RQ2 asks whether the architecture a detector sits behind changes what the detector can see. To
answer that, architecture has to be the only thing that differs, and fine-tuned models cannot give
that: two of the five benchmarks came with someone else's checkpoint, the other three were trained
here, and a 6 GB card cannot fine-tune a second architecture on RxRx1 in any reasonable time. So
both arms are frozen backbones with a linear head on top. The backbones never see the benchmark,
the head is the only thing fitted, and the recipe is identical on both sides.

    python scripts/features.py camelyon17

Writes cache/<key>_feat.npz: rn50 and dinov2 feature blocks plus the label, domain, split, unit
and row columns, in the same row order as cache/<key>_cache.npz so every result lines up with the
fine-tuned model's.
"""
import argparse
import time

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50

from benchmarks import eval_transform
from cache_predictions import PARTS
from paths import CACHE, DATA, load_cache

BATCH = 64
WORKERS = 8

# ImageNet supervised against self-supervised DINOv2, both at 224 pixels. DINOv2 uses 14-pixel
# patches, so 224 is a whole number of patches and neither model is being run off-resolution.
IMAGE = 224


def build_backbones(device):
    cnn = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    cnn.fc = torch.nn.Identity()
    vit = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                            num_classes=0, img_size=IMAGE)
    cnn = cnn.to(device, memory_format=torch.channels_last).eval()
    vit = vit.to(device).eval()
    for model in (cnn, vit):
        for p in model.parameters():
            p.requires_grad_(False)
    return {"rn50": cnn, "dinov2": vit}


class WildsRows(Dataset):
    """Specific rows of a WILDS dataset, in the order given.

    Camelyon17 and RxRx1 were cached as a capped sample rather than whole, and RQ2 has to read the
    same sample the rest of the study did, so the rows come from the existing cache rather than
    from the release.
    """

    def __init__(self, key, rows, transform):
        from wilds import get_dataset
        name = {"camelyon17": "camelyon17", "rxrx1": "rxrx1"}[key]
        self.dataset = get_dataset(dataset=name, root_dir=str(DATA), download=False)
        self.rows = np.asarray(rows)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        return self.transform(self.dataset.get_input(r).convert("RGB")), \
            int(self.dataset.y_array[r]), r


def parts_for(key):
    """(name, dataset) pairs covering the cached rows in cached order."""
    if key in ("camelyon17", "rxrx1"):
        cache = load_cache(key)
        return [(key, WildsRows(key, cache["row"], eval_transform()))]
    return [(split, dataset) for split, _domain, dataset in PARTS[key]()]


def embed(models, dataset, device):
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False, num_workers=WORKERS,
                        pin_memory=True)
    out = {name: [] for name in models}
    started, seen = time.time(), 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for images, _labels, _rows in loader:
            images = images.to(device, non_blocking=True)
            out["rn50"].append(
                models["rn50"](images.to(memory_format=torch.channels_last)).float().half().cpu().numpy())
            out["dinov2"].append(models["dinov2"](images).float().half().cpu().numpy())
            seen += len(images)
            if seen % (BATCH * 100) == 0:
                rate = seen / (time.time() - started)
                print(f"    {seen}/{len(dataset)}  {rate:.0f} img/s", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def main(key):
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    models = build_backbones(device)
    cache = load_cache(key)

    blocks = {"rn50": [], "dinov2": []}
    for name, dataset in parts_for(key):
        print(f"  {name}: {len(dataset)} images", flush=True)
        got = embed(models, dataset, device)
        for k in blocks:
            blocks[k].append(got[k])

    columns = {k: np.concatenate(v) for k, v in blocks.items()}
    n = len(columns["rn50"])
    if n != len(cache["y"]):
        raise RuntimeError(f"{key}: embedded {n} rows but the cache holds {len(cache['y'])}")
    for field in ["y", "domain", "split", "unit", "row"]:
        columns[field] = cache[field]

    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{key}_feat.npz"
    np.savez(path, **columns)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB), "
          f"rn50 {columns['rn50'].shape}, dinov2 {columns['dinov2'].shape}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["camelyon17", "rxrx1", "terra"])
    main(parser.parse_args().key)
