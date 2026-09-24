"""Run a trained backbone over every split and cache what the detectors need.

The cache is the interface between the model and the rest of the study: nothing
downstream reloads images. It carries the same fields as the Camelyon17 and RxRx1
caches, so streams.py reads all three benchmarks the same way.

Fields: y, pred, conf, entropy, margin, emb, domain, split, unit, row.
`unit` is the grouping the release records - a camera-day for Terra Incognita -
and `row` indexes back into the release's own listing.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet50

from benchmarks import (TERRA_LOCATIONS, TERRA_SOURCE, TerraSplit,
                        eval_transform)
from paths import CACHE, MODELS

BATCH = 96
WORKERS = 10


def terra_parts():
    """The source camera's three splits, then each held-out camera whole.

    Unlike the other two, train is cached as well. Terra Incognita is small enough
    that the cost is minutes, and a frozen-feature head has to be fitted somewhere
    that is not the stream.
    """
    for split in ["train", "id_val", "id_test"]:
        yield split, TERRA_LOCATIONS.index(TERRA_SOURCE), TerraSplit(split, eval_transform())
    for location in TERRA_LOCATIONS:
        if location == TERRA_SOURCE:
            continue
        yield "test", TERRA_LOCATIONS.index(location), TerraSplit(
            "test", eval_transform(), location=location)


PARTS = {"terra": terra_parts}
CLASSES = {"terra": 10}


def load_model(key, device):
    checkpoint = torch.load(MODELS / f"{key}_resnet50.pt", map_location="cpu")
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, CLASSES[key])
    model.load_state_dict(checkpoint["state_dict"])
    print(f"{key}: epoch {checkpoint['epoch']}, "
          f"selection accuracy {checkpoint['selection_accuracy']:.4f}", flush=True)
    return model.to(device, memory_format=torch.channels_last).eval()


def run_part(model, dataset, device):
    """Predictions, confidence summaries and penultimate features for one split."""
    features = {}
    handle = model.avgpool.register_forward_hook(
        lambda _m, _i, out: features.__setitem__("x", out.flatten(1)))
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False,
                        num_workers=WORKERS, pin_memory=True)
    out = {k: [] for k in ["y", "pred", "conf", "entropy", "margin", "emb", "row"]}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for images, labels, rows in loader:
            images = images.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            probability = model(images).float().softmax(1)
            top = probability.topk(2, dim=1).values
            out["y"].append(labels.numpy())
            out["row"].append(rows.numpy())
            out["pred"].append(probability.argmax(1).cpu().numpy())
            out["conf"].append(top[:, 0].cpu().numpy())
            out["margin"].append((top[:, 0] - top[:, 1]).cpu().numpy())
            out["entropy"].append(
                -(probability * (probability + 1e-12).log()).sum(1).cpu().numpy())
            out["emb"].append(features["x"].half().cpu().numpy())
    handle.remove()
    return {k: np.concatenate(v) for k, v in out.items()}


def main(key):
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    model = load_model(key, device)

    columns = {k: [] for k in ["y", "pred", "conf", "entropy", "margin", "emb",
                               "domain", "split", "unit", "row"]}
    for split, domain, dataset in PARTS[key]():
        part = run_part(model, dataset, device)
        n = len(part["y"])
        groups = np.full(n, domain)
        for k, v in part.items():
            columns[k].append(v)
        columns["domain"].append(np.asarray(groups, dtype=np.int64))
        columns["split"].append(np.full(n, split))
        columns["unit"].append(np.asarray(dataset.units))
        print(f"  {split:8s} n={n:6d}  accuracy {(part['pred'] == part['y']).mean():.4f}",
              flush=True)

    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{key}_cache.npz"
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in columns.items()})
    print(f"wrote {path} ({path.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=sorted(PARTS))
    main(parser.parse_args().key)
