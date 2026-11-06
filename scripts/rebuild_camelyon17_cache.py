"""Rebuild the Camelyon17 cache with the checkpoint's input size.

The WILDS ERM DenseNet-121 was trained on patches resized to 224 pixels; the release stores them
at 96. The first cache ran the network on the 96-pixel patches and so reported an accuracy far below
the checkpoint's own log. This script keeps the cached rows and their order and replaces every
model output.

Reports accuracy per split and per hospital against the run directory's *_eval.csv files (the log is
over whole splits, the cache over a sample of at most 4,000 patches per hospital).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import wilds
from torch.utils.data import DataLoader, Subset
from torchvision.models import densenet121

from paths import CACHE, DATA, ROOT

IMAGE = 224
BATCH = 64
LOG_EPOCH = 1
RUN = Path(os.environ.get("WILDS_ERM_RUN", ROOT.parent / "models" / "wilds_erm_seed0"))
TRANSFORM = T.Compose([T.Resize((IMAGE, IMAGE)), T.ToTensor(),
                       T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def load_model():
    checkpoint = torch.load(RUN / "best_model.pth", map_location="cpu", weights_only=False)
    state = {k[len("model."):]: v for k, v in checkpoint["algorithm"].items() if k.startswith("model.")}
    model = densenet121(weights=None)
    model.classifier = nn.Linear(1024, 2)
    model.load_state_dict(state)
    print(f"checkpoint epoch {checkpoint['epoch']}, best val {checkpoint['best_val_metric']:.6f}")
    return model.cuda().eval()


def main():
    path = CACHE / "camelyon17_cache.npz"
    with np.load(path, allow_pickle=True) as z:
        old = {k: z[k] for k in z.files}
    dataset = wilds.get_dataset("camelyon17", root_dir=str(DATA), download=False)
    dataset.transform = None
    full = dataset.get_subset("train", transform=TRANSFORM, frac=1.0)
    full.indices = np.arange(len(dataset))             # every row of the release, cached row = index
    loader = DataLoader(Subset(full, old["row"].tolist()), batch_size=BATCH, shuffle=False, num_workers=8,
                        pin_memory=True)
    model = load_model()
    out = {k: [] for k in ("y", "pred", "conf", "entropy", "margin", "emb")}
    with torch.no_grad():
        for x, y, _ in loader:
            f = F.adaptive_avg_pool2d(F.relu(model.features(x.cuda(non_blocking=True))), (1, 1)).flatten(1)
            p = model.classifier(f).float().softmax(1)
            top = p.topk(2, dim=1).values
            out["y"].append(y.numpy())
            out["pred"].append(p.argmax(1).cpu().numpy())
            out["conf"].append(top[:, 0].cpu().numpy())
            out["margin"].append((top[:, 0] - top[:, 1]).cpu().numpy())
            out["entropy"].append((-(p * (p + 1e-12).log()).sum(1)).cpu().numpy())
            out["emb"].append(f.half().cpu().numpy())
    new = dict(old)
    new.update({k: np.concatenate(v) for k, v in out.items()})
    assert np.array_equal(new["y"], old["y"]), "labels moved: the rows are not the cached rows"
    np.savez_compressed(path, **new)

    err_old = (old["pred"] != old["y"]); err_new = (new["pred"] != new["y"])
    frame = pd.DataFrame({"split": old["split"], "domain": old["domain"], "old": err_old, "new": err_new})
    print(frame.groupby(["split", "domain"])[["old", "new"]].mean().round(4).to_string())
    print("predicted tumour rate by split, true rate:")
    print(pd.DataFrame({"split": old["split"], "pred": new["pred"], "y": new["y"]}).groupby("split").mean().round(3))
    for split in ("id_val", "val", "test"):
        log = pd.read_csv(RUN / f"{split}_eval.csv").set_index("epoch").loc[LOG_EPOCH]
        print(f"{split:7s} cache accuracy {1 - err_new[old['split'] == split].mean():.4f}   log {log['acc_avg']:.4f}")


if __name__ == "__main__":
    main()
