"""Fit one linear head per architecture and write the error stream it produces.

features.py froze two backbones over the same images. This puts the same head on both and writes
the result in the cache schema the stream code already reads, so cache/<key>_rn50_cache.npz and
cache/<key>_dinov2_cache.npz can be dropped into every experiment the fine-tuned models go
through. Head capacity, optimiser, schedule, regularisation and the rows fitted on are identical
across the two arms; the features are the only difference.

    python scripts/probe_heads.py terra

Where the head is fitted matters. Terra Incognita publishes a training split that no
stream reads, so the head uses that. Camelyon17 and RxRx1 were only ever cached from splits
the streams do read, so half of the in-distribution split is taken for fitting and marked
`probe_fit`, which no stream selects. That half is cut by block - by slide, by plate - so the
stream keeps whole blocks rather than a thinned sample of every block, which is the property
the whole study turns on.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn

from paths import CACHE

SEED = 0
EPOCHS = 60
BATCH = 1024
LR = 1e-3
WEIGHT_DECAY = 1e-4
HOLDOUT = 0.1

CLASSES = {"camelyon17": 2, "rxrx1": 1139, "terra": 10}
ARCHITECTURES = ["rn50", "dinov2"]

# Which split the head is fitted on, and how the fitting half is carved out of it.
FIT_SPLIT = {"camelyon17": "id_val", "rxrx1": "id_test", "terra": "train"}
FIT_WHOLE = {"terra"}


def fit_mask(key, data):
    """Boolean mask over all rows: True where the head is allowed to look."""
    candidate = data["split"] == FIT_SPLIT[key]
    if key in FIT_WHOLE:
        return candidate
    rng = np.random.default_rng(SEED)
    units = np.unique(data["unit"][candidate])
    chosen_units = set(rng.permutation(units)[:len(units) // 2])
    chosen = np.flatnonzero(candidate & np.isin(data["unit"], list(chosen_units)))
    mask = np.zeros(len(candidate), bool)
    mask[chosen] = True
    return mask


def train_head(features, labels, n_classes, device):
    """Linear softmax head, selected on a held-out tenth of the fitting rows."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(labels))
    cut = int(len(order) * HOLDOUT)
    val, fit = order[:cut], order[cut:]

    x = torch.from_numpy(features).float()
    mean, std = x[fit].mean(0), x[fit].std(0).clamp_min(1e-6)
    x = ((x - mean) / std).to(device)
    y = torch.from_numpy(labels).long().to(device)

    head = nn.Linear(x.shape[1], n_classes).to(device)
    optimiser = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best, best_state = -1.0, None
    for _epoch in range(EPOCHS):
        head.train()
        for start in range(0, len(fit), BATCH):
            idx = torch.from_numpy(fit[start:start + BATCH]).to(device)
            optimiser.zero_grad(set_to_none=True)
            criterion(head(x[idx]), y[idx]).backward()
            optimiser.step()
        schedule.step()
        head.eval()
        with torch.no_grad():
            score = float((head(x[val]).argmax(1) == y[val]).float().mean())
        if score > best:
            best = score
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head.eval(), mean.to(device), std.to(device), best


def predict(head, features, mean, std, device):
    out = {k: [] for k in ["pred", "conf", "entropy", "margin"]}
    x = torch.from_numpy(features).float()
    with torch.no_grad():
        for start in range(0, len(x), 4096):
            chunk = ((x[start:start + 4096].to(device)) - mean) / std
            probability = head(chunk).softmax(1)
            top = probability.topk(2, dim=1).values
            out["pred"].append(probability.argmax(1).cpu().numpy())
            out["conf"].append(top[:, 0].cpu().numpy())
            out["margin"].append((top[:, 0] - top[:, 1]).cpu().numpy())
            out["entropy"].append(
                -(probability * (probability + 1e-12).log()).sum(1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main(key):
    device = torch.device("cuda")
    data = np.load(CACHE / f"{key}_feat.npz", allow_pickle=True)
    fit = fit_mask(key, data)
    labels = data["y"]
    print(f"{key}: {fit.sum()} rows fit the head, {len(labels) - fit.sum()} left for the streams")

    split = data["split"].astype(object).copy()
    split[fit] = "probe_fit"

    for architecture in ARCHITECTURES:
        features = data[architecture].astype(np.float32)
        head, mean, std, selection = train_head(
            features[fit], labels[fit], CLASSES[key], device)
        got = predict(head, features, mean, std, device)
        correct = got["pred"] == labels
        print(f"  {architecture:7s} dim {features.shape[1]:5d}  head selection {selection:.4f}")
        for name in np.unique(split):
            m = split == name
            print(f"      {name:10s} n={int(m.sum()):6d}  accuracy {correct[m].mean():.4f}")

        columns = {"y": labels, "domain": data["domain"], "split": split.astype(str),
                   "unit": data["unit"], "row": data["row"], **got}
        path = CACHE / f"{key}_{architecture}_cache.npz"
        np.savez_compressed(path, **columns)
        print(f"      wrote {path.name} ({path.stat().st_size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=sorted(CLASSES))
    main(parser.parse_args().key)
