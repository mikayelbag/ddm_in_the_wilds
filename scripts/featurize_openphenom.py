"""OpenPhenom (ViT-MAE) embeddings for the RxRx1 images already in the cache.

OpenPhenom's loading code is not vendored here. Clone it and put it on PYTHONPATH:

    git clone https://github.com/recursionpharma/maes_microscopy
    pip install -e maes_microscopy

The weights carry a non-commercial licence from Recursion; check it before use.
Writes cache/rxrx1_openphenom_emb.npz with rows aligned to rxrx1_cache.npz.
"""
import csv

import numpy as np
import torch
from huggingface_mae import MAEModel
from PIL import Image

from paths import CACHE, DATA, load_cache

BATCH = 64
SIZE = 256

cache = load_cache("rxrx1")
rows = cache["row"].astype(int)
meta = list(csv.DictReader(open(DATA / "rxrx1_v1.0" / "metadata.csv")))


def image_path(row):
    m = meta[row]
    return DATA / "rxrx1_v1.0" / "images" / m["experiment"] / f"Plate{m['plate']}" / f"{m['well']}_s{m['site']}.png"


def load(path):
    """RGB resized to 256, padded to the 4 channels the model expects."""
    a = np.asarray(Image.open(path).convert("RGB").resize((SIZE, SIZE)), dtype=np.uint8)
    a = np.transpose(a, (2, 0, 1))
    return np.concatenate([a, np.zeros((1, SIZE, SIZE), dtype=np.uint8)], 0)


model = MAEModel.from_pretrained("recursionpharma/OpenPhenom").eval().cuda()
model.return_channelwise_embeddings = False

paths = [image_path(r) for r in rows]
out = np.zeros((len(paths), 384), np.float32)
for i in range(0, len(paths), BATCH):
    batch = torch.from_numpy(np.stack([load(p) for p in paths[i:i + BATCH]])).cuda()
    with torch.no_grad():
        out[i:i + BATCH] = model.predict(batch).float().cpu().numpy()
    if i % (BATCH * 20) == 0:
        print(f"{i}/{len(paths)}", flush=True)

np.savez(CACHE / "rxrx1_openphenom_emb.npz", emb=out, row=rows)
print(f"wrote {CACHE / 'rxrx1_openphenom_emb.npz'} {out.shape}")
