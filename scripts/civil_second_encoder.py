"""A second text encoder for CivilComments, in the slot the image benchmarks give DINOv2.

The image benchmarks carry two frozen backbones in cache/<key>_feat.npz, ResNet-50 (rn50) and
DINOv2 ViT-S/14 (dinov2). build_civil_cache.py fills both slots with all-MiniLM-L6-v2. This script
replaces the dinov2 slot with all-mpnet-base-v2, a different architecture trained on different
data, mean-pooled over the last layer like MiniLM, so the backbone robustness runs have a second
representation on the text benchmark too. Nothing else in the cache changes.

    python scripts/civil_second_encoder.py
"""
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from paths import CACHE, DATA

ENCODER = "sentence-transformers/all-mpnet-base-v2"
SRC = DATA / "civilcomments_v1.0" / "all_data_with_identities.csv"
META = CACHE / "civil_meta.csv"

meta = pd.read_csv(META)
text = pd.read_csv(SRC, usecols=["id", "comment_text"]).set_index("id")["comment_text"].fillna("").astype(str)
texts = text.loc[meta["id"]].tolist()

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(ENCODER)
enc = AutoModel.from_pretrained(ENCODER).to(dev).eval()


@torch.no_grad()
def encode(batch_texts, bs=128):
    out = []
    for i in range(0, len(batch_texts), bs):
        b = tok(batch_texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        h = enc(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
    return np.vstack(out).astype(np.float32)


t0 = time.time()
E = encode(texts)
path = CACHE / "civil_feat.npz"
with np.load(path, allow_pickle=True) as z:
    feat = {k: z[k] for k in z.files}
assert np.array_equal(feat["row"], meta["row"].to_numpy()), "meta rows differ from the feature cache"
feat["dinov2"] = E.astype(np.float16)
np.savez(path, **feat)
print(f"civil_feat.npz: dinov2 slot = {ENCODER} {E.shape}, {time.time() - t0:.0f}s")
