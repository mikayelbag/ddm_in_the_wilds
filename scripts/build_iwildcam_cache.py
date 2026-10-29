"""iWildCam (WILDS v2.0) as a stream benchmark in the RQ2/RQ3 cache format.

Domain = camera location: the four out-of-distribution locations (val/test splits) with the most images
among those whose largest camera-day holds under MAX_DAY_SHARE of the location's images.
Unit = camera-day; order = capture time. Stream pool: whole camera-days, about 1.1 x CAP images per location.
PRE (labelled source units for uw): every other camera-day of the eight largest train locations, at most
PRE_PER_LOCATION images each (split label "pre"). Deployed model: multinomial logistic probe on frozen
ImageNet ResNet-50 features, fitted on PROBE_ROWS train images from the remaining train locations.
Features exactly as for Terra: rn50 pooled (2048) and DINOv2 ViT-S/14 (384) at Resize 256 / CenterCrop 224; layer1/layer2 channel
mean and std; physics_feats.feats on the raw image (proc = colour, dev = acquisition statistics).

    python scripts/build_iwildcam_cache.py
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet50_Weights, resnet50

sys.path.insert(0, str(Path(__file__).resolve().parent))
from physics_feats import feats as phys_feats, NAMES as PHYS_NAMES  # noqa: E402

from paths import CACHE, DATA  # noqa: E402

# iwildcam_v2.0.tar.gz of the WILDS release; metadata.csv extracted next to it, selected images under img/
ARCHIVE = DATA / "iwildcam_v2.0.tar.gz"
WORK = DATA / "iwildcam_v2.0"
KEY = "iwildcam"
CAP = 3000
MAX_DAY_SHARE = 0.25
N_DOMAINS = 4
PRE_LOCATIONS = 8
PRE_PER_LOCATION = 1000
PROBE_ROWS = 30000
rng = np.random.default_rng(0)
t0 = time.time()

meta = pd.read_csv(WORK / "metadata.csv", index_col=0)
meta["t"] = pd.to_datetime(meta["datetime"])
meta["day"] = meta["t"].dt.strftime("%Y-%m-%d")
ev = meta[meta.split.isin(["val", "test"])]
# burst locations (one camera-day holding a quarter or more of the images) carry almost no unit structure
size = ev.groupby("location_remapped").size()
top_day = ev.groupby(["location_remapped", "day"]).size().groupby(level=0).max()
locs = size[top_day / size < MAX_DAY_SHARE].sort_values(ascending=False).index[:N_DOMAINS].tolist()
print("stream locations:", locs, ev.groupby("location_remapped").size().loc[locs].to_dict(), flush=True)

parts = []
for l in locs:
    e = ev[ev.location_remapped == l]
    days = e.groupby("day").size()
    chosen, tot = [], 0
    for dd in rng.permutation(days.index.to_numpy()):
        if tot >= 1.1 * CAP:
            break
        chosen.append(dd); tot += days[dd]
    parts.append(e[e.day.isin(chosen)])
tr = meta[meta.split == "train"]
big = tr.groupby("location_remapped").size().sort_values(ascending=False).index[:PRE_LOCATIONS].tolist()
for l in big:
    e = tr[tr.location_remapped == l]
    days = sorted(e.day.unique())[::2]
    e = e[e.day.isin(days)]
    keep_days, tot = [], 0
    for dd in days:
        n = int((e.day == dd).sum())
        if tot + n > PRE_PER_LOCATION and tot > 0:
            break
        keep_days.append(dd); tot += n
    parts.append(e[e.day.isin(keep_days)].assign(split="pre"))
cache = pd.concat(parts).sort_values(["location_remapped", "t", "filename"], kind="stable")
probe = tr[~tr.location_remapped.isin(big)]
probe = probe.iloc[rng.choice(len(probe), min(PROBE_ROWS, len(probe)), replace=False)]
print(f"cache rows {len(cache)} (pre {int((cache.split == 'pre').sum())}), probe rows {len(probe)}", flush=True)

# ------------------------------------------------------------------ extract the selected images (one pass)
img_dir = WORK / "img"
img_dir.mkdir(exist_ok=True)
need = set(cache.filename) | set(probe.filename)
have = {p.name for p in img_dir.iterdir()}
todo = need - have
if todo:
    with tarfile.open(ARCHIVE, "r|gz") as tf:
        for m in tf:
            name = m.name.rsplit("/", 1)[-1]
            if name in todo:
                f = tf.extractfile(m)
                (img_dir / name).write_bytes(f.read())
                todo.discard(name)
                if not todo:
                    break
print(f"images ready ({len(need)}; missing {len(todo)}) {time.time() - t0:.0f}s", flush=True)
assert not todo

# ------------------------------------------------------------------ features
TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class Files(Dataset):
    def __init__(self, names, physics):
        self.names, self.physics = list(names), physics

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        img = Image.open(img_dir / self.names[i]).convert("RGB")
        if self.physics:
            f = phys_feats(img)
            ph = torch.tensor([f[k] for k in PHYS_NAMES], dtype=torch.float64)
        else:
            ph = torch.zeros(1, dtype=torch.float64)
        return TF(img), ph


dev = torch.device("cuda")
cnn = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
cnn.fc = torch.nn.Identity()
cnn = cnn.to(dev, memory_format=torch.channels_last).eval()
hooks = {}
for i in (1, 2):
    getattr(cnn, f"layer{i}").register_forward_hook(lambda m, a, o, i=i: hooks.__setitem__(i, o))
# second backbone, as features.py gives the other image benchmarks; weights from the local Hugging Face cache
WEIGHTS = next((Path.home() / ".cache" / "huggingface" / "hub" / "models--timm--vit_small_patch14_dinov2.lvd142m")
               .rglob("model.safetensors"))
vit = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224,
                        pretrained_cfg_overlay={"file": str(WEIGHTS)}).to(dev).eval()


@torch.no_grad()
def run(names, physics):
    emb, dino, lay, phy = [], [], [], []
    for b, (x, ph) in enumerate(DataLoader(Files(names, physics), batch_size=64, num_workers=15, pin_memory=True)):
        if b % 20 == 0:
            print(f"  {b * 64}/{len(names)} {time.time() - t0:.0f}s", flush=True)
        with torch.autocast("cuda", dtype=torch.float16):
            x = x.to(dev, non_blocking=True)
            z = cnn(x.to(memory_format=torch.channels_last))
            dino.append(vit(x).float().cpu().numpy())
        emb.append(z.float().cpu().numpy())
        f1, f2 = hooks[1].float(), hooks[2].float()
        lay.append(torch.cat([f1.mean((2, 3)), f1.std((2, 3)), f2.mean((2, 3)), f2.std((2, 3))], 1).cpu().numpy())
        phy.append(ph.numpy())
    return np.vstack(emb), np.vstack(dino), np.vstack(lay), np.vstack(phy)


E, D, L, X = run(cache.filename, True)
Ep, _, _, _ = run(probe.filename, False)
print(f"features {time.time() - t0:.0f}s", flush=True)

# ------------------------------------------------------------------ deployed model (probe)
sc = StandardScaler().fit(Ep)
clf = LogisticRegression(C=0.05, max_iter=500).fit(sc.transform(Ep), probe.y.to_numpy())
P = clf.predict_proba(sc.transform(E))
pred = clf.classes_[P.argmax(1)]
conf = P.max(1)
ent = -(P * np.log(P + 1e-12)).sum(1)
srt = np.sort(P, 1)
margin = srt[:, -1] - srt[:, -2]
y = cache.y.to_numpy().astype(np.int64)
split = cache.split.to_numpy().astype("<U9")
ev_mask = np.isin(split, ["val", "test"])
print(f"probe error on stream rows {np.mean(pred[ev_mask] != y[ev_mask]):.3f} "
      f"(probe train acc {clf.score(sc.transform(Ep), probe.y):.3f})", flush=True)

# ------------------------------------------------------------------ write in the cache format
row = np.arange(len(cache))
domain = cache.location_remapped.map({l: i for i, l in enumerate(locs + big)}).to_numpy().astype(np.int64)
unit = (cache.location_remapped.astype(str) + "_" + cache.day).to_numpy().astype("<U16")
for cache_dir in (CACHE,):
    np.savez(cache_dir / f"{KEY}_cache.npz", y=y, pred=pred.astype(np.int64), conf=conf.astype(np.float32),
             entropy=ent.astype(np.float32), margin=margin.astype(np.float32), emb=E.astype(np.float16),
             domain=domain, split=split, unit=unit, row=row)
    np.savez(cache_dir / f"{KEY}_feat.npz", rn50=E.astype(np.float16), dinov2=D.astype(np.float16), y=y,
             domain=domain, split=split, unit=unit, row=row)
np.savez(CACHE / f"{KEY}_phys.npz", X=X.astype(np.float32), names=np.array(PHYS_NAMES), row=row)
np.savez(CACHE / f"{KEY}_layers.npz", l1m=L[:, :256].astype(np.float16),
         l1s=L[:, 256:512].astype(np.float16), l2m=L[:, 512:1024].astype(np.float16),
         l2s=L[:, 1024:].astype(np.float16), row=row)
cache.assign(row=row)[["row", "filename", "location_remapped", "datetime", "day", "split", "y"]].to_csv(
    CACHE / f"{KEY}_meta.csv", index=False)
for i, l in enumerate(locs):
    m = (domain == i) & ev_mask
    print(f"domain {i} (location {l}): {m.sum()} stream rows, {len(np.unique(unit[m]))} camera-days, "
          f"probe error {np.mean(pred[m] != y[m]):.3f}", flush=True)
print(f"pre: {(split == 'pre').sum()} rows, {len(np.unique(np.char.add(domain[split == 'pre'].astype(str), unit[split == 'pre'])))} "
      f"camera-days; done {time.time() - t0:.0f}s", flush=True)
