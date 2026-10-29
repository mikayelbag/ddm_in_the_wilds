"""fMoW (Functional Map of the World, RGB) as a stream benchmark in the RQ2/RQ3 cache format.

The WILDS release of FMoW is no longer downloadable; this builds from the fMoW-RGB baseline crops
(jbourcier/fmow-rgb-baseline on Hugging Face: the official train/val splits, 224 x 224 JPEGs and the
original metadata). The benchmark was added after the RQ3 method was fixed and is used only to
confirm it: nothing in the method or the protocol was chosen on it.

Domain = region (UN M49, from the country code, as FMoW-WILDS): Africa, Americas, Asia, Europe; Oceania
is too small for a stream domain. Unit = site (an fMoW sequence: every view of one location); order =
capture time. Stream pool: whole val-split sites, about 1.1 x CAP images per region. PRE (labelled
source units for uw): every other train-split site of the same four regions, at most PRE_PER_REGION
images each (split label "pre"). Deployed model: multinomial logistic probe on frozen ImageNet
ResNet-50 features, fitted on PROBE_ROWS train images from sites outside PRE. Features as for iWildCam:
rn50 pooled (2048) and DINOv2 ViT-S/14 (384) at Resize 256 / CenterCrop 224; layer1/layer2 channel
mean and std; physics_feats.feats on the raw image.

    python scripts/build_fmow_cache.py

Needs DATA/fmow/ with {train,val}-metadata.tar.gz (read without extracting) and
country_code_mapping.csv (alpha-3 -> region, lukes/ISO-3166-Countries-with-Regional-Codes); the
selected images are streamed out of the image archives into DATA/fmow/img/ without storing them.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import sys
import tarfile
import time
import urllib.request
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

WORK = DATA / "fmow"
URL = "https://huggingface.co/datasets/jbourcier/fmow-rgb-baseline/resolve/main/{split}-images.tar.gz"
KEY = "fmow"
REGIONS = ["Africa", "Americas", "Asia", "Europe"]
CAP = 3000
PRE_PER_REGION = 1500
PROBE_ROWS = 30000
rng = np.random.default_rng(0)
t0 = time.time()


# ------------------------------------------------------------------ metadata
def index(split):
    path = WORK / f"{split}_index.csv"
    if path.exists():
        return pd.read_csv(path)
    rows = []
    with tarfile.open(WORK / f"{split}-metadata.tar.gz", "r|gz") as tf:
        for m in tf:
            if not m.name.endswith("_rgb.json"):
                continue
            d = json.loads(tf.extractfile(m).read())
            rel = Path(m.name[2:] if m.name.startswith("./") else m.name)
            rows.append({"file": str(rel.with_suffix(".jpg")), "cls": rel.parts[1], "site": rel.parts[2],
                         "country": d["country_code"], "timestamp": d["timestamp"]})
    df = pd.DataFrame(rows).sort_values("file").reset_index(drop=True)
    # the official sample list leaves out the val split's false-detection crops (no image, no class)
    ids = set((WORK / "splits" / f"{split}.txt").read_text().split())
    df = df[df.file.str[:-4].isin(ids)].reset_index(drop=True)
    df.to_csv(path, index=False)
    return df


region_of = pd.read_csv(WORK / "country_code_mapping.csv").set_index("alpha-3")["region"].to_dict()
meta = pd.concat([index("train").assign(split="train"), index("val").assign(split="val")], ignore_index=True)
meta["region"] = meta["country"].map(region_of).fillna("Other")
meta["t"] = pd.to_datetime(meta["timestamp"], utc=True, format="mixed")
classes = sorted(meta["cls"].unique())
meta["y"] = meta["cls"].map({c: i for i, c in enumerate(classes)})
meta["uid"] = meta["split"] + "/" + meta["site"]       # sequence ids repeat across the two splits
print(f"metadata: {len(meta)} images, {meta.site.nunique()} sites, {len(classes)} classes {time.time() - t0:.0f}s",
      flush=True)

parts = []
ev = meta[meta.split == "val"]
for r in REGIONS:
    e = ev[ev.region == r]
    sizes = e.groupby("site").size()
    chosen, tot = [], 0
    for s in rng.permutation(sizes.index.to_numpy()):
        if tot >= 1.1 * CAP:
            break
        chosen.append(s); tot += sizes[s]
    parts.append(e[e.site.isin(chosen)])
tr = meta[meta.split == "train"]
pre_sites = []
for r in REGIONS:
    e = tr[tr.region == r]
    sizes = e.groupby("site").size()
    sites = rng.permutation(sizes.index.to_numpy())[::2]
    keep, tot = [], 0
    for s in sites:
        if tot + sizes[s] > PRE_PER_REGION and tot > 0:
            break
        keep.append(s); tot += sizes[s]
    pre_sites += keep
    parts.append(e[e.site.isin(keep)].assign(split="pre"))
cache = pd.concat(parts).sort_values(["region", "t", "file"], kind="stable").reset_index(drop=True)
# streams order a domain by unit id, then row: number the sites by first capture so that they
# arrive in capture order (the bare site name starts with the class and would sort by class)
first = {u: i for i, u in enumerate(pd.unique(cache.uid))}
cache["uid"] = [f"{u.split('/', 1)[0]}/{first[u]:05d}/{u.split('/', 1)[1]}" for u in cache.uid]
probe = tr[~tr.site.isin(pre_sites)]
probe = probe.iloc[rng.choice(len(probe), min(PROBE_ROWS, len(probe)), replace=False)]
print(f"cache rows {len(cache)} (pre {int((cache.split == 'pre').sum())}), probe rows {len(probe)}", flush=True)

# ------------------------------------------------------------------ stream the selected images out of the archives
img_dir = WORK / "img"
need = set(cache.file) | set(probe.file)
todo = {f for f in need if not (img_dir / f).exists()}
for split in ("val", "train"):
    want = {f for f in todo if f.startswith(split + "/")}
    if not want:
        continue
    print(f"streaming {split}-images.tar.gz for {len(want)} images ...", flush=True)
    with urllib.request.urlopen(URL.format(split=split)) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name in want:
                out = img_dir / name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(tf.extractfile(m).read())
                want.discard(name); todo.discard(name)
                if not want:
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
WEIGHTS = next((Path.home() / ".cache" / "huggingface" / "hub" / "models--timm--vit_small_patch14_dinov2.lvd142m")
               .rglob("model.safetensors"))
vit = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224,
                        pretrained_cfg_overlay={"file": str(WEIGHTS)}).to(dev).eval()


@torch.no_grad()
def run(names, physics):
    emb, dino, lay, phy = [], [], [], []
    for b, (x, ph) in enumerate(DataLoader(Files(names, physics), batch_size=64, num_workers=8, pin_memory=True)):
        if b % 50 == 0:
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


E, D, L, X = run(cache.file, True)
Ep, _, _, _ = run(probe.file, False)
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
ev_mask = split == "val"
print(f"probe error on stream rows {np.mean(pred[ev_mask] != y[ev_mask]):.3f} "
      f"(probe train acc {clf.score(sc.transform(Ep), probe.y):.3f})", flush=True)

# ------------------------------------------------------------------ write in the cache format
row = np.arange(len(cache))
domain = cache.region.map({r: i for i, r in enumerate(REGIONS)}).to_numpy().astype(np.int64)
unit = cache.uid.to_numpy().astype("<U48")
np.savez(CACHE / f"{KEY}_cache.npz", y=y, pred=pred.astype(np.int64), conf=conf.astype(np.float32),
         entropy=ent.astype(np.float32), margin=margin.astype(np.float32), emb=E.astype(np.float16),
         domain=domain, split=split, unit=unit, row=row)
np.savez(CACHE / f"{KEY}_feat.npz", rn50=E.astype(np.float16), dinov2=D.astype(np.float16), y=y,
         domain=domain, split=split, unit=unit, row=row)
np.savez(CACHE / f"{KEY}_phys.npz", X=X.astype(np.float32), names=np.array(PHYS_NAMES), row=row)
np.savez(CACHE / f"{KEY}_layers.npz", l1m=L[:, :256].astype(np.float16),
         l1s=L[:, 256:512].astype(np.float16), l2m=L[:, 512:1024].astype(np.float16),
         l2s=L[:, 1024:].astype(np.float16), row=row)
cache.assign(row=row)[["row", "file", "uid", "region", "country", "timestamp", "split", "y"]].to_csv(
    CACHE / f"{KEY}_meta.csv", index=False)
for i, r in enumerate(REGIONS):
    m = (domain == i) & ev_mask
    print(f"domain {i} ({r}): {m.sum()} stream rows, {len(np.unique(unit[m]))} sites, "
          f"probe error {np.mean(pred[m] != y[m]):.3f}", flush=True)
print(f"pre: {(split == 'pre').sum()} rows, {len(np.unique(unit[split == 'pre']))} sites; done {time.time() - t0:.0f}s",
      flush=True)
