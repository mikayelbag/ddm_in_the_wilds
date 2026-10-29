"""DINOv2 ViT-S/14 features for the iWildCam cache rows (the dinov2 slot of cache/iwildcam_feat.npz).

build_iwildcam_cache.py now computes both backbones; this script fills the slot in an existing cache
without rebuilding it, so nothing else in the cache changes. Same model and preprocessing as the
ResNet-50 features: Resize 256, CenterCrop 224, ImageNet normalisation.

    python scripts/iwildcam_dinov2.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from paths import CACHE, DATA

IMG = DATA / "iwildcam_v2.0" / "img"
TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class Files(Dataset):
    def __init__(self, names):
        self.names = list(names)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        torch.set_num_threads(1)
        return TF(Image.open(IMG / self.names[i]).convert("RGB"))


meta = pd.read_csv(CACHE / "iwildcam_meta.csv")
dev = torch.device("cuda")
# weights from the local Hugging Face cache, so timm needs no hub client
WEIGHTS = next((Path.home() / ".cache" / "huggingface" / "hub" / "models--timm--vit_small_patch14_dinov2.lvd142m")
               .rglob("model.safetensors"))
vit = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224,
                        pretrained_cfg_overlay={"file": str(WEIGHTS)}).to(dev).eval()
t0, out = time.time(), []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    for b, x in enumerate(DataLoader(Files(meta["filename"]), batch_size=64, num_workers=8, pin_memory=True)):
        out.append(vit(x.to(dev, non_blocking=True)).float().cpu().numpy())
        if b % 50 == 0:
            print(f"  {b * 64}/{len(meta)} {time.time() - t0:.0f}s", flush=True)
D = np.vstack(out)
path = CACHE / "iwildcam_feat.npz"
with np.load(path, allow_pickle=True) as z:
    feat = {k: z[k] for k in z.files}
assert np.array_equal(feat["row"], meta["row"].to_numpy()), "meta rows differ from the feature cache"
feat["dinov2"] = D.astype(np.float16)
np.savez(path, **feat)
print(f"iwildcam_feat.npz: dinov2 slot = DINOv2 ViT-S/14 {D.shape}, {time.time() - t0:.0f}s")
