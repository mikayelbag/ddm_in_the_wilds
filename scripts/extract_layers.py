"""RN50 (ImageNet V2, frozen) per-layer channel statistics: spatial mean and std of every
channel after layer1..layer4 (style statistics, Gatys/AdaIN). Same rows as the cache.
    python extract_layers.py camelyon17   -> cache/<key>_layers.npz  (l1m,l1s,...,l4m,l4s fp16)
"""
import os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_backbones, parts_for  # noqa: E402
from paths import CACHE, load_cache  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

def main(key):
    dev = torch.device("cuda"); cnn = build_backbones(dev)["rn50"]
    feats = {}
    for i in range(1, 5):
        getattr(cnn, f"layer{i}").register_forward_hook(lambda m, a, o, i=i: feats.__setitem__(i, o))
    out = {f"l{i}{s}": [] for i in range(1, 5) for s in "ms"}
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for name, ds in parts_for(key):
            print(name, len(ds), flush=True)
            for x, _, _ in DataLoader(ds, batch_size=64, num_workers=12, pin_memory=True):
                cnn(x.to(dev, non_blocking=True).to(memory_format=torch.channels_last))
                for i in range(1, 5):
                    f = feats[i].float()
                    out[f"l{i}m"].append(f.mean((2, 3)).half().cpu().numpy())
                    out[f"l{i}s"].append(f.std((2, 3)).half().cpu().numpy())
    cols = {k: np.concatenate(v) for k, v in out.items()}
    c = load_cache(key); assert len(cols["l1m"]) == len(c["y"])
    np.savez(CACHE / f"{key}_layers.npz", **cols, row=c["row"])
    print("wrote", f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
