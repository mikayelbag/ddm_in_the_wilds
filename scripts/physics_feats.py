"""Network-free acquisition features per raw image (no resize, no model).

Model x = A_m(s) + n_m. Natural-scene statistics are close to content-invariant, so departures
estimate the recording device. Groups (column names in NAMES):
  dev  : noise level (Donoho MAD of finest diagonal wavelet, per channel; Immerkaer), noise
         cross-channel correlation (demosaicing), radial power-spectrum band shares and slope,
         wavelet scale-energy ratios, finest-band kurtosis, MSCN shape stats, 8x8 blockiness,
         clipping fractions
  proc : mean / std per channel, colourfulness (stain, white balance, exposure)
Same row order as cache/<key>_cache.npz.
    python physics_feats.py camelyon17
Writes cache/<key>_phys.npz
"""
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, convolve
from scipy.stats import kurtosis
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import WildsRows  # noqa: E402
from cache_predictions import PARTS  # noqa: E402
from paths import CACHE as OUT, load_cache  # noqa: E402


def haar(x):
    a = x[0::2, 0::2]; b = x[0::2, 1::2]; c = x[1::2, 0::2]; d = x[1::2, 1::2]
    n = min(a.shape[0], b.shape[0], c.shape[0], d.shape[0]), min(a.shape[1], b.shape[1], c.shape[1], d.shape[1])
    a, b, c, d = (z[:n[0], :n[1]] for z in (a, b, c, d))
    return (a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2


def mad(v):
    return np.median(np.abs(v - np.median(v))) / 0.6745


IMM = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], float)


def feats(img):
    x = np.asarray(img, dtype=np.float64)[..., :3] / 255.0
    H, W = x.shape[:2]
    if H % 2: x = x[:-1]
    if W % 2: x = x[:, :-1]
    g = x @ np.array([0.299, 0.587, 0.114])
    f = {}
    # noise
    hh = []
    for k, ch in enumerate("rgb"):
        _, _, _, d = haar(x[..., k]); hh.append(d.ravel()); f[f"dev_sig_{ch}"] = np.log(np.abs(d).mean() + 1e-5)
    hh = np.array(hh)
    cc = np.corrcoef(hh)
    f["dev_ncorr_rg"], f["dev_ncorr_gb"], f["dev_ncorr_rb"] = cc[0, 1], cc[1, 2], cc[0, 2]
    r = convolve(g, IMM)[1:-1, 1:-1]
    f["dev_immerkaer"] = np.log(np.sqrt(np.pi / 2) * np.abs(r).mean() / 6 + 1e-5)
    # flat-region noise: lowest decile of local std of residual
    loc = np.sqrt(gaussian_filter(r ** 2, 3))
    f["dev_flatnoise"] = np.log(np.quantile(loc, 0.1) + 1e-5)
    # wavelet scale energies
    a = g; en = []
    for s in range(3):
        a, h, v, d = haar(a)
        en.append(np.log(np.mean(h ** 2) + np.mean(v ** 2) + np.mean(d ** 2) + 1e-10))
        if s == 0:
            f["dev_kurt1"] = np.log(kurtosis(np.r_[h.ravel(), v.ravel()]) + 3.5)
            f["dev_hv_aniso"] = np.log((np.mean(h ** 2) + 1e-10) / (np.mean(v ** 2) + 1e-10))
            f["dev_diag_ratio"] = np.log((np.mean(d ** 2) + 1e-10) / (np.mean(h ** 2) + np.mean(v ** 2) + 1e-10))
        if min(a.shape) < 8:
            break
    while len(en) < 3:
        en.append(en[-1])
    f["dev_e12"], f["dev_e23"] = en[0] - en[1], en[1] - en[2]
    # radial power spectrum (windowed), band shares and slope
    w = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    P = np.abs(np.fft.fftshift(np.fft.fft2((g - g.mean()) * w))) ** 2
    yy, xx = np.indices(P.shape)
    rr = np.hypot((yy - P.shape[0] / 2) / P.shape[0], (xx - P.shape[1] / 2) / P.shape[1])
    edges = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
    tot = P[(rr >= edges[0]) & (rr < edges[-1])].sum() + 1e-12
    for i in range(len(edges) - 1):
        f[f"dev_band{i}"] = np.log(P[(rr >= edges[i]) & (rr < edges[i + 1])].sum() / tot + 1e-12)
    m = (rr > 0.03) & (rr < 0.45)
    f["dev_slope"] = np.polyfit(np.log(rr[m]), np.log(P[m] + 1e-12), 1)[0]
    # MSCN (BRISQUE-style)
    mu = gaussian_filter(g, 7 / 6); sd = np.sqrt(np.abs(gaussian_filter(g * g, 7 / 6) - mu * mu))
    mscn = (g - mu) / (sd + 1 / 255)
    f["dev_mscn_var"] = np.log(mscn.var() + 1e-8)
    f["dev_mscn_kurt"] = np.log(kurtosis(mscn.ravel()) + 3.5)
    pr = (mscn[:, :-1] * mscn[:, 1:]).ravel()
    f["dev_mscn_hprod"] = pr.mean()
    # 8x8 blockiness (JPEG grid)
    dh = np.abs(np.diff(g, axis=1)).mean(0); dv = np.abs(np.diff(g, axis=0)).mean(1)
    def blk(d):
        idx = np.arange(len(d)); on = d[(idx % 8) == 7].mean(); off = d[(idx % 8) != 7].mean()
        return np.log((on + 1e-6) / (off + 1e-6))
    f["dev_block_h"], f["dev_block_v"] = blk(dh), blk(dv)
    f["dev_clip_lo"] = np.mean(g <= 1 / 255); f["dev_clip_hi"] = np.mean(g >= 254 / 255)
    # process (stain / white balance / exposure)
    for k, ch in enumerate("rgb"):
        f[f"proc_mean_{ch}"] = x[..., k].mean(); f[f"proc_std_{ch}"] = x[..., k].std()
    rg = x[..., 0] - x[..., 1]; yb = (x[..., 0] + x[..., 1]) / 2 - x[..., 2]
    f["proc_colorful"] = np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())
    return f


NAMES = list(feats(np.random.default_rng(0).integers(0, 255, (96, 96, 3)).astype(np.uint8)).keys())


def tf(img):
    v = feats(img)
    return torch.tensor([v[k] for k in NAMES], dtype=torch.float64)


def main(key):
    if key in ("camelyon17", "rxrx1"):
        parts = [(key, WildsRows(key, load_cache(key)["row"], tf))]
    else:
        parts = [(s, ds) for s, _d, ds in PARTS[key]()]
        for _, ds in parts:
            ds.transform = tf
    out = []
    for name, ds in parts:
        print(name, len(ds), flush=True)
        for xb, _, _ in DataLoader(ds, batch_size=64, num_workers=14):
            out.append(xb.numpy())
    X = np.concatenate(out)
    c = load_cache(key)
    assert len(X) == len(c["y"])
    np.savez(OUT / f"{key}_phys.npz", X=X, names=np.array(NAMES), row=c["row"])
    print("wrote", X.shape, "nan", np.isnan(X).sum(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
