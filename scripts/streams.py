import numpy as np
import pandas as pd

from paths import DATA, load_cache

REF_SIZE = 1500

SEEN = {
    "camelyon17": lambda s: s["split"] == "id_val",
    "rxrx1": lambda s: s["split"] == "id_test",
    "terra": lambda s: s["split"] == "id_test",
}

UNSEEN = {
    "camelyon17": lambda s: np.isin(s["split"], ["val", "test"]),
    "rxrx1": lambda s: np.isin(s["split"], ["val", "test"]),
    "terra": lambda s: s["split"] == "test",
}

BLOCK_NAME = {"camelyon17": "slide", "rxrx1": "plate", "terra": "camera-day",
              "civil": "article", "iwildcam": "camera-day", "fmow": "site"}
DOMAIN_NAME = {"camelyon17": "hospital", "rxrx1": "experiment", "terra": "camera",
               "civil": "publication", "iwildcam": "camera", "fmow": "region"}

REF_SIZES = {"terra": 500}

ACQUISITION_ORDERED = ["camelyon17", "rxrx1", "terra"]

BENCHMARKS = ["camelyon17", "rxrx1", "terra"]

ARCHITECTURES = ["rn50", "dinov2"]
BASE = {b: b for b in BENCHMARKS}


def _register_architecture_variants():
    for benchmark in BENCHMARKS:
        for architecture in ARCHITECTURES:
            key = f"{benchmark}_{architecture}"
            BASE[key] = benchmark
            SEEN[key] = SEEN[benchmark]
            UNSEEN[key] = UNSEEN[benchmark]
            BLOCK_NAME[key] = BLOCK_NAME[benchmark]
            DOMAIN_NAME[key] = DOMAIN_NAME[benchmark]
            if benchmark in REF_SIZES:
                REF_SIZES[key] = REF_SIZES[benchmark]
            if benchmark in ACQUISITION_ORDERED:
                ACQUISITION_ORDERED.append(key)


_register_architecture_variants()


def ref_size_for(key):
    return REF_SIZES.get(key, REF_SIZE)


def acquisition_order(key, cache=None):
    c = cache if cache is not None else load_cache(key)
    key = BASE.get(key, key)
    if key == "camelyon17":
        meta = pd.read_csv(DATA / "camelyon17_v1.0" / "metadata.csv", index_col=0)
        rows = meta.loc[c["row"]]
        return np.lexsort((rows["x_coord"].to_numpy(), rows["y_coord"].to_numpy(),
                           rows["slide"].to_numpy(), rows["center"].to_numpy()))
    # civil, iwildcam and fmow caches are written in capture-time order inside each domain
    if key in ("rxrx1", "terra", "civil", "iwildcam", "fmow"):
        return np.lexsort((c["row"], c["domain"]))
    raise ValueError(f"no acquisition order defined for {key}")


def listing_order(key, cache=None):
    c = cache if cache is not None else load_cache(key)
    return np.lexsort((c["row"], c["domain"]))


def stream_order(key, cache=None, seed=0):
    c = cache if cache is not None else load_cache(key)
    if key in ACQUISITION_ORDERED:
        return acquisition_order(key, c)
    return np.random.default_rng(seed).permutation(len(c["y"]))


def ordered_cache(key, seed=0):
    c = load_cache(key)
    o = stream_order(key, c, seed)
    return {
        "error": (c["pred"] != c["y"]).astype(int)[o],
        "block": c["unit"][o],
        "domain": c["domain"][o],
        "split": c["split"][o],
    }


def drift_free_stream(key, seed=0):
    s = ordered_cache(key, seed)
    m = SEEN[key](s)
    return s["error"][m], s["block"][m]


def shift_streams(key, ref_size=None, reference="acquired",
                  target_order="acquired", seed=0):
    ref_size = ref_size or ref_size_for(key)
    s = ordered_cache(key, seed)
    seen, unseen = SEEN[key](s), UNSEEN[key](s)
    if reference == "acquired":
        prefix = np.where(seen)[0][-ref_size:]
    elif reference == "sampled":
        prefix = np.sort(np.random.default_rng(seed).permutation(
            np.where(seen)[0])[:ref_size])
    else:
        raise ValueError(reference)
    out = []
    rng = np.random.default_rng(seed)
    for d in np.unique(s["domain"][unseen]):
        target = np.where(unseen & (s["domain"] == d))[0]
        if target_order == "shuffled":
            target = rng.permutation(target)
        elif target_order != "acquired":
            raise ValueError(target_order)
        idx = np.concatenate([prefix, target])
        out.append({
            "domain": int(d),
            "error": s["error"][idx],
            "block": s["block"][idx],
            "tau": len(prefix),
            "target_error_rate": s["error"][target].mean(),
        })
    return out


def unseen_domains(key, seed=0):
    s = ordered_cache(key, seed)
    return list(np.unique(s["domain"][UNSEEN[key](s)]))


def gradual_stream(key, ramp=4000, ref_size=None, seed=0, domain=None, shape="ramp",
                   horizon=8000):
    ref_size = ref_size or ref_size_for(key)
    s = ordered_cache(key, seed)
    seen, unseen = SEEN[key](s), UNSEEN[key](s)
    if domain is not None:
        unseen = unseen & (s["domain"] == domain)
    prefix = np.where(seen)[0][-ref_size:]
    pool_seen = np.setdiff1d(np.where(seen)[0], prefix)
    pool_unseen = np.where(unseen)[0]
    if len(pool_seen) == 0 or len(pool_unseen) == 0:
        raise ValueError(f"{key}: not enough samples either side of the ramp")

    rng = np.random.default_rng(seed)
    if shape == "ramp":
        weight = (np.arange(ramp) + 1) / ramp
    elif shape == "step":
        weight = np.ones(ramp)
    elif shape == "none":
        weight = np.zeros(ramp)
    else:
        raise ValueError(shape)
    tail = max(0, horizon - (ramp // 2 if shape == "ramp" else 0))
    weight = np.r_[weight, np.full(tail, weight[-1] if len(weight) else 0.0)]
    n = len(weight)
    take_unseen = rng.random(n) < weight
    drawn = np.where(take_unseen,
                     pool_unseen[rng.integers(0, len(pool_unseen), n)],
                     pool_seen[rng.integers(0, len(pool_seen), n)])
    idx = np.concatenate([prefix, drawn])
    half = len(prefix) + (ramp // 2 if shape == "ramp" else 0)
    return {"error": s["error"][idx], "block": s["block"][idx],
            "tau": len(prefix), "half": half,
            "ramp": ramp, "shape": shape, "horizon": horizon,
            "mixture": np.r_[np.zeros(len(prefix)), weight]}


def iid_shuffle(errors, rng):
    return rng.permutation(errors)


def block_shuffle(errors, blocks, rng):
    edges = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1]])
    segments = np.split(errors, edges[1:])
    return np.concatenate([segments[i] for i in rng.permutation(len(segments))])


def block_bootstrap(errors, blocks, rng):
    edges = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1]])
    segments = np.split(errors, edges[1:])
    draw = rng.integers(0, len(segments), len(segments))
    return np.concatenate([segments[i] for i in draw])


def within_block_shuffle(errors, blocks, rng):
    edges = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1]])
    return np.concatenate([rng.permutation(s) for s in np.split(errors, edges[1:])])


def run(errors, detector):
    out = []
    for t, e in enumerate(errors):
        if detector.update(int(e)) == "drift":
            out.append(t)
            detector.reset()
    return np.array(out, dtype=int)


def alarm_rate(errors, factory):
    return len(run(errors, factory())) / len(errors) * 1000


def stream_stats(errors, factory):
    detector, alarms, warned = factory(), 0, 0
    for e in errors:
        state = detector.update(int(e))
        warned += state in ("warn", "drift")
        if state == "drift":
            alarms += 1
            detector.reset()
    return {"alarms_per_1000": alarms / len(errors) * 1000,
            "warn_fraction": warned / len(errors)}


def detect(errors, tau, factory):
    detector = factory()
    false_alarms = 0
    for t, e in enumerate(errors):
        if detector.update(int(e)) != "drift":
            continue
        if t < tau:
            false_alarms += 1
            detector.reset()
            continue
        return t - tau, false_alarms
    return None, false_alarms


def split_free_stream(key, fraction=0.5, ref_size=None):
    ref_size = ref_size or ref_size_for(key)
    errors, blocks = drift_free_stream(key)
    cut = int(len(errors) * fraction)
    return {"calibration": (errors[:cut], blocks[:cut]),
            "validation": (errors[cut:-ref_size], blocks[cut:-ref_size])}


def _ddm_at(level):
    from ddm import DDM
    return DDM(warn_level=min(2.0, level - 0.1), drift_level=level)


def _eddm_at(level):
    from eddm import EDDM
    return EDDM(warn_level=max(0.95, level), drift_level=level)


# RDDM's max/min/warnLimit were tuned by the authors on streams of 100k-3M instances,
# where a concept runs about 100k samples and max=40000 refreshes the reference several
# times inside it. The streams here are 2.9k-53k samples and, more to the point, every
# alarm resets the concept counter, so at the published defaults the refresh never fires
# once on any benchmark. Scaling by stream length does not fix that either; what sets
# whether the refresh fires is the interval between alarms. These are therefore derived
# per benchmark from the CALIBRATION half alone - the same stretch the thresholds are
# chosen on, so no shift stream is touched - at the published alpha_d, and the paper's
# own ratios (max:min:warnLimit = 40000:7000:1400) are preserved below max.
_RDDM_SCALE = {}


def rddm_params(key, alpha_d=2.258):
    """(max_concept, min_concept, warn_limit) for one benchmark, from its calibration half.

    max is the 75th percentile of the intervals between RDDM's own alarms there, so the
    refresh fires on the longer stable stretches rather than never or constantly. min and
    warn_limit follow the published ratios, floored at RDDM's own warm-up so the rebuilt
    reference is never estimated from fewer samples than a cold start would need.
    """
    if key in _RDDM_SCALE:
        return _RDDM_SCALE[key]
    from rddm import RDDM
    cal, _ = split_free_stream(key)["calibration"]
    d, lens, run = RDDM(drift_level=alpha_d), [], 0
    for e in cal:
        run += 1
        if d.update(int(e)) == "drift":
            lens.append(run)
            run = 0
            d.reset()
    lens.append(run)
    mx = int(np.percentile(lens, 75))
    out = (mx, max(129, int(mx / 5.71)), max(30, int(mx / 28.6)))
    _RDDM_SCALE[key] = out
    return out


def _rddm_at(level, key=None):
    """RDDM tuned on alpha_d, its drift level, with the warning level clamped below it.

    The knob is the same quantity DDM's lambda is - a multiple of the binomial standard
    deviation - so the two are calibrated over the same grid and a budget means the same
    thing for both. The paper's warning default of 1.773 is the ceiling. Passing a
    benchmark key scales the reactive-step parameters to that stream; without one the
    published defaults are used, under which the refresh never fires on these streams.
    """
    from rddm import RDDM
    kw = {}
    if key is not None:
        mx, mn, wl = rddm_params(key)
        kw = {"max_concept": mx, "min_concept": mn, "warn_limit": wl}
    return RDDM(warn_level=min(1.773, level - 0.1), drift_level=level, **kw)


FAMILIES = {
    "DDM": (_ddm_at, [round(x, 2) for x in np.arange(1.5, 6.01, 0.1)]),
    "EDDM": (_eddm_at, [round(x, 2) for x in np.arange(0.99, 0.49, -0.01)]),
    "RDDM": (_rddm_at, [round(x, 2) for x in np.arange(1.5, 6.01, 0.1)]),
}


def rate_curve(streams, family, key=None):
    at, grid = FAMILIES[family]
    if isinstance(streams, np.ndarray):
        streams = [streams]
    return [(level, float(np.mean([alarm_rate(s, detector_at(family, level, key))
                                   for s in streams])))
            for level in grid]


def rate_spread(streams, family, level):
    at, _ = FAMILIES[family]
    rates = [alarm_rate(s, lambda: at(level)) for s in streams]
    return min(rates), max(rates)


def rate_at(streams, family, level):
    at, _ = FAMILIES[family]
    return float(np.mean([alarm_rate(s, lambda: at(level)) for s in streams]))


def rate_band(streams, family, level, lo=2.5, hi=97.5, key=None):
    rates = np.array([alarm_rate(s, detector_at(family, level, key)) for s in streams],
                     float)
    return (float(rates.mean()), float(np.percentile(rates, lo)),
            float(np.percentile(rates, hi)), len(rates))


def calibrate(curve, budget):
    chosen = None
    for level, rate in reversed(curve):
        if rate > budget:
            break
        chosen = {"level": level, "calibration_rate": rate, "feasible": True}
    if chosen is None:
        level, rate = curve[-1]
        return {"level": level, "calibration_rate": rate, "feasible": False}
    return chosen


def detector_at(family, level, key=None):
    """Factory for one calibrated detector. `key` scales RDDM to that benchmark."""
    at, _ = FAMILIES[family]
    if family == "RDDM":
        return lambda: at(level, key=key)
    return lambda: at(level)


def bernoulli(n, p, rng):
    return (rng.random(n) < p).astype(int)


def abrupt(n0, p0, n1, p1, rng):
    return np.r_[bernoulli(n0, p0, rng), bernoulli(n1, p1, rng)], n0


def block_correlated(n, p, block_len, icc, rng):
    n_blocks = int(np.ceil(n / block_len))
    if icc <= 0:
        rates = np.full(n_blocks, p)
    else:
        conc = 1 / min(icc, 0.999) - 1
        rates = rng.beta(p * conc, (1 - p) * conc, n_blocks)
    errors = np.concatenate([bernoulli(block_len, r, rng) for r in rates])[:n]
    blocks = np.repeat(np.arange(n_blocks), block_len)[:n]
    return errors, blocks


def acf(x, maxlag):
    x = np.asarray(x, float) - np.mean(x)
    denom = x @ x
    return np.array([x[:-k] @ x[k:] / denom for k in range(1, maxlag + 1)])


def acf_null_band(n, p, maxlag, n_draws=200, seed=0, q=(2.5, 97.5)):
    rng = np.random.default_rng(seed)
    draws = np.array([acf(bernoulli(n, p, rng), maxlag) for _ in range(n_draws)])
    return np.percentile(draws, q[0], axis=0), np.percentile(draws, q[1], axis=0)


def block_rates(errors, blocks):
    edges = np.flatnonzero(np.r_[True, blocks[1:] != blocks[:-1]])
    segments = np.split(errors, edges[1:])
    return (np.array([s.mean() for s in segments]),
            np.array([len(s) for s in segments]))


def group_rates(errors, blocks):
    _, index = np.unique(blocks, return_inverse=True)
    sizes = np.bincount(index)
    return np.bincount(index, weights=errors) / sizes, sizes


def icc(errors, blocks):
    rates, sizes = group_rates(errors, blocks)
    k, N = len(rates), sizes.sum()
    grand = errors.mean()
    msb = (sizes * (rates - grand) ** 2).sum() / (k - 1)
    msw = (sizes * rates * (1 - rates)).sum() / (N - k)
    n0 = (N - (sizes ** 2).sum() / N) / (k - 1)
    rho = (msb - msw) / (msb + (n0 - 1) * msw)
    return {"icc": rho, "design_effect": 1 + (sizes.mean() - 1) * rho,
            "n_blocks": k, "mean_block": sizes.mean(),
            "dispersion": msb / msw}


def error_runs(errors):
    e = np.asarray(errors)
    edges = np.flatnonzero(np.r_[True, e[1:] != e[:-1]])
    return np.array([len(s) for s in np.split(e, edges[1:]) if s[0] == 1])


def n_eff_design(errors, blocks):
    stat = icc(errors, blocks)
    return len(errors) / max(stat["design_effect"], 1e-9)


def n_eff_spectral(errors, max_lag=None, c=5.0):
    x = np.asarray(errors, float)
    n = len(x)
    x = x - x.mean()
    denom = x @ x
    if denom <= 0:
        return float(n)
    max_lag = max_lag or min(n - 1, int(c * np.sqrt(n)))
    total = 0.0
    for k in range(1, max_lag + 1):
        r = (x[:-k] @ x[k:]) / denom
        if r <= 0:
            break
        total += r
    return n / (1.0 + 2.0 * total)


def n_eff_lag1(errors):
    x = np.asarray(errors, float)
    n = len(x)
    x = x - x.mean()
    denom = x @ x
    if denom <= 0:
        return float(n)
    r1 = float((x[:-1] @ x[1:]) / denom)
    r1 = min(max(r1, -0.999), 0.999)
    return n * (1.0 - r1) / (1.0 + r1)


def n_eff_runs(errors):
    e = np.asarray(errors)
    n = len(e)
    if n < 2:
        return float(n)
    edges = np.flatnonzero(np.r_[True, e[1:] != e[:-1]])
    observed = n / len(edges)
    p = float(e.mean())
    expected = 1.0 / max(2 * p * (1 - p), 1e-9)
    return n * min(expected / observed, 1.0)


N_EFF = {
    "design effect": lambda e, b: n_eff_design(e, b),
    "spectral": lambda e, b: n_eff_spectral(e),
    "lag-1 AR(1)": lambda e, b: n_eff_lag1(e),
    "run length": lambda e, b: n_eff_runs(e),
}


class CorrectedDDM:

    def __init__(self, deff=1.0, min_instances=30, warn_level=2.0, drift_level=3.0):
        self.deff = max(float(deff), 1.0)
        self.min_instances = min_instances
        self.warn_level = warn_level
        self.drift_level = drift_level
        self.reset()

    def reset(self):
        self.n = 0
        self.p = 0.0
        self.p_min = np.inf
        self.s_min = np.inf

    def update(self, error):
        self.n += 1
        self.p += (error - self.p) / self.n
        n_eff = max(self.n / self.deff, 1.0)
        s = (self.p * (1 - self.p) / n_eff) ** 0.5
        if self.n < self.min_instances:
            return "ok"
        if self.p + s < self.p_min + self.s_min:
            self.p_min, self.s_min = self.p, s
        if self.p + s >= self.p_min + self.drift_level * self.s_min:
            return "drift"
        if self.p + s >= self.p_min + self.warn_level * self.s_min:
            return "warn"
        return "ok"


def corrected_at(deff):
    return lambda level: CorrectedDDM(deff=deff, warn_level=min(2.0, level - 0.1),
                                      drift_level=level)
