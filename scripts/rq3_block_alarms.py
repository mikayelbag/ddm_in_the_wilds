"""Where false alarms fall relative to block boundaries, at the picks of the main run, seed 0, detector ANY.

    python scripts/rq3_block_alarms.py          # after rq3_save_picks.py

For every strict budget, UW and C2ST-G, each held-out stream is replayed at its fold's pick and the false alarms are
placed against the block boundaries of the stream. A position lies in the zone of width W when a block boundary falls
in the W samples before it, so that the windows ending there straddle a change of block. W is T + R of the pick, the
whole window pair, and T, the current window. A channel that alarms at changes of block has more of its false alarms
in the zone than the zone has of the positions. Domain boundaries are not block boundaries here, and the detection
windows are left out of both shares, since an alarm there is mostly a caught change or its echo.

Writes results/rq3/block_alarms.csv: per benchmark, channel, budget and zone, false alarms, those in the zone, and
the share of positions in the zone. Blocks shorter than W put nearly every position in the zone; there the mean number
of block boundaries in the zone, at false alarms against at all positions, is what can still differ. RQ3_PICKS points
at another chosen_configs.csv.
"""
import json
import os
from pathlib import Path

from rq3_common import load_notebook, out_dir

load_notebook(globals())
STRICT = (2000, 5000, 10000)
CHANNELS = ["uw", "c2stfg"]
OUT = out_dir(RESULTS)
picks = pd.read_csv(os.environ.get("RQ3_PICKS", RESULTS / "chosen_configs.csv"))
picks = picks[(picks["detector"] == "ANY") & (picks["mode"] == "budget") & picks["target"].isin(STRICT)
              & picks["channel"].isin(CHANNELS)]
build_series(CHANNELS)


def block_starts(key, order_index, units):
    """Stream positions where a block begins, domain boundaries left out."""
    u = units[stream_index(key, order_index)]
    starts = np.flatnonzero(u[1:] != u[:-1]) + 1
    return np.setdiff1d(starts, SIGNALS[(key, order_index)]["boundaries"])


def in_zone(positions, starts, width):
    """Whether a block boundary lies in the `width` samples up to each position."""
    i = np.searchsorted(starts, positions, side="right") - 1
    last = np.where(i >= 0, starts[np.maximum(i, 0)], -(1 << 40))
    return positions - last < width


def boundaries_in(positions, starts, width):
    """Block boundaries in the `width` samples up to each position."""
    return np.searchsorted(starts, positions, side="right") - np.searchsorted(starts, positions - width, side="right")


rows = []
for key in BENCHMARKS:
    with np.load(CACHE / f"{key}_cache.npz", allow_pickle=True) as z:
        units = z["unit"].astype(str)
    n0, delta_max = WARMUP[key], DELTA_MAX[key]
    for (channel, target), cell in picks[picks["benchmark"] == PRETTY[key]].groupby(["channel", "target"]):
        total = {w: np.zeros(5) for w in ("T+R", "T")}
        for _, p in cell.iterrows():
            det, variant = p["pick detector"], p["variant"]
            config = CONFIGS[("held", key, det)][int(p["config index"])]
            assert json.loads(p["config"]) == json.loads(json.dumps(config, sort_keys=True))
            _, R, T = variant.partition("#")[0].split("|")
            R, T = int(R), int(T)
            for o in FOLDS[key][int(p["fold"])]:
                values, scale = p_input(key, o, variant, det)
                b = SIGNALS[(key, o)]["boundaries"] - n0
                b = b[b >= 0]
                alarms = run_det(det, values, config, stream=o) * scale
                r = score_alarms(alarms, b, delta_max, len(values) * scale)
                false_alarms = np.delete(alarms, np.searchsorted(alarms, b[r["caught"]], side="left"))
                positions = np.arange(len(values) * scale)
                free = np.ones(len(positions), bool)
                for x in b:
                    free[x:x + delta_max] = False
                false_alarms = false_alarms[free[false_alarms]]
                starts = block_starts(key, o, units) - n0
                for name, width in (("T+R", T + R), ("T", T)):
                    total[name] += (len(false_alarms), in_zone(false_alarms, starts, width).sum(),
                                    in_zone(positions[free], starts, width).mean(),
                                    boundaries_in(false_alarms, starts, width).sum(),
                                    boundaries_in(positions[free], starts, width).mean())
        n_streams = sum(len(FOLDS[key][int(f)]) for f in cell["fold"])
        for name, (fa, zone, share, count, mean_count) in total.items():
            rows.append({"benchmark": PRETTY[key], "channel": channel, "target": int(target), "zone": name,
                         "false alarms": int(fa), "in zone": int(zone), "share of false alarms": zone / max(fa, 1),
                         "share of positions": share / n_streams,
                         "boundaries at false alarms": count / max(fa, 1), "boundaries at positions": mean_count / n_streams})
    pd.DataFrame(rows).to_csv(OUT / "block_alarms.csv", index=False)
    print(f"{PRETTY[key]} done", flush=True)
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))
(OUT / "block_alarms_manifest.json").write_text(json.dumps({
    "seed": SEED, "channels": CHANNELS, "budgets": STRICT, "picks": "chosen_configs.csv",
    "detection windows": "left out of both shares"}, indent=1))
