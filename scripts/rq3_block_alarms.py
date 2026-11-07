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

The same alarm recurs in every order, because a window inside a domain is the same samples in every stream. So the file
above counts stream copies, and block_alarm_sites.csv.gz keeps each distinct false alarm of a pick once: its domain,
offset, block and zones, and how many stream copies it has. block_alarm_intervals.csv gives, per benchmark, channel,
budget and zone, the distinct positions, the blocks they fall in, and the ratio of the zone's share of distinct false
alarms to its share of distinct quiet positions, with a 95% percentile interval from 2 000 bootstrap draws over blocks.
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


N_DRAWS = 2000


def block_interval(fa, fa_zone, pos, pos_zone, rng):
    """Zone share of false alarms over zone share of positions, each per block, with a bootstrap over blocks."""
    ratio = lambda a, b, c, d: (a / np.maximum(b, 1)) / np.maximum(c / np.maximum(d, 1), 1e-12)
    w = rng.multinomial(len(fa), np.full(len(fa), 1 / len(fa)), size=N_DRAWS).astype(float)
    draws = ratio(w @ fa_zone, w @ fa, w @ pos_zone, w @ pos)
    draws = draws[(w @ fa) > 0]
    return ratio(fa_zone.sum(), fa.sum(), pos_zone.sum(), pos.sum()), np.percentile(draws, 2.5), np.percentile(draws, 97.5)


rows, site_rows, interval_rows = [], [], []
rng = np.random.default_rng(SEED + 7101)
for key in BENCHMARKS:
    with np.load(CACHE / f"{key}_cache.npz", allow_pickle=True) as z:
        units = z["unit"].astype(str)
    n0, delta_max = WARMUP[key], DELTA_MAX[key]
    for (channel, target), cell in picks[picks["benchmark"] == PRETTY[key]].groupby(["channel", "target"]):
        total = {w: np.zeros(5) for w in ("T+R", "T")}
        sites = {}             # (pick, domain, offset) -> [copies, block, in T+R zone, in T zone]
        quiet = {}             # (pick, zone) -> {(domain, offset): (block, in zone)}, as arrays below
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
                pick = (det, variant, int(p["config index"]))
                order = ORDERS[key][o]
                edges = np.r_[0, np.cumsum([len(ERRORS[key][d]) for d in order])]
                u = units[stream_index(key, o)]
                free_at = positions[free]
                where = np.searchsorted(edges, free_at + n0, side="right") - 1
                domain_of = np.array(order)[where]
                offset_of = free_at + n0 - edges[where]
                wide, narrow = in_zone(free_at, starts, T + R), in_zone(free_at, starts, T)
                table = quiet.setdefault(pick, {})
                for d in np.unique(domain_of):
                    m = domain_of == d
                    table.setdefault(str(d), {}).update(zip(offset_of[m].tolist(), zip(u[free_at[m] + n0], wide[m], narrow[m])))
                alarm_at = np.searchsorted(free_at, false_alarms)
                for i in alarm_at:
                    site = (pick, str(domain_of[i]), int(offset_of[i]))
                    sites.setdefault(site, [0, str(u[free_at[i] + n0]), bool(wide[i]), bool(narrow[i])])[0] += 1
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
        for (pick, d, x), (copies, block, wide, narrow) in sites.items():
            site_rows.append({"benchmark": PRETTY[key], "channel": channel, "target": int(target), "pick detector": pick[0],
                              "variant": pick[1], "config index": pick[2], "domain": d, "offset": x, "block": block,
                              "in T+R": wide, "in T": narrow, "copies": copies})
        blocks = sorted({f"{d}|{v[0]}" for table in quiet.values() for d, t in table.items() for v in t.values()})
        slot = {b: i for i, b in enumerate(blocks)}
        for name, column in (("T+R", 1), ("T", 2)):
            fa, fa_zone, pos, pos_zone = (np.zeros(len(blocks)) for _ in range(4))
            for pick, table in quiet.items():
                for d, t in table.items():
                    for block, *zones in t.values():
                        pos[slot[f"{d}|{block}"]] += 1
                        pos_zone[slot[f"{d}|{block}"]] += zones[column - 1]
            for (pick, d, x), (copies, block, wide, narrow) in sites.items():
                fa[slot[f"{d}|{block}"]] += 1
                fa_zone[slot[f"{d}|{block}"]] += wide if column == 1 else narrow
            if fa.sum():
                ratio, lo, hi = block_interval(fa, fa_zone, pos, pos_zone, rng)
            else:
                ratio = lo = hi = np.nan
            interval_rows.append({"benchmark": PRETTY[key], "channel": channel, "target": int(target), "zone": name,
                                  "picks": len(quiet), "copies": sum(v[0] for v in sites.values()), "distinct false alarms": int(fa.sum()),
                                  "in zone": int(fa_zone.sum()), "blocks with false alarms": int((fa > 0).sum()), "blocks": len(blocks),
                                  "share of positions": pos_zone.sum() / max(pos.sum(), 1), "ratio": ratio, "ratio lo": lo, "ratio hi": hi})
    pd.DataFrame(rows).to_csv(OUT / "block_alarms.csv", index=False)
    pd.DataFrame(site_rows).to_csv(OUT / "block_alarm_sites.csv.gz", index=False)
    pd.DataFrame(interval_rows).to_csv(OUT / "block_alarm_intervals.csv", index=False)
    print(f"{PRETTY[key]} done", flush=True)
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))
print(pd.DataFrame(interval_rows).round(3).to_string(index=False))
(OUT / "block_alarms_manifest.json").write_text(json.dumps({
    "seed": SEED, "channels": CHANNELS, "budgets": STRICT, "picks": "chosen_configs.csv",
    "detection windows": "left out of both shares"}, indent=1))
