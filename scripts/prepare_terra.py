"""Build the Terra Incognita subset from the Caltech Camera Traps release.

The subset is the one DomainBed uses: locations 38, 43, 46 and 100, ten animal classes, one
annotation per image. Unlike the other benchmarks here, camera traps record when each frame was
taken, so this dataset carries a real acquisition order: a camera fires a burst of frames, bursts
fall on a deployment day, and days follow each other. Both the order and the block identity are
written out with the index so the stream code does not have to guess either.

Run once:

    python scripts/prepare_terra.py

It reads _dl/caltech_images_20210113.json and _dl/eccv_18_all_images_sm.tar.gz, extracts only the
24k images it needs out of the 243k in the archive, and leaves the archive for the caller to
delete.
"""

import collections
import csv
import json
import tarfile

import numpy as np

from paths import DATA

ROOT = DATA / "terra_incognita"
DOWNLOAD = ROOT / "_dl"
IMAGES = ROOT / "images"
INDEX = ROOT / "terra_index.csv"

LOCATIONS = ["38", "43", "46", "100"]
SOURCE = "38"
CLASSES = ["bird", "bobcat", "cat", "coyote", "dog", "empty",
           "opossum", "rabbit", "raccoon", "squirrel"]

# Fractions of the source location, split by sequence rather than by image: a burst is three or
# four near-identical frames of the same animal, and letting one straddle a split boundary would
# leak the test set into training.
#
# id_test is deliberately large. It is not a test set in the usual sense: it is the whole
# in-distribution stream, and it has to be cut again into calibration, validation and a reference
# window without any of the three getting too short to mean anything.
SOURCE_SPLITS = {"train": 0.55, "id_val": 0.05, "id_test": 0.40}
SEED = 0


def records():
    meta = json.loads((DOWNLOAD / "caltech_images_20210113.json").read_text())
    names = {c["id"]: c["name"] for c in meta["categories"]}
    labelled = collections.defaultdict(set)
    for annotation in meta["annotations"]:
        labelled[annotation["image_id"]].add(names[annotation["category_id"]])

    keep = set(CLASSES)
    rows = []
    for image in meta["images"]:
        if image.get("location") not in LOCATIONS:
            continue
        found = labelled.get(image["id"], set())
        if len(found) != 1:
            continue
        name = next(iter(found))
        if name not in keep:
            continue
        rows.append({
            "file": image["file_name"],
            "label": CLASSES.index(name),
            "class": name,
            "location": image["location"],
            "seq": image["seq_id"],
            "frame": image.get("frame_num", 1),
            "date": image["date_captured"],
        })
    # Acquisition order: within a location, by capture time, then by frame within a burst.
    rows.sort(key=lambda r: (LOCATIONS.index(r["location"]), r["date"], r["frame"]))
    return rows


def assign_splits(rows):
    """Source location is cut into train/id_val/id_test by sequence; the rest is held out whole."""
    sequences = sorted({r["seq"] for r in rows if r["location"] == SOURCE})
    order = np.random.default_rng(SEED).permutation(len(sequences))
    edges = np.cumsum([SOURCE_SPLITS[k] for k in ["train", "id_val", "id_test"]]) * len(sequences)
    part = {}
    for rank, index in enumerate(order):
        name = "train" if rank < edges[0] else "id_val" if rank < edges[1] else "id_test"
        part[sequences[index]] = name
    for r in rows:
        r["split"] = part[r["seq"]] if r["location"] == SOURCE else "test"
    return rows


def extract(rows):
    IMAGES.mkdir(parents=True, exist_ok=True)
    wanted = {r["file"] for r in rows}
    missing = {f for f in wanted if not (IMAGES / f).exists()}
    if not missing:
        print(f"all {len(wanted)} images already extracted")
        return
    print(f"extracting {len(missing)} of {len(wanted)} images from the archive")
    written = 0
    with tarfile.open(DOWNLOAD / "eccv_18_all_images_sm.tar.gz", "r|gz") as archive:
        for member in archive:
            name = member.name.split("/")[-1]
            if name not in missing:
                continue
            source = archive.extractfile(member)
            (IMAGES / name).write_bytes(source.read())
            written += 1
            if written % 2000 == 0:
                print(f"  {written}/{len(missing)}")
    print(f"extracted {written}")
    still = [f for f in wanted if not (IMAGES / f).exists()]
    if still:
        raise RuntimeError(f"{len(still)} images referenced by the index are not in the archive")


def main():
    rows = assign_splits(records())

    extract(rows)

    with INDEX.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["file", "label", "class", "location", "seq", "frame", "date", "split"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{len(rows)} images -> {INDEX}")
    for location in LOCATIONS:
        subset = [r for r in rows if r["location"] == location]
        days = len({r["date"][:10] for r in subset})
        print(f"  L{location}: {len(subset):5d} images, {len({r['seq'] for r in subset}):5d} bursts, "
              f"{days:4d} days, {subset[0]['date'][:10]} -> {subset[-1]['date'][:10]}")
    print("  splits:", dict(collections.Counter(r["split"] for r in rows)))
    counts = collections.Counter(r["class"] for r in rows)
    print("  classes:", {c: counts[c] for c in CLASSES})


if __name__ == "__main__":
    main()
