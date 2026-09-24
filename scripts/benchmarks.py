"""Image sources for the benchmarks that have to be trained locally.

Camelyon17 and RxRx1 arrive through the WILDS package. Terra Incognita does not,
and the CodaLab host WILDS would otherwise serve it from has been returning HTTP
500 since April 2026, so it is read here straight from its original release. The
two paths into the study are therefore the official WILDS one and this one, and
neither depends on a mirror.

Every dataset yields (image, label, row) with row the index into the release's
own listing, so cached predictions can be traced back to a file on disk.
"""
import glob
import io

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from paths import DATA

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CROP = 224
RESIZE = 256


# Terra Incognita's four camera locations, source first. L38 is the largest and is
# the only one the model ever sees; the other three are the shift. L100 is also
# the only one recorded in a different year, so it carries a season on top of the
# change of camera.
TERRA_LOCATIONS = ["38", "43", "46", "100"]
TERRA_SOURCE = "38"
TERRA_CLASSES = ["bird", "bobcat", "cat", "coyote", "dog", "empty",
                 "opossum", "rabbit", "raccoon", "squirrel"]


def train_transform():
    """Scale and flip jitter only. Nothing that would change the label."""
    return transforms.Compose([
        transforms.RandomResizedCrop(CROP, scale=(0.7, 1.0), ratio=(0.75, 1.333)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize(RESIZE),
        transforms.CenterCrop(CROP),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class TerraSplit(Dataset):
    """One split of the Terra Incognita subset, or one held-out camera location.

    The index is written by prepare_terra.py already in acquisition order: camera
    location, then capture time, then frame within a burst. Rows keep that order,
    so a stream read off this dataset is the order the camera really produced.

    The block a sample belongs to is a deployment day at one camera. A burst of
    three frames is too small to matter and a calendar month is an arbitrary bin,
    but a day is what a camera trap actually delivers as a unit: the same light,
    the same weather, often the same animal returning.
    """

    def __init__(self, split, transform, location=None):
        frame = pd.read_csv(DATA / "terra_incognita" / "terra_index.csv", dtype={"location": str})
        keep = frame["split"] == split
        if location is not None:
            keep &= frame["location"] == location
        self.rows = np.flatnonzero(keep.to_numpy())
        frame = frame.loc[keep]
        self.paths = [DATA / "terra_incognita" / "images" / f for f in frame["file"]]
        self.labels = frame["label"].to_numpy()
        self.units = (frame["location"] + "|" + frame["date"].str[:10]).to_numpy()
        self.months = (frame["location"] + "|" + frame["date"].str[:7]).to_numpy()
        self.bursts = frame["seq"].to_numpy()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        return self.transform(image), int(self.labels[i]), int(self.rows[i])

