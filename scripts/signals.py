"""Label-free drift signals read off frozen model features.

Both the analysis script and the figure script call these, so the numbers in
results/ and the numbers drawn in figures/ come from the same computation.
Each function seeds its own generator, so results do not depend on call order.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SEED = 0
FIT_FRACTION = 0.7
PROBE_MAX_ITER = 2000
AUC_REF_CAP = 2000
AUC_TRAIN_FRACTION = 0.6


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(1)


def cell_type_probe(emb, cell_type, seen, seed=SEED):
    """Fit a cell-type probe on part of the training domains, predict everywhere.

    Returns (pred, conf, proba, iid_idx) where iid_idx indexes the held-out
    training-domain samples that serve as the in-distribution reference.
    """
    X = StandardScaler().fit(emb[seen]).transform(emb)
    idx = np.random.default_rng(seed).permutation(np.where(seen)[0])
    cut = int(FIT_FRACTION * len(idx))
    fit_idx, iid_idx = idx[:cut], idx[cut:]
    clf = LogisticRegression(max_iter=PROBE_MAX_ITER).fit(X[fit_idx], cell_type[fit_idx])
    proba = clf.predict_proba(X)
    return proba.argmax(1), proba.max(1), proba, iid_idx


def domain_auc(emb, reference_mask, target_mask, seed=SEED):
    """How separable a target domain is from the reference domains, features only.

    1.0 means a linear classifier tells them apart perfectly, i.e. the features
    carry domain identity; 0.5 means they are indistinguishable.
    """
    rng = np.random.default_rng(seed)
    ref, tgt = emb[reference_mask], emb[target_mask]
    if len(tgt) < 20:
        return np.nan
    n = min(len(ref), AUC_REF_CAP)
    X = np.vstack([ref[rng.choice(len(ref), n, replace=False)], tgt])
    labels = np.r_[np.zeros(n), np.ones(len(tgt))]
    X = StandardScaler().fit_transform(X)
    train = rng.random(len(X)) < AUC_TRAIN_FRACTION
    clf = LogisticRegression(max_iter=500).fit(X[train], labels[train])
    return roc_auc_score(labels[~train], clf.predict_proba(X[~train])[:, 1])
