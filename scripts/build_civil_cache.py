"""CivilComments (WILDS v1.0) as a stream benchmark in the RQ2/RQ3 cache format.

Domain = publication (the four with the most val/test comments), unit = article, order = time.
Stream pool: val + test comments of whole articles (about CAP + 10% rows per publication).
PRE (labelled source units for uw): train-split comments of the same publications, from articles that
never enter the stream pool (split label "pre").
Deployed model: logistic probe for toxicity >= 0.5 on the frozen sentence embedding, fitted on a
separate train-split sample. Text stands in for images group by group:
  rn50 / dinov2 slot : mean-pooled last layer of all-MiniLM-L6-v2 (384); scripts/civil_second_encoder.py
                       then puts all-mpnet-base-v2 in the dinov2 slot
  early (l1/l2)      : mean and std over tokens of hidden layers 1 and 2 (4 x 384)
  proc (7)           : length, words, mean word length, upper-case, punctuation, digit, ! or ? share
  dev (acq, 10)      : non-ascii, url, newline, quote shares, repeated characters, sentences, words per
                       sentence, type-token ratio, longest word, apostrophe share

    python scripts/build_civil_cache.py
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CACHE, DATA  # noqa: E402

# all_data_with_identities.csv of the WILDS CivilComments v1.0 release
SRC = DATA / "civilcomments_v1.0" / "all_data_with_identities.csv"
KEY = "civil"
CAP = 3900
N_DOMAINS = 4
PRE_PER_DOMAIN = 2000
PROBE_ROWS = 40000
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
rng = np.random.default_rng(0)

t0 = time.time()
meta = pd.read_csv(SRC, usecols=["id", "comment_text", "split", "created_date", "publication_id", "article_id",
                                 "toxicity"])
meta["comment_text"] = meta["comment_text"].fillna("").astype(str)
meta["y"] = (meta["toxicity"] >= 0.5).astype(int)
meta["t"] = pd.to_datetime(meta["created_date"], utc=True, format="mixed")
ev = meta[meta.split.isin(["val", "test"])]
pubs = ev.publication_id.value_counts().index[:N_DOMAINS].tolist()
print("stream publications:", pubs, ev.publication_id.value_counts().head(N_DOMAINS).to_dict(), flush=True)

keep = []
pre_rows = []
for p in pubs:
    e = ev[ev.publication_id == p]
    arts = e.groupby("article_id").size()
    arts = arts[arts >= 5]
    order = rng.permutation(arts.index.to_numpy())
    chosen, tot = [], 0
    for a in order:
        if tot >= 1.1 * CAP:
            break
        chosen.append(a); tot += arts[a]
    keep.append(e[e.article_id.isin(chosen)])
    tr = meta[(meta.split == "train") & (meta.publication_id == p) & ~meta.article_id.isin(ev.article_id)]
    ta = tr.groupby("article_id").size()
    ta = ta[ta >= 5]
    chosen_pre, tot = [], 0
    for a in rng.permutation(ta.index.to_numpy()):
        if tot >= PRE_PER_DOMAIN:
            break
        chosen_pre.append(a); tot += ta[a]
    pre_rows.append(tr[tr.article_id.isin(chosen_pre)].assign(split="pre"))
stream = pd.concat(keep + pre_rows).sort_values("t", kind="stable").reset_index(drop=True)
used_articles = set(stream.article_id)
probe = meta[(meta.split == "train") & ~meta.article_id.isin(used_articles)]
probe = probe.iloc[rng.choice(len(probe), min(PROBE_ROWS, len(probe)), replace=False)]
print(f"cache rows {len(stream)} (pre {int((stream.split == 'pre').sum())}), probe rows {len(probe)}", flush=True)

# ------------------------------------------------------------------ encoder
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(ENCODER)
enc = AutoModel.from_pretrained(ENCODER, output_hidden_states=True).to(dev).eval()


@torch.no_grad()
def encode(texts, bs=256):
    emb, early = [], []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        out = enc(**b)
        m = b["attention_mask"].unsqueeze(-1).float()
        n = m.sum(1).clamp(min=1)

        def pool(h):
            mu = (h * m).sum(1) / n
            sd = (((h - mu.unsqueeze(1)) ** 2) * m).sum(1).div(n).sqrt()
            return mu, sd
        mu_last, _ = pool(out.last_hidden_state)
        l1m, l1s = pool(out.hidden_states[1])
        l2m, l2s = pool(out.hidden_states[2])
        emb.append(mu_last.cpu().numpy())
        early.append(torch.cat([l1m, l1s, l2m, l2s], 1).cpu().numpy())
    return np.vstack(emb).astype(np.float32), np.vstack(early).astype(np.float32)


E, L = encode(stream.comment_text.tolist())
Ep, _ = encode(probe.comment_text.tolist())
print(f"encoded {time.time() - t0:.0f}s", flush=True)

# ------------------------------------------------------------------ deployed model (probe)
clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Ep, probe.y.to_numpy())
P = clf.predict_proba(E)
pred = P.argmax(1)
conf = P.max(1)
ent = -(P * np.log(P + 1e-12)).sum(1)
srt = np.sort(P, 1)
margin = srt[:, -1] - srt[:, -2]
ev_mask = stream.split.isin(["val", "test"]).to_numpy()
print(f"probe error on stream rows {np.mean(pred[ev_mask] != stream.y.to_numpy()[ev_mask]):.3f}", flush=True)


# ------------------------------------------------------------------ text surface statistics
def stats(s):
    n = max(len(s), 1)
    words = re.findall(r"\S+", s)
    nw = max(len(words), 1)
    sents = max(len(re.findall(r"[.!?]+", s)), 1)
    return [np.log1p(len(s)), np.log1p(len(words)), np.mean([len(w) for w in words]) if words else 0.0,
            sum(c.isupper() for c in s) / n, sum((not c.isalnum()) and (not c.isspace()) for c in s) / n,
            sum(c.isdigit() for c in s) / n, (s.count("!") + s.count("?")) / n,
            sum(ord(c) > 127 for c in s) / n, len(re.findall(r"https?://|www\.", s)) / nw, s.count("\n") / n,
            (s.count('"') + s.count("'")) / n, len(re.findall(r"(.)\1\1", s)) / n, np.log1p(sents), nw / sents,
            len(set(w.lower() for w in words)) / nw, max((len(w) for w in words), default=0), s.count("'") / n]


NAMES = ["proc_len", "proc_words", "proc_wordlen", "proc_upper", "proc_punct", "proc_digit", "proc_exq",
         "dev_nonascii", "dev_url", "dev_newline", "dev_quote", "dev_repeat", "dev_sents", "dev_wps", "dev_ttr",
         "dev_longest", "dev_apos"]
X = np.array([stats(s) for s in stream.comment_text], dtype=np.float32)

# ------------------------------------------------------------------ write in the cache format
row = np.arange(len(stream))
domain = stream.publication_id.map({p: i for i, p in enumerate(pubs)}).to_numpy().astype(np.int64)
unit = stream.article_id.astype(str).to_numpy()
split = stream.split.to_numpy().astype("<U9")
y = stream.y.to_numpy().astype(np.int64)
for cache_dir in (CACHE,):
    np.savez(cache_dir / f"{KEY}_cache.npz", y=y, pred=pred.astype(np.int64), conf=conf.astype(np.float32),
             entropy=ent.astype(np.float32), margin=margin.astype(np.float32), emb=E.astype(np.float16),
             domain=domain, split=split, unit=unit, row=row)
    np.savez(cache_dir / f"{KEY}_feat.npz", rn50=E.astype(np.float16), dinov2=E.astype(np.float16), y=y,
             domain=domain, split=split, unit=unit, row=row)
np.savez(CACHE / f"{KEY}_phys.npz", X=X, names=np.array(NAMES), row=row)
d = E.shape[1]
np.savez(CACHE / f"{KEY}_layers.npz", l1m=L[:, :d], l1s=L[:, d:2 * d], l2m=L[:, 2 * d:3 * d],
         l2s=L[:, 3 * d:], row=row)
pd.DataFrame({"row": row, "id": stream.id, "publication_id": stream.publication_id, "article_id": stream.article_id,
              "created_date": stream.created_date, "split": split}).to_csv(
    CACHE / f"{KEY}_meta.csv", index=False)
for s in ("val", "test", "pre"):
    m = split == s
    print(f"{s}: {m.sum()} rows, {len(np.unique(unit[m]))} articles", flush=True)
for i, p in enumerate(pubs):
    m = (domain == i) & ev_mask
    print(f"domain {i} (publication {p}): {m.sum()} stream rows, {len(np.unique(unit[m]))} articles, "
          f"toxic {y[m].mean():.3f}, probe error {np.mean(pred[m] != y[m]):.3f}", flush=True)
print(f"done {time.time() - t0:.0f}s", flush=True)
