"""Check that no number was lost when the result tables were restyled or moved.

    python scripts/check_paper_tables.py OLD_TABLES.tex

OLD_TABLES.tex is an earlier 24_appendix_tables.tex (for instance from `git show <commit>:24_appendix_tables.tex`).
For every table in it, every number of its tabular must be in the table that now carries its label, in the paper's
appendix or in the supplement: the same value, at the same or a higher precision, as many times as before. A budget
(250 to 10,000) labels rows and columns and only has to be present. Tables merged into another are listed in MERGED. Prints one line per table and exits with an error when a number is missing.
"""
import re
import sys
from collections import Counter
from pathlib import Path

from paper_table_order import PAPER, PAPER_DIR, SOURCES, SUPPLEMENT, flat
from paper_table_style import tables_in

MERGED = {"tab:rq3ablationt200": "tab:rq3ablation", "tab:rq3lodshift": "tab:rq3lod", "tab:rq3adherence": "tab:rq3summary"}
BUDGETS = {250, 500, 1000, 2000, 5000, 10000}
NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)")


def numbers(tabular):
    """The numbers of a tabular as (value, decimals), without those of the markup."""
    t = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", " ", tabular)
    t = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", " ", t)
    t = re.sub(r"p\{[^}]*\}", " ", t)
    t = t.replace(r"\,", "").replace("$-$", "-").replace("--", " ").replace("$", "")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)        # 1,234 as written by an earlier format
    t = re.sub(r"(?<=\d)-(?=\d)", " ", t)            # a range of positions or columns, not a sign
    out = []
    for m in NUMBER.finditer(t):
        s = m.group(0)
        out.append((float(s), len(s.split(".")[1]) if "." in s else 0))
    return out


def missing(old, new):
    """Old numbers with no counterpart among the new ones, and how many are matched at a higher precision. Each new number
    serves once, except a budget, which labels a row or a column and may be printed fewer times after a table is reshaped."""
    left = Counter(new)
    lost, finer = [], 0
    rest = []
    for value, places in old:
        if left[(value, places)]:
            left[(value, places)] -= 1
        elif places == 0 and value in BUDGETS and (value, 0) in left:
            pass
        else:
            rest.append((value, places))
    for places in sorted({p for _, p in rest}, reverse=True):
        half = 0.5 * 10 ** -places * (1 + 1e-9) + 1e-12
        pool = sorted(k for k, n in left.items() for _ in range(n) if k[1] > places)
        used = [False] * len(pool)
        start = 0
        for value in sorted(v for v, p in rest if p == places):   # equal intervals in order: the smallest free point is optimal
            while start < len(pool) and (used[start] or pool[start][0] < value - half):
                start += 1
            if start < len(pool) and pool[start][0] <= value + half:
                used[start] = True
                left[pool[start]] -= 1
                finer += 1
            else:
                lost.append(f"{value:.{places}f}")
    return lost, finer


def main(old_path):
    old, _ = tables_in(Path(old_path).read_text())
    new = {}
    for name in SOURCES:
        new.update(tables_in((PAPER_DIR / f"{name}.tex").read_text())[0])
    where = {**{t: "paper" for t in flat(PAPER)}, **{t: "supplement" for t in flat(SUPPLEMENT)}}
    written = (PAPER_DIR / "24_appendix_tables.tex").read_text() + (PAPER_DIR / "supplement_tables.tex").read_text()
    failed = 0
    for label, table in old.items():
        target = MERGED.get(label, label)
        assert target in new and f"{{{target}}}" in written, f"{label}: no table carries it"
        lost, finer = missing(numbers(table["body"]), numbers(new[target]["body"]))
        failed += bool(lost)
        note = f", in {target}" if target != label else ""
        print(f"{label:28s} {where[target]:10s} {len(numbers(table['body'])):5d} numbers, {finer:4d} at a higher precision{note}: "
              + ("ok" if not lost else f"MISSING {len(lost)}: {' '.join(lost[:12])}"))
    print(f"{len(old)} tables checked, {failed} with a missing number")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
