"""House style of the result tables, in the paper's appendix and in the supplement.

The generators write a table as a caption, a label and a tabular; this module sets everything else, so a new table
inherits it: one size for table bodies, one for titles and notes, one column and row spacing, booktabs rules without
vertical rules, and two widths (one column of two, or the full width, chosen by paper_table_order.py). A caption is
written "title || notes": the title goes above the table and says what is shown and on what scope, the notes go below
and say only what is specific to the table. What many tables share is said once, in READING.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "results" / "paper_tables"

BODY_SIZE = r"\scriptsize"      # table bodies and notes
TABCOLSEP = "2.8pt"
ARRAYSTRETCH = "0.86"
COLUMN = r"0.49\textwidth"     # one column of two; the other width is \textwidth
GAP = "11pt"                     # between tables
SPLIT = " || "                  # title || notes
DASH = "--"                     # no value
# one name per benchmark in every table, in this order
BENCH = ["Camelyon17", "RxRx1", "Terra Incognita", "CivilComments", "iWildCam", "fMoW"]
SHORT = {"Terra Incognita": "Terra Inc.", "CivilComments": "CivilComm."}


def short(benchmark):
    return SHORT.get(benchmark, benchmark)


def thousands(v):
    return f"{int(v):,}".replace(",", r"\,")


def save_csv(label, frame, index=False):
    """The numbers behind a table, as results/paper_tables/<label>.csv."""
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CSV_DIR / (label.replace("tab:", "") + ".csv"), index=index)


# LaTeX side of the style; paper_table_order.py writes it at the top of both table files.
MACROS = r"""\makeatletter
\newsavebox{\ptablebox}
\newsavebox{\ptableblock}
\newlength{\ptablewidth}
% \ptable{title}{label}{tabular}{notes}: one table, as wide as the column it stands in; sizes go to the log
\newif\ifptablefirst
\newcommand{\ptable}[4]{\par\ifptablefirst\global\ptablefirstfalse\else\addvspace{@GAP@}\fi\sbox{\ptableblock}{\begin{minipage}[t]{\linewidth}\centering
  \def\@captype{table}\caption{#1}\label{#2}%
  @SIZE@\setlength{\tabcolsep}{@SEP@}\renewcommand{\arraystretch}{@STRETCH@}%
  \sbox{\ptablebox}{#3}\ifdim\wd\ptablebox>\linewidth\@latex@warning@no@line{Table #2 is wider than its column}\fi
  \usebox{\ptablebox}\par
  \setlength{\ptablewidth}{\wd\ptablebox}\ifdim\ptablewidth<0.7\linewidth\setlength{\ptablewidth}{0.7\linewidth}\fi
  \ifdim\ptablewidth>\linewidth\setlength{\ptablewidth}{\linewidth}\fi
  \if\relax\detokenize{#4}\relax\else\vspace{2pt}\parbox{\ptablewidth}{\raggedright\hspace{0pt}#4}\par\fi
  \wlog{ptable #2: \the\wd\ptablebox\space wide in \the\linewidth}%
\end{minipage}}\wlog{ptable #2: \the\dimexpr\ht\ptableblock+\dp\ptableblock\relax\space high, placed at \the\pagetotal\space of \the\pagegoal}\nointerlineskip\noindent\usebox{\ptableblock}\par}
% two columns of tables side by side
\newcommand{\ptablepair}[2]{\par\addvspace{@GAP@}\nointerlineskip\noindent
  \begin{minipage}[t]{@COLUMN@}\vspace{0pt}\global\ptablefirsttrue #1\end{minipage}\hfill
  \begin{minipage}[t]{@COLUMN@}\vspace{0pt}\global\ptablefirsttrue #2\end{minipage}\par}
\newcommand{\tablegroup}[1]{\par\addvspace{12pt}\noindent\textit{#1}\par\nobreak\vspace{-4pt}}
\makeatother
"""
for _key, _value in (("GAP", GAP), ("SIZE", BODY_SIZE), ("SEP", TABCOLSEP), ("STRETCH", ARRAYSTRETCH), ("COLUMN", COLUMN)):
    MACROS = MACROS.replace(f"@{_key}@", _value)

READING = (
    r"\noindent\footnotesize\textit{Reading the tables.} Numbers are on the held-out folds and, in RQ1 and RQ2, on the \texttt{intact}"
    r" arrangement, unless a table says otherwise. Recall is the share of domain changes caught, and skill is recall minus"
    r" the mean recall of the same alarm train under random rotations. A budget is written as the samples per false alarm"
    r" it allows, from 250 to 10\,000; the strict budgets are 2\,000, 5\,000 and 10\,000, and strict recall is the mean of"
    r" recall over those three. False alarms are per 1\,000 samples; at high recall they are the mean over the recall"
    r" targets 0.8 and 0.9. Square brackets hold 95\% cluster-bootstrap intervals over streams. A pair $a/b$ counts the"
    r" budgets or targets at which a channel is ahead of / behind its reference on the paired stream bootstrap, at 5\% after"
    r" Holm's correction over all cells of one channel against one reference and one mode of a run;"
    r" at a recall target, ahead means fewer false alarms. A dash (--) is a target not reached on every fold,"
    r" or a cell that was not run. Terra Inc.\ is Terra Incognita and CivilComm.\ CivilComments; the five benchmarks are"
    r" those of RQ1 and RQ2, and fMoW is the sixth. RQ3's tables use detector ANY, seed 0 and every window"
    r" pair unless stated; there KS, MMD and BBSD read the activations or the softmax, and `PRE' and `whitened' after a"
    r" test's name put it on UW's features without and with the whitening. In the tables of leave-domain-out selection,"
    r" of the refits and of the other selection rules, KS, MMD, BBSD and the tests on UW's features keep the tail map pooled"
    r" over all streams (Section~\ref{sec:unitaware})."
)

_ENV = re.compile(r"\\begin\{(table\*?|longtable)\}.*?\\end\{\1\}", re.S)


def _braced(text, start):
    """The text of the group that opens at text[start] == '{', and the index after it."""
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start + 1:i], i + 1
    raise ValueError("unbalanced braces")


def parse(block):
    """A generator's table as a dict: label, title, notes, spec, body (the tabular's lines), long."""
    long = block.startswith(r"\begin{longtable}")
    caption, _ = _braced(block, block.index(r"\caption{") + len(r"\caption"))
    label = re.search(r"\\label\{(tab:[^}]+)\}", block).group(1)
    title, _, notes = caption.partition(SPLIT)
    env = "longtable" if long else "tabular"
    start = block.index(rf"\begin{{{env}}}") + len(rf"\begin{{{env}}}")
    spec, after = _braced(block, start)
    body = block[after:block.index(rf"\end{{{env}}}")]
    if long:   # the caption and the repeated head are set again by render()
        body = body[body.index(r"\endhead") + len(r"\endhead"):]
        head = re.search(r"\\toprule\n(.*?)\n\\midrule\n\\endfirsthead", block, re.S).group(1)
    else:
        head = None
    spec = spec.replace("|", r"@{\hskip 1.5em}")           # no vertical rules: a wider gap
    spec = ("" if spec.startswith("@{}") else "@{}") + spec + ("" if spec.endswith("@{}") else "@{}")   # rules end with the text
    return dict(label=label, title=" ".join(title.split()), notes=" ".join(notes.split()), spec=spec, body=body.strip("\n"),
                long=long, head=head)


def tables_in(text):
    """Every table of a generated file, by label."""
    return {t["label"]: t for t in (parse(m.group(0)) for m in _ENV.finditer(text))}, _ENV.sub("", text)


def render(t):
    """One table in the house style. A long table breaks over pages and takes the full width."""
    if t["long"]:
        return "\n".join([
            "{" + BODY_SIZE + rf"\setlength{{\tabcolsep}}{{{TABCOLSEP}}}\renewcommand{{\arraystretch}}{{{ARRAYSTRETCH}}}%",
            rf"\begin{{longtable}}{{{t['spec']}}}",
            rf"\caption{{{t['title']}}}\label{{{t['label']}}}\\", r"\toprule", t["head"], r"\midrule", r"\endfirsthead",
            r"\toprule", t["head"], r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot",
            t["body"].replace(r"\bottomrule", "").rstrip("\n"), r"\end{longtable}",
            (rf"\vspace{{-6pt}}\noindent\parbox{{\linewidth}}{{\centering {t['notes']}}}\par" if t["notes"] else "") + "}"])
    return "\n".join([rf"\ptable{{{t['title']}}}{{{t['label']}}}{{%", rf"\begin{{tabular}}{{{t['spec']}}}", t["body"],
                      r"\end{tabular}}{%", t["notes"] + "}"])
