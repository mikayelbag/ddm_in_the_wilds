"""Reactive Drift Detection Method (RDDM), Barros et al., ESWA 90 (2017) 344-355.

RDDM is DDM with a reactive step. DDM's reference statistics are computed over the whole
concept, so in a long stable concept the running mean becomes insensitive and drifts are
detected late or not at all. RDDM periodically discards the older part of the concept and
recomputes DDM's statistics from only the most recent `min_concept` predictions, which
restores sensitivity without touching the base learner.

Two things trigger that recomputation:

- a DDM drift, which is also signalled to the caller as "drift"; and
- a concept that has run for `max_concept` instances without a warning, which is an
  internal recalculation only and is NOT signalled - the paper calls this an RDDM drift,
  and it never fires during a warning period.

A warning that persists for `warn_limit` instances is also promoted to a drift, on the
reasoning that a concept drift has probably occurred even though DDM did not fire.

Follows Algorithm 1 of the paper, including its MOA initialisation (m_n = 1, m_p = 1,
m_s = 0, and the three minima at +inf). Defaults are the paper's: n = 129,
alpha_w = 1.773, alpha_d = 2.258, max = 40000, min = 7000, warnLimit = 1400. Note that
`max_concept` and `min_concept` were tuned on streams of 100k to 3M instances; on a stream
shorter than `min_concept` the stored window never fills. RDDM is still not equivalent to
DDM there: the reactive step also governs the post-alarm reset, where DDM restarts from an
empty reference and RDDM rebuilds one from the predictions it retained.
"""
from collections import deque

import numpy as np


class RDDM:

    def __init__(self, min_instances=129, warn_level=1.773, drift_level=2.258,
                 max_concept=40000, min_concept=7000, warn_limit=1400):
        self.min_instances = min_instances
        self.warn_level = warn_level
        self.drift_level = drift_level
        self.max_concept = max_concept
        self.min_concept = min_concept
        self.warn_limit = warn_limit
        self.stored = deque(maxlen=min_concept)
        self._pending = False
        self._clear()

    def _clear(self):
        # MOA's DDM resetLearning(), which RDDM line 2 and line 8 both call.
        self.n = 1
        self.p = 1.0
        self.s = 0.0
        self.p_min = np.inf
        self.s_min = np.inf
        self.ps_min = np.inf
        self.num_warnings = 0
        self.num_inst_concept = 0

    def _absorb(self, error):
        """Algorithm 1 lines 13-16 and 18-21 for one prediction."""
        self.p += (error - self.p) / self.n
        self.s = (self.p * (1 - self.p) / self.n) ** 0.5
        self.n += 1
        self.num_inst_concept += 1
        if self.num_inst_concept >= self.min_instances and self.p + self.s < self.ps_min:
            self.p_min, self.s_min = self.p, self.s
            self.ps_min = self.p + self.s

    def reset(self):
        """Recompute the statistics from the stored recent window (lines 7-11).

        This is RDDM's reactive step, not a cold restart: the caller signals the end of a
        concept and the detector rebuilds its reference from the predictions it kept.
        """
        kept = list(self.stored)
        self._clear()
        for e in kept:
            self._absorb(e)
        self.num_inst_concept = 0
        self.num_warnings = 0
        self._pending = False

    def update(self, error):
        if self._pending:
            self.reset()
        self.stored.append(int(error))
        self._absorb(int(error))

        warning_level = False
        state = "ok"
        if self.p + self.s > self.p_min + self.drift_level * self.s_min:
            self._pending = True
            state = "drift"
            if self.num_warnings == 0:
                self.stored = deque([int(error)], maxlen=self.min_concept)
        elif self.p + self.s > self.p_min + self.warn_level * self.s_min:
            if self.num_warnings >= self.warn_limit:
                self._pending = True
                state = "drift"
                self.stored = deque([int(error)], maxlen=self.min_concept)
            else:
                warning_level = True
                state = "warn"
                self.num_warnings += 1
        else:
            self.num_warnings = 0

        # RDDM drift: recalculation without a signal, and never under warning.
        if self.num_inst_concept >= self.max_concept and not warning_level:
            self._pending = True
        return state


def _selftest():
    from ddm import DDM

    rng = np.random.default_rng(0)
    stable = (rng.random(20000) < 0.10).astype(int)

    def false_alarms(make):
        d, n = make(), 0
        for e in stable:
            if d.update(int(e)) == "drift":
                n += 1
                d.reset()
        return n

    alarms = false_alarms(RDDM)
    ddm_alarms = false_alarms(DDM)
    rate = alarms / len(stable) * 1000
    # RDDM is deliberately more sensitive than DDM (alpha_d 2.258 against 3.0), so it may
    # alarm more often on a stationary stream; it must still be a rare event.
    assert rate <= 1.0, f"RDDM raised {rate:.2f} alarms per 1000 on a stationary stream"
    assert alarms >= ddm_alarms, "RDDM should not be less sensitive than DDM at defaults"

    shifted = np.r_[(rng.random(5000) < 0.10).astype(int),
                    (rng.random(5000) < 0.40).astype(int)]
    d, fired = RDDM(), None
    for t, e in enumerate(shifted):
        if d.update(e) == "drift" and t >= 5000:
            fired = t - 5000
            break
    assert fired is not None and fired < 500, f"RDDM missed an abrupt shift ({fired})"

    # The reactive step must actually shorten the reference: after a reset the detector
    # holds at most min_concept observations, not the whole stream.
    d = RDDM(min_concept=100)
    for e in stable[:5000]:
        d.update(e)
    d.reset()
    assert d.n - 1 <= 100, f"reset kept {d.n - 1} observations, expected <= 100"
    print(f"RDDM self-test passed: {alarms} false alarms in 20000 stable samples "
          f"against DDM's {ddm_alarms}; abrupt shift caught after {fired} samples")


if __name__ == "__main__":
    _selftest()
