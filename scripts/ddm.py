# DDM, Gama et al. 2004
import numpy as np


class DDM:

    def __init__(self, min_instances=30, warn_level=2.0, drift_level=3.0):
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
        s = (self.p * (1 - self.p) / self.n) ** 0.5
        if self.n < self.min_instances:
            return "ok"
        if self.p + s < self.p_min + self.s_min:
            self.p_min, self.s_min = self.p, s
        if self.p + s >= self.p_min + self.drift_level * self.s_min:
            return "drift"
        if self.p + s >= self.p_min + self.warn_level * self.s_min:
            return "warn"
        return "ok"


def run_stream(errors, tau, detector=None):
    detector = detector or DDM()
    false_alarms = 0
    for t, e in enumerate(errors):
        if detector.update(e) != "drift":
            continue
        if t < tau:
            false_alarms += 1
            detector.reset()
            continue
        return t - tau, false_alarms
    return None, false_alarms


def prefix_stream(errors, seen_idx, target_idx, ref_size=1500, rng=None):
    rng = rng or np.random.default_rng(0)
    prefix = rng.permutation(seen_idx)[:ref_size]
    order = np.concatenate([prefix, target_idx])
    return errors[order], len(prefix)
