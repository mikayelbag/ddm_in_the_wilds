# EDDM, Baena-Garcia et al. 2006
import numpy as np


class EDDM:

    def __init__(self, min_errors=30, warn_level=0.95, drift_level=0.90):
        self.min_errors = min_errors
        self.warn_level = warn_level
        self.drift_level = drift_level
        self.reset()

    def reset(self):
        self.n = 0
        self.n_errors = 0
        self.last_error = None
        self.mean = 0.0
        self.m2 = 0.0
        self.max_score = 0.0

    def update(self, error):
        self.n += 1
        if not error:
            return "ok"
        self.n_errors += 1
        if self.last_error is None:
            self.last_error = self.n
            return "ok"
        gap = self.n - self.last_error
        self.last_error = self.n
        k = self.n_errors - 1
        delta = gap - self.mean
        self.mean += delta / k
        self.m2 += delta * (gap - self.mean)
        std = (self.m2 / k) ** 0.5 if k > 1 else 0.0
        score = self.mean + 2 * std
        if score > self.max_score:
            self.max_score = score
        if self.n_errors < self.min_errors or self.max_score == 0:
            return "ok"
        ratio = score / self.max_score
        if ratio < self.drift_level:
            return "drift"
        if ratio < self.warn_level:
            return "warn"
        return "ok"


def eddm(**kwargs):
    return EDDM(**kwargs)


def ddm(**kwargs):
    from ddm import DDM
    return DDM(**kwargs)


DETECTORS = {"DDM": ddm, "EDDM": eddm}


def _selftest():
    for seed in range(5):
        rng = np.random.default_rng(seed)
        quiet = (rng.random(20000) < 0.2).astype(int)
        d, fired = EDDM(), 0
        for e in quiet:
            if d.update(e) == "drift":
                fired += 1
                d.reset()
        assert fired / len(quiet) * 1000 < 3, f"{fired} alarms on a stationary stream"

        jump = np.r_[quiet[:5000], (rng.random(3000) < 0.6).astype(int)]
        d, delay = EDDM(), None
        for t, e in enumerate(jump):
            if d.update(e) == "drift":
                if t >= 5000:
                    delay = t - 5000
                    break
                d.reset()
        assert delay is not None and delay < 500, f"jump missed or slow: {delay}"
    print("EDDM self-test passed")


if __name__ == "__main__":
    _selftest()
