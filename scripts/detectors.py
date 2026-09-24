# Page-Hinkley; CUSUM; ADWIN, Bifet and Gavalda 2007
import numpy as np


class PageHinkley:

    def __init__(self, min_instances=30, delta=0.005, lambda_=None):
        self.min_instances = min_instances
        self.delta = delta
        self.lambda_ = 50.0 if lambda_ is None else lambda_
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = 0.0
        self.cum = 0.0
        self.cum_min = 0.0

    def update(self, error):
        self.n += 1
        self.mean += (error - self.mean) / self.n
        self.cum += error - self.mean - self.delta
        self.cum_min = min(self.cum_min, self.cum)
        if self.n < self.min_instances:
            return "ok"
        return "drift" if self.cum - self.cum_min > self.lambda_ else "ok"


class CUSUM:

    def __init__(self, min_instances=30, k=0.02, h=5.0):
        self.min_instances = min_instances
        self.k = k
        self.h = h
        self.reset()

    def reset(self):
        self.n = 0
        self.mu0 = None
        self.warmup = 0.0
        self.s = 0.0

    def update(self, error):
        self.n += 1
        if self.n <= self.min_instances:
            self.warmup += error
            if self.n == self.min_instances:
                self.mu0 = self.warmup / self.min_instances
            return "ok"
        self.s = max(0.0, self.s + error - self.mu0 - self.k)
        return "drift" if self.s > self.h else "ok"


class ADWIN:

    def __init__(self, delta=0.002, max_buckets=5, min_window=10):
        self.delta = delta
        self.max_buckets = max_buckets
        self.min_window = min_window
        self.reset()

    def reset(self):
        self.buckets = []
        self.total = 0.0
        self.n = 0

    def _compress(self):
        i = 0
        while i < len(self.buckets):
            if len(self.buckets[i]) > self.max_buckets:
                a, b = self.buckets[i].pop(0), self.buckets[i].pop(0)
                merged = [a[0] + b[0], a[1] + b[1]]
                if i + 1 == len(self.buckets):
                    self.buckets.append([])
                self.buckets[i + 1].append(merged)
            i += 1

    def update(self, error):
        self.n += 1
        self.total += error
        if not self.buckets:
            self.buckets.append([])
        self.buckets[0].append([float(error), 1])
        self._compress()
        if self.n < self.min_window:
            return "ok"
        return "drift" if self._shrink() else "ok"

    def _shrink(self):
        flat = [b for row in self.buckets for b in row]
        if len(flat) < 2:
            return False
        mean = self.total / self.n
        var = mean * (1 - mean)
        n0, s0 = 0, 0.0
        for row_i in range(len(self.buckets) - 1, -1, -1):
            for b in self.buckets[row_i]:
                n0 += b[1]
                s0 += b[0]
                n1 = self.n - n0
                if n0 < self.min_window or n1 < self.min_window:
                    continue
                m = 1.0 / (1.0 / n0 + 1.0 / n1)
                dd = np.log(2.0 * np.log(self.n) / self.delta) if self.n > 2 else 1.0
                eps = np.sqrt(2.0 / m * var * dd) + 2.0 / (3.0 * m) * dd
                if abs(s0 / n0 - (self.total - s0) / n1) > eps:
                    self.reset()
                    return True
        return False


class FrozenDDM:

    def __init__(self, warmup=500, min_instances=30, warn_level=2.0, drift_level=3.0):
        self.warmup = warmup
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
        if self.n <= self.warmup and self.p + s < self.p_min + self.s_min:
            self.p_min, self.s_min = self.p, s
        if self.p + s >= self.p_min + self.drift_level * self.s_min:
            return "drift"
        if self.p + s >= self.p_min + self.warn_level * self.s_min:
            return "warn"
        return "ok"


def page_hinkley(**kw):
    return PageHinkley(**kw)


def cusum(**kw):
    return CUSUM(**kw)


def adwin(**kw):
    return ADWIN(**kw)


GRIDS = {
    "DDM-frozen": (lambda v: FrozenDDM(warn_level=min(2.0, v - 0.1), drift_level=v),
                   [round(x, 2) for x in np.arange(1.5, 6.01, 0.1)]),
    "PH": (lambda v: PageHinkley(lambda_=v), [round(x, 1) for x in np.arange(5.0, 120.1, 2.5)]),
    "CUSUM": (lambda v: CUSUM(h=v), [round(x, 2) for x in np.arange(1.0, 25.1, 0.5)]),
    "ADWIN": (lambda v: ADWIN(delta=v),
              [float(f"{x:.1e}") for x in np.logspace(-1, -8, 32)]),
}

REFERENCE = {"DDM": "adaptive (running minimum of p+s)",
             "PH": "adaptive (running minimum of the cumulative sum)",
             "ADWIN": "adaptive (the window itself)",
             "EDDM": "adaptive (running maximum of the spacing statistic)",
             "CUSUM": "frozen after warm-up (mu0)",
             "DDM-frozen": "frozen after warm-up (p_min, s_min)",
             "RDDM": "adaptive (running minimum of p+s over a bounded recent window)"}

REFERENCE_SHORT = {"DDM": "adaptive", "PH": "adaptive", "ADWIN": "adaptive",
                   "EDDM": "adaptive", "CUSUM": "frozen", "DDM-frozen": "frozen",
                   "RDDM": "adaptive"}

FAMILY = {"DDM": "adaptive reference", "PH": "adaptive reference",
          "ADWIN": "adaptive reference", "EDDM": "adaptive reference",
          "CUSUM": "frozen reference", "DDM-frozen": "frozen reference",
          "RDDM": "adaptive reference"}


def _selftest():
    rng = np.random.default_rng(0)
    for name, make in (("PageHinkley", lambda: PageHinkley()),
                       ("CUSUM", lambda: CUSUM()),
                       ("ADWIN", lambda: ADWIN()),
                       ("FrozenDDM", lambda: FrozenDDM())):
        quiet = (rng.random(20000) < 0.2).astype(int)
        d, fired = make(), 0
        for e in quiet:
            if d.update(int(e)) == "drift":
                fired += 1
                d.reset()
        rate = fired / len(quiet) * 1000
        assert rate < 5, f"{name}: {rate:.2f} alarms per 1000 on a stationary stream"

        jump = np.r_[(rng.random(5000) < 0.2).astype(int),
                     (rng.random(5000) < 0.6).astype(int)]
        d, delay = make(), None
        for t, e in enumerate(jump):
            if d.update(int(e)) == "drift":
                if t >= 5000:
                    delay = t - 5000
                    break
                d.reset()
        assert delay is not None and delay < 1000, f"{name}: jump missed or slow ({delay})"
        print(f"{name} self-test passed (quiet {rate:.2f}/1000, jump delay {delay})")


if __name__ == "__main__":
    _selftest()
