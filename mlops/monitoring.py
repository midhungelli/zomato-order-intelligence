"""In-process monitoring for the API (Part E task 4): a counter, a gauge and a latency distribution."""
from collections import deque

import numpy as np


class Monitor:
    def __init__(self, window=100):
        self.total_predictions = 0           # counter
        self.total_errors = 0                # counter
        self._flags = deque(maxlen=window)   # gauge source: last 100 cancel-risk flags
        self.latencies_ms = []               # distribution

    def record(self, latency_ms, endpoint, flag=None, error=False):
        self.total_predictions += 1
        self.total_errors += int(error)
        self.latencies_ms.append(float(latency_ms))
        if endpoint == "/predict/cancel-risk" and flag is not None:
            self._flags.append(int(flag))

    def flagged_share_last_100(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        return float(np.mean(self._flags)) if self._flags else 0.0

    def latency_percentiles(self):
        a = np.asarray(self.latencies_ms) if self.latencies_ms else np.zeros(1)
        return {"p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99))}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "cancel_flagged_share_last_100": self.flagged_share_last_100(), **self.latency_percentiles()}
