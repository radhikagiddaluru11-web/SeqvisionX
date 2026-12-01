"""Phase 5.2: Causal temporal features computed strictly from timestamps [0:k]."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np


def compute_temporal_features(
    ts_epochs: np.ndarray,
    inter_secs: np.ndarray,
    ev_types: np.ndarray,
) -> dict[str, float]:
    """Compute duration, inter-event interval, acceleration, cart recency, and cyclical hour."""
    k = len(ts_epochs)
    t_first = float(ts_epochs[0])
    t_last = float(ts_epochs[-1])
    duration_sec = max(0.0, t_last - t_first)

    if k >= 2:
        dts = np.maximum(0.0, inter_secs[1:].astype(float))
        mean_dt = float(dts.mean())
        std_dt = float(dts.std()) if len(dts) > 1 else 0.0
        median_dt = float(np.median(dts))
        last_dt = float(dts[-1])
        first_dt = float(dts[0])
        mid = max(1, len(dts) // 2)
        early_dt = float(dts[:mid].mean())
        late_dt = float(dts[mid:].mean()) if mid < len(dts) else early_dt
        dwell_accel = float((late_dt + 1.0) / (early_dt + 1.0))
    else:
        mean_dt = std_dt = median_dt = last_dt = first_dt = 0.0
        dwell_accel = 1.0

    browsing_freq_per_min = float(k / (duration_sec / 60.0 + 1.0))

    cart_idx = np.where(ev_types == "cart")[0]
    if len(cart_idx) > 0:
        time_since_last_cart = max(0.0, t_last - float(ts_epochs[cart_idx[-1]]))
    else:
        time_since_last_cart = duration_sec + 1800.0

    # Cyclical UTC hour of prediction timestamp
    dt_utc = datetime.fromtimestamp(t_last, tz=timezone.utc)
    hour_frac = dt_utc.hour + dt_utc.minute / 60.0
    angle = 2.0 * math.pi * hour_frac / 24.0

    return {
        "prefix_duration_sec": duration_sec,
        "log_prefix_duration": float(math.log1p(duration_sec)),
        "mean_inter_event_sec": mean_dt,
        "std_inter_event_sec": std_dt,
        "median_inter_event_sec": median_dt,
        "last_inter_event_sec": last_dt,
        "first_inter_event_sec": first_dt,
        "browsing_freq_per_min": browsing_freq_per_min,
        "dwell_acceleration": dwell_accel,
        "time_since_last_cart_sec": time_since_last_cart,
        "hour_sin": float(math.sin(angle)),
        "hour_cos": float(math.cos(angle)),
    }
