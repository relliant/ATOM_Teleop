import pickle
from pathlib import Path

import numpy as np


DIFFICULTY_METRIC_KEYS = ("r_high", "c_spec", "H_spec", "J_jerk")
DIFFICULTY_SCORE_VERSION = "spectral_jerk_v1"


def _zero_metrics():
    return {key: 0.0 for key in DIFFICULTY_METRIC_KEYS}


def compute_difficulty_metrics(dof_pos, fps, high_freq_ratio=0.25, eps=1e-12):
    if dof_pos is None:
        return _zero_metrics()
    dof_pos = np.asarray(dof_pos, dtype=np.float64)
    if dof_pos.ndim == 1:
        dof_pos = dof_pos[:, None]
    if dof_pos.ndim != 2 or dof_pos.size == 0:
        return _zero_metrics()

    try:
        fps = float(fps)
    except (TypeError, ValueError):
        return _zero_metrics()

    if fps <= 0.0 or dof_pos.shape[0] < 2:
        return _zero_metrics()

    q = dof_pos - np.mean(dof_pos, axis=0, keepdims=True)
    power = np.abs(np.fft.rfft(q, axis=0)) ** 2
    freqs = np.fft.rfftfreq(q.shape[0], d=1.0 / fps)

    power = power[1:]
    freqs = freqs[1:]
    if power.shape[0] == 0:
        return _zero_metrics()

    total_power = np.sum(power, axis=0)
    valid = total_power > eps
    nyquist = fps / 2.0

    r_high = 0.0
    c_spec = 0.0
    H_spec = 0.0

    if np.any(valid):
        high_mask = freqs > high_freq_ratio * nyquist
        high_power = np.sum(power[high_mask], axis=0) if np.any(high_mask) else np.zeros_like(total_power)
        r_high_per_dof = np.zeros_like(total_power)
        r_high_per_dof[valid] = high_power[valid] / (total_power[valid] + eps)
        r_high = float(np.mean(r_high_per_dof[valid]))

        centroid_per_dof = np.zeros_like(total_power)
        centroid_per_dof[valid] = np.sum(freqs[:, None] * power[:, valid], axis=0) / (total_power[valid] + eps)
        c_spec = float(np.mean(centroid_per_dof[valid]) / (nyquist + eps))

        if power.shape[0] > 1:
            probs = np.zeros_like(power)
            probs[:, valid] = power[:, valid] / (total_power[valid][None, :] + eps)
            entropy_per_dof = -np.sum(probs[:, valid] * np.log(probs[:, valid] + eps), axis=0)
            entropy_per_dof = entropy_per_dof / (np.log(power.shape[0]) + eps)
            H_spec = float(np.mean(entropy_per_dof))

    J_jerk = 0.0
    if dof_pos.shape[0] >= 4:
        dt = 1.0 / fps
        vel = np.gradient(dof_pos, dt, axis=0)
        acc = np.gradient(vel, dt, axis=0)
        jerk = np.gradient(acc, dt, axis=0)
        J_jerk = float(np.sqrt(np.mean(jerk ** 2)))

    return {
        "r_high": float(np.clip(r_high, 0.0, None)),
        "c_spec": float(np.clip(c_spec, 0.0, None)),
        "H_spec": float(np.clip(H_spec, 0.0, None)),
        "J_jerk": float(np.clip(J_jerk, 0.0, None)),
    }


def fit_difficulty_normalization(metrics_list, lower_percentile=5.0, upper_percentile=95.0, eps=1e-12):
    stats = {}
    for key in DIFFICULTY_METRIC_KEYS:
        values = np.array([metrics.get(key, 0.0) for metrics in metrics_list], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            lo, hi = 0.0, 1.0
        else:
            lo = float(np.percentile(values, lower_percentile))
            hi = float(np.percentile(values, upper_percentile))
            if hi - lo <= eps:
                hi = lo + 1.0
        stats[key] = {"lo": lo, "hi": hi}
    return stats


def normalize_difficulty_metrics(metrics, stats, eps=1e-12):
    normalized = {}
    for key in DIFFICULTY_METRIC_KEYS:
        value = float(metrics.get(key, 0.0))
        lo = float(stats.get(key, {}).get("lo", 0.0))
        hi = float(stats.get(key, {}).get("hi", lo + 1.0))
        normalized[key] = float(np.clip((value - lo) / (hi - lo + eps), 0.0, 1.0))
    return normalized


def compute_difficulty_score(norm_metrics):
    values = [float(norm_metrics.get(key, 0.0)) for key in DIFFICULTY_METRIC_KEYS]
    return float(np.sum(values))


def annotate_motion_with_raw_difficulty(motion_data):
    metrics = compute_difficulty_metrics(motion_data.get("dof_pos"), motion_data.get("fps"))
    motion_data["difficulty_metrics"] = metrics
    motion_data["difficulty_score_version"] = DIFFICULTY_SCORE_VERSION
    return motion_data


def annotate_motion_with_difficulty_score(motion_data, stats):
    annotate_motion_with_raw_difficulty(motion_data)
    norm_metrics = normalize_difficulty_metrics(motion_data["difficulty_metrics"], stats)
    motion_data["difficulty_components_norm"] = norm_metrics
    motion_data["difficulty_score"] = compute_difficulty_score(norm_metrics)
    return motion_data


def annotate_pkl_folder_with_difficulty(folder):
    records = []
    for path in sorted(Path(folder).rglob("*.pkl")):
        with open(path, "rb") as f:
            motion_data = pickle.load(f)
        if not isinstance(motion_data, dict) or "dof_pos" not in motion_data or "fps" not in motion_data:
            continue
        metrics = compute_difficulty_metrics(motion_data.get("dof_pos"), motion_data.get("fps"))
        records.append((path, metrics))

    if not records:
        return None

    stats = fit_difficulty_normalization([metrics for _, metrics in records])
    for path, metrics in records:
        with open(path, "rb") as f:
            motion_data = pickle.load(f)
        motion_data["difficulty_metrics"] = metrics
        motion_data["difficulty_score_version"] = DIFFICULTY_SCORE_VERSION
        norm_metrics = normalize_difficulty_metrics(metrics, stats)
        motion_data["difficulty_components_norm"] = norm_metrics
        motion_data["difficulty_score"] = compute_difficulty_score(norm_metrics)
        with open(path, "wb") as f:
            pickle.dump(motion_data, f)

    return stats
