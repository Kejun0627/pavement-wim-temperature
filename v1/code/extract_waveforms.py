"""Reproducible multichannel vibration descriptors; no vehicle labels are read.

Inputs are the five acceleration channels and vib_index metadata only.  ``evt``
uses the supplied event window, which was previously estimated using WIM speed
and axle count. ``full`` and ``auto`` do not use those indices, although the
supplied clips themselves were selected/cropped upstream. Therefore none of
these experiments establish end-to-end autonomous detection performance.

Amplitude units are g after division by 1350 mV/g. Envelope area is g*s, NOT
force impulse. Squared-acceleration integrals are g^2*s, NOT mechanical energy.

Usage: python extract_waveforms.py [--dataset PATH] [--output PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, hilbert

FS = 1000.0
MV_PER_G = 1350.0
EPS = 1e-15
CHANNELS = [f"acce{j}" for j in range(11, 16)]
BANDS = [(0, 20), (20, 40), (40, 80), (80, 150), (150, 300), (300, 501)]


def envelope(x):
    """Hilbert amplitude with a fixed 15 ms rectangular smoother."""
    raw = np.abs(hilbert(x, axis=0))
    return np.stack([np.convolve(raw[:, j], np.ones(15) / 15, "same")
                     for j in range(x.shape[1])], axis=1)


def autonomous_window(env):
    """Signal-only support around the strongest pooled envelope excursion.

    Edge baseline uses 200 ms at each end; threshold is baseline + 5 scaled
    MAD, bounded below by 10% of the maximum envelope. Active runs separated
    by <=180 ms are joined. A fixed 30 ms margin is then added. These settings
    are a priori feature definitions, not selected using held-out targets.
    """
    pooled = np.sqrt(np.sum(env ** 2, axis=1))
    edge_n = min(200, len(pooled) // 5)
    edge = np.r_[pooled[:edge_n], pooled[-edge_n:]]
    med = np.median(edge)
    mad = 1.4826 * np.median(np.abs(edge - med))
    threshold = max(med + 5 * mad, 0.10 * np.max(pooled))
    center = int(np.argmax(pooled))
    active = np.flatnonzero(pooled >= threshold)
    if not len(active):
        return max(0, center - 250), min(len(pooled), center + 251)
    runs = np.split(active, np.flatnonzero(np.diff(active) > 180) + 1)
    run = next((r for r in runs if r[0] <= center <= r[-1]), np.array([center]))
    return max(0, int(run[0]) - 30), min(len(pooled), int(run[-1]) + 31)


def summarize_window(x, env, noise_rms, prefix, detailed=True):
    n = len(x)
    out = {prefix + "duration_s": n / FS}
    rms = np.sqrt(np.mean(x * x, axis=0))
    rms_net = np.sqrt(np.maximum(rms ** 2 - noise_rms ** 2, 0))
    area = np.sum(env, axis=0) / FS
    abs_area = np.sum(np.abs(x), axis=0) / FS
    peaks = np.max(env, axis=0)
    peak_abs = np.max(np.abs(x), axis=0)
    for j in range(5):
        base = prefix + f"ch{j + 11}_"
        out.update({base + "env_area": area[j], base + "abs_area": abs_area[j],
                    base + "rms": rms[j], base + "rms_net": rms_net[j],
                    base + "env_peak": peaks[j], base + "peak": peak_abs[j],
                    base + "crest": peak_abs[j] / max(rms[j], EPS),
                    base + "snr": rms[j] / max(noise_rms[j], EPS)})
    area_sum = max(np.sum(area), EPS)
    shares = area / area_sum
    centroid = np.dot(shares, np.arange(5))
    out.update({prefix + "env_area_sum": np.sum(area),
                prefix + "env_area_max": np.max(area),
                prefix + "env_area_l2": np.linalg.norm(area),
                prefix + "spatial_entropy": -np.sum(shares * np.log(shares + EPS)) / np.log(5),
                prefix + "spatial_centroid": centroid,
                prefix + "spatial_width": np.sqrt(np.dot(shares, (np.arange(5) - centroid) ** 2)),
                prefix + "rms_net_l2": np.linalg.norm(rms_net),
                prefix + "rms_l2": np.linalg.norm(rms)})
    for j in range(5):
        out[prefix + f"share{j + 11}"] = shares[j]

    pooled = np.sqrt(np.sum(env ** 2, axis=1))
    total = max(pooled.sum(), EPS)
    cdf = np.cumsum(pooled) / total
    times = np.arange(n) / FS
    mean_time = np.dot(pooled, times) / total
    std_time = np.sqrt(np.dot(pooled, (times - mean_time) ** 2) / total)
    out[prefix + "temporal_sd_s"] = std_time
    qtimes = {}
    for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]:
        qtimes[q] = min(np.searchsorted(cdf, q), n - 1) / FS
    for lo, hi in [(0.05, 0.95), (0.10, 0.90), (0.25, 0.75)]:
        out[prefix + f"width{int(lo*100)}_{int(hi*100)}_s"] = qtimes[hi] - qtimes[lo]
    out[prefix + "temporal_asymmetry"] = (qtimes[0.90] + qtimes[0.10] - 2 * qtimes[0.50]) / max(qtimes[0.90] - qtimes[0.10], 1 / FS)
    out[prefix + "halfmax_duration_s"] = np.sum(pooled >= np.max(pooled) / 2) / FS
    for distance in [15, 40, 80]:
        pk, _ = find_peaks(pooled, prominence=np.max(pooled) * 0.15, distance=distance)
        out[prefix + f"peak_count_{distance}ms"] = len(pk)
        out[prefix + f"peak_gap_{distance}ms_s"] = np.median(np.diff(pk)) / FS if len(pk) > 1 else 0

    # Power is a window-normalized acceleration spectrum, not a force spectrum.
    win = np.hanning(n)
    pxx = np.abs(np.fft.rfft(x * win[:, None], axis=0)) ** 2
    pxx *= 2 / max(np.sum(win ** 2) * n, EPS)
    pxx[0] *= .5
    if n % 2 == 0:
        pxx[-1] *= .5
    freq = np.fft.rfftfreq(n, 1 / FS)
    spectrum = pxx.sum(axis=1)
    norm = max(spectrum.sum(), EPS)
    prob = spectrum / norm
    out[prefix + "spectral_centroid_hz"] = np.dot(prob, freq)
    out[prefix + "spectral_entropy"] = -np.sum(prob * np.log(prob + EPS)) / max(np.log(len(prob)), 1)
    out[prefix + "spectral_peak_hz"] = freq[np.argmax(spectrum)]
    for lo, hi in BANDS:
        mask = (freq >= lo) & (freq < hi)
        band = pxx[mask].sum(axis=0)
        out[prefix + f"band{lo}_{hi}_rms"] = np.sqrt(band.sum())
        out[prefix + f"band{lo}_{hi}_fraction"] = band.sum() / norm
        if detailed:
            for j in range(5):
                out[prefix + f"ch{j + 11}_band{lo}_{hi}_rms"] = np.sqrt(band[j])
    if detailed:
        xc = x - x.mean(axis=0)
        denom = np.sqrt(np.sum(xc ** 2, axis=0))
        corr = (xc.T @ xc) / np.maximum(denom[:, None] * denom[None, :], EPS)
        for j in range(4):
            out[prefix + f"corr{j + 11}_{j + 12}"] = corr[j, j + 1]
    return {key: float(value) for key, value in out.items()}


def extract_array(raw, i0, i1):
    """Return deterministic features from an n x 5 mV array and stored indices."""
    x = np.asarray(raw, float) / MV_PER_G
    if not np.isfinite(x).all() or x.shape[1] != 5 or len(x) < 100:
        raise ValueError("Expected finite n x 5 acceleration samples, n >= 100")
    x -= np.median(x, axis=0)
    edge_n = min(250, len(x) // 5)
    edges = np.concatenate([x[:edge_n], x[-edge_n:]])
    noise_rms = 1.4826 * np.median(np.abs(edges - np.median(edges, axis=0)), axis=0)
    env = envelope(x)
    auto0, auto1 = autonomous_window(env)
    i0, i1 = max(0, int(i0)), min(len(x), int(i1) + 1)
    if i1 - i0 < 50:
        raise ValueError("Invalid supplied event crop")
    features = {}
    for name, lo, hi, detailed in [("evt", i0, i1, True),
                                   ("full", 0, len(x), False),
                                   ("auto", auto0, auto1, False)]:
        features.update(summarize_window(x[lo:hi], env[lo:hi], noise_rms,
                                        f"w_{name}_", detailed))
    for j in range(5):
        features[f"w_noise_ch{j + 11}_rms"] = float(noise_rms[j])
    features["w_evt_full_area_ratio"] = features["w_evt_env_area_sum"] / max(features["w_full_env_area_sum"], EPS)
    features["w_auto_full_area_ratio"] = features["w_auto_env_area_sum"] / max(features["w_full_env_area_sum"], EPS)
    return features


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=root / "WIM数据集_2026-08-04" / "WIM数据集_2026-08-04")
    parser.add_argument("--output", type=Path, default=root / "v1" / "data" / "waveform_features.csv")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    index = pd.read_csv(args.dataset / "02_标签与温度" / "vib_index.csv")
    if args.limit:
        index = index.head(args.limit)
    if index.ts.duplicated().any():
        raise ValueError("Duplicate timestamps")
    start = time.time()
    rows = []
    source_hash = hashlib.sha256()
    for k, row in enumerate(index.itertuples(index=False), 1):
        path = args.dataset / "01_原始振动" / row.file
        source_hash.update(path.read_bytes())
        raw = pd.read_csv(path, usecols=CHANNELS)[CHANNELS].to_numpy(float)
        features = extract_array(raw, row.i0_local, row.i1_local)
        rows.append({"ts": row.ts, **features})
        if k % 200 == 0:
            print(f"{k}/{len(index)} waveforms; {time.time()-start:.1f} s", flush=True)
    result = pd.DataFrame(rows)
    if not np.isfinite(result.drop(columns="ts").to_numpy()).all():
        raise ValueError("Nonfinite extracted features")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    metadata = dict(n_events=len(result), n_features=len(result.columns)-1,
                    sample_rate_hz=FS, conversion_mV_per_g=MV_PER_G,
                    waveform_content_sha256=source_hash.hexdigest(),
                    runtime_seconds=time.time()-start,
                    labels_read=False, event_crop_metadata_used=True,
                    prefix_semantics={"w_evt_": "Provided window, upstream WIM speed/axle dependent",
                                      "w_full_": "Entire provided clip; conditional on upstream clip selection",
                                      "w_auto_": "Signal-only window inside provided clip; conditional on upstream clip selection"},
                    important_units={"env_area": "g*s, not force impulse", "rms": "g", "duration": "s"},
                    feature_columns=result.columns[1:].tolist())
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {result.shape} to {args.output}; {time.time()-start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
