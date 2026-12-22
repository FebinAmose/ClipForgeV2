import subprocess
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

from ..config import FFMPEG_BIN


def analyze_audio_spikes(video_path: str, chunk_sec: float = 0.5) -> List[Dict[str, Any]]:
    """
    Stream audio energy in bounded chunks and detect genuine vocal reactions,
    laughter, shouting, and explosions relative to a local rolling baseline.
    """
    p = Path(video_path)
    if not p.is_file():
        return []

    sample_rate = 8000
    samples_per_chunk = max(1, int(sample_rate * chunk_sec))
    chunk_bytes = samples_per_chunk * 2  # s16le mono
    # Read 120 chunks (60s) per batch so multi-hour VODs stay constant-memory.
    read_bytes = chunk_bytes * 120

    raw_cmd = [
        FFMPEG_BIN,
        "-v", "error",
        "-i", str(p),
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "s16le",
        "-"
    ]

    rms_values: List[float] = []
    peak_values: List[float] = []

    try:
        proc = subprocess.Popen(raw_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        leftover = b""
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(read_bytes)
            if not buf:
                break
            data = leftover + buf
            usable_len = (len(data) // chunk_bytes) * chunk_bytes
            leftover = data[usable_len:]
            if usable_len == 0:
                continue

            samples = np.frombuffer(data[:usable_len], dtype=np.int16).astype(np.float32)
            blocks = samples.reshape(-1, samples_per_chunk)
            block_rms = np.sqrt(np.mean(blocks ** 2, axis=1))
            block_peak = np.max(np.abs(blocks), axis=1)
            rms_values.extend(block_rms.tolist())
            peak_values.extend(block_peak.tolist())
        proc.wait()
    except Exception as e:
        print(f"[AudioDetector] Streaming audio analysis error: {e}")
        return []

    if len(rms_values) < 4:
        return []

    rms = np.asarray(rms_values, dtype=np.float32)
    peaks = np.asarray(peak_values, dtype=np.float32)

    # Global floor prevents false triggers during long stretches of near-silence.
    nonzero = rms[rms > 25.0]
    global_median = float(np.median(nonzero)) if len(nonzero) else float(np.median(rms))
    global_floor = max(120.0, global_median * 0.75)

    # Local +/- 30s rolling baseline detects sudden reactions over music/driving.
    half_win = max(10, int(30.0 / chunk_sec))
    n = len(rms)
    raw_hits = []

    for idx in range(n):
        lo = max(0, idx - half_win)
        hi = min(n, idx + half_win + 1)
        window_rms = rms[lo:hi]
        local_med = float(np.median(window_rms))
        mad = float(np.median(np.abs(window_rms - local_med))) * 1.4826
        baseline = max(global_floor, local_med)
        ratio = float(rms[idx] / (baseline + 1e-5))
        z_score = float((rms[idx] - local_med) / max(mad, baseline * 0.25, 1.0))

        # Crest / transient factor catches sharp laughs, screams, gunshots.
        crest = float(peaks[idx] / (rms[idx] + 1.0))
        is_spike = (ratio >= 1.55 and z_score >= 1.8) or (ratio >= 1.95) or (ratio >= 1.35 and crest >= 4.8 and rms[idx] >= global_floor * 1.4)
        if is_spike:
            raw_hits.append((idx, ratio, z_score))

    if not raw_hits:
        return []

    # Merge contiguous or near-adjacent spikes (gap <= 2.0s) into reaction bursts.
    max_gap_chunks = max(1, int(2.0 / chunk_sec))
    bursts: List[Dict[str, Any]] = []
    cur_start, cur_end, max_ratio, max_z = raw_hits[0][0], raw_hits[0][0], raw_hits[0][1], raw_hits[0][2]

    for idx, ratio, z_score in raw_hits[1:]:
        if idx - cur_end <= max_gap_chunks:
            cur_end = idx
            max_ratio = max(max_ratio, ratio)
            max_z = max(max_z, z_score)
        else:
            bursts.append({
                "start": round(cur_start * chunk_sec, 2),
                "end": round((cur_end + 1) * chunk_sec, 2),
                "energy_ratio": round(max_ratio, 2),
                "z_score": round(max_z, 2),
                "type": "shout_or_explosion" if max_ratio >= 2.3 or max_z >= 3.5 else "audio_peak"
            })
            cur_start, cur_end, max_ratio, max_z = idx, idx, ratio, z_score

    bursts.append({
        "start": round(cur_start * chunk_sec, 2),
        "end": round((cur_end + 1) * chunk_sec, 2),
        "energy_ratio": round(max_ratio, 2),
        "z_score": round(max_z, 2),
        "type": "shout_or_explosion" if max_ratio >= 2.3 or max_z >= 3.5 else "audio_peak"
    })

    return bursts
