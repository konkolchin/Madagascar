"""Compare sfgpufd3d and sfgpufd3d_hip snapshots and record device time.

Acceptance (cross-vendor float32, not bitwise):
  max(|hip-cuda|) / max(|cuda|) < 1e-3
  rms(hip-cuda) / rms(cuda) < 1e-4
The CUDA snapshot must be finite and its peak must not be ~0.
"""

import math
import struct
import sys
from pathlib import Path

REL_MAX = 1e-3
REL_RMS = 1e-4
PEAK_FLOOR = 1e-6


def read_rsf(path):
    raw = Path(path).read_bytes()
    marker = b"\x0c\x0c\x04"
    split = raw.find(marker)
    if split < 0:
        header = raw.decode("ascii", errors="replace")
        payload = None
    else:
        header = raw[:split].decode("ascii", errors="replace")
        payload = raw[split + len(marker) :]
    meta = {}
    for line in header.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        meta[key.strip()] = value.strip().strip('"')
    count = 1
    for key in ("n1", "n2", "n3", "n4", "n5"):
        if key in meta:
            count *= int(meta[key])
    data_path = meta.get("in", "")
    if data_path and data_path not in ("stdin", "stdout"):
        payload = Path(data_path).read_bytes()
    if payload is None:
        raise SystemExit("no binary payload in %s" % path)
    fmt = meta.get("data_format", "native_float")
    if fmt != "native_float":
        raise SystemExit("expected native_float in %s, got %s" % (path, fmt))
    need = count * 4
    if len(payload) < need:
        raise SystemExit("short payload in %s (%d < %d)" % (path, len(payload), need))
    endian = "<" if sys.byteorder == "little" else ">"
    return struct.unpack("%s%df" % (endian, count), payload[:need])


def stats(values):
    peak = 0.0
    square = 0.0
    finite = True
    for value in values:
        if not math.isfinite(value):
            finite = False
            continue
        peak = max(peak, abs(value))
        square += value * value
    rms = math.sqrt(square / len(values)) if values else 0.0
    return finite, peak, rms


def shot_line(path):
    text = Path(path).read_text(errors="replace")
    hits = [line.strip() for line in text.splitlines() if "shot finished" in line]
    if not hits:
        return "MISSING shot finished line"
    return hits[-1]


def main():
    cuda_path, hip_path, cuda_time, hip_time, out_path = sys.argv[1:6]
    cuda = read_rsf(cuda_path)
    hip = read_rsf(hip_path)
    if len(cuda) != len(hip):
        raise SystemExit("length mismatch %d vs %d" % (len(cuda), len(hip)))
    cuda_ok, cuda_peak, cuda_rms = stats(cuda)
    hip_ok, hip_peak, hip_rms = stats(hip)
    diff = [a - b for a, b in zip(cuda, hip)]
    diff_ok, diff_peak, diff_rms = stats(diff)
    rel_max = diff_peak / cuda_peak if cuda_peak else float("inf")
    rel_rms = diff_rms / cuda_rms if cuda_rms else float("inf")
    lines = [
        "NVIDIA %s" % shot_line(cuda_time),
        "Radeon %s" % shot_line(hip_time),
        "max_abs_cuda %g" % cuda_peak,
        "rms_cuda %g" % cuda_rms,
        "max_abs_hip %g" % hip_peak,
        "rms_hip %g" % hip_rms,
        "max_abs_diff %g" % diff_peak,
        "rms_diff %g" % diff_rms,
        "rel_max %g" % rel_max,
        "rel_rms %g" % rel_rms,
    ]
    Path(out_path).write_text("\n".join(lines) + "\n")
    sys.stdout.write("\n".join(lines) + "\n")
    if not cuda_ok or not hip_ok or not diff_ok:
        raise SystemExit("snapshot is non-finite; reduce dt and rerun")
    if cuda_peak < PEAK_FLOOR:
        raise SystemExit("CUDA snapshot peak is ~0; the wave did not propagate")
    if rel_max >= REL_MAX or rel_rms >= REL_RMS:
        raise SystemExit(
            "residual above gate: rel_max < %g and rel_rms < %g" % (REL_MAX, REL_RMS)
        )


if __name__ == "__main__":
    main()
