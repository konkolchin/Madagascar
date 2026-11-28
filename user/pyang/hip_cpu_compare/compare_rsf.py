"""Compare two RSF volumes the way compare_volumes.py compares raw floats.

The first file is the reference. OK means the largest absolute difference
is within 1% of the larger peak. Files are not expected to be bit-identical.
"""
import math
import struct
import sys
from pathlib import Path

REL_OK = 0.01


def read_rsf(path):
    raw = Path(path).read_bytes()
    split = raw.find(b"\x0c\x0c\x04")
    if split < 0:
        raise SystemExit("FAIL: %s has no RSF header" % path)
    header = raw[:split].decode("ascii", errors="replace")
    payload = raw[split + 3:]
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
    if len(payload) < count * 4:
        count = len(payload) // 4
    endian = "<" if sys.byteorder == "little" else ">"
    values = struct.unpack("%s%df" % (endian, count), payload[:count * 4])
    for value in values:
        if not math.isfinite(value):
            raise SystemExit("FAIL: %s contains a non-finite sample" % path)
    return values


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 compare_rsf.py reference.rsf other.rsf")
    ref = read_rsf(sys.argv[1])
    other = read_rsf(sys.argv[2])
    if len(ref) != len(other):
        print("FAIL: sample count %d vs %d" % (len(ref), len(other)))
        return 1
    peak = 0.0
    max_abs = 0.0
    sum_sq = 0.0
    n_differ = 0
    for a, b in zip(ref, other):
        peak = max(peak, abs(a), abs(b))
        diff = a - b
        max_abs = max(max_abs, abs(diff))
        sum_sq += diff * diff
        if a != b:
            n_differ += 1
    if peak == 0.0:
        print("FAIL: both volumes are zero")
        return 1
    rms = math.sqrt(sum_sq / len(ref))
    print("samples %d" % len(ref))
    print("peak %.6g" % peak)
    print("max abs diff %.6g (%.4f%% of peak)" % (max_abs, 100.0 * max_abs / peak))
    print("rms diff %.6g (%.4f%% of peak)" % (rms, 100.0 * rms / peak))
    print("samples that differ %d" % n_differ)
    if max_abs <= REL_OK * peak:
        print("OK")
        return 0
    print("FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
