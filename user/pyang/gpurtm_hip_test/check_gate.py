"""Check sfgpurtm_hip images. Compare to CUDA when those files exist."""
import math
import struct
import sys
from pathlib import Path

REL_MAX = 1e-3
REL_RMS = 1e-4
PEAK_FLOOR = 1e-8


def read_rsf(path):
    raw = Path(path).read_bytes()
    marker = b"\x0c\x0c\x04"
    split = raw.find(marker)
    if split < 0:
        header, payload = raw.decode("ascii", errors="replace"), None
    else:
        header = raw[:split].decode("ascii", errors="replace")
        payload = raw[split + len(marker):]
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
    if meta.get("data_format", "native_float") != "native_float":
        raise SystemExit("expected native_float in %s" % path)
    need = count * 4
    if len(payload) < need:
        raise SystemExit("short payload in %s" % path)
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


def compare(name, hip, cuda):
    if len(hip) != len(cuda):
        raise SystemExit("%s length mismatch" % name)
    hf, hp, hr = stats(hip)
    cf, cp, cr = stats(cuda)
    if not (hf and cf) or cp < PEAK_FLOOR or cr == 0.0:
        raise SystemExit("%s CUDA reference is empty or non-finite" % name)
    diff = [a - b for a, b in zip(hip, cuda)]
    _, dp, dr = stats(diff)
    rel_max = dp / cp
    rel_rms = dr / cr
    print("%s rel_max=%.3e rel_rms=%.3e" % (name, rel_max, rel_rms))
    if rel_max >= REL_MAX or rel_rms >= REL_RMS:
        raise SystemExit("%s residual above the gate" % name)


def main():
    imag1, imag2, time_path, out_path = sys.argv[1:5]
    lines = []
    text = Path(time_path).read_text(errors="replace")
    hits = [line.strip() for line in text.splitlines() if "shot finished" in line]
    lines.append(hits[-1] if hits else "MISSING shot finished line")
    here = Path(imag1).resolve().parent
    for name, hip_path, cuda_name in (
        ("imag1", imag1, "imag1-cuda.rsf"),
        ("imag2", imag2, "imag2-cuda.rsf"),
    ):
        hip = read_rsf(hip_path)
        finite, peak, rms = stats(hip)
        lines.append("%s n=%d finite=%s peak=%.6e rms=%.6e" % (
            name, len(hip), finite, peak, rms))
        if not finite or peak < PEAK_FLOOR:
            Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
            raise SystemExit("%s is empty or non-finite" % name)
        cuda_path = here / cuda_name
        if cuda_path.exists():
            compare(name, hip, read_rsf(cuda_path))
            lines.append("%s CUDA residual within gate" % name)
        else:
            lines.append("%s CUDA residual open (no %s)" % (name, cuda_name))
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
