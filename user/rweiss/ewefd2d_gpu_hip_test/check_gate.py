"""Seismogram must be finite and not ~0. CUDA residual is optional."""
import math
import struct
import sys
from pathlib import Path

PEAK_FLOOR = 1e-12


def read_rsf(path):
    raw = Path(path).read_bytes()
    split = raw.find(b"\x0c\x0c\x04")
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
    endian = "<" if sys.byteorder == "little" else ">"
    return struct.unpack("%s%df" % (endian, count), payload[:count * 4])


def main():
    data, log_path, out_path = sys.argv[1:4]
    values = read_rsf(data)
    finite = all(math.isfinite(v) for v in values)
    peak = max(abs(v) for v in values) if values else 0.0
    log = Path(log_path).read_text(errors="replace")
    elapsed = [line.strip() for line in log.splitlines() if line.startswith("elapsed")]
    gpu = [line.strip() for line in log.splitlines() if "GPU" in line]
    lines = [
        "n=%d finite=%s peak=%.6e" % (len(values), finite, peak),
    ]
    lines.extend(gpu[:2])
    lines.extend(elapsed[:1])
    cuda = Path(data).resolve().parent / "data-cuda.rsf"
    if cuda.exists():
        lines.append("CUDA file present; residual not required for this gate")
    else:
        lines.append("CUDA residual open (no data-cuda.rsf)")
    ok = finite and peak > PEAK_FLOOR
    lines.append("PASS" if ok else "FAIL")
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
