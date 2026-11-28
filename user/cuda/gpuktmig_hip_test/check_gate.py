"""The image peak must sit on the known diffractor, within one sample."""
import math
import struct
import sys
from pathlib import Path

# make_inputs.py: t0=0.16, odt=0.004 -> sample 40; source x=100, dx=25 -> trace 4
EXPECT_T = 40
EXPECT_X = 4


def read_rsf(path):
    raw = Path(path).read_bytes()
    marker = b"\x0c\x0c\x04"
    split = raw.find(marker)
    header = raw[:split].decode("ascii", errors="replace")
    payload = raw[split + len(marker):]
    meta = {}
    for line in header.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        meta[key.strip()] = value.strip().strip('"')
    n1 = int(meta["n1"])
    count = 1
    for key in ("n1", "n2", "n3", "n4", "n5"):
        if key in meta:
            count *= int(meta[key])
    data_path = meta.get("in", "")
    if data_path and data_path not in ("stdin", "stdout"):
        payload = Path(data_path).read_bytes()
    endian = "<" if sys.byteorder == "little" else ">"
    values = struct.unpack("%s%df" % (endian, count), payload[:count * 4])
    return n1, values


def main():
    image, log_path, out_path = sys.argv[1:4]
    n1, values = read_rsf(image)
    finite = all(math.isfinite(v) for v in values)
    peak_i = max(range(len(values)), key=lambda i: abs(values[i]))
    it, ix = peak_i % n1, peak_i // n1
    peak = values[peak_i]
    log = Path(log_path).read_text(errors="replace")
    time_lines = [line.strip() for line in log.splitlines() if "time" in line.lower()]
    lines = [
        "n=%d finite=%s peak=%.6e at t=%d x=%d" % (len(values), finite, peak, it, ix),
        "expected t=%d x=%d" % (EXPECT_T, EXPECT_X),
    ]
    lines.extend(time_lines[-4:])
    ok = finite and abs(peak) > 1e-8 and abs(it - EXPECT_T) <= 1 and abs(ix - EXPECT_X) <= 1
    lines.append("PASS" if ok else "FAIL")
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
