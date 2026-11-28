"""Normalized FWI objective must fall. Model match is not required."""
import math
import struct
import sys
from pathlib import Path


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
    need = count * 4
    if len(payload) < need:
        # The writer stores one sample per completed iteration.
        count = len(payload) // 4
        need = count * 4
    endian = "<" if sys.byteorder == "little" else ">"
    return struct.unpack("%s%df" % (endian, count), payload[:need])


def main():
    objs_path, log_path, out_path = sys.argv[1:4]
    objs = read_rsf(objs_path)
    lines = ["objs=" + " ".join("%.6g" % v for v in objs)]
    log = Path(log_path).read_text(errors="replace")
    hits = [line.strip() for line in log.splitlines() if "iteration" in line and "finished" in line]
    lines.extend(hits)
    ok = True
    if len(objs) < 2 or not all(math.isfinite(v) for v in objs):
        ok = False
        lines.append("FAIL objs not finite")
    elif abs(objs[0] - 1.0) > 1e-5:
        ok = False
        lines.append("FAIL objs[0] is not 1")
    else:
        rising = sum(1 for a, b in zip(objs, objs[1:]) if b > a)
        if not (objs[-1] < objs[0] and rising < len(objs) - 1):
            ok = False
            lines.append("FAIL objective did not decrease")
        else:
            lines.append("PASS objective decreased")
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
