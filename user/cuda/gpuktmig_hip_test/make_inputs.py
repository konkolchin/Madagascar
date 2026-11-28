"""Synthetic point diffractor for sfgpuktmig_hip."""
import math
import struct
from pathlib import Path

NT = 128
DT = 0.004
NTR = 9
DX = 25.0
ONT = 256
ODT = 0.004
T0 = 0.16
V = 2000.0
SX = 100.0
FM = 20.0


def write_rsf(path, axes, blob, fmt):
    path = Path(path)
    data = path.name + "@"
    Path(data).write_bytes(blob)
    lines = []
    for i, (n, d, o) in enumerate(axes, 1):
        lines.append("n%d=%d" % (i, n))
        lines.append("d%d=%g" % (i, d))
        lines.append("o%d=%g" % (i, o))
    lines.append("data_format=%s" % fmt)
    lines.append("esize=%d" % (8 if "complex" in fmt else 4))
    lines.append('in="%s"' % data)
    path.write_bytes(("\n".join(lines) + "\n").encode("ascii") + b"\x0c\x0c\x04")


def ricker(t):
    x = math.pi * FM * t
    xx = x * x
    return (1.0 - 2.0 * xx) * math.exp(-xx)


def main():
    data = []
    sxsy = []
    gxgy = []
    cxcy = []
    for i in range(NTR):
        gx = i * DX
        h = gx - SX
        t_peak = math.sqrt(T0 * T0 + (h / V) * (h / V))
        for it in range(NT):
            data.append(ricker(it * DT - t_peak))
        sxsy.extend((SX, 0.0))
        gxgy.extend((gx, 0.0))
        cxcy.extend(((SX + gx) * 0.5, 0.0))
    vrms = [V] * (ONT * NTR)
    write_rsf("data.rsf", [(NT, DT, 0.0), (NTR, DX, 0.0)],
              struct.pack("<%df" % len(data), *data), "native_float")
    write_rsf("vrms.rsf", [(ONT, ODT, 0.0), (NTR, DX, 0.0)],
              struct.pack("<%df" % len(vrms), *vrms), "native_float")
    for name, values in (("sxsy.rsf", sxsy), ("gxgy.rsf", gxgy), ("cxcy.rsf", cxcy)):
        write_rsf(name, [(1, 1.0, 0.0), (NTR, 1.0, 0.0)],
                  struct.pack("<%df" % len(values), *values), "native_complex")
    Path("inputs.ok").write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
