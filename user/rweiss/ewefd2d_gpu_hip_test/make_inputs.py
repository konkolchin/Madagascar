"""Small isotropic 2-D elastic shot inputs."""
import math
import struct
from pathlib import Path

NZ, NX = 48, 64
DZ = DX = 10.0
NT = 200
DT = 0.0005
NS, NC = 1, 2
RHO, VP, VS = 2000.0, 2000.0, 1000.0
SX, SZ = 200.0, 80.0
RX, RZ = 280.0, 80.0
FM = 15.0


def write_rsf(path, axes, values, fmt="native_float"):
    path = Path(path)
    data = path.name + "@"
    Path(data).write_bytes(struct.pack("<%df" % len(values), *values))
    lines = []
    for i, (n, d, o) in enumerate(axes, 1):
        lines.append("n%d=%d" % (i, n))
        lines.append("d%d=%g" % (i, d))
        lines.append("o%d=%g" % (i, o))
    lines.append("data_format=%s" % fmt)
    lines.append("esize=4")
    lines.append('in="%s"' % data)
    path.write_bytes(("\n".join(lines) + "\n").encode("ascii") + b"\x0c\x0c\x04")


def ricker():
    out = []
    for it in range(NT):
        x = math.pi * FM * (it * DT - 0.04)
        xx = x * x
        out.append((1.0 - 2.0 * xx) * math.exp(-xx))
    return out


def main():
    n = NZ * NX
    mu = RHO * VS * VS
    lam = RHO * VP * VP - 2.0 * mu
    c11 = lam + 2.0 * mu
    c55 = mu
    c13 = lam
    # Order read by the program: c11, c33, c55, c13. Isotropic c33=c11.
    ccc = ([c11] * n) + ([c11] * n) + ([c55] * n) + ([c13] * n)
    write_rsf("den.rsf", [(NZ, DZ, 0.0), (NX, DX, 0.0)], [RHO] * n)
    write_rsf("ccc.rsf", [(NZ, DZ, 0.0), (NX, DX, 0.0), (4, 1.0, 0.0)], ccc)
    wave = []
    rick = ricker()
    for sample in rick:
        wave.append(sample)  # component 0, source 0
        wave.append(0.0)     # component 1
    # alloc3(ns, nc, nt): fastest ns, then nc, then nt.
    # Rebuild in that order.
    ordered = []
    for it in range(NT):
        ordered.append(rick[it])
        ordered.append(0.0)
    write_rsf("wav.rsf", [(NS, 1.0, 0.0), (NC, 1.0, 0.0), (NT, DT, 0.0)], ordered)
    write_rsf("sou.rsf", [(2, 1.0, 0.0), (1, 1.0, 0.0)], [SX, SZ])
    write_rsf("rec.rsf", [(2, 1.0, 0.0), (1, 1.0, 0.0)], [RX, RZ])
    Path("inputs.ok").write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
