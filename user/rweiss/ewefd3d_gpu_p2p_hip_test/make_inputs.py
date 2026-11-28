"""Small isotropic 3-D elastic shot. Grid satisfies the p2p padding rules."""
import math
import struct
from pathlib import Path

NZ = NX = NY = 24
D = 10.0
NT = 120
DT = 0.0005
RHO, VP, VS = 2000.0, 2000.0, 1000.0
FM = 15.0


def write_rsf(path, axes, values):
    path = Path(path)
    data = path.name + "@"
    Path(data).write_bytes(struct.pack("<%df" % len(values), *values))
    lines = []
    for i, (n, d, o) in enumerate(axes, 1):
        lines.append("n%d=%d" % (i, n))
        lines.append("d%d=%g" % (i, d))
        lines.append("o%d=%g" % (i, o))
    lines.append("data_format=native_float")
    lines.append("esize=4")
    lines.append('in="%s"' % data)
    path.write_bytes(("\n".join(lines) + "\n").encode("ascii") + b"\x0c\x0c\x04")


def main():
    n = NZ * NX * NY
    mu = RHO * VS * VS
    lam = RHO * VP * VP - 2.0 * mu
    c11 = lam + 2.0 * mu
    # c11 c22 c33 c44 c55 c66 c12 c13 c23
    parts = [c11, c11, c11, mu, mu, mu, lam, lam, lam]
    ccc = []
    for value in parts:
        ccc.extend([value] * n)
    write_rsf("den.rsf", [(NZ, D, 0.0), (NX, D, 0.0), (NY, D, 0.0)], [RHO] * n)
    write_rsf("ccc.rsf", [(NZ, D, 0.0), (NX, D, 0.0), (NY, D, 0.0), (9, 1.0, 0.0)], ccc)
    ordered = []
    for it in range(NT):
        x = math.pi * FM * (it * DT - 0.03)
        xx = x * x
        rick = (1.0 - 2.0 * xx) * math.exp(-xx)
        ordered.extend((rick, 0.0, 0.0))  # z, x, y stored as nc fastest after ns
    # alloc3(ns, nc, nt): for each t, for each c, for each s
    write_rsf("wav.rsf", [(1, 1.0, 0.0), (3, 1.0, 0.0), (NT, DT, 0.0)], ordered)
    write_rsf("sou.rsf", [(3, 1.0, 0.0), (1, 1.0, 0.0)], [120.0, 120.0, 80.0])
    write_rsf("rec.rsf", [(3, 1.0, 0.0), (1, 1.0, 0.0)], [160.0, 120.0, 80.0])
    Path("inputs.ok").write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
