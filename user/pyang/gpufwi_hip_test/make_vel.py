"""True two-layer model and a constant start model."""
import struct
from pathlib import Path

NZ, NX = 48, 64


def write(path, values):
    Path(path + "@").write_bytes(struct.pack("<%df" % len(values), *values))
    header = "\n".join([
        "n1=%d" % NZ, "n2=%d" % NX,
        "d1=10", "d2=10", "o1=0", "o2=0",
        "data_format=native_float", "esize=4",
        'in="%s"' % (path + "@"),
    ]) + "\n"
    Path(path).write_bytes(header.encode("ascii") + b"\x0c\x0c\x04")


true = []
for ix in range(NX):
    for iz in range(NZ):
        true.append(1800.0 if iz * 10.0 < 240.0 else 2500.0)
write("vtrue.rsf", true)
write("vinit.rsf", [2100.0] * (NZ * NX))
