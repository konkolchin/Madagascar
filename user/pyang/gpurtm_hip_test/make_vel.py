"""Two-layer velocity. sfmath on this build rejects '<' in the expression."""
import struct
from pathlib import Path

NZ, NX = 48, 64
values = []
for ix in range(NX):
    for iz in range(NZ):
        values.append(1500.0 if iz * 10.0 < 240.0 else 2500.0)
blob = struct.pack("<%df" % len(values), *values)
Path("vel.rsf@").write_bytes(blob)
header = "\n".join([
    "n1=%d" % NZ, "n2=%d" % NX,
    "d1=10", "d2=10", "o1=0", "o2=0",
    "data_format=native_float", "esize=4",
    'in="vel.rsf@"',
]) + "\n"
Path("vel.rsf").write_bytes(header.encode("ascii") + b"\x0c\x0c\x04")
