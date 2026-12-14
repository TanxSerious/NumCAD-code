"""Rewrite a CadQuery program so the whole part is centred at the origin with a fixed max extent.

    o' = s (o - c),   l' = s l,   s = E0 / e

o is a sketch's plane origin, l every other length (loop coordinates, radii, extrude distance), c and e the centre and
max extent of the real solid's bounding box. Plane directions do not change, so the new solid is similar to the old one.
Every literal in this dataset is a 4-decimal number and the program has a fixed set of line shapes, so working line by
line is exact: a `wp_sketch` line holds the origin and the two directions, any other line holds lengths only.
With e0=None only the position changes (s = 1) and the only numbers that move are the plane origins.
"""
import re

E0 = 1.5
LIT = re.compile(r"-?\d+\.\d+")
ORIGIN = re.compile(r"cq\.Plane\(cq\.Vector\(([^)]*)\)")


def _f(v):
    return f"{round(v, 4) + 0.0:.4f}"


def normalize(code, c, e, e0=E0):
    s = 1.0 if e0 is None else e0 / e
    out = []
    for line in code.split("\n"):
        if line.startswith("wp_sketch"):
            m = ORIGIN.search(line)
            o = [float(x) for x in m.group(1).split(",")]
            line = line[: m.start(1)] + ",".join(_f(s * (x - y)) for x, y in zip(o, c)) + line[m.end(1) :]
        elif not line.startswith("#"):
            line = LIT.sub(lambda m: _f(s * float(m.group(0))), line)
        out.append(line)
    return "\n".join(out)


def lengths(code):
    """Numbers normalization can move: plane origins and lengths, not the plane directions."""
    out = []
    for line in code.split("\n"):
        if line.startswith("wp_sketch"):
            out += ORIGIN.search(line).group(1).split(",")
        elif not line.startswith("#"):
            out += LIT.findall(line)
    return out
