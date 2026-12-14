"""Structure-plan CoT format v3: plan v1 plus each sketch's world-frame bounding box, rounded to 0.1.

    import cadquery as cq
    # plan: 2 sketches
    # s0 new x+X n-Y box(-0.6,0.6,0.0,0.1,-0.2,0.2) [L1A1]
    # s1 union x+X n-Y box(0.0,0.2,-0.1,0.0,-0.2,0.2) [A1L1]
    # Generating a workplane for sketch 0
    ...

box = xmin,xmax,ymin,ymax,zmin,zmax of the solid this sketch extrudes. World frame, so one shape has one answer whatever
plane the code chooses. Rounded rather than truncated, so a number is not a prefix of the code's literal and the code
cannot simply continue it. Arcs use their true extremes and extrude(both=True) goes both ways.
"""
import math
import re

from cqtrace import trace

AX = {(1, 0, 0): "+X", (-1, 0, 0): "-X", (0, 1, 0): "+Y", (0, -1, 0): "-Y", (0, 0, 1): "+Z", (0, 0, -1): "-Z"}
PLAN_LINE = re.compile(r"^# (plan: \d+ sketch(?:es)?|s\d+ \w+ x\S+ n\S+( .*)?)$")
HEADER = "import cadquery as cq"
FIELD = re.compile(r"(box)\(([^)]*)\)")


def _axis(v):
    return AX.get(tuple(int(round(x)) for x in v), "?")


def _rle(prims):
    return "".join(f"{m.group(1)}{len(m.group(0))}" for m in re.finditer(r"(.)\1*", prims))


def _f(v):
    return f"{round(v, 1) + 0.0:.1f}"


def _arc_extremes(p0, p1, p2):
    """Axis extremes of the circle through p0, p1, p2 that lie on the arc from p0 through p1 to p2."""
    ax, ay, bx, by, cx, cy = *p0, *p1, *p2
    det = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(det) < 1e-12:
        return []
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / det
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / det
    r = math.hypot(ax - ux, ay - uy)
    start = math.atan2(ay - uy, ax - ux)
    tau = 2 * math.pi
    mid = (math.atan2(by - uy, bx - ux) - start) % tau
    end = (math.atan2(cy - uy, cx - ux) - start) % tau
    out = []
    for theta, point in ((0.0, (ux + r, uy)), (math.pi / 2, (ux, uy + r)), (math.pi, (ux - r, uy)), (-math.pi / 2, (ux, uy - r))):
        d = (theta - start) % tau
        if (d <= end) if mid <= end else (tau - d <= tau - end or d == 0.0):
            out.append(point)
    return out


def _world_box(s):
    """World-frame box of this sketch's solid, or None when the sketch has no outline, extrude or usable plane."""
    if s["box"][0] > 1e8 or s["ext"] is None or len(s["frame"]) != 9:
        return None
    o, x, n = s["frame"][:3], s["frame"][3:6], s["frame"][6:9]
    lx, ln = math.sqrt(sum(v * v for v in x)), math.sqrt(sum(v * v for v in n))
    if lx < 1e-9 or ln < 1e-9:
        return None
    x, n = [v / lx for v in x], [v / ln for v in n]
    y = (n[1] * x[2] - n[2] * x[1], n[2] * x[0] - n[0] * x[2], n[0] * x[1] - n[1] * x[0])  # CadQuery: yDir = zDir x xDir
    lo, hi = (-abs(s["ext"]), abs(s["ext"])) if s["both"] else (min(0.0, s["ext"]), max(0.0, s["ext"]))
    b = s["box"]
    corners = [[o[i] + u * x[i] + v * y[i] + w * n[i] for i in range(3)]
               for u in (b[0], b[1]) for v in (b[2], b[3]) for w in (lo, hi)]
    return [f(c[i] for c in corners) for i in range(3) for f in (min, max)]


def structure(code):
    """Per sketch: op, xDir, normal, loops, plane frame, local bbox, extrude. None if the code cannot be traced."""
    tr, err = trace(code)
    if err:
        return None
    out, cur, loop, last = [], None, None, (0.0, 0.0)

    def grow(px, py):
        b = cur["box"]
        b[0], b[1] = min(b[0], px), max(b[1], px)
        b[2], b[3] = min(b[2], py), max(b[3], py)

    for op, vals in tr:
        if op == "plane":
            cur = dict(op="new", x=_axis(vals[3:6]), n=_axis(vals[6:9]), loops=[], frame=vals,
                       box=[1e9, -1e9, 1e9, -1e9], ext=None, both=False, pending=None)
            out.append(cur)
            loop = None
        elif cur is None:
            continue
        elif op == "moveTo":
            loop = []
            cur["loops"].append(loop)
            last = vals
            cur["pending"] = vals  # a circle's centre is not on its outline: counted only by a line or arc
        elif op in ("lineTo", "arc", "circle"):
            if loop is None:
                loop = []
                cur["loops"].append(loop)
            if op == "circle":
                r = vals[0]
                grow(last[0] - r, last[1] - r)
                grow(last[0] + r, last[1] + r)
            else:
                if cur["pending"] is not None:
                    grow(*cur["pending"])
                    cur["pending"] = None
                if op == "arc":
                    for point in _arc_extremes(last, vals[:2], vals[2:4]):
                        grow(*point)
                for i in range(0, len(vals), 2):
                    grow(vals[i], vals[i + 1])
                    last = (vals[i], vals[i + 1])
            loop.append({"lineTo": "L", "arc": "A", "circle": "C"}[op])
        elif op.startswith("extrude"):
            cur["ext"] = vals[0]
            cur["both"] = "both" in op
        elif op in ("union", "cut", "intersect"):
            cur["op"] = op
    return out


def boxes(st):
    """Exact world-frame boxes, one per sketch (None where undefined)."""
    return [_world_box(s) for s in st]


def plan_lines(st, numbers=True):
    lines = [f"# plan: {len(st)} sketch{'es' if len(st) != 1 else ''}"]
    for i, s in enumerate(st):
        line = f"# s{i} {s['op']} x{s['x']} n{s['n']}"
        if numbers:
            b = _world_box(s)
            if b is not None:
                line += " box(" + ",".join(_f(v) for v in b) + ")"
        line += "".join(f" [{_rle(''.join(l))}]" for l in s["loops"])
        lines.append(line)
    return lines


def add_plan(code):
    st = structure(code)
    if st is None or not code.startswith(HEADER + "\n"):
        return None
    return HEADER + "\n" + "\n".join(plan_lines(st)) + code[len(HEADER):]


def split_plan(text):
    lines = text.split("\n")
    plan = [l for l in lines if PLAN_LINE.match(l.strip())]
    return plan, "\n".join(l for l in lines if not PLAN_LINE.match(l.strip()))


def discrete(plan):
    """A written plan with its numeric field removed, comparable with plan_lines(st, numbers=False)."""
    return [re.sub(r" +", " ", FIELD.sub("", l)).strip() for l in plan]


def numbers(plan):
    """Per sketch line: the six written box numbers, or None when missing or unparsable."""
    out = []
    for l in plan[1:]:
        m = FIELD.search(l)
        try:
            v = [float(x) for x in m.group(2).split(",")] if m else None
        except ValueError:
            v = None
        out.append(v if v is not None and len(v) == 6 else None)
    return out
