"""Translate a CAD-Recode v1.5 program into the GenCAD-Code dialect our blueprint tools work on.

CAD-Recode builds every part from named planes ('XY', 'YZ', 'ZX' with an origin) and three kinds of bodies, joined only by
union:
  * w.sketch()...finalize().extrude(d): faces made of segment / arc polylines (close + assemble), push()ed rect / circle,
    reset().face(other sketch); mode='s' subtracts;
  * w.workplane(offset=o).moveTo(x, y).cylinder(h, r): centred cylinder;
  * w.workplane(offset=o).moveTo(x, y).box(l, w, h): centred box.
The program is run against a mock `cq` that records these calls; each body becomes one GenCAD sketch:
  plane = the named plane moved by the offset; every face / hole becomes one loop (moveTo/lineTo/threePointArc/circle);
  sketch bodies extrude(d), cylinders and boxes extrude(h/2, both=True); the first body is `solid`, the rest union.
Holes become inner loops, which is exact only when they sit inside an outer loop and outer loops do not overlap; the caller
checks every translation against the original geometry and drops the ones that differ.
"""

PLANES = {"XY": ((1, 0, 0), (0, 0, 1)), "YZ": ((0, 1, 0), (1, 0, 0)), "ZX": ((0, 0, 1), (0, 1, 0))}


class Unsupported(Exception):
    pass


def _f(v):
    return f"{round(float(v), 4) + 0.0:.4f}"


def _p(x, y):
    return f"{_f(x)},{_f(y)}"


class _Sketch:
    def __init__(self, wp):
        self.wp = wp
        self.loops = []  # (mode, kind, data)
        self.cur = None  # open polyline: list of ("L", (x, y)) / ("A", (x1, y1, x2, y2)) after a start point
        self.locs = [(0.0, 0.0)]

    # polyline -------------------------------------------------------------------------------------------------------
    def segment(self, *pts, **k):
        pts = [tuple(map(float, p)) for p in pts]
        if len(pts) == 2:
            self.cur = {"start": pts[0], "edges": [("L", pts[1])]}
        elif len(pts) == 1:
            if self.cur is None:
                raise Unsupported("segment without start")
            self.cur["edges"].append(("L", pts[0]))
        else:
            raise Unsupported("segment arity")
        return self

    def arc(self, *pts, **k):
        pts = [tuple(map(float, p)) for p in pts]
        if len(pts) == 2:
            if self.cur is None:
                raise Unsupported("arc without start")
            self.cur["edges"].append(("A", pts[0] + pts[1]))
        elif len(pts) == 3:
            self.cur = {"start": pts[0], "edges": [("A", pts[1] + pts[2])]}
        else:
            raise Unsupported("arc arity")
        return self

    def close(self, *a, **k):
        if self.cur is None:
            raise Unsupported("close without polyline")
        self.cur["closed"] = True
        return self

    def assemble(self, mode="a", **k):
        if self.cur is None:
            raise Unsupported("assemble without polyline")
        if not self.cur.get("closed"):
            e, v = self.cur["edges"][-1]
            end = v if e == "L" else v[2:4]
            if max(abs(end[0] - self.cur["start"][0]), abs(end[1] - self.cur["start"][1])) > 1e-9:
                raise Unsupported("open polyline")
            self.cur["closed"] = True
        self.loops.append((mode, "poly", self.cur))
        self.cur = None
        return self

    # located primitives -------------------------------------------------------------------------------------------
    def push(self, locs, *a, **k):
        self.locs = [tuple(map(float, p)) for p in locs]
        return self

    def reset(self, *a, **k):
        self.locs = [(0.0, 0.0)]
        return self

    def circle(self, r, mode="a", **k):
        for x, y in self.locs:
            self.loops.append((mode, "circle", (x, y, float(r))))
        return self

    def rect(self, w, h, angle=0, mode="a", **k):
        if angle:
            raise Unsupported("rotated rect")
        for x, y in self.locs:
            self.loops.append((mode, "rect", (x, y, float(w), float(h))))
        return self

    def face(self, other, mode="a", **k):
        if not isinstance(other, _Sketch):
            raise Unsupported("face of non-sketch")
        for m, kind, data in other.loops:
            self.loops.append(("s" if mode == "s" else m, kind, data))
        return self

    def finalize(self):
        return _Pending(self)


class _Pending:
    def __init__(self, sk):
        self.sk = sk

    def extrude(self, d, *a, **k):
        if a or any(v for v in k.values()):
            raise Unsupported("extrude options")
        return _Solid([("sketch", self.sk.wp, self.sk.loops, float(d))])


class _Solid:
    def __init__(self, bodies):
        self.bodies = bodies

    def union(self, other, *a, **k):
        if not isinstance(other, _Solid):
            raise Unsupported("union operand")
        return _Solid(self.bodies + other.bodies)

    def __getattr__(self, name):
        raise Unsupported(f"solid.{name}")


class _WP:
    def __init__(self, name=None, origin=(0, 0, 0), _frame=None, **k):
        if _frame is not None:
            self.o, self.x, self.n = _frame
        else:
            if name not in PLANES:
                raise Unsupported(f"plane {name}")
            self.x, self.n = PLANES[name]
            self.o = tuple(map(float, origin))
        self.pt = (0.0, 0.0)

    def workplane(self, offset=0.0, **k):
        if k:
            raise Unsupported("workplane options")
        o = tuple(self.o[i] + float(offset) * self.n[i] for i in range(3))
        return _WP(_frame=(o, self.x, self.n))

    def moveTo(self, x=0.0, y=0.0):
        w = _WP(_frame=(self.o, self.x, self.n))
        w.pt = (float(x), float(y))
        return w

    def sketch(self):
        return _Sketch(self)

    def cylinder(self, h, r, *a, **k):
        if a or k:
            raise Unsupported("cylinder options")
        return _Solid([("cyl", self, [("a", "circle", (self.pt[0], self.pt[1], float(r)))], float(h) / 2)])

    def box(self, l, w, h, *a, **k):
        if a or k:
            raise Unsupported("box options")
        return _Solid([("box", self, [("a", "rect", (self.pt[0], self.pt[1], float(l), float(w)))], float(h) / 2)])

    def __getattr__(self, name):
        raise Unsupported(f"workplane.{name}")


class _CQ:
    Workplane = _WP


def _loop(wp, kind, data):
    if kind == "circle":
        x, y, r = data
        return f"{wp}.moveTo({_p(x, y)}).circle({_f(r)})"
    if kind == "rect":
        x, y, w, h = data
        a, b, c, d = x + w / 2, x - w / 2, y - h / 2, y + h / 2
        return f"{wp}.moveTo({_p(a, c)}).lineTo({_p(a, d)}).lineTo({_p(b, d)}).lineTo({_p(b, c)}).close()"
    s = f"{wp}.moveTo({_p(*data['start'])})"
    for e, v in data["edges"]:
        s += f".lineTo({_p(*v)})" if e == "L" else f".threePointArc(({_p(v[0], v[1])}),({_p(v[2], v[3])}))"
    return s + ".close()"


def translate(code):
    """GenCAD-dialect code for a CAD-Recode program; raises Unsupported for constructs outside the grammar."""
    body = "\n".join(l for l in code.splitlines() if not l.strip().startswith(("import ", "from ")))
    ns = {"cq": _CQ}
    exec(compile(body, "<recode>", "exec"), ns)
    r = ns.get("r")
    if not isinstance(r, _Solid):
        raise Unsupported("no result r")
    out = ["import cadquery as cq"]
    k = 0
    for i, (kind, wp, loops, d) in enumerate(r.bodies):
        if not loops:
            raise Unsupported("empty sketch")
        if any(m not in ("a", "s") for m, _, _ in loops):
            raise Unsupported("sketch mode")
        out.append(f"# Generating a workplane for sketch {i}")
        vec = lambda v: "cq.Vector(" + ",".join(_f(c) for c in v) + ")"
        out.append(f"wp_sketch{i} = cq.Workplane(cq.Plane({vec(wp.o)},{vec(wp.x)},{vec(wp.n)}))")
        names = []
        for _, lk, data in loops:
            out.append(f"loop{k}={_loop(f'wp_sketch{i}', lk, data)}")
            names.append(f"loop{k}")
            k += 1
        adds = "".join(f".add({n})" for n in names)
        ext = f"extrude({_f(d)},both=True)" if kind in ("cyl", "box") else f"extrude({_f(d)})"
        out.append(f"solid{i}=wp_sketch{i}{adds}.{ext}")
        out.append("solid=solid0" if i == 0 else f"solid=solid.union(solid{i})")
    return "\n".join(out)
