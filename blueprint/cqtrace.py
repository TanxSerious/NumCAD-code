"""Format-independent trace of a CadQuery program: run it against a mock `cq` that records every
geometric call with its numeric arguments. Works for the original GenCAD-Code template and for the
student's refactored `build_part(...)` format alike, so both can be compared with the same GT.

trace = list of (op, floats); op in plane, moveTo, lineTo, arc, circle, close, extrude[+kw], union, cut, intersect.
"""
import signal

_TRACE = []


class Vector:
    def __init__(self, *a):
        self.v = tuple(float(x) for x in a)


class Plane:
    def __init__(self, origin=None, xDir=None, normal=None, **_):
        vals = tuple(x for vec in (origin, xDir, normal) if vec is not None for x in vec.v)
        _TRACE.append(("plane", vals))


def _pt(p):
    return tuple(float(x) for x in p)


class Workplane:
    def __init__(self, *a, **k):
        pass

    def moveTo(self, x=0.0, y=0.0):
        _TRACE.append(("moveTo", (float(x), float(y))))
        return self

    def lineTo(self, x, y):
        _TRACE.append(("lineTo", (float(x), float(y))))
        return self

    def threePointArc(self, p1, p2, *a, **k):
        _TRACE.append(("arc", _pt(p1) + _pt(p2)))
        return self

    def circle(self, r, *a, **k):
        _TRACE.append(("circle", (float(r),)))
        return self

    def close(self):
        _TRACE.append(("close", ()))
        return self

    def add(self, *a, **k):
        return self

    def extrude(self, d, *a, **k):
        _TRACE.append(("extrude" + "".join(f"+{key}" for key in sorted(k) if k[key]), (float(d),) + tuple(float(x) for x in a)))
        return self

    def union(self, *a, **k):
        _TRACE.append(("union", ()))
        return self

    def cut(self, *a, **k):
        _TRACE.append(("cut", ()))
        return self

    def intersect(self, *a, **k):
        _TRACE.append(("intersect", ()))
        return self


class _CQ:
    Vector = Vector
    Plane = Plane
    Workplane = Workplane


class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


SAFE_BUILTINS = {"range": range, "abs": abs, "min": min, "max": max, "float": float, "int": int, "len": len,
                 "round": round, "sum": sum, "zip": zip, "enumerate": enumerate, "list": list, "tuple": tuple}


def trace(code):
    """Return (trace, error). Import lines are dropped; the mock replaces cadquery."""
    global _TRACE
    _TRACE = []
    body = "\n".join(l for l in code.splitlines() if not l.strip().startswith(("import ", "from ")))
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(2)
    try:
        exec(compile(body, "<cad>", "exec"), {"cq": _CQ, "__builtins__": SAFE_BUILTINS})
        return list(_TRACE), None
    except _Timeout:
        return list(_TRACE), "Timeout"
    except BaseException as exc:
        return list(_TRACE), f"{type(exc).__name__}: {str(exc)[:80]}"
    finally:
        signal.alarm(0)


def ops(tr):
    return tuple(op for op, _ in tr)


def values(tr):
    """Numeric values with roles; plane direction components are skipped (they are axis-aligned constants)."""
    out = []
    for op, vals in tr:
        if op == "plane":
            out += [("origin", v) for v in vals[:3]]
        elif op in ("moveTo", "lineTo"):
            out += [("xy", v) for v in vals]
        elif op == "arc":
            out += [("arc", v) for v in vals]
        elif op == "circle":
            out += [("radius", v) for v in vals]
        elif op.startswith("extrude"):
            out += [("extrude", v) for v in vals]
    return out
