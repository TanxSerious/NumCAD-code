"""Turn CAD-Recode and Fusion360 training rows into our method's format (E6: norm15 frame + plan v3 blueprint), the same
way the DeepCAD rows were built (normfmt.normalize + planfmt.add_plan, frame from the real solid's BoundingBox).

usage: convert_blueprint.py KIND IN_JSON OUT_DIR [--workers N] [--image-prefix P]
  KIND recode : code is CAD-Recode; translate to the GenCAD dialect (recode2gencad.py), keep it only when the
                translated solid matches the original (volume within 0.1%, bounding box within 0.1% of the extent)
  KIND gencad : code is already GenCAD dialect (Fusion360 legacy 4dp); spacing canonicalised to the DeepCAD form
Writes OUT_DIR/results.jsonl (resumable) and OUT_DIR/train.json; image paths get --image-prefix.
Each row runs in a worker process that the parent kills after --timeout s (OCC can hang in C code).
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import resource
import sys
import time
from pathlib import Path

PROMPT = "<image>\nGenerate the CADQuery code needed to create the CAD for the provided image. Just the code, no other words."
HERE = os.path.dirname(os.path.abspath(__file__))


def canon(code):
    """DeepCAD spacing: no blank lines, `loopN=` / `solidN=` / `solid=` without spaces, no space after commas, -0 as 0."""
    out = []
    for line in code.split("\n"):
        if not line.strip():
            continue
        line = re.sub(r"^(loop\d+|solid\d*)\s*=\s*", r"\1=", line)
        if not line.startswith("#"):
            line = re.sub(r",\s+", ",", line)
            line = re.sub(r"(?<![\d.])-0\.0000(?!\d)", "0.0000", line)
        out.append(line)
    return "\n".join(out)


def solid_of(code, var):
    import cadquery as cq
    ns = {}
    exec(code, ns)
    s = ns[var]
    vals = [v for v in (s.vals() if hasattr(s, "vals") else [s]) if hasattr(v, "BoundingBox")]
    if not vals:
        raise RuntimeError("no shape")
    return vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)


def convert(kind, code):
    from normfmt import normalize
    from planfmt import add_plan, plan_lines, split_plan, structure
    if kind == "recode":
        from recode2gencad import translate
        g = translate(code)
        s0 = solid_of(code, "r")
    else:
        g = canon(split_plan(code)[1])
        s0 = None
    s1 = solid_of(g, "solid")
    b = s1.BoundingBox()
    e = max(b.xlen, b.ylen, b.zlen)
    if e <= 0:
        raise RuntimeError("degenerate")
    v1 = s1.Volume()
    if s0 is not None:
        b0, v0 = s0.BoundingBox(), s0.Volume()
        if abs(v1 - v0) > 1e-3 * max(abs(v0), 1e-9):
            return None, f"volume {v0:.4g} vs {v1:.4g}"
        d = max(abs(getattr(b, k) - getattr(b0, k)) for k in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"))
        if d > 1e-3 * e:
            return None, f"bbox differs by {d:.4g}"
    if v1 <= 0:
        return None, "non-positive volume"
    c = [(b.xmin + b.xmax) / 2, (b.ymin + b.ymax) / 2, (b.zmin + b.zmax) / 2]
    norm = normalize(g, c, e)
    new = add_plan(norm)
    if new is None:
        return None, "normalized code does not trace"
    plan, back = split_plan(new)
    if back != norm or plan_lines(structure(back)) != plan:
        return None, "plan round trip"
    return new, None


def loop_worker(conn, kind, mem_gb):
    """Persistent worker with its own duplex pipe: receives (key, code), answers with a result row."""
    resource.setrlimit(resource.RLIMIT_AS, (mem_gb << 30, mem_gb << 30))
    while True:
        msg = conn.recv()
        if msg is None:
            return
        key, code = msg
        try:
            new, why = convert(kind, code)
            row = {"status": "ok", "code": new} if new else {"status": "rejected", "why": why}
        except BaseException as e:  # noqa: BLE001
            row = {"status": "error", "why": f"{type(e).__name__}: {e}"[:200]}
        row["id"] = key
        conn.send(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("recode", "gencad"))
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=120)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--mem-gb", type=int, default=16)
    ap.add_argument("--image-prefix", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.load(open(a.src))
    by_id = {}
    for i, r in enumerate(rows):
        conv = r["conversations"]
        by_id[str(r.get("id", i))] = (r["image"], conv[-1]["value"])
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        for line in res_path.open():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    todo = [(k, v[1]) for k, v in by_id.items() if k not in done]
    print(f"{len(by_id)} rows, {len(done)} done, {len(todo)} to convert", flush=True)

    # persistent workers, one private pipe each: killing a stuck worker cannot wedge anything shared
    sys.path.insert(0, HERE)
    import cadquery  # noqa: F401
    import normfmt, planfmt, recode2gencad  # noqa: F401,E401
    from multiprocessing.connection import wait
    ctx = mp.get_context("fork")
    feed = iter(todo)
    busy = {}   # conn -> (proc, key, t0)
    idle = []   # (conn, proc)

    def spawn():
        a_, b_ = ctx.Pipe()
        p = ctx.Process(target=loop_worker, args=(b_, a.kind, a.mem_gb), daemon=True)
        p.start()
        b_.close()
        idle.append((a_, p))

    for _ in range(min(a.workers, max(1, len(todo)))):
        spawn()
    fout = res_path.open("a")
    n, t0, last, more = 0, time.time(), time.time(), True
    while more or busy:
        while more and idle:
            item = next(feed, None)
            if item is None:
                more = False
                break
            conn, p = idle.pop()
            conn.send(item)
            busy[conn] = (p, item[0], time.time())
        for conn in wait(list(busy), timeout=1):
            p, key, _ = busy.pop(conn)
            try:
                row = conn.recv()
                idle.append((conn, p))
            except (EOFError, OSError):
                row = {"id": key, "status": "crash"}
                conn.close()
                p.join(1)
                spawn()
            fout.write(json.dumps(row) + "\n")
            n += 1
        now = time.time()
        for conn, (p, key, ts) in list(busy.items()):
            if now - ts > a.timeout:
                p.kill()
                p.join()
                conn.close()
                busy.pop(conn)
                fout.write(json.dumps({"id": key, "status": "timeout"}) + "\n")
                n += 1
                spawn()
        if now - last > 60:
            fout.flush()
            rate = n / (now - t0)
            print(f"{n}/{len(todo)} {rate:.1f}/s eta {(len(todo) - n) / max(rate, 1e-6) / 60:.0f} min", flush=True)
            last = now
    for conn, p in idle:
        conn.send(None)
    fout.close()

    from collections import Counter
    stat, why, data = Counter(), Counter(), []
    res = {}
    for line in res_path.open():
        r = json.loads(line)
        res[r["id"]] = r
    for k, (img, _) in by_id.items():
        r = res.get(k, {"status": "missing"})
        stat[r["status"]] += 1
        if r["status"] != "ok":
            why[(r.get("why") or r["status"]).split(" ")[0]] += 1
            continue
        data.append({"id": f"{a.kind}_{k}".replace("/", "_"), "image": a.image_prefix + img,
                     "conversations": [{"from": "human", "value": PROMPT}, {"from": "gpt", "value": r["code"]}]})
    json.dump(data, (out / "train.json").open("w"))
    print("status", dict(stat), "rows", len(data), flush=True)
    print("reasons", why.most_common(12), flush=True)


if __name__ == "__main__":
    main()
