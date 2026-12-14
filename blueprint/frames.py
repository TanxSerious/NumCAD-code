"""Bounding box and volume of each program's real CadQuery solid.

usage: frames.py IN_JSONL OUT_JSONL [WORKERS]   IN rows: id, code. OUT rows: id, ok, c (centre), e (max extent), v (volume).
"""
import json
import signal
import sys
import time
from multiprocessing import Pool


def work(row):
    import cadquery as cq

    def alarm(*_):
        raise TimeoutError

    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(120)
    try:
        ns = {}
        exec(row["code"], ns)
        vals = ns["solid"].vals()
        shape = vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)
        b = shape.BoundingBox()
        return dict(id=row["id"], ok=True, c=[(b.xmin + b.xmax) / 2, (b.ymin + b.ymax) / 2, (b.zmin + b.zmax) / 2],
                    e=max(b.xlen, b.ylen, b.zlen), v=shape.Volume())
    except BaseException as err:
        return dict(id=row["id"], ok=False, err=repr(err)[:200])
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    src, dst = sys.argv[1:3]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    rows = [json.loads(l) for l in open(src)]
    t = time.time()
    n = bad = 0
    with Pool(workers, maxtasksperchild=500) as pool, open(dst, "w") as out:
        for r in pool.imap_unordered(work, rows, chunksize=20):
            out.write(json.dumps(r) + "\n")
            n += 1
            bad += not r["ok"]
            if n % 10000 == 0:
                print(f"{n}/{len(rows)} bad {bad} {time.time() - t:.0f}s", flush=True)
    print(f"done {n} bad {bad} {time.time() - t:.0f}s", flush=True)
