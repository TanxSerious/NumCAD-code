"""frames.py's work, with each program in its own forked process and a hard time limit.

frames.py's Pool waits forever once a worker dies mid-chunk, and real model outputs can do that. Here a crash or a stuck
C call costs only that row, and every input row gets an output row.
usage: frames_safe.py IN_JSONL OUT_JSONL [WORKERS]
"""
import json
import multiprocessing as mp
import sys
import time

import cadquery  # noqa: F401  imported once here, so each fork is cheap

from frames import work

LIMIT = 150  # past work()'s own 120 s alarm, which cannot interrupt a C call


def child(row, conn):
    conn.send(work(row))
    conn.close()


def finish(proc, conn):
    proc.join(timeout=5)
    if proc.is_alive():
        proc.kill()
        proc.join()
    conn.close()


src, dst = sys.argv[1:3]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 32
rows = [json.loads(l) for l in open(src)]
ctx = mp.get_context("fork")
todo = iter(rows)
running = {}
more = True
n = died = slow = bad = 0
t = time.time()
with open(dst, "w") as out:
    while more or running:
        while more and len(running) < workers:
            row = next(todo, None)
            if row is None:
                more = False
                break
            recv_end, send_end = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=child, args=(row, send_end))
            proc.start()
            send_end.close()
            running[proc] = (row, recv_end, time.time())
        time.sleep(0.005)
        for proc, (row, conn, t0) in list(running.items()):
            if conn.poll():
                try:
                    r = conn.recv()
                except EOFError:
                    proc.join(timeout=5)
                    r = dict(id=row["id"], ok=False, err=f"process died, exit code {proc.exitcode}")
                    died += 1
                    print("died", row["id"], proc.exitcode, flush=True)
            elif time.time() - t0 > LIMIT:
                proc.kill()
                r = dict(id=row["id"], ok=False, err="hard time limit")
                slow += 1
                print("hard limit", row["id"], flush=True)
            else:
                continue
            finish(proc, conn)
            del running[proc]
            out.write(json.dumps(r) + "\n")
            out.flush()
            n += 1
            bad += not r["ok"]
            if n % 1000 == 0:
                print(f"{n}/{len(rows)} bad {bad} {time.time() - t:.0f}s", flush=True)
print(f"done {n} bad {bad} died {died} hard limit {slow} {time.time() - t:.0f}s", flush=True)
