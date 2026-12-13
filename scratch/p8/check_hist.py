#!/usr/bin/env python3
"""Offline checker for STRATA_DUMP_HIST: every staged penalty-history window must equal `penalty_rows`.

A line is  H <p> <T> <pn> <h> | <reply tail tokens> | <window T tokens> | <T*h rows>
where `pn` is how many reply tokens the session held before the window and the reply tail is the last
min(pn, h+8) of them (the penalty window starts at the reply's beginning).  Row t must be the last h tokens of
(prefix, window[0..t]), -1 padded in front - exactly the serial loop's rule, for a serial window and for a
pipelined one alike.
"""
import sys
from pathlib import Path


def check_line(line):
    f = line.split("|")
    if len(f) != 4:
        return None, "bad fields"
    head = f[0].split()
    p, T, pn, h = int(head[1]), int(head[2]), int(head[3]), int(head[4])
    ptok = [int(x) for x in f[1].split()]
    win = [int(x) for x in f[2].split()]
    hist = [int(x) for x in f[3].split()]
    if len(win) != T or len(hist) != T * h:
        return None, f"lengths T={T} win={len(win)} hist={len(hist)} h={h}"
    bad = 0
    first = None
    for t in range(T):
        avail = pn + t + 1
        take = min(h, avail)
        cat = ptok + win[: t + 1]
        exp = [-1] * (h - take) + cat[-take:]
        got = hist[t * h:(t + 1) * h]
        if exp != got:
            bad += 1
            if first is None:
                first = {"p": p, "T": T, "t": t, "pn": pn,
                         "exp": exp, "got": got}
    return {"p": p, "T": T, "pn": pn, "h": h, "rows": T, "bad_rows": bad, "first": first}, None


def main(argv):
    path = Path(argv[1])
    n = rows = bad = 0
    first = None
    errs = []
    segs = []          # per request: [windows, T values, (p - pn) values]
    cur = None
    prev_p = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("H "):
            continue
        r, e = check_line(line)
        n += 1
        if e:
            errs.append(e)
            continue
        rows += r["rows"]
        if r["bad_rows"]:
            bad += r["bad_rows"]
            first = first or r["first"]
        if prev_p is None or r["p"] <= prev_p:     # a new request's first window starts over
            cur = [0, [], set()]
            segs.append(cur)
        prev_p = r["p"]
        cur[0] += 1
        cur[1].append(r["T"])
        cur[2].add(r["p"] - r["pn"])                # must stay constant inside one request
    drift = [s for s in segs if len(s[2]) != 1]
    print(f"requests={len(segs)} windows={n} rows={rows} bad_rows={bad} errors={len(errs)} "
          f"prefix_drift_requests={len(drift)}")
    for i, s in enumerate(segs):
        ts = s[1]
        print(f"  req {i}: windows={s[0]} T 1..{max(ts)} mean {sum(ts)/len(ts):.2f} p-pn={sorted(s[2])[:4]}")
    if first:
        print("first mismatch:", first)
    if errs:
        print("errors:", errs[:3])
    return 0 if (n > 0 and bad == 0 and not errs) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
