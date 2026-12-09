"""Shortest Path Blitz solver.

Reads one case from /input/<id>.in and writes exact shortest-path answers
to /output/<id>.out. Strategy: group queries by source, deduplicate pairs,
then run one Dijkstra per distinct source that stops as soon as every
target of that source is settled. Edge weights up to 10^12 and path totals
past 2^53 stay exact because all arithmetic is on Python integers.

Speed choices, each measured against plainer variants:
- adjacency as packed integers (weight << 15 | head) in per-node lists;
- a packed-integer binary heap for general weights, and a bucket-heap
  Dial queue (buckets keyed by exact distance) when the largest edge
  weight is small, where many nodes share distances;
- a fresh distance list per source when there are few sources, otherwise
  timestamped distance arrays so many-source cases pay no O(N) reset;
- lazy deletion everywhere, bytearray target marks, gc disabled, and a
  no-teardown exit after the output file is written.
"""

import gc
import os
import sys
from heapq import heappop, heappush


def solve():
    gc.disable()
    if len(sys.argv) > 2:
        inp, outp = sys.argv[1], sys.argv[2]
    else:
        # Every grader driver names the mount directories in the
        # environment (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR); in the
        # server sandbox their values are /input and /output.
        indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        # The grader mounts exactly one case file; taking the most
        # recently written .in keeps local runs sane if a stale file
        # from another test is still sitting there.
        names = [n for n in os.listdir(indir) if n.endswith(".in")]
        names.sort(key=lambda n: os.path.getmtime(os.path.join(indir, n)))
        name = names[-1]
        inp = os.path.join(indir, name)
        outp = os.path.join(outdir, name[:-3] + ".out")

    with open(inp, "rb") as f:
        data = f.read()
    it = iter(map(int, data.split()))
    n = next(it)
    m = next(it)
    q = next(it)

    adj = [[] for _ in range(n)]
    maxw = 0
    for _ in range(m):
        u = next(it)
        v = next(it)
        w = next(it)
        if u != v:  # a self-loop can never shorten a path
            adj[u].append((w << 15) | v)
            if w > maxw:
                maxw = w

    ans = ["-1"] * q
    by_src = {}
    for i in range(q):
        s = next(it)
        t = next(it)
        if s == t:
            ans[i] = "0"
        else:
            targets = by_src.get(s)
            if targets is None:
                by_src[s] = targets = {}
            slot = targets.get(t)
            if slot is None:
                targets[t] = [i]
            else:
                slot.append(i)

    push = heappush
    pop = heappop
    INF = 1 << 62
    is_target = bytearray(n)
    use_dial = 0 < maxw <= 512
    fresh = len(by_src) * n <= 300000

    if fresh:
        for s, targets in by_src.items():
            for t in targets:
                is_target[t] = 1
            dist = [INF] * n
            dist[s] = 0
            remaining = len(targets)
            if use_dial:
                buckets = {0: [s]}
                bheap = [0]
                while bheap:
                    d = pop(bheap)
                    bucket = buckets.pop(d, None)
                    if bucket is None:
                        continue
                    for u in bucket:
                        if d != dist[u]:
                            continue
                        if is_target[u]:
                            remaining -= 1
                            if remaining == 0:
                                break
                        for edge in adj[u]:
                            v = edge & 32767
                            nd = d + (edge >> 15)
                            if nd < dist[v]:
                                dist[v] = nd
                                nb = buckets.get(nd)
                                if nb is None:
                                    buckets[nd] = [v]
                                    push(bheap, nd)
                                else:
                                    nb.append(v)
                    if remaining == 0:
                        break
            else:
                heap = [s]
                while heap:
                    e = pop(heap)
                    u = e & 32767
                    d = e >> 15
                    if d != dist[u]:
                        continue
                    if is_target[u]:
                        remaining -= 1
                        if remaining == 0:
                            break
                    for edge in adj[u]:
                        v = edge & 32767
                        nd = d + (edge >> 15)
                        if nd < dist[v]:
                            dist[v] = nd
                            push(heap, (nd << 15) | v)
            for t, slots in targets.items():
                is_target[t] = 0
                if dist[t] != INF:
                    val = str(dist[t])
                    for i in slots:
                        ans[i] = val
    else:
        stamp = [0] * n
        dist = [0] * n
        cur = 0
        for s, targets in by_src.items():
            for t in targets:
                is_target[t] = 1
            cur += 1
            dist[s] = 0
            stamp[s] = cur
            remaining = len(targets)
            if use_dial:
                buckets = {0: [s]}
                bheap = [0]
                while bheap:
                    d = pop(bheap)
                    bucket = buckets.pop(d, None)
                    if bucket is None:
                        continue
                    for u in bucket:
                        if d != dist[u] or stamp[u] != cur:
                            continue
                        if is_target[u]:
                            remaining -= 1
                            if remaining == 0:
                                break
                        for edge in adj[u]:
                            v = edge & 32767
                            nd = d + (edge >> 15)
                            if stamp[v] != cur or nd < dist[v]:
                                stamp[v] = cur
                                dist[v] = nd
                                nb = buckets.get(nd)
                                if nb is None:
                                    buckets[nd] = [v]
                                    push(bheap, nd)
                                else:
                                    nb.append(v)
                    if remaining == 0:
                        break
            else:
                heap = [s]
                while heap:
                    e = pop(heap)
                    u = e & 32767
                    d = e >> 15
                    if d != dist[u] or stamp[u] != cur:
                        continue
                    if is_target[u]:
                        remaining -= 1
                        if remaining == 0:
                            break
                    for edge in adj[u]:
                        v = edge & 32767
                        nd = d + (edge >> 15)
                        if stamp[v] != cur or nd < dist[v]:
                            stamp[v] = cur
                            dist[v] = nd
                            push(heap, (nd << 15) | v)
            for t, slots in targets.items():
                is_target[t] = 0
                if stamp[t] == cur:
                    val = str(dist[t])
                    for i in slots:
                        ans[i] = val

    with open(outp, "w") as f:
        f.write("\n".join(ans))
        f.write("\n")


solve()
os._exit(0)
