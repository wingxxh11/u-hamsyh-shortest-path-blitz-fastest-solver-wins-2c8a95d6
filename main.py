"""Shortest Path Blitz solver.

Architecture: a slim eager tier plus deferred search branches.

Eager tier: read the case, parse it with the _json C scanner over a
whitespace-translated byte stream (map(int, split) fallback), build
adjacency (packed-integer edges, or tuple edges for pure chains and
true hubs; indegree counted in the same pass), group unique query
pairs by source, dispatch, and write answers. The no-edge case is
answered here without compiling any search code.

Deferred branches: each search discipline is a string compiled with
exec only when dispatch selects it, so a process pays compile cost
for exactly one branch: fresh-distance Dijkstra (packed or tuple
adjacency), timestamped Dijkstra, bucket-heap Dial for small
weights, or bidirectional search for few-pair workloads.

Settle discipline inside a branch is chosen per source by target
density (dense: at least one target per eight nodes). Sparse
targets: early-exit search that stops when every
target settles. Dense targets: harvest search that settles the
whole reachable component with no target bookkeeping in the inner
loop, then reads answers off the distance array. Heap branches use
deferred heappushpop settling (the settle batch's smallest
candidate merges with the heap top through one pushpop). Every
branch settles indegree-1 nodes inline from a settled predecessor
and never pushes outdegree-0 non-targets. Answers are kept in
per-source dicts; when repeated pairs dominate, answer strings are
materialized once per unique pair.
"""
import gc
import os
import sys

gc.disable()

INF = 1 << 62
_TR = bytes.maketrans(b" \t\r\n", b",,,,")


class _Ctx:
    object_hook = None
    parse_int = int
    parse_float = float
    parse_constant = None
    strict = True
    object_pairs_hook = None
    memo = {}


try:
    import _json
    _SCAN = _json.make_scanner(_Ctx())
except Exception:
    _SCAN = None


def read_input():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    names = [x for x in os.listdir(in_dir) if x.endswith(".in")]
    if len(names) > 1:
        names.sort(key=lambda x: os.path.getmtime(os.path.join(in_dir, x)))
    path = os.path.join(in_dir, names[-1])
    with open(path, "rb") as fh:
        return fh.read(), names[-1][:-3]


def parse(data):
    if _SCAN is not None:
        try:
            s = b"[" + data.translate(_TR).rstrip(b",") + b"]"
            return _SCAN(s.decode(), 0)[0]
        except ValueError:
            pass
    return list(map(int, data.split()))


_BRANCHES = {}

_BRANCHES["fresh_packed"] = """
import heapq

def run(adj, indeg, outdeg, groups, n, smap):
    tmark = bytearray(n)
    push = heapq.heappush
    pop = heapq.heappop
    pushpop = heapq.heappushpop
    for source, tlist in groups.items():
        if outdeg[source] == 0:
            if source in tlist:
                smap[source] = {source: 0}
            continue
        dist = [INF] * n
        dist[source] = 0
        dense = len(tlist) * 8 >= n
        if dense:
            heap = []
            pend = source
            stack = []
            sappend = stack.append
            spop = stack.pop
            while True:
                if heap:
                    key = pushpop(heap, pend) if pend is not None else pop(heap)
                elif pend is not None:
                    key = pend
                else:
                    break
                pend = None
                u = key & 32767
                if (key >> 15) != dist[u]:
                    continue
                sappend(u)
                while stack:
                    x = spop()
                    dx = dist[x]
                    for packed in adj[x]:
                        v = packed & 32767
                        nd = dx + (packed >> 15)
                        if nd < dist[v]:
                            dist[v] = nd
                            if indeg[v] == 1:
                                sappend(v)
                            elif outdeg[v]:
                                nk = (nd << 15) | v
                                if pend is None or nk < pend:
                                    if pend is not None:
                                        push(heap, pend)
                                    pend = nk
                                else:
                                    push(heap, nk)
            smap[source] = {t: dist[t] for t in tlist if dist[t] < INF}
            continue
        for t in tlist:
            tmark[t] = 1
        remaining = len(tlist)
        answers = {}
        if tmark[source]:
            tmark[source] = 0
            answers[source] = 0
            remaining -= 1
        heap = []
        pend = source
        stack = []
        sappend = stack.append
        spop = stack.pop
        while remaining:
            if heap:
                key = pushpop(heap, pend) if pend is not None else pop(heap)
            elif pend is not None:
                key = pend
            else:
                break
            pend = None
            u = key & 32767
            if (key >> 15) != dist[u]:
                continue
            sappend(u)
            while stack:
                x = spop()
                dx = dist[x]
                if tmark[x]:
                    tmark[x] = 0
                    answers[x] = dx
                    remaining -= 1
                    if not remaining:
                        break
                for packed in adj[x]:
                    v = packed & 32767
                    nd = dx + (packed >> 15)
                    if nd < dist[v]:
                        dist[v] = nd
                        if indeg[v] == 1:
                            sappend(v)
                        elif outdeg[v] or tmark[v]:
                            nk = (nd << 15) | v
                            if pend is None or nk < pend:
                                if pend is not None:
                                    push(heap, pend)
                                pend = nk
                            else:
                                push(heap, nk)
        for t in tlist:
            tmark[t] = 0
        if answers:
            smap[source] = answers
"""

_BRANCHES["fresh_tuple"] = """
import heapq

def run(adj, indeg, outdeg, groups, n, smap):
    tmark = bytearray(n)
    push = heapq.heappush
    pop = heapq.heappop
    pushpop = heapq.heappushpop
    for source, tlist in groups.items():
        if outdeg[source] == 0:
            if source in tlist:
                smap[source] = {source: 0}
            continue
        dist = [INF] * n
        dist[source] = 0
        dense = len(tlist) * 8 >= n
        if dense:
            heap = []
            pend = source
            stack = []
            sappend = stack.append
            spop = stack.pop
            while True:
                if heap:
                    key = pushpop(heap, pend) if pend is not None else pop(heap)
                elif pend is not None:
                    key = pend
                else:
                    break
                pend = None
                u = key & 32767
                if (key >> 15) != dist[u]:
                    continue
                sappend(u)
                while stack:
                    x = spop()
                    dx = dist[x]
                    for w, v in adj[x]:
                        nd = dx + w
                        if nd < dist[v]:
                            dist[v] = nd
                            if indeg[v] == 1:
                                sappend(v)
                            elif outdeg[v]:
                                nk = (nd << 15) | v
                                if pend is None or nk < pend:
                                    if pend is not None:
                                        push(heap, pend)
                                    pend = nk
                                else:
                                    push(heap, nk)
            smap[source] = {t: dist[t] for t in tlist if dist[t] < INF}
            continue
        for t in tlist:
            tmark[t] = 1
        remaining = len(tlist)
        answers = {}
        if tmark[source]:
            tmark[source] = 0
            answers[source] = 0
            remaining -= 1
        heap = []
        pend = source
        stack = []
        sappend = stack.append
        spop = stack.pop
        while remaining:
            if heap:
                key = pushpop(heap, pend) if pend is not None else pop(heap)
            elif pend is not None:
                key = pend
            else:
                break
            pend = None
            u = key & 32767
            if (key >> 15) != dist[u]:
                continue
            sappend(u)
            while stack:
                x = spop()
                dx = dist[x]
                if tmark[x]:
                    tmark[x] = 0
                    answers[x] = dx
                    remaining -= 1
                    if not remaining:
                        break
                for w, v in adj[x]:
                    nd = dx + w
                    if nd < dist[v]:
                        dist[v] = nd
                        if indeg[v] == 1:
                            sappend(v)
                        elif outdeg[v] or tmark[v]:
                            nk = (nd << 15) | v
                            if pend is None or nk < pend:
                                if pend is not None:
                                    push(heap, pend)
                                pend = nk
                            else:
                                push(heap, nk)
        for t in tlist:
            tmark[t] = 0
        if answers:
            smap[source] = answers
"""

_BRANCHES["stamp_packed"] = """
import heapq

def run(adj, indeg, outdeg, groups, n, smap):
    tmark = bytearray(n)
    dist = [INF] * n
    stamp = [0] * n
    cur = 0
    push = heapq.heappush
    pop = heapq.heappop
    pushpop = heapq.heappushpop
    for source, tlist in groups.items():
        if outdeg[source] == 0:
            if source in tlist:
                smap[source] = {source: 0}
            continue
        cur += 1
        stamp[source] = cur
        dist[source] = 0
        dense = len(tlist) * 8 >= n
        if dense:
            heap = []
            pend = source
            stack = []
            sappend = stack.append
            spop = stack.pop
            while True:
                if heap:
                    key = pushpop(heap, pend) if pend is not None else pop(heap)
                elif pend is not None:
                    key = pend
                else:
                    break
                pend = None
                u = key & 32767
                if stamp[u] != cur or (key >> 15) != dist[u]:
                    continue
                sappend(u)
                while stack:
                    x = spop()
                    dx = dist[x]
                    for packed in adj[x]:
                        v = packed & 32767
                        nd = dx + (packed >> 15)
                        if stamp[v] != cur or nd < dist[v]:
                            stamp[v] = cur
                            dist[v] = nd
                            if indeg[v] == 1:
                                sappend(v)
                            elif outdeg[v]:
                                nk = (nd << 15) | v
                                if pend is None or nk < pend:
                                    if pend is not None:
                                        push(heap, pend)
                                    pend = nk
                                else:
                                    push(heap, nk)
            smap[source] = {t: dist[t] for t in tlist if stamp[t] == cur}
            continue
        for t in tlist:
            tmark[t] = 1
        remaining = len(tlist)
        answers = {}
        if tmark[source]:
            tmark[source] = 0
            answers[source] = 0
            remaining -= 1
        heap = []
        pend = source
        stack = []
        sappend = stack.append
        spop = stack.pop
        while remaining:
            if heap:
                key = pushpop(heap, pend) if pend is not None else pop(heap)
            elif pend is not None:
                key = pend
            else:
                break
            pend = None
            u = key & 32767
            if stamp[u] != cur or (key >> 15) != dist[u]:
                continue
            sappend(u)
            while stack:
                x = spop()
                dx = dist[x]
                if tmark[x]:
                    tmark[x] = 0
                    answers[x] = dx
                    remaining -= 1
                    if not remaining:
                        break
                for packed in adj[x]:
                    v = packed & 32767
                    nd = dx + (packed >> 15)
                    if stamp[v] != cur or nd < dist[v]:
                        stamp[v] = cur
                        dist[v] = nd
                        if indeg[v] == 1:
                            sappend(v)
                        elif outdeg[v] or tmark[v]:
                            nk = (nd << 15) | v
                            if pend is None or nk < pend:
                                if pend is not None:
                                    push(heap, pend)
                                pend = nk
                            else:
                                push(heap, nk)
        for t in tlist:
            tmark[t] = 0
        if answers:
            smap[source] = answers
"""

_BRANCHES["stamp_tuple"] = """
import heapq

def run(adj, indeg, outdeg, groups, n, smap):
    tmark = bytearray(n)
    dist = [INF] * n
    stamp = [0] * n
    cur = 0
    push = heapq.heappush
    pop = heapq.heappop
    pushpop = heapq.heappushpop
    for source, tlist in groups.items():
        if outdeg[source] == 0:
            if source in tlist:
                smap[source] = {source: 0}
            continue
        cur += 1
        stamp[source] = cur
        dist[source] = 0
        dense = len(tlist) * 8 >= n
        if dense:
            heap = []
            pend = source
            stack = []
            sappend = stack.append
            spop = stack.pop
            while True:
                if heap:
                    key = pushpop(heap, pend) if pend is not None else pop(heap)
                elif pend is not None:
                    key = pend
                else:
                    break
                pend = None
                u = key & 32767
                if stamp[u] != cur or (key >> 15) != dist[u]:
                    continue
                sappend(u)
                while stack:
                    x = spop()
                    dx = dist[x]
                    for w, v in adj[x]:
                        nd = dx + w
                        if stamp[v] != cur or nd < dist[v]:
                            stamp[v] = cur
                            dist[v] = nd
                            if indeg[v] == 1:
                                sappend(v)
                            elif outdeg[v]:
                                nk = (nd << 15) | v
                                if pend is None or nk < pend:
                                    if pend is not None:
                                        push(heap, pend)
                                    pend = nk
                                else:
                                    push(heap, nk)
            smap[source] = {t: dist[t] for t in tlist if stamp[t] == cur}
            continue
        for t in tlist:
            tmark[t] = 1
        remaining = len(tlist)
        answers = {}
        if tmark[source]:
            tmark[source] = 0
            answers[source] = 0
            remaining -= 1
        heap = []
        pend = source
        stack = []
        sappend = stack.append
        spop = stack.pop
        while remaining:
            if heap:
                key = pushpop(heap, pend) if pend is not None else pop(heap)
            elif pend is not None:
                key = pend
            else:
                break
            pend = None
            u = key & 32767
            if stamp[u] != cur or (key >> 15) != dist[u]:
                continue
            sappend(u)
            while stack:
                x = spop()
                dx = dist[x]
                if tmark[x]:
                    tmark[x] = 0
                    answers[x] = dx
                    remaining -= 1
                    if not remaining:
                        break
                for w, v in adj[x]:
                    nd = dx + w
                    if stamp[v] != cur or nd < dist[v]:
                        stamp[v] = cur
                        dist[v] = nd
                        if indeg[v] == 1:
                            sappend(v)
                        elif outdeg[v] or tmark[v]:
                            nk = (nd << 15) | v
                            if pend is None or nk < pend:
                                if pend is not None:
                                    push(heap, pend)
                                pend = nk
                            else:
                                push(heap, nk)
        for t in tlist:
            tmark[t] = 0
        if answers:
            smap[source] = answers
"""

_BRANCHES["dial"] = """
import heapq

def run(adj, indeg, outdeg, groups, n, smap):
    tmark = bytearray(n)
    push = heapq.heappush
    pop = heapq.heappop
    for source, tlist in groups.items():
        if outdeg[source] == 0:
            if source in tlist:
                smap[source] = {source: 0}
            continue
        dist = [INF] * n
        dist[source] = 0
        dense = len(tlist) * 8 >= n
        if dense:
            buckets = {0: [source]}
            bheap = [0]
            while bheap:
                c = pop(bheap)
                stack = buckets.pop(c, None)
                if not stack:
                    continue
                todo = [u for u in stack if dist[u] == c]
                while todo:
                    x = todo.pop()
                    dx = dist[x]
                    for packed in adj[x]:
                        v = packed & 32767
                        nd = dx + (packed >> 15)
                        if nd < dist[v]:
                            dist[v] = nd
                            if indeg[v] == 1 or nd == c:
                                todo.append(v)
                            elif outdeg[v]:
                                b = buckets.get(nd)
                                if b is None:
                                    buckets[nd] = [v]
                                    push(bheap, nd)
                                else:
                                    b.append(v)
            smap[source] = {t: dist[t] for t in tlist if dist[t] < INF}
            continue
        for t in tlist:
            tmark[t] = 1
        remaining = len(tlist)
        answers = {}
        if tmark[source]:
            tmark[source] = 0
            answers[source] = 0
            remaining -= 1
        buckets = {0: [source]}
        bheap = [0]
        while bheap and remaining:
            c = pop(bheap)
            stack = buckets.pop(c, None)
            if not stack:
                continue
            todo = [u for u in stack if dist[u] == c]
            while todo:
                x = todo.pop()
                dx = dist[x]
                if tmark[x]:
                    tmark[x] = 0
                    answers[x] = dx
                    remaining -= 1
                    if not remaining:
                        break
                for packed in adj[x]:
                    v = packed & 32767
                    nd = dx + (packed >> 15)
                    if nd < dist[v]:
                        dist[v] = nd
                        if indeg[v] == 1 or nd == c:
                            todo.append(v)
                        elif outdeg[v] or tmark[v]:
                            b = buckets.get(nd)
                            if b is None:
                                buckets[nd] = [v]
                                push(bheap, nd)
                            else:
                                b.append(v)
        for t in tlist:
            tmark[t] = 0
        if answers:
            smap[source] = answers
"""

_BRANCHES["bidir"] = """
import heapq

def run(adj, indeg, outdeg, uniq, n, smap):
    radj = [[] for _ in range(n)]
    for u in range(n):
        for packed in adj[u]:
            radj[packed & 32767].append((packed & ~32767) | u)
    df = [INF] * n
    db = [INF] * n
    sf = [0] * n
    sb = [0] * n
    push = heapq.heappush
    pop = heapq.heappop
    cur = 0
    for s, t in uniq:
        cur += 1
        d = smap.get(s)
        if d is None:
            d = smap[s] = {}
        if s == t:
            d[t] = 0
            continue
        sf[s] = cur
        df[s] = 0
        sb[t] = cur
        db[t] = 0
        hf = [s]
        hb = [t]
        best = INF
        while hf and hb:
            if (hf[0] >> 15) + (hb[0] >> 15) >= best:
                break
            if hf[0] <= hb[0]:
                key = pop(hf)
                u = key & 32767
                if sf[u] != cur or (key >> 15) != df[u]:
                    continue
                stack = [u]
                sappend = stack.append
                spop = stack.pop
                while stack:
                    x = spop()
                    dx = df[x]
                    if sb[x] == cur and dx + db[x] < best:
                        best = dx + db[x]
                    for packed in adj[x]:
                        v = packed & 32767
                        nd = dx + (packed >> 15)
                        if sf[v] != cur or nd < df[v]:
                            sf[v] = cur
                            df[v] = nd
                            if sb[v] == cur and nd + db[v] < best:
                                best = nd + db[v]
                            if indeg[v] == 1:
                                sappend(v)
                            elif outdeg[v]:
                                push(hf, (nd << 15) | v)
            else:
                key = pop(hb)
                u = key & 32767
                if sb[u] != cur or (key >> 15) != db[u]:
                    continue
                stack = [u]
                sappend = stack.append
                spop = stack.pop
                while stack:
                    x = spop()
                    dx = db[x]
                    if sf[x] == cur and dx + df[x] < best:
                        best = dx + df[x]
                    for packed in radj[x]:
                        v = packed & 32767
                        nd = dx + (packed >> 15)
                        if sb[v] != cur or nd < db[v]:
                            sb[v] = cur
                            db[v] = nd
                            if sf[v] == cur and nd + df[v] < best:
                                best = nd + df[v]
                            if outdeg[v] == 1:
                                sappend(v)
                            elif indeg[v]:
                                push(hb, (nd << 15) | v)
        if best != INF:
            d[t] = best
"""


def load_branch(name):
    namespace = {"INF": INF}
    exec(_BRANCHES[name], namespace)
    return namespace["run"]


def write_answers(case_id, text):
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w") as fh:
        fh.write(text)
        fh.write("\n")
    sys.stdout.flush()
    os._exit(0)


def main():
    data, case_id = read_input()
    vals = parse(data)
    n, m, q = vals[0], vals[1], vals[2]
    if m == 0:
        ss = vals[3:3 + 2 * q:2]
        ts = vals[4:3 + 2 * q:2]
        write_answers(case_id,
                      "\n".join("0" if s == t else "-1"
                                for s, t in zip(ss, ts)))
    e = vals[3:3 + 3 * m]
    us, vs, ws = e[0::3], e[1::3], e[2::3]
    maxw = max(ws)
    outdeg = [0] * n
    for u in us:
        outdeg[u] += 1
    maxdeg = max(outdeg) if n else 0
    tuple_adj = maxdeg <= 2 or (maxw > 30000 and maxdeg * 3 >= n)
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    if tuple_adj:
        for u, v, w in zip(us, vs, ws):
            adj[u].append((w, v))
            indeg[v] += 1
    else:
        for u, v, w in zip(us, vs, ws):
            adj[u].append((w << 15) | v)
            indeg[v] += 1
    qs = vals[3 + 3 * m:3 + 3 * m + 2 * q]
    pairs = list(zip(qs[0::2], qs[1::2]))
    uniq = list(dict.fromkeys(pairs))
    groups = {}
    for s, t in uniq:
        g = groups.get(s)
        if g is None:
            groups[s] = [t]
        else:
            g.append(t)
    smap = {}
    avg_t = len(uniq) / max(len(groups), 1)
    use_bidir = (not tuple_adj) and maxw > 64 and len(uniq) <= 64 and avg_t <= 6 and n >= 1000
    if use_bidir:
        load_branch("bidir")(adj, indeg, outdeg, uniq, n, smap)
    elif maxw <= 64 and not tuple_adj:
        load_branch("dial")(adj, indeg, outdeg, groups, n, smap)
    elif len(groups) * n <= 3000000 and avg_t >= 20:
        load_branch("fresh_tuple" if tuple_adj else "fresh_packed")(
            adj, indeg, outdeg, groups, n, smap)
    else:
        load_branch("stamp_tuple" if tuple_adj else "stamp_packed")(
            adj, indeg, outdeg, groups, n, smap)
    if len(uniq) * 2 <= len(pairs):
        full = {}
        for s, t in uniq:
            d = smap.get(s)
            full[(s, t)] = str(d.get(t, -1)) if d is not None else "-1"
        text = "\n".join(map(full.__getitem__, pairs))
    else:
        out = []
        append = out.append
        for s, t in pairs:
            d = smap.get(s)
            append(str(d.get(t, -1)) if d is not None else "-1")
        text = "\n".join(out)
    write_answers(case_id, text)


if __name__ == "__main__":
    main()
