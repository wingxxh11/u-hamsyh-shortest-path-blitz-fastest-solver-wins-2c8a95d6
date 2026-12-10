"""Shortest Path Blitz solver.

Substrate: _json C scanner over a whitespace-translated byte stream
(minimal scanner context, no json package import), map(int, split)
fallback. Adjacency: tuple edges for pure chains (maxdeg <= 2) and
true hubs, packed-integer edges otherwise; indegree counted in the
build pass. Search: per-source Dijkstra with indegree-1 inline
settling and leaf-skip; fresh distance lists when sources x n is
at most 3M (Exp-055: the avg-targets condition cost 8-12% on
chain/fan families; the sources x n bound alone keeps the
allocation amortized), timestamped distances otherwise;
bucket-heap Dial for maxw up to 2000 (Exp-055 threshold sweep:
1000 -> 0.888, 2000 -> 0.879, 4000 -> 0.884, unbounded -> 0.925
with many-family 1.29); gated bidirectional search for few-pair
workloads.
Repeated query pairs are deduped in C via dict.fromkeys.
"""
import gc
import heapq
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
    names.sort(key=lambda x: os.path.getmtime(os.path.join(in_dir, x)))
    path = os.path.join(in_dir, names[-1])
    with open(path, "rb") as fh:
        return fh.read(), names[-1][:-3]


def parse(data):
    if _SCAN is not None:
        try:
            s = b"[" + data.strip().translate(_TR) + b"]"
            return _SCAN(s.decode(), 0)[0]
        except ValueError:
            pass
    return list(map(int, data.split()))


def search_heap(adj, indeg, outdeg, source, tmark, remaining, answers,
                dist, stamp, cur, tuple_adj):
    stamp[source] = cur
    dist[source] = 0
    if tmark[source]:
        tmark[source] = 0
        answers[source] = 0
        remaining -= 1
        if not remaining:
            return
    push = heapq.heappush
    pop = heapq.heappop
    heap = [source]
    stack = []
    sappend = stack.append
    spop = stack.pop
    while heap and remaining:
        key = pop(heap)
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
                    return
            if tuple_adj:
                for w, v in adj[x]:
                    nd = dx + w
                    if stamp[v] != cur or nd < dist[v]:
                        stamp[v] = cur
                        dist[v] = nd
                        if indeg[v] == 1:
                            sappend(v)
                        elif outdeg[v] or tmark[v]:
                            push(heap, (nd << 15) | v)
            else:
                for packed in adj[x]:
                    v = packed & 32767
                    nd = dx + (packed >> 15)
                    if stamp[v] != cur or nd < dist[v]:
                        stamp[v] = cur
                        dist[v] = nd
                        if indeg[v] == 1:
                            sappend(v)
                        elif outdeg[v] or tmark[v]:
                            push(heap, (nd << 15) | v)


def search_fresh(adj, indeg, outdeg, source, tmark, remaining, answers,
                 tuple_adj):
    dist = [INF] * len(adj)
    dist[source] = 0
    if tmark[source]:
        tmark[source] = 0
        answers[source] = 0
        remaining -= 1
        if not remaining:
            return
    push = heapq.heappush
    pop = heapq.heappop
    heap = [source]
    stack = []
    sappend = stack.append
    spop = stack.pop
    while heap and remaining:
        key = pop(heap)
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
                    return
            if tuple_adj:
                for w, v in adj[x]:
                    nd = dx + w
                    if nd < dist[v]:
                        dist[v] = nd
                        if indeg[v] == 1:
                            sappend(v)
                        elif outdeg[v] or tmark[v]:
                            push(heap, (nd << 15) | v)
            else:
                for packed in adj[x]:
                    v = packed & 32767
                    nd = dx + (packed >> 15)
                    if nd < dist[v]:
                        dist[v] = nd
                        if indeg[v] == 1:
                            sappend(v)
                        elif outdeg[v] or tmark[v]:
                            push(heap, (nd << 15) | v)


def search_dial(adj, indeg, outdeg, source, tmark, remaining, answers):
    dist = [INF] * len(adj)
    dist[source] = 0
    if tmark[source]:
        tmark[source] = 0
        answers[source] = 0
        remaining -= 1
        if not remaining:
            return
    push = heapq.heappush
    pop = heapq.heappop
    buckets = {0: [source]}
    bheap = [0]
    while bheap and remaining:
        c = pop(bheap)
        stack = buckets.pop(c, None)
        if not stack:
            continue
        todo = [u for u in stack if dist[u] == c]
        tappend = todo.append
        tpop = todo.pop
        while todo:
            x = tpop()
            dx = dist[x]
            if tmark[x]:
                tmark[x] = 0
                answers[x] = dx
                remaining -= 1
                if not remaining:
                    return
            for packed in adj[x]:
                v = packed & 32767
                nd = dx + (packed >> 15)
                if nd < dist[v]:
                    dist[v] = nd
                    if indeg[v] == 1 or nd == c:
                        tappend(v)
                    elif outdeg[v] or tmark[v]:
                        b = buckets.get(nd)
                        if b is None:
                            buckets[nd] = [v]
                            push(bheap, nd)
                        else:
                            b.append(v)


def bidir(adj, radj, indeg, outdeg, s, t, df, db, sf, sb, cur):
    if s == t:
        return 0
    sf[s] = cur
    df[s] = 0
    sb[t] = cur
    db[t] = 0
    push = heapq.heappush
    pop = heapq.heappop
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
    return best if best != INF else -1


def main():
    data, case_id = read_input()
    vals = parse(data)
    n, m, q = vals[0], vals[1], vals[2]
    e = vals[3:3 + 3 * m]
    us, vs, ws = e[0::3], e[1::3], e[2::3]
    maxw = max(ws) if m else 0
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
    dist = [INF] * n
    stamp = [0] * n
    tmark = bytearray(n)
    cur = 0
    use_dial = maxw <= 2000 and not tuple_adj
    avg_t = len(uniq) / max(len(groups), 1)
    use_fresh = len(groups) * n <= 3000000
    ans_map = {}
    use_bidir = (not tuple_adj) and maxw > 64 and len(uniq) <= 64 and avg_t <= 6 and n >= 1000
    if use_bidir:
        radj = [[] for _ in range(n)]
        for u in range(n):
            for packed in adj[u]:
                radj[packed & 32767].append((packed & ~32767) | u)
        df = [INF] * n
        db = [INF] * n
        sf = [0] * n
        sb = [0] * n
        for s, t in uniq:
            cur += 1
            ans_map[(s, t)] = bidir(adj, radj, indeg, outdeg, s, t,
                                    df, db, sf, sb, cur)
        groups = {}
    for s, tlist in groups.items():
        if outdeg[s] == 0:
            if s in tlist:
                ans_map[(s, s)] = 0
            continue
        for t in tlist:
            tmark[t] = 1
        found = {}
        if use_dial:
            search_dial(adj, indeg, outdeg, s, tmark, len(tlist), found)
        elif use_fresh:
            search_fresh(adj, indeg, outdeg, s, tmark, len(tlist), found,
                         tuple_adj)
        else:
            cur += 1
            search_heap(adj, indeg, outdeg, s, tmark, len(tlist), found,
                        dist, stamp, cur, tuple_adj)
        for t in tlist:
            tmark[t] = 0
        for t, d in found.items():
            ans_map[(s, t)] = d
    if len(uniq) * 2 <= len(pairs):
        full = {p: ans_map.get(p, -1) for p in uniq}
        answers = list(map(full.__getitem__, pairs))
    else:
        answers = [ans_map.get(p, -1) for p in pairs]
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w") as fh:
        fh.write("\n".join(map(str, answers)))
        fh.write("\n")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
