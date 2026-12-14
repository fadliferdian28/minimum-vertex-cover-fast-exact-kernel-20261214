import os
import sys

BITS = [1 << i for i in range(64)]


def max_clique(cadj, k, best):
    # Tomita MCS branch and bound on bitmask adjacency (complement graph).
    bits = BITS

    def expand(size, cand):
        nonlocal best
        order = [0] * k
        bounds = [0] * k
        cnt = 0
        color = 0
        rest = cand
        while rest:
            color += 1
            avail = rest
            while avail:
                bit = avail & -avail
                v = bit.bit_length() - 1
                order[cnt] = v
                bounds[cnt] = color
                cnt += 1
                rest &= ~bit
                avail &= ~bit
                avail &= ~cadj[v]
        for i in range(cnt - 1, -1, -1):
            if size + bounds[i] <= best:
                return
            v = order[i]
            nxt = cand & cadj[v]
            if nxt:
                expand(size + 1, nxt)
            elif size + 1 > best:
                best = size + 1
            cand &= ~bits[v]

    expand(0, (1 << k) - 1)
    return best


def greedy_mis(adj, cand):
    # Lower bound for alpha: repeatedly take a minimum-degree vertex.
    size = 0
    while cand:
        pick = -1
        pick_deg = 999
        m = cand
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            d = (adj[v] & cand).bit_count()
            if d < pick_deg:
                pick_deg = d
                pick = v
            m &= ~bit
        size += 1
        cand &= ~(adj[pick] | BITS[pick])
    return size


def component_alpha(adj, verts):
    # Maximum independent set size of one connected component.
    k = len(verts)
    if k == 1:
        return 1
    pos = {v: i for i, v in enumerate(verts)}
    local = [0] * k
    for i, v in enumerate(verts):
        mask = 0
        m = adj[v]
        while m:
            bit = m & -m
            j = pos.get(bit.bit_length() - 1)
            if j is not None:
                mask |= BITS[j]
            m &= ~bit
        local[i] = mask
    full = (1 << k) - 1
    cadj = [full & ~local[i] & ~BITS[i] for i in range(k)]
    return max_clique(cadj, k, greedy_mis(local, full))


def solve_graph(n, adj):
    # Minimum vertex cover size = n - alpha, alpha = max independent set.
    alive = (1 << n) - 1
    alpha = 0
    # Reductions: isolated vertex joins the independent set; a leaf joins
    # it too and takes its only neighbour out with it.
    changed = True
    while changed:
        changed = False
        m = alive
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            m &= ~bit
            if not alive & bit:
                continue
            nbrs = adj[v] & alive
            deg = nbrs.bit_count()
            if deg == 0:
                alpha += 1
                alive &= ~bit
                changed = True
            elif deg == 1:
                alpha += 1
                alive &= ~bit
                alive &= ~nbrs
                changed = True
    if not alive:
        return n - alpha
    if alive == (1 << n) - 1:
        # Nothing reduced: try the whole graph as one component first.
        seed = alive & -alive
        comp = seed
        frontier = seed
        while frontier:
            grow = 0
            m = frontier
            while m:
                bit = m & -m
                grow |= adj[bit.bit_length() - 1]
                m &= ~bit
            frontier = grow & ~comp
            comp |= frontier
        if comp == alive:
            cadj = [alive & ~adj[i] & ~BITS[i] for i in range(n)]
            return n - max_clique(cadj, n, greedy_mis(adj, alive))
    # Split what is left into connected components and solve each apart.
    rest = alive
    while rest:
        seed = rest & -rest
        comp = seed
        frontier = seed
        while frontier:
            grow = 0
            m = frontier
            while m:
                bit = m & -m
                grow |= adj[bit.bit_length() - 1]
                m &= ~bit
            frontier = grow & rest & ~comp
            comp |= frontier
        rest &= ~comp
        verts = []
        m = comp
        while m:
            bit = m & -m
            verts.append(bit.bit_length() - 1)
            m &= ~bit
        alpha += component_alpha(adj, verts)
    return n - alpha


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    t = nums[0]
    idx = 1
    out = []
    append = out.append
    for _ in range(t):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        end = idx + 2 * m
        while idx < end:
            u = nums[idx]
            v = nums[idx + 1]
            idx += 2
            adj[u] |= BITS[v]
            adj[v] |= BITS[u]
        append(str(solve_graph(n, adj)))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    try:
        for entry in sorted(os.listdir(in_dir)):
            if entry.endswith(".in"):
                name = entry
                break
    except OSError:
        name = None
    if name is None:
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    result = solve(data)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write(result)


if __name__ == "__main__":
    main()
