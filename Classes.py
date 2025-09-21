import numpy as np
import heapq


def dijkstra_grid_avg(A, start=(2,2), allow_diagonals=False, start_cost_is_zero=False):
    R, C = len(A), len(A[0])
    sr, sc = start
    dirs = [(1,0),(-1,0),(0,1),(0,-1)]
    if allow_diagonals:
        dirs += [(1,1),(1,-1),(-1,1),(-1,-1)]

    INF = float('inf')
    dist = [[INF]*C for _ in range(R)]
    steps = [[0]*C for _ in range(R)]

    # start setup
    dist[sr][sc] = 0 if start_cost_is_zero else A[sr][sc]
    steps[sr][sc] = 0

    pq = [(dist[sr][sc], 0, (sr,sc))]  # (dist, steps, (r,c))

    while pq:
        d, s, (r,c) = heapq.heappop(pq)
        if d != dist[r][c]:
            continue
        for dr, dc in dirs:
            nr, nc = r+dr, c+dc
            if 0 <= nr < R and 0 <= nc < C:
                nd = d + A[nr][nc]
                ns = s + 1
                if nd < dist[nr][nc]:
                    dist[nr][nc] = nd
                    steps[nr][nc] = ns
                    heapq.heappush(pq, (nd, ns, (nr,nc)))

    # build numpy array of averages
    avg = np.full((R,C), np.nan)  # NaN for unreachable or start
    for r in range(R):
        for c in range(C):
            if dist[r][c] < INF and steps[r][c] > 0:
                avg[r,c] = dist[r][c] / (steps[r][c]+1)

    return avg

def astar_window(costs, start, targets, allow_diagonals=True):
    R, C = costs.shape
    dirs = [(1,0),(-1,0),(0,1),(0,-1)]
    if allow_diagonals:
        dirs += [(1,1),(1,-1),(-1,1),(-1,-1)]
    import heapq, math
    INF = float('inf')
    g = [[INF]*C for _ in range(R)]
    parent = [[None]*C for _ in range(R)]
    sr, sc = start
    g[sr][sc] = 0.0
    def h(r,c):
        # min Euclidean distance to any target cell
        return min(math.hypot(r-tr, c-tc) for tr,tc in targets)
    pq = [(h(sr,sc), 0.0, (sr,sc))]
    goal = None
    target_set = set(targets)
    while pq:
        f, gc, (r,c) = heapq.heappop(pq)
        if (r,c) in target_set:
            goal = (r,c); break
        if gc != g[r][c]:
            continue
        for dr,dc in dirs:
            nr, nc = r+dr, c+dc
            if 0 <= nr < R and 0 <= nc < C:
                step_cost = costs[nr, nc] * (math.hypot(dr,dc))
                ng = gc + step_cost
                if ng < g[nr][nc]:
                    g[nr][nc] = ng
                    parent[nr][nc] = (r,c)
                    heapq.heappush(pq, (ng + h(nr,nc), ng, (nr,nc)))
    if goal is None:
        return None  # no path in window
    # reconstruct just the first move
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur[0]][cur[1]]
    path.reverse()
    return path[1] if len(path) >= 2 else None