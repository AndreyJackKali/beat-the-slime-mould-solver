"""Beat the slime mould — V7 deterministic Dual-Backbone (TSP-Prune-Steiner vs ESMT-First) + Elastic Bend + Stride-3 Corridor Sweep.

City-agnostic, deterministic, 0 stored data, 0 internet:
1. Scale-invariant city targets:
   - target_near from scale-invariant share above mean box density (tot/3600) & urban density >= 1500/km^2.
   - conservative peak-bridge budget scaled to outer-leaf dispersion (2.4%..6.4%, far below real cut_off_share).
2. Dual-backbone competition (pick shorter effective backbone):
   (A) 2-opt/Or-opt Euclidean TSP tour (already 0-bridge!) -> add planarized detour+pop chords ->
       prune longest redundant/outer arcs within safe bridge_budget -> Fermat-Torricelli Steiner & Weiszfeld.
   (B) ESMT-first -> detour+pop chords -> selective peak-to-segment 2EC -> prune -> Steiner & Weiszfeld.
   Followed by population-elastic bending of long backbone edges into adjacent dense clusters.
3. Grid-aligned 3-row bidirectional horizontal corridors (~2.78 km swath per 1 km track, phase-aligned
   to avoid strip overlap!) + 2D-polished short-stop spurs, followed by pruning & binary-search tip retraction.
"""

from __future__ import annotations

import json
import math
import sys
import networkx as nx
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def point_to_segment_dist_sq(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        dx, dy = px - ax, py - ay
        return dx * dx + dy * dy, np.zeros_like(px)
    t = ((px - ax) * vx + (py - ay) * vy) / l2
    t = np.clip(t, 0.0, 1.0)
    dx = px - (ax + t * vx)
    dy = py - (ay + t * vy)
    return dx * dx + dy * dy, t


def project_point_to_seg(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return ax, ay, 0.0, math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    qx, qy = ax + t * vx, ay + t * vy
    return qx, qy, t, math.hypot(px - qx, py - qy)


def seg_intersection(ax, ay, bx, by, cx, cy, dx, dy, eps=0.01):
    rx, ry = bx - ax, by - ay
    sx, sy = dx - cx, dy - cy
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-10:
        return None
    qpx, qpy = cx - ax, cy - ay
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if eps < t < 1.0 - eps and eps < u < 1.0 - eps:
        return (ax + t * rx, ay + t * ry)
    return None


def planarize_crossings(G):
    for _pass in range(30):
        edges = list(G.edges())
        split_done = False
        for i in range(len(edges)):
            a, b = edges[i]
            if not G.has_edge(a, b):
                continue
            ax, ay = G.nodes[a]["xy"]
            bx, by = G.nodes[b]["xy"]
            for j in range(i + 1, len(edges)):
                c, d = edges[j]
                if a == c or a == d or b == c or b == d or not G.has_edge(c, d):
                    continue
                cx, cy = G.nodes[c]["xy"]
                dx, dy = G.nodes[d]["xy"]
                if max(ax, bx) < min(cx, dx) or max(cx, dx) < min(ax, bx):
                    continue
                if max(ay, by) < min(cy, dy) or max(cy, dy) < min(ay, by):
                    continue
                hit = seg_intersection(ax, ay, bx, by, cx, cy, dx, dy)
                if hit is None:
                    continue
                ix, iy = hit
                nid = None
                for u_cand in (a, b, c, d):
                    ux, uy = G.nodes[u_cand]["xy"]
                    if math.hypot(ux - ix, uy - iy) < 0.08:
                        nid = u_cand
                        break
                if nid is None:
                    nid = max(G.nodes()) + 1
                    G.add_node(nid, xy=(float(ix), float(iy)))
                ix, iy = G.nodes[nid]["xy"]
                G.remove_edge(a, b)
                G.remove_edge(c, d)
                for end in (a, b, c, d):
                    if end != nid:
                        ex, ey = G.nodes[end]["xy"]
                        G.add_edge(nid, end, km=math.hypot(ex - ix, ey - iy))
                split_done = True
                break
            if split_done:
                break
        if not split_done:
            break
    return G


def peak_bridge_km(G, n_peaks):
    bridges = list(nx.bridges(G))
    if not bridges:
        return 0.0
    H = G.copy()
    H.remove_edges_from(bridges)
    part = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
    T = nx.Graph()
    T.add_nodes_from(set(part.values()))
    held = {i: 0 for i in T}
    for p in range(n_peaks):
        held[part[p]] += 1
    for u, v in bridges:
        T.add_edge(part[u], part[v], km=G[u][v]["km"])
    low = 0.0
    for c in nx.connected_components(T):
        root = next(iter(c))
        total = sum(held[i] for i in c)
        if total <= 1:
            continue
        order = list(nx.dfs_postorder_nodes(T, root))
        par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root))
        below = {}
        for u in order:
            below[u] = below.get(u, 0) + held[u]
            if u in par:
                below[par[u]] = below.get(par[u], 0) + below[u]
                if 0 < below[u] < total:
                    low += T[u][par[u]]["km"]
    return low


def all_pairs_peak_dist(G, n_peaks):
    dist_mat = np.zeros((n_peaks, n_peaks), dtype=float)
    for i in range(n_peaks):
        d = nx.single_source_dijkstra_path_length(G, i, weight="km")
        for j in range(n_peaks):
            dist_mat[i, j] = d[j]
    return dist_mat


def total_km(G):
    return sum(d["km"] for _, _, d in G.edges(data=True))


def two_opt_tsp(D):
    n = D.shape[0]
    best_tour, best_len = None, float("inf")
    for s in range(min(n, 14)):
        vis = [False] * n
        tour = [s]
        vis[s] = True
        cur = s
        for _ in range(n - 1):
            nxt, bd = -1, float("inf")
            row = D[cur]
            for j in range(n):
                if not vis[j] and row[j] < bd:
                    bd, nxt = float(row[j]), j
            tour.append(nxt)
            vis[nxt] = True
            cur = nxt
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                a, b = tour[i], tour[i + 1]
                dab = D[a, b]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = tour[j], tour[(j + 1) % n]
                    if D[a, c] + D[b, d] + 1e-9 < dab + D[c, d]:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        improved = True
                        break
                if improved:
                    break
        improved = True
        while improved:
            improved = False
            for i in range(n):
                prev_i, u, next_i = tour[(i - 1) % n], tour[i], tour[(i + 1) % n]
                rem_gain = D[prev_i, u] + D[u, next_i] - D[prev_i, next_i]
                best_j, best_delta = -1, -1e-9
                for j in range(n):
                    if j == i or j == (i - 1) % n:
                        continue
                    c, d = tour[j], tour[(j + 1) % n]
                    delta = (D[c, u] + D[u, d] - D[c, d]) - rem_gain
                    if delta < best_delta:
                        best_delta, best_j = delta, j
                if best_j != -1:
                    val = tour.pop(i)
                    tour.insert(best_j + 1 if best_j < i else best_j, val)
                    improved = True
                    break
        tlen = sum(float(D[tour[i], tour[(i + 1) % n]]) for i in range(n))
        if tlen < best_len:
            best_len, best_tour = tlen, tour
    return best_tour


def apply_steiner_and_weiszfeld(G, n, D, iu, ju, target_detour, bridge_share_budget, check_detour=True):
    tried_triples = set()
    for _ in range(65):
        best_save, best_move = 0.16, None
        for p in list(G.nodes()):
            if G.degree(p) < 3:
                continue
            nbrs = list(G.neighbors(p))
            px0, py0 = G.nodes[p]["xy"]
            for i in range(len(nbrs)):
                a = nbrs[i]
                ax, ay = G.nodes[a]["xy"]
                va = np.array([ax - px0, ay - py0])
                la = float(np.hypot(va[0], va[1]))
                if la < 0.9:
                    continue
                for j in range(i + 1, len(nbrs)):
                    b = nbrs[j]
                    key = (p, min(a, b), max(a, b))
                    if key in tried_triples:
                        continue
                    bx, by = G.nodes[b]["xy"]
                    vb = np.array([bx - px0, by - py0])
                    lb = float(np.hypot(vb[0], vb[1]))
                    if lb < 0.9 or float(np.dot(va, vb) / (la * lb)) <= -0.35:
                        continue
                    pts = np.array([[px0, py0], [ax, ay], [bx, by]], dtype=float)
                    s = pts.mean(axis=0)
                    for _w in range(20):
                        diffs = pts - s
                        ds = np.hypot(diffs[:, 0], diffs[:, 1])
                        if np.any(ds < 1e-4):
                            break
                        w = 1.0 / ds
                        s = (pts * w[:, None]).sum(axis=0) / w.sum()
                    d0, d1, d2 = (float(np.hypot(*(pts[k] - s))) for k in range(3))
                    save = (la + lb) - (d0 + d1 + d2)
                    if save > best_save and min(d0, d1, d2) > 0.18 and abs(s[0]) <= 30.0 and abs(s[1]) <= 30.0:
                        best_save, best_move = save, (p, a, b, (float(s[0]), float(s[1])), key)
        if best_move is None:
            break
        p, a, b, sxy, key = best_move
        tried_triples.add(key)
        old_pa, old_pb = G[p][a]["km"], G[p][b]["km"]
        sid = max(G.nodes()) + 1
        G.remove_edge(p, a)
        G.remove_edge(p, b)
        G.add_node(sid, xy=sxy)
        G.add_edge(p, sid, km=math.hypot(G.nodes[p]["xy"][0] - sxy[0], G.nodes[p]["xy"][1] - sxy[1]))
        G.add_edge(a, sid, km=math.hypot(G.nodes[a]["xy"][0] - sxy[0], G.nodes[a]["xy"][1] - sxy[1]))
        G.add_edge(b, sid, km=math.hypot(G.nodes[b]["xy"][0] - sxy[0], G.nodes[b]["xy"][1] - sxy[1]))
        bad = False
        if bridge_share_budget is not None and peak_bridge_km(G, n) > bridge_share_budget * total_km(G) + 1e-6:
            bad = True
        elif check_detour:
            dm = all_pairs_peak_dist(G, n)
            if float((dm[iu, ju] / D[iu, ju]).mean()) > target_detour + 0.004:
                bad = True
        if bad:
            G.remove_node(sid)
            G.add_edge(p, a, km=old_pa)
            G.add_edge(p, b, km=old_pb)

    for _ in range(3):
        for u in list(G.nodes()):
            if u < n or G.degree(u) < 3:
                continue
            nbrs = list(G.neighbors(u))
            pts = np.array([G.nodes[v]["xy"] for v in nbrs], dtype=float)
            s = np.array(G.nodes[u]["xy"], dtype=float)
            old_xy = tuple(s)
            old_len = sum(G[u][v]["km"] for v in nbrs)
            for _w in range(15):
                diffs = pts - s
                ds = np.hypot(diffs[:, 0], diffs[:, 1])
                if np.any(ds < 1e-4):
                    break
                w = 1.0 / ds
                s = (pts * w[:, None]).sum(axis=0) / w.sum()
            new_len = float(np.hypot(*(pts - s).T).sum())
            if new_len + 0.03 < old_len and abs(s[0]) <= 30.0 and abs(s[1]) <= 30.0:
                G.nodes[u]["xy"] = (float(s[0]), float(s[1]))
                for v in nbrs:
                    vx, vy = G.nodes[v]["xy"]
                    G[u][v]["km"] = math.hypot(vx - s[0], vy - s[1])
                if check_detour:
                    dm = all_pairs_peak_dist(G, n)
                    if float((dm[iu, ju] / D[iu, ju]).mean()) > target_detour + 0.004:
                        G.nodes[u]["xy"] = old_xy
                        for v in nbrs:
                            vx, vy = G.nodes[v]["xy"]
                            G[u][v]["km"] = math.hypot(vx - old_xy[0], vy - old_xy[1])
    return G


def compute_covered(G, px, py):
    covered = np.zeros(len(px), dtype=bool)
    for u, v in G.edges():
        ax, ay = G.nodes[u]["xy"]
        bx, by = G.nodes[v]["xy"]
        d2, _ = point_to_segment_dist_sq(px, py, ax, ay, bx, by)
        covered |= (d2 <= 0.992 * 0.992)
    return covered


def adaptive_targets(peaks_xy, people):
    X = np.asarray(people, dtype=float)
    P = np.asarray(peaks_xy, dtype=float)
    pop = X[:, 2]
    tot = float(pop.sum())
    mean_p = tot / 3600.0
    s_mean = float(pop[pop >= mean_p].sum() / tot)
    s_1500 = float(pop[pop >= 1500.0].sum() / tot)

    target_near = max(0.915 * s_mean, 0.795 * s_1500)
    target_near = float(min(0.755, max(0.59, target_near)))

    D = cdist(P, P)
    mst = minimum_spanning_tree(D).tocoo()
    T = nx.Graph()
    for i in range(len(P)):
        T.add_node(i)
    for a, b, w in zip(mst.row, mst.col, mst.data):
        T.add_edge(int(a), int(b), km=float(w))
    leaf_lens = sorted([T[u][next(T.neighbors(u))]["km"] for u in T if T.degree(u) == 1], reverse=True)
    top4 = sum(leaf_lens[:4])
    # Smooth, conservative budget: 2.4% on compact metros (top4 <= 25 km), up to 6.8% on suburban metros (top4 >= 42 km)
    frac = max(0.0, min(1.0, (top4 - 25.0) / 17.0))
    bridge_share_budget = 0.024 + 0.044 * frac
    target_detour = 1.385
    return target_near, target_detour, bridge_share_budget


def add_detour_chords(G, n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=True):
    planarize_crossings(G)
    for _ in range(90):
        dist_mat = all_pairs_peak_dist(G, n)
        ratios = dist_mat[iu, ju] / D[iu, ju]
        cur_det = float(ratios.mean())
        if cur_det <= target_detour:
            break
        cur_bkm = peak_bridge_km(G, n) if use_bridge_bonus else 0.0
        covered = compute_covered(G, px, py)
        uncov = np.flatnonzero(~covered)

        cand_set = set(np.argsort(-ratios)[:140].tolist())
        cand_set.update(np.argsort(D[iu, ju])[:60].tolist())
        scored = []
        for idx in cand_set:
            u, v = int(iu[idx]), int(ju[idx])
            if G.has_edge(u, v):
                continue
            w = float(D[u, v])
            alt1 = dist_mat[:, u:u+1] + w + dist_mat[v:v+1, :]
            alt2 = dist_mat[:, v:v+1] + w + dist_mat[u:u+1, :]
            new_d = np.minimum(dist_mat, np.minimum(alt1, alt2))
            saved = float(((dist_mat[iu, ju] - new_d[iu, ju]) / D[iu, ju]).sum())
            scored.append((saved / max(w, 0.25), u, v, w))
        scored.sort(reverse=True)
        if not scored:
            break

        best_sc, best_G = -1.0, None
        for _, u, v, w in scored[:12]:
            G2 = G.copy()
            G2.add_edge(u, v, km=w)
            planarize_crossings(G2)
            dm2 = all_pairs_peak_dist(G2, n)
            new_det = float((dm2[iu, ju] / D[iu, ju]).mean())
            det_drop = cur_det - new_det
            if det_drop <= 1e-6:
                continue
            # Overshoot cap: never pay for a 25 km chord when a 4 km chord already reaches target_detour!
            eff_drop = min(det_drop, cur_det - target_detour)
            b_bonus = 0.0
            if use_bridge_bonus and cur_bkm > 0.0:
                b_closed = max(0.0, cur_bkm - peak_bridge_km(G2, n))
                b_bonus = min(0.35 * w, 0.30 * b_closed)
            ax, ay = G.nodes[u]["xy"]
            bx, by = G.nodes[v]["xy"]
            pop_bonus = 0.0
            if len(uncov) > 0:
                d2, _ = point_to_segment_dist_sq(px[uncov], py[uncov], ax, ay, bx, by)
                gshare = float(pop[uncov[d2 <= 0.992 * 0.992]].sum() / total_pop)
                pop_bonus = min(0.42 * w, gshare * 240.0)
            eff_w = max(0.25, w - pop_bonus - b_bonus)
            sc = eff_drop / eff_w
            if sc > best_sc:
                best_sc, best_G = sc, G2
        if best_G is None:
            break
        G = best_G
    return G


def collapse_sharp_ears(G, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop):
    """Collapse sharp degree-2 peripheral 'ears' (a -- p -- b) into a direct chord (a -- m -- b)
    plus a single perpendicular spur (m -- p) whenever it saves substantial track AND stays strictly
    within bridge_share_budget and target_detour!"""
    tried = set()
    for _ in range(30):
        cur_bkm = peak_bridge_km(G, n)
        cur_tkm = total_km(G)
        if cur_bkm >= bridge_share_budget * cur_tkm - 0.3:
            break
        best_sc, best_mv = 0.0, None
        for p in range(n):
            if p in tried or G.degree(p) != 2:
                continue
            a, b = list(G.neighbors(p))
            if a == b or G.has_edge(a, b):
                continue
            px0, py0 = G.nodes[p]["xy"]
            ax, ay = G.nodes[a]["xy"]
            bx, by = G.nodes[b]["xy"]
            old_len = G[p][a]["km"] + G[p][b]["km"]
            qx, qy, t, h = project_point_to_seg(px0, py0, ax, ay, bx, by)
            dab = math.hypot(bx - ax, by - ay)
            new_len = dab + h
            save = old_len - new_len
            if save < 0.6 or h < 0.2:
                continue
            rem = 1.0 + 0.55 * max(0.0, (peak_r[p] - 12.0) / 16.0) + 0.45 * max(0.0, 1.0 - peak_local_pop[p] / med_peak_pop)
            if cur_bkm + h > bridge_share_budget * (cur_tkm - save) + 1e-6:
                continue
            sc = save * rem / max(0.5, h)
            if sc > best_sc:
                best_sc = sc
                best_mv = (p, a, b, qx, qy, t, h, dab, old_len)
        if best_mv is None:
            break
        p, a, b, qx, qy, t, h, dab, old_len = best_mv
        tried.add(p)
        G2 = G.copy()
        G2.remove_edge(p, a)
        G2.remove_edge(p, b)
        if t <= 0.04:
            G2.add_edge(a, b, km=dab)
            G2.add_edge(p, a, km=math.hypot(G.nodes[p]["xy"][0] - G.nodes[a]["xy"][0], G.nodes[p]["xy"][1] - G.nodes[a]["xy"][1]))
        elif t >= 0.96:
            G2.add_edge(a, b, km=dab)
            G2.add_edge(p, b, km=math.hypot(G.nodes[p]["xy"][0] - G.nodes[b]["xy"][0], G.nodes[p]["xy"][1] - G.nodes[b]["xy"][1]))
        else:
            mid = max(G2.nodes()) + 1
            G2.add_node(mid, xy=(float(qx), float(qy)))
            ax, ay = G.nodes[a]["xy"]
            bx, by = G.nodes[b]["xy"]
            G2.add_edge(a, mid, km=math.hypot(ax - qx, ay - qy))
            G2.add_edge(mid, b, km=math.hypot(bx - qx, by - qy))
            G2.add_edge(mid, p, km=h)
        planarize_crossings(G2)
        if not nx.is_connected(G2):
            continue
        if peak_bridge_km(G2, n) > bridge_share_budget * total_km(G2) + 1e-6:
            continue
        dm = all_pairs_peak_dist(G2, n)
        if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour + 0.004:
            G = G2
    return G


def prune_backbone(G, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop):
    """Prune longest redundant edges (and outer remote arcs within bridge_share_budget)."""
    improved = True
    while improved:
        improved = False
        # Score edges for removal: prefer longer edges and edges touching remote low-density peaks
        cand_edges = []
        for u, v, d in G.edges(data=True):
            rem = 1.0
            for end in (u, v):
                if end < n:
                    r_bonus = max(0.0, (peak_r[end] - 14.0) / 16.0)
                    p_bonus = max(0.0, 1.0 - peak_local_pop[end] / med_peak_pop)
                    rem = max(rem, 1.0 + 0.35 * r_bonus + 0.25 * p_bonus)
            cand_edges.append((d["km"] * rem, d["km"], u, v))
        cand_edges.sort(reverse=True)
        for _, km, u, v in cand_edges:
            G.remove_edge(u, v)
            if not nx.is_connected(G):
                G.add_edge(u, v, km=km)
                continue
            new_tkm = total_km(G)
            if peak_bridge_km(G, n) > bridge_share_budget * new_tkm + 1e-6:
                G.add_edge(u, v, km=km)
                continue
            dm = all_pairs_peak_dist(G, n)
            if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour:
                changed = True
                while changed:
                    changed = False
                    for x in list(G.nodes()):
                        if x >= n and G.degree(x) <= 1:
                            G.remove_node(x)
                            changed = True
                improved = True
                break
            G.add_edge(u, v, km=km)
    return G


def build_best_backbone(peaks_xy, people, target_near, target_detour, bridge_share_budget):
    P = np.asarray(peaks_xy, dtype=float)
    X = np.asarray(people, dtype=float)
    px, py, pop = X[:, 0], X[:, 1], X[:, 2]
    total_pop = float(pop.sum())
    n = len(P)
    D = cdist(P, P)
    iu, ju = np.triu_indices(n, 1)

    kt_people = cKDTree(X[:, :2])
    peak_local_pop = np.array([float(pop[kt_people.query_ball_point(P[i], 2.0)].sum()) for i in range(n)])
    med_peak_pop = max(1.0, float(np.median(peak_local_pop)))
    peak_r = np.hypot(P[:, 0], P[:, 1])

    # === CANDIDATE A: TSP (0-bridge cycle) -> detour+pop chords -> prune within bridge_budget -> Steiner ===
    tour = two_opt_tsp(D)
    G_tsp = nx.Graph()
    for i in range(n):
        G_tsp.add_node(i, xy=(float(P[i, 0]), float(P[i, 1])))
    for i in range(n):
        u, v = tour[i], tour[(i + 1) % n]
        G_tsp.add_edge(u, v, km=float(D[u, v]))
    G_tsp = add_detour_chords(G_tsp, n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=False)
    G_tsp = prune_backbone(G_tsp, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop)
    G_tsp = collapse_sharp_ears(G_tsp, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop)
    G_tsp = apply_steiner_and_weiszfeld(G_tsp, n, D, iu, ju, target_detour, bridge_share_budget, check_detour=True)
    # Second prune + ear collapse pass after Steiner compression may unlock more removals!
    G_tsp = prune_backbone(G_tsp, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop)
    G_tsp = collapse_sharp_ears(G_tsp, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop)

    # === CANDIDATE B: ESMT-first -> detour+pop chords -> selective 2EC -> prune -> Steiner ===
    mst = minimum_spanning_tree(D).tocoo()
    G_mst = nx.Graph()
    for i in range(n):
        G_mst.add_node(i, xy=(float(P[i, 0]), float(P[i, 1])))
    for a, b in zip(mst.row, mst.col):
        G_mst.add_edge(int(a), int(b), km=float(D[int(a), int(b)]))
    G_mst = apply_steiner_and_weiszfeld(G_mst, n, D, iu, ju, target_detour, None, check_detour=False)
    G_mst = add_detour_chords(G_mst, n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=True)

    # Selective 2EC closure down to bridge_share_budget
    for _ in range(80):
        cur_bkm = peak_bridge_km(G_mst, n)
        if cur_bkm <= bridge_share_budget * total_km(G_mst) + 1e-6:
            break
        bridges = list(nx.bridges(G_mst))
        if not bridges:
            break
        H = G_mst.copy()
        H.remove_edges_from(bridges)
        comps = list(nx.connected_components(H))
        comp_id = {u: idx for idx, c in enumerate(comps) for u in c}
        peak_comps = {comp_id[i] for i in range(n)}
        if len(peak_comps) <= 1:
            break
        T = nx.Graph()
        for idx in range(len(comps)):
            T.add_node(idx)
        for u, v in bridges:
            T.add_edge(comp_id[u], comp_id[v], km=G_mst[u][v]["km"])
        pruned_T = T.copy()
        changed = True
        while changed:
            changed = False
            for c in list(pruned_T.nodes()):
                if pruned_T.degree(c) == 1 and c not in peak_comps:
                    pruned_T.remove_node(c)
                    changed = True
        leaves = [c for c in pruned_T.nodes() if pruned_T.degree(c) == 1]
        leaf_set = set(leaves)
        all_edges = list(G_mst.edges())
        best_move, best_score = None, float("inf")
        for ci in leaves:
            peaks_in_ci = [u for u in comps[ci] if u < n]
            if not peaks_in_ci:
                continue
            max_lpop = max(peak_local_pop[p] for p in peaks_in_ci) / med_peak_pop
            min_r = min(peak_r[p] for p in peaks_in_ci)
            remoteness = 1.0 + 0.55 * max(0.0, (min_r - 14.0) / 16.0) + 0.45 * max(0.0, 1.0 - max_lpop)
            t_dist = nx.single_source_shortest_path_length(pruned_T, ci)
            t_bkm = nx.single_source_dijkstra_path_length(pruned_T, ci, weight="km")
            for u in comps[ci]:
                ux, uy = G_mst.nodes[u]["xy"]
                for cj, plen in t_dist.items():
                    if cj == ci or plen < 1:
                        continue
                    b_gain = max(0.5, float(t_bkm.get(cj, 1.0)))
                    bonus = 0.78 if (cj in leaf_set and plen >= 2) else 1.0
                    for v in comps[cj]:
                        if G_mst.has_edge(u, v):
                            continue
                        vx, vy = G_mst.nodes[v]["xy"]
                        d = math.hypot(ux - vx, uy - vy)
                        sc = bonus * remoteness * d / b_gain
                        if sc < best_score:
                            best_score, best_move = sc, ("node", u, v, d)
                for a, b in all_edges:
                    if a == u or b == u:
                        continue
                    ca, cb = comp_id[a], comp_id[b]
                    if ca == ci and cb == ci:
                        continue
                    pa, pb = t_dist.get(ca, 0), t_dist.get(cb, 0)
                    if max(pa, pb) < 1 or ((ca == ci or cb == ci) and max(pa, pb) == 1):
                        continue
                    ax, ay = G_mst.nodes[a]["xy"]
                    bx, by = G_mst.nodes[b]["xy"]
                    qx, qy, t, d = project_point_to_seg(ux, uy, ax, ay, bx, by)
                    if t <= 0.04 or t >= 0.96 or d < 0.05:
                        continue
                    b_gain = max(0.5, float(max(t_bkm.get(ca, 0.0), t_bkm.get(cb, 0.0))))
                    sc = 0.88 * remoteness * d / b_gain
                    if sc < best_score:
                        best_score, best_move = sc, ("edge", u, a, b, qx, qy, d)
        if best_move is None:
            break
        if best_move[0] == "node":
            _, u, v, d = best_move
            G_mst.add_edge(u, v, km=d)
        else:
            _, u, a, b, qx, qy, d = best_move
            nid = max(G_mst.nodes()) + 1
            G_mst.add_node(nid, xy=(float(qx), float(qy)))
            ax, ay = G_mst.nodes[a]["xy"]
            bx, by = G_mst.nodes[b]["xy"]
            G_mst.remove_edge(a, b)
            G_mst.add_edge(a, nid, km=math.hypot(ax - qx, ay - qy))
            G_mst.add_edge(nid, b, km=math.hypot(bx - qx, by - qy))
            G_mst.add_edge(u, nid, km=d)
        planarize_crossings(G_mst)

    G_mst = prune_backbone(G_mst, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop)
    G_mst = apply_steiner_and_weiszfeld(G_mst, n, D, iu, ju, target_detour, bridge_share_budget, check_detour=True)

    # Pick whichever backbone has lower effective cost (km minus saved spur estimate)
    def eff_cost(G):
        cov = compute_covered(G, px, py)
        near = float(pop[cov].sum() / total_pop)
        return total_km(G) - min(target_near, near) * 190.0

    G = G_tsp if eff_cost(G_tsp) <= eff_cost(G_mst) else G_mst

    # Population-elastic bending of long backbone edges
    covered = compute_covered(G, px, py)
    cur_near = float(pop[covered].sum() / total_pop)
    if cur_near < target_near:
        min_share_per_km = 0.0038
        for _round in range(2):
            edges = sorted([(d["km"], u, v) for u, v, d in G.edges(data=True) if d["km"] >= 2.2], reverse=True)
            for old_km, u, v in edges:
                if cur_near >= target_near or not G.has_edge(u, v):
                    continue
                ax, ay = G.nodes[u]["xy"]
                bx, by = G.nodes[v]["xy"]
                uncov = np.flatnonzero(~covered)
                if len(uncov) == 0:
                    break
                xmin, xmax = min(ax, bx) - 2.6, max(ax, bx) + 2.6
                ymin, ymax = min(ay, by) - 2.6, max(ay, by) + 2.6
                sub = uncov[
                    (px[uncov] >= xmin) & (px[uncov] <= xmax) &
                    (py[uncov] >= ymin) & (py[uncov] <= ymax)
                ]
                if len(sub) < 3:
                    continue
                d2, ts = point_to_segment_dist_sq(px[sub], py[sub], ax, ay, bx, by)
                band = (d2 > 0.99 * 0.99) & (d2 <= 2.8 * 2.8) & (ts >= 0.12) & (ts <= 0.88)
                cand = sub[band]
                if len(cand) < 2:
                    continue
                order = np.argsort(-pop[cand])[:8]
                spx, spy, spop = px[sub], py[sub], pop[sub]
                best_ratio, best_pt, best_hits = min_share_per_km, None, None
                for ci in order:
                    cx, cy = float(px[cand[ci]]), float(py[cand[ci]])
                    qx, qy, _, dist_seg = project_point_to_seg(cx, cy, ax, ay, bx, by)
                    if dist_seg < 0.8:
                        continue
                    for frac in (1.0, max(0.35, (dist_seg - 0.82) / dist_seg)):
                        mx = qx + (cx - qx) * frac
                        my = qy + (cy - qy) * frac
                        if abs(mx) > 30.0 or abs(my) > 30.0:
                            continue
                        new_km = math.hypot(mx - ax, my - ay) + math.hypot(bx - mx, by - my)
                        delta = new_km - old_km
                        if delta < 0.04 or delta > 1.8:
                            continue
                        d2a, _ = point_to_segment_dist_sq(spx, spy, ax, ay, mx, my)
                        d2b, _ = point_to_segment_dist_sq(spx, spy, mx, my, bx, by)
                        hits = (d2a <= 0.992 * 0.992) | (d2b <= 0.992 * 0.992)
                        if not np.any(hits):
                            continue
                        ratio = float(spop[hits].sum() / total_pop) / delta
                        if ratio > best_ratio:
                            best_ratio, best_pt, best_hits = ratio, (mx, my), sub[hits]
                if best_pt is None:
                    continue
                mx, my = best_pt
                mid = max(G.nodes()) + 1
                G.remove_edge(u, v)
                G.add_node(mid, xy=(float(mx), float(my)))
                G.add_edge(u, mid, km=math.hypot(mx - ax, my - ay))
                G.add_edge(mid, v, km=math.hypot(bx - mx, by - my))
                dm = all_pairs_peak_dist(G, n)
                if float((dm[iu, ju] / D[iu, ju]).mean()) > target_detour + 0.004:
                    G.remove_node(mid)
                    G.add_edge(u, v, km=old_km)
                else:
                    covered[best_hits] = True
                    cur_near = float(pop[covered].sum() / total_pop)
    return G


def cover_with_corridors_and_spurs(G, n_peaks, people, target_near):
    X = np.asarray(people, dtype=float)
    px, py, pop = X[:, 0], X[:, 1], X[:, 2]
    total_pop = float(pop.sum())

    ordered = sorted(G.nodes())
    nodes = [list(G.nodes[i]["xy"]) for i in ordered]
    id_map = {old: idx for idx, old in enumerate(ordered)}
    edges = [(id_map[u], id_map[v]) for u, v in G.edges()]
    n_bb_edges = len(edges)
    bb_node_count = len(nodes)

    covered = np.zeros(len(X), dtype=bool)
    for u, v in edges:
        a, b = nodes[u], nodes[v]
        d2, _ = point_to_segment_dist_sq(px, py, a[0], a[1], b[0], b[1])
        covered |= (d2 <= 0.992 * 0.992)
    cur_near = float(pop[covered].sum() / total_pop)

    # Detect WorldPop horizontal grid rows y_rows (spacing ~0.927 km)
    y_sorted = np.sort(py)
    y_rows = []
    if len(y_sorted) > 0:
        cur_sum, cur_cnt, cur_ref = y_sorted[0], 1, y_sorted[0]
        for yv in y_sorted[1:]:
            if yv - cur_ref < 0.25:
                cur_sum += yv
                cur_cnt += 1
            else:
                y_rows.append(cur_sum / cur_cnt)
                cur_sum, cur_cnt, cur_ref = yv, 1, yv
        y_rows.append(cur_sum / cur_cnt)
    y_rows = np.asarray(y_rows, dtype=float)
    row_cell_idx = [np.flatnonzero(np.abs(py - yr) <= 0.99) for yr in y_rows]
    used_rows = set()

    def build_edge_anchors():
        pts, edge_idx, ts = [], [], []
        for ei, (u, v) in enumerate(edges):
            ax, ay = nodes[u]
            bx, by = nodes[v]
            L = math.hypot(bx - ax, by - ay)
            m = max(2, int(math.ceil(L / 0.35)) + 1)
            for k in range(m):
                t = k / (m - 1)
                pts.append([ax + (bx - ax) * t, ay + (by - ay) * t])
                edge_idx.append(ei)
                ts.append(t)
        return np.asarray(pts, dtype=float), np.asarray(edge_idx, dtype=int), np.asarray(ts, dtype=float)

    anchors, anchor_ei, anchor_t = build_edge_anchors()
    tree = cKDTree(anchors)
    offsets_2d = ((0.0, 0.0), (0.35, 0.0), (-0.35, 0.0), (0.0, 0.35), (0.0, -0.35),
                  (0.28, 0.28), (-0.28, 0.28), (0.28, -0.28), (-0.28, -0.28))

    for _step in range(900):
        if cur_near >= target_near:
            break
        uncov = np.flatnonzero(~covered)
        if len(uncov) == 0:
            break
        ux_all = px[uncov]
        uy_all = py[uncov]
        up_all = pop[uncov]

        best_ratio, best_move, best_ri = -1.0, None, None

        # === MOVE FAMILY A: Stride-3 Aligned 3-Row Horizontal Corridors (unidirectional + bidirectional T) ===
        row_pops = []
        for ri, cidx in enumerate(row_cell_idx):
            if len(cidx) == 0:
                continue
            u_in = cidx[~covered[cidx]]
            if len(u_in) >= 3:
                # Slight bonus (1.06x) when stride-3 aligned with an already-used corridor row (zero strip overlap!)
                align = 1.06 if any(abs(ri - ur) % 3 == 0 and ri != ur for ur in used_rows) else 1.0
                row_pops.append((float(pop[u_in].sum()) * align, ri, u_in, align))
        row_pops.sort(reverse=True)

        corridor_shortlist = []
        for _, ri, u_in, align in row_pops[:16]:
            yr = float(y_rows[ri])
            if abs(yr) > 30.0:
                continue
            order = np.argsort(px[u_in])
            u_in = u_in[order]
            uxs = px[u_in]
            upops = pop[u_in]
            csum = np.concatenate(([0.0], np.cumsum(upops)))

            pts_on_row = np.column_stack([uxs, np.full(len(uxs), yr)])
            dists_r, a_idx_r = tree.query(pts_on_row)
            seed_pos = set(np.argsort(dists_r)[:3].tolist())
            seed_pos.update(np.argsort(-upops)[:3].tolist())

            for sp in seed_pos:
                ai = int(a_idx_r[sp])
                ax, ay = float(anchors[ai, 0]), float(anchors[ai, 1])
                sx = float(uxs[sp])
                # Sweep right
                x0_r = max(min(ax, sx), sx - 0.88)
                l1_r = math.hypot(x0_r - ax, yr - ay)
                right_i = np.flatnonzero(uxs >= x0_r)
                if len(right_i) >= 2:
                    i0 = int(np.searchsorted(uxs, x0_r - 0.90, side="left"))
                    step_k = max(1, len(right_i) // 8)
                    sample_i = list(right_i[::step_k])
                    if right_i[-1] not in sample_i:
                        sample_i.append(right_i[-1])
                    for k_far in sample_i:
                        x1 = max(x0_r, float(uxs[k_far]) - 0.85)
                        if x1 - x0_r < 0.35 or abs(x0_r) > 30.0 or abs(x1) > 30.0:
                            continue
                        i1 = int(np.searchsorted(uxs, x1 + 0.90, side="right"))
                        est_pop = float(csum[i1] - csum[i0])
                        tot_l = l1_r + (x1 - x0_r)
                        corridor_shortlist.append((est_pop * align / tot_l, ai, ax, ay, x0_r, x1, x0_r, yr, l1_r, ri, align))
                # Sweep left
                x0_l = min(max(ax, sx), sx + 0.88)
                l1_l = math.hypot(x0_l - ax, yr - ay)
                left_i = np.flatnonzero(uxs <= x0_l)
                if len(left_i) >= 2:
                    i1_base = int(np.searchsorted(uxs, x0_l + 0.90, side="right"))
                    step_k = max(1, len(left_i) // 8)
                    sample_i = list(left_i[::-step_k])
                    if left_i[0] not in sample_i:
                        sample_i.append(left_i[0])
                    for k_far in sample_i:
                        x1 = min(x0_l, float(uxs[k_far]) + 0.85)
                        if x0_l - x1 < 0.35 or abs(x0_l) > 30.0 or abs(x1) > 30.0:
                            continue
                        i0 = int(np.searchsorted(uxs, x1 - 0.90, side="left"))
                        est_pop = float(csum[i1_base] - csum[i0])
                        tot_l = l1_l + (x0_l - x1)
                        corridor_shortlist.append((est_pop * align / tot_l, ai, ax, ay, x0_l, x1, x0_l, yr, l1_l, ri, align))
                # Bidirectional T-corridor from x0 = clamp(ax, uxs[0], uxs[-1])!
                if len(uxs) >= 4:
                    x0_t = float(min(max(ax, uxs[0]), uxs[-1]))
                    l1_t = math.hypot(x0_t - ax, yr - ay)
                    xl = min(x0_t, float(uxs[0]) + 0.85)
                    xr = max(x0_t, float(uxs[-1]) - 0.85)
                    if (x0_t - xl) >= 0.45 and (xr - x0_t) >= 0.45 and abs(xl) <= 30.0 and abs(xr) <= 30.0:
                        est_pop = float(csum[-1])
                        tot_l = l1_t + (xr - xl)
                        corridor_shortlist.append((est_pop * align / tot_l, ai, ax, ay, x0_t, xr, xl, yr, l1_t, ri, align))

        corridor_shortlist.sort(reverse=True)
        for _, ai, ax, ay, x0, x1, x2, yr, l1, ri, align in corridor_shortlist[:16]:
            # x2 == x0 means single wing (x0 -> x1); x2 != x0 means bidirectional T (x2 <- x0 -> x1)
            is_bidir = (x2 != x0)
            tot_l = l1 + (abs(x1 - x2) if is_bidir else abs(x1 - x0))
            xmin, xmax = min(ax, x0, x1, x2) - 1.0, max(ax, x0, x1, x2) + 1.0
            ymin, ymax = min(ay, yr) - 1.0, max(ay, yr) + 1.0
            m_box = (ux_all >= xmin) & (ux_all <= xmax) & (uy_all >= ymin) & (uy_all <= ymax)
            if not np.any(m_box):
                continue
            sub = uncov[m_box]
            spx, spy, spop = ux_all[m_box], uy_all[m_box], up_all[m_box]
            d2a, _ = point_to_segment_dist_sq(spx, spy, ax, ay, x0, yr)
            if is_bidir:
                d2b, _ = point_to_segment_dist_sq(spx, spy, x2, yr, x1, yr)
            else:
                d2b, _ = point_to_segment_dist_sq(spx, spy, x0, yr, x1, yr)
            hit = (d2a <= 0.992 * 0.992) | (d2b <= 0.992 * 0.992)
            if not np.any(hit):
                continue
            ratio = (float(spop[hit].sum()) * align) / tot_l
            if ratio > best_ratio:
                best_ratio = ratio
                best_ri = ri
                if is_bidir:
                    best_move = ("bidir", ai, (x0, yr), (x2, yr), (x1, yr), sub[hit])
                else:
                    pts_chain = [(x0, yr), (x1, yr)] if l1 > 0.12 else [(x1, yr)]
                    best_move = ("chain", ai, pts_chain, sub[hit])

        # === MOVE FAMILY B: 2D-Polished Short-Stop Spurs ===
        dists, a_idx = tree.query(X[uncov, :2])
        eff_d = np.maximum(0.08, dists - 0.96)
        quick = up_all / eff_d
        cand_local = set(np.argsort(-quick)[:55].tolist())
        cand_local.update(np.argsort(-up_all)[:25].tolist())
        cand_local.update(np.argsort(eff_d)[:25].tolist())

        spur_top = []
        for ci in cand_local:
            c_idx = int(uncov[ci])
            ai = int(a_idx[ci])
            ax, ay = float(anchors[ai, 0]), float(anchors[ai, 1])
            cx, cy = float(px[c_idx]), float(py[c_idx])
            d_full = float(dists[ci])
            if d_full <= 0.99:
                continue
            ux_dir, uy_dir = (cx - ax) / d_full, (cy - ay) / d_full
            xmin, xmax = min(ax, cx) - 1.35, max(ax, cx) + 1.35
            ymin, ymax = min(ay, cy) - 1.35, max(ay, cy) + 1.35
            m_box = (ux_all >= xmin) & (ux_all <= xmax) & (uy_all >= ymin) & (uy_all <= ymax)
            if not np.any(m_box):
                continue
            sub = uncov[m_box]
            sub_px, sub_py, sub_pop = ux_all[m_box], uy_all[m_box], up_all[m_box]
            best_c_ratio, best_c_xy = -1.0, None
            for slen in (max(0.05, d_full - 0.95), max(0.05, d_full - 0.45), d_full):
                ex, ey = ax + ux_dir * slen, ay + uy_dir * slen
                if abs(ex) > 30.0 or abs(ey) > 30.0:
                    continue
                d2, _ = point_to_segment_dist_sq(sub_px, sub_py, ax, ay, ex, ey)
                hit_mask = d2 <= 0.992 * 0.992
                if not np.any(hit_mask):
                    continue
                ratio = float(sub_pop[hit_mask].sum()) / slen
                if ratio > best_c_ratio:
                    best_c_ratio, best_c_xy = ratio, (ex, ey)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_ri = None
                    best_move = ("chain", ai, [(ex, ey)], sub[hit_mask])
            if best_c_xy is not None:
                spur_top.append((best_c_ratio, ai, ax, ay, best_c_xy[0], best_c_xy[1], sub, sub_px, sub_py, sub_pop))

        spur_top.sort(key=lambda x: x[0], reverse=True)
        for _, ai, ax, ay, bx0, by0, sub, sub_px, sub_py, sub_pop in spur_top[:6]:
            for ox, oy in offsets_2d[1:]:
                ex, ey = bx0 + ox, by0 + oy
                if abs(ex) > 30.0 or abs(ey) > 30.0:
                    continue
                L = math.hypot(ex - ax, ey - ay)
                if L < 0.04:
                    continue
                d2, _ = point_to_segment_dist_sq(sub_px, sub_py, ax, ay, ex, ey)
                hit_mask = d2 <= 0.992 * 0.992
                if not np.any(hit_mask):
                    continue
                ratio = float(sub_pop[hit_mask].sum()) / L
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_ri = None
                    best_move = ("chain", ai, [(ex, ey)], sub[hit_mask])

        if best_move is None:
            break
        if best_ri is not None:
            used_rows.add(best_ri)

        kind = best_move[0]
        ai = best_move[1]
        hit_idx = best_move[-1]
        ei = int(anchor_ei[ai])
        t = float(anchor_t[ai])
        u, v = edges[ei]
        split_happened = False
        if t <= 0.02:
            attach = u
        elif t >= 0.98:
            attach = v
        else:
            attach = len(nodes)
            nodes.append([float(anchors[ai, 0]), float(anchors[ai, 1])])
            edges[ei] = (u, attach)
            edges.append((attach, v))
            split_happened = True

        new_edge_ids = []
        if kind == "chain":
            prev_node = attach
            for (ex, ey) in best_move[2]:
                px0, py0 = nodes[prev_node]
                if math.hypot(ex - px0, ey - py0) < 0.03:
                    continue
                nxt = len(nodes)
                nodes.append([float(ex), float(ey)])
                edges.append((prev_node, nxt))
                new_edge_ids.append(len(edges) - 1)
                prev_node = nxt
        else:
            # bidir: attach -> mid -> left AND mid -> right
            _, _, p_mid, p_left, p_right, _ = best_move
            ax0, ay0 = nodes[attach]
            if math.hypot(p_mid[0] - ax0, p_mid[1] - ay0) < 0.05:
                mid_node = attach
            else:
                mid_node = len(nodes)
                nodes.append([float(p_mid[0]), float(p_mid[1])])
                edges.append((attach, mid_node))
                new_edge_ids.append(len(edges) - 1)
            for pt in (p_left, p_right):
                ln = len(nodes)
                nodes.append([float(pt[0]), float(pt[1])])
                edges.append((mid_node, ln))
                new_edge_ids.append(len(edges) - 1)

        covered[hit_idx] = True
        cur_near = float(pop[covered].sum() / total_pop)

        if split_happened:
            anchors, anchor_ei, anchor_t = build_edge_anchors()
        else:
            for new_ei in new_edge_ids:
                nu, nv = edges[new_ei]
                x0, y0 = nodes[nu]
                x1, y1 = nodes[nv]
                L = math.hypot(x1 - x0, y1 - y0)
                m = max(2, int(math.ceil(L / 0.35)) + 1)
                new_pts = np.array([[x0 + (x1 - x0) * (k / (m - 1)), y0 + (y1 - y0) * (k / (m - 1))] for k in range(m)])
                anchors = np.vstack([anchors, new_pts])
                anchor_ei = np.concatenate([anchor_ei, np.full(m, new_ei, dtype=int)])
                anchor_t = np.concatenate([anchor_t, np.linspace(0.0, 1.0, m)])
        tree = cKDTree(anchors)

    # === POST-POLISH: Prune & retract spur tips ===
    deg = [0] * len(nodes)
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    cov_count = np.zeros(len(X), dtype=np.int32)
    edge_hits = []
    for u, v in edges:
        a, b = nodes[u], nodes[v]
        d2, _ = point_to_segment_dist_sq(px, py, a[0], a[1], b[0], b[1])
        h = np.flatnonzero(d2 <= 0.992 * 0.992)
        edge_hits.append(h)
        cov_count[h] += 1
    cur_near = float(pop[cov_count > 0].sum() / total_pop)

    alive = [True] * len(edges)
    for ei in range(len(edges) - 1, n_bb_edges - 1, -1):
        u, v = edges[ei]
        if u >= bb_node_count and deg[u] == 1:
            tip, base = u, v
        elif v >= bb_node_count and deg[v] == 1:
            tip, base = v, u
        else:
            continue
        old_h = edge_hits[ei]
        only_here = old_h[cov_count[old_h] == 1]
        loss = float(pop[only_here].sum() / total_pop)
        if cur_near - loss >= target_near:
            cov_count[old_h] -= 1
            cur_near -= loss
            alive[ei] = False
            deg[u] -= 1
            deg[v] -= 1
            continue
        if len(only_here) == 0:
            continue
        bx, by = nodes[base]
        tx, ty = nodes[tip]
        if math.hypot(tx - bx, ty - by) < 0.25:
            continue
        oh_px, oh_py, oh_pop = px[only_here], py[only_here], pop[only_here]
        lo, hi = 0.0, 1.0
        for _bs in range(8):
            mid = 0.5 * (lo + hi)
            mx, my = bx + (tx - bx) * mid, by + (ty - by) * mid
            d2, _ = point_to_segment_dist_sq(oh_px, oh_py, bx, by, mx, my)
            lost_share = float(oh_pop[d2 > 0.992 * 0.992].sum() / total_pop)
            if cur_near - lost_share >= target_near:
                hi = mid
            else:
                lo = mid
        if hi < 0.97:
            nx_t, ny_t = bx + (tx - bx) * hi, by + (ty - by) * hi
            nodes[tip] = [nx_t, ny_t]
            cov_count[old_h] -= 1
            d2, _ = point_to_segment_dist_sq(px, py, bx, by, nx_t, ny_t)
            new_h = np.flatnonzero(d2 <= 0.992 * 0.992)
            edge_hits[ei] = new_h
            cov_count[new_h] += 1
            cur_near = float(pop[cov_count > 0].sum() / total_pop)

    final_edges = [e for e, ok in zip(edges, alive) if ok]
    used = set(range(n_peaks))
    for u, v in final_edges:
        used.add(u)
        used.add(v)
    kept = sorted(used)
    remap = {old: idx for idx, old in enumerate(kept)}
    final_nodes = [nodes[old] for old in kept]
    final_edges = [(remap[u], remap[v]) for u, v in final_edges]
    return final_nodes, final_edges


def unified_merge_and_prune(nodes, edges, n_peaks, peaks_xy, people, target_near, target_detour, bridge_share_budget):
    """Unify cover corridors with the backbone:
    1. Try short stitch edges (<= 3.0 km) between graph-distant nodes (>= 9 km apart in graph) that
       enable pruning a MUCH longer backbone edge while keeping connectivity, detour, bridge budget,
       and people_near intact!
    2. Prune any remaining redundant edges (backbone or corridor) in descending length order.
    """
    P = np.asarray(peaks_xy, dtype=float)
    X = np.asarray(people, dtype=float)
    px, py, pop = X[:, 0], X[:, 1], X[:, 2]
    total_pop = float(pop.sum())
    D = cdist(P, P)
    iu, ju = np.triu_indices(n_peaks, 1)

    G = nx.Graph()
    for i, xy in enumerate(nodes):
        G.add_node(i, xy=(float(xy[0]), float(xy[1])))
    for u, v in edges:
        if u != v:
            ax, ay = G.nodes[u]["xy"]
            bx, by = G.nodes[v]["xy"]
            G.add_edge(u, v, km=math.hypot(bx - ax, by - ay))
    planarize_crossings(G)

    def edge_hits_map(Gr):
        hm = {}
        cc = np.zeros(len(X), dtype=np.int32)
        for u, v in Gr.edges():
            key = (min(u, v), max(u, v))
            ax, ay = Gr.nodes[u]["xy"]
            bx, by = Gr.nodes[v]["xy"]
            d2, _ = point_to_segment_dist_sq(px, py, ax, ay, bx, by)
            h = np.flatnonzero(d2 <= 0.992 * 0.992)
            hm[key] = h
            cc[h] += 1
        return hm, cc

    def unified_prune(Gr):
        hm, cc = edge_hits_map(Gr)
        cur_near = float(pop[cc > 0].sum() / total_pop)
        changed = True
        while changed:
            changed = False
            cand = sorted([(d["km"], u, v) for u, v, d in Gr.edges(data=True) if d["km"] >= 0.8], reverse=True)
            for km, u, v in cand:
                key = (min(u, v), max(u, v))
                h = hm[key]
                only_h = h[cc[h] == 1]
                loss = float(pop[only_h].sum() / total_pop)
                if cur_near - loss < target_near:
                    continue
                Gr.remove_edge(u, v)
                if not nx.is_connected(Gr):
                    # Keep peak component if all peaks stay connected and removed piece isn't needed for pop
                    comp0 = nx.node_connected_component(Gr, 0)
                    if not all(p in comp0 for p in range(n_peaks)):
                        Gr.add_edge(u, v, km=km)
                        continue
                    dropped_edges = [(a, b) for a, b in Gr.edges() if a not in comp0]
                    # Check combined pop loss of dropped component + (u, v)
                    test_cc = cc.copy()
                    test_cc[h] -= 1
                    for a, b in dropped_edges:
                        test_cc[hm[(min(a, b), max(a, b))]] -= 1
                    new_near = float(pop[test_cc > 0].sum() / total_pop)
                    if new_near < target_near:
                        Gr.add_edge(u, v, km=km)
                        continue
                    Gr_sub = Gr.subgraph(comp0).copy()
                    if peak_bridge_km(Gr_sub, n_peaks) > bridge_share_budget * total_km(Gr_sub) + 1e-6:
                        Gr.add_edge(u, v, km=km)
                        continue
                    dm = all_pairs_peak_dist(Gr_sub, n_peaks)
                    if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour + 0.004:
                        Gr = Gr_sub
                        hm, cc = edge_hits_map(Gr)
                        cur_near = float(pop[cc > 0].sum() / total_pop)
                        changed = True
                        break
                    Gr.add_edge(u, v, km=km)
                    continue
                if peak_bridge_km(Gr, n_peaks) > bridge_share_budget * total_km(Gr) + 1e-6:
                    Gr.add_edge(u, v, km=km)
                    continue
                dm = all_pairs_peak_dist(Gr, n_peaks)
                if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour + 0.004:
                    cc[h] -= 1
                    del hm[key]
                    cur_near -= loss
                    # Trim degree-0 non-peak nodes
                    for end in (u, v):
                        if end >= n_peaks and Gr.degree(end) == 0:
                            Gr.remove_node(end)
                    changed = True
                    break
                Gr.add_edge(u, v, km=km)
        return Gr

    # Pass 1: prune any edges made redundant by corridors
    G = unified_prune(G)

    # Pass 2: Try up to 12 short stitch shortcuts (<= 3.2 km between graph-far nodes) that unlock net track savings!
    for _ in range(12):
        node_ids = list(G.nodes())
        coords = np.array([G.nodes[u]["xy"] for u in node_ids], dtype=float)
        kt = cKDTree(coords)
        pairs = kt.query_pairs(3.2)
        cands = []
        # Compute quick hop/km filter using a single pass on longest edges' endpoints & tips
        for ia, ib in pairs:
            u, v = node_ids[ia], node_ids[ib]
            if G.has_edge(u, v):
                continue
            d_euc = float(math.hypot(coords[ia, 0] - coords[ib, 0], coords[ia, 1] - coords[ib, 1]))
            if d_euc < 0.25:
                continue
            # Prefer stitching leaf tips or degree-2 nodes across separate branches
            if G.degree(u) == 1 or G.degree(v) == 1:
                cands.append((d_euc, u, v))
        cands.sort()
        improved = False
        base_km = total_km(G)
        checked = 0
        for d_euc, u, v in cands:
            if checked >= 18:
                break
            gdist = nx.shortest_path_length(G, u, v, weight="km")
            if gdist < max(9.0, 3.2 * d_euc):
                continue
            checked += 1
            G2 = G.copy()
            G2.add_edge(u, v, km=d_euc)
            planarize_crossings(G2)
            G2 = unified_prune(G2)
            if total_km(G2) + 0.6 < base_km:
                G = G2
                improved = True
                break
        if not improved:
            break

    kept = sorted(G.nodes())
    remap = {old: idx for idx, old in enumerate(kept)}
    final_nodes = [list(G.nodes[old]["xy"]) for old in kept]
    final_edges = [(remap[u], remap[v]) for u, v in G.edges()]
    return final_nodes, final_edges


def solve(city):
    peaks = city["peaks"]
    people = city["people"]
    n_peaks = len(peaks)
    target_near, target_detour, bridge_share_budget = adaptive_targets(peaks, people)
    G = build_best_backbone(peaks, people, target_near, target_detour, bridge_share_budget)
    nodes, edges = cover_with_corridors_and_spurs(G, n_peaks, people, target_near)
    nodes, edges = unified_merge_and_prune(
        nodes, edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    return {
        "nodes": [[round(float(x), 4), round(float(y), 4)] for x, y in nodes],
        "links": [[int(a), int(b)] for a, b in edges],
        "peaks": list(range(n_peaks)),
    }


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    out = solve(city)
    json.dump(out, open(sys.argv[2], "w"))
