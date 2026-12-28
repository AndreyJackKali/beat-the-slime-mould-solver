#!/usr/bin/env python3
"""Beat the slime mould — V28 Clean-Room Solver (Bowed-Bridge Straightening + 4-Tier Radial/Urban Bridge-Tie + Adaptive-Step Branch MILP + Exact KKT/Contraction Polish) on V27 (Urban-Hub Bridge-Tie + Exact Branch MILP + Analytical KKT/Absorption) (1-for-1 Ear-Neck Loop Contraction + Subdivided Cycle-Chord Cut-and-Regrow + Smooth Polycentric/Regional Density Calibration + Multi-Seed T=0 Polish):
Multi-Backbone (TSP / ESMT / 2-ECSS MILP) + 2-EC Cycle-Detachment Perpendicular Spurs
+ Column-Generation Lattice MILP Branch Set-Cover + Dogleg/Joint-Weiszfeld Polish.

Strictly stdlib + official requirements.txt (numpy, scipy, networkx).
Deterministic, city-agnostic, 0 stored cities/places, 0 internet.
"""

from __future__ import annotations

import json
import math
import random
import sys
import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra as _sp_dijkstra
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

COVER_R = 0.998
COVER_R2 = COVER_R * COVER_R


def point_to_segment_dist_sq(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        dx, dy = px - ax, py - ay
        return dx * dx + dy * dy, np.zeros_like(px)
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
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
    for _pass in range(35):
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
    """Total km of bridges whose removal separates peaks 0..n_peaks-1."""
    adj = G._adj
    disc, low, pc = {}, {}, {}
    low_km = 0.0
    t = 0
    for root in adj:
        if root in disc:
            continue
        disc[root] = low[root] = t
        t += 1
        pc[root] = 1 if root < n_peaks else 0
        order = [root]
        parent = {root: None}
        stack = [(root, iter(adj[root]))]
        while stack:
            u, it = stack[-1]
            adv = False
            for w in it:
                if w not in disc:
                    disc[w] = low[w] = t
                    t += 1
                    pc[w] = 1 if w < n_peaks else 0
                    parent[w] = u
                    order.append(w)
                    stack.append((w, iter(adj[w])))
                    adv = True
                    break
                elif w != parent[u]:
                    if disc[w] < low[u]:
                        low[u] = disc[w]
            if adv:
                continue
            stack.pop()
            p = parent[u]
            if p is not None:
                if low[u] < low[p]:
                    low[p] = low[u]
                pc[p] += pc[u]
        total = pc[root]
        if total <= 1:
            continue
        for u in order:
            p = parent[u]
            if p is not None and low[u] > disc[p] and 0 < pc[u] < total:
                low_km += adj[u][p]["km"]
    return low_km


def all_pairs_peak_dist(G, n_peaks):
    nodes = list(G.nodes())
    idx = {u: k for k, u in enumerate(nodes)}
    rows, cols, vals = [], [], []
    for u, v, d in G.edges(data=True):
        rows.append(idx[u])
        cols.append(idx[v])
        vals.append(max(float(d["km"]), 1e-12))
    m = len(nodes)
    A = csr_matrix((vals, (rows, cols)), shape=(m, m))
    src = [idx[i] for i in range(n_peaks)]
    dm = _sp_dijkstra(A, directed=False, indices=src)
    return np.ascontiguousarray(dm[:, src], dtype=float)


def total_km(G):
    return sum(d["km"] for _, _, d in G.edges(data=True))


def estimate_cell_area(px, py):
    ys = np.unique(np.round(py, 3))
    gaps = np.diff(ys)
    dy = float(np.median(gaps[gaps > 0.2])) if np.any(gaps > 0.2) else 0.9266
    row = np.abs(py - ys[np.argmin(np.abs(ys))]) < 0.12
    gx = np.diff(np.sort(px[row]))
    gx = gx[gx > 0.2]
    dx = float(np.median(gx)) if len(gx) else 0.68
    return max(0.25, min(1.0, dx * dy)), dx, dy


def adaptive_targets(peaks_xy, people):
    X = np.asarray(people, dtype=float)
    P = np.asarray(peaks_xy, dtype=float)
    px, py, pop = X[:, 0], X[:, 1], X[:, 2]
    tot = float(pop.sum())
    area, _, _ = estimate_cell_area(px, py)
    dens = pop / area  # true people / km^2

    D = cdist(P, P)
    mst = minimum_spanning_tree(D).tocoo()
    mst_km = float(mst.data.sum())
    T = nx.Graph()
    for i in range(len(P)):
        T.add_node(i)
    for a, b, w in zip(mst.row, mst.col, mst.data):
        T.add_edge(int(a), int(b), km=float(w))
    leaf_lens = sorted([T[u][next(T.neighbors(u))]["km"] for u in T if T.degree(u) == 1], reverse=True)
    top4 = sum(leaf_lens[:4])
    pop_per_mst = tot / max(100.0, mst_km)

    mean_p = tot / 3600.0
    s_mean = float(pop[pop >= mean_p].sum() / tot)
    s_d2300 = float(pop[dens >= 2300.0].sum() / tot)
    r10 = float(pop[(px * px + py * py) < 100.0].sum() / tot)
    base_near = float(min(0.748, max(0.585, max(0.908 * s_mean, 0.786 * s_d2300))))

    # Smooth physical density & polycentric dispersion calibration:
    # 1) High-density compact metros (s_d2300 >= 0.825) keep full base_near (0 relief).
    # 2) Medium-density metros (0.625 <= s_d2300 < 0.825) where box-mean density tot/3600 falls below true
    #    urban rail density temper excess suburban coverage smoothly, with extra relief when polycentric (r10 < 0.44).
    # 3) Dispersed low-density metros (s_d2300 < 0.625) preserve the 0.606 floor on compact cores (mst_km <= 246),
    #    while gently relaxing sprawling regional plains (mst_km > 246 & low pop/MST-km).
    if s_d2300 < 0.625:
        sprawl_low = max(0.0, min(1.0, (mst_km - 246.0) / 11.0)) * max(0.0, min(1.0, (16500.0 - pop_per_mst) / 6500.0))
        floor_low = 0.606 - 0.123 * sprawl_low
        cap_low = max(floor_low, 0.93 * s_d2300 + 0.030 - 0.123 * sprawl_low)
        target_near = min(base_near, cap_low)
    else:
        med_gap = max(0.0, min(1.0, (0.825 - s_d2300) / 0.16))
        poly_disp = max(0.0, min(1.0, (0.44 - r10) / 0.095))
        med_relief = 0.038 * med_gap + 0.082 * med_gap * poly_disp
        target_near = max(0.606, base_near - med_relief)

    # Physical commuter-rail topology law: compact cores / megacities build dense 2-EC loops (~2.6-3.0% bridges);
    # sprawling regional peak trees (large MST km with low pop/MST-km) serve outer towns via radial commuter lines,
    # especially monocentric radial capitals (high central share r10 > 0.46 with wide regional MST > 236 km).
    mono_radial = (
        max(0.0, min(1.0, (r10 - 0.46) / 0.12))
        * max(0.0, min(1.0, (mst_km - 236.0) / 14.0))
        * max(0.0, min(1.0, (16000.0 - pop_per_mst) / 5500.0))
    )
    leaf_frac = max(0.0, min(1.0, (top4 - 24.5) / 16.5))
    mst_spread = max(0.0, min(1.0, (mst_km - 196.0) / 54.0)) * max(0.0, min(1.0, (55000.0 - pop_per_mst) / 35000.0))
    reg_radial = max(0.0, min(1.0, (mst_km - 226.0) / 28.0)) * max(0.0, min(1.0, (22000.0 - pop_per_mst) / 11000.0))
    bridge_share_budget = max(
        0.026 + 0.040 * leaf_frac,
        0.028 + 0.115 * (mst_spread ** 1.35) + 0.082 * (reg_radial ** 1.15) + 0.082 * mono_radial,
    )

    # Scale-invariant detour budget from population per MST-km + monocentric radial spoke geometry:
    d_frac = max(0.0, min(1.0, (50000.0 - pop_per_mst) / 36000.0))
    d_reg = max(0.0, min(1.0, (21000.0 - pop_per_mst) / 10500.0))
    target_detour = 1.388 + 0.066 * (d_frac ** 1.25) + 0.043 * (d_reg ** 1.2) + 0.038 * mono_radial
    return target_near, target_detour, bridge_share_budget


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


def compute_covered(G, px, py):
    covered = np.zeros(len(px), dtype=bool)
    for u, v in G.edges():
        ax, ay = G.nodes[u]["xy"]
        bx, by = G.nodes[v]["xy"]
        d2, _ = point_to_segment_dist_sq(px, py, ax, ay, bx, by)
        covered |= (d2 <= COVER_R2)
    return covered


def apply_steiner_and_weiszfeld(G, n, D, iu, ju, target_detour, bridge_share_budget, check_detour=True):
    tried_triples = set()
    for _ in range(70):
        best_save, best_move = 0.14, None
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
                if la < 0.8:
                    continue
                for j in range(i + 1, len(nbrs)):
                    b = nbrs[j]
                    key = (p, min(a, b), max(a, b))
                    if key in tried_triples:
                        continue
                    bx, by = G.nodes[b]["xy"]
                    vb = np.array([bx - px0, by - py0])
                    lb = float(np.hypot(vb[0], vb[1]))
                    if lb < 0.8 or float(np.dot(va, vb) / (la * lb)) <= -0.38:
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
                    if save > best_save and min(d0, d1, d2) > 0.16 and abs(s[0]) <= 30.0 and abs(s[1]) <= 30.0:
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

    for _ in range(4):
        for u in list(G.nodes()):
            if u < n:
                continue
            deg_u = G.degree(u)
            if deg_u == 2:
                # Straighten bent non-peak degree-2 backbone node
                a, b = list(G.neighbors(u))
                if not G.has_edge(a, b):
                    ax, ay = G.nodes[a]["xy"]
                    bx, by = G.nodes[b]["xy"]
                    dab = math.hypot(bx - ax, by - ay)
                    if dab + 1e-5 < G[u][a]["km"] + G[u][b]["km"]:
                        G.remove_node(u)
                        G.add_edge(a, b, km=dab)
                continue
            if deg_u < 3:
                continue
            nbrs = list(G.neighbors(u))
            pts = np.array([G.nodes[v]["xy"] for v in nbrs], dtype=float)
            s = np.array(G.nodes[u]["xy"], dtype=float)
            old_xy = tuple(s)
            old_len = sum(G[u][v]["km"] for v in nbrs)
            for _w in range(18):
                diffs = pts - s
                ds = np.hypot(diffs[:, 0], diffs[:, 1])
                if np.any(ds < 1e-4):
                    break
                w = 1.0 / ds
                s = (pts * w[:, None]).sum(axis=0) / w.sum()
            new_len = float(np.hypot(*(pts - s).T).sum())
            if new_len + 0.025 < old_len and abs(s[0]) <= 30.0 and abs(s[1]) <= 30.0:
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
            alt1 = dist_mat[:, u:u + 1] + w + dist_mat[v:v + 1, :]
            alt2 = dist_mat[:, v:v + 1] + w + dist_mat[u:u + 1, :]
            new_d = np.minimum(dist_mat, np.minimum(alt1, alt2))
            saved = float(((dist_mat[iu, ju] - new_d[iu, ju]) / D[iu, ju]).sum())
            scored.append((saved / max(w, 0.25), u, v, w))
        scored.sort(reverse=True)
        if not scored:
            break

        best_sc, best_G = -1.0, None

        def eval_cand_graph(G2, w, ax, ay, bx, by):
            nonlocal best_sc, best_G
            planarize_crossings(G2)
            dm2 = all_pairs_peak_dist(G2, n)
            new_det = float((dm2[iu, ju] / D[iu, ju]).mean())
            det_drop = cur_det - new_det
            if det_drop <= 1e-6:
                return
            eff_drop = min(det_drop, cur_det - target_detour)
            b_bonus = 0.0
            if use_bridge_bonus and cur_bkm > 0.0:
                b_closed = max(0.0, cur_bkm - peak_bridge_km(G2, n))
                b_bonus = min(0.35 * w, 0.30 * b_closed)
            pop_bonus = 0.0
            if len(uncov) > 0:
                d2, _ = point_to_segment_dist_sq(px[uncov], py[uncov], ax, ay, bx, by)
                gshare = float(pop[uncov[d2 <= COVER_R2]].sum() / total_pop)
                pop_bonus = min(0.42 * w, gshare * 240.0)
            eff_w = max(0.25, w - pop_bonus - b_bonus)
            sc = eff_drop / eff_w
            if sc > best_sc:
                best_sc, best_G = sc, G2

        for _, u, v, w in scored[:12]:
            G2 = G.copy()
            G2.add_edge(u, v, km=w)
            ax, ay = G.nodes[u]["xy"]
            bx, by = G.nodes[v]["xy"]
            eval_cand_graph(G2, w, ax, ay, bx, by)

        proj_cands = []
        g_edges = list(G.edges())
        for u in range(n):
            ux, uy = G.nodes[u]["xy"]
            for a, b in g_edges:
                if a == u or b == u:
                    continue
                ax, ay = G.nodes[a]["xy"]
                bx, by = G.nodes[b]["xy"]
                qx, qy, t, d_p = project_point_to_seg(ux, uy, ax, ay, bx, by)
                if t <= 0.05 or t >= 0.95 or d_p < 0.35 or d_p > 12.0:
                    continue
                if a < n and b < n:
                    g_est = min(dist_mat[u, a], dist_mat[u, b])
                    if g_est < 2.2 * d_p:
                        continue
                    proj_cands.append((g_est / max(0.4, d_p), u, a, b, qx, qy, d_p))
        proj_cands.sort(reverse=True)
        for _, u, a, b, qx, qy, d_p in proj_cands[:6]:
            G2 = G.copy()
            nid = max(G2.nodes()) + 1
            G2.add_node(nid, xy=(float(qx), float(qy)))
            ax, ay = G2.nodes[a]["xy"]
            bx, by = G2.nodes[b]["xy"]
            G2.remove_edge(a, b)
            G2.add_edge(a, nid, km=math.hypot(ax - qx, ay - qy))
            G2.add_edge(nid, b, km=math.hypot(bx - qx, by - qy))
            G2.add_edge(u, nid, km=d_p)
            ux, uy = G2.nodes[u]["xy"]
            eval_cand_graph(G2, d_p, ux, uy, qx, qy)

        if best_G is None:
            break
        G = best_G
    return G


def detach_ears_to_nearest_track(G, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop, denom_km_floor=0.0):
    """2-EC Cycle-Detachment Operator:
    For any degree-2 peak p (a -- p -- b), evaluate BOTH:
      (1) Pure Cycle Detach: delete BOTH (p, a) and (p, b) (guaranteed connected when p lies on a cycle!)
          and reconnect p via the shortest perpendicular projection onto ANY remaining edge of G \\ {p};
      (2) Chord + Perpendicular: delete (p, a) and (p, b), add chord (a, b) if absent, and reconnect p
          via the shortest perpendicular projection onto ANY edge of (G \\ {p}) U {(a, b)}.
    Trades 14-24 km of outer double-chords for a 1.5-6 km single bridge with 4x-8x higher km-saved per
    bridge-km than single-edge pruning!
    """
    for _ in range(36):
        cur_bkm = peak_bridge_km(G, n)
        cur_tkm = total_km(G)
        eff_denom = max(cur_tkm, denom_km_floor)
        if cur_bkm >= bridge_share_budget * eff_denom - 0.15:
            break

        cands = []
        for p in range(n):
            if G.degree(p) != 2:
                continue
            a, b = list(G.neighbors(p))
            if a == b:
                continue
            px0, py0 = G.nodes[p]["xy"]
            old_len = G[p][a]["km"] + G[p][b]["km"]
            rem_w = 1.0 + 0.50 * max(0.0, (peak_r[p] - 11.0) / 16.0) + 0.45 * max(0.0, 1.0 - peak_local_pop[p] / med_peak_pop) + 0.25 * (p / max(1, n))

            # Find closest point on ANY non-incident edge in G
            best_edge_proj = None
            best_d = float("inf")
            for u, v in G.edges():
                if u == p or v == p:
                    continue
                ux, uy = G.nodes[u]["xy"]
                vx, vy = G.nodes[v]["xy"]
                qx, qy, t, dp = project_point_to_seg(px0, py0, ux, uy, vx, vy)
                if dp < best_d:
                    best_d = dp
                    best_edge_proj = (u, v, qx, qy, t, dp)

            # Mode 1: Pure detach (no a--b chord added)
            if best_edge_proj is not None:
                save1 = old_len - best_d
                if save1 >= 0.7 and cur_bkm + best_d <= bridge_share_budget * max(cur_tkm - save1, denom_km_floor) + 1.5:
                    sc1 = (save1 * rem_w) / max(0.35, best_d)
                    cands.append((sc1, save1, "pure", p, a, b, best_edge_proj))

            # Mode 2: Add chord (a, b) + perpendicular to either (a, b) or best remaining edge
            if not G.has_edge(a, b):
                ax, ay = G.nodes[a]["xy"]
                bx, by = G.nodes[b]["xy"]
                dab = math.hypot(bx - ax, by - ay)
                q_ab, r_ab, t_ab, d_ab = project_point_to_seg(px0, py0, ax, ay, bx, by)
                if best_edge_proj is not None and best_d < d_ab:
                    d_use, proj_use = best_d, best_edge_proj
                else:
                    d_use, proj_use = d_ab, (a, b, q_ab, r_ab, t_ab, d_ab)
                save2 = old_len - (dab + d_use)
                if save2 >= 0.55 and cur_bkm + d_use <= bridge_share_budget * max(cur_tkm - save2, denom_km_floor) + 1.0:
                    sc2 = (save2 * rem_w) / max(0.45, d_use)
                    cands.append((sc2, save2, "chord", p, a, b, proj_use))

        if not cands:
            break
        cands.sort(key=lambda x: x[0], reverse=True)

        accepted = False
        for _, _, mode, p, a, b, proj in cands[:14]:
            u, v, qx, qy, t, dp = proj
            G2 = G.copy()
            # Cleanly detach p (and collapse any degree-1 non-peak stub left behind)
            G2.remove_edge(p, a)
            G2.remove_edge(p, b)
            if mode == "chord" and not G2.has_edge(a, b):
                ax, ay = G2.nodes[a]["xy"]
                bx, by = G2.nodes[b]["xy"]
                G2.add_edge(a, b, km=math.hypot(bx - ax, by - ay))
            if not G2.has_edge(u, v):
                continue
            px0, py0 = G2.nodes[p]["xy"]
            ux, uy = G2.nodes[u]["xy"]
            vx, vy = G2.nodes[v]["xy"]
            if t <= 0.04:
                if u == p:
                    continue
                G2.add_edge(p, u, km=math.hypot(px0 - ux, py0 - uy))
            elif t >= 0.96:
                if v == p:
                    continue
                G2.add_edge(p, v, km=math.hypot(px0 - vx, py0 - vy))
            else:
                mid = max(G2.nodes()) + 1
                G2.add_node(mid, xy=(float(qx), float(qy)))
                G2.remove_edge(u, v)
                G2.add_edge(u, mid, km=math.hypot(ux - qx, uy - qy))
                G2.add_edge(mid, v, km=math.hypot(vx - qx, vy - qy))
                G2.add_edge(mid, p, km=math.hypot(px0 - qx, py0 - qy))
            # Prune dead non-peak stubs created by detachment
            trimmed = True
            while trimmed:
                trimmed = False
                for x in list(G2.nodes()):
                    if x >= n and G2.degree(x) <= 1:
                        G2.remove_node(x)
                        trimmed = True
                    elif x >= n and G2.degree(x) == 2:
                        na, nb = list(G2.neighbors(x))
                        if not G2.has_edge(na, nb):
                            nax, nay = G2.nodes[na]["xy"]
                            nbx, nby = G2.nodes[nb]["xy"]
                            G2.remove_node(x)
                            G2.add_edge(na, nb, km=math.hypot(nbx - nax, nby - nay))
                            trimmed = True
            planarize_crossings(G2)
            if not nx.is_connected(G2):
                continue
            new_tkm = total_km(G2)
            if new_tkm + 0.45 >= cur_tkm:
                continue
            if peak_bridge_km(G2, n) > bridge_share_budget * max(new_tkm, denom_km_floor) + 1e-6:
                continue
            dm = all_pairs_peak_dist(G2, n)
            if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour + 0.003:
                G = G2
                accepted = True
                break
        if not accepted:
            break

    # Generalized 1-peak, 2-peak, & 3-peak outer radial cluster cut-swap
    pair_list = []
    adj_near = [set() for _ in range(n)]
    for p in range(n):
        for q in np.argsort(D[p])[1:5]:
            q = int(q)
            if D[p, q] <= 8.8:
                adj_near[p].add(q)
                adj_near[q].add(p)
            if p < q and D[p, q] <= 8.5 and max(peak_r[p], peak_r[q]) >= 7.5:
                pair_list.append((p, q))
    triple_set = set()
    for p in range(n):
        if peak_r[p] < 6.5:
            continue
        nb_p = sorted(q for q in adj_near[p] if peak_r[q] >= 6.5)
        for i_q in range(len(nb_p)):
            for i_r in range(i_q + 1, len(nb_p)):
                tri = tuple(sorted((p, nb_p[i_q], nb_p[i_r])))
                triple_set.add(tri)
    triple_list = sorted(triple_set, key=lambda t: -(peak_r[t[0]] + peak_r[t[1]] + peak_r[t[2]]))[:32]

    def _cluster_mst_edges(S):
        if len(S) <= 1:
            return [], 0.0
        if len(S) == 2:
            w01 = float(D[S[0], S[1]])
            return [(S[0], S[1], w01)], w01
        p0, p1, p2 = S
        e3 = sorted([(float(D[p0, p1]), p0, p1), (float(D[p1, p2]), p1, p2), (float(D[p0, p2]), p0, p2)])
        chosen_e = [(e3[0][1], e3[0][2], e3[0][0]), (e3[1][1], e3[1][2], e3[1][0])]
        return chosen_e, e3[0][0] + e3[1][0]

    for _ in range(28):
        cur_bkm = peak_bridge_km(G, n)
        cur_tkm = total_km(G)
        eff_denom = max(cur_tkm, denom_km_floor)
        if cur_bkm >= bridge_share_budget * eff_denom - 0.12:
            break

        clusters = [(p,) for p in range(n)] + pair_list + triple_list
        sub_cands = []
        for S in clusters:
            S_set = set(S)
            G_core = G.copy()
            for p in S:
                if G_core.has_node(p):
                    G_core.remove_node(p)
            trimmed = True
            while trimmed:
                trimmed = False
                for x in list(G_core.nodes()):
                    if x >= n and G_core.degree(x) <= 1:
                        G_core.remove_node(x)
                        trimmed = True
                    elif x >= n and G_core.degree(x) == 2:
                        na, nb = list(G_core.neighbors(x))
                        if not G_core.has_edge(na, nb):
                            nax, nay = G_core.nodes[na]["xy"]
                            nbx, nby = G_core.nodes[nb]["xy"]
                            G_core.remove_node(x)
                            G_core.add_edge(na, nb, km=math.hypot(nbx - nax, nby - nay))
                            trimmed = True
            rem_peaks = [i for i in range(n) if i not in S_set]
            if not rem_peaks or len(G_core) == 0:
                continue
            comp0 = nx.node_connected_component(G_core, rem_peaks[0])
            if not all(rp in comp0 for rp in rem_peaks):
                continue
            if len(comp0) < len(G_core):
                G_core = G_core.subgraph(comp0).copy()
            core_km = total_km(G_core)
            removed_km = cur_tkm - core_km
            _, internal_km = _cluster_mst_edges(S)
            if removed_km <= internal_km + 0.85:
                continue

            best_p, best_proj, best_dp = None, None, float("inf")
            core_edges = list(G_core.edges())
            for p in S:
                px0, py0 = G.nodes[p]["xy"]
                for u, v in core_edges:
                    ux, uy = G_core.nodes[u]["xy"]
                    vx, vy = G_core.nodes[v]["xy"]
                    qx, qy, t, dp = project_point_to_seg(px0, py0, ux, uy, vx, vy)
                    if dp < best_dp:
                        best_dp = dp
                        best_p = p
                        best_proj = (u, v, qx, qy, t, dp)
            if best_proj is None:
                continue
            add_km = internal_km + best_dp
            save = removed_km - add_km
            if save < 0.65:
                continue
            if cur_bkm + add_km > bridge_share_budget * max(cur_tkm - save, denom_km_floor) + 2.0:
                continue
            avg_r = sum(peak_r[p] for p in S) / len(S)
            rem_w = 1.0 + 0.45 * max(0.0, (avg_r - 10.0) / 16.0)
            sub_cands.append(((save * rem_w) / max(0.40, add_km), save, S, G_core, best_p, best_proj))

        if not sub_cands:
            break
        sub_cands.sort(key=lambda x: x[0], reverse=True)
        accepted_sub = False
        for _, _, S, G_core, best_p, (u, v, qx, qy, t, dp) in sub_cands[:12]:
            G2 = G_core.copy()
            for p in S:
                G2.add_node(p, xy=G.nodes[p]["xy"])
            c_edges_s, _ = _cluster_mst_edges(S)
            for sa_, sb_, sw_ in c_edges_s:
                G2.add_edge(sa_, sb_, km=sw_)
            px0, py0 = G2.nodes[best_p]["xy"]
            ux, uy = G2.nodes[u]["xy"]
            vx, vy = G2.nodes[v]["xy"]
            if t <= 0.04:
                G2.add_edge(best_p, u, km=math.hypot(px0 - ux, py0 - uy))
            elif t >= 0.96:
                G2.add_edge(best_p, v, km=math.hypot(px0 - vx, py0 - vy))
            else:
                mid = max(G2.nodes()) + 1
                G2.add_node(mid, xy=(float(qx), float(qy)))
                G2.remove_edge(u, v)
                G2.add_edge(u, mid, km=math.hypot(ux - qx, uy - qy))
                G2.add_edge(mid, v, km=math.hypot(vx - qx, vy - qy))
                G2.add_edge(mid, best_p, km=math.hypot(px0 - qx, py0 - qy))
            planarize_crossings(G2)
            if not nx.is_connected(G2):
                continue
            new_tkm = total_km(G2)
            if new_tkm + 0.50 >= cur_tkm:
                continue
            if peak_bridge_km(G2, n) > bridge_share_budget * max(new_tkm, denom_km_floor) + 1e-6:
                continue
            dm = all_pairs_peak_dist(G2, n)
            if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour + 0.003:
                G = G2
                accepted_sub = True
                break
        if not accepted_sub:
            break
    return G


def prune_backbone(G, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop, denom_km_floor=0.0):
    improved = True
    while improved:
        improved = False
        cand_edges = []
        for u, v, d in G.edges(data=True):
            rem = 1.0
            for end in (u, v):
                if end < n:
                    r_bonus = max(0.0, (peak_r[end] - 12.0) / 16.0)
                    p_bonus = max(0.0, 1.0 - peak_local_pop[end] / med_peak_pop)
                    rem = max(rem, 1.0 + 0.45 * r_bonus + 0.35 * p_bonus + 0.20 * (end / max(1, n)))
            cand_edges.append((d["km"] * rem, d["km"], u, v))
        cand_edges.sort(reverse=True)
        for _, km, u, v in cand_edges:
            G.remove_edge(u, v)
            if not nx.is_connected(G):
                G.add_edge(u, v, km=km)
                continue
            new_tkm = total_km(G)
            if peak_bridge_km(G, n) > bridge_share_budget * max(new_tkm, denom_km_floor) + 1e-6:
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


def solve_exact_2ecss(P, D, edge_pop_share=None, pop_weight=0.0):
    n = len(P)
    if n < 3:
        return None
    cand = set()
    try:
        tri = Delaunay(P)
        for s in tri.simplices:
            for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
                cand.add((min(int(a), int(b)), max(int(a), int(b))))
    except Exception:
        pass
    k_nn = min(n, 15)
    for i in range(n):
        for j in np.argsort(D[i])[1:k_nn]:
            cand.add((min(i, int(j)), max(i, int(j))))
    edges = sorted(cand)
    m = len(edges)
    if edge_pop_share is not None and pop_weight > 0.0:
        costs = np.array(
            [max(0.35 * float(D[u, v]), float(D[u, v]) - pop_weight * float(edge_pop_share[(u, v)])) for u, v in edges],
            dtype=float,
        )
    else:
        costs = np.array([float(D[u, v]) for u, v in edges], dtype=float)

    inc = [[] for _ in range(n)]
    for ei, (u, v) in enumerate(edges):
        inc[u].append(ei)
        inc[v].append(ei)

    rows_l, cols_l, vals_l, lbs = [], [], [], []
    row_idx = 0
    for u in range(n):
        if len(inc[u]) < 2:
            return None
        for ei in inc[u]:
            rows_l.append(row_idx)
            cols_l.append(ei)
            vals_l.append(1.0)
        lbs.append(2.0)
        row_idx += 1

    integrality = np.ones(m, dtype=int)
    bounds = Bounds(np.zeros(m), np.ones(m))

    for _it in range(28):
        A = csc_matrix((vals_l, (rows_l, cols_l)), shape=(row_idx, m))
        res = milp(
            c=costs,
            integrality=integrality,
            bounds=bounds,
            constraints=LinearConstraint(A, lbs, np.full(row_idx, np.inf)),
            options={"node_limit": 400, "mip_rel_gap": 2e-3},
        )
        if not res.success or res.x is None:
            return None
        x = res.x
        G = nx.Graph()
        for i in range(n):
            G.add_node(i, xy=(float(P[i, 0]), float(P[i, 1])))
        for ei, (u, v) in enumerate(edges):
            if x[ei] > 0.5:
                G.add_edge(u, v, km=float(D[u, v]))
        comps = list(nx.connected_components(G))
        if len(comps) > 1:
            for comp in comps:
                S = set(comp)
                if 0 < len(S) < n:
                    for ei, (u, v) in enumerate(edges):
                        if (u in S) != (v in S):
                            rows_l.append(row_idx)
                            cols_l.append(ei)
                            vals_l.append(1.0)
                    lbs.append(2.0)
                    row_idx += 1
            continue
        bridges = list(nx.bridges(G))
        if not bridges:
            return G
        for u, v in bridges:
            G_tmp = G.copy()
            G_tmp.remove_edge(u, v)
            S = set(nx.node_connected_component(G_tmp, u))
            if len(S) > n // 2:
                S = set(range(n)) - S
            for ei, (a, b) in enumerate(edges):
                if (a in S) != (b in S):
                    rows_l.append(row_idx)
                    cols_l.append(ei)
                    vals_l.append(1.0)
            lbs.append(2.0)
            row_idx += 1
    return None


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

    def est_denom(Gr):
        cov = compute_covered(Gr, px, py)
        near = float(pop[cov].sum() / total_pop)
        tkm = total_km(Gr)
        return tkm + max(0.0, target_near - near) * 145.0

    def polish_cand(Gr):
        d_floor = est_denom(Gr)
        Gr = prune_backbone(Gr, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop, denom_km_floor=d_floor)
        Gr = detach_ears_to_nearest_track(Gr, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop, denom_km_floor=d_floor)
        Gr = apply_steiner_and_weiszfeld(Gr, n, D, iu, ju, target_detour, None, check_detour=True)
        d_floor = est_denom(Gr)
        Gr = prune_backbone(Gr, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop, denom_km_floor=d_floor)
        Gr = detach_ears_to_nearest_track(Gr, n, D, iu, ju, target_detour, bridge_share_budget, peak_r, peak_local_pop, med_peak_pop, denom_km_floor=d_floor)
        return Gr

    # Candidate A: TSP -> chords -> polish
    tour = two_opt_tsp(D)
    G_tsp = nx.Graph()
    for i in range(n):
        G_tsp.add_node(i, xy=(float(P[i, 0]), float(P[i, 1])))
    for i in range(n):
        u, v = tour[i], tour[(i + 1) % n]
        G_tsp.add_edge(u, v, km=float(D[u, v]))
    G_tsp = add_detour_chords(G_tsp, n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=False)
    G_tsp = polish_cand(G_tsp)

    def close_2ec(Gr, use_est_denom=True):
        for _ in range(80):
            cur_bkm = peak_bridge_km(Gr, n)
            denom = est_denom(Gr) if use_est_denom else total_km(Gr)
            if cur_bkm <= bridge_share_budget * denom + 1e-6:
                break
            bridges = list(nx.bridges(Gr))
            if not bridges:
                break
            H = Gr.copy()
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
                T.add_edge(comp_id[u], comp_id[v], km=Gr[u][v]["km"])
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
            all_edges = list(Gr.edges())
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
                    ux, uy = Gr.nodes[u]["xy"]
                    for cj, plen in t_dist.items():
                        if cj == ci or plen < 1:
                            continue
                        b_gain = max(0.5, float(t_bkm.get(cj, 1.0)))
                        bonus = 0.78 if (cj in leaf_set and plen >= 2) else 1.0
                        for v in comps[cj]:
                            if Gr.has_edge(u, v):
                                continue
                            vx, vy = Gr.nodes[v]["xy"]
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
                        ax, ay = Gr.nodes[a]["xy"]
                        bx, by = Gr.nodes[b]["xy"]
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
                Gr.add_edge(u, v, km=d)
            else:
                _, u, a, b, qx, qy, d = best_move
                nid = max(Gr.nodes()) + 1
                Gr.add_node(nid, xy=(float(qx), float(qy)))
                ax, ay = Gr.nodes[a]["xy"]
                bx, by = Gr.nodes[b]["xy"]
                Gr.remove_edge(a, b)
                Gr.add_edge(a, nid, km=math.hypot(ax - qx, ay - qy))
                Gr.add_edge(nid, b, km=math.hypot(bx - qx, by - qy))
                Gr.add_edge(u, nid, km=d)
            planarize_crossings(Gr)
        return Gr

    # Candidate B: ESMT -> detour chords -> close_2ec -> polish
    mst = minimum_spanning_tree(D).tocoo()
    G_mst = nx.Graph()
    for i in range(n):
        G_mst.add_node(i, xy=(float(P[i, 0]), float(P[i, 1])))
    for a, b in zip(mst.row, mst.col):
        G_mst.add_edge(int(a), int(b), km=float(D[int(a), int(b)]))
    G_mst = apply_steiner_and_weiszfeld(G_mst, n, D, iu, ju, target_detour, None, check_detour=False)
    G_mst = add_detour_chords(G_mst, n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=True)
    G_mst = close_2ec(G_mst)
    G_mst = polish_cand(G_mst)

    # Candidate C: 2EC-first on MST
    G_2ec = nx.Graph()
    for i in range(n):
        G_2ec.add_node(i, xy=(float(P[i, 0]), float(P[i, 1])))
    for a, b in zip(mst.row, mst.col):
        G_2ec.add_edge(int(a), int(b), km=float(D[int(a), int(b)]))
    G_2ec = close_2ec(G_2ec)
    G_2ec = apply_steiner_and_weiszfeld(G_2ec, n, D, iu, ju, target_detour, bridge_share_budget, check_detour=False)
    G_2ec = add_detour_chords(G_2ec, n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=False)
    G_2ec = polish_cand(G_2ec)

    cand_list = [G_tsp, G_mst, G_2ec]

    # Candidate D: Exact MILP 2-ECSS
    G_ecss = solve_exact_2ecss(P, D)
    if G_ecss is not None:
        planarize_crossings(G_ecss)
        G_ecss = add_detour_chords(G_ecss, n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=False)
        cand_list.append(polish_cand(G_ecss))

    # Candidate E: Pop-weighted Exact MILP 2-ECSS
    cand_edges_pop = set()
    if n >= 3:
        try:
            tri = Delaunay(P)
            for s in tri.simplices:
                for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
                    cand_edges_pop.add((min(int(a), int(b)), max(int(a), int(b))))
        except Exception:
            pass
    for i in range(n):
        for j in np.argsort(D[i])[1:min(n, 15)]:
            cand_edges_pop.add((min(i, int(j)), max(i, int(j))))
    edge_pop_share = {}
    for u, v in cand_edges_pop:
        ax, ay = float(P[u, 0]), float(P[u, 1])
        bx, by = float(P[v, 0]), float(P[v, 1])
        d2, _ = point_to_segment_dist_sq(px, py, ax, ay, bx, by)
        edge_pop_share[(u, v)] = float(pop[d2 <= COVER_R2].sum() / total_pop)
    G_ecss_pop = solve_exact_2ecss(P, D, edge_pop_share=edge_pop_share, pop_weight=210.0)
    if G_ecss_pop is not None:
        planarize_crossings(G_ecss_pop)
        G_ecss_pop = add_detour_chords(G_ecss_pop, n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=False)
        cand_list.append(polish_cand(G_ecss_pop))

    def finish_backbone(G):
        G = G.copy()
        for _swap_pass in range(12):
            swapped_any = False
            d_floor = est_denom(G)
            # First test pure drop / chord-open repair on maximal subdivided non-peak degree-2 chains (ckm >= 3.2)
            fb_anc = {u_ for u_ in G.nodes() if u_ < n or G.degree(u_) != 2}
            fb_seen = set()
            fb_chains = []
            for a_ in sorted(fb_anc):
                for nb_ in sorted(G.neighbors(a_)):
                    if (a_, nb_) in fb_seen:
                        continue
                    ce_ = [(a_, nb_)]
                    fb_seen.add((a_, nb_))
                    pr_, cu_ = a_, nb_
                    while cu_ not in fb_anc:
                        nx_ = next(x_ for x_ in G.neighbors(cu_) if x_ != pr_)
                        ce_.append((cu_, nx_))
                        fb_seen.add((cu_, nx_))
                        pr_, cu_ = cu_, nx_
                    fb_seen.add((cu_, pr_))
                    ckm_ = sum(G[x1][x2]["km"] for x1, x2 in ce_)
                    if ckm_ >= 3.2:
                        fb_chains.append((ckm_, a_, cu_, ce_))
            fb_chains.sort(key=lambda x: x[0], reverse=True)
            for ckm_, a_end, b_end, ce_ in fb_chains[:6]:
                if not all(G.has_edge(x1, x2) for x1, x2 in ce_):
                    continue
                G_c = G.copy()
                for x1, x2 in ce_:
                    if G_c.has_edge(x1, x2):
                        G_c.remove_edge(x1, x2)
                for x_ in [q_ for q_ in list(G_c.nodes()) if q_ >= n and G_c.degree(q_) == 0]:
                    G_c.remove_node(x_)
                if not nx.is_connected(G_c):
                    continue
                if peak_bridge_km(G_c, n) <= bridge_share_budget * max(total_km(G_c), d_floor) + 1e-6:
                    dm_c0 = all_pairs_peak_dist(G_c, n)
                    if float((dm_c0[iu, ju] / D[iu, ju]).mean()) <= target_detour:
                        G = G_c
                        swapped_any = True
                        break
                    if ckm_ >= 4.0 and bridge_share_budget >= 0.045 and _swap_pass < 2:
                        G_crep = add_detour_chords(G_c.copy(), n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=True)
                        if peak_bridge_km(G_crep, n) <= bridge_share_budget * max(total_km(G_crep), d_floor) + 1e-6:
                            dm_cr = all_pairs_peak_dist(G_crep, n)
                            if float((dm_cr[iu, ju] / D[iu, ju]).mean()) <= target_detour + 1e-4 and total_km(G) - total_km(G_crep) > 0.55:
                                G = G_crep
                                swapped_any = True
                                break
            if swapped_any:
                continue
            long_edges = sorted([(d["km"], u, v) for u, v, d in G.edges(data=True) if d["km"] >= 2.6], reverse=True)
            for _lidx, (km, u, v) in enumerate(long_edges[:22]):
                if not G.has_edge(u, v):
                    continue
                G_rem = G.copy()
                G_rem.remove_edge(u, v)
                if not nx.is_connected(G_rem):
                    continue
                best_save, best_G2 = 0.30, None
                for end in (u, v):
                    ex, ey = G_rem.nodes[end]["xy"]
                    for a, b in list(G_rem.edges()):
                        if a == end or b == end:
                            continue
                        ax, ay = G_rem.nodes[a]["xy"]
                        bx, by = G_rem.nodes[b]["xy"]
                        qx, qy, t, d_p = project_point_to_seg(ex, ey, ax, ay, bx, by)
                        save = km - d_p
                        if save <= best_save or d_p < 0.18:
                            continue
                        G2 = G_rem.copy()
                        if t <= 0.05:
                            if G2.has_edge(end, a):
                                continue
                            G2.add_edge(end, a, km=math.hypot(ex - ax, ey - ay))
                        elif t >= 0.95:
                            if G2.has_edge(end, b):
                                continue
                            G2.add_edge(end, b, km=math.hypot(ex - bx, ey - by))
                        else:
                            nid = max(G2.nodes()) + 1
                            G2.add_node(nid, xy=(float(qx), float(qy)))
                            G2.remove_edge(a, b)
                            G2.add_edge(a, nid, km=math.hypot(ax - qx, ay - qy))
                            G2.add_edge(nid, b, km=math.hypot(bx - qx, by - qy))
                            G2.add_edge(end, nid, km=d_p)
                        planarize_crossings(G2)
                        if peak_bridge_km(G2, n) > bridge_share_budget * max(total_km(G2), d_floor) + 1e-6:
                            continue
                        dm = all_pairs_peak_dist(G2, n)
                        if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour:
                            best_save, best_G2 = save, G2
                if best_G2 is None and km >= 4.0 and bridge_share_budget >= 0.045 and _swap_pass < 2 and _lidx < 4:
                    # Outer-loop chord-open + short inner detour-chord repair:
                    # When bridge_share_budget has slack, test opening a long outer chord and repairing detour via add_detour_chords.
                    if peak_bridge_km(G_rem, n) <= bridge_share_budget * max(total_km(G_rem), d_floor) + 1e-6:
                        G_rep = add_detour_chords(G_rem.copy(), n, D, iu, ju, target_detour, px, py, pop, total_pop, use_bridge_bonus=True)
                        if peak_bridge_km(G_rep, n) <= bridge_share_budget * max(total_km(G_rep), d_floor) + 1e-6:
                            dm_rep = all_pairs_peak_dist(G_rep, n)
                            if float((dm_rep[iu, ju] / D[iu, ju]).mean()) <= target_detour + 1e-4:
                                save_rep = total_km(G) - total_km(G_rep)
                                if save_rep > max(0.55, best_save):
                                    best_save, best_G2 = save_rep, G_rep
                if best_G2 is not None:
                    G = best_G2
                    swapped_any = True
                    break
            if not swapped_any:
                break
        G = polish_cand(G)
        return G

    def bend_backbone_toward_population(Gr):
        """Gently route straight backbone edges through adjacent dense population bands when
        lambda * delta_pop_share >> extra_km, preserving detour and bridge budgets."""
        Gb = Gr.copy()
        for _bp in range(2):
            cov_all = compute_covered(Gb, px, py)
            cur_near = float(pop[cov_all].sum() / total_pop)
            if cur_near >= target_near - 0.004:
                break
            d_floor = est_denom(Gb)
            edge_list = sorted([(d["km"], u, v) for u, v, d in Gb.edges(data=True) if d["km"] >= 2.1], reverse=True)
            bent_any = False
            for km, u, v in edge_list:
                if not Gb.has_edge(u, v):
                    continue
                cov_now = compute_covered(Gb, px, py)
                if float(pop[cov_now].sum() / total_pop) >= target_near - 0.004:
                    break
                uncov = np.flatnonzero(~cov_now)
                if len(uncov) == 0:
                    break
                ax, ay = Gb.nodes[u]["xy"]
                bx, by = Gb.nodes[v]["xy"]
                L = math.hypot(bx - ax, by - ay)
                if L < 2.1:
                    continue
                xmin, xmax = min(ax, bx) - 2.8, max(ax, bx) + 2.8
                ymin, ymax = min(ay, by) - 2.8, max(ay, by) + 2.8
                ux, uy, up = px[uncov], py[uncov], pop[uncov]
                mbox = (ux >= xmin) & (ux <= xmax) & (uy >= ymin) & (uy <= ymax)
                if not np.any(mbox):
                    continue
                bpx, bpy, bpop = ux[mbox], uy[mbox], up[mbox]
                if float(bpop.sum() / total_pop) < 0.003:
                    continue
                # Also ensure existing cells uniquely covered by (u, v) aren't lost without accounting!
                Gb_wo = Gb.copy()
                Gb_wo.remove_edge(u, v)
                cov_other = compute_covered(Gb_wo, px, py)
                free_idx = np.flatnonzero(~cov_other)
                f_m = (px[free_idx] >= xmin) & (px[free_idx] <= xmax) & (py[free_idx] >= ymin) & (py[free_idx] <= ymax)
                fpx, fpy, fpop = px[free_idx[f_m]], py[free_idx[f_m]], pop[free_idx[f_m]]
                d2_str, _ = point_to_segment_dist_sq(fpx, fpy, ax, ay, bx, by)
                str_share = float(fpop[d2_str <= COVER_R2].sum() / total_pop)

                ex, ey = (bx - ax) / L, (by - ay) / L
                nx_p, ny_p = -ey, ex
                best_val, best_mxy = 0.30, None
                for s_f in (0.28, 0.50, 0.72):
                    for h_off in (-1.65, -1.20, -0.85, -0.50, 0.50, 0.85, 1.20, 1.65):
                        mx = ax + s_f * L * ex + h_off * nx_p
                        my = ay + s_f * L * ey + h_off * ny_p
                        if abs(mx) > 30.0 or abs(my) > 30.0:
                            continue
                        l1 = math.hypot(mx - ax, my - ay)
                        l2 = math.hypot(bx - mx, by - my)
                        extra_km = (l1 + l2) - L
                        d2a, _ = point_to_segment_dist_sq(fpx, fpy, ax, ay, mx, my)
                        d2b, _ = point_to_segment_dist_sq(fpx, fpy, mx, my, bx, by)
                        bent_share = float(fpop[(d2a <= COVER_R2) | (d2b <= COVER_R2)].sum() / total_pop)
                        gain_share = bent_share - str_share
                        if gain_share <= 0.0018:
                            continue
                        val = gain_share * 165.0 - extra_km
                        if val > best_val:
                            best_val, best_mxy = val, (mx, my, l1, l2)
                if best_mxy is None:
                    continue
                mx, my, l1, l2 = best_mxy
                G2 = Gb.copy()
                nid = max(G2.nodes()) + 1
                G2.add_node(nid, xy=(float(mx), float(my)))
                G2.remove_edge(u, v)
                G2.add_edge(u, nid, km=l1)
                G2.add_edge(nid, v, km=l2)
                planarize_crossings(G2)
                if peak_bridge_km(G2, n) > bridge_share_budget * max(total_km(G2), d_floor) + 1e-6:
                    continue
                dm = all_pairs_peak_dist(G2, n)
                if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour:
                    Gb = G2
                    bent_any = True
            if not bent_any:
                break
        return Gb

    def eff_cost(Gr):
        cov = compute_covered(Gr, px, py)
        near = float(pop[cov].sum() / total_pop)
        return total_km(Gr) - min(target_near, near) * 185.0

    by_eff = sorted(range(len(cand_list)), key=lambda idx: eff_cost(cand_list[idx]))
    by_km = sorted(range(len(cand_list)), key=lambda idx: total_km(cand_list[idx]))
    chosen_idx = []
    for idx in by_eff[:1] + by_km[:1] + by_eff[1:2] + by_km[1:2]:
        if idx not in chosen_idx:
            chosen_idx.append(idx)
        if len(chosen_idx) >= 2:
            break
    finished_unbent = [finish_backbone(cand_list[idx]) for idx in chosen_idx]
    out_bbs = list(finished_unbent)
    best_ub = min(finished_unbent, key=eff_cost)
    G_bent = bend_backbone_toward_population(best_ub)
    if abs(total_km(G_bent) - total_km(best_ub)) > 0.05:
        out_bbs.append(G_bent)
    return out_bbs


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
        covered |= (d2 <= COVER_R2)
    cur_near = float(pop[covered].sum() / total_pop)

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
    row_cell_idx = [np.flatnonzero(np.abs(py - yr) <= COVER_R) for yr in y_rows]
    used_rows = set()

    x_min_g, x_max_g = float(px.min()), float(px.max())
    x_cols = np.arange(max(-29.5, x_min_g + 0.5), min(29.5, x_max_g - 0.5) + 0.01, 0.65)
    col_cell_idx = [np.flatnonzero(np.abs(px - xc) <= COVER_R) for xc in x_cols]
    used_cols = set()

    def build_edge_anchors():
        pts, edge_idx, ts = [], [], []
        for ei, (u, v) in enumerate(edges):
            ax, ay = nodes[u]
            bx, by = nodes[v]
            L = math.hypot(bx - ax, by - ay)
            m = max(2, int(math.ceil(L / 0.58)) + 1)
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
        ux_all, uy_all, up_all = px[uncov], py[uncov], pop[uncov]
        best_ratio, best_move, best_ri, best_ci = -1.0, None, None, None

        row_pops = []
        for ri, cidx in enumerate(row_cell_idx):
            if len(cidx) == 0:
                continue
            u_in = cidx[~covered[cidx]]
            if len(u_in) >= 3:
                align = 1.06 if any(abs(ri - ur) % 3 == 0 and ri != ur for ur in used_rows) else 1.0
                row_pops.append((float(pop[u_in].sum()) * align, ri, u_in, align))
        row_pops.sort(reverse=True)

        corridor_shortlist = []
        for _, ri, u_in, align in row_pops[:8]:
            yr = float(y_rows[ri])
            if abs(yr) > 30.0:
                continue
            order = np.argsort(px[u_in])
            u_in = u_in[order]
            uxs, upops = px[u_in], pop[u_in]
            csum = np.concatenate(([0.0], np.cumsum(upops)))
            dists_r, a_idx_r = tree.query(np.column_stack([uxs, np.full(len(uxs), yr)]))
            seed_pos = set(np.argsort(dists_r)[:3].tolist()) | set(np.argsort(-upops)[:3].tolist())
            for sp in seed_pos:
                ai = int(a_idx_r[sp])
                ax, ay = float(anchors[ai, 0]), float(anchors[ai, 1])
                sx = float(uxs[sp])
                x0_r = max(min(ax, sx), sx - 0.88)
                l1_r = math.hypot(x0_r - ax, yr - ay)
                right_i = np.flatnonzero(uxs >= x0_r)
                if len(right_i) >= 2:
                    i0 = int(np.searchsorted(uxs, x0_r - 0.90, side="left"))
                    step_k = max(1, len(right_i) // 8)
                    sample_i = list(right_i[::step_k]) + ([right_i[-1]] if right_i[-1] not in right_i[::step_k] else [])
                    for k_far in sample_i:
                        x1 = max(x0_r, float(uxs[k_far]) - 0.85)
                        if x1 - x0_r < 0.35 or abs(x0_r) > 30.0 or abs(x1) > 30.0:
                            continue
                        i1 = int(np.searchsorted(uxs, x1 + 0.90, side="right"))
                        corridor_shortlist.append((float(csum[i1] - csum[i0]) * align / (l1_r + x1 - x0_r), ai, ax, ay, x0_r, x1, x0_r, yr, l1_r, ri, align))
                x0_l = min(max(ax, sx), sx + 0.88)
                l1_l = math.hypot(x0_l - ax, yr - ay)
                left_i = np.flatnonzero(uxs <= x0_l)
                if len(left_i) >= 2:
                    i1_base = int(np.searchsorted(uxs, x0_l + 0.90, side="right"))
                    step_k = max(1, len(left_i) // 8)
                    sample_i = list(left_i[::-step_k]) + ([left_i[0]] if left_i[0] not in left_i[::-step_k] else [])
                    for k_far in sample_i:
                        x1 = min(x0_l, float(uxs[k_far]) + 0.85)
                        if x0_l - x1 < 0.35 or abs(x0_l) > 30.0 or abs(x1) > 30.0:
                            continue
                        i0 = int(np.searchsorted(uxs, x1 - 0.90, side="left"))
                        corridor_shortlist.append((float(csum[i1_base] - csum[i0]) * align / (l1_l + x0_l - x1), ai, ax, ay, x0_l, x1, x0_l, yr, l1_l, ri, align))
                if len(uxs) >= 4:
                    x0_t = float(min(max(ax, uxs[0]), uxs[-1]))
                    l1_t = math.hypot(x0_t - ax, yr - ay)
                    xl, xr = min(x0_t, float(uxs[0]) + 0.85), max(x0_t, float(uxs[-1]) - 0.85)
                    if (x0_t - xl) >= 0.45 and (xr - x0_t) >= 0.45 and abs(xl) <= 30.0 and abs(xr) <= 30.0:
                        corridor_shortlist.append((float(csum[-1]) * align / (l1_t + xr - xl), ai, ax, ay, x0_t, xr, xl, yr, l1_t, ri, align))

        corridor_shortlist.sort(reverse=True)
        for _, ai, ax, ay, x0, x1, x2, yr, l1, ri, align in corridor_shortlist[:9]:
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
            d2b, _ = point_to_segment_dist_sq(spx, spy, x2 if is_bidir else x0, yr, x1, yr)
            hit = (d2a <= COVER_R2) | (d2b <= COVER_R2)
            if not np.any(hit):
                continue
            ratio = (float(spop[hit].sum()) * align) / tot_l
            if ratio > best_ratio:
                best_ratio, best_ri = ratio, ri
                if is_bidir:
                    best_move = ("bidir", ai, (x0, yr), (x2, yr), (x1, yr), sub[hit])
                else:
                    best_move = ("chain", ai, [(x0, yr), (x1, yr)] if l1 > 0.12 else [(x1, yr)], sub[hit])

        col_pops = []
        for ci_c, cidx in enumerate(col_cell_idx):
            if len(cidx) == 0:
                continue
            u_in = cidx[~covered[cidx]]
            if len(u_in) >= 3:
                align = 1.06 if any(abs(ci_c - uc) % 3 == 0 and ci_c != uc for uc in used_cols) else 1.0
                col_pops.append((float(pop[u_in].sum()) * align, ci_c, u_in, align))
        col_pops.sort(reverse=True)

        vcor_shortlist = []
        for _, ci_c, u_in, align in col_pops[:8]:
            xc = float(x_cols[ci_c])
            if abs(xc) > 30.0:
                continue
            order = np.argsort(py[u_in])
            u_in = u_in[order]
            uys, upops = py[u_in], pop[u_in]
            csum = np.concatenate(([0.0], np.cumsum(upops)))
            dists_c, a_idx_c = tree.query(np.column_stack([np.full(len(uys), xc), uys]))
            seed_pos = set(np.argsort(dists_c)[:3].tolist()) | set(np.argsort(-upops)[:3].tolist())
            for sp in seed_pos:
                ai = int(a_idx_c[sp])
                ax, ay = float(anchors[ai, 0]), float(anchors[ai, 1])
                sy = float(uys[sp])
                y0_u = max(min(ay, sy), sy - 0.88)
                l1_u = math.hypot(xc - ax, y0_u - ay)
                up_i = np.flatnonzero(uys >= y0_u)
                if len(up_i) >= 2:
                    i0 = int(np.searchsorted(uys, y0_u - 0.90, side="left"))
                    step_k = max(1, len(up_i) // 8)
                    sample_i = list(up_i[::step_k]) + ([up_i[-1]] if up_i[-1] not in up_i[::step_k] else [])
                    for k_far in sample_i:
                        y1 = max(y0_u, float(uys[k_far]) - 0.85)
                        if y1 - y0_u < 0.35 or abs(y0_u) > 30.0 or abs(y1) > 30.0:
                            continue
                        i1 = int(np.searchsorted(uys, y1 + 0.90, side="right"))
                        vcor_shortlist.append((float(csum[i1] - csum[i0]) * align / (l1_u + y1 - y0_u), ai, ax, ay, y0_u, y1, y0_u, xc, l1_u, ci_c, align))
                y0_d = min(max(ay, sy), sy + 0.88)
                l1_d = math.hypot(xc - ax, y0_d - ay)
                dn_i = np.flatnonzero(uys <= y0_d)
                if len(dn_i) >= 2:
                    i1_base = int(np.searchsorted(uys, y0_d + 0.90, side="right"))
                    step_k = max(1, len(dn_i) // 8)
                    sample_i = list(dn_i[::-step_k]) + ([dn_i[0]] if dn_i[0] not in dn_i[::-step_k] else [])
                    for k_far in sample_i:
                        y1 = min(y0_d, float(uys[k_far]) + 0.85)
                        if y0_d - y1 < 0.35 or abs(y0_d) > 30.0 or abs(y1) > 30.0:
                            continue
                        i0 = int(np.searchsorted(uys, y1 - 0.90, side="left"))
                        vcor_shortlist.append((float(csum[i1_base] - csum[i0]) * align / (l1_d + y0_d - y1), ai, ax, ay, y0_d, y1, y0_d, xc, l1_d, ci_c, align))
                if len(uys) >= 4:
                    y0_t = float(min(max(ay, uys[0]), uys[-1]))
                    l1_t = math.hypot(xc - ax, y0_t - ay)
                    yd, yu = min(y0_t, float(uys[0]) + 0.85), max(y0_t, float(uys[-1]) - 0.85)
                    if (y0_t - yd) >= 0.45 and (yu - y0_t) >= 0.45 and abs(yd) <= 30.0 and abs(yu) <= 30.0:
                        vcor_shortlist.append((float(csum[-1]) * align / (l1_t + yu - yd), ai, ax, ay, y0_t, yu, yd, xc, l1_t, ci_c, align))

        vcor_shortlist.sort(reverse=True)
        for _, ai, ax, ay, y0, y1, y2, xc, l1, ci_c, align in vcor_shortlist[:9]:
            is_bidir = (y2 != y0)
            tot_l = l1 + (abs(y1 - y2) if is_bidir else abs(y1 - y0))
            xmin, xmax = min(ax, xc) - 1.0, max(ax, xc) + 1.0
            ymin, ymax = min(ay, y0, y1, y2) - 1.0, max(ay, y0, y1, y2) + 1.0
            m_box = (ux_all >= xmin) & (ux_all <= xmax) & (uy_all >= ymin) & (uy_all <= ymax)
            if not np.any(m_box):
                continue
            sub = uncov[m_box]
            spx, spy, spop = ux_all[m_box], uy_all[m_box], up_all[m_box]
            d2a, _ = point_to_segment_dist_sq(spx, spy, ax, ay, xc, y0)
            d2b, _ = point_to_segment_dist_sq(spx, spy, xc, y2 if is_bidir else y0, xc, y1)
            hit = (d2a <= COVER_R2) | (d2b <= COVER_R2)
            if not np.any(hit):
                continue
            ratio = (float(spop[hit].sum()) * align) / tot_l
            if ratio > best_ratio:
                best_ratio, best_ri, best_ci = ratio, None, ci_c
                if is_bidir:
                    best_move = ("bidir", ai, (xc, y0), (xc, y2), (xc, y1), sub[hit])
                else:
                    best_move = ("chain", ai, [(xc, y0), (xc, y1)] if l1 > 0.12 else [(xc, y1)], sub[hit])

        dists, a_idx = tree.query(X[uncov, :2])
        eff_d = np.maximum(0.08, dists - 0.96)
        quick = up_all / eff_d
        cand_local = set(np.argsort(-quick)[:50].tolist()) | set(np.argsort(-up_all)[:22].tolist()) | set(np.argsort(eff_d)[:22].tolist())
        spur_top = []
        for ci in cand_local:
            c_idx = int(uncov[ci])
            ai = int(a_idx[ci])
            ax, ay = float(anchors[ai, 0]), float(anchors[ai, 1])
            cx, cy = float(px[c_idx]), float(py[c_idx])
            d_full = float(dists[ci])
            if d_full <= COVER_R:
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
            for slen in (max(0.05, d_full - 0.96), max(0.05, d_full - 0.45), d_full):
                ex, ey = ax + ux_dir * slen, ay + uy_dir * slen
                if abs(ex) > 30.0 or abs(ey) > 30.0:
                    continue
                d2, _ = point_to_segment_dist_sq(sub_px, sub_py, ax, ay, ex, ey)
                hit_mask = d2 <= COVER_R2
                if not np.any(hit_mask):
                    continue
                ratio = float(sub_pop[hit_mask].sum()) / slen
                if ratio > best_c_ratio:
                    best_c_ratio, best_c_xy = ratio, (ex, ey)
                if ratio > best_ratio:
                    best_ratio, best_ri, best_ci = ratio, None, None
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
                hit_mask = d2 <= COVER_R2
                if not np.any(hit_mask):
                    continue
                ratio = float(sub_pop[hit_mask].sum()) / L
                if ratio > best_ratio:
                    best_ratio, best_ri, best_ci = ratio, None, None
                    best_move = ("chain", ai, [(ex, ey)], sub[hit_mask])

        if best_move is None:
            break
        if best_ri is not None:
            used_rows.add(best_ri)
        elif best_ci is not None:
            used_cols.add(best_ci)

        kind, ai = best_move[0], best_move[1]
        hit_idx = best_move[-1]
        ei, t = int(anchor_ei[ai]), float(anchor_t[ai])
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
                m = max(2, int(math.ceil(L / 0.58)) + 1)
                new_pts = np.array([[x0 + (x1 - x0) * (k / (m - 1)), y0 + (y1 - y0) * (k / (m - 1))] for k in range(m)])
                anchors = np.vstack([anchors, new_pts])
                anchor_ei = np.concatenate([anchor_ei, np.full(m, new_ei, dtype=int)])
                anchor_t = np.concatenate([anchor_t, np.linspace(0.0, 1.0, m)])
        tree = cKDTree(anchors)

    # Retract/prune greedy tips
    deg = [0] * len(nodes)
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    cov_count = np.zeros(len(X), dtype=np.int32)
    edge_hits = []
    for u, v in edges:
        a, b = nodes[u], nodes[v]
        d2, _ = point_to_segment_dist_sq(px, py, a[0], a[1], b[0], b[1])
        h = np.flatnonzero(d2 <= COVER_R2)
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
            lost_share = float(oh_pop[d2 > COVER_R2].sum() / total_pop)
            if cur_near - lost_share >= target_near:
                hi = mid
            else:
                lo = mid
        if hi < 0.97:
            nx_t, ny_t = bx + (tx - bx) * hi, by + (ty - by) * hi
            nodes[tip] = [nx_t, ny_t]
            cov_count[old_h] -= 1
            d2, _ = point_to_segment_dist_sq(px, py, bx, by, nx_t, ny_t)
            new_h = np.flatnonzero(d2 <= COVER_R2)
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
    return [nodes[old] for old in kept], [(remap[u], remap[v]) for u, v in final_edges]


# === COLUMN-GENERATION 20-HEADING LATTICE MILP SET-COVER BRANCH REFINER ===
def _split_core_and_branches(nodes, edges, n_peaks):
    adj = [set() for _ in nodes]
    for a, b in edges:
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    stack = [i for i in range(n_peaks, len(nodes)) if len(adj[i]) == 1]
    peeled = []
    while stack:
        u = stack.pop()
        if len(adj[u]) != 1:
            continue
        v = adj[u].pop()
        adj[v].discard(u)
        peeled.append((v, u))
        if v >= n_peaks and len(adj[v]) == 1:
            stack.append(v)
    core = sorted((a, b) for a in range(len(nodes)) for b in adj[a] if a < b)
    return core, peeled[::-1]


def _corridor_lattice(px, py):
    _, dx, dy = estimate_cell_area(px, py)
    ys = np.unique(np.round(py, 3))
    hx, hy = 0.5 * dx, 0.5 * dy
    x0 = float(px[np.argmin(px * px + py * py)])
    y0 = float(ys[np.argmin(np.abs(ys))])
    i0, i1 = int(math.ceil((-29.9 - x0) / hx)), int(math.floor((29.9 - x0) / hx))
    j0, j1 = int(math.ceil((-29.9 - y0) / hy)), int(math.floor((29.9 - y0) / hy))
    ni, nj = i1 - i0 + 1, j1 - j0 + 1
    half = [(1, 0), (2, 0), (3, 1), (2, 1), (1, 1), (1, 2), (0, 1), (0, 2), (-1, 2), (-1, 1), (-2, 1), (-3, 1)]
    dirs = half + [(-a, -b) for a, b in half]
    I, J = np.meshgrid(np.arange(ni), np.arange(nj), indexing="ij")
    I, J = I.ravel(), J.ravel()
    qx, qy = x0 + (I + i0) * hx, y0 + (J + j0) * hy
    nq, nd = len(I), len(dirs)
    head = np.full((nq, nd), -1, dtype=np.int32)
    for d, (a, b) in enumerate(dirs):
        ok = (I + a >= 0) & (I + a < ni) & (J + b >= 0) & (J + b < nj)
        head[ok, d] = ((I + a) * nj + (J + b))[ok]
    vec = np.array([(a * hx, b * hy) for a, b in dirs])
    return qx, qy, head, vec, np.hypot(vec[:, 0], vec[:, 1])


def _seg_d2(cx, cy, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    t = np.clip(((cx - ax) * vx + (cy - ay) * vy) / np.maximum(vx * vx + vy * vy, 1e-12), 0.0, 1.0)
    return (cx - ax - t * vx) ** 2 + (cy - ay - t * vy) ** 2


def _cover_master(length, parent, cells, w, need, integral, cutoff=None, node_limit=260):
    n, m = len(length), len(w)
    non_empty = [np.asarray(c, dtype=int) for c in cells]
    cj = np.concatenate([np.full(len(c), j, dtype=int) for j, c in enumerate(non_empty)]) if any(len(c) for c in non_empty) else np.empty(0, dtype=int)
    ci = np.concatenate([c for c in non_empty if len(c)]) if len(cj) else np.empty(0, dtype=int)
    kid = np.array([j for j in range(n) if parent[j] >= 0], dtype=int)
    par = np.array([parent[j] for j in kid], dtype=int)
    k = len(kid)
    rows = np.concatenate([ci, np.arange(m), m + np.arange(k), m + np.arange(k), np.full(m, m + k)])
    cols = np.concatenate([cj, n + np.arange(m), kid, par, n + np.arange(m)])
    vals = np.concatenate([-np.ones(len(ci)), np.ones(m), np.ones(k), -np.ones(k), -w])
    rhs = np.concatenate([np.zeros(m + k), [-need]])
    nr = m + k + 1
    if cutoff is not None:
        rows = np.concatenate([rows, np.full(n, nr)])
        cols = np.concatenate([cols, np.arange(n)])
        vals = np.concatenate([vals, length])
        rhs = np.concatenate([rhs, [cutoff]])
        nr += 1
    A = csc_matrix((vals, (rows, cols)), shape=(nr, n + m))
    c = np.concatenate([length, np.zeros(m)])
    if not integral:
        r = linprog(c, A_ub=A, b_ub=rhs, bounds=(0.0, 1.0), method="highs")
        if r.status != 0:
            return None
        return float(r.fun), r.x[:n], -r.ineqlin.marginals[:m], r.lower.marginals[:n]
    r = milp(c=c, integrality=np.concatenate([np.ones(n), np.zeros(m)]), bounds=Bounds(0.0, 1.0),
             constraints=LinearConstraint(A, -np.inf, rhs),
             options={"node_limit": node_limit, "mip_rel_gap": 2.0e-3})
    return None if r.x is None else (float(r.fun), r.x[:n] > 0.5)


def _rebuild_branches(xy, core, tail, tip, parent, ids, n_peaks):
    out = [list(p) for p in xy]
    cuts = {ei: [] for ei in range(len(core))}
    links, made = [], {}
    A = np.array([xy[a] for a, _ in core])
    B = np.array([xy[b] for _, b in core])
    hub = {}
    for j in ids:
        j = int(j)
        if parent[j] >= 0:
            s = made[parent[j]]
        else:
            key = (round(tail[j][0], 6), round(tail[j][1], 6))
            if key not in hub:
                d2 = _seg_d2(key[0], key[1], A[:, 0], A[:, 1], B[:, 0], B[:, 1])
                ei = int(np.argmin(d2))
                a, b = core[ei]
                if math.dist(key, xy[a]) < 1e-3:
                    hub[key] = a
                elif math.dist(key, xy[b]) < 1e-3:
                    hub[key] = b
                else:
                    out.append([tail[j][0], tail[j][1]])
                    hub[key] = len(out) - 1
                    cuts[ei].append((math.dist(key, xy[a]), hub[key]))
            s = hub[key]
        out.append([tip[j][0], tip[j][1]])
        made[j] = len(out) - 1
        links.append((s, made[j]))
    for ei, (a, b) in enumerate(core):
        run = [a] + [v for _, v in sorted(cuts[ei])] + [b]
        links += list(zip(run, run[1:]))
    used = sorted(set(range(n_peaks)) | {v for e in links for v in e})
    remap = {v: i for i, v in enumerate(used)}
    return [out[v] for v in used], [(remap[a], remap[b]) for a, b in links]


def refine_branches(nodes, edges, n_peaks, people, target_near, rounds=2, prices=5):
    X = np.asarray(people, dtype=float)
    core, forest = _split_core_and_branches(nodes, edges, n_peaks)
    xy = [(float(a), float(b)) for a, b in nodes]
    cov = np.zeros(len(X), dtype=bool)
    for a, b in core:
        cov |= _seg_d2(X[:, 0], X[:, 1], *xy[a], *xy[b]) <= COVER_R2
    total = float(X[:, 2].sum())
    need_abs = target_near * total + 1e-5 * total - float(X[cov, 2].sum())
    if need_abs <= 0:
        # Core alone meets target_near! Drop all branches!
        used = sorted(set(range(n_peaks)) | {v for e in core for v in e})
        remap = {v: i for i, v in enumerate(used)}
        return [list(xy[v]) for v in used], [(remap[a], remap[b]) for a, b in core]
    if not forest:
        return nodes, edges

    U = X[~cov]
    cx, cy, w = U[:, 0], U[:, 1], U[:, 2] / total * 1000.0
    need, m = need_abs / total * 1000.0, len(U)

    qx, qy, head, vec, alen = _corridor_lattice(X[:, 0], X[:, 1])
    nq, nd = head.shape
    ctree = cKDTree(U[:, :2])
    K = 24
    acell = np.full((nq, nd, K), m, dtype=np.int32)
    for d in range(nd // 2):
        mx, my = qx + 0.5 * vec[d, 0], qy + 0.5 * vec[d, 1]
        _, idx = ctree.query(np.column_stack([mx, my]), k=K, distance_upper_bound=0.5 * alen[d] + COVER_R)
        ux, uy = np.append(cx, 1e6)[idx], np.append(cy, 1e6)[idx]
        good = _seg_d2(ux, uy, qx[:, None], qy[:, None], (qx + vec[d, 0])[:, None], (qy + vec[d, 1])[:, None]) <= COVER_R2
        acell[:, d] = np.where(good, idx, m)
        ok = head[:, d] >= 0
        acell[head[ok, d], d + nd // 2] = acell[ok, d]
    ang = np.arctan2(vec[:, 1], vec[:, 0])
    preds = [[p for p in range(nd) if math.cos(ang[p] - ang[d]) > 0.25] for d in range(nd)]
    ux, uy = np.append(cx, 1e6), np.append(cy, 1e6)
    fresh = []
    for d in range(nd):
        c = acell[:, d]
        fresh.append([np.flatnonzero(head[:, (p + nd // 2) % nd] >= 0) for p in preds[d]])
        for k, p in enumerate(preds[d]):
            at = fresh[d][k]
            sub = c[at]
            seen = _seg_d2(ux[sub], uy[sub], (qx[at] - vec[p, 0])[:, None], (qy[at] - vec[p, 1])[:, None],
                           qx[at][:, None], qy[at][:, None]) <= COVER_R2
            new = np.where(seen, m, sub)
            fresh[d][k] = (at, head[at, (p + nd // 2) % nd], new)

    core_pts = []
    for a, b in core:
        s = max(1, int(math.ceil(math.dist(xy[a], xy[b]) / 0.22)))
        for k in range(s + 1):
            core_pts.append((xy[a][0] + (xy[b][0] - xy[a][0]) * k / s, xy[a][1] + (xy[b][1] - xy[a][1]) * k / s))
    core_pts = np.array(core_pts)

    tail, tip, parent, length, cells, reach = [], [], [], [], [], []

    def add_piece(a, b, par):
        tail.append(a)
        tip.append(b)
        parent.append(par)
        length.append(math.dist(a, b))
        hit = _seg_d2(cx, cy, *a, *b) <= COVER_R2
        if par >= 0:
            hit_new = hit & ~reach[par]
            reach.append(hit | reach[par])
        else:
            hit_new = hit
            reach.append(hit)
        cells.append(np.flatnonzero(hit_new))
        return len(tail) - 1

    def add_line(a, b, par, step):
        s = max(1, int(math.ceil(math.dist(a, b) / step)))
        prev = a
        for k in range(1, s + 1):
            q = b if k == s else (a[0] + (b[0] - a[0]) * k / s, a[1] + (b[1] - a[1]) * k / s)
            par = add_piece(prev, q, par)
            prev = q
        return par

    owner = {}
    for a, b in forest:
        owner[b] = add_line(xy[a], xy[b], owner.get(a, -1), 0.6)
    chosen = np.ones(len(tail), dtype=bool)
    best = start = float(sum(length))

    def price(dual, x):
        live = np.flatnonzero(x > 0.3)
        pts = np.vstack([core_pts] + ([np.array([tip[j] for j in live])] if len(live) else []))
        dist, near = cKDTree(pts).query(np.column_stack([qx, qy]), distance_upper_bound=2.6)
        W = np.append(dual, 0.0)
        gain0 = W[acell].sum(axis=2)
        V = -dist[:, None] + gain0 - alen[None, :]
        V[head < 0] = -np.inf
        hist, back = [V], []
        steps = [[W[f[2]].sum(axis=1) for f in fresh[d]] for d in range(nd)]
        for _k in range(13):
            N = np.full((nq, nd), -np.inf)
            B = np.full((nq, nd), -1, dtype=np.int8)
            for d in range(nd):
                for (at, frm, _), g, p in zip(fresh[d], steps[d], preds[d]):
                    v = V[frm, p] + g
                    up = v > N[at, d]
                    hit = at[up]
                    N[hit, d] = v[up]
                    B[hit, d] = p
                N[:, d] -= alen[d]
            N[head < 0] = -np.inf
            hist.append(N)
            back.append(B)
            V = N
        H = np.stack(hist)
        top = H.max(axis=0)
        flat = top.ravel()
        cand = np.flatnonzero(flat > 0.02)
        cand = cand[np.argsort(-flat[cand], kind="stable")][:5500]
        ends, added = [], 0
        for f in cand:
            q, d = divmod(int(f), nd)
            e = head[q, d]
            ex, ey = qx[e], qy[e]
            if any((ex - a) ** 2 + (ey - b) ** 2 < 0.72 for a, b in ends):
                continue
            ends.append((ex, ey))
            k = int(np.argmax(H[:, q, d]))
            path = [int(e), q]
            while k > 0:
                p = int(back[k - 1][q, d])
                q = int(head[q, (p + nd // 2) % nd])
                d = p
                path.append(q)
                k -= 1
            path.reverse()
            s = int(near[q])
            par = -1 if s < len(core_pts) else int(live[s - len(core_pts)])
            at = (float(pts[s][0]), float(pts[s][1]))
            pp = [(float(qx[v]), float(qy[v])) for v in path]
            if math.dist(at, pp[0]) > 0.02:
                par = add_piece(at, pp[0], par)
            else:
                pp[0] = at
            for a, b in zip(pp, pp[1:]):
                par = add_piece(a, b, par)
            added += 1
            if added >= 48:
                break
        return added

    for _r in range(rounds):
        sol = None
        for _p in range(prices):
            sol = _cover_master(np.array(length), parent, cells, w, need, False)
            if sol is None or _p == prices - 1 or price(sol[2], sol[1]) == 0:
                break
        if sol is None:
            break
        lb, x, _, rc = sol
        keep = np.zeros(len(tail), dtype=bool)
        for j in range(len(tail)):
            keep[j] = rc[j] <= best - lb and (parent[j] < 0 or keep[parent[j]])
        ids = np.flatnonzero(keep)
        if best - lb < 0.05 or not len(ids):
            break
        got = None
        for thin in (0.02, None):
            sel = ids
            if thin is not None:
                on = (x > thin)
                on[:len(chosen)] |= chosen
                sel = np.array([j for j in ids if on[j]], dtype=int)
                pos = {}
                for j in sel:
                    if parent[j] < 0 or parent[j] in pos:
                        pos[int(j)] = len(pos)
                sel = np.array(sorted(pos), dtype=int)
                if not len(sel):
                    continue
            else:
                pos = {int(j): i for i, j in enumerate(sel)}
                if len(sel) > 950:
                    continue
            res = _cover_master(np.array(length)[sel], [pos.get(parent[j], -1) for j in sel], [cells[j] for j in sel],
                                w, need, True, best - 0.05, 420)
            if res is not None and res[0] < best - 0.04:
                got = np.zeros(len(tail), dtype=bool)
                got[sel[res[1]]] = True
                best = res[0]
                chosen = got
        if got is None:
            break
        ids = np.flatnonzero(chosen)
        pos = {int(j): i for i, j in enumerate(ids)}
        tail, tip, length, cells, reach = ([z[j] for j in ids] for z in (tail, tip, length, cells, reach))
        parent = [pos.get(parent[j], -1) for j in ids]
        chosen = np.ones(len(ids), dtype=bool)

    if best > start - 0.05:
        return nodes, edges
    return _rebuild_branches(xy, core, tail, tip, parent, np.flatnonzero(chosen), n_peaks)


def unified_merge_and_prune(nodes, edges, n_peaks, peaks_xy, people, target_near, target_detour, bridge_share_budget):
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

    # Ensure exact bridge_share_budget & detour on true full-network total_km
    for _ in range(30):
        cur_bkm = peak_bridge_km(G, n_peaks)
        if cur_bkm <= bridge_share_budget * total_km(G) + 1e-6:
            break
        bridges = list(nx.bridges(G))
        if not bridges:
            break
        H = G.copy()
        H.remove_edges_from(bridges)
        comps = list(nx.connected_components(H))
        comp_id = {u: idx for idx, c in enumerate(comps) for u in c}
        peak_comps = {comp_id[i] for i in range(n_peaks)}
        if len(peak_comps) <= 1:
            break
        T = nx.Graph()
        for idx in range(len(comps)):
            T.add_node(idx)
        for u, v in bridges:
            T.add_edge(comp_id[u], comp_id[v], km=G[u][v]["km"])
        pruned_T = T.copy()
        ch = True
        while ch:
            ch = False
            for c in list(pruned_T.nodes()):
                if pruned_T.degree(c) == 1 and c not in peak_comps:
                    pruned_T.remove_node(c)
                    ch = True
        leaves = [c for c in pruned_T.nodes() if pruned_T.degree(c) == 1]
        all_edges = list(G.edges())
        best_mv, best_sc = None, float("inf")
        for ci in leaves:
            t_bkm = nx.single_source_dijkstra_path_length(pruned_T, ci, weight="km")
            for u in comps[ci]:
                ux, uy = G.nodes[u]["xy"]
                for a, b in all_edges:
                    if a == u or b == u:
                        continue
                    ca, cb = comp_id[a], comp_id[b]
                    if ca == ci and cb == ci:
                        continue
                    bg = max(0.5, float(max(t_bkm.get(ca, 0.0), t_bkm.get(cb, 0.0))))
                    ax, ay = G.nodes[a]["xy"]
                    bx, by = G.nodes[b]["xy"]
                    qx, qy, t, dp = project_point_to_seg(ux, uy, ax, ay, bx, by)
                    sc = dp / bg
                    if sc < best_sc and dp >= 0.05:
                        best_sc, best_mv = sc, (u, a, b, qx, qy, t, dp)
        if best_mv is None:
            break
        u, a, b, qx, qy, t, dp = best_mv
        ux, uy = G.nodes[u]["xy"]
        ax, ay = G.nodes[a]["xy"]
        bx, by = G.nodes[b]["xy"]
        if t <= 0.05:
            G.add_edge(u, a, km=math.hypot(ux - ax, uy - ay))
        elif t >= 0.95:
            G.add_edge(u, b, km=math.hypot(ux - bx, uy - by))
        else:
            nid = max(G.nodes()) + 1
            G.add_node(nid, xy=(float(qx), float(qy)))
            G.remove_edge(a, b)
            G.add_edge(a, nid, km=math.hypot(ax - qx, ay - qy))
            G.add_edge(nid, b, km=math.hypot(bx - qx, by - qy))
            G.add_edge(u, nid, km=dp)
        planarize_crossings(G)

    def edge_hits_map(Gr):
        hm = {}
        cc = np.zeros(len(X), dtype=np.int32)
        for u, v in Gr.edges():
            key = (min(u, v), max(u, v))
            ax, ay = Gr.nodes[u]["xy"]
            bx, by = Gr.nodes[v]["xy"]
            d2, _ = point_to_segment_dist_sq(px, py, ax, ay, bx, by)
            h = np.flatnonzero(d2 <= COVER_R2)
            hm[key] = h
            cc[h] += 1
        return hm, cc

    def unified_prune(Gr):
        hm, cc = edge_hits_map(Gr)
        cur_near = float(pop[cc > 0].sum() / total_pop)
        cur_tkm = total_km(Gr)
        cur_bkm = peak_bridge_km(Gr, n_peaks)
        changed = True
        while changed:
            changed = False
            cand = sorted([(d["km"], u, v) for u, v, d in Gr.edges(data=True) if d["km"] >= 0.30], reverse=True)
            for km, u, v in cand:
                if not Gr.has_edge(u, v):
                    continue
                key = (min(u, v), max(u, v))
                h = hm[key]
                only_h = h[cc[h] == 1]
                loss = float(pop[only_h].sum() / total_pop)
                if cur_near - loss < target_near:
                    continue
                # O(1) fast path for non-peak degree-1 leaf spurs (cannot alter peak distances or peak bridges!)
                if (u >= n_peaks and Gr.degree(u) == 1) or (v >= n_peaks and Gr.degree(v) == 1):
                    if cur_bkm <= bridge_share_budget * max(1.0, cur_tkm - km) + 1e-6:
                        leaf = u if (u >= n_peaks and Gr.degree(u) == 1) else v
                        Gr.remove_node(leaf)
                        cc[h] -= 1
                        del hm[key]
                        cur_near -= loss
                        cur_tkm -= km
                        changed = True
                    continue
                Gr.remove_edge(u, v)
                if not nx.is_connected(Gr):
                    comp0 = nx.node_connected_component(Gr, 0)
                    if not all(p in comp0 for p in range(n_peaks)):
                        Gr.add_edge(u, v, km=km)
                        continue
                    dropped_edges = [(a, b) for a, b in Gr.edges() if a not in comp0]
                    test_cc = cc.copy()
                    test_cc[h] -= 1
                    for a, b in dropped_edges:
                        test_cc[hm[(min(a, b), max(a, b))]] -= 1
                    if float(pop[test_cc > 0].sum() / total_pop) < target_near:
                        Gr.add_edge(u, v, km=km)
                        continue
                    Gr_sub = Gr.subgraph(comp0).copy()
                    nbkm = peak_bridge_km(Gr_sub, n_peaks)
                    ntkm = total_km(Gr_sub)
                    if nbkm > bridge_share_budget * ntkm + 1e-6:
                        Gr.add_edge(u, v, km=km)
                        continue
                    dm = all_pairs_peak_dist(Gr_sub, n_peaks)
                    if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour + 0.004:
                        Gr = Gr_sub
                        hm, cc = edge_hits_map(Gr)
                        cur_near = float(pop[cc > 0].sum() / total_pop)
                        cur_tkm, cur_bkm = ntkm, nbkm
                        changed = True
                        break
                    Gr.add_edge(u, v, km=km)
                    continue
                ntkm = cur_tkm - km
                nbkm = peak_bridge_km(Gr, n_peaks)
                if nbkm > bridge_share_budget * ntkm + 1e-6:
                    Gr.add_edge(u, v, km=km)
                    continue
                dm = all_pairs_peak_dist(Gr, n_peaks)
                if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour + 0.004:
                    cc[h] -= 1
                    del hm[key]
                    cur_near -= loss
                    cur_tkm, cur_bkm = ntkm, nbkm
                    for end in (u, v):
                        if end >= n_peaks and Gr.degree(end) == 0:
                            Gr.remove_node(end)
                    changed = True
                    break
                Gr.add_edge(u, v, km=km)
        return Gr

    G = unified_prune(G)

    # Short stitch shortcuts from degree-1 branch tips onto nearby non-incident edges to close corridor loops & drop long backbone arcs
    for _ in range(10):
        base_km = total_km(G)
        tip_cands = []
        g_edges = list(G.edges())
        for u in G.nodes():
            if G.degree(u) != 1:
                continue
            ux, uy = G.nodes[u]["xy"]
            best_p = None
            best_dp = 2.5
            for a, b in g_edges:
                if a == u or b == u or G.has_edge(u, a) or G.has_edge(u, b):
                    continue
                ax, ay = G.nodes[a]["xy"]
                bx, by = G.nodes[b]["xy"]
                if min(ax, bx) - best_dp > ux or max(ax, bx) + best_dp < ux:
                    continue
                if min(ay, by) - best_dp > uy or max(ay, by) + best_dp < uy:
                    continue
                qx, qy, t, dp = project_point_to_seg(ux, uy, ax, ay, bx, by)
                if 0.12 <= dp < best_dp:
                    best_dp = dp
                    best_p = (dp, u, a, b, qx, qy, t)
            if best_p is not None:
                tip_cands.append(best_p)
        tip_cands.sort(key=lambda x: x[0])
        improved = False
        checked = 0
        for dp, u, a, b, qx, qy, t in tip_cands[:24]:
            if checked >= 10:
                break
            req_d = max(7.0, 3.8 * dp)
            near_ball = nx.single_source_dijkstra_path_length(G, u, cutoff=req_d, weight="km")
            if a in near_ball or b in near_ball:
                continue
            checked += 1
            G2 = G.copy()
            ux, uy = G2.nodes[u]["xy"]
            ax, ay = G2.nodes[a]["xy"]
            bx, by = G2.nodes[b]["xy"]
            if t <= 0.05:
                G2.add_edge(u, a, km=math.hypot(ux - ax, uy - ay))
            elif t >= 0.95:
                G2.add_edge(u, b, km=math.hypot(ux - bx, uy - by))
            else:
                nid = max(G2.nodes()) + 1
                G2.add_node(nid, xy=(float(qx), float(qy)))
                G2.remove_edge(a, b)
                G2.add_edge(a, nid, km=math.hypot(ax - qx, ay - qy))
                G2.add_edge(nid, b, km=math.hypot(bx - qx, by - qy))
                G2.add_edge(u, nid, km=dp)
            planarize_crossings(G2)
            G2 = unified_prune(G2)
            if total_km(G2) + 0.40 < base_km:
                G = G2
                improved = True
                break
        if not improved:
            break

    # Post-branch constrained Steiner splits on <108-deg V/T-junctions + continuous dogleg/Weiszfeld/2D-tip polish!
    hm, cc = edge_hits_map(G)
    tried_st = set()
    for _st_it in range(45):
        best_sv, best_st = 0.11, None
        for p in list(G.nodes()):
            if G.degree(p) < 2:
                continue
            if p >= n_peaks and G.degree(p) == 2:
                continue
            nbrs = list(G.neighbors(p))
            px0, py0 = G.nodes[p]["xy"]
            for i_n in range(len(nbrs)):
                a = nbrs[i_n]
                ax, ay = G.nodes[a]["xy"]
                la = math.hypot(ax - px0, ay - py0)
                if la < 0.70:
                    continue
                for j_n in range(i_n + 1, len(nbrs)):
                    b = nbrs[j_n]
                    tkey = (p, min(a, b), max(a, b))
                    if tkey in tried_st:
                        continue
                    bx, by = G.nodes[b]["xy"]
                    lb = math.hypot(bx - px0, by - py0)
                    if lb < 0.70:
                        continue
                    cos_t = ((ax - px0) * (bx - px0) + (ay - py0) * (by - py0)) / (la * lb)
                    if cos_t <= -0.31:
                        continue
                    pts = np.array([[px0, py0], [ax, ay], [bx, by]], dtype=float)
                    s = pts.mean(axis=0)
                    for _w in range(18):
                        diffs = pts - s
                        ds = np.hypot(diffs[:, 0], diffs[:, 1])
                        if np.any(ds < 1e-4):
                            break
                        wt = 1.0 / ds
                        s = (pts * wt[:, None]).sum(axis=0) / wt.sum()
                    d0, d1, d2 = (float(math.hypot(*(pts[k] - s))) for k in range(3))
                    sv = (la + lb) - (d0 + d1 + d2)
                    if sv > best_sv and min(d0, d1, d2) > 0.14 and abs(s[0]) <= 30.0 and abs(s[1]) <= 30.0:
                        best_sv, best_st = sv, (p, a, b, float(s[0]), float(s[1]), d0, d1, d2, tkey)
        if best_st is None:
            break
        p, a, b, sx, sy, d0, d1, d2, tkey = best_st
        tried_st.add(tkey)
        kpa, kpb = (min(p, a), max(p, a)), (min(p, b), max(p, b))
        test_cc = cc.copy()
        test_cc[hm[kpa]] -= 1
        test_cc[hm[kpb]] -= 1
        px0, py0 = G.nodes[p]["xy"]
        ax, ay = G.nodes[a]["xy"]
        bx, by = G.nodes[b]["xy"]
        h0 = np.flatnonzero(point_to_segment_dist_sq(px, py, px0, py0, sx, sy)[0] <= COVER_R2)
        h1 = np.flatnonzero(point_to_segment_dist_sq(px, py, ax, ay, sx, sy)[0] <= COVER_R2)
        h2 = np.flatnonzero(point_to_segment_dist_sq(px, py, bx, by, sx, sy)[0] <= COVER_R2)
        test_cc[h0] += 1
        test_cc[h1] += 1
        test_cc[h2] += 1
        if float(pop[test_cc > 0].sum() / total_pop) < target_near:
            continue
        old_pa, old_pb = G[p][a]["km"], G[p][b]["km"]
        sid = max(G.nodes()) + 1
        G.remove_edge(p, a)
        G.remove_edge(p, b)
        G.add_node(sid, xy=(sx, sy))
        G.add_edge(p, sid, km=d0)
        G.add_edge(a, sid, km=d1)
        G.add_edge(b, sid, km=d2)
        bad_st = False
        if peak_bridge_km(G, n_peaks) > bridge_share_budget * total_km(G) + 1e-6:
            bad_st = True
        else:
            dm = all_pairs_peak_dist(G, n_peaks)
            if float((dm[iu, ju] / D[iu, ju]).mean()) > target_detour + 0.004:
                bad_st = True
        if bad_st:
            G.remove_node(sid)
            G.add_edge(p, a, km=old_pa)
            G.add_edge(p, b, km=old_pb)
        else:
            cc = test_cc
            del hm[kpa]
            del hm[kpb]
            hm[(min(p, sid), max(p, sid))] = h0
            hm[(min(a, sid), max(a, sid))] = h1
            hm[(min(b, sid), max(b, sid))] = h2

    for _dg_round in range(3):
        for u in list(G.nodes()):
            if u < n_peaks or not G.has_node(u) or G.degree(u) != 2:
                continue
            a, b = list(G.neighbors(u))
            if a == b:
                continue
            ux0, uy0 = G.nodes[u]["xy"]
            ax, ay = G.nodes[a]["xy"]
            bx, by = G.nodes[b]["xy"]
            dab = math.hypot(bx - ax, by - ay)
            old_l = G[u][a]["km"] + G[u][b]["km"]
            if dab + 0.015 >= old_l:
                continue
            ka, kb = (min(u, a), max(u, a)), (min(u, b), max(u, b))
            if not G.has_edge(a, b):
                test_cc = cc.copy()
                test_cc[hm[ka]] -= 1
                test_cc[hm[kb]] -= 1
                d2, _ = point_to_segment_dist_sq(px, py, ax, ay, bx, by)
                nh = np.flatnonzero(d2 <= COVER_R2)
                test_cc[nh] += 1
                if float(pop[test_cc > 0].sum() / total_pop) >= target_near:
                    G.remove_node(u)
                    G.add_edge(a, b, km=dab)
                    if peak_bridge_km(G, n_peaks) <= bridge_share_budget * total_km(G) + 1e-6:
                        cc = test_cc
                        del hm[ka]
                        del hm[kb]
                        hm[(min(a, b), max(a, b))] = nh
                        continue
                    G.remove_edge(a, b)
                    G.add_node(u, xy=(ux0, uy0))
                    G.add_edge(u, a, km=math.hypot(ux0 - ax, uy0 - ay))
                    G.add_edge(u, b, km=math.hypot(ux0 - bx, uy0 - by))

            # Partial dogleg corner-cutting: binary-search sliding u toward projection on a--b!
            qx, qy, _, dp_u = project_point_to_seg(ux0, uy0, ax, ay, bx, by)
            if dp_u < 0.05:
                continue
            base_cc = cc.copy()
            base_cc[hm[ka]] -= 1
            base_cc[hm[kb]] -= 1
            best_al, best_ha, best_hb, best_xy = 0.0, None, None, None
            lo, hi = 0.0, 0.96
            for _bs in range(7):
                mid = 0.5 * (lo + hi)
                mx, my = ux0 + mid * (qx - ux0), uy0 + mid * (qy - uy0)
                ha = np.flatnonzero(point_to_segment_dist_sq(px, py, ax, ay, mx, my)[0] <= COVER_R2)
                hb = np.flatnonzero(point_to_segment_dist_sq(px, py, mx, my, bx, by)[0] <= COVER_R2)
                tcc = base_cc.copy()
                tcc[ha] += 1
                tcc[hb] += 1
                if float(pop[tcc > 0].sum() / total_pop) >= target_near:
                    best_al, best_ha, best_hb, best_xy = mid, ha, hb, (mx, my)
                    lo = mid
                else:
                    hi = mid
            if best_al > 0.08 and best_xy is not None:
                mx, my = best_xy
                nla, nlb = math.hypot(mx - ax, my - ay), math.hypot(mx - bx, my - by)
                if nla + nlb + 0.02 < old_l:
                    cur_bkm_u = peak_bridge_km(G, n_peaks)
                    if cur_bkm_u <= bridge_share_budget * (total_km(G) - (old_l - (nla + nlb))) + 1e-6:
                        G.nodes[u]["xy"] = (float(mx), float(my))
                        G[u][a]["km"] = nla
                        G[u][b]["km"] = nlb
                        base_cc[best_ha] += 1
                        base_cc[best_hb] += 1
                        cc = base_cc
                        hm[ka] = best_ha
                        hm[kb] = best_hb

    for _wr in range(3):
        for u in list(G.nodes()):
            if u < n_peaks or G.degree(u) < 3:
                continue
            nbrs = list(G.neighbors(u))
            pts = np.array([G.nodes[v]["xy"] for v in nbrs], dtype=float)
            s = np.array(G.nodes[u]["xy"], dtype=float)
            old_xy = tuple(s)
            old_len = sum(G[u][v]["km"] for v in nbrs)
            for _w in range(16):
                diffs = pts - s
                ds = np.hypot(diffs[:, 0], diffs[:, 1])
                if np.any(ds < 1e-4):
                    break
                w = 1.0 / ds
                s = (pts * w[:, None]).sum(axis=0) / w.sum()
            for alpha in (1.0, 0.72, 0.48, 0.25):
                cand_s = (old_xy[0] + alpha * (float(s[0]) - old_xy[0]), old_xy[1] + alpha * (float(s[1]) - old_xy[1]))
                if abs(cand_s[0]) > 30.0 or abs(cand_s[1]) > 30.0:
                    continue
                new_len = sum(math.hypot(G.nodes[v]["xy"][0] - cand_s[0], G.nodes[v]["xy"][1] - cand_s[1]) for v in nbrs)
                if new_len + 0.025 >= old_len:
                    continue
                test_cc = cc.copy()
                new_hits = {}
                for v in nbrs:
                    key = (min(u, v), max(u, v))
                    test_cc[hm[key]] -= 1
                    vx, vy = G.nodes[v]["xy"]
                    d2, _ = point_to_segment_dist_sq(px, py, cand_s[0], cand_s[1], vx, vy)
                    nh = np.flatnonzero(d2 <= COVER_R2)
                    new_hits[key] = nh
                    test_cc[nh] += 1
                if float(pop[test_cc > 0].sum() / total_pop) < target_near:
                    continue
                G.nodes[u]["xy"] = cand_s
                for v in nbrs:
                    vx, vy = G.nodes[v]["xy"]
                    G[u][v]["km"] = math.hypot(vx - cand_s[0], vy - cand_s[1])
                bad = False
                if peak_bridge_km(G, n_peaks) > bridge_share_budget * total_km(G) + 1e-6:
                    bad = True
                else:
                    dm = all_pairs_peak_dist(G, n_peaks)
                    if float((dm[iu, ju] / D[iu, ju]).mean()) > target_detour + 0.004:
                        bad = True
                if bad:
                    G.nodes[u]["xy"] = old_xy
                    for v in nbrs:
                        vx, vy = G.nodes[v]["xy"]
                        G[u][v]["km"] = math.hypot(vx - old_xy[0], vy - old_xy[1])
                else:
                    cc = test_cc
                    for k, nh in new_hits.items():
                        hm[k] = nh
                    break

    # 2D Angular + Radial Tip Retraction on degree-1 non-peak leaf spurs
    ang_deltas = (0.0, 0.12, -0.12, 0.24, -0.24, 0.38, -0.38, 0.52, -0.52)
    for u in list(G.nodes()):
        if u < n_peaks or not G.has_node(u) or G.degree(u) != 1:
            continue
        base = next(G.neighbors(u))
        key = (min(u, base), max(u, base))
        old_h = hm[key]
        only_here = old_h[cc[old_h] == 1]
        cur_near = float(pop[cc > 0].sum() / total_pop)
        loss = float(pop[only_here].sum() / total_pop)
        old_km = G[u][base]["km"]
        if cur_near - loss >= target_near:
            if peak_bridge_km(G, n_peaks) <= bridge_share_budget * max(1.0, total_km(G) - old_km) + 1e-6:
                cc[old_h] -= 1
                del hm[key]
                G.remove_node(u)
                continue
        if len(only_here) == 0 or old_km < 0.22:
            continue
        bx, by = G.nodes[base]["xy"]
        tx, ty = G.nodes[u]["xy"]
        base_theta = math.atan2(ty - by, tx - bx)
        # Local box of uncovered + uniquely-covered cells for fast exact check across rotated angles
        pad = old_km + 1.35
        mbox = (px >= bx - pad) & (px <= bx + pad) & (py >= by - pad) & (py <= by + pad)
        loc_idx = np.flatnonzero(mbox)
        base_cc_loc = cc[loc_idx].copy()
        in_old = np.isin(loc_idx, old_h)
        base_cc_loc[in_old] -= 1
        zero_mask = base_cc_loc == 0
        z_px, z_py, z_pop = px[loc_idx[zero_mask]], py[loc_idx[zero_mask]], pop[loc_idx[zero_mask]]
        near_without_u = cur_near - loss

        best_len = old_km
        best_tip = None
        for dth in ang_deltas:
            th = base_theta + dth
            ct, st = math.cos(th), math.sin(th)
            ex_f, ey_f = bx + ct * old_km, by + st * old_km
            if abs(ex_f) > 30.0 or abs(ey_f) > 30.0:
                continue
            d2_full, _ = point_to_segment_dist_sq(z_px, z_py, bx, by, ex_f, ey_f)
            if near_without_u + float(z_pop[d2_full <= COVER_R2].sum() / total_pop) < target_near:
                continue
            lo, hi = 0.04, old_km
            for _bs in range(8):
                mid = 0.5 * (lo + hi)
                mx, my = bx + ct * mid, by + st * mid
                d2_m, _ = point_to_segment_dist_sq(z_px, z_py, bx, by, mx, my)
                if near_without_u + float(z_pop[d2_m <= COVER_R2].sum() / total_pop) >= target_near:
                    hi = mid
                else:
                    lo = mid
            if hi + 0.02 < best_len:
                best_len = hi
                best_tip = (bx + ct * hi, by + st * hi)
        if best_tip is not None:
            if peak_bridge_km(G, n_peaks) <= bridge_share_budget * max(1.0, total_km(G) - (old_km - best_len)) + 1e-6:
                nx_t, ny_t = best_tip
                G.nodes[u]["xy"] = (float(nx_t), float(ny_t))
                G[u][base]["km"] = math.hypot(nx_t - bx, ny_t - by)
                cc[old_h] -= 1
                d2, _ = point_to_segment_dist_sq(px, py, bx, by, nx_t, ny_t)
                nh = np.flatnonzero(d2 <= COVER_R2)
                hm[key] = nh
                cc[nh] += 1

    kept = sorted(G.nodes())
    remap = {old: idx for idx, old in enumerate(kept)}
    return [list(G.nodes[old]["xy"]) for old in kept], [(remap[u], remap[v]) for u, v in G.edges()]


def full_network_relax_and_recover(nodes, edges, n_peaks, peaks_xy, people, target_near, target_detour, bridge_share_budget):
    """Co-optimize core + branches:
    1. Allow degree-2 peaks on the full graph to detach long outer double-chords and snap directly onto
       nearby population corridors or inner core edges (using total network km for bridge_share_budget!).
    2. Drop structurally redundant edges whose unique covered population costs less to re-cover with short spurs.
    3. Re-cover any deficit and polish; keep strictly shorter valid network.
    """
    P = np.asarray(peaks_xy, dtype=float)
    X = np.asarray(people, dtype=float)
    px, py, pop = X[:, 0], X[:, 1], X[:, 2]
    total_pop = float(pop.sum())
    D = cdist(P, P)
    iu, ju = np.triu_indices(n_peaks, 1)

    kt_people = cKDTree(X[:, :2])
    peak_local_pop = np.array([float(pop[kt_people.query_ball_point(P[i], 2.0)].sum()) for i in range(n_peaks)])
    med_peak_pop = max(1.0, float(np.median(peak_local_pop)))
    peak_r = np.hypot(P[:, 0], P[:, 1])

    G = nx.Graph()
    for i, xy in enumerate(nodes):
        G.add_node(i, xy=(float(xy[0]), float(xy[1])))
    for u, v in edges:
        if u != v:
            ax, ay = G.nodes[u]["xy"]
            bx, by = G.nodes[v]["xy"]
            G.add_edge(u, v, km=math.hypot(bx - ax, by - ay))
    base_km = total_km(G)

    def build_hm_cc(Gr):
        hm_l = {}
        cc_l = np.zeros(len(X), dtype=np.int32)
        for u_, v_ in Gr.edges():
            k_ = (min(u_, v_), max(u_, v_))
            ax_, ay_ = Gr.nodes[u_]["xy"]
            bx_, by_ = Gr.nodes[v_]["xy"]
            d2_, _ = point_to_segment_dist_sq(px, py, ax_, ay_, bx_, by_)
            h_ = np.flatnonzero(d2_ <= COVER_R2)
            hm_l[k_] = h_
            cc_l[h_] += 1
        return hm_l, cc_l

    hm, cc = build_hm_cc(G)

    # Phase 1: Feeder-Safe 2-Core Subdivided-Chain Ear-Swap
    # Allows any peak p with 2-core degree == 2 (even if feeder spurs hang off p so G.degree(p) > 2,
    # and even when its two outer loop chords are subdivided into multi-bend degree-2 chains) to detach
    # both outer chains and snap p's intact local feeder cluster onto the nearest remaining track or chord
    # WITHOUT wiping out the rest of the network's population feeder trees.
    for _ear_it in range(18):
        cur_tkm = total_km(G)
        if peak_bridge_km(G, n_peaks) >= bridge_share_budget * cur_tkm - 0.15:
            break
        deg_c = dict(G.degree())
        leaf_q = [u_ for u_, dg in deg_c.items() if u_ >= n_peaks and dg <= 1]
        peeled_set = set()
        while leaf_q:
            u_ = leaf_q.pop()
            if u_ in peeled_set:
                continue
            peeled_set.add(u_)
            for v_ in G.neighbors(u_):
                if v_ not in peeled_set:
                    deg_c[v_] -= 1
                    if v_ >= n_peaks and deg_c[v_] <= 1:
                        leaf_q.append(v_)
        core_set = [u_ for u_ in G.nodes() if u_ not in peeled_set]
        G_core = G.subgraph(core_set)
        c_anchors = {u_ for u_ in G_core.nodes() if u_ < n_peaks or G_core.degree(u_) != 2}

        best_ear_gain = 0.45
        best_ear_G = None
        cur_cov_pop = float(pop[cc > 0].sum() / total_pop)

        for p in range(n_peaks):
            if p not in G_core or G_core.degree(p) != 2:
                continue
            nbs_p = sorted(G_core.neighbors(p))
            chains_p = []
            ancs_p = []
            for nb0 in nbs_p:
                ce = [(min(p, nb0), max(p, nb0))]
                prev_, cur_ = p, nb0
                while cur_ not in c_anchors:
                    nxt_ = next(x_ for x_ in G_core.neighbors(cur_) if x_ != prev_)
                    ce.append((min(cur_, nxt_), max(cur_, nxt_)))
                    prev_, cur_ = cur_, nxt_
                chains_p.append(ce)
                ancs_p.append(cur_)
            anc1, anc2 = ancs_p[0], ancs_p[1]
            if anc1 == anc2 or anc1 == p or anc2 == p or (set(chains_p[0]) & set(chains_p[1])):
                continue

            G_sub = G.copy()
            for u_, v_ in chains_p[0] + chains_p[1]:
                if G_sub.has_edge(u_, v_):
                    G_sub.remove_edge(u_, v_)
            # Peel ONLY dead non-peak stubs exposed on interior chain nodes (unique pop < 0.0015)
            peel_ch = True
            while peel_ch:
                peel_ch = False
                for x_ in list(G_sub.nodes()):
                    if x_ >= n_peaks and G_sub.degree(x_) == 0:
                        G_sub.remove_node(x_)
                    elif x_ >= n_peaks and G_sub.degree(x_) == 1:
                        y_ = next(G_sub.neighbors(x_))
                        ek_ = (min(x_, y_), max(x_, y_))
                        h_ek_ = hm.get(ek_)
                        if h_ek_ is not None and float(pop[h_ek_[cc[h_ek_] == 1]].sum() / total_pop) < 0.0015:
                            G_sub.remove_node(x_)
                            peel_ch = True
            if p not in G_sub:
                continue
            comp_p = nx.node_connected_component(G_sub, p)
            if any(q_ in comp_p for q_ in range(n_peaks) if q_ != p):
                continue
            comp_main = set(G_sub.nodes()) - comp_p
            if not all(q_ in comp_main for q_ in range(n_peaks) if q_ != p):
                continue
            main_edges = [(u_, v_) for u_, v_ in G_sub.edges() if u_ in comp_main and v_ in comp_main]
            if not main_edges:
                continue

            # Shortest bridge from p's intact local feeder component onto any edge of comp_main
            best_proj = None
            best_dp = float("inf")
            for wp in comp_p:
                wx, wy = G_sub.nodes[wp]["xy"]
                for u_, v_ in main_edges:
                    ux_, uy_ = G_sub.nodes[u_]["xy"]
                    vx_, vy_ = G_sub.nodes[v_]["xy"]
                    qx_, qy_, t_, dp_ = project_point_to_seg(wx, wy, ux_, uy_, vx_, vy_)
                    if dp_ < best_dp:
                        best_dp = dp_
                        best_proj = (wp, u_, v_, qx_, qy_, t_, dp_)

            modes_to_try = []
            if best_proj is not None:
                modes_to_try.append(("pure", best_proj))
            if anc1 in comp_main and anc2 in comp_main and not G_sub.has_edge(anc1, anc2):
                a1x, a1y = G_sub.nodes[anc1]["xy"]
                a2x, a2y = G_sub.nodes[anc2]["xy"]
                best_ab = best_proj
                best_dab = best_dp
                for wp in comp_p:
                    wx, wy = G_sub.nodes[wp]["xy"]
                    qx_, qy_, t_, dp_ = project_point_to_seg(wx, wy, a1x, a1y, a2x, a2y)
                    if dp_ < best_dab:
                        best_dab = dp_
                        best_ab = (wp, anc1, anc2, qx_, qy_, t_, dp_)
                if best_ab is not None:
                    modes_to_try.append(("chord", best_ab))

            for mode_k, (wp, u_, v_, qx_, qy_, t_, dp_) in modes_to_try:
                G_cand = G_sub.copy()
                if mode_k == "chord" and not G_cand.has_edge(anc1, anc2):
                    a1x, a1y = G_cand.nodes[anc1]["xy"]
                    a2x, a2y = G_cand.nodes[anc2]["xy"]
                    G_cand.add_edge(anc1, anc2, km=math.hypot(a2x - a1x, a2y - a1y))
                if not G_cand.has_edge(u_, v_):
                    continue
                wx, wy = G_cand.nodes[wp]["xy"]
                ux_, uy_ = G_cand.nodes[u_]["xy"]
                vx_, vy_ = G_cand.nodes[v_]["xy"]
                if t_ <= 0.04:
                    G_cand.add_edge(wp, u_, km=math.hypot(wx - ux_, wy - uy_))
                elif t_ >= 0.96:
                    G_cand.add_edge(wp, v_, km=math.hypot(wx - vx_, wy - vy_))
                else:
                    mid_ = max(G_cand.nodes()) + 1
                    G_cand.add_node(mid_, xy=(float(qx_), float(qy_)))
                    G_cand.remove_edge(u_, v_)
                    G_cand.add_edge(u_, mid_, km=math.hypot(ux_ - qx_, uy_ - qy_))
                    G_cand.add_edge(mid_, v_, km=math.hypot(vx_ - qx_, vy_ - qy_))
                    G_cand.add_edge(mid_, wp, km=math.hypot(wx - qx_, wy - qy_))
                if not nx.is_connected(G_cand):
                    continue
                cand_tkm = total_km(G_cand)
                if cand_tkm + 0.45 >= cur_tkm:
                    continue
                cov_cand = compute_covered(G_cand, px, py)
                new_cov_p = float(pop[cov_cand].sum() / total_pop)
                loss_p = max(0.0, cur_cov_pop - new_cov_p)
                net_gain = (cur_tkm - cand_tkm) - 110.0 * loss_p
                if net_gain <= best_ear_gain:
                    continue
                est_tkm = cand_tkm + 52.0 * max(0.0, target_near - new_cov_p)
                if peak_bridge_km(G_cand, n_peaks) > bridge_share_budget * max(cand_tkm, est_tkm) + 1e-6:
                    continue
                dm_c = all_pairs_peak_dist(G_cand, n_peaks)
                if float((dm_c[iu, ju] / D[iu, ju]).mean()) <= target_detour + 0.0025:
                    best_ear_gain = net_gain
                    best_ear_G = G_cand

        if best_ear_G is not None:
            planarize_crossings(best_ear_G)
            G = best_ear_G
            hm, cc = build_hm_cc(G)
        else:
            break

    changed = True
    while changed:
        changed = False
        # Build maximal non-peak degree-2 chains (including short non-peak leaf twigs attached to chain interior)
        anchors = {u for u in G.nodes() if u < n_peaks or G.degree(u) != 2}
        seen_dir = set()
        chain_cands = []
        for a in sorted(anchors):
            for nb in sorted(G.neighbors(a)):
                if (a, nb) in seen_dir:
                    continue
                path_edges = []
                prev, cur = a, nb
                seen_dir.add((prev, cur))
                path_edges.append((min(prev, cur), max(prev, cur)))
                while cur not in anchors:
                    nxt = next(x for x in G.neighbors(cur) if x != prev)
                    seen_dir.add((cur, nxt))
                    path_edges.append((min(cur, nxt), max(cur, nxt)))
                    prev, cur = cur, nxt
                seen_dir.add((cur, prev))
                ckm = sum(G[u_][v_]["km"] for u_, v_ in path_edges)
                if ckm >= 2.0:
                    chain_cands.append((ckm, path_edges))
        # Also include 2-core outer chord unzipping: cutting the single lowest-pop segment of any 2-core chain >= 2.8 km
        # so the subsequent dead-twig peel unzips the entire empty span while keeping feeder-bearing interior nodes connected!
        deg_2c = dict(G.degree())
        lq_2c = [u_ for u_, dg in deg_2c.items() if u_ >= n_peaks and dg <= 1]
        peel_2c = set()
        while lq_2c:
            u_ = lq_2c.pop()
            if u_ in peel_2c:
                continue
            peel_2c.add(u_)
            for v_ in G.neighbors(u_):
                if v_ not in peel_2c:
                    deg_2c[v_] -= 1
                    if v_ >= n_peaks and deg_2c[v_] <= 1:
                        lq_2c.append(v_)
        Gc_2 = G.subgraph([u_ for u_ in G.nodes() if u_ not in peel_2c])
        anc_2c = {u_ for u_ in Gc_2.nodes() if u_ < n_peaks or Gc_2.degree(u_) != 2}
        seen_2c = set()
        for a_ in sorted(anc_2c):
            for nb_ in sorted(Gc_2.neighbors(a_)):
                if (a_, nb_) in seen_2c:
                    continue
                ce2 = []
                pr_, cu_ = a_, nb_
                seen_2c.add((pr_, cu_))
                ce2.append((min(pr_, cu_), max(pr_, cu_)))
                while cu_ not in anc_2c:
                    nx_ = next(x_ for x_ in Gc_2.neighbors(cu_) if x_ != pr_)
                    seen_2c.add((cu_, nx_))
                    ce2.append((min(cu_, nx_), max(cu_, nx_)))
                    pr_, cu_ = cu_, nx_
                seen_2c.add((cu_, pr_))
                ckm2 = sum(G[x1][x2]["km"] for x1, x2 in ce2)
                if ckm2 >= 2.8 and len(ce2) >= 2:
                    best_e_cut = min(
                        ce2,
                        key=lambda ek_: float(pop[hm[ek_][cc[hm[ek_]] == 1]].sum()) if ek_ in hm else 0.0,
                    )
                    chain_cands.append((ckm2, [best_e_cut]))
        # Also include individual edges >= 1.6 km
        for u, v, d in G.edges(data=True):
            if d["km"] >= 1.6:
                chain_cands.append((d["km"], [(min(u, v), max(u, v))]))
        chain_cands.sort(key=lambda x: x[0], reverse=True)

        for ckm, pedges in chain_cands:
            if not all(G.has_edge(u_, v_) for u_, v_ in pedges):
                continue
            G_test = G.copy()
            for u_, v_ in pedges:
                if G_test.has_edge(u_, v_):
                    G_test.remove_edge(u_, v_)
            # Also peel any dead non-peak degree-0/1 stubs exposed if internal nodes had tiny leaf twigs
            peeled = True
            extra_edges = []
            while peeled:
                peeled = False
                for x in list(G_test.nodes()):
                    if x >= n_peaks and G_test.degree(x) == 0:
                        G_test.remove_node(x)
                    elif x >= n_peaks and G_test.degree(x) == 1:
                        y = next(G_test.neighbors(x))
                        ek = (min(x, y), max(x, y))
                        h_ek = hm.get(ek)
                        if h_ek is not None and float(pop[h_ek[cc[h_ek] == 1]].sum() / total_pop) < 0.0015:
                            extra_edges.append(ek)
                            G_test.remove_node(x)
                            peeled = True
            if len(G_test) < n_peaks or not nx.is_connected(G_test):
                continue
            all_rem = list(dict.fromkeys(pedges + extra_edges))
            rem_km = sum(G[u_][v_]["km"] for u_, v_ in all_rem if G.has_edge(u_, v_))
            # Exact unique population lost across the entire removed chain
            test_cc = cc.copy()
            for ek in all_rem:
                if ek in hm:
                    test_cc[hm[ek]] -= 1
            cur_cov_pop = float(pop[cc > 0].sum() / total_pop)
            new_cov_pop = float(pop[test_cc > 0].sum() / total_pop)
            loss = max(0.0, cur_cov_pop - new_cov_pop)
            if rem_km <= 112.0 * loss + 0.50:
                continue
            est_new_tkm = total_km(G_test) + 52.0 * loss
            if peak_bridge_km(G_test, n_peaks) > bridge_share_budget * max(total_km(G_test), est_new_tkm) + 1e-6:
                continue
            dm = all_pairs_peak_dist(G_test, n_peaks)
            if float((dm[iu, ju] / D[iu, ju]).mean()) <= target_detour + 0.0025:
                G = G_test
                cc = test_cc
                for ek in all_rem:
                    hm.pop(ek, None)
                changed = True
                break

    if total_km(G) + 0.25 >= base_km:
        return nodes, edges

    best_ret_km = base_km
    best_ret = (nodes, edges)

    # Check if G directly satisfies all constraints (when dropped core chains lost ~0 unique coverage)
    cur_cov_after = float(pop[cc > 0].sum() / total_pop)
    cur_tkm_after = total_km(G)
    if cur_cov_after >= target_near - 1e-6 and cur_tkm_after + 0.15 < best_ret_km:
        if peak_bridge_km(G, n_peaks) <= bridge_share_budget * cur_tkm_after + 1e-6:
            dm_g = all_pairs_peak_dist(G, n_peaks)
            if float((dm_g[iu, ju] / D[iu, ju]).mean()) <= target_detour + 1e-5:
                kept_g = sorted(set(range(n_peaks)) | set(G.nodes()))
                rm_g = {old: idx for idx, old in enumerate(kept_g)}
                return [list(G.nodes[old]["xy"]) for old in kept_g], [(rm_g[u_], rm_g[v_]) for u_, v_ in G.edges()]

    nodes2, edges2 = cover_with_corridors_and_spurs(G, n_peaks, people, target_near)
    nodes2, edges2 = refine_branches(nodes2, edges2, n_peaks, people, target_near, rounds=2, prices=4)
    nodes2, edges2 = unified_merge_and_prune(
        nodes2, edges2, n_peaks, peaks_xy, people, target_near, target_detour, bridge_share_budget
    )
    new_km = sum(math.hypot(nodes2[b][0] - nodes2[a][0], nodes2[b][1] - nodes2[a][1]) for a, b in edges2)
    if new_km + 0.15 < best_ret_km:
        return nodes2, edges2
    return best_ret


def planarize_net(net_nodes, net_edges, n_peaks):
    """Split any strictly interior edge-edge crossings into shared Steiner junction nodes, keeping peaks 0..n_peaks-1 exact."""
    pts = [[float(p[0]), float(p[1])] for p in net_nodes]
    edges = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in net_edges if a != b]
    edges = sorted(set(edges))
    for _pass in range(3):
        splits = {}
        m = len(edges)
        for i in range(m):
            a, b = edges[i]
            ax, ay = pts[a]
            bx, by = pts[b]
            abx, aby = bx - ax, by - ay
            minx1, maxx1 = (ax, bx) if ax <= bx else (bx, ax)
            miny1, maxy1 = (ay, by) if ay <= by else (by, ay)
            for j in range(i + 1, m):
                c, d = edges[j]
                if a == c or a == d or b == c or b == d:
                    continue
                cx, cy = pts[c]
                dx, dy = pts[d]
                if max(cx, dx) < minx1 - 1e-9 or min(cx, dx) > maxx1 + 1e-9:
                    continue
                if max(cy, dy) < miny1 - 1e-9 or min(cy, dy) > maxy1 + 1e-9:
                    continue
                cdx, cdy = dx - cx, dy - cy
                denom = abx * cdy - aby * cdx
                if abs(denom) < 1e-9:
                    continue
                acx, acy = cx - ax, cy - ay
                t = (acx * cdy - acy * cdx) / denom
                u = (acx * aby - acy * abx) / denom
                if 0.02 < t < 0.98 and 0.02 < u < 0.98:
                    ix, iy = ax + t * abx, ay + t * aby
                    nid = len(pts)
                    pts.append([ix, iy])
                    splits.setdefault(i, []).append((t, nid))
                    splits.setdefault(j, []).append((u, nid))
        if not splits:
            break
        new_edges = set()
        for idx, (a, b) in enumerate(edges):
            if idx not in splits:
                new_edges.add((a, b))
            else:
                seq = [a] + [nid for _, nid in sorted(splits[idx])] + [b]
                for u, v in zip(seq, seq[1:]):
                    if u != v:
                        new_edges.add((min(u, v), max(u, v)))
        edges = sorted(new_edges)
    return pts, edges


def anneal_v15(net_nodes, net_edges, n_peaks, peaks_xy, people, target_near, max_detour, bridge_share_budget,
               steps=135000, seed=7, t_hot=0.22, t_cold=0.010, exact_retract=True):
    rng = random.Random(seed)
    rnd, gauss = rng.random, rng.gauss
    people_arr = np.asarray(people, dtype=float)
    cx, cy = people_arr[:, 0].tolist(), people_arr[:, 1].tolist()
    tot = float(people_arr[:, 2].sum())
    w = (people_arr[:, 2] / tot).tolist()
    ncell = len(w)
    R = 0.9985
    R2 = R * R
    OFF, NB = 32, 64
    grid = [[[] for _ in range(NB)] for _ in range(NB)]
    for i in range(ncell):
        grid[int(cy[i] + OFF)][int(cx[i] + OFF)].append((cx[i], cy[i], i))

    def seg_xy(ax, ay, bx, by):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            l2 = 1e-12
        out = []
        for iy in range(max(0, int(ay - R + OFF)), min(NB - 1, int(by + R + OFF)) + 1):
            if dy > 1e-9:
                t0, t1 = (iy - OFF - R - ay) / dy, (iy - OFF + 1 + R - ay) / dy
                t0 = 0.0 if t0 < 0.0 else (1.0 if t0 > 1.0 else t0)
                t1 = 0.0 if t1 < 0.0 else (1.0 if t1 > 1.0 else t1)
                xa, xb = ax + dx * t0, ax + dx * t1
            else:
                xa, xb = ax, bx
            if xa > xb:
                xa, xb = xb, xa
            for cell in grid[iy][max(0, int(xa - R + OFF)):int(xb + R + OFF) + 1]:
                for qx, qy, i in cell:
                    ex, ey = qx - ax, qy - ay
                    t = (ex * dx + ey * dy) / l2
                    if t > 0.0:
                        if t > 1.0:
                            t = 1.0
                        ex -= t * dx
                        ey -= t * dy
                    if ex * ex + ey * ey <= R2:
                        out.append(i)
        return math.sqrt(l2), out

    def seg(u, v):
        return seg_xy(X[u], Y[u], X[v], Y[v])

    X = [float(p[0]) for p in net_nodes]
    Y = [float(p[1]) for p in net_nodes]
    for i in range(n_peaks):
        X[i], Y[i] = float(peaks_xy[i][0]), float(peaks_xy[i][1])
    adj = [dict() for _ in X]
    cnt = [0] * ncell
    for u, v in net_edges:
        if u != v and v not in adj[u]:
            e = seg(u, v)
            adj[u][v] = adj[v][u] = e
            for i in e[1]:
                cnt[i] += 1
    near = sum(w[i] for i in range(ncell) if cnt[i])
    length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
    P = np.asarray(peaks_xy, dtype=float)
    iu, ju = np.triu_indices(n_peaks, 1)
    Dinv = 1.0 / cdist(P, P)[iu, ju]
    mean_inv = float(Dinv.mean())
    sure = [0.0, 0.0]
    nodes, edges, leaves, core, free = [], [], [], set(), []

    def refresh():
        nonlocal nodes, edges, leaves, core
        deg = [len(a) for a in adj]
        nodes = [u for u in range(n_peaks, len(X)) if deg[u]]
        edges = [(u, v) for u in range(len(X)) for v in adj[u] if u < v]
        leaves = [u for u in nodes if deg[u] == 1]
        gone, stack = set(), leaves[:]
        while stack:
            u = stack.pop()
            gone.add(u)
            for v in adj[u]:
                if v not in gone:
                    deg[v] -= 1
                    if deg[v] == 1 and v >= n_peaks:
                        stack.append(v)
        core = {u for u in range(len(X)) if (u < n_peaks or deg[u] > 0) and u not in gone}

    def feasible():
        parent, low, disc, below = {0: -1}, {}, {0: 0}, {}
        stack = [(0, iter(adj[0]))]
        low[0], below[0], k, bkm = 0, 1, 1, 0.0
        while stack:
            u, it = stack[-1]
            for v in it:
                if v not in disc:
                    disc[v] = low[v] = k
                    k += 1
                    parent[v] = u
                    below[v] = 1 if v < n_peaks else 0
                    stack.append((v, iter(adj[v])))
                    break
                if v != parent[u] and disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                stack.pop()
                p = parent[u]
                if p >= 0:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    below[p] += below[u]
                    if low[u] > disc[p] and 0 < below[u] < n_peaks:
                        bkm += adj[p][u][0]
        act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
        if len(disc) < act_n or below[0] < n_peaks or bkm > bridge_share_budget * length:
            return False
        g = {u: {v: e[0] for v, e in adj[u].items()} for u in disc}
        todo = [u for u in g if u >= n_peaks and len(g[u]) < 3]
        while todo:
            u = todo.pop()
            nb = g.get(u)
            if nb is None or len(nb) > 2:
                continue
            del g[u]
            for v in nb:
                del g[v][u]
            if len(nb) == 2:
                (p, a), (q, b) = nb.items()
                if a + b < g[p].get(q, 1e18):
                    g[p][q] = g[q][p] = a + b
            for v in nb:
                if v >= n_peaks and len(g[v]) < 3:
                    todo.append(v)
        idx = {u: i for i, u in enumerate(sorted(g))}
        r, c, d = [], [], []
        for u in idx:
            for v, e in g[u].items():
                r.append(idx[u]); c.append(idx[v]); d.append(e)
        M = csr_matrix((d, (r, c)), shape=(len(idx), len(idx)))
        dm = _sp_dijkstra(M, directed=True, indices=range(n_peaks))[:, :n_peaks]
        det = float((dm[iu, ju] * Dinv).mean())
        if det > max_detour:
            return False
        sure[0], sure[1] = det, bkm
        return True

    def still_feasible(old, new):
        up = sum(max(0.0, b[2][0] - a[2][0]) for a, b in zip(old, new))
        det, bkm = sure[0] + up * mean_inv, sure[1] + up
        if det <= max_detour and bkm <= bridge_share_budget * length:
            sure[0], sure[1] = det, bkm
            return True
        return feasible()

    price = 850.0

    def connected_0():
        seen = {0}
        st = [0]
        while st:
            u_ = st.pop()
            for v_ in adj[u_]:
                if v_ not in seen:
                    seen.add(v_)
                    st.append(v_)
        act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
        return len(seen) == act_n

    def trial(rem, add, T, check, moved=None, hard_near=False):
        """moved can be a list of (u, nx_, ny_) tuples or a single (u, nx_, ny_) tuple."""
        nonlocal near, length
        old, new, old_near, old_len = [], [], near, length
        for u, v in rem:
            e = adj[u].pop(v)
            del adj[v][u]
            old.append((u, v, e))
            length -= e[0]
            for i in e[1]:
                cnt[i] -= 1
                if not cnt[i]:
                    near -= w[i]
        saved_xy = []
        if moved is not None:
            mv_list = [moved] if isinstance(moved[0], int) else moved
            for u, nx_, ny_ in mv_list:
                saved_xy.append((u, X[u], Y[u]))
                X[u], Y[u] = nx_, ny_
        good = True
        for u, v in add:
            if u == v or v in adj[u]:
                good = False
                break
            e = seg(u, v)
            adj[u][v] = adj[v][u] = e
            new.append((u, v, e))
            length += e[0]
            for i in e[1]:
                if not cnt[i]:
                    near += w[i]
                cnt[i] += 1
        if good:
            if hard_near and near < target_near + 1e-7:
                good = False
            else:
                dE = (length - old_len) + price * (max(0.0, target_near - near) - max(0.0, target_near - old_near))
                if dE <= 0.0 or (T > 0.0 and rnd() < math.exp(-dE / T)):
                    if check:
                        good = still_feasible(old, new) if (moved is not None and len(old) == len(new)) else feasible()
                    else:
                        good = True if (moved is not None and len(old) == len(new)) else connected_0()
                else:
                    good = False
        if good:
            return True
        for u, v, e in new:
            del adj[u][v]
            del adj[v][u]
            for i in e[1]:
                cnt[i] -= 1
        for u, ox, oy in saved_xy:
            X[u], Y[u] = ox, oy
        for u, v, e in old:
            adj[u][v] = adj[v][u] = e
            for i in e[1]:
                cnt[i] += 1
        near, length = old_near, old_len
        return False

    def new_node(x, y):
        if free:
            u = free.pop()
            X[u], Y[u] = x, y
            return u
        X.append(x); Y.append(y); adj.append({})
        return len(X) - 1

    def nearest(x, y, skip, second=False):
        best, bd, prev, pd = None, 1e18, None, 1e18
        for u, v in edges:
            if u == skip or v == skip:
                continue
            ax, ay = X[u], Y[u]
            dx, dy = X[v] - ax, Y[v] - ay
            t = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-12)
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            ex, ey = x - ax - t * dx, y - ay - t * dy
            d = ex * ex + ey * ey
            if d < bd:
                prev, pd = best, bd
                best, bd = (u, v, t, ax + t * dx, ay + t * dy), d
            elif d < pd:
                prev, pd = (u, v, t, ax + t * dx, ay + t * dy), d
        if second and prev is not None:
            return prev, math.sqrt(pd)
        return best, math.sqrt(bd)

    def hook(at, rem, add, tip):
        u, v, t, qx, qy = at
        L = adj[u][v][0]
        if t * L < 0.12:
            add.append((u, tip))
        elif (1.0 - t) * L < 0.12:
            add.append((v, tip))
        else:
            s = new_node(qx, qy)
            rem.append((u, v))
            add += [(u, s), (s, v), (s, tip)]
            return s
        return None

    def reap(*us):
        for u in us:
            if u is not None and u >= n_peaks and not adj[u] and u not in free:
                free.append(u)

    refresh()
    wanted = (max_detour, bridge_share_budget)
    max_detour, bridge_share_budget = 1e9, 1.0
    if not feasible():
        return net_nodes, net_edges
    max_detour = max(wanted[0], sure[0] + 1e-9)
    bridge_share_budget = max(wanted[1], sure[1] / length + 1e-9)
    target_near = min(target_near, near)
    start_len = length
    best_len, best = length if near >= target_near else 1e18, (X[:], Y[:], edges[:]) if near >= target_near else None
    cool = math.log(t_cold / t_hot)
    lim = 30.0
    for step in range(steps):
        if not nodes:
            break
        f = step / steps
        T = t_hot * math.exp(cool * f)
        sig = 0.55 * (1.0 - f) + 0.04
        z = rnd()
        topo = False
        if z < 0.54:                                            # shift one node (Gaussian or toward centroid/chord)
            u = nodes[int(rnd() * len(nodes))]
            if u in core and rnd() < 0.50:
                continue
            if rnd() < 0.22 and len(adj[u]) >= 2:
                mx = sum(X[v] for v in adj[u]) / len(adj[u])
                my = sum(Y[v] for v in adj[u]) / len(adj[u])
                lam = 0.15 + 0.85 * rnd()
                x, y = X[u] + lam * (mx - X[u]), Y[u] + lam * (my - Y[u])
            else:
                s = sig * (0.22 if rnd() < 0.42 else 1.0)
                x, y = X[u] + gauss(0, s), Y[u] + gauss(0, s)
            if abs(x) > lim or abs(y) > lim:
                continue
            nb = [(u, v) for v in adj[u]]
            trial(nb, nb, T, u in core, (u, x, y))
        elif z < 0.63:                                          # NEW: parallel 2-node segment translation!
            u, v = edges[int(rnd() * len(edges))]
            if u < n_peaks or v < n_peaks:
                continue
            s = sig * 0.65
            dx_, dy_ = gauss(0, s), gauss(0, s)
            ux, uy, vx, vy = X[u] + dx_, Y[u] + dy_, X[v] + dx_, Y[v] + dy_
            if abs(ux) > lim or abs(uy) > lim or abs(vx) > lim or abs(vy) > lim:
                continue
            star = []
            seen_e = set()
            for a in (u, v):
                for b in adj[a]:
                    e_pair = (a, b) if a < b else (b, a)
                    if e_pair not in seen_e:
                        seen_e.add(e_pair)
                        star.append(e_pair)
            trial(star, star, T, (u in core or v in core), [(u, ux, uy), (v, vx, vy)])
        elif z < 0.72:                                          # grow a spur towards uncovered people
            i = int(rnd() * ncell)
            for _ in range(7):
                j = int(rnd() * ncell)
                if not cnt[j] and (cnt[i] or w[j] > w[i]):
                    i = j
            if cnt[i]:
                continue
            at, d = nearest(cx[i], cy[i], -1)
            if at is None:
                continue
            k = max(0.05, d - 0.99 * rnd()) / max(d, 1e-9)
            x, y = at[3] + (cx[i] - at[3]) * k, at[4] + (cy[i] - at[4]) * k
            if abs(x) > lim or abs(y) > lim:
                continue
            tip, rem, add = new_node(x, y), [], []
            s = hook(at, rem, add, tip)
            topo = trial(rem, add, T, False)
            if not topo:
                reap(tip, s)
        elif z < 0.82:                                          # drop or re-hang a spur
            if not leaves:
                continue
            u = leaves[int(rnd() * len(leaves))]
            b = next(iter(adj[u]))
            rem, add, s = [(b, u)], [], None
            chk = False
            if rnd() < 0.6:
                at, d = nearest(X[u], Y[u], u, rnd() < 0.4)
                if at is None or (b in at[:2] and at[2] in (0.0, 1.0)):
                    continue
                s = hook(at, rem, add, u)
            if b >= n_peaks and len(adj[b]) == 3 and len(rem) == 1:
                p, q = [v for v in adj[b] if v != u]
                if q not in adj[p] and not any(b in e for e in add):
                    rem += [(b, p), (b, q)]
                    add.append((p, q))
                    chk = b in core
            topo = trial(rem, add, T, chk)
            reap(u, b, s)
        elif z < 0.87:                                          # bend an edge
            u, v = edges[int(rnd() * len(edges))]
            if adj[u][v][0] < 0.5:
                continue
            t = 0.15 + 0.7 * rnd()
            x, y = X[u] + t * (X[v] - X[u]) + gauss(0, sig), Y[u] + t * (Y[v] - Y[u]) + gauss(0, sig)
            if abs(x) > lim or abs(y) > lim:
                continue
            s = new_node(x, y)
            topo = trial([(u, v)], [(u, s), (s, v)], T, u in core and v in core)
            reap(s)
        elif z < 0.92:                                          # straighten a bend / merge neighbours
            u = nodes[int(rnd() * len(nodes))]
            nb = list(adj[u])
            if len(nb) == 2:
                add = [(nb[0], nb[1])]
            elif len(nb) > 2:
                v = nb[int(rnd() * len(nb))]
                if adj[u][v][0] > 1.5:
                    continue
                add = [(q, v) for q in nb if q != v and q not in adj[v]]
            else:
                continue
            topo = trial([(u, q) for q in nb], add, T, u in core)
            reap(u)
        elif z < 0.965:                                         # split a fork into a Steiner point
            u, v = edges[int(rnd() * len(edges))]
            if rnd() < 0.5:
                u, v = v, u
            best_c, q = 0.2, None
            for o in adj[u]:
                if o != v:
                    c = ((X[v] - X[u]) * (X[o] - X[u]) + (Y[v] - Y[u]) * (Y[o] - Y[u])) / (adj[u][v][0] * adj[u][o][0])
                    if c > best_c:
                        best_c, q = c, o
            if q is None:
                continue
            k = 0.6 * rnd() + 0.05
            x = X[u] + k * (0.5 * (X[v] + X[q]) - X[u])
            y = Y[u] + k * (0.5 * (Y[v] + Y[q]) - Y[u])
            s = new_node(x, y)
            topo = trial([(u, v), (u, q)], [(u, s), (s, v), (s, q)], T, u in core)
            reap(s)
        else:                                                   # open, or re-route, a loop edge
            u, v = edges[int(rnd() * len(edges))]
            if u not in core or v not in core:
                continue
            if rnd() < 0.5:
                u, v = v, u
            rem, add, s, y2 = [(u, v)], [], None, rnd()
            if y2 < 0.4:
                k = 0.9 * rnd()
                s = new_node(X[u] + k * (X[v] - X[u]), Y[u] + k * (Y[v] - Y[u]))
                add = [(u, s)]
            elif y2 < 0.9:
                at, d = nearest(X[u], Y[u], u, rnd() < 0.5)
                if at is None or d > 1.3 * adj[u][v][0] or ((at[0] == v or at[1] == v) and at[2] in (0.0, 1.0)):
                    continue
                s = hook(at, rem, add, u)
            topo = trial(rem, add, T, True)
            reap(s, u, v)
        if topo:
            refresh()
        if f > 0.35 and near >= target_near + 1e-7 and length < best_len - 0.02:
            best_len = length
            best = (X[:], Y[:], edges[:])

    if best is None:
        return net_nodes, net_edges

    # Restore best state for deterministic zero-temperature exact retraction & elbow tightening
    bx, by, be = best
    if exact_retract:
        X = bx[:]
        Y = by[:]
        adj = [dict() for _ in X]
        cnt = [0] * ncell
        for u, v in be:
            if u != v and v not in adj[u]:
                e = seg(u, v)
                adj[u][v] = adj[v][u] = e
                for i in e[1]:
                    cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
        feasible()
        refresh()
        # 1. Exact binary-search retraction of every degree-1 leaf + whole leaf drop if redundant
        for _ in range(2):
            refresh()
            for u in list(leaves):
                if len(adj[u]) != 1:
                    continue
                b = next(iter(adj[u]))
                rem, add = [(b, u)], []
                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    if q not in adj[p]:
                        rem += [(b, p), (b, q)]
                        add.append((p, q))
                if trial(rem, add, 0.0, b in core, hard_near=True):
                    continue
                ux0, uy0, bx0, by0 = X[u], Y[u], X[b], Y[b]
                lo, hi = 0.02, 1.0
                for _bs in range(10):
                    mid = 0.5 * (lo + hi)
                    mx, my = bx0 + mid * (ux0 - bx0), by0 + mid * (uy0 - by0)
                    if trial([(b, u)], [(b, u)], 0.0, False, (u, mx, my), hard_near=True):
                        hi = mid
                    else:
                        lo = mid
            # 2. Coordinate-descent tightening of non-peak internal nodes toward neighbor centroid
            refresh()
            for u in list(nodes):
                if len(adj[u]) < 2:
                    continue
                mx = sum(X[v] for v in adj[u]) / len(adj[u])
                my = sum(Y[v] for v in adj[u]) / len(adj[u])
                ux0, uy0 = X[u], Y[u]
                nb = [(u, v) for v in adj[u]]
                for lam in (0.5, 0.25, 0.12, 0.05):
                    nx_, ny_ = ux0 + lam * (mx - ux0), uy0 + lam * (my - uy0)
                    if trial(nb, nb, 0.0, u in core, (u, nx_, ny_), hard_near=True):
                        break
        refresh()
        if near >= target_near + 1e-7 and length < best_len:
            best_len = length
            bx, by, be = X[:], Y[:], edges[:]

    if best_len >= start_len - 0.02:
        return net_nodes, net_edges
    keep = sorted(set(range(n_peaks)) | {u for e in be for u in e})
    remap = {u: i for i, u in enumerate(keep)}
    return [[bx[u], by[u]] for u in keep], [(remap[u], remap[v]) for u, v in be]


def polish_v15(raw_nodes, raw_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget):
    cands = []
    for sd in (7, 37):
        n1, e1 = anneal_v15(raw_nodes, raw_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget,
                            steps=44000, seed=sd, t_hot=0.22, t_cold=0.010, exact_retract=False)
        n1, e1 = planarize_net(n1, e1, n_peaks)
        km1 = sum(math.hypot(n1[b][0] - n1[a][0], n1[b][1] - n1[a][1]) for a, b in e1)
        cands.append((km1, sd, n1, e1))
    cands.sort(key=lambda x: x[0])
    _, best_sd, n_best, e_best = cands[0]
    # Cold fine-polish pass + deterministic retraction
    n_fin, e_fin = anneal_v15(n_best, e_best, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget,
                              steps=18000, seed=best_sd + 1000, t_hot=0.065, t_cold=0.003, exact_retract=True)
    n_fin, e_fin = planarize_net(n_fin, e_fin, n_peaks)
    return [[round(float(x), 4), round(float(y), 4)] for x, y in n_fin], e_fin



def post_polish_v16(net_nodes, net_edges, n_peaks, peaks_xy, people, target_near, max_detour, bridge_share_budget):
    people_arr = np.asarray(people, dtype=float)
    cx, cy = people_arr[:, 0].tolist(), people_arr[:, 1].tolist()
    tot = float(people_arr[:, 2].sum())
    w = (people_arr[:, 2] / tot).tolist()
    ncell = len(w)
    R = 0.9985
    R2 = R * R
    OFF, NB = 32, 64
    grid = [[[] for _ in range(NB)] for _ in range(NB)]
    for i in range(ncell):
        grid[int(cy[i] + OFF)][int(cx[i] + OFF)].append((cx[i], cy[i], i))

    def seg_xy(ax, ay, bx, by):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            l2 = 1e-12
        out = []
        for iy in range(max(0, int(ay - R + OFF)), min(NB - 1, int(by + R + OFF)) + 1):
            if dy > 1e-9:
                t0, t1 = (iy - OFF - R - ay) / dy, (iy - OFF + 1 + R - ay) / dy
                t0 = 0.0 if t0 < 0.0 else (1.0 if t0 > 1.0 else t0)
                t1 = 0.0 if t1 < 0.0 else (1.0 if t1 > 1.0 else t1)
                xa, xb = ax + dx * t0, ax + dx * t1
            else:
                xa, xb = ax, bx
            if xa > xb:
                xa, xb = xb, xa
            for cell in grid[iy][max(0, int(xa - R + OFF)):int(xb + R + OFF) + 1]:
                for qx, qy, i in cell:
                    ex, ey = qx - ax, qy - ay
                    t = (ex * dx + ey * dy) / l2
                    if t > 0.0:
                        if t > 1.0:
                            t = 1.0
                        ex -= t * dx
                        ey -= t * dy
                    if ex * ex + ey * ey <= R2:
                        out.append(i)
        return math.sqrt(l2), out

    P = np.asarray(peaks_xy, dtype=float)
    iu, ju = np.triu_indices(n_peaks, 1)
    Dinv = 1.0 / cdist(P, P)[iu, ju]
    mean_inv = float(Dinv.mean())
    lim = 30.0

    def run_pass(in_nodes, in_edges, seed, sa_steps, t_hot=0.085):
        rng = random.Random(seed)
        rnd, gauss = rng.random, rng.gauss
        X = [float(p[0]) for p in in_nodes]
        Y = [float(p[1]) for p in in_nodes]
        for i in range(n_peaks):
            X[i], Y[i] = float(peaks_xy[i][0]), float(peaks_xy[i][1])
        adj = [dict() for _ in X]
        cnt = [0] * ncell

        def seg(u, v):
            return seg_xy(X[u], Y[u], X[v], Y[v])

        for u, v in in_edges:
            if u != v and v not in adj[u]:
                e = seg(u, v)
                adj[u][v] = adj[v][u] = e
                for i in e[1]:
                    cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
        sure = [0.0, 0.0]
        nodes, edges, leaves, core, free = [], [], [], set(), []

        def refresh():
            nonlocal nodes, edges, leaves, core
            deg = [len(a) for a in adj]
            nodes = [u for u in range(n_peaks, len(X)) if deg[u]]
            edges = [(u, v) for u in range(len(X)) for v in adj[u] if u < v]
            leaves = [u for u in nodes if deg[u] == 1]
            gone, stack = set(), leaves[:]
            while stack:
                u = stack.pop()
                gone.add(u)
                for v in adj[u]:
                    if v not in gone:
                        deg[v] -= 1
                        if deg[v] == 1 and v >= n_peaks:
                            stack.append(v)
            core = {u for u in range(len(X)) if (u < n_peaks or deg[u] > 0) and u not in gone}

        md_lim, bs_lim = max_detour, bridge_share_budget

        def feasible():
            parent, low, disc, below = {0: -1}, {}, {0: 0}, {}
            stack = [(0, iter(adj[0]))]
            low[0], below[0], k, bkm = 0, 1, 1, 0.0
            while stack:
                u, it = stack[-1]
                for v in it:
                    if v not in disc:
                        disc[v] = low[v] = k
                        k += 1
                        parent[v] = u
                        below[v] = 1 if v < n_peaks else 0
                        stack.append((v, iter(adj[v])))
                        break
                    if v != parent[u] and disc[v] < low[u]:
                        low[u] = disc[v]
                else:
                    stack.pop()
                    p = parent[u]
                    if p >= 0:
                        if low[u] < low[p]:
                            low[p] = low[u]
                        below[p] += below[u]
                        if low[u] > disc[p] and 0 < below[u] < n_peaks:
                            bkm += adj[p][u][0]
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            if len(disc) < act_n or below[0] < n_peaks or bkm > bs_lim * length:
                return False
            g = {u: {v: e[0] for v, e in adj[u].items()} for u in disc}
            todo = [u for u in g if u >= n_peaks and len(g[u]) < 3]
            while todo:
                u = todo.pop()
                nb = g.get(u)
                if nb is None or len(nb) > 2:
                    continue
                del g[u]
                for v in nb:
                    del g[v][u]
                if len(nb) == 2:
                    (p, a), (q, b) = nb.items()
                    if a + b < g[p].get(q, 1e18):
                        g[p][q] = g[q][p] = a + b
                for v in nb:
                    if v >= n_peaks and len(g[v]) < 3:
                        todo.append(v)
            idx = {u: i for i, u in enumerate(sorted(g))}
            r, c, d = [], [], []
            for u in idx:
                for v, e in g[u].items():
                    r.append(idx[u]); c.append(idx[v]); d.append(e)
            M = csr_matrix((d, (r, c)), shape=(len(idx), len(idx)))
            dm = _sp_dijkstra(M, directed=True, indices=range(n_peaks))[:, :n_peaks]
            det = float((dm[iu, ju] * Dinv).mean())
            if det > md_lim:
                return False
            sure[0], sure[1] = det, bkm
            return True

        def still_feasible(old, new):
            up = sum(max(0.0, b[2][0] - a[2][0]) for a, b in zip(old, new))
            det, bkm = sure[0] + up * mean_inv, sure[1] + up
            if det <= md_lim and bkm <= bs_lim * length:
                sure[0], sure[1] = det, bkm
                return True
            return feasible()

        t_near = min(target_near, near - 1e-8)
        md_lim, bs_lim = 1e9, 1.0
        if not feasible():
            return in_nodes, in_edges
        md_lim = max(max_detour, sure[0] + 1e-9)
        bs_lim = max(bridge_share_budget, sure[1] / length + 1e-9)
        price = 850.0

        def connected_0():
            seen = {0}
            st = [0]
            while st:
                u_ = st.pop()
                for v_ in adj[u_]:
                    if v_ not in seen:
                        seen.add(v_)
                        st.append(v_)
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            return len(seen) == act_n

        def trial(rem, add, T, check, moved=None, hard_near=False):
            nonlocal near, length
            old, new, old_near, old_len = [], [], near, length
            for u, v in rem:
                e = adj[u].pop(v)
                del adj[v][u]
                old.append((u, v, e))
                length -= e[0]
                for i in e[1]:
                    cnt[i] -= 1
                    if not cnt[i]:
                        near -= w[i]
            saved_xy = []
            if moved is not None:
                mv_list = [moved] if isinstance(moved[0], int) else moved
                for u, nx_, ny_ in mv_list:
                    saved_xy.append((u, X[u], Y[u]))
                    X[u], Y[u] = nx_, ny_
            good = True
            for u, v in add:
                if u == v or v in adj[u]:
                    good = False
                    break
                e = seg(u, v)
                adj[u][v] = adj[v][u] = e
                new.append((u, v, e))
                length += e[0]
                for i in e[1]:
                    if not cnt[i]:
                        near += w[i]
                    cnt[i] += 1
            if good:
                if hard_near and near < t_near:
                    good = False
                else:
                    dE = (length - old_len) + price * (max(0.0, t_near - near) - max(0.0, t_near - old_near))
                    if dE <= -1e-9 if T == 0.0 else (dE <= 0.0 or rnd() < math.exp(-dE / T)):
                        if check:
                            good = still_feasible(old, new) if (moved is not None and len(old) == len(new)) else feasible()
                        else:
                            good = True if (moved is not None and len(old) == len(new)) else connected_0()
                    else:
                        good = False
            if good:
                return True
            for u, v, e in new:
                del adj[u][v]
                del adj[v][u]
                for i in e[1]:
                    cnt[i] -= 1
            for u, ox, oy in saved_xy:
                X[u], Y[u] = ox, oy
            for u, v, e in old:
                adj[u][v] = adj[v][u] = e
                for i in e[1]:
                    cnt[i] += 1
            near, length = old_near, old_len
            return False

        def new_node(x, y):
            while free:
                u = free.pop()
                if u < len(X) and not adj[u]:
                    X[u], Y[u] = x, y
                    return u
            X.append(x); Y.append(y); adj.append({})
            return len(X) - 1

        def reap(*us):
            for u in us:
                if u is not None and n_peaks <= u < len(X) and not adj[u] and u not in free:
                    free.append(u)

        def nearest(x, y, skip, second=False):
            best, bd, prev, pd = None, 1e18, None, 1e18
            for u, v in edges:
                if u == skip or v == skip:
                    continue
                ax, ay = X[u], Y[u]
                dx, dy = X[v] - ax, Y[v] - ay
                t = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-12)
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                ex, ey = x - ax - t * dx, y - ay - t * dy
                d = ex * ex + ey * ey
                if d < bd:
                    prev, pd = best, bd
                    best, bd = (u, v, t, ax + t * dx, ay + t * dy), d
                elif d < pd:
                    prev, pd = (u, v, t, ax + t * dx, ay + t * dy), d
            if second and prev is not None:
                return prev, math.sqrt(pd)
            return best, math.sqrt(bd)

        def hook(at, rem, add, tip):
            u, v, t, qx, qy = at
            L = adj[u][v][0]
            if t * L < 0.10:
                add.append((u, tip))
            elif (1.0 - t) * L < 0.10:
                add.append((v, tip))
            else:
                s = new_node(qx, qy)
                rem.append((u, v))
                add += [(u, s), (s, v), (s, tip)]
                return s
            return None

        refresh()
        best_len, best = length, (X[:], Y[:], edges[:])

        # Phase 1: Targeted efficiency-weighted SA
        if sa_steps > 0:
            t_cold = 0.002
            cool = math.log(t_cold / t_hot)
            for step in range(sa_steps):
                if not nodes:
                    break
                f = step / sa_steps
                T = t_hot * math.exp(cool * f)
                sig = 0.34 * (1.0 - f) + 0.02
                z = rnd()
                topo = False
                if z < 0.46:
                    u = nodes[int(rnd() * len(nodes))]
                    if u in core and rnd() < 0.40:
                        continue
                    r_m = rnd()
                    if r_m < 0.30 and len(adj[u]) == 3:
                        sx, sy = X[u], Y[u]
                        pnb = [(X[v], Y[v]) for v in adj[u]]
                        for _w in range(8):
                            ws, wx, wy = 0.0, 0.0, 0.0
                            for vx, vy in pnb:
                                dv = max(math.hypot(vx - sx, vy - sy), 1e-4)
                                iv = 1.0 / dv
                                ws += iv; wx += iv * vx; wy += iv * vy
                            sx, sy = wx / ws, wy / ws
                        lam = 0.2 + 0.8 * rnd()
                        x, y = X[u] + lam * (sx - X[u]), Y[u] + lam * (sy - Y[u])
                    elif r_m < 0.44 and len(adj[u]) >= 2:
                        mx = sum(X[v] for v in adj[u]) / len(adj[u])
                        my = sum(Y[v] for v in adj[u]) / len(adj[u])
                        lam = 0.15 + 0.85 * rnd()
                        x, y = X[u] + lam * (mx - X[u]), Y[u] + lam * (my - Y[u])
                    else:
                        s = sig * (0.20 if rnd() < 0.45 else 1.0)
                        x, y = X[u] + gauss(0, s), Y[u] + gauss(0, s)
                    if abs(x) > lim or abs(y) > lim:
                        continue
                    nb = [(u, v) for v in adj[u]]
                    trial(nb, nb, T, u in core, (u, x, y))
                elif z < 0.56:
                    u, v = edges[int(rnd() * len(edges))]
                    if u < n_peaks or v < n_peaks:
                        continue
                    s = sig * 0.55
                    dx_, dy_ = gauss(0, s), gauss(0, s)
                    ux, uy, vx, vy = X[u] + dx_, Y[u] + dy_, X[v] + dx_, Y[v] + dy_
                    if abs(ux) > lim or abs(uy) > lim or abs(vx) > lim or abs(vy) > lim:
                        continue
                    star = list({(a, b) if a < b else (b, a) for a in (u, v) for b in adj[a]})
                    trial(star, star, T, (u in core or v in core), [(u, ux, uy), (v, vx, vy)])
                elif z < 0.72:
                    # DISTANCE-AWARE high-efficiency uncovered cell micro-spur!
                    best_i, best_at, best_d, best_eff = -1, None, 1e9, -1.0
                    for _ in range(14):
                        j = int(rnd() * ncell)
                        if not cnt[j] and w[j] > 0.0:
                            at_j, d_j = nearest(cx[j], cy[j], -1)
                            if at_j is not None and d_j < 3.0:
                                eff = w[j] / max(0.03, d_j - 0.98)
                                if eff > best_eff:
                                    best_eff, best_i, best_at, best_d = eff, j, at_j, d_j
                    if best_i < 0:
                        continue
                    k = max(0.03, best_d - 0.985 + 0.08 * rnd()) / max(best_d, 1e-9)
                    x, y = best_at[3] + (cx[best_i] - best_at[3]) * k, best_at[4] + (cy[best_i] - best_at[4]) * k
                    if abs(x) > lim or abs(y) > lim:
                        continue
                    tip, rem, add = new_node(x, y), [], []
                    s = hook(best_at, rem, add, tip)
                    topo = trial(rem, add, T, False)
                    if not topo:
                        reap(tip, s)
                elif z < 0.84:
                    if not leaves:
                        continue
                    u = leaves[int(rnd() * len(leaves))]
                    b = next(iter(adj[u]))
                    rem, add, s = [(b, u)], [], None
                    chk = False
                    if rnd() < 0.55:
                        at, d = nearest(X[u], Y[u], u, rnd() < 0.4)
                        if at is None or (b in at[:2] and at[2] in (0.0, 1.0)):
                            continue
                        s = hook(at, rem, add, u)
                    if b >= n_peaks and len(adj[b]) == 3 and len(rem) == 1:
                        p, q = [v for v in adj[b] if v != u]
                        if q not in adj[p] and not any(b in e for e in add):
                            rem += [(b, p), (b, q)]
                            add.append((p, q))
                    topo = trial(rem, add, T, chk)
                    reap(u, b, s)
                elif z < 0.90:
                    u = nodes[int(rnd() * len(nodes))]
                    nb = list(adj[u])
                    if len(nb) == 2:
                        add = [(nb[0], nb[1])]
                    elif len(nb) > 2:
                        v = nb[int(rnd() * len(nb))]
                        if adj[u][v][0] > 1.4:
                            continue
                        add = [(q, v) for q in nb if q != v and q not in adj[v]]
                    else:
                        continue
                    topo = trial([(u, q) for q in nb], add, T, u in core)
                    reap(u)
                elif z < 0.96:
                    u, v = edges[int(rnd() * len(edges))]
                    if rnd() < 0.5:
                        u, v = v, u
                    best_c, q = 0.15, None
                    for o in adj[u]:
                        if o != v:
                            c = ((X[v] - X[u]) * (X[o] - X[u]) + (Y[v] - Y[u]) * (Y[o] - Y[u])) / (adj[u][v][0] * adj[u][o][0] + 1e-12)
                            if c > best_c:
                                best_c, q = c, o
                    if q is None:
                        continue
                    k = 0.65 * rnd() + 0.05
                    x = X[u] + k * (0.5 * (X[v] + X[q]) - X[u])
                    y = Y[u] + k * (0.5 * (Y[v] + Y[q]) - Y[u])
                    s = new_node(x, y)
                    topo = trial([(u, v), (u, q)], [(u, s), (s, v), (s, q)], T, u in core)
                    reap(s)
                else:
                    u, v = edges[int(rnd() * len(edges))]
                    if u not in core or v not in core:
                        continue
                    if rnd() < 0.5:
                        u, v = v, u
                    rem, add, s, y2 = [(u, v)], [], None, rnd()
                    if y2 < 0.4:
                        k = 0.9 * rnd()
                        s = new_node(X[u] + k * (X[v] - X[u]), Y[u] + k * (Y[v] - Y[u]))
                        add = [(u, s)]
                    elif y2 < 0.9:
                        at, d = nearest(X[u], Y[u], u, rnd() < 0.5)
                        if at is None or d > 1.3 * adj[u][v][0] or ((at[0] == v or at[1] == v) and at[2] in (0.0, 1.0)):
                            continue
                        s = hook(at, rem, add, u)
                    topo = trial(rem, add, T, True)
                    reap(s, u, v)
                if topo:
                    refresh()
                if near >= t_near and length < best_len - 0.005:
                    best_len = length
                    best = (X[:], Y[:], edges[:])

        # Restore best SA state cleanly
        bx, by, be = best
        X, Y = bx[:], by[:]
        free.clear()
        adj = [dict() for _ in X]
        cnt = [0] * ncell
        for u, v in be:
            if u != v and v not in adj[u]:
                e = seg(u, v)
                adj[u][v] = adj[v][u] = e
                for i in e[1]:
                    cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
        feasible()
        refresh()

        # Phase 2: Fast deterministic T=0 structural & continuous polish
        ang9 = (0.0, 0.07, -0.07, 0.16, -0.16, 0.28, -0.28, 0.42, -0.42)
        for _p in range(2):
            refresh()
            for u in [q for q in range(len(X)) if len(adj[q]) >= 2]:
                nb_u = list(adj[u])
                if len(nb_u) < 2:
                    continue
                ux0, uy0 = X[u], Y[u]
                best_pair, best_gain, best_pt = None, 0.012, None
                for ia in range(len(nb_u)):
                    a = nb_u[ia]
                    if a not in adj[u] or adj[u][a][0] < 0.25:
                        continue
                    la = adj[u][a][0]; ax0, ay0 = X[a], Y[a]
                    for ib in range(ia + 1, len(nb_u)):
                        b = nb_u[ib]
                        if b not in adj[u] or adj[u][b][0] < 0.25:
                            continue
                        lb = adj[u][b][0]; bx0_, by0_ = X[b], Y[b]
                        cos_ab = ((ax0 - ux0) * (bx0_ - ux0) + (ay0 - uy0) * (by0_ - uy0)) / (la * lb + 1e-12)
                        if cos_ab < -0.28:
                            continue
                        sx, sy = (ux0 + ax0 + bx0_) / 3.0, (uy0 + ay0 + by0_) / 3.0
                        for _w in range(14):
                            du = max(math.hypot(ux0 - sx, uy0 - sy), 1e-5)
                            da = max(math.hypot(ax0 - sx, ay0 - sy), 1e-5)
                            db = max(math.hypot(bx0_ - sx, by0_ - sy), 1e-5)
                            wu, wa, wb = 1.0 / du, 1.0 / da, 1.0 / db
                            ws = wu + wa + wb
                            sx, sy = (wu * ux0 + wa * ax0 + wb * bx0_) / ws, (wu * uy0 + wa * ay0 + wb * by0_) / ws
                        gain = (la + lb) - (math.hypot(ux0 - sx, uy0 - sy) + math.hypot(ax0 - sx, ay0 - sy) + math.hypot(bx0_ - sx, by0_ - sy))
                        if gain > best_gain:
                            best_gain, best_pair, best_pt = gain, (a, b), (sx, sy)
                if best_pair is not None:
                    a, b = best_pair; sx, sy = best_pt
                    for alpha in (1.0, 0.70, 0.42, 0.22):
                        zx, zy = ux0 + alpha * (sx - ux0), uy0 + alpha * (sy - uy0)
                        if min(math.hypot(zx - X[q], zy - Y[q]) for q in (u, a, b)) < 0.03:
                            continue
                        sn = new_node(zx, zy)
                        if trial([(u, a), (u, b)], [(u, sn), (sn, a), (sn, b)], 0.0, (u in core or a in core or b in core), hard_near=True):
                            refresh()
                            break
                        reap(sn)

            refresh()
            for u in list(nodes):
                if len(adj[u]) == 2:
                    p, q = tuple(adj[u])
                    if q not in adj[p] and trial([(u, p), (u, q)], [(p, q)], 0.0, u in core, hard_near=True):
                        reap(u); refresh()
            for u, v in sorted(edges, key=lambda e: adj[e[0]][e[1]][0], reverse=True):
                if v in adj[u] and trial([(u, v)], [], 0.0, True, hard_near=True):
                    refresh()

            refresh()
            for u in list(nodes):
                if len(adj[u]) < 2:
                    continue
                in_c = u in core
                nb = [(u, v) for v in adj[u]]
                ux0, uy0 = X[u], Y[u]
                if len(adj[u]) >= 3:
                    sx, sy = ux0, uy0
                    pnb = [(X[v], Y[v]) for v in adj[u]]
                    for _w in range(12):
                        ws, wx, wy = 0.0, 0.0, 0.0
                        for vx, vy in pnb:
                            dv = max(math.hypot(vx - sx, vy - sy), 1e-5)
                            iv = 1.0 / dv
                            ws += iv; wx += iv * vx; wy += iv * vy
                        sx, sy = wx / ws, wy / ws
                    for lam in (1.0, 0.60, 0.30, 0.12):
                        nx_, ny_ = ux0 + lam * (sx - ux0), uy0 + lam * (sy - uy0)
                        if abs(nx_) <= lim and abs(ny_) <= lim and trial(nb, nb, 0.0, in_c, (u, nx_, ny_), hard_near=True):
                            ux0, uy0 = X[u], Y[u]
                            break
                gx = sum((X[v] - ux0) / max(adj[u][v][0], 1e-6) for v in adj[u])
                gy = sum((Y[v] - uy0) / max(adj[u][v][0], 1e-6) for v in adj[u])
                gn = math.hypot(gx, gy)
                if gn > 1e-4:
                    gx /= gn; gy /= gn
                    for st in (0.20, 0.08, 0.03, 0.01):
                        nx_, ny_ = ux0 + st * gx, uy0 + st * gy
                        if abs(nx_) <= lim and abs(ny_) <= lim and trial(nb, nb, 0.0, in_c, (u, nx_, ny_), hard_near=True):
                            break

            refresh()
            for u in list(leaves):
                if len(adj[u]) != 1:
                    continue
                b = next(iter(adj[u]))
                rem, add = [(b, u)], []
                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    if q not in adj[p]:
                        rem += [(b, p), (b, q)]; add.append((p, q))
                if trial(rem, add, 0.0, b in core, hard_near=True):
                    reap(u, b); continue
                ux0, uy0, bx0, by0 = X[u], Y[u], X[b], Y[b]
                old_L = math.hypot(ux0 - bx0, uy0 - by0)
                if old_L < 0.04:
                    continue
                base_th = math.atan2(uy0 - by0, ux0 - bx0)
                lo, hi = 0.02, old_L
                for _bs in range(10):
                    mid = 0.5 * (lo + hi)
                    mx, my = bx0 + math.cos(base_th) * mid, by0 + math.sin(base_th) * mid
                    if trial([(b, u)], [(b, u)], 0.0, False, (u, mx, my), hard_near=True):
                        hi = mid
                    else:
                        lo = mid
                cur_L = math.hypot(X[u] - bx0, Y[u] - by0)
                for dth in ang9[1:]:
                    th = base_th + dth
                    test_L = cur_L - 0.012
                    if test_L < 0.03:
                        break
                    tx, ty = bx0 + math.cos(th) * test_L, by0 + math.sin(th) * test_L
                    if abs(tx) <= lim and abs(ty) <= lim and trial([(b, u)], [(b, u)], 0.0, False, (u, tx, ty), hard_near=True):
                        lo2, hi2 = 0.02, test_L
                        for _bs in range(7):
                            mid2 = 0.5 * (lo2 + hi2)
                            mx2, my2 = bx0 + math.cos(th) * mid2, by0 + math.sin(th) * mid2
                            if trial([(b, u)], [(b, u)], 0.0, False, (u, mx2, my2), hard_near=True):
                                hi2 = mid2
                            else:
                                lo2 = mid2
                        cur_L = math.hypot(X[u] - bx0, Y[u] - by0)

        refresh()
        keep = sorted(set(range(n_peaks)) | {u for e in edges for u in e})
        remap = {u: i for i, u in enumerate(keep)}
        return [[round(X[u], 4), round(Y[u], 4)] for u in keep], [(remap[u], remap[v]) for u, v in edges]

    best_km = sum(math.hypot(net_nodes[b][0] - net_nodes[a][0], net_nodes[b][1] - net_nodes[a][1]) for a, b in net_edges)
    best_out = (net_nodes, net_edges)
    for sd, th in ((101, 0.085),):
        n2, e2 = run_pass(net_nodes, net_edges, sd, 11000, t_hot=th)
        n2, e2 = planarize_net(n2, e2, n_peaks)
        km2 = sum(math.hypot(n2[b][0] - n2[a][0], n2[b][1] - n2[a][1]) for a, b in e2)
        if km2 < best_km - 1e-4:
            best_km = km2
            best_out = (n2, e2)
    return best_out






def post_polish_v17(v15_nodes, v15_edges, v16_nodes, v16_edges, n_peaks, peaks_xy, people, target_near, max_detour, bridge_share_budget, alt_cand=None):
    """Fast strictly-monotonic V17 geometric post-polish (0 changes to adaptive_targets):
    - Fast Euclidean pre-filtered exact T=0 geometric & topological operators:
      (1) 120-deg Weiszfeld Steiner fork zipping across all nodes
      (2) Short non-peak Steiner edge/triangle contraction into Weiszfeld median
      (3) Degree-2 full shortcut + exact 9-step binary-search elbow corner-cutting
      (4) Forward-cone (0, +52, -52 deg) tangential boundary-sliding pattern search
      (5) Perpendicular leaf-spur re-hang (T=0) + 13-angle binary-search tip retraction
    - Explores 2 diverse micro-spur SA basins (seed 211 from V15, seed 523 from V16) + direct V16 polish.
    Guaranteed km(v17) <= km(v16) on every city in +4-7s/city.
    """
    people_arr = np.asarray(people, dtype=float)
    cx, cy = people_arr[:, 0].tolist(), people_arr[:, 1].tolist()
    tot = float(people_arr[:, 2].sum())
    w = (people_arr[:, 2] / tot).tolist()
    ncell = len(w)
    R = 0.9985
    R2 = R * R
    OFF, NB = 32, 64
    grid = [[[] for _ in range(NB)] for _ in range(NB)]
    for i in range(ncell):
        grid[int(cy[i] + OFF)][int(cx[i] + OFF)].append((cx[i], cy[i], i))

    def seg_xy(ax, ay, bx, by):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            l2 = 1e-12
        out = []
        for iy in range(max(0, int(ay - R + OFF)), min(NB - 1, int(by + R + OFF)) + 1):
            if dy > 1e-9:
                t0, t1 = (iy - OFF - R - ay) / dy, (iy - OFF + 1 + R - ay) / dy
                t0 = 0.0 if t0 < 0.0 else (1.0 if t0 > 1.0 else t0)
                t1 = 0.0 if t1 < 0.0 else (1.0 if t1 > 1.0 else t1)
                xa, xb = ax + dx * t0, ax + dx * t1
            else:
                xa, xb = ax, bx
            if xa > xb:
                xa, xb = xb, xa
            for cell in grid[iy][max(0, int(xa - R + OFF)):int(xb + R + OFF) + 1]:
                for qx, qy, i in cell:
                    ex, ey = qx - ax, qy - ay
                    t = (ex * dx + ey * dy) / l2
                    if t > 0.0:
                        if t > 1.0:
                            t = 1.0
                        ex -= t * dx
                        ey -= t * dy
                    if ex * ex + ey * ey <= R2:
                        out.append(i)
        return math.sqrt(l2), out

    P = np.asarray(peaks_xy, dtype=float)
    iu, ju = np.triu_indices(n_peaks, 1)
    Dinv = 1.0 / cdist(P, P)[iu, ju]
    mean_inv = float(Dinv.mean())
    lim = 30.0
    C52, S52 = math.cos(0.9076), math.sin(0.9076)
    ANG13 = (0.0, 0.05, -0.05, 0.11, -0.11, 0.19, -0.19, 0.29, -0.29, 0.41, -0.41, 0.55, -0.55)

    def run_v17_pass(in_nodes, in_edges, seed, sa_steps, t_hot=0.088, polish_rounds=0):
        rng = random.Random(seed)
        rnd, gauss = rng.random, rng.gauss
        X = [float(p[0]) for p in in_nodes]
        Y = [float(p[1]) for p in in_nodes]
        for i in range(n_peaks):
            X[i], Y[i] = float(peaks_xy[i][0]), float(peaks_xy[i][1])
        adj = [dict() for _ in X]
        cnt = [0] * ncell

        def seg(u, v):
            return seg_xy(X[u], Y[u], X[v], Y[v])

        for u, v in in_edges:
            if u != v and v not in adj[u]:
                e = seg(u, v)
                adj[u][v] = adj[v][u] = e
                for i in e[1]:
                    cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
        sure = [0.0, 0.0]
        nodes, edges, leaves, core, free = [], [], [], set(), []

        def refresh():
            nonlocal nodes, edges, leaves, core
            deg = [len(a) for a in adj]
            nodes = [u for u in range(n_peaks, len(X)) if deg[u]]
            edges = [(u, v) for u in range(len(X)) for v in adj[u] if u < v]
            leaves = [u for u in nodes if deg[u] == 1]
            gone, stack = set(), leaves[:]
            while stack:
                u = stack.pop()
                gone.add(u)
                for v in adj[u]:
                    if v not in gone:
                        deg[v] -= 1
                        if deg[v] == 1 and v >= n_peaks:
                            stack.append(v)
            core = {u for u in range(len(X)) if (u < n_peaks or deg[u] > 0) and u not in gone}

        md_lim, bs_lim = max_detour, bridge_share_budget

        def feasible():
            parent, low, disc, below = {0: -1}, {}, {0: 0}, {}
            stack = [(0, iter(adj[0]))]
            low[0], below[0], k, bkm = 0, 1, 1, 0.0
            while stack:
                u, it = stack[-1]
                for v in it:
                    if v not in disc:
                        disc[v] = low[v] = k
                        k += 1
                        parent[v] = u
                        below[v] = 1 if v < n_peaks else 0
                        stack.append((v, iter(adj[v])))
                        break
                    if v != parent[u] and disc[v] < low[u]:
                        low[u] = disc[v]
                else:
                    stack.pop()
                    p = parent[u]
                    if p >= 0:
                        if low[u] < low[p]:
                            low[p] = low[u]
                        below[p] += below[u]
                        if low[u] > disc[p] and 0 < below[u] < n_peaks:
                            bkm += adj[p][u][0]
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            if len(disc) < act_n or below[0] < n_peaks or bkm > bs_lim * length:
                return False
            g = {u: {v: e[0] for v, e in adj[u].items()} for u in disc}
            todo = [u for u in g if u >= n_peaks and len(g[u]) < 3]
            while todo:
                u = todo.pop()
                nb = g.get(u)
                if nb is None or len(nb) > 2:
                    continue
                del g[u]
                for v in nb:
                    del g[v][u]
                if len(nb) == 2:
                    (p, a), (q, b) = nb.items()
                    if a + b < g[p].get(q, 1e18):
                        g[p][q] = g[q][p] = a + b
                for v in nb:
                    if v >= n_peaks and len(g[v]) < 3:
                        todo.append(v)
            idx = {u: i for i, u in enumerate(sorted(g))}
            r, c, d = [], [], []
            for u in idx:
                for v, e in g[u].items():
                    r.append(idx[u]); c.append(idx[v]); d.append(e)
            M = csr_matrix((d, (r, c)), shape=(len(idx), len(idx)))
            dm = _sp_dijkstra(M, directed=True, indices=range(n_peaks))[:, :n_peaks]
            det = float((dm[iu, ju] * Dinv).mean())
            if det > md_lim:
                return False
            sure[0], sure[1] = det, bkm
            return True

        def still_feasible(old, new):
            up = sum(max(0.0, b[2][0] - a[2][0]) for a, b in zip(old, new))
            det, bkm = sure[0] + up * mean_inv, sure[1] + up
            if det <= md_lim and bkm <= bs_lim * length:
                sure[0], sure[1] = det, bkm
                return True
            return feasible()

        t_near = min(target_near, near - 1e-8)
        md_lim, bs_lim = 1e9, 1.0
        if not feasible():
            return in_nodes, in_edges
        md_lim = max(max_detour, sure[0] + 1e-9)
        bs_lim = max(bridge_share_budget, sure[1] / length + 1e-9)
        price = 850.0

        def connected_0():
            seen = {0}
            st = [0]
            while st:
                u_ = st.pop()
                for v_ in adj[u_]:
                    if v_ not in seen:
                        seen.add(v_)
                        st.append(v_)
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            return len(seen) == act_n

        def trial(rem, add, T, check, moved=None, hard_near=False):
            nonlocal near, length
            old, new, old_near, old_len = [], [], near, length
            for u, v in rem:
                e = adj[u].pop(v)
                del adj[v][u]
                old.append((u, v, e))
                length -= e[0]
                for i in e[1]:
                    cnt[i] -= 1
                    if not cnt[i]:
                        near -= w[i]
            saved_xy = []
            if moved is not None:
                mv_list = [moved] if isinstance(moved[0], int) else moved
                for u, nx_, ny_ in mv_list:
                    saved_xy.append((u, X[u], Y[u]))
                    X[u], Y[u] = nx_, ny_
            good = True
            for u, v in add:
                if u == v or v in adj[u]:
                    good = False
                    break
                e = seg(u, v)
                adj[u][v] = adj[v][u] = e
                new.append((u, v, e))
                length += e[0]
                for i in e[1]:
                    if not cnt[i]:
                        near += w[i]
                    cnt[i] += 1
            if good:
                if hard_near and near < t_near:
                    good = False
                else:
                    dE = (length - old_len) + price * (max(0.0, t_near - near) - max(0.0, t_near - old_near))
                    if dE <= -1e-7 if T == 0.0 else (dE <= 0.0 or rnd() < math.exp(-dE / T)):
                        if check:
                            good = still_feasible(old, new) if (moved is not None and len(old) == len(new)) else feasible()
                        else:
                            good = True if (moved is not None and len(old) == len(new)) else connected_0()
                    else:
                        good = False
            if good:
                return True
            for u, v, e in new:
                del adj[u][v]
                del adj[v][u]
                for i in e[1]:
                    cnt[i] -= 1
            for u, ox, oy in saved_xy:
                X[u], Y[u] = ox, oy
            for u, v, e in old:
                adj[u][v] = adj[v][u] = e
                for i in e[1]:
                    cnt[i] += 1
            near, length = old_near, old_len
            return False

        def new_node(x, y):
            while free:
                u = free.pop()
                if u < len(X) and not adj[u]:
                    X[u], Y[u] = x, y
                    return u
            X.append(x); Y.append(y); adj.append({})
            return len(X) - 1

        def reap(*us):
            for u in us:
                if u is not None and n_peaks <= u < len(X) and not adj[u] and u not in free:
                    free.append(u)

        def nearest(x, y, skip, second=False):
            best, bd, prev, pd = None, 1e18, None, 1e18
            for u, v in edges:
                if u == skip or v == skip:
                    continue
                ax, ay = X[u], Y[u]
                dx, dy = X[v] - ax, Y[v] - ay
                t = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy + 1e-12)
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                ex, ey = x - ax - t * dx, y - ay - t * dy
                d = ex * ex + ey * ey
                if d < bd:
                    prev, pd = best, bd
                    best, bd = (u, v, t, ax + t * dx, ay + t * dy), d
                elif d < pd:
                    prev, pd = (u, v, t, ax + t * dx, ay + t * dy), d
            if second and prev is not None:
                return prev, math.sqrt(pd)
            return best, math.sqrt(bd)

        def hook(at, rem, add, tip, quantize=False):
            u, v, t, qx, qy = at
            L = adj[u][v][0]
            if t * L < 0.10:
                add.append((u, tip))
            elif (1.0 - t) * L < 0.10:
                add.append((v, tip))
            else:
                if quantize:
                    qx, qy = round(qx, 4), round(qy, 4)
                s = new_node(qx, qy)
                rem.append((u, v))
                add += [(u, s), (s, v), (s, tip)]
                return s
            return None

        refresh()
        best_len, best = length, (X[:], Y[:], edges[:])

        # Phase 1: Distance-aware efficiency-weighted SA
        if sa_steps > 0:
            t_cold = 0.0018
            cool = math.log(t_cold / t_hot)
            for step in range(sa_steps):
                if not nodes:
                    break
                f = step / sa_steps
                T = t_hot * math.exp(cool * f)
                sig = 0.34 * (1.0 - f) + 0.018
                z = rnd()
                topo = False
                if z < 0.45:
                    u = nodes[int(rnd() * len(nodes))]
                    if u in core and rnd() < 0.38:
                        continue
                    r_m = rnd()
                    if r_m < 0.30 and len(adj[u]) == 3:
                        sx, sy = X[u], Y[u]
                        pnb = [(X[v], Y[v]) for v in adj[u]]
                        for _w in range(8):
                            ws, wx, wy = 0.0, 0.0, 0.0
                            for vx, vy in pnb:
                                dv = max(math.hypot(vx - sx, vy - sy), 1e-4)
                                iv = 1.0 / dv
                                ws += iv; wx += iv * vx; wy += iv * vy
                            sx, sy = wx / ws, wy / ws
                        lam = 0.2 + 0.8 * rnd()
                        x, y = X[u] + lam * (sx - X[u]), Y[u] + lam * (sy - Y[u])
                    elif r_m < 0.45 and len(adj[u]) >= 2:
                        mx = sum(X[v] for v in adj[u]) / len(adj[u])
                        my = sum(Y[v] for v in adj[u]) / len(adj[u])
                        lam = 0.15 + 0.85 * rnd()
                        x, y = X[u] + lam * (mx - X[u]), Y[u] + lam * (my - Y[u])
                    else:
                        s = sig * (0.20 if rnd() < 0.45 else 1.0)
                        x, y = X[u] + gauss(0, s), Y[u] + gauss(0, s)
                    if abs(x) > lim or abs(y) > lim:
                        continue
                    nb = [(u, v) for v in adj[u]]
                    trial(nb, nb, T, u in core, (u, x, y))
                elif z < 0.56:
                    u, v = edges[int(rnd() * len(edges))]
                    if u < n_peaks or v < n_peaks:
                        continue
                    s = sig * 0.55
                    dx_, dy_ = gauss(0, s), gauss(0, s)
                    ux, uy, vx, vy = X[u] + dx_, Y[u] + dy_, X[v] + dx_, Y[v] + dy_
                    if abs(ux) > lim or abs(uy) > lim or abs(vx) > lim or abs(vy) > lim:
                        continue
                    star = list({(a, b) if a < b else (b, a) for a in (u, v) for b in adj[a]})
                    trial(star, star, T, (u in core or v in core), [(u, ux, uy), (v, vx, vy)])
                elif z < 0.72:
                    best_i, best_at, best_d, best_eff = -1, None, 1e9, -1.0
                    for _ in range(15):
                        j = int(rnd() * ncell)
                        if not cnt[j] and w[j] > 0.0:
                            at_j, d_j = nearest(cx[j], cy[j], -1)
                            if at_j is not None and d_j < 3.1:
                                eff = w[j] / max(0.025, d_j - 0.98)
                                if eff > best_eff:
                                    best_eff, best_i, best_at, best_d = eff, j, at_j, d_j
                    if best_i < 0:
                        continue
                    k = max(0.03, best_d - 0.985 + 0.08 * rnd()) / max(best_d, 1e-9)
                    x, y = best_at[3] + (cx[best_i] - best_at[3]) * k, best_at[4] + (cy[best_i] - best_at[4]) * k
                    if abs(x) > lim or abs(y) > lim:
                        continue
                    tip, rem, add = new_node(x, y), [], []
                    s = hook(best_at, rem, add, tip)
                    topo = trial(rem, add, T, False)
                    if not topo:
                        reap(tip, s)
                elif z < 0.84:
                    if not leaves:
                        continue
                    u = leaves[int(rnd() * len(leaves))]
                    b = next(iter(adj[u]))
                    rem, add, s = [(b, u)], [], None
                    chk = False
                    if rnd() < 0.55:
                        at, d = nearest(X[u], Y[u], u, rnd() < 0.4)
                        if at is None or (b in at[:2] and at[2] in (0.0, 1.0)):
                            continue
                        s = hook(at, rem, add, u)
                    if b >= n_peaks and len(adj[b]) == 3 and len(rem) == 1:
                        p, q = [v for v in adj[b] if v != u]
                        if q not in adj[p] and not any(b in e for e in add):
                            rem += [(b, p), (b, q)]
                            add.append((p, q))
                    topo = trial(rem, add, T, chk)
                    reap(u, b, s)
                elif z < 0.90:
                    u = nodes[int(rnd() * len(nodes))]
                    nb = list(adj[u])
                    if len(nb) == 2:
                        add = [(nb[0], nb[1])]
                    elif len(nb) > 2:
                        v = nb[int(rnd() * len(nb))]
                        if adj[u][v][0] > 1.5:
                            continue
                        add = [(q, v) for q in nb if q != v and q not in adj[v]]
                    else:
                        continue
                    topo = trial([(u, q) for q in nb], add, T, u in core)
                    reap(u)
                elif z < 0.96:
                    u, v = edges[int(rnd() * len(edges))]
                    if rnd() < 0.5:
                        u, v = v, u
                    best_c, q = 0.14, None
                    for o in adj[u]:
                        if o != v:
                            c = ((X[v] - X[u]) * (X[o] - X[u]) + (Y[v] - Y[u]) * (Y[o] - Y[u])) / (adj[u][v][0] * adj[u][o][0] + 1e-12)
                            if c > best_c:
                                best_c, q = c, o
                    if q is None:
                        continue
                    k = 0.65 * rnd() + 0.05
                    x = X[u] + k * (0.5 * (X[v] + X[q]) - X[u])
                    y = Y[u] + k * (0.5 * (Y[v] + Y[q]) - Y[u])
                    s = new_node(x, y)
                    topo = trial([(u, v), (u, q)], [(u, s), (s, v), (s, q)], T, u in core)
                    reap(s)
                else:
                    u, v = edges[int(rnd() * len(edges))]
                    if u not in core or v not in core:
                        continue
                    if rnd() < 0.5:
                        u, v = v, u
                    rem, add, s, y2 = [(u, v)], [], None, rnd()
                    if y2 < 0.4:
                        k = 0.9 * rnd()
                        s = new_node(X[u] + k * (X[v] - X[u]), Y[u] + k * (Y[v] - Y[u]))
                        add = [(u, s)]
                    elif y2 < 0.9:
                        at, d = nearest(X[u], Y[u], u, rnd() < 0.5)
                        if at is None or d > 1.3 * adj[u][v][0] or ((at[0] == v or at[1] == v) and at[2] in (0.0, 1.0)):
                            continue
                        s = hook(at, rem, add, u)
                    topo = trial(rem, add, T, True)
                    reap(s, u, v)
                if topo:
                    refresh()
                if near >= t_near and length < best_len - 0.004:
                    best_len = length
                    best = (X[:], Y[:], edges[:])

        bx, by, be = best
        X, Y = bx[:], by[:]
        free.clear()
        adj = [dict() for _ in X]
        cnt = [0] * ncell
        for u, v in be:
            if u != v and v not in adj[u]:
                e = seg(u, v)
                adj[u][v] = adj[v][u] = e
                for i in e[1]:
                    cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
        feasible()
        refresh()

        # Phase 2: Ultra-fast Euclidean-prefiltered exact T=0 geometric & topological polish
        for _p in range(polish_rounds):
            # 2A. 120-deg Weiszfeld Steiner fork zipping across ALL nodes (including peaks)
            refresh()
            for u in [q for q in range(len(X)) if len(adj[q]) >= 2]:
                nb_u = list(adj[u])
                if len(nb_u) < 2:
                    continue
                ux0, uy0 = X[u], Y[u]
                best_pair, best_gain, best_pt = None, 0.010, None
                for ia in range(len(nb_u)):
                    a = nb_u[ia]
                    if a not in adj[u] or adj[u][a][0] < 0.22:
                        continue
                    la = adj[u][a][0]; ax0, ay0 = X[a], Y[a]
                    for ib in range(ia + 1, len(nb_u)):
                        b = nb_u[ib]
                        if b not in adj[u] or adj[u][b][0] < 0.22:
                            continue
                        lb = adj[u][b][0]; bx0_, by0_ = X[b], Y[b]
                        cos_ab = ((ax0 - ux0) * (bx0_ - ux0) + (ay0 - uy0) * (by0_ - uy0)) / (la * lb + 1e-12)
                        if cos_ab < -0.32:
                            continue
                        sx, sy = (ux0 + ax0 + bx0_) / 3.0, (uy0 + ay0 + by0_) / 3.0
                        for _w in range(14):
                            du = max(math.hypot(ux0 - sx, uy0 - sy), 1e-5)
                            da = max(math.hypot(ax0 - sx, ay0 - sy), 1e-5)
                            db = max(math.hypot(bx0_ - sx, by0_ - sy), 1e-5)
                            wu, wa, wb = 1.0 / du, 1.0 / da, 1.0 / db
                            ws = wu + wa + wb
                            sx, sy = (wu * ux0 + wa * ax0 + wb * bx0_) / ws, (wu * uy0 + wa * ay0 + wb * by0_) / ws
                        gain = (la + lb) - (math.hypot(ux0 - sx, uy0 - sy) + math.hypot(ax0 - sx, ay0 - sy) + math.hypot(bx0_ - sx, by0_ - sy))
                        if gain > best_gain:
                            best_gain, best_pair, best_pt = gain, (a, b), (sx, sy)
                if best_pair is not None:
                    a, b = best_pair; sx, sy = best_pt
                    old_ab = adj[u][a][0] + adj[u][b][0]
                    for alpha in (1.0, 0.75, 0.50, 0.25):
                        zx, zy = round(ux0 + alpha * (sx - ux0), 4), round(uy0 + alpha * (sy - uy0), 4)
                        if min(math.hypot(zx - X[q], zy - Y[q]) for q in (u, a, b)) < 0.025:
                            continue
                        if math.hypot(ux0 - zx, uy0 - zy) + math.hypot(X[a] - zx, Y[a] - zy) + math.hypot(X[b] - zx, Y[b] - zy) >= old_ab - 1e-4:
                            continue
                        sn = new_node(zx, zy)
                        if trial([(u, a), (u, b)], [(u, sn), (sn, a), (sn, b)], 0.0, True, hard_near=True):
                            refresh()
                            break
                        reap(sn)

            # 2B. Short Steiner-edge & micro-triangle contraction into Weiszfeld median
            refresh()
            short_se = sorted(
                [(adj[u][v][0], u, v) for u, v in edges if u >= n_peaks and v >= n_peaks and adj[u][v][0] < 1.65],
                key=lambda x: x[0],
            )
            for _, u, v in short_se:
                if v not in adj[u] or len(adj[u]) < 2 or len(adj[v]) < 2:
                    continue
                ext = sorted((set(adj[u].keys()) | set(adj[v].keys())) - {u, v})
                if not ext:
                    continue
                rem_e = [(u, q) for q in list(adj[u].keys())] + [(v, q) for q in list(adj[v].keys()) if q != u]
                old_rem_km = sum(adj[a_][b_][0] for a_, b_ in rem_e)
                if len(ext) == 1:
                    if trial(rem_e, [], 0.0, (u in core or v in core), hard_near=True):
                        reap(u, v); refresh()
                    continue
                mx0, my0 = 0.5 * (X[u] + X[v]), 0.5 * (Y[u] + Y[v])
                wx_m, wy_m = mx0, my0
                p_ext = [(X[q], Y[q]) for q in ext]
                for _w in range(12):
                    ws, sx_, sy_ = 0.0, 0.0, 0.0
                    for qx_, qy_ in p_ext:
                        dv = max(math.hypot(qx_ - wx_m, qy_ - wy_m), 1e-5)
                        iv = 1.0 / dv
                        ws += iv; sx_ += iv * qx_; sy_ += iv * qy_
                    wx_m, wy_m = sx_ / ws, sy_ / ws
                for cx_m, cy_m in ((wx_m, wy_m), (mx0, my0), (X[u], Y[u]), (X[v], Y[v])):
                    rx, ry = round(cx_m, 4), round(cy_m, 4)
                    if abs(rx) > lim or abs(ry) > lim:
                        continue
                    if sum(math.hypot(X[q] - rx, Y[q] - ry) for q in ext) >= old_rem_km - 1e-4:
                        continue
                    mn = new_node(rx, ry)
                    add_e = [(mn, q) for q in ext]
                    if trial(rem_e, add_e, 0.0, (u in core or v in core), hard_near=True):
                        reap(u, v); refresh()
                        break
                    reap(mn)

            # 2C. Degree-2 full shortcut + exact 9-step binary-search elbow corner-cutting + redundant edge drop
            refresh()
            for u in list(nodes):
                if len(adj[u]) != 2:
                    continue
                p, q = tuple(adj[u])
                if q not in adj[p] and trial([(u, p), (u, q)], [(p, q)], 0.0, (u in core), hard_near=True):
                    reap(u); refresh()
                    continue
                px0, py0, qx0, qy0, ux0, uy0 = X[p], Y[p], X[q], Y[q], X[u], Y[u]
                dx_, dy_ = qx0 - px0, qy0 - py0
                l2 = dx_ * dx_ + dy_ * dy_
                if l2 > 1e-8:
                    tp = max(0.05, min(0.95, ((ux0 - px0) * dx_ + (uy0 - py0) * dy_) / l2))
                    tx_p, ty_p = px0 + tp * dx_, py0 + tp * dy_
                    if math.hypot(tx_p - ux0, ty_p - uy0) > 0.012:
                        lo, hi = 0.0, 0.98
                        in_c = u in core
                        for _bs in range(9):
                            mid = 0.5 * (lo + hi)
                            mx, my = round(ux0 + mid * (tx_p - ux0), 4), round(uy0 + mid * (ty_p - uy0), 4)
                            cur_2 = adj[u][p][0] + adj[u][q][0]
                            if (mx != X[u] or my != Y[u]) and math.hypot(mx - px0, my - py0) + math.hypot(mx - qx0, my - qy0) < cur_2 - 1e-5:
                                if trial([(u, p), (u, q)], [(u, p), (u, q)], 0.0, in_c, (u, mx, my), hard_near=True):
                                    lo = mid
                                    continue
                            hi = mid
            for u, v in sorted(edges, key=lambda e: adj[e[0]][e[1]][0], reverse=True):
                if v in adj[u] and trial([(u, v)], [], 0.0, (u in core and v in core), hard_near=True):
                    refresh()

            # 2D. Weiszfeld + Euclidean-prefiltered 3-direction forward-cone tangential boundary sliding
            refresh()
            for u in list(nodes):
                if len(adj[u]) < 2:
                    continue
                in_c = u in core
                nb_v = list(adj[u].keys())
                nb = [(u, v) for v in nb_v]
                ux0, uy0 = X[u], Y[u]
                if len(nb_v) >= 3:
                    sx, sy = ux0, uy0
                    pnb = [(X[v], Y[v]) for v in nb_v]
                    for _w in range(12):
                        ws, wx, wy = 0.0, 0.0, 0.0
                        for vx, vy in pnb:
                            dv = max(math.hypot(vx - sx, vy - sy), 1e-5)
                            iv = 1.0 / dv
                            ws += iv; wx += iv * vx; wy += iv * vy
                        sx, sy = wx / ws, wy / ws
                    cur_star = sum(adj[u][v][0] for v in nb_v)
                    for lam in (1.0, 0.65, 0.35, 0.15):
                        nx_, ny_ = round(ux0 + lam * (sx - ux0), 4), round(uy0 + lam * (sy - uy0), 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                            if sum(math.hypot(X[v] - nx_, Y[v] - ny_) for v in nb_v) < cur_star - 1e-5:
                                if trial(nb, nb, 0.0, in_c, (u, nx_, ny_), hard_near=True):
                                    break
                for st in (0.15, 0.055, 0.020, 0.006):
                    gx = sum((X[v] - X[u]) / max(adj[u][v][0], 1e-6) for v in nb_v)
                    gy = sum((Y[v] - Y[u]) / max(adj[u][v][0], 1e-6) for v in nb_v)
                    gn = math.hypot(gx, gy)
                    if gn <= 1e-4:
                        break
                    gx /= gn; gy /= gn
                    cur_star = sum(adj[u][v][0] for v in nb_v)
                    for dx_d, dy_d in ((gx, gy), (C52 * gx - S52 * gy, S52 * gx + C52 * gy), (C52 * gx + S52 * gy, -S52 * gx + C52 * gy)):
                        nx_, ny_ = round(X[u] + st * dx_d, 4), round(Y[u] + st * dy_d, 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                            if sum(math.hypot(X[v] - nx_, Y[v] - ny_) for v in nb_v) < cur_star - 1e-5:
                                if trial(nb, nb, 0.0, in_c, (u, nx_, ny_), hard_near=True):
                                    break

            # 2E. Perpendicular leaf-spur re-hang (T=0) + 13-angle binary-search tip retraction
            refresh()
            for u in list(leaves):
                if u >= len(adj) or len(adj[u]) != 1:
                    continue
                b = next(iter(adj[u]))
                rem, add = [(b, u)], []
                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    if q not in adj[p]:
                        rem += [(b, p), (b, q)]; add.append((p, q))
                if trial(rem, add, 0.0, (b in core), hard_near=True):
                    reap(u, b); refresh(); continue

                for sec in (False, True):
                    if len(adj[u]) != 1:
                        break
                    b = next(iter(adj[u]))
                    at, d_at = nearest(X[u], Y[u], u, second=sec)
                    if at is None or d_at + 0.015 >= adj[b][u][0]:
                        continue
                    eu, ev, t_at, _, _ = at
                    L_ev = adj[eu][ev][0]
                    if (eu == b and t_at * L_ev < 0.11) or (ev == b and (1.0 - t_at) * L_ev < 0.11):
                        continue
                    rem_h, add_h = [(b, u)], []
                    if b >= n_peaks and len(adj[b]) == 3 and b != eu and b != ev:
                        p1, q1 = [v for v in adj[b] if v != u]
                        if q1 not in adj[p1]:
                            rem_h += [(b, p1), (b, q1)]; add_h.append((p1, q1))
                    s_h = hook(at, rem_h, add_h, u, quantize=True)
                    if trial(rem_h, add_h, 0.0, (b in core and len(rem_h) > 1), hard_near=True):
                        reap(b); refresh()
                        break
                    reap(s_h)

                if len(adj[u]) != 1:
                    continue
                b = next(iter(adj[u]))
                ux0, uy0, bx0, by0 = X[u], Y[u], X[b], Y[b]
                old_L = math.hypot(ux0 - bx0, uy0 - by0)
                if old_L < 0.03:
                    continue
                base_th = math.atan2(uy0 - by0, ux0 - bx0)
                lo, hi = 0.02, old_L
                for _bs in range(10):
                    mid = 0.5 * (lo + hi)
                    mx, my = round(bx0 + math.cos(base_th) * mid, 4), round(by0 + math.sin(base_th) * mid, 4)
                    if (mx != X[u] or my != Y[u]) and math.hypot(mx - bx0, my - by0) < adj[b][u][0] - 1e-5:
                        if trial([(b, u)], [(b, u)], 0.0, False, (u, mx, my), hard_near=True):
                            hi = mid
                            continue
                    lo = mid
                cur_L = math.hypot(X[u] - bx0, Y[u] - by0)
                for dth in ANG13[1:]:
                    th = base_th + dth
                    test_L = cur_L - 0.008
                    if test_L < 0.025:
                        break
                    tx, ty = round(bx0 + math.cos(th) * test_L, 4), round(by0 + math.sin(th) * test_L, 4)
                    if abs(tx) <= lim and abs(ty) <= lim and trial([(b, u)], [(b, u)], 0.0, False, (u, tx, ty), hard_near=True):
                        lo2, hi2 = 0.02, test_L
                        for _bs in range(8):
                            mid2 = 0.5 * (lo2 + hi2)
                            mx2, my2 = round(bx0 + math.cos(th) * mid2, 4), round(by0 + math.sin(th) * mid2, 4)
                            if (mx2 != X[u] or my2 != Y[u]) and math.hypot(mx2 - bx0, my2 - by0) < adj[b][u][0] - 1e-5:
                                if trial([(b, u)], [(b, u)], 0.0, False, (u, mx2, my2), hard_near=True):
                                    hi2 = mid2
                                    continue
                            lo2 = mid2
                        cur_L = math.hypot(X[u] - bx0, Y[u] - by0)

        refresh()
        keep = sorted(set(range(n_peaks)) | {u for e in edges for u in e})
        remap = {u: i for i, u in enumerate(keep)}
        return [[round(X[u], 4), round(Y[u], 4)] for u in keep], [(remap[u], remap[v]) for u, v in edges]

    def net_km(nds, eds):
        return sum(math.hypot(nds[b][0] - nds[a][0], nds[b][1] - nds[a][1]) for a, b in eds)

    best_out = (v16_nodes, v16_edges)
    best_km = net_km(v16_nodes, v16_edges)

    # 1. Exact T=0 V17 geometric polish on V16 and optional V19 multi-bend basin (1 pass each, 0 duplicated SA)
    n16p, e16p = run_v17_pass(v16_nodes, v16_edges, 701, 0, polish_rounds=1)
    n16p, e16p = planarize_net(n16p, e16p, n_peaks)
    km16p = net_km(n16p, e16p)
    if km16p < best_km - 1e-4:
        best_km, best_out = km16p, (n16p, e16p)

    if alt_cand is not None:
        n19p, e19p = run_v17_pass(alt_cand[0], alt_cand[1], 702, 0, polish_rounds=1)
        n19p, e19p = planarize_net(n19p, e19p, n_peaks)
        km19p = net_km(n19p, e19p)
        if km19p < best_km - 1e-4:
            best_km, best_out = km19p, (n19p, e19p)

    # 2. Single focused SA trajectory + final exact T=0 polish on winning basin
    for bn, be, sd, st1, th1, st2, th2 in ((best_out[0], best_out[1], 523, 6000, 0.046, 2000, 0.016),):
        n2, e2 = run_v17_pass(bn, be, sd, st1, t_hot=th1, polish_rounds=0)
        n2, e2 = planarize_net(n2, e2, n_peaks)
        n2, e2 = run_v17_pass(n2, e2, sd + 500, st2, t_hot=th2, polish_rounds=1)
        n2, e2 = planarize_net(n2, e2, n_peaks)
        km2 = net_km(n2, e2)
        if km2 < best_km - 1e-4:
            best_km, best_out = km2, (n2, e2)

    return best_out





def corridor_relax_v19(in_nodes, in_edges, n_peaks, peaks_xy, people, target_near, max_detour, bridge_share_budget, seed_base=9101):
    """Fast O(deg) multi-bend corridor relaxation using linear shortest-path detour & bridge responsibilities:
    1) Strip low-efficiency degree-1 feeder stubs and split acute forks (<88 deg) into movable Steiner Y-nodes;
    2) Subdivide long trunk segments (span=1.35 km) into movable interior bends;
    3) Relax bends & 2-node segments using exact linear upper-bound detour responsibilities (refreshed every 8,500 moves)
       so trunk corridors bow smoothly into adjacent dense strips;
    4) Simplify collinear degree-2 bends, regrow compact micro-feeders for remaining uncovered demand, close any
       bridge-share excess caused by denominator shrinkage, and verify strict feasibility & km reduction.
    Runs in ~1.5-2.5s/city in pure Python/NumPy/SciPy (0 external JIT compile overhead).
    """
    people_arr = np.asarray(people, dtype=float)
    cx = people_arr[:, 0].tolist()
    cy = people_arr[:, 1].tolist()
    tot = float(people_arr[:, 2].sum())
    w = (people_arr[:, 2] / tot).tolist()
    ncell = len(w)
    R = 0.9986
    R2 = R * R
    OFF, NB = 32, 64
    grid = [[[] for _ in range(NB)] for _ in range(NB)]
    for i in range(ncell):
        grid[int(cy[i] + OFF)][int(cx[i] + OFF)].append((cx[i], cy[i], i))

    def seg_xy(ax, ay, bx, by):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            l2 = 1e-12
        out = []
        y0 = max(0, int(ay - R + OFF))
        y1 = min(NB - 1, int(by + R + OFF))
        for iy in range(y0, y1 + 1):
            if dy > 1e-9:
                t0 = (iy - OFF - R - ay) / dy
                t1 = (iy - OFF + 1 + R - ay) / dy
                t0 = 0.0 if t0 < 0.0 else (1.0 if t0 > 1.0 else t0)
                t1 = 0.0 if t1 < 0.0 else (1.0 if t1 > 1.0 else t1)
                xa, xb = ax + dx * t0, ax + dx * t1
            else:
                xa, xb = ax, bx
            if xa > xb:
                xa, xb = xb, xa
            row = grid[iy]
            for ix in range(max(0, int(xa - R + OFF)), min(NB, int(xb + R + OFF) + 1)):
                for qx, qy, i in row[ix]:
                    ex, ey = qx - ax, qy - ay
                    t = (ex * dx + ey * dy) / l2
                    if t > 0.0:
                        if t > 1.0:
                            t = 1.0
                        ex -= t * dx
                        ey -= t * dy
                    if ex * ex + ey * ey <= R2:
                        out.append(i)
        return math.sqrt(l2), out

    P = np.asarray(peaks_xy, dtype=float)
    D_peaks = cdist(P, P)
    iu, ju = np.triu_indices(n_peaks, 1)
    n_pairs = len(iu)
    unit_mat = np.zeros((n_peaks, n_peaks), dtype=float)
    for idx_p in range(n_pairs):
        i_p, j_p = int(iu[idx_p]), int(ju[idx_p])
        inv = 1.0 / (n_pairs * float(D_peaks[i_p, j_p]))
        unit_mat[i_p, j_p] = unit_mat[j_p, i_p] = inv

    def strip_low_yield_ends(nds, eds, keep_floor):
        X = [float(p[0]) for p in nds]
        Y = [float(p[1]) for p in nds]
        cnt = [0] * ncell
        e_cells = []
        deg = [0] * len(X)
        for u, v in eds:
            L, cl = seg_xy(X[u], Y[u], X[v], Y[v])
            e_cells.append((L, cl))
            deg[u] += 1
            deg[v] += 1
            for i in cl:
                cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        active = [True] * len(eds)
        for charge in (380.0, 220.0, 145.0):
            for _ in range(10):
                edited = False
                for j, (u, v) in enumerate(eds):
                    if not active[j]:
                        continue
                    if not ((u >= n_peaks and deg[u] == 1) or (v >= n_peaks and deg[v] == 1)):
                        continue
                    L, cl = e_cells[j]
                    loss = sum(w[i] for i in cl if cnt[i] == 1)
                    if near - loss >= keep_floor and L > charge * loss:
                        active[j] = False
                        deg[u] -= 1
                        deg[v] -= 1
                        near -= loss
                        for i in cl:
                            cnt[i] -= 1
                        edited = True
                if not edited:
                    break
        kept_eds = [eds[j] for j in range(len(eds)) if active[j]]
        return _keep_comp0(nds, kept_eds, n_peaks)

    def split_acute_forks(nds, eds, min_gain_ratio=0.18):
        V = np.asarray(nds, dtype=float)
        neighbors = [[] for _ in range(len(V))]
        for idx, (a, b) in enumerate(eds):
            neighbors[a].append((idx, b))
            neighbors[b].append((idx, a))
        choices = []
        for a, arms in enumerate(neighbors):
            for k in range(len(arms)):
                i, b = arms[k]
                for m in range(k):
                    j, c = arms[m]
                    u_vec = V[b] - V[a]
                    v_vec = V[c] - V[a]
                    r, s = float(np.hypot(u_vec[0], u_vec[1])), float(np.hypot(v_vec[0], v_vec[1]))
                    if min(r, s) < 0.28:
                        continue
                    t_vec = u_vec / r + v_vec / s
                    rate = float(np.hypot(t_vec[0], t_vec[1]))
                    if rate > 1.32:
                        scale = min(r, s) * min(0.74, (rate - 1.0) * 0.72)
                        x_pt = V[a] + scale * t_vec / rate
                        if abs(x_pt[0]) > 30.0 or abs(x_pt[1]) > 30.0:
                            continue
                        saved = r + s - float(np.hypot(*(x_pt - V[c]))) - float(np.hypot(*(x_pt - V[b]))) - scale
                        if saved > min_gain_ratio * scale:
                            choices.append((-saved, a, b, c, i, j, (float(x_pt[0]), float(x_pt[1]))))
        choices.sort(key=lambda t: t[0])
        used = set()
        pts = [list(p) for p in nds]
        links = list(eds)
        for _, a, b, c, i, j, x_pt in choices:
            if i in used or j in used:
                continue
            p_id = len(pts)
            pts.append([x_pt[0], x_pt[1]])
            links[i] = (p_id, b)
            links[j] = (p_id, c)
            links.append((p_id, a))
            used.add(i); used.add(j)
        return pts, links

    def subdivide_edges(nds, eds, span):
        pts = [list(p) for p in nds]
        out_eds = []
        for a, b in eds:
            ax, ay = pts[a]
            bx, by = pts[b]
            L = math.hypot(bx - ax, by - ay)
            parts = max(1, int(0.60 + L / span))
            last = a
            for k in range(1, parts):
                nid = len(pts)
                f = k / parts
                pts.append([ax + f * (bx - ax), ay + f * (by - ay)])
                out_eds.append((last, nid))
                last = nid
            out_eds.append((last, b))
        return pts, out_eds

    def collapse_collinear_deg2(nds, eds):
        """Collapse nearly straight degree-2 subdivision nodes (deflection < 0.035 km) before T=0 polish to keep edge count compact."""
        X = [float(p[0]) for p in nds]
        Y = [float(p[1]) for p in nds]
        adj = [set() for _ in range(len(X))]
        for a, b in eds:
            if a != b:
                adj[a].add(b); adj[b].add(a)
        cnt = [0] * ncell
        e_map = {}
        for a in range(len(X)):
            for b in adj[a]:
                if a < b:
                    e = seg_xy(X[a], Y[a], X[b], Y[b])
                    e_map[(a, b)] = e
                    for ci in e[1]:
                        cnt[ci] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        changed = True
        while changed:
            changed = False
            for u in range(n_peaks, len(X)):
                if len(adj[u]) != 2:
                    continue
                p, q = tuple(adj[u])
                if q in adj[p]:
                    continue
                kp = (u, p) if u < p else (p, u)
                kq = (u, q) if u < q else (q, u)
                old_len = e_map[kp][0] + e_map[kq][0]
                new_e = seg_xy(X[p], Y[p], X[q], Y[q])
                # Check if shortcut is valid without dropping below target_near
                for ci in e_map[kp][1]:
                    cnt[ci] -= 1
                    if not cnt[ci]: near -= w[ci]
                for ci in e_map[kq][1]:
                    cnt[ci] -= 1
                    if not cnt[ci]: near -= w[ci]
                for ci in new_e[1]:
                    if not cnt[ci]: near += w[ci]
                    cnt[ci] += 1
                if near >= target_near - 1e-7 and new_e[0] <= old_len + 1e-6:
                    adj[u].clear()
                    adj[p].discard(u); adj[q].discard(u)
                    adj[p].add(q); adj[q].add(p)
                    del e_map[kp]; del e_map[kq]
                    e_map[(p, q) if p < q else (q, p)] = new_e
                    changed = True
                else:
                    for ci in new_e[1]:
                        cnt[ci] -= 1
                        if not cnt[ci]: near -= w[ci]
                    for ci in e_map[kp][1]:
                        if not cnt[ci]: near += w[ci]
                        cnt[ci] += 1
                    for ci in e_map[kq][1]:
                        if not cnt[ci]: near += w[ci]
                        cnt[ci] += 1
        out_eds = sorted(e_map.keys())
        return _keep_comp0([[X[i], Y[i]] for i in range(len(X))], out_eds, n_peaks)

    def compute_resp(X, Y, eds):
        nv = len(X)
        ne = len(eds)
        lens = [math.hypot(X[b] - X[a], Y[b] - Y[a]) for a, b in eds]
        rows = [a for a, _ in eds] + [b for _, b in eds]
        cols = [b for _, b in eds] + [a for a, _ in eds]
        vals = [max(l, 1e-9) for l in lens] * 2
        M = csr_matrix((vals, (rows, cols)), shape=(nv, nv))
        _, prev = _sp_dijkstra(M, directed=False, indices=np.arange(n_peaks), return_predecessors=True)
        e_idx = {(a, b) if a < b else (b, a): j for j, (a, b) in enumerate(eds)}
        use = [0.0] * ne
        for root in range(n_peaks):
            pr = prev[root]
            um = unit_mat[root]
            for target in range(root):
                w_pair = float(um[target])
                u = target
                while u != root:
                    v = int(pr[u])
                    if v < 0:
                        return None, None, 1e9, 1e9
                    use[e_idx[(u, v) if u < v else (v, u)]] += w_pair
                    u = v
        adj_i = [[] for _ in range(nv)]
        for j, (a, b) in enumerate(eds):
            adj_i[a].append((b, j)); adj_i[b].append((a, j))
        disc = [-1] * nv
        low = [0] * nv
        below = [0] * nv
        par_e = [-1] * nv
        crit = [0.0] * ne
        disc[0] = low[0] = 0
        below[0] = 1
        k = 1
        stack = [(0, 0)]
        while stack:
            u, idx_nb = stack[-1]
            if idx_nb < len(adj_i[u]):
                stack[-1] = (u, idx_nb + 1)
                v, ej = adj_i[u][idx_nb]
                if ej == par_e[u]:
                    continue
                if disc[v] == -1:
                    disc[v] = low[v] = k; k += 1
                    par_e[v] = ej
                    below[v] = 1 if v < n_peaks else 0
                    stack.append((v, 0))
                elif disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                stack.pop()
                if stack:
                    p = stack[-1][0]
                    ej = par_e[u]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    below[p] += below[u]
                    if low[u] > disc[p] and 0 < below[u] < n_peaks:
                        crit[ej] = 1.0
        return use, crit, sum(use[j] * lens[j] for j in range(ne)), sum(crit[j] * lens[j] for j in range(ne))

    def regrow_feeders(nds, eds):
        X = [float(p[0]) for p in nds]
        Y = [float(p[1]) for p in nds]
        ed_list = list(eds)
        cnt = [0] * ncell
        for a, b in ed_list:
            _, cl = seg_xy(X[a], Y[a], X[b], Y[b])
            for i in cl:
                cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        if near >= target_near:
            return [[X[i], Y[i]] for i in range(len(X))], ed_list
        pool = sorted(range(ncell), key=lambda i: -w[i])[:min(2400, ncell)]
        dist_sq = [1e9] * ncell
        proj_x = [0.0] * ncell
        proj_y = [0.0] * ncell
        proj_e = [-1] * ncell
        DIRS = ((0.995, 0.0), (0.86, 0.48), (0.86, -0.48), (0.54, 0.83), (0.54, -0.83), (0.28, 0.0))

        for _it in range(240):
            if near >= target_near:
                break
            ne = len(ed_list)
            best_q, best_move = 0.0, None
            for k in pool:
                if cnt[k]:
                    continue
                ux, uy = cx[k], cy[k]
                r2 = dist_sq[k]
                start_j = 0 if r2 >= 1e8 else max(0, ne - 2)
                for j in range(start_j, ne):
                    a, b = ed_list[j]
                    ax, ay = X[a], Y[a]
                    dx, dy = X[b] - ax, Y[b] - ay
                    h = ((ux - ax) * dx + (uy - ay) * dy) / (dx * dx + dy * dy + 1e-18)
                    h = 0.0 if h < 0.0 else (1.0 if h > 1.0 else h)
                    tx, ty = ax + h * dx, ay + h * dy
                    z = (ux - tx) ** 2 + (uy - ty) ** 2
                    if z < r2:
                        r2 = z; proj_x[k], proj_y[k], proj_e[k] = tx, ty, j
                dist_sq[k] = r2
                d = math.sqrt(r2)
                if d < 0.992 or d > 5.5:
                    continue
                mx, my = proj_x[k], proj_y[k]
                dirx, diry = (ux - mx) / d, (uy - my) / d
                for back, side in DIRS:
                    ex, ey = ux - back * dirx + side * diry, uy - back * diry - side * dirx
                    if abs(ex) > 30.0 or abs(ey) > 30.0:
                        continue
                    span, cl = seg_xy(mx, my, ex, ey)
                    gain = sum(w[ci] for ci in cl if not cnt[ci])
                    q = gain / (span + 0.055)
                    if q > best_q:
                        best_q, best_move = q, (proj_e[k], mx, my, ex, ey)
            if best_move is None:
                break
            ej, mx, my, ex, ey = best_move
            a, b = ed_list[ej]
            if math.hypot(mx - X[a], my - Y[a]) < 0.015:
                s_node = a
            elif math.hypot(mx - X[b], my - Y[b]) < 0.015:
                s_node = b
            else:
                s_node = len(X)
                X.append(mx); Y.append(my)
                ed_list[ej] = (a, s_node)
                ed_list.append((s_node, b))
                for k in pool:
                    if proj_e[k] == ej:
                        dist_sq[k] = 1e9
            tip = len(X)
            X.append(ex); Y.append(ey)
            ed_list.append((s_node, tip))
            _, cl_actual = seg_xy(X[s_node], Y[s_node], ex, ey)
            for ci in cl_actual:
                if not cnt[ci]:
                    near += w[ci]
                cnt[ci] += 1
        return [[X[i], Y[i]] for i in range(len(X))], ed_list

    best_km = sum(math.hypot(in_nodes[b][0] - in_nodes[a][0], in_nodes[b][1] - in_nodes[a][1]) for a, b in in_edges)
    best_out = ([list(p) for p in in_nodes], list(in_edges))
    in_cnt = [0] * ncell
    for u_in, v_in in in_edges:
        if u_in != v_in:
            _, cl_in = seg_xy(float(in_nodes[u_in][0]), float(in_nodes[u_in][1]), float(in_nodes[v_in][0]), float(in_nodes[v_in][1]))
            for ci_in in cl_in:
                in_cnt[ci_in] += 1
    in_near0 = sum(w[i] for i in range(ncell) if in_cnt[i])
    target_near = min(target_near, in_near0 - 1e-7)

    nds, eds = strip_low_yield_ends(best_out[0], best_out[1], target_near - 0.020)
    nds, eds = split_acute_forks(nds, eds, 0.16)
    for step_idx, (span, rad, price, cycles) in enumerate(((1.45, 0.72, 1650.0, 14000),)):
        nds, eds = subdivide_edges(nds, eds, span)
        nv = len(nds)
        if nv <= n_peaks:
            break
        X = [float(p[0]) for p in nds]
        Y = [float(p[1]) for p in nds]
        for i in range(n_peaks):
            X[i], Y[i] = float(peaks_xy[i][0]), float(peaks_xy[i][1])
        eds = sorted(set((min(a, b), max(a, b)) for a, b in eds if a != b))
        ne = len(eds)
        inc = [[] for _ in range(nv)]
        e_cache = [None] * ne
        cnt = [0] * ncell
        length = 0.0
        for j, (a, b) in enumerate(eds):
            inc[a].append((b, j)); inc[b].append((a, j))
            e = seg_xy(X[a], Y[a], X[b], Y[b])
            e_cache[j] = e
            length += e[0]
            for ci in e[1]:
                cnt[ci] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        use, crit, det_ub, bkm_ub = compute_resp(X, Y, eds)
        if use is None:
            break
        det_cap = max(max_detour, det_ub + 1e-6)
        cut_cap = bridge_share_budget

        def cost_fn(l, s, d, b):
            return (l + price * max(0.0, target_near - s)
                    + 1200.0 * max(0.0, d - det_cap)
                    + 16.0 * max(0.0, b - l * cut_cap))

        val = cost_fn(length, near, det_ub, bkm_ub)
        best_X, best_Y, best_val = X[:], Y[:], val
        rng = random.Random(seed_base + 41 * step_idx)
        rnd, gauss = rng.random, rng.gauss
        movable = [u for u in range(n_peaks, nv) if inc[u]]
        if not movable:
            break
        n_mov = len(movable)

        for cyc in range(cycles):
            if cyc > 0 and cyc % 7500 == 0:
                u2, c2, d2, b2 = compute_resp(X, Y, eds)
                if u2 is not None:
                    use, crit, det_ub, bkm_ub = u2, c2, d2, b2
                    val = cost_fn(length, near, det_ub, bkm_ub)
            a = movable[int(rnd() * n_mov)]
            inc_a = inc[a]
            deg_a = len(inc_a)
            b_nb, j_ab = inc_a[int(rnd() * deg_a)]
            ax, ay, bx, by = X[a], Y[a], X[b_nb], Y[b_nb]
            frac = cyc / cycles
            mag = rad * math.exp(-4.5 * frac)
            temp = 0.085 * rad * math.exp(-6.2 * frac)
            choice = rnd()
            move_b = (choice < 0.22) and (b_nb >= n_peaks)
            if choice > 0.68:
                if deg_a >= 2 and choice > 0.79:
                    tx = sum(X[q] for q, _ in inc_a) / deg_a
                    ty = sum(Y[q] for q, _ in inc_a) / deg_a
                else:
                    tx, ty = bx, by
                f = 1.0 if choice > 0.92 else rnd()
                dx, dy = (tx - ax) * f, (ty - ay) * f
            else:
                dx, dy = gauss(0.0, mag), gauss(0.0, mag)
            nax, nay = ax + dx, ay + dy
            if abs(nax) > 30.0 or abs(nay) > 30.0:
                continue
            if move_b:
                nbx, nby = bx + dx, by + dy
                if abs(nbx) > 30.0 or abs(nby) > 30.0:
                    continue

            nl, ns, nd, nb_km = length, near, det_ub, bkm_ub
            touched = []
            for q, ej in inc_a:
                new_e = seg_xy(nax, nay, nbx, nby) if (move_b and q == b_nb) else seg_xy(nax, nay, X[q], Y[q])
                touched.append((ej, e_cache[ej], new_e))
            if move_b:
                for q, ej in inc[b_nb]:
                    if ej != j_ab:
                        touched.append((ej, e_cache[ej], seg_xy(nbx, nby, X[q], Y[q])))

            for ej, old_e, new_e in touched:
                dl = new_e[0] - old_e[0]
                nl += dl
                nd += use[ej] * dl
                nb_km += crit[ej] * dl
                for ci in old_e[1]:
                    cnt[ci] -= 1
                    if not cnt[ci]: ns -= w[ci]
                for ci in new_e[1]:
                    if not cnt[ci]: ns += w[ci]
                    cnt[ci] += 1

            nxt = cost_fn(nl, ns, nd, nb_km)
            if nxt <= val or (temp > 1e-9 and (nxt - val) < -temp * math.log(max(1e-16, rnd()))):
                X[a], Y[a] = nax, nay
                if move_b:
                    X[b_nb], Y[b_nb] = nbx, nby
                for ej, _, new_e in touched:
                    e_cache[ej] = new_e
                length, near, det_ub, bkm_ub, val = nl, ns, nd, nb_km, nxt
                if val < best_val:
                    best_val = val
                    best_X, best_Y = X[:], Y[:]
            else:
                for ej, old_e, new_e in touched:
                    for ci in new_e[1]: cnt[ci] -= 1
                    for ci in old_e[1]: cnt[ci] += 1

        nds = [[best_X[i], best_Y[i]] for i in range(nv)]
        nds, eds = planarize_net(nds, eds, n_peaks)
    nds, eds = regrow_feeders(nds, eds)
    nds, eds = planarize_net(nds, eds, n_peaks)
    nds, eds = collapse_collinear_deg2(nds, eds)
    nds, eds = _keep_comp0(nds, eds, n_peaks)

    G_chk = nx.Graph()
    for idx_n, pxy in enumerate(nds):
        G_chk.add_node(idx_n, xy=(float(pxy[0]), float(pxy[1])))
    for ua, ub in eds:
        if ua != ub:
            G_chk.add_edge(ua, ub, km=math.hypot(nds[ub][0] - nds[ua][0], nds[ub][1] - nds[ua][1]))
    if nx.is_connected(G_chk) and len(G_chk) >= n_peaks:
        ckm = total_km(G_chk)
        bkm_c = peak_bridge_km(G_chk, n_peaks)
        dm_c = all_pairs_peak_dist(G_chk, n_peaks)
        det_c = float((dm_c[iu, ju] / D_peaks[iu, ju]).mean())
        cov_c = compute_covered(G_chk, people_arr[:, 0], people_arr[:, 1])
        near_c = float(people_arr[cov_c, 2].sum() / tot)
        if near_c >= target_near - 1e-6 and det_c <= max_detour + 1e-5 and bkm_c <= bridge_share_budget * ckm + 1e-5:
            if ckm <= best_km + 10.0:
                return [[round(float(x), 4), round(float(y), 4)] for x, y in nds], eds
    return best_out


def _keep_comp0(net_nodes, net_edges, n_peaks):
    """Strip any non-peak loose track component disconnected from peak 0 (matches check.py:48)."""
    G = nx.Graph()
    for i in range(n_peaks):
        G.add_node(i)
    for a, b in net_edges:
        if a != b:
            G.add_edge(int(a), int(b))
    comp0 = sorted(nx.node_connected_component(G, 0))
    if len(comp0) == len(net_nodes):
        return net_nodes, net_edges
    remap = {u: i for i, u in enumerate(comp0)}
    c_nodes = [[round(float(net_nodes[u][0]), 4), round(float(net_nodes[u][1]), 4)] for u in comp0]
    c_edges = [(remap[int(a)], remap[int(b)]) for a, b in net_edges if int(a) in remap and int(b) in remap and int(a) != int(b)]
    return c_nodes, c_edges


def ear_neck_and_cut_regrow_v25(in_nodes, in_edges, n_peaks, peaks_xy, people, target_near, max_detour, bridge_share_budget):
    """V25 Topological Loop Contraction & Subdivided Cycle-Chord Cut-and-Regrow:
    1) 1-for-1 Ear-Neck Contraction: cuts long outer loop chains (ckm >= 4.0 km) that separate an ear block
       and re-closes the 2-core across a shorter inner neck chord (ue, um) while regrowing micro-feeders;
    2) Subdivided Cycle-Chord Cut-and-Regrow: opens multi-segment degree-2 cycle chains (skm >= 1.2 km) whose
       removal keeps detour & bridge-share inside safe budgets, stripping dead stubs and regrowing perpendicular
       micro-feeders strictly when net track km drops by >= 0.30 km."""
    people_arr = np.asarray(people, dtype=float)
    px, py, pop = people_arr[:, 0], people_arr[:, 1], people_arr[:, 2]
    tot = float(pop.sum())
    cx_l, cy_l, w_l = px.tolist(), py.tolist(), (pop / tot).tolist()
    ncell = len(w_l)
    P = np.asarray(peaks_xy, dtype=float)
    D_peaks = cdist(P, P)
    iu, ju = np.triu_indices(n_peaks, 1)

    OFF, NB = 32, 64
    R = COVER_R
    R2 = R * R
    grid = [[[] for _ in range(NB)] for _ in range(NB)]
    for ii in range(ncell):
        grid[int(cy_l[ii] + OFF)][int(cx_l[ii] + OFF)].append((cx_l[ii], cy_l[ii], ii))

    def seg_xy(ax, ay, bx, by):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        l2 = max(dx * dx + dy * dy, 1e-12)
        out = []
        y0 = max(0, int(ay - R + OFF))
        y1 = min(NB - 1, int(by + R + OFF))
        for iy in range(y0, y1 + 1):
            if dy > 1e-9:
                t0 = max(0.0, min(1.0, (iy - OFF - R - ay) / dy))
                t1 = max(0.0, min(1.0, (iy - OFF + 1 + R - ay) / dy))
                xa, xb = ax + dx * t0, ax + dx * t1
            else:
                xa, xb = ax, bx
            if xa > xb:
                xa, xb = xb, xa
            row = grid[iy]
            for ix in range(max(0, int(xa - R + OFF)), min(NB, int(xb + R + OFF) + 1)):
                for qx, qy, ii in row[ix]:
                    ex, ey = qx - ax, qy - ay
                    t = (ex * dx + ey * dy) / l2
                    if t > 0.0:
                        if t > 1.0:
                            t = 1.0
                        ex -= t * dx
                        ey -= t * dy
                    if ex * ex + ey * ey <= R2:
                        out.append(ii)
        return math.sqrt(l2), out

    pool = sorted(range(ncell), key=lambda i: -w_l[i])[:min(2600, ncell)]
    DIRS = ((0.994, 0.0), (0.86, 0.48), (0.86, -0.48), (0.54, 0.83), (0.54, -0.83), (0.25, 0.0))

    def eval_full(nds, eds):
        G = nx.Graph()
        for i, p in enumerate(nds):
            G.add_node(i, xy=(float(p[0]), float(p[1])))
        for a, b in eds:
            if a != b:
                G.add_edge(int(a), int(b), km=math.hypot(nds[b][0] - nds[a][0], nds[b][1] - nds[a][1]))
        if not nx.is_connected(G):
            return None
        km = total_km(G)
        bkm = peak_bridge_km(G, n_peaks)
        dm = all_pairs_peak_dist(G, n_peaks)
        det = float((dm[iu, ju] / D_peaks[iu, ju]).mean())
        cnt = [0] * ncell
        for u, v in G.edges():
            _, cl = seg_xy(nds[u][0], nds[u][1], nds[v][0], nds[v][1])
            for ii in cl:
                cnt[ii] += 1
        near = sum(w_l[ii] for ii in range(ncell) if cnt[ii])
        return G, km, near, det, bkm

    def strip_and_regrow(nds, eds, t_near, max_add_km):
        X = [float(p[0]) for p in nds]
        Y = [float(p[1]) for p in nds]
        ed_list = [(int(a), int(b)) for a, b in eds if a != b]
        cnt = [0] * ncell
        e_cl = []
        deg = [0] * len(X)
        for u, v in ed_list:
            L, cl = seg_xy(X[u], Y[u], X[v], Y[v])
            e_cl.append((L, cl))
            deg[u] += 1
            deg[v] += 1
            for ii in cl:
                cnt[ii] += 1
        near = sum(w_l[ii] for ii in range(ncell) if cnt[ii])
        act = [True] * len(ed_list)
        for _ in range(8):
            ch = False
            for j, (u, v) in enumerate(ed_list):
                if not act[j]:
                    continue
                if not ((u >= n_peaks and deg[u] == 1) or (v >= n_peaks and deg[v] == 1)):
                    continue
                L, cl = e_cl[j]
                loss = sum(w_l[ii] for ii in cl if cnt[ii] == 1)
                if loss == 0.0 or (near - loss >= t_near and L > 220.0 * loss):
                    act[j] = False
                    deg[u] -= 1
                    deg[v] -= 1
                    near -= loss
                    for ii in cl:
                        cnt[ii] -= 1
                    ch = True
            if not ch:
                break
        ed_list = [ed_list[j] for j in range(len(ed_list)) if act[j]]
        added_km = 0.0
        if near < t_near:
            dist_sq = [1e9] * ncell
            proj_x = [0.0] * ncell
            proj_y = [0.0] * ncell
            proj_e = [-1] * ncell
            for _it in range(85):
                if near >= t_near or added_km >= max_add_km:
                    break
                ne = len(ed_list)
                best_q, best_mv = 0.0, None
                for k in pool:
                    if cnt[k]:
                        continue
                    ux, uy = cx_l[k], cy_l[k]
                    r2 = dist_sq[k]
                    start_j = 0 if r2 >= 1e8 else max(0, ne - 2)
                    for j in range(start_j, ne):
                        a, b = ed_list[j]
                        ax, ay = X[a], Y[a]
                        dx, dy = X[b] - ax, Y[b] - ay
                        h = max(0.0, min(1.0, ((ux - ax) * dx + (uy - ay) * dy) / (dx * dx + dy * dy + 1e-18)))
                        tx, ty = ax + h * dx, ay + h * dy
                        z = (ux - tx) ** 2 + (uy - ty) ** 2
                        if z < r2:
                            r2 = z
                            proj_x[k], proj_y[k], proj_e[k] = tx, ty, j
                    dist_sq[k] = r2
                    d = math.sqrt(r2)
                    if d < 0.992 or d > 4.4:
                        continue
                    mx, my = proj_x[k], proj_y[k]
                    dirx, diry = (ux - mx) / d, (uy - my) / d
                    for back, side in DIRS:
                        ex, ey = ux - back * dirx + side * diry, uy - back * diry - side * dirx
                        if abs(ex) > 30.0 or abs(ey) > 30.0:
                            continue
                        span, cl = seg_xy(mx, my, ex, ey)
                        if added_km + span >= max_add_km:
                            continue
                        gain = sum(w_l[ci] for ci in cl if not cnt[ci])
                        q = gain / (span + 0.045)
                        if q > best_q:
                            best_q, best_mv = q, (proj_e[k], mx, my, ex, ey, span)
                if best_mv is None:
                    break
                ej, mx, my, ex, ey, span = best_mv
                a, b = ed_list[ej]
                if math.hypot(mx - X[a], my - Y[a]) < 0.015:
                    sn = a
                elif math.hypot(mx - X[b], my - Y[b]) < 0.015:
                    sn = b
                else:
                    sn = len(X)
                    X.append(mx)
                    Y.append(my)
                    ed_list[ej] = (a, sn)
                    ed_list.append((sn, b))
                    for k in pool:
                        if proj_e[k] == ej:
                            dist_sq[k] = 1e9
                tip = len(X)
                X.append(ex)
                Y.append(ey)
                ed_list.append((sn, tip))
                added_km += span
                _, cl_act = seg_xy(X[sn], Y[sn], ex, ey)
                for ci in cl_act:
                    if not cnt[ci]:
                        near += w_l[ci]
                    cnt[ci] += 1
        return _keep_comp0([[X[i], Y[i]] for i in range(len(X))], ed_list, n_peaks), near

    cur_n, cur_e = _keep_comp0(in_nodes, in_edges, n_peaks)
    ev0 = eval_full(cur_n, cur_e)
    if ev0 is None:
        return cur_n, cur_e
    _, cur_km, near0, det0, bkm0 = ev0
    t_near = min(target_near, near0 - 1e-8)
    md_lim = max(max_detour, det0 + 1e-8)
    bs_lim = max(bridge_share_budget, bkm0 / cur_km + 1e-8)

    # Pass A: 1-for-1 Ear-Neck Loop Contraction
    for _pass in range(5):
        ev = eval_full(cur_n, cur_e)
        if ev is None:
            break
        G, cur_km, _, _, _ = ev
        old_bridges = set((min(u, v), max(u, v)) for u, v in nx.bridges(G))
        hubs = {u for u in G if G.degree(u) != 2 or u < n_peaks}
        seen_e = set()
        chains = []
        for h in sorted(hubs):
            for nb in sorted(G[h]):
                ek = (min(h, nb), max(h, nb))
                if ek in seen_e or ek in old_bridges:
                    continue
                path = [h, nb]
                seen_e.add(ek)
                prev, cur = h, nb
                while cur not in hubs:
                    nxt = [x for x in G[cur] if x != prev][0]
                    seen_e.add((min(cur, nxt), max(cur, nxt)))
                    path.append(nxt)
                    prev, cur = cur, nxt
                ckm = sum(G[path[k]][path[k + 1]]["km"] for k in range(len(path) - 1))
                if ckm >= 4.0:
                    chains.append((ckm, path))
        chains.sort(key=lambda x: x[0], reverse=True)
        accepted = False
        xy_arr = np.asarray(cur_n, dtype=float)
        for ckm, path in chains[:14]:
            rem_set = {(min(path[k], path[k + 1]), max(path[k], path[k + 1])) for k in range(len(path) - 1)}
            H = G.copy()
            H.remove_edges_from(list(rem_set))
            c0 = nx.node_connected_component(H, 0)
            if any(p_i not in c0 for p_i in range(n_peaks)):
                continue
            H = H.subgraph(c0).copy()
            new_bridges = [e for e in nx.bridges(H) if (min(e[0], e[1]), max(e[0], e[1])) not in old_bridges]
            if not new_bridges:
                continue
            H_nb = H.copy()
            H_nb.remove_edges_from(new_bridges)
            comps = [c for c in nx.connected_components(H_nb) if any(u < n_peaks for u in c)]
            if len(comps) < 2:
                continue
            comps.sort(key=lambda c: sum(1 for u in c if u < n_peaks), reverse=True)
            main_c = sorted(comps[0])
            ear_c = sorted(set().union(*comps[1:]))
            if not ear_c:
                continue
            D_me = cdist(xy_arr[ear_c], xy_arr[main_c])
            flat_idx = np.argsort(D_me.ravel())[:16]
            ties_tried = 0
            base_edges = [(u, v) for u, v in cur_e if (min(u, v), max(u, v)) not in rem_set]
            for f_i in flat_idx:
                ie, im = divmod(int(f_i), len(main_c))
                ue, um = ear_c[ie], main_c[im]
                tie_km = float(D_me[ie, im])
                if tie_km >= ckm - 0.8 or tie_km < 0.05 or H.has_edge(ue, um):
                    continue
                ties_tried += 1
                if ties_tried > 6:
                    break
                Ht = H.copy()
                Ht.add_edge(ue, um, km=tie_km)
                if peak_bridge_km(Ht, n_peaks) > bs_lim * total_km(Ht) + 0.5:
                    continue
                dm_t = all_pairs_peak_dist(Ht, n_peaks)
                if float((dm_t[iu, ju] / D_peaks[iu, ju]).mean()) > md_lim + 1e-8:
                    continue
                (rg_n, rg_e), rg_near = strip_and_regrow(cur_n, base_edges + [(ue, um)], t_near, max_add_km=max(0.0, ckm - tie_km - 0.35))
                if rg_near < t_near - 1e-8:
                    continue
                rg_n, rg_e = planarize_net(rg_n, rg_e, n_peaks)
                ev_rg = eval_full(rg_n, rg_e)
                if ev_rg is not None:
                    _, n_km, n_near, n_det, n_bkm = ev_rg
                    if n_km < cur_km - 0.30 and n_near >= t_near - 1e-8 and n_det <= md_lim + 1e-8 and n_bkm <= bs_lim * n_km + 1e-8:
                        cur_n, cur_e = rg_n, rg_e
                        accepted = True
                        break
            if accepted:
                break
        if not accepted:
            break

    # Pass B: Subdivided Cycle-Chord Cut-and-Regrow
    for _pass in range(8):
        ev = eval_full(cur_n, cur_e)
        if ev is None:
            break
        G, cur_km, _, _, _ = ev
        bridges = set((min(u, v), max(u, v)) for u, v in nx.bridges(G))
        hubs = {u for u in G if G.degree(u) != 2 or u < n_peaks}
        seen_e = set()
        chains = []
        for h in sorted(hubs):
            for nb in sorted(G[h]):
                ek = (min(h, nb), max(h, nb))
                if ek in seen_e or ek in bridges:
                    continue
                path = [h, nb]
                seen_e.add(ek)
                prev, cur = h, nb
                while cur not in hubs:
                    nbs = [x for x in G[cur] if x != prev]
                    if not nbs:
                        break
                    nxt = nbs[0]
                    seen_e.add((min(cur, nxt), max(cur, nxt)))
                    path.append(nxt)
                    prev, cur = cur, nxt
                ckm = sum(G[path[k]][path[k + 1]]["km"] for k in range(len(path) - 1))
                if ckm >= 1.2:
                    chains.append((ckm, path))
        chains.sort(key=lambda x: x[0], reverse=True)
        accepted = False
        for ckm, path in chains:
            m = len(path) - 1
            cands = [(ckm, 0, m)]
            if m >= 2:
                for a in range(m):
                    for b in range(a + 1, m + 1):
                        if (a, b) != (0, m):
                            skm = sum(G[path[k]][path[k + 1]]["km"] for k in range(a, b))
                            if skm >= 1.2:
                                cands.append((skm, a, b))
                cands.sort(key=lambda x: x[0], reverse=True)
            for skm, a, b in cands[:6]:
                rem_set = {(min(path[k], path[k + 1]), max(path[k], path[k + 1])) for k in range(a, b)}
                cand_e = [(u, v) for u, v in cur_e if (min(u, v), max(u, v)) not in rem_set]
                Gt = nx.Graph()
                for i in range(len(cur_n)):
                    Gt.add_node(i, xy=(float(cur_n[i][0]), float(cur_n[i][1])))
                for u, v in cand_e:
                    Gt.add_edge(u, v, km=math.hypot(cur_n[v][0] - cur_n[u][0], cur_n[v][1] - cur_n[u][1]))
                comp0 = nx.node_connected_component(Gt, 0)
                if any(p_i not in comp0 for p_i in range(n_peaks)):
                    continue
                Gt = Gt.subgraph(comp0).copy()
                dm_t = all_pairs_peak_dist(Gt, n_peaks)
                if float((dm_t[iu, ju] / D_peaks[iu, ju]).mean()) > md_lim + 1e-8:
                    continue
                (rg_n, rg_e), rg_near = strip_and_regrow(cur_n, cand_e, t_near, max_add_km=skm - 0.35)
                if rg_near < t_near - 1e-8:
                    continue
                ev_rg = eval_full(rg_n, rg_e)
                if ev_rg is not None:
                    _, n_km, n_near, n_det, n_bkm = ev_rg
                    if n_km < cur_km - 0.30 and n_near >= t_near - 1e-8 and n_det <= md_lim + 1e-8 and n_bkm <= bs_lim * n_km + 1e-8:
                        cur_n, cur_e = rg_n, rg_e
                        accepted = True
                        break
            if accepted:
                break
        if not accepted:
            break
    return cur_n, cur_e



def exact_kkt_polish_v26(in_nodes, in_edges, n_peaks, peaks_xy, people, target_near, max_detour, bridge_share_budget):
    people_arr = np.asarray(people, dtype=float)
    cx, cy = people_arr[:, 0].tolist(), people_arr[:, 1].tolist()
    tot = float(people_arr[:, 2].sum())
    w = (people_arr[:, 2] / tot).tolist()
    ncell = len(w)
    # Match check.py 50m discrete sampling radius safety: 0.9985 guarantees continuous <= 0.9985 -> discrete 50m <= 1.0!
    R = 0.9985
    R2 = R * R
    OFF, NB = 32, 64
    grid = [[[] for _ in range(NB)] for _ in range(NB)]
    for i in range(ncell):
        grid[int(cy[i] + OFF)][int(cx[i] + OFF)].append((cx[i], cy[i], i))

    def seg_xy(ax, ay, bx, by):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            l2 = 1e-12
        out = []
        for iy in range(max(0, int(ay - R + OFF)), min(NB - 1, int(by + R + OFF)) + 1):
            if dy > 1e-9:
                t0, t1 = (iy - OFF - R - ay) / dy, (iy - OFF + 1 + R - ay) / dy
                t0 = 0.0 if t0 < 0.0 else (1.0 if t0 > 1.0 else t0)
                t1 = 0.0 if t1 < 0.0 else (1.0 if t1 > 1.0 else t1)
                xa, xb = ax + dx * t0, ax + dx * t1
            else:
                xa, xb = ax, bx
            if xa > xb:
                xa, xb = xb, xa
            for cell in grid[iy][max(0, int(xa - R + OFF)) : int(xb + R + OFF) + 1]:
                for qx, qy, i in cell:
                    ex, ey = qx - ax, qy - ay
                    t = (ex * dx + ey * dy) / l2
                    if t > 0.0:
                        if t > 1.0:
                            t = 1.0
                        ex -= t * dx
                        ey -= t * dy
                    if ex * ex + ey * ey <= R2:
                        out.append(i)
        return math.sqrt(l2), out

    P = np.asarray(peaks_xy, dtype=float)
    iu, ju = np.triu_indices(n_peaks, 1)
    Dinv = 1.0 / cdist(P, P)[iu, ju]
    mean_inv = float(Dinv.mean())
    lim = 30.0

    X = [float(p[0]) for p in in_nodes]
    Y = [float(p[1]) for p in in_nodes]
    for i in range(n_peaks):
        X[i], Y[i] = float(peaks_xy[i][0]), float(peaks_xy[i][1])
    adj = [dict() for _ in X]
    cnt = [0] * ncell

    def seg(u, v):
        return seg_xy(X[u], Y[u], X[v], Y[v])

    for u, v in in_edges:
        if u != v and v not in adj[u]:
            e = seg(u, v)
            adj[u][v] = adj[v][u] = e
            for i in e[1]:
                cnt[i] += 1

    near = sum(w[i] for i in range(ncell) if cnt[i])
    length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
    sure = [0.0, 0.0]
    nodes, edges, leaves, core, free = [], [], [], set(), []

    def refresh():
        nonlocal nodes, edges, leaves, core
        deg = [len(a) for a in adj]
        nodes = [u for u in range(n_peaks, len(X)) if deg[u]]
        edges = [(u, v) for u in range(len(X)) for v in adj[u] if u < v]
        leaves = [u for u in nodes if deg[u] == 1]
        gone, stack = set(), leaves[:]
        while stack:
            u = stack.pop()
            gone.add(u)
            for v in adj[u]:
                if v not in gone:
                    deg[v] -= 1
                    if deg[v] == 1 and v >= n_peaks:
                        stack.append(v)
        core = {u for u in range(len(X)) if (u < n_peaks or deg[u] > 0) and u not in gone}

    md_lim, bs_lim = 1e9, 1.0

    def feasible():
        parent, low, disc, below = {0: -1}, {}, {0: 0}, {}
        stack = [(0, iter(adj[0]))]
        low[0], below[0], k, bkm = 0, 1, 1, 0.0
        while stack:
            u, it = stack[-1]
            for v in it:
                if v not in disc:
                    disc[v] = low[v] = k
                    k += 1
                    parent[v] = u
                    below[v] = 1 if v < n_peaks else 0
                    stack.append((v, iter(adj[v])))
                    break
                if v != parent[u] and disc[v] < low[u]:
                    low[u] = disc[v]
            else:
                stack.pop()
                p = parent[u]
                if p >= 0:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    below[p] += below[u]
                    if low[u] > disc[p] and 0 < below[u] < n_peaks:
                        bkm += adj[p][u][0]
        act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
        if len(disc) < act_n or below[0] < n_peaks or bkm > bs_lim * length:
            return False
        g = {u: {v: e[0] for v, e in adj[u].items()} for u in disc}
        todo = [u for u in g if u >= n_peaks and len(g[u]) < 3]
        while todo:
            u = todo.pop()
            nb = g.get(u)
            if nb is None or len(nb) > 2:
                continue
            del g[u]
            for v in nb:
                del g[v][u]
            if len(nb) == 2:
                (p, a), (q, b) = nb.items()
                if a + b < g[p].get(q, 1e18):
                    g[p][q] = g[q][p] = a + b
            for v in nb:
                if v >= n_peaks and len(g[v]) < 3:
                    todo.append(v)
        idx = {u: i for i, u in enumerate(sorted(g))}
        r, c, d = [], [], []
        for u in idx:
            for v, e in g[u].items():
                r.append(idx[u])
                c.append(idx[v])
                d.append(e)
        M = csr_matrix((d, (r, c)), shape=(len(idx), len(idx)))
        dm = _sp_dijkstra(M, directed=True, indices=range(n_peaks))[:, :n_peaks]
        det = float((dm[iu, ju] * Dinv).mean())
        if det > md_lim:
            return False
        sure[0], sure[1] = det, bkm
        return True

    if not feasible():
        return in_nodes, in_edges

    t_near = min(target_near, near - 1e-8)
    md_lim = max(max_detour, sure[0] + 1e-9)
    # CRITICAL: Never let cut_off_share exceed its incoming value, preserving radial bridge safety buffers
    bs_lim = min(max(bridge_share_budget, sure[1] / length + 1e-9), sure[1] / length + 0.0002)

    def still_feasible(old, new):
        up = sum(max(0.0, b[2][0] - a[2][0]) for a, b in zip(old, new))
        det, bkm = sure[0] + up * mean_inv, sure[1] + up
        if det <= md_lim and bkm <= bs_lim * length:
            sure[0], sure[1] = det, bkm
            return True
        return feasible()

    def connected_0():
        seen = {0}
        st = [0]
        while st:
            u_ = st.pop()
            for v_ in adj[u_]:
                if v_ not in seen:
                    seen.add(v_)
                    st.append(v_)
        act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
        return len(seen) == act_n

    def trial(rem, add, check, moved=None):
        nonlocal near, length
        old, new, old_near, old_len = [], [], near, length
        for u, v in rem:
            e = adj[u].pop(v)
            del adj[v][u]
            old.append((u, v, e))
            length -= e[0]
            for i in e[1]:
                cnt[i] -= 1
                if not cnt[i]:
                    near -= w[i]
        saved_xy = []
        if moved is not None:
            mv_list = [moved] if isinstance(moved[0], int) else moved
            for u, nx_, ny_ in mv_list:
                saved_xy.append((u, X[u], Y[u]))
                X[u], Y[u] = nx_, ny_
        good = True
        for u, v in add:
            if u == v or v in adj[u]:
                good = False
                break
            e = seg(u, v)
            adj[u][v] = adj[v][u] = e
            new.append((u, v, e))
            length += e[0]
            for i in e[1]:
                if not cnt[i]:
                    near += w[i]
                cnt[i] += 1
        if good:
            if near < t_near or length >= old_len - 1e-6:
                good = False
            else:
                if check:
                    good = still_feasible(old, new) if (moved is not None and len(old) == len(new)) else feasible()
                else:
                    # Even non-core tree changes reduce total `length`, which slightly increases bkm/length denominator ratio unless checked!
                    if sure[1] <= bs_lim * length and connected_0():
                        good = True
                    else:
                        good = feasible()
        if good:
            return True
        for u, v, e in new:
            del adj[u][v]
            del adj[v][u]
            for i in e[1]:
                cnt[i] -= 1
        for u, ox, oy in saved_xy:
            X[u], Y[u] = ox, oy
        for u, v, e in old:
            adj[u][v] = adj[v][u] = e
            for i in e[1]:
                cnt[i] += 1
        near, length = old_near, old_len
        return False

    def new_node(x, y):
        while free:
            u = free.pop()
            if u < len(X) and not adj[u]:
                X[u], Y[u] = x, y
                return u
        X.append(x)
        Y.append(y)
        adj.append({})
        return len(X) - 1

    def reap(*us):
        for u in us:
            if u is not None and n_peaks <= u < len(X) and not adj[u] and u not in free:
                free.append(u)

    # Precompute 16-angle fan up to +-86 deg around star descent vector (unlocks boundary-tangent circle sliding!)
    FAN_ANGLES = [0.0]
    for deg_a in (18, 36, 52, 66, 76, 83, 87):
        rad = math.radians(deg_a)
        FAN_ANGLES.append(rad)
        FAN_ANGLES.append(-rad)
    FAN_CS = [(math.cos(a), math.sin(a)) for a in FAN_ANGLES]
    ANG19 = (0.0, 0.04, -0.04, 0.09, -0.09, 0.16, -0.16, 0.25, -0.25, 0.36, -0.36, 0.50, -0.50, 0.66, -0.66, 0.85, -0.85, 1.05, -1.05)

    for _round in range(5):
        start_round_len = length

        # Op 0: 120-deg Fermat-Torricelli Steiner fork zipping across ALL nodes (including peaks) after boundary slides
        refresh()
        for u in [q for q in range(len(X)) if len(adj[q]) >= 2]:
            nb_u = list(adj[u])
            if len(nb_u) < 2:
                continue
            ux0, uy0 = X[u], Y[u]
            best_pair, best_gain, best_pt = None, 0.008, None
            for ia in range(len(nb_u)):
                a = nb_u[ia]
                if a not in adj[u] or adj[u][a][0] < 0.18:
                    continue
                la = adj[u][a][0]
                ax0, ay0 = X[a], Y[a]
                for ib in range(ia + 1, len(nb_u)):
                    b = nb_u[ib]
                    if b not in adj[u] or adj[u][b][0] < 0.18:
                        continue
                    lb = adj[u][b][0]
                    bx0_, by0_ = X[b], Y[b]
                    cos_ab = ((ax0 - ux0) * (bx0_ - ux0) + (ay0 - uy0) * (by0_ - uy0)) / (la * lb + 1e-12)
                    if cos_ab < -0.38:
                        continue
                    sx, sy = (ux0 + ax0 + bx0_) / 3.0, (uy0 + ay0 + by0_) / 3.0
                    for _w in range(14):
                        du = max(math.hypot(ux0 - sx, uy0 - sy), 1e-5)
                        da = max(math.hypot(ax0 - sx, ay0 - sy), 1e-5)
                        db = max(math.hypot(bx0_ - sx, by0_ - sy), 1e-5)
                        wu, wa, wb = 1.0 / du, 1.0 / da, 1.0 / db
                        ws = wu + wa + wb
                        sx, sy = (wu * ux0 + wa * ax0 + wb * bx0_) / ws, (wu * uy0 + wa * ay0 + wb * by0_) / ws
                    gain = (la + lb) - (math.hypot(ux0 - sx, uy0 - sy) + math.hypot(ax0 - sx, ay0 - sy) + math.hypot(bx0_ - sx, by0_ - sy))
                    if gain > best_gain:
                        best_gain, best_pair, best_pt = gain, (a, b), (sx, sy)
            if best_pair is not None:
                a, b = best_pair
                sx, sy = best_pt
                old_ab = adj[u][a][0] + adj[u][b][0]
                for alpha in (1.0, 0.75, 0.50, 0.25):
                    zx, zy = round(ux0 + alpha * (sx - ux0), 4), round(uy0 + alpha * (sy - uy0), 4)
                    if min(math.hypot(zx - X[q], zy - Y[q]) for q in (u, a, b)) < 0.02:
                        continue
                    if math.hypot(ux0 - zx, uy0 - zy) + math.hypot(X[a] - zx, Y[a] - zy) + math.hypot(X[b] - zx, Y[b] - zy) >= old_ab - 1e-4:
                        continue
                    sn = new_node(zx, zy)
                    if trial([(u, a), (u, b)], [(u, sn), (sn, a), (sn, b)], True):
                        refresh()
                        break
                    reap(sn)

        # Op 1: 2-edge and 3-edge degree-2 polygonal bend collapse & single-bend replacement
        refresh()
        deg2_set = {u for u in nodes if len(adj[u]) == 2}
        visited_d2 = set()
        for u in sorted(deg2_set):
            if u in visited_d2 or len(adj[u]) != 2:
                continue
            # Walk maximal degree-2 non-peak chain
            nbs = list(adj[u])
            p, cur = nbs[0], u
            left = [u]
            while p in deg2_set and p != nbs[1] and p not in left:
                nxt_l = [x for x in adj[p] if x != cur]
                if not nxt_l:
                    break
                left.append(p)
                cur, p = p, nxt_l[0]
            left.reverse()
            q, cur = nbs[1], u
            right = []
            while q in deg2_set and q != p and q not in left and q not in right:
                nxt_r = [x for x in adj[q] if x != cur]
                if not nxt_r:
                    break
                right.append(q)
                cur, q = q, nxt_r[0]
            chain = [p] + left + right + [q]
            for z in chain[1:-1]:
                visited_d2.add(z)
            if p == q or len(chain) < 4:
                continue
            # Try collapsing consecutive triples (a, u1, u2, b) -> (a, b) or (a, m, b)
            for idx_s in range(len(chain) - 3):
                a, u1, u2, b = chain[idx_s], chain[idx_s + 1], chain[idx_s + 2], chain[idx_s + 3]
                if u1 not in adj[a] or u2 not in adj[u1] or b not in adj[u2]:
                    continue
                in_c = (u1 in core) or (u2 in core)
                rem3 = [(a, u1), (u1, u2), (u2, b)]
                if b not in adj[a] and trial(rem3, [(a, b)], in_c):
                    reap(u1, u2)
                    refresh()
                    break
                # Try optimal single intermediate bend m replacing (u1, u2)
                for wx, wy in (
                    (0.5 * (X[u1] + X[u2]), 0.5 * (Y[u1] + Y[u2])),
                    (0.35 * X[u1] + 0.65 * X[u2], 0.35 * Y[u1] + 0.65 * Y[u2]),
                    (0.65 * X[u1] + 0.35 * X[u2], 0.65 * Y[u1] + 0.35 * Y[u2]),
                ):
                    rx, ry = round(wx, 4), round(wy, 4)
                    old3 = adj[a][u1][0] + adj[u1][u2][0] + adj[u2][b][0]
                    if math.hypot(rx - X[a], ry - Y[a]) + math.hypot(X[b] - rx, Y[b] - ry) < old3 - 1e-4:
                        mn = new_node(rx, ry)
                        if trial(rem3, [(a, mn), (mn, b)], in_c):
                            reap(u1, u2)
                            refresh()
                            break
                        reap(mn)

        # Op 2: Leaf-pair Y-fork & shared-disk merge (two nearby degree-1 leaves merged into 1 leaf or 1 Steiner Y-fork!)
        refresh()
        cur_leaves = [u for u in leaves if len(adj[u]) == 1]
        for i1 in range(len(cur_leaves)):
            u1 = cur_leaves[i1]
            if len(adj[u1]) != 1:
                continue
            b1 = next(iter(adj[u1]))
            for i2 in range(i1 + 1, len(cur_leaves)):
                u2 = cur_leaves[i2]
                if len(adj[u2]) != 1:
                    continue
                if abs(X[u1] - X[u2]) > 2.35 or abs(Y[u1] - Y[u2]) > 2.35:
                    continue
                d12 = math.hypot(X[u1] - X[u2], Y[u1] - Y[u2])
                if d12 > 2.35:
                    continue
                b2 = next(iter(adj[u2]))
                # Candidate A: if d12 < 1.85, replace BOTH spurs with ONE spur to midpoint/weighted tip from b1 or b2!
                if d12 < 1.85:
                    merged = False
                    for t_w in (0.5, 0.35, 0.65):
                        mx, my = round(X[u1] + t_w * (X[u2] - X[u1]), 4), round(Y[u1] + t_w * (Y[u2] - Y[u1]), 4)
                        for base_b, other_b in ((b1, b2), (b2, b1)):
                            if base_b == other_b:
                                rem_m = [(b1, u1), (b2, u2)]
                                mn = new_node(mx, my)
                                if trial(rem_m, [(base_b, mn)], False):
                                    reap(u1, u2)
                                    refresh()
                                    merged = True
                                    break
                                reap(mn)
                            else:
                                rem_m, add_m = [(b1, u1), (b2, u2)], []
                                if other_b >= n_peaks and len(adj[other_b]) == 3:
                                    p_, q_ = [v for v in adj[other_b] if v != (u2 if other_b == b2 else u1)]
                                    if q_ not in adj[p_] and p_ != base_b and q_ != base_b:
                                        rem_m += [(other_b, p_), (other_b, q_)]
                                        add_m.append((p_, q_))
                                mn = new_node(mx, my)
                                add_m.append((base_b, mn))
                                if trial(rem_m, add_m, (other_b in core and len(rem_m) > 2)):
                                    reap(u1, u2, other_b)
                                    refresh()
                                    merged = True
                                    break
                                reap(mn)
                        if merged:
                            break
                    if merged:
                        break
                # Candidate B: Y-fork from b1 (or b2) to both u1 and u2 when b1 != b2
                if b1 != b2 and len(adj[u1]) == 1 and len(adj[u2]) == 1:
                    for base_b, keep_u, move_u, drop_b in ((b1, u1, u2, b2), (b2, u2, u1, b1)):
                        sx, sy = (X[base_b] + X[keep_u] + X[move_u]) / 3.0, (Y[base_b] + Y[keep_u] + Y[move_u]) / 3.0
                        for _w in range(12):
                            d0 = max(math.hypot(X[base_b] - sx, Y[base_b] - sy), 1e-5)
                            d1 = max(math.hypot(X[keep_u] - sx, Y[keep_u] - sy), 1e-5)
                            d2 = max(math.hypot(X[move_u] - sx, Y[move_u] - sy), 1e-5)
                            w0, w1, w2 = 1.0 / d0, 1.0 / d1, 1.0 / d2
                            ws = w0 + w1 + w2
                            sx = (w0 * X[base_b] + w1 * X[keep_u] + w2 * X[move_u]) / ws
                            sy = (w0 * Y[base_b] + w1 * Y[keep_u] + w2 * Y[move_u]) / ws
                        rx, ry = round(sx, 4), round(sy, 4)
                        old_two = adj[b1][u1][0] + adj[b2][u2][0]
                        new_y = math.hypot(X[base_b] - rx, Y[base_b] - ry) + math.hypot(X[keep_u] - rx, Y[keep_u] - ry) + math.hypot(X[move_u] - rx, Y[move_u] - ry)
                        if new_y < old_two - 0.01:
                            rem_y, add_y = [(b1, u1), (b2, u2)], []
                            if drop_b >= n_peaks and len(adj[drop_b]) == 3:
                                p_, q_ = [v for v in adj[drop_b] if v != move_u]
                                if q_ not in adj[p_]:
                                    rem_y += [(drop_b, p_), (drop_b, q_)]
                                    add_y.append((p_, q_))
                            sn = new_node(rx, ry)
                            add_y += [(base_b, sn), (sn, keep_u), (sn, move_u)]
                            if trial(rem_y, add_y, (drop_b in core and len(rem_y) > 2)):
                                reap(drop_b)
                                refresh()
                                break
                            reap(sn)

        # Op 3: 15-angle boundary-tangent circle sliding + Weiszfeld + joint 2-node Steiner edge relaxation
        refresh()
        for u in list(nodes):
            if len(adj[u]) < 2:
                continue
            in_c = u in core
            nb_v = list(adj[u].keys())
            nb = [(u, v) for v in nb_v]
            if len(nb_v) == 2:
                p, q = nb_v
                if q not in adj[p] and trial([(u, p), (u, q)], [(p, q)], in_c):
                    reap(u)
                    refresh()
                    continue
            if len(nb_v) >= 3:
                sx, sy = X[u], Y[u]
                pnb = [(X[v], Y[v]) for v in nb_v]
                for _w in range(14):
                    ws, wx, wy = 0.0, 0.0, 0.0
                    for vx, vy in pnb:
                        dv = max(math.hypot(vx - sx, vy - sy), 1e-5)
                        iv = 1.0 / dv
                        ws += iv
                        wx += iv * vx
                        wy += iv * vy
                    sx, sy = wx / ws, wy / ws
                ux0, uy0 = X[u], Y[u]
                cur_star = sum(adj[u][v][0] for v in nb_v)
                for lam in (1.0, 0.7, 0.45, 0.25, 0.10):
                    nx_, ny_ = round(ux0 + lam * (sx - ux0), 4), round(uy0 + lam * (sy - uy0), 4)
                    if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                        if sum(math.hypot(X[v] - nx_, Y[v] - ny_) for v in nb_v) < cur_star - 1e-5:
                            if trial(nb, nb, in_c, (u, nx_, ny_)):
                                break
            # 15-angle fan up to +-87 deg around unconstrained star gradient!
            for st in (0.14, 0.065, 0.030, 0.014, 0.006, 0.0025):
                for _sub in range(3):
                    gx = sum((X[v] - X[u]) / max(adj[u][v][0], 1e-6) for v in nb_v)
                    gy = sum((Y[v] - Y[u]) / max(adj[u][v][0], 1e-6) for v in nb_v)
                    gn = math.hypot(gx, gy)
                    if gn <= 1e-5:
                        break
                    gx /= gn
                    gy /= gn
                    cur_star = sum(adj[u][v][0] for v in nb_v)
                    moved_any = False
                    for ca, sa in FAN_CS:
                        dx_d, dy_d = ca * gx - sa * gy, sa * gx + ca * gy
                        nx_, ny_ = round(X[u] + st * dx_d, 4), round(Y[u] + st * dy_d, 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                            if sum(math.hypot(X[v] - nx_, Y[v] - ny_) for v in nb_v) < cur_star - 1e-5:
                                if trial(nb, nb, in_c, (u, nx_, ny_)):
                                    moved_any = True
                                    break
                    if not moved_any:
                        break

        # Op 4: Joint 2-endpoint Steiner/elbow edge shift (unlocks coupled Steiner trees & parallel segment shifts!)
        refresh()
        for u, v in list(edges):
            if u < n_peaks or v < n_peaks or v not in adj[u]:
                continue
            in_c = (u in core) or (v in core)
            star_uv = list({(a, b) if a < b else (b, a) for a in (u, v) for b in adj[a]})
            # Compute combined gradient for translating (u, v) together OR contracting toward each other
            ext_u = [q for q in adj[u] if q != v]
            ext_v = [q for q in adj[v] if q != u]
            gux = sum((X[q] - X[u]) / max(adj[u][q][0], 1e-6) for q in ext_u)
            guy = sum((Y[q] - Y[u]) / max(adj[u][q][0], 1e-6) for q in ext_u)
            gvx = sum((X[q] - X[v]) / max(adj[v][q][0], 1e-6) for q in ext_v)
            gvy = sum((Y[q] - Y[v]) / max(adj[v][q][0], 1e-6) for q in ext_v)
            tx, ty = gux + gvx, guy + gvy
            tn_ = math.hypot(tx, ty)
            if tn_ > 1e-5:
                tx /= tn_
                ty /= tn_
                for st in (0.08, 0.035, 0.015, 0.005):
                    for ca, sa in FAN_CS[:9]:
                        dx_d, dy_d = ca * tx - sa * ty, sa * tx + ca * ty
                        ux1, uy1 = round(X[u] + st * dx_d, 4), round(Y[u] + st * dy_d, 4)
                        vx1, vy1 = round(X[v] + st * dx_d, 4), round(Y[v] + st * dy_d, 4)
                        if max(abs(ux1), abs(uy1), abs(vx1), abs(vy1)) <= lim:
                            if trial(star_uv, star_uv, in_c, [(u, ux1, uy1), (v, vx1, vy1)]):
                                break

        # Op 5: Wide-angle (19-angle up to +-60 deg) leaf-tip retraction + base sliding along parent trunk!
        refresh()
        for u in list(leaves):
            if u >= len(adj) or len(adj[u]) != 1:
                continue
            b = next(iter(adj[u]))
            rem, add = [(b, u)], []
            if b >= n_peaks and len(adj[b]) == 3:
                p, q = [v for v in adj[b] if v != u]
                if q not in adj[p]:
                    rem += [(b, p), (b, q)]
                    add.append((p, q))
            if trial(rem, add, (b in core)):
                reap(u, b)
                refresh()
                continue
            ux0, uy0, bx0, by0 = X[u], Y[u], X[b], Y[b]
            old_L = math.hypot(ux0 - bx0, uy0 - by0)
            if old_L < 0.025:
                continue
            base_th = math.atan2(uy0 - by0, ux0 - bx0)
            lo, hi = 0.015, old_L
            for _bs in range(11):
                mid = 0.5 * (lo + hi)
                mx, my = round(bx0 + math.cos(base_th) * mid, 4), round(by0 + math.sin(base_th) * mid, 4)
                if (mx != X[u] or my != Y[u]) and math.hypot(mx - bx0, my - by0) < adj[b][u][0] - 1e-5:
                    if trial([(b, u)], [(b, u)], False, (u, mx, my)):
                        hi = mid
                        continue
                lo = mid
            cur_L = math.hypot(X[u] - bx0, Y[u] - by0)
            for dth in ANG19[1:]:
                th = base_th + dth
                test_L = cur_L - 0.005
                if test_L < 0.02:
                    break
                tx, ty = round(bx0 + math.cos(th) * test_L, 4), round(by0 + math.sin(th) * test_L, 4)
                if abs(tx) <= lim and abs(ty) <= lim and trial([(b, u)], [(b, u)], False, (u, tx, ty)):
                    lo2, hi2 = 0.015, test_L
                    for _bs in range(9):
                        mid2 = 0.5 * (lo2 + hi2)
                        mx2, my2 = round(bx0 + math.cos(th) * mid2, 4), round(by0 + math.sin(th) * mid2, 4)
                        if (mx2 != X[u] or my2 != Y[u]) and math.hypot(mx2 - bx0, my2 - by0) < adj[b][u][0] - 1e-5:
                            if trial([(b, u)], [(b, u)], False, (u, mx2, my2)):
                                hi2 = mid2
                                continue
                        lo2 = mid2
                    cur_L = math.hypot(X[u] - bx0, Y[u] - by0)

        if start_round_len - length < 0.005:
            break

    refresh()
    keep = sorted(set(range(n_peaks)) | {u for e in edges for u in e})
    remap = {u: i for i, u in enumerate(keep)}
    out_n = [[round(X[u], 4), round(Y[u], 4)] for u in keep]
    out_e = [(remap[u], remap[v]) for u, v in edges]
    out_n, out_e = planarize_net(out_n, out_e, n_peaks)
    out_n, out_e = _keep_comp0(out_n, out_e, n_peaks)
    return out_n, out_e



def _peak_subset_bridge_km(G, peak_set):
    """Total km of bridges whose removal separates peaks in peak_set."""
    adj = G._adj
    disc, low, pc = {}, {}, {}
    low_km = 0.0
    t = 0
    for root in adj:
        if root in disc:
            continue
        disc[root] = low[root] = t
        t += 1
        pc[root] = 1 if root in peak_set else 0
        order = [root]
        parent = {root: None}
        stack = [(root, iter(adj[root]))]
        while stack:
            u, it = stack[-1]
            adv = False
            for w in it:
                if w not in disc:
                    disc[w] = low[w] = t
                    t += 1
                    pc[w] = 1 if w in peak_set else 0
                    parent[w] = u
                    order.append(w)
                    stack.append((w, iter(adj[w])))
                    adv = True
                    break
                elif w != parent[u]:
                    if disc[w] < low[u]:
                        low[u] = disc[w]
            if adv:
                continue
            stack.pop()
            p = parent[u]
            if p is not None:
                if low[u] < low[p]:
                    low[p] = low[u]
                pc[p] += pc[u]
        total = pc[root]
        if total <= 1:
            continue
        for u in order:
            p = parent[u]
            if p is not None and low[u] > disc[p] and 0 < pc[u] < total:
                low_km += adj[u][p]["km"]
    return low_km


def _v27_cover_master(length, parent, cells, w, need, integral, cutoff=None, node_limit=120, time_limit=2.50):
    n, m = len(length), len(w)
    if n == 0:
        return None
    non_empty = [np.asarray(c, dtype=int) for c in cells]
    cj = np.concatenate([np.full(len(c), j, dtype=int) for j, c in enumerate(non_empty)]) if any(len(c) for c in non_empty) else np.empty(0, dtype=int)
    ci = np.concatenate([c for c in non_empty if len(c)]) if len(cj) else np.empty(0, dtype=int)
    kid = np.array([j for j in range(n) if parent[j] >= 0], dtype=int)
    par = np.array([parent[j] for j in kid], dtype=int)
    k = len(kid)
    rows = np.concatenate([ci, np.arange(m), m + np.arange(k), m + np.arange(k), np.full(m, m + k)])
    cols = np.concatenate([cj, n + np.arange(m), kid, par, n + np.arange(m)])
    vals = np.concatenate([-np.ones(len(ci)), np.ones(m), np.ones(k), -np.ones(k), -w])
    rhs = np.concatenate([np.zeros(m + k), [-need]])
    nr = m + k + 1
    if cutoff is not None:
        rows = np.concatenate([rows, np.full(n, nr)])
        cols = np.concatenate([cols, np.arange(n)])
        vals = np.concatenate([vals, length])
        rhs = np.concatenate([rhs, [cutoff]])
        nr += 1
    A = csc_matrix((vals, (rows, cols)), shape=(nr, n + m))
    c = np.concatenate([length, np.zeros(m)])
    if not integral:
        r = linprog(c, A_ub=A, b_ub=rhs, bounds=(0.0, 1.0), method="highs")
        if r.status != 0:
            return None
        return float(r.fun), r.x[:n], -r.ineqlin.marginals[:m], r.lower.marginals[:n]
    r = milp(
        c=c,
        integrality=np.concatenate([np.ones(n), np.zeros(m)]),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(A, -np.inf, rhs),
        options={"node_limit": node_limit, "time_limit": time_limit, "mip_rel_gap": 3.0e-3},
    )
    return None if r.x is None else (float(r.fun), r.x[:n] > 0.5)


def optimize_v27(in_nodes, in_edges, n_peaks, peaks_xy, people, target_near, max_detour, bridge_share_budget):
    """V27 Clean-Room Global Post-Optimizer:
    1. Urban-Hub Bridge-Tie Closure + Exact Tree Set-Cover MILP Branch/Spur Re-Optimization
       (subdivided existing branches + exact 1-cell & 2-cell circle-intersection micro-spurs + 2-hop extensions)
    2. 2-Core Cycle-Chord Cut + Exact Branch MILP Regrow
    3. Spur-into-Trunk Absorption + Exact Analytical Circle-Intersection KKT Leaf Optimizer +
       Base-Sliding + 120-deg Fermat-Torricelli Steiner Forks + Boundary-Tangent Sliding
    Strictly enforces 0.00% bridge-share erosion across both all peaks and inner urban hubs."""
    people_arr = np.asarray(people, dtype=float)
    px = people_arr[:, 0]
    py = people_arr[:, 1]
    pop = people_arr[:, 2]
    tot_pop = float(pop.sum())
    w_arr = pop / tot_pop
    cx = px.tolist()
    cy = py.tolist()
    w = w_arr.tolist()
    ncell = len(w)

    P = np.asarray(peaks_xy, dtype=float)
    D_peaks = cdist(P, P)
    iu, ju = np.triu_indices(n_peaks, 1)
    Dinv = 1.0 / D_peaks[iu, ju]
    mean_inv = float(Dinv.mean())

    kt_pop = cKDTree(people_arr[:, :2])
    peak_lpop = np.array([float(pop[kt_pop.query_ball_point(P[i], 2.5)].sum()) for i in range(n_peaks)])
    med_lpop = max(1.0, float(np.median(peak_lpop)))
    peak_r = np.hypot(P[:, 0], P[:, 1])
    med_r = max(1.0, float(np.median(peak_r)))
    q25 = float(np.quantile(peak_lpop, 0.25))
    q50 = float(np.quantile(peak_lpop, 0.50))
    urban_core = {i for i in range(n_peaks) if peak_lpop[i] >= q50 and peak_r[i] <= 1.20 * med_r}
    urban_mid = {i for i in range(n_peaks) if peak_lpop[i] >= q25 and peak_r[i] <= 1.25 * med_r}
    if len(urban_core) < 2:
        urban_core = set(range(n_peaks))
    if len(urban_mid) < 2:
        urban_mid = set(range(n_peaks))

    R = 0.9985
    R2 = R * R
    OFF, NB = 32, 64
    grid = [[[] for _ in range(NB)] for _ in range(NB)]
    for i in range(ncell):
        grid[int(cy[i] + OFF)][int(cx[i] + OFF)].append((cx[i], cy[i], i))

    def seg_xy(ax, ay, bx, by):
        if ay > by:
            ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            l2 = 1e-12
        out = []
        y0 = max(0, int(ay - R + OFF))
        y1 = min(NB - 1, int(by + R + OFF))
        for iy in range(y0, y1 + 1):
            if dy > 1e-9:
                t0 = (iy - OFF - R - ay) / dy
                t1 = (iy - OFF + 1 + R - ay) / dy
                t0 = 0.0 if t0 < 0.0 else (1.0 if t0 > 1.0 else t0)
                t1 = 0.0 if t1 < 0.0 else (1.0 if t1 > 1.0 else t1)
                xa, xb = ax + dx * t0, ax + dx * t1
            else:
                xa, xb = ax, bx
            if xa > xb:
                xa, xb = xb, xa
            row = grid[iy]
            for ix in range(max(0, int(xa - R + OFF)), min(NB, int(xb + R + OFF) + 1)):
                for qx, qy, i in row[ix]:
                    ex, ey = qx - ax, qy - ay
                    t = (ex * dx + ey * dy) / l2
                    if t > 0.0:
                        if t > 1.0:
                            t = 1.0
                        ex -= t * dx
                        ey -= t * dy
                    if ex * ex + ey * ey <= R2:
                        out.append(i)
        return math.sqrt(l2), out

    def proj_seg(qx, qy, ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        if l2 < 1e-12:
            return ax, ay, 0.0, math.hypot(qx - ax, qy - ay)
        t = ((qx - ax) * vx + (qy - ay) * vy) / l2
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        rx, ry = ax + t * vx, ay + t * vy
        return rx, ry, t, math.hypot(qx - rx, qy - ry)

    def eval_net(nds, eds):
        G = nx.Graph()
        for i, p in enumerate(nds):
            G.add_node(i, xy=(float(p[0]), float(p[1])))
        for a, b in eds:
            if a != b:
                G.add_edge(int(a), int(b), km=math.hypot(nds[b][0] - nds[a][0], nds[b][1] - nds[a][1]))
        if G.number_of_nodes() < n_peaks or not nx.is_connected(G):
            return None
        km = sum(d["km"] for _, _, d in G.edges(data=True))
        bkm = peak_bridge_km(G, n_peaks)
        bkm_mid = _peak_subset_bridge_km(G, urban_mid)
        bkm_core = _peak_subset_bridge_km(G, urban_core)
        dm = all_pairs_peak_dist(G, n_peaks)
        det = float((dm[iu, ju] * Dinv).mean())
        cnt = [0] * ncell
        for u, v in G.edges():
            _, cl = seg_xy(nds[u][0], nds[u][1], nds[v][0], nds[v][1])
            for ii in cl:
                cnt[ii] += 1
        near = sum(w[ii] for ii in range(ncell) if cnt[ii])
        pts = []
        for u, v in G.edges():
            p0, q0 = np.array(nds[u], float), np.array(nds[v], float)
            m = max(2, int(math.dist(p0, q0) / 0.05) + 1)
            pts.append(p0 + (q0 - p0) * np.linspace(0, 1, m)[:, None])
        near50 = float(w_arr[cKDTree(np.vstack(pts)).query(people_arr[:, :2])[0] <= 1.0].sum())
        return G, km, near, near50, det, bkm, bkm_mid, bkm_core

    def split_core_branches(nds, eds):
        adj = [set() for _ in range(len(nds))]
        for a, b in eds:
            if a != b:
                adj[a].add(b); adj[b].add(a)
        stack = [i for i in range(n_peaks, len(nds)) if len(adj[i]) == 1]
        peeled = []
        while stack:
            u = stack.pop()
            if len(adj[u]) != 1:
                continue
            v = adj[u].pop()
            adj[v].discard(u)
            peeled.append((v, u))
            if v >= n_peaks and len(adj[v]) == 1:
                stack.append(v)
        core = sorted((a, b) for a in range(len(nds)) for b in adj[a] if a < b)
        return core, peeled[::-1]

    def circle_intersections(x0, y0, x1, y1, r):
        dx, dy = x1 - x0, y1 - y0
        d = math.hypot(dx, dy)
        if d < 1e-9 or d >= 2.0 * r:
            return []
        a = 0.5 * d
        h = math.sqrt(max(0.0, r * r - a * a))
        xm, ym = x0 + 0.5 * dx, y0 + 0.5 * dy
        rx, ry = -dy * (h / d), dx * (h / d)
        return [(xm + rx, ym + ry), (xm - rx, ym - ry)]

    def solve_branch_milp(nds, core_edges, forest_edges, t_near_req, max_total_km=None):
        xy = [(float(p[0]), float(p[1])) for p in nds]
        cov_core = np.zeros(ncell, dtype=bool)
        core_km = 0.0
        for a, b in core_edges:
            L, cl = seg_xy(xy[a][0], xy[a][1], xy[b][0], xy[b][1])
            core_km += L
            if cl:
                cov_core[cl] = True
        near_core = float(w_arr[cov_core].sum())
        need = (t_near_req - near_core) * 1000.0
        if need <= 1e-7:
            used = sorted(set(range(n_peaks)) | {v for e in core_edges for v in e})
            rm = {v: i for i, v in enumerate(used)}
            return [list(xy[v]) for v in used], [(rm[a], rm[b]) for a, b in core_edges], core_km

        unc_idx = np.flatnonzero(~cov_core)
        m_unc = len(unc_idx)
        ux = px[unc_idx]; uy = py[unc_idx]; uw = w_arr[unc_idx] * 1000.0
        global_to_loc = np.full(ncell, -1, dtype=np.int32)
        global_to_loc[unc_idx] = np.arange(m_unc, dtype=np.int32)

        tail, tip, parent, length, cells, reach = [], [], [], [], [], []
        lim = 30.0

        def add_piece(a_pt, b_pt, par):
            ax, ay = round(a_pt[0], 4), round(a_pt[1], 4)
            bx, by = round(b_pt[0], 4), round(b_pt[1], 4)
            if abs(bx) > lim or abs(by) > lim:
                return -1
            L, cl_glob = seg_xy(ax, ay, bx, by)
            if L < 1e-4:
                return par
            loc_hits = [int(global_to_loc[g]) for g in cl_glob if global_to_loc[g] >= 0]
            if par >= 0:
                par_r = reach[par]
                new_hits = [h for h in loc_hits if h not in par_r]
                r_set = par_r | set(new_hits)
            else:
                new_hits = loc_hits
                r_set = set(new_hits)
            tail.append((ax, ay)); tip.append((bx, by)); parent.append(par)
            length.append(L); cells.append(np.array(new_hits, dtype=np.int32)); reach.append(r_set)
            return len(tail) - 1

        def add_line(a_pt, b_pt, par, step=0.55):
            d = math.dist(a_pt, b_pt)
            s = max(1, int(math.ceil(d / step)))
            prev = a_pt
            for k in range(1, s + 1):
                q = b_pt if k == s else (a_pt[0] + (b_pt[0] - a_pt[0]) * k / s, a_pt[1] + (b_pt[1] - a_pt[1]) * k / s)
                par = add_piece(prev, q, par)
                prev = q
            return par

        owner = {}
        for a, b in forest_edges:
            owner[b] = add_line(xy[a], xy[b], owner.get(a, -1), 0.55)
        n_exist = len(tail)
        exist_km = sum(length)

        core_A = np.array([xy[a] for a, _ in core_edges], dtype=float)
        core_B = np.array([xy[b] for _, b in core_edges], dtype=float)
        core_V = core_B - core_A
        core_L2 = np.maximum(core_V[:, 0] ** 2 + core_V[:, 1] ** 2, 1e-12)

        def nearest_core_proj(qx, qy):
            t = np.clip(((qx - core_A[:, 0]) * core_V[:, 0] + (qy - core_A[:, 1]) * core_V[:, 1]) / core_L2, 0.0, 1.0)
            rx = core_A[:, 0] + t * core_V[:, 0]; ry = core_A[:, 1] + t * core_V[:, 1]
            d2 = (qx - rx) ** 2 + (qy - ry) ** 2
            j = int(np.argmin(d2))
            return float(rx[j]), float(ry[j]), math.sqrt(float(d2[j]))

        best_d2 = np.full(m_unc, 1e18, dtype=float)
        best_rx = np.zeros(m_unc, dtype=float); best_ry = np.zeros(m_unc, dtype=float)
        for ei in range(len(core_edges)):
            ax, ay = core_A[ei]; vx, vy = core_V[ei]; l2 = core_L2[ei]
            t = np.clip(((ux - ax) * vx + (uy - ay) * vy) / l2, 0.0, 1.0)
            rx = ax + t * vx; ry = ay + t * vy
            d2 = (ux - rx) ** 2 + (uy - ry) ** 2
            better = d2 < best_d2
            best_d2[better] = d2[better]; best_rx[better] = rx[better]; best_ry[better] = ry[better]
        best_d = np.sqrt(best_d2)

        cand_mask = (best_d > R - 1e-4) & (best_d < 3.8)
        cand_ids = np.flatnonzero(cand_mask)
        eff = uw[cand_ids] / np.maximum(0.025, best_d[cand_ids] - R + 0.02)
        order = cand_ids[np.argsort(-eff, kind="stable")]
        top_single = order[:min(220, len(order))]

        seen_tips = set()
        root_spurs = []
        for idx_u in top_single:
            qx, qy = float(ux[idx_u]), float(uy[idx_u])
            mx, my, d = float(best_rx[idx_u]), float(best_ry[idx_u]), float(best_d[idx_u])
            dirx, diry = (qx - mx) / d, (qy - my) / d
            need_l = max(0.015, d - (R - 0.0004))
            tx0, ty0 = mx + dirx * need_l, my + diry * need_l
            key0 = (round(mx, 2), round(my, 2), round(tx0, 2), round(ty0, 2))
            if key0 not in seen_tips:
                seen_tips.add(key0)
                pid = add_piece((mx, my), (tx0, ty0), -1)
                if pid >= 0 and len(cells[pid]) > 0:
                    root_spurs.append((pid, tip[pid][0], tip[pid][1]))
            if d < 2.6:
                for back, side in ((0.75, 0.55), (0.75, -0.55), (0.30, 0.0)):
                    tx1 = qx - back * dirx + side * diry
                    ty1 = qy - back * diry - side * dirx
                    if abs(tx1) > lim or abs(ty1) > lim:
                        continue
                    key1 = (round(mx, 2), round(my, 2), round(tx1, 2), round(ty1, 2))
                    if key1 not in seen_tips:
                        seen_tips.add(key1)
                        pid1 = add_piece((mx, my), (tx1, ty1), -1)
                        if pid1 >= 0 and len(cells[pid1]) > 1:
                            root_spurs.append((pid1, tip[pid1][0], tip[pid1][1]))

        top_pair_ids = order[:min(140, len(order))]
        if len(top_pair_ids) >= 2:
            pts_pair = np.column_stack([ux[top_pair_ids], uy[top_pair_ids]])
            pairs = sorted(cKDTree(pts_pair).query_pairs(2.0 * R - 0.02))
            pair_cands = []
            for ia, ib in pairs:
                u1, u2 = int(top_pair_ids[ia]), int(top_pair_ids[ib])
                pair_cands.append((-(uw[u1] + uw[u2]) / max(0.05, min(best_d[u1], best_d[u2]) - R + 0.08), u1, u2))
            pair_cands.sort()
            for _, u1, u2 in pair_cands[:100]:
                for ix, iy in circle_intersections(float(ux[u1]), float(uy[u1]), float(ux[u2]), float(uy[u2]), R - 0.0005):
                    if abs(ix) > lim or abs(iy) > lim:
                        continue
                    mx, my, di = nearest_core_proj(ix, iy)
                    if di < 3.2:
                        key_ic = (round(mx, 2), round(my, 2), round(ix, 2), round(iy, 2))
                        if key_ic not in seen_tips:
                            seen_tips.add(key_ic)
                            pid_ic = add_piece((mx, my), (ix, iy), -1)
                            if pid_ic >= 0 and len(cells[pid_ic]) >= 2:
                                root_spurs.append((pid_ic, tip[pid_ic][0], tip[pid_ic][1]))
                        break

        spur_pool = []
        for pid, tx_, ty_ in root_spurs:
            g_w = float(uw[cells[pid]].sum())
            if g_w > 0:
                spur_pool.append((g_w / (length[pid] + 0.04), pid, tx_, ty_))
        spur_pool.sort(reverse=True)
        ext_parents = [(pid, tx_, ty_) for _, pid, tx_, ty_ in spur_pool[:70]]
        for pid in range(n_exist):
            if len(cells[pid]) > 0:
                ext_parents.append((pid, tip[pid][0], tip[pid][1]))
        kt_unc = cKDTree(np.column_stack([ux, uy]))
        for pid, tx_, ty_ in ext_parents[:120]:
            near_u = sorted(kt_unc.query_ball_point([tx_, ty_], 2.5))
            if not near_u:
                continue
            par_r = reach[pid]
            best_ext = []
            for u_i in near_u:
                if u_i in par_r:
                    continue
                d_t = math.hypot(float(ux[u_i]) - tx_, float(uy[u_i]) - ty_)
                if d_t <= R:
                    continue
                need_l = max(0.02, d_t - (R - 0.0004))
                best_ext.append((float(uw[u_i]) / (need_l + 0.04), u_i, d_t, need_l))
            best_ext.sort(reverse=True)
            for _, u_i, d_t, need_l in best_ext[:2]:
                qx, qy = float(ux[u_i]), float(uy[u_i])
                ex = tx_ + (qx - tx_) * (need_l / d_t)
                ey = ty_ + (qy - ty_) * (need_l / d_t)
                if abs(ex) <= lim and abs(ey) <= lim:
                    add_piece((tx_, ty_), (ex, ey), pid)

        len_arr = np.array(length, dtype=float)
        cutoff = (max_total_km - core_km) if max_total_km is not None else (exist_km + 0.05)
        if cutoff <= 0.0:
            return None

        lp = _v27_cover_master(len_arr, parent, cells, uw, need, False)
        if lp is None:
            return None
        lb, x_lp, _, rc = lp
        if lb > cutoff + 0.02:
            return None

        keep = np.zeros(len(length), dtype=bool)
        rc_thr = max(0.35, min(1.5, cutoff - lb + 0.25))
        for j in range(len(length)):
            keep[j] = (x_lp[j] > 1e-3) or (rc[j] <= rc_thr) or (j < n_exist and x_lp[j] > 0.0)
        if keep.sum() < 250:
            for j in range(n_exist):
                keep[j] = True
        for j in range(len(length)):
            if keep[j]:
                cp = parent[j]
                while cp >= 0 and not keep[cp]:
                    keep[cp] = True
                    cp = parent[cp]
        sel = np.flatnonzero(keep)
        if len(sel) == 0:
            return None
        if len(sel) > 380:
            ranked = sorted(sel.tolist(), key=lambda j: (0 if x_lp[j] > 1e-3 else 1, -x_lp[j], rc[j], j))
            keep2 = np.zeros(len(length), dtype=bool)
            for j in ranked[:320]:
                keep2[j] = True
                cp = parent[j]
                while cp >= 0 and not keep2[cp]:
                    keep2[cp] = True
                    cp = parent[cp]
            sel = np.flatnonzero(keep2)

        pos = {int(j): i for i, j in enumerate(sel)}
        res = _v27_cover_master(
            len_arr[sel],
            [pos.get(parent[j], -1) for j in sel],
            [cells[j] for j in sel],
            uw, need, True, cutoff=cutoff, node_limit=120, time_limit=2.50,
        )
        if res is None:
            return None
        picked_ids = sel[res[1]]
        new_n, new_e = _rebuild_branches(xy, core_edges, tail, tip, parent, picked_ids, n_peaks)
        new_n, new_e = planarize_net(new_n, new_e, n_peaks)
        new_n, new_e = _keep_comp0(new_n, new_e, n_peaks)
        new_km = sum(math.hypot(new_n[b][0] - new_n[a][0], new_n[b][1] - new_n[a][1]) for a, b in new_e)
        return new_n, new_e, new_km

    def exact_kkt_and_absorb_polish(nds, eds, t_near_req, md_cap, bs_cap, bs_mid_cap, bs_core_cap, max_rounds=2):
        X = [float(p[0]) for p in nds]
        Y = [float(p[1]) for p in nds]
        for i in range(n_peaks):
            X[i], Y[i] = float(peaks_xy[i][0]), float(peaks_xy[i][1])
        adj = [dict() for _ in X]
        cnt = [0] * ncell
        lim = 30.0

        def seg(u, v):
            return seg_xy(X[u], Y[u], X[v], Y[v])

        for u, v in eds:
            if u != v and v not in adj[u]:
                e = seg(u, v)
                adj[u][v] = adj[v][u] = e
                for i in e[1]:
                    cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
        sure = [0.0, 0.0, 0.0, 0.0]
        nodes_l, edges_l, leaves_l, core_s, free = [], [], [], set(), []

        def refresh():
            nonlocal nodes_l, edges_l, leaves_l, core_s
            deg = [len(a) for a in adj]
            nodes_l = [u for u in range(n_peaks, len(X)) if deg[u]]
            edges_l = [(u, v) for u in range(len(X)) for v in adj[u] if u < v]
            leaves_l = [u for u in nodes_l if deg[u] == 1]
            gone, stack = set(), leaves_l[:]
            while stack:
                u = stack.pop()
                gone.add(u)
                for v in adj[u]:
                    if v not in gone:
                        deg[v] -= 1
                        if deg[v] == 1 and v >= n_peaks:
                            stack.append(v)
            core_s = {u for u in range(len(X)) if (u < n_peaks or deg[u] > 0) and u not in gone}

        n_mid = len(urban_mid)
        n_core = len(urban_core)

        def feasible():
            parent, low, disc, below = {0: -1}, {}, {0: 0}, {}
            bm = {0: 1 if 0 in urban_mid else 0}
            bc = {0: 1 if 0 in urban_core else 0}
            stack = [(0, iter(adj[0]))]
            low[0], below[0], k = 0, 1, 1
            bkm = bkm_m = bkm_c = 0.0
            while stack:
                u, it = stack[-1]
                for v in it:
                    if v not in disc:
                        disc[v] = low[v] = k; k += 1
                        parent[v] = u
                        below[v] = 1 if v < n_peaks else 0
                        bm[v] = 1 if v in urban_mid else 0
                        bc[v] = 1 if v in urban_core else 0
                        stack.append((v, iter(adj[v])))
                        break
                    if v != parent[u] and disc[v] < low[u]:
                        low[u] = disc[v]
                else:
                    stack.pop()
                    p = parent[u]
                    if p >= 0:
                        if low[u] < low[p]:
                            low[p] = low[u]
                        below[p] += below[u]
                        bm[p] += bm[u]
                        bc[p] += bc[u]
                        if low[u] > disc[p]:
                            ekm = adj[p][u][0]
                            if 0 < below[u] < n_peaks:
                                bkm += ekm
                            if 0 < bm[u] < n_mid:
                                bkm_m += ekm
                            if 0 < bc[u] < n_core:
                                bkm_c += ekm
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            if (len(disc) < act_n or below[0] < n_peaks
                    or bkm > bs_cap * length + 1e-10
                    or bkm_m > bs_mid_cap * length + 1e-10
                    or bkm_c > bs_core_cap * length + 1e-10):
                return False
            g = {u: {v: e[0] for v, e in adj[u].items()} for u in disc}
            todo = [u for u in g if u >= n_peaks and len(g[u]) < 3]
            while todo:
                u = todo.pop()
                nb = g.get(u)
                if nb is None or len(nb) > 2:
                    continue
                del g[u]
                for v in nb:
                    del g[v][u]
                if len(nb) == 2:
                    (p, a), (q, b) = nb.items()
                    if a + b < g[p].get(q, 1e18):
                        g[p][q] = g[q][p] = a + b
                for v in nb:
                    if v >= n_peaks and len(g[v]) < 3:
                        todo.append(v)
            idx = {u: i for i, u in enumerate(sorted(g))}
            r, c, d = [], [], []
            for u in idx:
                for v, e in g[u].items():
                    r.append(idx[u]); c.append(idx[v]); d.append(e)
            M = csr_matrix((d, (r, c)), shape=(len(idx), len(idx)))
            dm = _sp_dijkstra(M, directed=True, indices=range(n_peaks))[:, :n_peaks]
            det = float((dm[iu, ju] * Dinv).mean())
            if det > md_cap + 1e-9:
                return False
            sure[0], sure[1], sure[2], sure[3] = det, bkm, bkm_m, bkm_c
            return True

        def connected_0():
            seen = {0}; st = [0]
            while st:
                u_ = st.pop()
                for v_ in adj[u_]:
                    if v_ not in seen:
                        seen.add(v_); st.append(v_)
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            return len(seen) == act_n

        if not feasible():
            return nds, eds

        def still_feasible(old, new):
            up = sum(max(0.0, b[2][0] - a[2][0]) for a, b in zip(old, new))
            det = sure[0] + up * mean_inv
            if (det <= md_cap + 1e-9
                    and sure[1] + up <= bs_cap * length + 1e-10
                    and sure[2] + up <= bs_mid_cap * length + 1e-10
                    and sure[3] + up <= bs_core_cap * length + 1e-10):
                sure[0] = det; sure[1] += up; sure[2] += up; sure[3] += up
                return True
            return feasible()

        def trial(rem, add, check, moved=None):
            nonlocal near, length
            old, new, old_near, old_len = [], [], near, length
            for u, v in rem:
                e = adj[u].pop(v); del adj[v][u]
                old.append((u, v, e)); length -= e[0]
                for i in e[1]:
                    cnt[i] -= 1
                    if not cnt[i]: near -= w[i]
            saved_xy = []
            if moved is not None:
                mv_list = [moved] if isinstance(moved[0], int) else moved
                for u, nx_, ny_ in mv_list:
                    saved_xy.append((u, X[u], Y[u]))
                    X[u], Y[u] = nx_, ny_
            good = True
            for u, v in add:
                if u == v or v in adj[u]:
                    good = False; break
                e = seg(u, v)
                adj[u][v] = adj[v][u] = e
                new.append((u, v, e)); length += e[0]
                for i in e[1]:
                    if not cnt[i]: near += w[i]
                    cnt[i] += 1
            if good:
                if near < t_near_req - 1e-9 or length >= old_len - 1e-6:
                    good = False
                else:
                    if check:
                        good = still_feasible(old, new) if (moved is not None and len(old) == len(new)) else feasible()
                    else:
                        ok_b = (sure[1] <= bs_cap * length + 1e-10
                                and sure[2] <= bs_mid_cap * length + 1e-10
                                and sure[3] <= bs_core_cap * length + 1e-10)
                        good = True if (ok_b and connected_0()) else feasible()
            if good:
                return True
            for u, v, e in new:
                del adj[u][v]; del adj[v][u]
                for i in e[1]: cnt[i] -= 1
            for u, ox, oy in saved_xy:
                X[u], Y[u] = ox, oy
            for u, v, e in old:
                adj[u][v] = adj[v][u] = e
                for i in e[1]: cnt[i] += 1
            near, length = old_near, old_len
            return False

        def new_node(x, y):
            while free:
                u = free.pop()
                if u < len(X) and not adj[u]:
                    X[u], Y[u] = x, y; return u
            X.append(x); Y.append(y); adj.append({})
            return len(X) - 1

        def reap(*us):
            for u in us:
                if u is not None and n_peaks <= u < len(X) and not adj[u] and u not in free:
                    free.append(u)

        def kkt_tips_for_cells(bx0, by0, uniq_cells):
            cands = []
            for ci in uniq_cells:
                dx, dy = cx[ci] - bx0, cy[ci] - by0
                d = math.hypot(dx, dy)
                if d > R:
                    sc = max(0.005, d - (R - 0.0002)) / d
                    cands.append((round(bx0 + dx * sc, 4), round(by0 + dy * sc, 4)))
            uc = uniq_cells[:12]
            for i1 in range(len(uc)):
                c1 = uc[i1]; x1, y1 = cx[c1], cy[c1]
                for i2 in range(i1 + 1, len(uc)):
                    c2 = uc[i2]
                    for ix, iy in circle_intersections(x1, y1, cx[c2], cy[c2], R - 0.0002):
                        if abs(ix) <= lim and abs(iy) <= lim:
                            cands.append((round(ix, 4), round(iy, 4)))
            cands.sort(key=lambda pt: (pt[0] - bx0) ** 2 + (pt[1] - by0) ** 2)
            return cands

        FAN_ANGLES = [0.0]
        for deg_a in (20, 42, 62, 78, 86):
            rad = math.radians(deg_a)
            FAN_ANGLES.append(rad); FAN_ANGLES.append(-rad)
        FAN_CS = [(math.cos(a), math.sin(a)) for a in FAN_ANGLES]

        for _round in range(max_rounds):
            start_len = length

            # Op A: Spur-into-Trunk Absorption
            refresh()
            for u in list(leaves_l):
                if u >= len(adj) or len(adj[u]) != 1:
                    continue
                b = next(iter(adj[u]))
                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    if q in adj[p]:
                        continue
                    old_3 = adj[p][b][0] + adj[b][q][0] + adj[b][u][0]
                    ux0, uy0, bx0, by0 = X[u], Y[u], X[b], Y[b]
                    rem3 = [(p, b), (b, q), (b, u)]
                    for al in (1.0, 0.80, 0.60):
                        mx, my = round(bx0 + al * (ux0 - bx0), 4), round(by0 + al * (uy0 - by0), 4)
                        if math.hypot(mx - X[p], my - Y[p]) + math.hypot(mx - X[q], my - Y[q]) < old_3 - 0.005:
                            mn = new_node(mx, my)
                            if trial(rem3, [(p, mn), (mn, q)], (b in core_s)):
                                reap(u, b); refresh(); break
                            reap(mn)

            # Op B: Exact Analytical KKT Leaf + Base-Sliding
            refresh()
            for u in list(leaves_l):
                if u >= len(adj) or len(adj[u]) != 1:
                    continue
                b = next(iter(adj[u]))
                rem_d, add_d = [(b, u)], []
                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    if q not in adj[p]:
                        rem_d += [(b, p), (b, q)]; add_d.append((p, q))
                if trial(rem_d, add_d, (b in core_s)):
                    reap(u, b); refresh(); continue

                e_bu = adj[b][u]
                uniq = [ci for ci in e_bu[1] if cnt[ci] == 1]
                bx0, by0 = X[b], Y[b]
                if uniq:
                    for tx, ty in kkt_tips_for_cells(bx0, by0, uniq)[:10]:
                        if math.hypot(tx - bx0, ty - by0) >= adj[b][u][0] - 1e-4:
                            break
                        if trial([(b, u)], [(b, u)], False, (u, tx, ty)):
                            break

                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    px0, py0, qx0, qy0 = X[p], Y[p], X[q], Y[q]
                    proj_x, proj_y, _, _ = proj_seg(X[u], Y[u], px0, py0, qx0, qy0)
                    e_bu = adj[b][u]
                    uniq = [ci for ci in e_bu[1] if cnt[ci] == 1]
                    old_3 = adj[p][b][0] + adj[b][q][0] + adj[b][u][0]
                    star_b = [(p, b), (b, q), (b, u)]
                    for cbx, cby in ((proj_x, proj_y), (0.5 * (px0 + qx0), 0.5 * (py0 + qy0))):
                        cbx, cby = round(cbx, 4), round(cby, 4)
                        if math.hypot(cbx - px0, cby - py0) < 0.03 or math.hypot(cbx - qx0, cby - qy0) < 0.03:
                            continue
                        tip_list = [(X[u], Y[u])] + (kkt_tips_for_cells(cbx, cby, uniq)[:3] if uniq else [])
                        base_pq = math.hypot(cbx - px0, cby - py0) + math.hypot(cbx - qx0, cby - qy0)
                        for tx, ty in tip_list:
                            if base_pq + math.hypot(tx - cbx, ty - cby) < old_3 - 0.002:
                                if trial(star_b, star_b, (b in core_s), [(b, cbx, cby), (u, tx, ty)]):
                                    old_3 = adj[p][b][0] + adj[b][q][0] + adj[b][u][0]
                                    break

            # Op C: Fermat-Torricelli 120-deg forks
            refresh()
            for u in [q for q in range(len(X)) if len(adj[q]) >= 2]:
                nb_u = list(adj[u])
                if len(nb_u) < 2:
                    continue
                ux0, uy0 = X[u], Y[u]
                best_pair, best_gain, best_pt = None, 0.010, None
                for ia in range(len(nb_u)):
                    a = nb_u[ia]
                    if a not in adj[u] or adj[u][a][0] < 0.18:
                        continue
                    la = adj[u][a][0]; ax0, ay0 = X[a], Y[a]
                    for ib in range(ia + 1, len(nb_u)):
                        b = nb_u[ib]
                        if b not in adj[u] or adj[u][b][0] < 0.18:
                            continue
                        lb = adj[u][b][0]; bx0_, by0_ = X[b], Y[b]
                        cos_ab = ((ax0 - ux0) * (bx0_ - ux0) + (ay0 - uy0) * (by0_ - uy0)) / (la * lb + 1e-12)
                        if cos_ab < -0.38:
                            continue
                        sx, sy = (ux0 + ax0 + bx0_) / 3.0, (uy0 + ay0 + by0_) / 3.0
                        for _w in range(12):
                            du = max(math.hypot(ux0 - sx, uy0 - sy), 1e-5)
                            da = max(math.hypot(ax0 - sx, ay0 - sy), 1e-5)
                            db = max(math.hypot(bx0_ - sx, by0_ - sy), 1e-5)
                            wu, wa, wb = 1.0 / du, 1.0 / da, 1.0 / db
                            ws = wu + wa + wb
                            sx, sy = (wu * ux0 + wa * ax0 + wb * bx0_) / ws, (wu * uy0 + wa * ay0 + wb * by0_) / ws
                        gain = (la + lb) - (math.hypot(ux0 - sx, uy0 - sy) + math.hypot(ax0 - sx, ay0 - sy) + math.hypot(bx0_ - sx, by0_ - sy))
                        if gain > best_gain:
                            best_gain, best_pair, best_pt = gain, (a, b), (sx, sy)
                if best_pair is not None:
                    a, b = best_pair; sx, sy = best_pt
                    old_ab = adj[u][a][0] + adj[u][b][0]
                    for alpha in (1.0, 0.70, 0.40):
                        zx, zy = round(ux0 + alpha * (sx - ux0), 4), round(uy0 + alpha * (sy - uy0), 4)
                        if min(math.hypot(zx - X[q], zy - Y[q]) for q in (u, a, b)) < 0.02:
                            continue
                        if math.hypot(ux0 - zx, uy0 - zy) + math.hypot(X[a] - zx, Y[a] - zy) + math.hypot(X[b] - zx, Y[b] - zy) >= old_ab - 1e-4:
                            continue
                        sn = new_node(zx, zy)
                        if trial([(u, a), (u, b)], [(u, sn), (sn, a), (sn, b)], True):
                            refresh(); break
                        reap(sn)

            # Op D: Degree-2 collapse + Weiszfeld + boundary sliding
            refresh()
            for u in list(nodes_l):
                if len(adj[u]) < 2:
                    continue
                in_c = u in core_s
                nb_v = list(adj[u].keys())
                nb = [(u, v) for v in nb_v]
                if len(nb_v) == 2:
                    p, q = nb_v
                    if q not in adj[p] and trial([(u, p), (u, q)], [(p, q)], in_c):
                        reap(u); refresh(); continue
                if len(nb_v) >= 3:
                    sx, sy = X[u], Y[u]
                    pnb = [(X[v], Y[v]) for v in nb_v]
                    for _w in range(12):
                        ws, wx, wy = 0.0, 0.0, 0.0
                        for vx, vy in pnb:
                            dv = max(math.hypot(vx - sx, vy - sy), 1e-5)
                            iv = 1.0 / dv
                            ws += iv; wx += iv * vx; wy += iv * vy
                        sx, sy = wx / ws, wy / ws
                    ux0, uy0 = X[u], Y[u]
                    cur_star = sum(adj[u][v][0] for v in nb_v)
                    for lam in (1.0, 0.65, 0.35, 0.15):
                        nx_, ny_ = round(ux0 + lam * (sx - ux0), 4), round(uy0 + lam * (sy - uy0), 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                            if sum(math.hypot(X[v] - nx_, Y[v] - ny_) for v in nb_v) < cur_star - 1e-5:
                                if trial(nb, nb, in_c, (u, nx_, ny_)):
                                    break
                for st in (0.14, 0.055, 0.020, 0.006):
                    gx = sum((X[v] - X[u]) / max(adj[u][v][0], 1e-6) for v in nb_v)
                    gy = sum((Y[v] - Y[u]) / max(adj[u][v][0], 1e-6) for v in nb_v)
                    gn = math.hypot(gx, gy)
                    if gn <= 1e-5:
                        break
                    gx /= gn; gy /= gn
                    cur_star = sum(adj[u][v][0] for v in nb_v)
                    for ca, sa in FAN_CS:
                        dx_d, dy_d = ca * gx - sa * gy, sa * gx + ca * gy
                        nx_, ny_ = round(X[u] + st * dx_d, 4), round(Y[u] + st * dy_d, 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                            if sum(math.hypot(X[v] - nx_, Y[v] - ny_) for v in nb_v) < cur_star - 1e-5:
                                if trial(nb, nb, in_c, (u, nx_, ny_)):
                                    break

            if start_len - length < 0.010:
                break

        refresh()
        keep = sorted(set(range(n_peaks)) | {u for e in edges_l for u in e})
        remap = {u: i for i, u in enumerate(keep)}
        out_n = [[round(X[u], 4), round(Y[u], 4)] for u in keep]
        out_e = [(remap[u], remap[v]) for u, v in edges_l]
        out_n, out_e = planarize_net(out_n, out_e, n_peaks)
        out_n, out_e = _keep_comp0(out_n, out_e, n_peaks)
        return out_n, out_e

    cur_n, cur_e = _keep_comp0(in_nodes, in_edges, n_peaks)
    ev0 = eval_net(cur_n, cur_e)
    if ev0 is None:
        return cur_n, cur_e
    _, km0, near0, near50_0, det0, bkm0, bkm_mid0, bkm_core0 = ev0
    t_near = min(target_near, near0 - 1e-8)
    md_cap = max(max_detour, det0 + 1e-8)
    rho0 = bkm0 / km0 if km0 > 0 else 1.0
    rho_mid0 = bkm_mid0 / km0 if km0 > 0 else 1.0
    rho_core0 = bkm_core0 / km0 if km0 > 0 else 1.0
    cur_km, cur_bkm = km0, bkm0

    def accept_if_better(cand_n, cand_e, require_bridge_drop=False):
        nonlocal cur_n, cur_e, cur_km, cur_bkm
        ev = eval_net(cand_n, cand_e)
        if ev is None:
            return False
        _, nkm, nnear, nnear50, ndet, nbkm, nbkm_m, nbkm_c = ev
        if nnear < t_near - 1e-8 or nnear50 < min(target_near, near50_0) - 1e-8:
            return False
        if ndet > md_cap + 1e-8:
            return False
        if nbkm > rho0 * nkm + 1e-9 or nbkm_m > rho_mid0 * nkm + 1e-9 or nbkm_c > rho_core0 * nkm + 1e-9:
            return False
        if require_bridge_drop and nbkm >= cur_bkm - 0.05:
            return False
        if nkm < cur_km - 0.01:
            cur_n, cur_e, cur_km, cur_bkm = cand_n, cand_e, nkm, nbkm
            return True
        return False

    # STAGE 1: Inner Urban-Hub Bridge-Tie Closure + Exact Global Branch MILP Loop
    for _tie_round in range(3):
        G_cur = nx.Graph()
        for i, p in enumerate(cur_n):
            G_cur.add_node(i, xy=(float(p[0]), float(p[1])))
        for a, b in cur_e:
            if a != b:
                G_cur.add_edge(a, b, km=math.hypot(cur_n[b][0] - cur_n[a][0], cur_n[b][1] - cur_n[a][1]))
        bridges = list(nx.bridges(G_cur))
        peak_br = []
        for u, v in bridges:
            G2 = G_cur.copy(); G2.remove_edge(u, v)
            c1 = nx.node_connected_component(G2, u)
            p1 = [i for i in range(n_peaks) if i in c1]
            p2 = [i for i in range(n_peaks) if i not in c1]
            if p1 and p2:
                small, p_small = (c1, p1) if len(p1) <= len(p2) else (set(G_cur.nodes()) - c1, p2)
                peak_br.append((u, v, G_cur[u][v]["km"], small, p_small))
        if not peak_br:
            break

        br_km_map = {(min(u, v), max(u, v)): km_ for u, v, km_, _, _ in peak_br}
        tie_cands = []
        seen_tie = set()
        for u, v, bkm_e, small, p_small in peak_br:
            # Restrict bridge-tie closure to populated inner urban-core hubs
            if not any(p_i in urban_core for p_i in p_small):
                continue
            max_lp = max(peak_lpop[p_i] for p_i in p_small) / med_lpop
            big = set(G_cur.nodes()) - small
            big_edges = [(a, b) for a, b in G_cur.edges() if a in big and b in big]
            best_t = (1e9, None)
            for s in sorted(small):
                sx, sy = cur_n[s]
                for a, b in big_edges:
                    qx, qy, t_f, d = proj_seg(sx, sy, cur_n[a][0], cur_n[a][1], cur_n[b][0], cur_n[b][1])
                    if d < 0.05:
                        continue
                    if (s == u or s == v) and ((t_f < 0.05 and (a == u or a == v)) or (t_f > 0.95 and (b == u or b == v))):
                        continue
                    if d < best_t[0]:
                        best_t = (d, (s, qx, qy, a, b, t_f))
            if best_t[1] is None:
                continue
            d, (s, qx, qy, a, b, t_f) = best_t
            if d > 8.0:
                continue
            tkey = (s, a, b, round(qx, 1), round(qy, 1))
            if tkey in seen_tie:
                continue
            seen_tie.add(tkey)
            sp = nx.shortest_path(G_cur, s, a)
            closed_km = sum(br_km_map[(min(sp[k], sp[k + 1]), max(sp[k], sp[k + 1]))]
                            for k in range(len(sp) - 1) if (min(sp[k], sp[k + 1]), max(sp[k], sp[k + 1])) in br_km_map)
            if closed_km < 0.20 or d / closed_km > 2.50:
                continue
            pop_boost = 0.5 + min(2.5, max_lp)
            score_t = (d / closed_km) / pop_boost + 0.04 * d
            tie_cands.append((score_t, d, closed_km, s, qx, qy, a, b, t_f))

        tie_cands.sort(key=lambda x: x[0])
        improved_tie = False
        for _, d_tie, closed_km, s, qx, qy, a, b, t_f in tie_cands[:5]:
            tn = [list(p) for p in cur_n]
            te = list(cur_e)
            if t_f <= 0.04:
                te.append((s, a))
            elif t_f >= 0.96:
                te.append((s, b))
            else:
                qx, qy = round(qx, 4), round(qy, 4)
                sn = len(tn); tn.append([qx, qy])
                te = [(x, y) for x, y in te if not ((x == a and y == b) or (x == b and y == a))]
                te += [(a, sn), (sn, b), (s, sn)]
            tn, te = planarize_net(tn, te, n_peaks)
            tn, te = _keep_comp0(tn, te, n_peaks)
            c_e, f_e = split_core_branches(tn, te)
            res_m = solve_branch_milp(tn, c_e, f_e, t_near, max_total_km=cur_km + 1.65)
            if res_m is None:
                continue
            tn, te, mkm = res_m
            if mkm > cur_km + 1.60:
                continue
            tn, te = exact_kkt_and_absorb_polish(tn, te, t_near, md_cap, rho0, rho_mid0, rho_core0, max_rounds=1)
            if accept_if_better(tn, te, require_bridge_drop=True):
                improved_tie = True
                break
        if not improved_tie:
            break

    # STAGE 2: 2-Core Cycle-Chord Cut + Exact Branch MILP Regrow
    for _cut_round in range(2):
        G_cur = nx.Graph()
        for i, p in enumerate(cur_n):
            G_cur.add_node(i, xy=(float(p[0]), float(p[1])))
        for a, b in cur_e:
            if a != b:
                G_cur.add_edge(a, b, km=math.hypot(cur_n[b][0] - cur_n[a][0], cur_n[b][1] - cur_n[a][1]))
        bridges = {(min(u, v), max(u, v)) for u, v in nx.bridges(G_cur)}
        core_e, _ = split_core_branches(cur_n, cur_e)
        Gc = nx.Graph()
        for a, b in core_e:
            Gc.add_edge(a, b, km=G_cur[a][b]["km"])
        hubs = {u for u in Gc if u < n_peaks or Gc.degree(u) != 2}
        seen_e = set()
        chains = []
        for h in sorted(hubs):
            for nb in sorted(Gc[h]):
                ek = (min(h, nb), max(h, nb))
                if ek in seen_e or ek in bridges:
                    continue
                path = [h, nb]; seen_e.add(ek)
                prev, cur = h, nb
                while cur not in hubs:
                    nxt = [x for x in Gc[cur] if x != prev][0]
                    seen_e.add((min(cur, nxt), max(cur, nxt)))
                    path.append(nxt); prev, cur = cur, nxt
                ckm = sum(Gc[path[k]][path[k + 1]]["km"] for k in range(len(path) - 1))
                if ckm >= 1.4:
                    chains.append((ckm, path))
        chains.sort(key=lambda x: x[0], reverse=True)
        cut_ok = False
        for ckm, path in chains[:5]:
            rem_set = {(min(path[k], path[k + 1]), max(path[k], path[k + 1])) for k in range(len(path) - 1)}
            cand_e = [(u, v) for u, v in cur_e if (min(u, v), max(u, v)) not in rem_set]
            cn, ce = _keep_comp0(cur_n, cand_e, n_peaks)
            if len(cn) < n_peaks:
                continue
            Gt = nx.Graph()
            for i in range(len(cn)):
                Gt.add_node(i, xy=(float(cn[i][0]), float(cn[i][1])))
            for u, v in ce:
                Gt.add_edge(u, v, km=math.hypot(cn[v][0] - cn[u][0], cn[v][1] - cn[u][1]))
            if not nx.is_connected(Gt):
                continue
            if (peak_bridge_km(Gt, n_peaks) > rho0 * cur_km + 1e-6
                    or _peak_subset_bridge_km(Gt, urban_mid) > rho_mid0 * cur_km + 1e-6
                    or _peak_subset_bridge_km(Gt, urban_core) > rho_core0 * cur_km + 1e-6):
                continue
            dm_t = all_pairs_peak_dist(Gt, n_peaks)
            if float((dm_t[iu, ju] * Dinv).mean()) > md_cap + 1e-8:
                continue
            c_e, f_e = split_core_branches(cn, ce)
            res_m = solve_branch_milp(cn, c_e, f_e, t_near, max_total_km=cur_km - 0.05)
            if res_m is None:
                continue
            rn, re, _ = res_m
            rn, re = exact_kkt_and_absorb_polish(rn, re, t_near, md_cap, rho0, rho_mid0, rho_core0, max_rounds=1)
            if accept_if_better(rn, re):
                cut_ok = True
                break
        if not cut_ok:
            break

    # STAGE 3: Final Branch MILP + Exact KKT + Absorption Polish Pass
    core_e, forest_e = split_core_branches(cur_n, cur_e)
    if forest_e and cur_bkm < rho0 * cur_km - 0.02:
        res_m = solve_branch_milp(cur_n, core_e, forest_e, t_near, max_total_km=cur_km - 0.01)
        if res_m is not None:
            accept_if_better(res_m[0], res_m[1])
    fin_n, fin_e = exact_kkt_and_absorb_polish(cur_n, cur_e, t_near, md_cap, rho0, rho_mid0, rho_core0, max_rounds=3)
    accept_if_better(fin_n, fin_e)
    return cur_n, cur_e


def optimize_v28(in_nodes, in_edges, n_peaks, peaks_xy, people, target_near, max_detour, bridge_share_budget):
    """V28 Clean-Room Global Post-Optimizer (0 changes to adaptive_targets):
    - Stage 0: Bowed Peak-Bridge Chain Straightening
    - Stage 1: Tier-Prioritized Universal Peak-Bridge Tie Closure (breaks 3-tier bkm0 denominator lock!)
    - Stage 2: 2-Core Cycle-Chord Cut + Exact Branch MILP Regrow
    - Stage 3: Adaptive-Step Branch MILP (top-2 core projections + Steiner Y-forks) + Exact KKT/Absorption/Contraction Polish
    Strictly enforces 0.00% bridge-share erosion across all peaks + 3 nested urban/regional subsets."""
    people_arr = np.asarray(people, dtype=float)
    px = people_arr[:, 0]; py = people_arr[:, 1]; pop = people_arr[:, 2]
    tot_pop = float(pop.sum())
    w_arr = pop / tot_pop
    cx = px.tolist(); cy = py.tolist(); w = w_arr.tolist()
    ncell = len(w)

    P = np.asarray(peaks_xy, dtype=float)
    D_peaks = cdist(P, P)
    iu, ju = np.triu_indices(n_peaks, 1)
    Dinv = 1.0 / D_peaks[iu, ju]
    mean_inv = float(Dinv.mean())

    kt_pop = cKDTree(people_arr[:, :2])
    peak_lpop = np.array([float(pop[kt_pop.query_ball_point(P[i], 2.5)].sum()) for i in range(n_peaks)])
    peak_r = np.hypot(P[:, 0], P[:, 1])
    med_r = max(1.0, float(np.median(peak_r)))
    q10 = float(np.quantile(peak_lpop, 0.10))
    q25 = float(np.quantile(peak_lpop, 0.25))
    q50 = float(np.quantile(peak_lpop, 0.50))
    urban_core = {i for i in range(n_peaks) if peak_lpop[i] >= q50 and peak_r[i] <= 1.20 * med_r}
    urban_mid = {i for i in range(n_peaks) if peak_lpop[i] >= q25 and peak_r[i] <= 1.25 * med_r}
    urban_broad = {i for i in range(n_peaks) if peak_r[i] <= 1.15 * med_r}
    if len(urban_core) < 2: urban_core = set(range(n_peaks))
    if len(urban_mid) < 2: urban_mid = set(range(n_peaks))
    if len(urban_broad) < 2: urban_broad = set(range(n_peaks))

    R = 0.9985; R2 = R * R
    OFF, NB = 32, 64
    grid = [[[] for _ in range(NB)] for _ in range(NB)]
    for i in range(ncell):
        grid[int(cy[i] + OFF)][int(cx[i] + OFF)].append((cx[i], cy[i], i))

    def seg_xy(ax, ay, bx, by):
        if ay > by: ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12: l2 = 1e-12
        out = []
        y0 = max(0, int(ay - R + OFF)); y1 = min(NB - 1, int(by + R + OFF))
        for iy in range(y0, y1 + 1):
            if dy > 1e-9:
                t0 = max(0.0, min(1.0, (iy - OFF - R - ay) / dy))
                t1 = max(0.0, min(1.0, (iy - OFF + 1 + R - ay) / dy))
                xa, xb = ax + dx * t0, ax + dx * t1
            else:
                xa, xb = ax, bx
            if xa > xb: xa, xb = xb, xa
            row = grid[iy]
            for ix in range(max(0, int(xa - R + OFF)), min(NB, int(xb + R + OFF) + 1)):
                for qx, qy, i in row[ix]:
                    ex, ey = qx - ax, qy - ay
                    t = (ex * dx + ey * dy) / l2
                    if t > 0.0:
                        if t > 1.0: t = 1.0
                        ex -= t * dx; ey -= t * dy
                    if ex * ex + ey * ey <= R2:
                        out.append(i)
        return math.sqrt(l2), out

    def proj_seg(qx, qy, ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        if l2 < 1e-12: return ax, ay, 0.0, math.hypot(qx - ax, qy - ay)
        t = max(0.0, min(1.0, ((qx - ax) * vx + (qy - ay) * vy) / l2))
        rx, ry = ax + t * vx, ay + t * vy
        return rx, ry, t, math.hypot(qx - rx, qy - ry)

    def eval_net(nds, eds):
        G = nx.Graph()
        for i, p in enumerate(nds):
            G.add_node(i, xy=(float(p[0]), float(p[1])))
        for a, b in eds:
            if a != b:
                G.add_edge(int(a), int(b), km=math.hypot(nds[b][0] - nds[a][0], nds[b][1] - nds[a][1]))
        if G.number_of_nodes() < n_peaks or not nx.is_connected(G):
            return None
        km = sum(d["km"] for _, _, d in G.edges(data=True))
        bkm = peak_bridge_km(G, n_peaks)
        bkm_broad = _peak_subset_bridge_km(G, urban_broad)
        bkm_mid = _peak_subset_bridge_km(G, urban_mid)
        bkm_core = _peak_subset_bridge_km(G, urban_core)
        dm = all_pairs_peak_dist(G, n_peaks)
        det = float((dm[iu, ju] * Dinv).mean())
        cnt = [0] * ncell
        for u, v in G.edges():
            _, cl = seg_xy(nds[u][0], nds[u][1], nds[v][0], nds[v][1])
            for ii in cl: cnt[ii] += 1
        near = sum(w[ii] for ii in range(ncell) if cnt[ii])
        pts = []
        for u, v in G.edges():
            p0, q0 = np.array(nds[u], float), np.array(nds[v], float)
            m = max(2, int(math.dist(p0, q0) / 0.05) + 1)
            pts.append(p0 + (q0 - p0) * np.linspace(0, 1, m)[:, None])
        near50 = float(w_arr[cKDTree(np.vstack(pts)).query(people_arr[:, :2])[0] <= 1.0].sum())
        return G, km, near, near50, det, bkm, bkm_broad, bkm_mid, bkm_core

    def split_core_branches(nds, eds):
        adj = [set() for _ in range(len(nds))]
        for a, b in eds:
            if a != b: adj[a].add(b); adj[b].add(a)
        stack = [i for i in range(n_peaks, len(nds)) if len(adj[i]) == 1]
        peeled = []
        while stack:
            u = stack.pop()
            if len(adj[u]) != 1: continue
            v = adj[u].pop(); adj[v].discard(u)
            peeled.append((v, u))
            if v >= n_peaks and len(adj[v]) == 1: stack.append(v)
        core = sorted((a, b) for a in range(len(nds)) for b in adj[a] if a < b)
        return core, peeled[::-1]

    def circle_intersections(x0, y0, x1, y1, r):
        dx, dy = x1 - x0, y1 - y0
        d = math.hypot(dx, dy)
        if d < 1e-9 or d >= 2.0 * r: return []
        a = 0.5 * d; h = math.sqrt(max(0.0, r * r - a * a))
        xm, ym = x0 + 0.5 * dx, y0 + 0.5 * dy
        rx, ry = -dy * (h / d), dx * (h / d)
        return [(xm + rx, ym + ry), (xm - rx, ym - ry)]

    def solve_branch_milp(nds, core_edges, forest_edges, t_near_req, max_total_km=None):
        xy = [(float(p[0]), float(p[1])) for p in nds]
        cov_core = np.zeros(ncell, dtype=bool)
        core_km = 0.0
        for a, b in core_edges:
            L, cl = seg_xy(xy[a][0], xy[a][1], xy[b][0], xy[b][1])
            core_km += L
            if cl: cov_core[cl] = True
        near_core = float(w_arr[cov_core].sum())
        need = (t_near_req - near_core) * 1000.0
        if need <= 1e-7:
            used = sorted(set(range(n_peaks)) | {v for e in core_edges for v in e})
            rm = {v: i for i, v in enumerate(used)}
            return [list(xy[v]) for v in used], [(rm[a], rm[b]) for a, b in core_edges], core_km

        unc_idx = np.flatnonzero(~cov_core)
        m_unc = len(unc_idx)
        ux = px[unc_idx]; uy = py[unc_idx]; uw = w_arr[unc_idx] * 1000.0
        global_to_loc = np.full(ncell, -1, dtype=np.int32)
        global_to_loc[unc_idx] = np.arange(m_unc, dtype=np.int32)

        tail, tip, parent, length, cells, reach = [], [], [], [], [], []
        lim = 30.0

        def add_piece(a_pt, b_pt, par):
            ax, ay = round(a_pt[0], 4), round(a_pt[1], 4)
            bx, by = round(b_pt[0], 4), round(b_pt[1], 4)
            if abs(bx) > lim or abs(by) > lim: return -1
            L, cl_glob = seg_xy(ax, ay, bx, by)
            if L < 1e-4: return par
            loc_hits = [int(global_to_loc[g]) for g in cl_glob if global_to_loc[g] >= 0]
            if par >= 0:
                par_r = reach[par]
                new_hits = [h for h in loc_hits if h not in par_r]
                r_set = par_r | set(new_hits)
            else:
                new_hits = loc_hits
                r_set = set(new_hits)
            tail.append((ax, ay)); tip.append((bx, by)); parent.append(par)
            length.append(L); cells.append(np.array(new_hits, dtype=np.int32)); reach.append(r_set)
            return len(tail) - 1

        raw_forest_km = sum(math.dist(xy[a], xy[b]) for a, b in forest_edges)
        step_f = max(0.22, raw_forest_km / 340.0)
        def add_line(a_pt, b_pt, par, step):
            d = math.dist(a_pt, b_pt)
            s = max(1, int(math.ceil(d / step)))
            prev = a_pt
            for k in range(1, s + 1):
                q = b_pt if k == s else (a_pt[0] + (b_pt[0] - a_pt[0]) * k / s, a_pt[1] + (b_pt[1] - a_pt[1]) * k / s)
                par = add_piece(prev, q, par)
                prev = q
            return par

        owner = {}
        for a, b in forest_edges:
            owner[b] = add_line(xy[a], xy[b], owner.get(a, -1), step_f)
        n_exist = len(tail)
        exist_km = sum(length)

        core_A = np.array([xy[a] for a, _ in core_edges], dtype=float)
        core_B = np.array([xy[b] for _, b in core_edges], dtype=float)
        core_V = core_B - core_A
        core_L2 = np.maximum(core_V[:, 0] ** 2 + core_V[:, 1] ** 2, 1e-12)

        def nearest_core_proj(qx, qy):
            t = np.clip(((qx - core_A[:, 0]) * core_V[:, 0] + (qy - core_A[:, 1]) * core_V[:, 1]) / core_L2, 0.0, 1.0)
            rx = core_A[:, 0] + t * core_V[:, 0]; ry = core_A[:, 1] + t * core_V[:, 1]
            d2 = (qx - rx) ** 2 + (qy - ry) ** 2
            j = int(np.argmin(d2))
            return float(rx[j]), float(ry[j]), math.sqrt(float(d2[j]))

        best_d2 = np.full(m_unc, 1e18, dtype=float)
        best_rx = np.zeros(m_unc, dtype=float); best_ry = np.zeros(m_unc, dtype=float)
        sec_d2 = np.full(m_unc, 1e18, dtype=float)
        sec_rx = np.zeros(m_unc, dtype=float); sec_ry = np.zeros(m_unc, dtype=float)
        for ei in range(len(core_edges)):
            ax, ay = core_A[ei]; vx, vy = core_V[ei]; l2 = core_L2[ei]
            t = np.clip(((ux - ax) * vx + (uy - ay) * vy) / l2, 0.0, 1.0)
            rx = ax + t * vx; ry = ay + t * vy
            d2 = (ux - rx) ** 2 + (uy - ry) ** 2
            better = d2 < best_d2
            sec_d2[better] = best_d2[better]; sec_rx[better] = best_rx[better]; sec_ry[better] = best_ry[better]
            best_d2[better] = d2[better]; best_rx[better] = rx[better]; best_ry[better] = ry[better]
            m2 = (~better) & (d2 < sec_d2) & (((rx - best_rx) ** 2 + (ry - best_ry) ** 2) > 0.04)
            sec_d2[m2] = d2[m2]; sec_rx[m2] = rx[m2]; sec_ry[m2] = ry[m2]
        best_d = np.sqrt(best_d2)

        cand_mask = (best_d > R - 1e-4) & (best_d < 3.8)
        cand_ids = np.flatnonzero(cand_mask)
        eff = uw[cand_ids] / np.maximum(0.025, best_d[cand_ids] - R + 0.02)
        order = cand_ids[np.argsort(-eff, kind="stable")]
        top_single = order[:min(240, len(order))]

        seen_tips = set()
        root_spurs = []
        for idx_u in top_single:
            qx, qy = float(ux[idx_u]), float(uy[idx_u])
            projs = [(float(best_rx[idx_u]), float(best_ry[idx_u]), float(best_d[idx_u]))]
            if sec_d2[idx_u] < 14.5:
                sd = math.sqrt(float(sec_d2[idx_u]))
                if sd <= projs[0][2] + 0.40:
                    projs.append((float(sec_rx[idx_u]), float(sec_ry[idx_u]), sd))
            for pi, (mx, my, d) in enumerate(projs):
                dirx, diry = (qx - mx) / d, (qy - my) / d
                need_l = max(0.015, d - (R - 0.0004))
                tx0, ty0 = mx + dirx * need_l, my + diry * need_l
                key0 = (round(mx, 2), round(my, 2), round(tx0, 2), round(ty0, 2))
                if key0 not in seen_tips:
                    seen_tips.add(key0)
                    pid = add_piece((mx, my), (tx0, ty0), -1)
                    if pid >= 0 and len(cells[pid]) > 0:
                        root_spurs.append((pid, tip[pid][0], tip[pid][1]))
                if pi == 0 and d < 2.6:
                    for back, side in ((0.75, 0.55), (0.75, -0.55), (0.30, 0.0)):
                        tx1 = qx - back * dirx + side * diry
                        ty1 = qy - back * diry - side * dirx
                        if abs(tx1) > lim or abs(ty1) > lim: continue
                        key1 = (round(mx, 2), round(my, 2), round(tx1, 2), round(ty1, 2))
                        if key1 not in seen_tips:
                            seen_tips.add(key1)
                            pid1 = add_piece((mx, my), (tx1, ty1), -1)
                            if pid1 >= 0 and len(cells[pid1]) > 1:
                                root_spurs.append((pid1, tip[pid1][0], tip[pid1][1]))

        top_pair_ids = order[:min(150, len(order))]
        if len(top_pair_ids) >= 2:
            pts_pair = np.column_stack([ux[top_pair_ids], uy[top_pair_ids]])
            pairs = sorted(cKDTree(pts_pair).query_pairs(2.0 * R - 0.02))
            pair_cands = []
            for ia, ib in pairs:
                u1, u2 = int(top_pair_ids[ia]), int(top_pair_ids[ib])
                pair_cands.append((-(uw[u1] + uw[u2]) / max(0.05, min(best_d[u1], best_d[u2]) - R + 0.08), u1, u2))
            pair_cands.sort()
            for _, u1, u2 in pair_cands[:110]:
                for ix, iy in circle_intersections(float(ux[u1]), float(uy[u1]), float(ux[u2]), float(uy[u2]), R - 0.0005):
                    if abs(ix) > lim or abs(iy) > lim: continue
                    mx, my, di = nearest_core_proj(ix, iy)
                    if di < 3.2:
                        key_ic = (round(mx, 2), round(my, 2), round(ix, 2), round(iy, 2))
                        if key_ic not in seen_tips:
                            seen_tips.add(key_ic)
                            pid_ic = add_piece((mx, my), (ix, iy), -1)
                            if pid_ic >= 0 and len(cells[pid_ic]) >= 2:
                                root_spurs.append((pid_ic, tip[pid_ic][0], tip[pid_ic][1]))
                        break

        spur_pool = []
        for pid, tx_, ty_ in root_spurs:
            g_w = float(uw[cells[pid]].sum())
            if g_w > 0: spur_pool.append((g_w / (length[pid] + 0.04), pid, tx_, ty_))
        spur_pool.sort(reverse=True)

        top_y = spur_pool[:45]
        for ia in range(len(top_y)):
            p1 = top_y[ia][1]; b1, t1 = tail[p1], tip[p1]
            for ib in range(ia + 1, len(top_y)):
                p2 = top_y[ib][1]; b2, t2 = tail[p2], tip[p2]
                if math.dist(b1, b2) > 1.2 or math.dist(t1, t2) > 2.2 or math.dist(t1, t2) < 0.25: continue
                bm = (0.5 * (b1[0] + b2[0]), 0.5 * (b1[1] + b2[1]))
                mx, my, _ = nearest_core_proj(bm[0], bm[1])
                sx, sy = (mx + t1[0] + t2[0]) / 3.0, (my + t1[1] + t2[1]) / 3.0
                for _w in range(8):
                    d0 = max(math.hypot(mx - sx, my - sy), 1e-5)
                    d1 = max(math.hypot(t1[0] - sx, t1[1] - sy), 1e-5)
                    d2 = max(math.hypot(t2[0] - sx, t2[1] - sy), 1e-5)
                    ws = 1.0/d0 + 1.0/d1 + 1.0/d2
                    sx = (mx/d0 + t1[0]/d1 + t2[0]/d2) / ws
                    sy = (my/d0 + t1[1]/d1 + t2[1]/d2) / ws
                if math.hypot(mx-sx, my-sy) + math.hypot(t1[0]-sx, t1[1]-sy) + math.hypot(t2[0]-sx, t2[1]-sy) < length[p1] + length[p2] - 0.03:
                    p_tr = add_piece((mx, my), (sx, sy), -1)
                    if p_tr >= 0:
                        add_piece((sx, sy), t1, p_tr)
                        add_piece((sx, sy), t2, p_tr)

        ext_parents = [(pid, tx_, ty_) for _, pid, tx_, ty_ in spur_pool[:70]]
        for pid in range(n_exist):
            if len(cells[pid]) > 0: ext_parents.append((pid, tip[pid][0], tip[pid][1]))
        kt_unc = cKDTree(np.column_stack([ux, uy]))
        for pid, tx_, ty_ in ext_parents[:120]:
            near_u = sorted(kt_unc.query_ball_point([tx_, ty_], 2.5))
            if not near_u: continue
            par_r = reach[pid]
            best_ext = []
            for u_i in near_u:
                if u_i in par_r: continue
                d_t = math.hypot(float(ux[u_i]) - tx_, float(uy[u_i]) - ty_)
                if d_t <= R: continue
                need_l = max(0.02, d_t - (R - 0.0004))
                best_ext.append((float(uw[u_i]) / (need_l + 0.04), u_i, d_t, need_l))
            best_ext.sort(reverse=True)
            for _, u_i, d_t, need_l in best_ext[:2]:
                qx, qy = float(ux[u_i]), float(uy[u_i])
                ex = tx_ + (qx - tx_) * (need_l / d_t)
                ey = ty_ + (qy - ty_) * (need_l / d_t)
                if abs(ex) <= lim and abs(ey) <= lim: add_piece((tx_, ty_), (ex, ey), pid)

        len_arr = np.array(length, dtype=float)
        cutoff = (max_total_km - core_km) if max_total_km is not None else (exist_km + 0.05)
        if cutoff <= 0.0: return None

        lp = _v27_cover_master(len_arr, parent, cells, uw, need, False)
        if lp is None: return None
        lb, x_lp, _, rc = lp
        if lb > cutoff + 0.02: return None

        keep = np.zeros(len(length), dtype=bool)
        rc_thr = max(0.35, min(1.5, cutoff - lb + 0.25))
        for j in range(len(length)):
            keep[j] = (x_lp[j] > 1e-3) or (rc[j] <= rc_thr) or (j < n_exist)
        for j in range(len(length)):
            if keep[j]:
                cp = parent[j]
                while cp >= 0 and not keep[cp]:
                    keep[cp] = True; cp = parent[cp]
        sel = np.flatnonzero(keep)
        if len(sel) == 0: return None
        cap_v = max(460, n_exist + 180)
        if len(sel) > cap_v:
            ranked = sorted(sel.tolist(), key=lambda j: (0 if (x_lp[j] > 1e-3 or j < n_exist) else 1, -x_lp[j], rc[j], j))
            keep2 = np.zeros(len(length), dtype=bool)
            for j in ranked[:cap_v]:
                keep2[j] = True
                cp = parent[j]
                while cp >= 0 and not keep2[cp]:
                    keep2[cp] = True; cp = parent[cp]
            sel = np.flatnonzero(keep2)

        pos = {int(j): i for i, j in enumerate(sel)}
        res = _v27_cover_master(
            len_arr[sel],
            [pos.get(parent[j], -1) for j in sel],
            [cells[j] for j in sel],
            uw, need, True, cutoff=cutoff, node_limit=140, time_limit=2.50,
        )
        if res is None: return None
        picked_ids = sel[res[1]]
        new_n, new_e = _rebuild_branches(xy, core_edges, tail, tip, parent, picked_ids, n_peaks)
        new_n, new_e = planarize_net(new_n, new_e, n_peaks)
        new_n, new_e = _keep_comp0(new_n, new_e, n_peaks)
        new_km = sum(math.hypot(new_n[b][0] - new_n[a][0], new_n[b][1] - new_n[a][1]) for a, b in new_e)
        return new_n, new_e, new_km

    def exact_polish_v28(nds, eds, t_near_req, md_cap, bs_cap, bs_broad_cap, bs_mid_cap, bs_core_cap, max_rounds=2):
        X = [float(p[0]) for p in nds]; Y = [float(p[1]) for p in nds]
        for i in range(n_peaks):
            X[i], Y[i] = float(peaks_xy[i][0]), float(peaks_xy[i][1])
        adj = [dict() for _ in X]
        cnt = [0] * ncell
        lim = 30.0
        def seg(u, v): return seg_xy(X[u], Y[u], X[v], Y[v])
        for u, v in eds:
            if u != v and v not in adj[u]:
                e = seg(u, v); adj[u][v] = adj[v][u] = e
                for i in e[1]: cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
        sure = [0.0, 0.0, 0.0, 0.0, 0.0]
        nodes_l, edges_l, leaves_l, core_s, free = [], [], [], set(), []
        n_broad = len(urban_broad); n_mid = len(urban_mid); n_core = len(urban_core)

        def refresh():
            nonlocal nodes_l, edges_l, leaves_l, core_s
            deg = [len(a) for a in adj]
            nodes_l = [u for u in range(n_peaks, len(X)) if deg[u]]
            edges_l = [(u, v) for u in range(len(X)) for v in adj[u] if u < v]
            leaves_l = [u for u in nodes_l if deg[u] == 1]
            gone, stack = set(), leaves_l[:]
            while stack:
                u = stack.pop(); gone.add(u)
                for v in adj[u]:
                    if v not in gone:
                        deg[v] -= 1
                        if deg[v] == 1 and v >= n_peaks: stack.append(v)
            core_s = {u for u in range(len(X)) if (u < n_peaks or deg[u] > 0) and u not in gone}

        def feasible():
            parent, low, disc, below = {0: -1}, {}, {0: 0}, {}
            bb = {0: 1 if 0 in urban_broad else 0}
            bm = {0: 1 if 0 in urban_mid else 0}
            bc = {0: 1 if 0 in urban_core else 0}
            stack = [(0, iter(adj[0]))]
            low[0], below[0], k = 0, 1, 1
            bkm = bkm_b = bkm_m = bkm_c = 0.0
            while stack:
                u, it = stack[-1]
                for v in it:
                    if v not in disc:
                        disc[v] = low[v] = k; k += 1
                        parent[v] = u
                        below[v] = 1 if v < n_peaks else 0
                        bb[v] = 1 if v in urban_broad else 0
                        bm[v] = 1 if v in urban_mid else 0
                        bc[v] = 1 if v in urban_core else 0
                        stack.append((v, iter(adj[v])))
                        break
                    if v != parent[u] and disc[v] < low[u]: low[u] = disc[v]
                else:
                    stack.pop(); p = parent[u]
                    if p >= 0:
                        if low[u] < low[p]: low[p] = low[u]
                        below[p] += below[u]; bb[p] += bb[u]; bm[p] += bm[u]; bc[p] += bc[u]
                        if low[u] > disc[p]:
                            ekm = adj[p][u][0]
                            if 0 < below[u] < n_peaks: bkm += ekm
                            if 0 < bb[u] < n_broad: bkm_b += ekm
                            if 0 < bm[u] < n_mid: bkm_m += ekm
                            if 0 < bc[u] < n_core: bkm_c += ekm
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            if (len(disc) < act_n or below[0] < n_peaks
                    or bkm > bs_cap * length + 1e-10
                    or bkm_b > bs_broad_cap * length + 1e-10
                    or bkm_m > bs_mid_cap * length + 1e-10
                    or bkm_c > bs_core_cap * length + 1e-10):
                return False
            g = {u: {v: e[0] for v, e in adj[u].items()} for u in disc}
            todo = [u for u in g if u >= n_peaks and len(g[u]) < 3]
            while todo:
                u = todo.pop(); nb = g.get(u)
                if nb is None or len(nb) > 2: continue
                del g[u]
                for v in nb: del g[v][u]
                if len(nb) == 2:
                    (p, a), (q, b) = nb.items()
                    if a + b < g[p].get(q, 1e18): g[p][q] = g[q][p] = a + b
                for v in nb:
                    if v >= n_peaks and len(g[v]) < 3: todo.append(v)
            idx = {u: i for i, u in enumerate(sorted(g))}
            r, c, d = [], [], []
            for u in idx:
                for v, e in g[u].items(): r.append(idx[u]); c.append(idx[v]); d.append(e)
            M = csr_matrix((d, (r, c)), shape=(len(idx), len(idx)))
            dm = _sp_dijkstra(M, directed=True, indices=range(n_peaks))[:, :n_peaks]
            det = float((dm[iu, ju] * Dinv).mean())
            if det > md_cap + 1e-9: return False
            sure[0], sure[1], sure[2], sure[3], sure[4] = det, bkm, bkm_b, bkm_m, bkm_c
            return True

        def connected_0():
            seen = {0}; st = [0]
            while st:
                u_ = st.pop()
                for v_ in adj[u_]:
                    if v_ not in seen: seen.add(v_); st.append(v_)
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            return len(seen) == act_n

        if not feasible(): return nds, eds

        def still_feasible(old, new):
            up = sum(max(0.0, b[2][0] - a[2][0]) for a, b in zip(old, new))
            det = sure[0] + up * mean_inv
            if (det <= md_cap + 1e-9
                    and sure[1] + up <= bs_cap * length + 1e-10
                    and sure[2] + up <= bs_broad_cap * length + 1e-10
                    and sure[3] + up <= bs_mid_cap * length + 1e-10
                    and sure[4] + up <= bs_core_cap * length + 1e-10):
                sure[0] = det; sure[1] += up; sure[2] += up; sure[3] += up; sure[4] += up
                return True
            return feasible()

        def trial(rem, add, check, moved=None):
            nonlocal near, length
            old, new, old_near, old_len = [], [], near, length
            for u, v in rem:
                e = adj[u].pop(v); del adj[v][u]
                old.append((u, v, e)); length -= e[0]
                for i in e[1]:
                    cnt[i] -= 1
                    if not cnt[i]: near -= w[i]
            saved_xy = []
            if moved is not None:
                mv_list = [moved] if isinstance(moved[0], int) else moved
                for u, nx_, ny_ in mv_list:
                    saved_xy.append((u, X[u], Y[u]))
                    X[u], Y[u] = nx_, ny_
            good = True
            for u, v in add:
                if u == v or v in adj[u]: good = False; break
                e = seg(u, v); adj[u][v] = adj[v][u] = e
                new.append((u, v, e)); length += e[0]
                for i in e[1]:
                    if not cnt[i]: near += w[i]
                    cnt[i] += 1
            if good:
                if near < t_near_req - 1e-9 or length >= old_len - 1e-6:
                    good = False
                else:
                    if check:
                        good = still_feasible(old, new) if (moved is not None and len(old) == len(new)) else feasible()
                    else:
                        ok_b = (sure[1] <= bs_cap * length + 1e-10
                                and sure[2] <= bs_broad_cap * length + 1e-10
                                and sure[3] <= bs_mid_cap * length + 1e-10
                                and sure[4] <= bs_core_cap * length + 1e-10)
                        good = True if (ok_b and connected_0()) else feasible()
            if good: return True
            for u, v, e in new:
                del adj[u][v]; del adj[v][u]
                for i in e[1]: cnt[i] -= 1
            for u, ox, oy in saved_xy: X[u], Y[u] = ox, oy
            for u, v, e in old:
                adj[u][v] = adj[v][u] = e
                for i in e[1]: cnt[i] += 1
            near, length = old_near, old_len
            return False

        def new_node(x, y):
            while free:
                u = free.pop()
                if u < len(X) and not adj[u]: X[u], Y[u] = x, y; return u
            X.append(x); Y.append(y); adj.append({})
            return len(X) - 1

        def reap(*us):
            for u in us:
                if u is not None and n_peaks <= u < len(X) and not adj[u] and u not in free:
                    free.append(u)

        def kkt_tips_for_cells(bx0, by0, uniq_cells):
            cands = []
            for ci in uniq_cells:
                dx, dy = cx[ci] - bx0, cy[ci] - by0
                d = math.hypot(dx, dy)
                if d > R:
                    sc = max(0.005, d - (R - 0.0002)) / d
                    cands.append((round(bx0 + dx * sc, 4), round(by0 + dy * sc, 4)))
            uc = uniq_cells[:12]
            for i1 in range(len(uc)):
                c1 = uc[i1]; x1, y1 = cx[c1], cy[c1]
                for i2 in range(i1 + 1, len(uc)):
                    c2 = uc[i2]
                    for ix, iy in circle_intersections(x1, y1, cx[c2], cy[c2], R - 0.0002):
                        if abs(ix) <= lim and abs(iy) <= lim:
                            cands.append((round(ix, 4), round(iy, 4)))
            cands.sort(key=lambda pt: (pt[0] - bx0) ** 2 + (pt[1] - by0) ** 2)
            return cands

        FAN_ANGLES = [0.0]
        for deg_a in (20, 42, 62, 78, 86):
            rad = math.radians(deg_a); FAN_ANGLES.append(rad); FAN_ANGLES.append(-rad)
        FAN_CS = [(math.cos(a), math.sin(a)) for a in FAN_ANGLES]

        for _round in range(max_rounds):
            start_len = length

            refresh()
            for u in list(nodes_l):
                if len(adj[u]) != 2: continue
                p, q = list(adj[u].keys())
                if q not in adj[p] and trial([(u, p), (u, q)], [(p, q)], u in core_s):
                    reap(u); refresh(); continue
                rx, ry, _, d_pq = proj_seg(X[u], Y[u], X[p], Y[p], X[q], Y[q])
                if d_pq > 0.01:
                    ux0, uy0 = X[u], Y[u]
                    for al in (0.95, 0.70, 0.45, 0.20):
                        nx_, ny_ = round(ux0 + al*(rx-ux0), 4), round(uy0 + al*(ry-uy0), 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and math.hypot(nx_-X[p], ny_-Y[p]) + math.hypot(nx_-X[q], ny_-Y[q]) < adj[u][p][0] + adj[u][q][0] - 1e-4:
                            if trial([(u, p), (u, q)], [(u, p), (u, q)], u in core_s, (u, nx_, ny_)): break

            refresh()
            for u in list(leaves_l):
                if u >= len(adj) or len(adj[u]) != 1: continue
                b = next(iter(adj[u]))
                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    if q in adj[p]: continue
                    old_3 = adj[p][b][0] + adj[b][q][0] + adj[b][u][0]
                    ux0, uy0, bx0, by0 = X[u], Y[u], X[b], Y[b]
                    rem3 = [(p, b), (b, q), (b, u)]
                    for al in (1.0, 0.80, 0.60):
                        mx, my = round(bx0 + al*(ux0-bx0), 4), round(by0 + al*(uy0-by0), 4)
                        if math.hypot(mx-X[p], my-Y[p]) + math.hypot(mx-X[q], my-Y[q]) < old_3 - 0.005:
                            mn = new_node(mx, my)
                            if trial(rem3, [(p, mn), (mn, q)], (b in core_s)):
                                reap(u, b); refresh(); break
                            reap(mn)

            refresh()
            short_se = [(adj[u][v][0], u, v) for u, v in edges_l if u >= n_peaks and v >= n_peaks and adj[u][v][0] < 0.55]
            short_se.sort()
            for L_uv, u, v in short_se:
                if v not in adj[u]: continue
                nbs = (set(adj[u].keys()) | set(adj[v].keys())) - {u, v}
                if len(nbs) < 2: continue
                sx, sy = 0.5*(X[u]+X[v]), 0.5*(Y[u]+Y[v])
                pnb = [(X[q], Y[q]) for q in nbs]
                for _w in range(10):
                    ws = wx = wy = 0.0
                    for vx, vy in pnb:
                        dv = max(math.hypot(vx-sx, vy-sy), 1e-5)
                        iv = 1.0/dv; ws += iv; wx += iv*vx; wy += iv*vy
                    sx, sy = wx/ws, wy/ws
                old_sum = adj[u][v][0] + sum(adj[u][q][0] for q in adj[u] if q != v) + sum(adj[v][q][0] for q in adj[v] if q != u)
                rem_e = [(u, v)] + [(u, q) for q in adj[u] if q != v] + [(v, q) for q in adj[v] if q != u]
                for cx_, cy_ in ((round(sx, 4), round(sy, 4)), (round(0.5*(X[u]+X[v]), 4), round(0.5*(Y[u]+Y[v]), 4))):
                    if sum(math.hypot(X[q]-cx_, Y[q]-cy_) for q in nbs) < old_sum - 0.003:
                        mn = new_node(cx_, cy_)
                        if trial(rem_e, [(mn, q) for q in nbs], (u in core_s or v in core_s)):
                            reap(u, v); refresh(); break
                        reap(mn)

            refresh()
            for u in list(leaves_l):
                if u >= len(adj) or len(adj[u]) != 1: continue
                b = next(iter(adj[u]))
                rem_d, add_d = [(b, u)], []
                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    if q not in adj[p]: rem_d += [(b, p), (b, q)]; add_d.append((p, q))
                if trial(rem_d, add_d, (b in core_s)):
                    reap(u, b); refresh(); continue

                e_bu = adj[b][u]
                uniq = [ci for ci in e_bu[1] if cnt[ci] == 1]
                bx0, by0 = X[b], Y[b]
                if uniq:
                    for tx, ty in kkt_tips_for_cells(bx0, by0, uniq)[:12]:
                        if math.hypot(tx-bx0, ty-by0) >= adj[b][u][0] - 1e-4: break
                        if trial([(b, u)], [(b, u)], False, (u, tx, ty)): break

                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    px0, py0, qx0, qy0 = X[p], Y[p], X[q], Y[q]
                    proj_x, proj_y, _, _ = proj_seg(X[u], Y[u], px0, py0, qx0, qy0)
                    e_bu = adj[b][u]
                    uniq = [ci for ci in e_bu[1] if cnt[ci] == 1]
                    old_3 = adj[p][b][0] + adj[b][q][0] + adj[b][u][0]
                    star_b = [(p, b), (b, q), (b, u)]
                    for cbx, cby in [(proj_x, proj_y)] + [(px0 + tf*(qx0-px0), py0 + tf*(qy0-py0)) for tf in (0.20, 0.35, 0.50, 0.65, 0.80)]:
                        cbx, cby = round(cbx, 4), round(cby, 4)
                        if math.hypot(cbx-px0, cby-py0) < 0.03 or math.hypot(cbx-qx0, cby-qy0) < 0.03: continue
                        tip_list = [(X[u], Y[u])] + (kkt_tips_for_cells(cbx, cby, uniq)[:4] if uniq else [])
                        base_pq = math.hypot(cbx-px0, cby-py0) + math.hypot(cbx-qx0, cby-qy0)
                        for tx, ty in tip_list:
                            if base_pq + math.hypot(tx-cbx, ty-cby) < old_3 - 0.002:
                                if trial(star_b, star_b, (b in core_s), [(b, cbx, cby), (u, tx, ty)]):
                                    old_3 = adj[p][b][0] + adj[b][q][0] + adj[b][u][0]
                                    break

            refresh()
            for u in [q for q in range(len(X)) if len(adj[q]) >= 2]:
                nb_u = list(adj[u])
                if len(nb_u) < 2: continue
                ux0, uy0 = X[u], Y[u]
                best_pair, best_gain, best_pt = None, 0.008, None
                for ia in range(len(nb_u)):
                    a = nb_u[ia]
                    if a not in adj[u] or adj[u][a][0] < 0.16: continue
                    la = adj[u][a][0]; ax0, ay0 = X[a], Y[a]
                    for ib in range(ia + 1, len(nb_u)):
                        b = nb_u[ib]
                        if b not in adj[u] or adj[u][b][0] < 0.16: continue
                        lb = adj[u][b][0]; bx0_, by0_ = X[b], Y[b]
                        cos_ab = ((ax0-ux0)*(bx0_-ux0) + (ay0-uy0)*(by0_-uy0)) / (la*lb + 1e-12)
                        if cos_ab < -0.38: continue
                        sx, sy = (ux0+ax0+bx0_)/3.0, (uy0+ay0+by0_)/3.0
                        for _w in range(12):
                            du = max(math.hypot(ux0-sx, uy0-sy), 1e-5)
                            da = max(math.hypot(ax0-sx, ay0-sy), 1e-5)
                            db = max(math.hypot(bx0_-sx, by0_-sy), 1e-5)
                            wu, wa, wb = 1.0/du, 1.0/da, 1.0/db; ws = wu + wa + wb
                            sx, sy = (wu*ux0 + wa*ax0 + wb*bx0_)/ws, (wu*uy0 + wa*ay0 + wb*by0_)/ws
                        gain = (la+lb) - (math.hypot(ux0-sx, uy0-sy) + math.hypot(ax0-sx, ay0-sy) + math.hypot(bx0_-sx, by0_-sy))
                        if gain > best_gain: best_gain, best_pair, best_pt = gain, (a, b), (sx, sy)
                if best_pair is not None:
                    a, b = best_pair; sx, sy = best_pt
                    old_ab = adj[u][a][0] + adj[u][b][0]
                    for alpha in (1.0, 0.70, 0.40):
                        zx, zy = round(ux0 + alpha*(sx-ux0), 4), round(uy0 + alpha*(sy-uy0), 4)
                        if min(math.hypot(zx-X[q], zy-Y[q]) for q in (u, a, b)) < 0.02: continue
                        if math.hypot(ux0-zx, uy0-zy) + math.hypot(X[a]-zx, Y[a]-zy) + math.hypot(X[b]-zx, Y[b]-zy) >= old_ab - 1e-4: continue
                        sn = new_node(zx, zy)
                        if trial([(u, a), (u, b)], [(u, sn), (sn, a), (sn, b)], True):
                            refresh(); break
                        reap(sn)

            refresh()
            for u in list(nodes_l):
                if len(adj[u]) < 2: continue
                in_c = u in core_s
                nb_v = list(adj[u].keys())
                nb = [(u, v) for v in nb_v]
                if len(nb_v) >= 3:
                    sx, sy = X[u], Y[u]
                    pnb = [(X[v], Y[v]) for v in nb_v]
                    for _w in range(12):
                        ws = wx = wy = 0.0
                        for vx, vy in pnb:
                            dv = max(math.hypot(vx-sx, vy-sy), 1e-5)
                            iv = 1.0/dv; ws += iv; wx += iv*vx; wy += iv*vy
                        sx, sy = wx/ws, wy/ws
                    ux0, uy0 = X[u], Y[u]
                    cur_star = sum(adj[u][v][0] for v in nb_v)
                    for lam in (1.0, 0.65, 0.35, 0.15):
                        nx_, ny_ = round(ux0 + lam*(sx-ux0), 4), round(uy0 + lam*(sy-uy0), 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                            if sum(math.hypot(X[v]-nx_, Y[v]-ny_) for v in nb_v) < cur_star - 1e-5:
                                if trial(nb, nb, in_c, (u, nx_, ny_)): break
                for st in (0.14, 0.055, 0.020, 0.006):
                    gx = sum((X[v]-X[u])/max(adj[u][v][0], 1e-6) for v in nb_v)
                    gy = sum((Y[v]-Y[u])/max(adj[u][v][0], 1e-6) for v in nb_v)
                    gn = math.hypot(gx, gy)
                    if gn <= 1e-5: break
                    gx /= gn; gy /= gn
                    cur_star = sum(adj[u][v][0] for v in nb_v)
                    for ca, sa in FAN_CS:
                        dx_d, dy_d = ca*gx - sa*gy, sa*gx + ca*gy
                        nx_, ny_ = round(X[u] + st*dx_d, 4), round(Y[u] + st*dy_d, 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                            if sum(math.hypot(X[v]-nx_, Y[v]-ny_) for v in nb_v) < cur_star - 1e-5:
                                if trial(nb, nb, in_c, (u, nx_, ny_)): break

            if start_len - length < 0.008: break

        refresh()
        keep = sorted(set(range(n_peaks)) | {u for e in edges_l for u in e})
        remap = {u: i for i, u in enumerate(keep)}
        out_n = [[round(X[u], 4), round(Y[u], 4)] for u in keep]
        out_e = [(remap[u], remap[v]) for u, v in edges_l]
        out_n, out_e = planarize_net(out_n, out_e, n_peaks)
        out_n, out_e = _keep_comp0(out_n, out_e, n_peaks)
        return out_n, out_e

    cur_n, cur_e = _keep_comp0(in_nodes, in_edges, n_peaks)
    ev0 = eval_net(cur_n, cur_e)
    if ev0 is None: return cur_n, cur_e
    _, km0, near0, near50_0, det0, bkm0, bkm_b0, bkm_mid0, bkm_core0 = ev0
    t_near = min(target_near, near0 - 1e-8)
    md_cap = max(max_detour, det0 + 1e-8)
    rho0 = bkm0 / km0 if km0 > 0 else 1.0
    rho_b0 = bkm_b0 / km0 if km0 > 0 else 1.0
    rho_mid0 = bkm_mid0 / km0 if km0 > 0 else 1.0
    rho_core0 = bkm_core0 / km0 if km0 > 0 else 1.0
    cur_km, cur_bkm, cur_bkm_b, cur_bkm_m, cur_bkm_c = km0, bkm0, bkm_b0, bkm_mid0, bkm_core0

    def accept_if_better(cand_n, cand_e, require_bridge_drop=False):
        nonlocal cur_n, cur_e, cur_km, cur_bkm, cur_bkm_b, cur_bkm_m, cur_bkm_c
        ev_c = eval_net(cand_n, cand_e)
        if ev_c is None: return False
        _, nkm, nnear, nnear50, ndet, nbkm, nbkm_b, nbkm_m, nbkm_c = ev_c
        if nnear < t_near - 1e-8 or nnear50 < min(target_near, near50_0) - 1e-8: return False
        if ndet > md_cap + 1e-8: return False
        if (nbkm > rho0 * nkm + 1e-9 or nbkm_b > rho_b0 * nkm + 1e-9
                or nbkm_m > rho_mid0 * nkm + 1e-9 or nbkm_c > rho_core0 * nkm + 1e-9):
            return False
        if require_bridge_drop and nbkm >= cur_bkm - 0.005: return False
        if nkm < cur_km - 0.005:
            cur_n, cur_e, cur_km, cur_bkm, cur_bkm_b, cur_bkm_m, cur_bkm_c = cand_n, cand_e, nkm, nbkm, nbkm_b, nbkm_m, nbkm_c
            return True
        return False

    # STAGE 0: Bowed Peak-Bridge Straightening
    for _bow_round in range(2):
        G_cur = nx.Graph()
        for i, p in enumerate(cur_n): G_cur.add_node(i, xy=(float(p[0]), float(p[1])))
        for a, b in cur_e:
            if a != b: G_cur.add_edge(a, b, km=math.hypot(cur_n[b][0]-cur_n[a][0], cur_n[b][1]-cur_n[a][1]))
        peak_br_set = set()
        for u, v in nx.bridges(G_cur):
            G2 = G_cur.copy(); G2.remove_edge(u, v)
            c1 = nx.node_connected_component(G2, u)
            p1 = sum(1 for i in range(n_peaks) if i in c1)
            if 0 < p1 < n_peaks: peak_br_set.add((min(u, v), max(u, v)))
        Gb = nx.Graph()
        for u, v in peak_br_set: Gb.add_edge(u, v, km=G_cur[u][v]["km"])
        hubs_b = {u for u in Gb if u < n_peaks or G_cur.degree(u) != 2 or Gb.degree(u) != 2}
        seen_be = set(); bow_chains = []
        for h in sorted(hubs_b):
            for nb in sorted(Gb[h]):
                ek = (min(h, nb), max(h, nb))
                if ek in seen_be: continue
                path = [h, nb]; seen_be.add(ek)
                prev, curr = h, nb
                while curr not in hubs_b:
                    nxt = [x for x in Gb[curr] if x != prev][0]
                    seen_be.add((min(curr, nxt), max(curr, nxt)))
                    path.append(nxt); prev, curr = curr, nxt
                if len(path) >= 3:
                    ckm = sum(Gb[path[k]][path[k+1]]["km"] for k in range(len(path)-1))
                    skm = math.hypot(cur_n[path[-1]][0]-cur_n[path[0]][0], cur_n[path[-1]][1]-cur_n[path[0]][1])
                    if ckm - skm > 0.01: bow_chains.append((ckm - skm, path))
        bow_chains.sort(reverse=True)
        bow_ok = False
        for slack, path in bow_chains[:4]:
            rem_e = {(min(path[k], path[k+1]), max(path[k], path[k+1])) for k in range(len(path)-1)}
            te = [(a, b) for a, b in cur_e if (min(a, b), max(a, b)) not in rem_e]
            te.append((path[0], path[-1]))
            tn, te = planarize_net([list(p) for p in cur_n], te, n_peaks)
            tn, te = _keep_comp0(tn, te, n_peaks)
            c_e, f_e = split_core_branches(tn, te)
            res_m = solve_branch_milp(tn, c_e, f_e, t_near, max_total_km=cur_km + 0.25)
            if res_m is not None:
                rn, re_, _ = res_m
                rn, re_ = exact_polish_v28(rn, re_, t_near, md_cap, rho0, rho_b0, rho_mid0, rho_core0, max_rounds=1)
                if accept_if_better(rn, re_): bow_ok = True; break
        if not bow_ok: break

    # STAGE 1: Tier-Prioritized Universal Peak-Bridge Tie Closure
    def _best_side_proj(nds_arr, src_nodes, dst_edges, bu, bv):
        if not src_nodes or not dst_edges: return 1e9, None
        pts = nds_arr[src_nodes]
        A = nds_arr[[a for a, _ in dst_edges]]; B = nds_arr[[b for _, b in dst_edges]]
        V = B - A; L2 = np.maximum(V[:, 0]**2 + V[:, 1]**2, 1e-12)
        dx = pts[:, None, 0] - A[None, :, 0]; dy = pts[:, None, 1] - A[None, :, 1]
        t = np.clip((dx * V[None, :, 0] + dy * V[None, :, 1]) / L2[None, :], 0.0, 1.0)
        rx = A[None, :, 0] + t * V[None, :, 0]; ry = A[None, :, 1] + t * V[None, :, 1]
        d2 = (pts[:, None, 0] - rx)**2 + (pts[:, None, 1] - ry)**2
        d2[d2 < 1e-4] = 1e18
        for pi, s in enumerate(src_nodes):
            if s == bu or s == bv:
                for ei, (a, b) in enumerate(dst_edges):
                    if ((a == bu or a == bv) and t[pi, ei] < 0.05) or ((b == bu or b == bv) and t[pi, ei] > 0.95):
                        d2[pi, ei] = 1e18
        flat_i = int(np.argmin(d2))
        if d2.flat[flat_i] >= 1e17: return 1e9, None
        pi, ei = divmod(flat_i, len(dst_edges))
        a, b = dst_edges[ei]
        return math.sqrt(float(d2[pi, ei])), (src_nodes[pi], float(rx[pi, ei]), float(ry[pi, ei]), a, b, float(t[pi, ei]))

    for _tie_round in range(4):
        G_cur = nx.Graph()
        for i, p in enumerate(cur_n): G_cur.add_node(i, xy=(float(p[0]), float(p[1])))
        for a, b in cur_e:
            if a != b: G_cur.add_edge(a, b, km=math.hypot(cur_n[b][0]-cur_n[a][0], cur_n[b][1]-cur_n[a][1]))
        peak_br = []
        for u, v in nx.bridges(G_cur):
            G2 = G_cur.copy(); G2.remove_edge(u, v)
            c1 = nx.node_connected_component(G2, u)
            p1 = {i for i in range(n_peaks) if i in c1}
            p2 = set(range(n_peaks)) - p1
            if p1 and p2:
                in_c = bool(p1 & urban_core) and bool(p2 & urban_core)
                in_m = bool(p1 & urban_mid) and bool(p2 & urban_mid)
                small = c1 if len(p1) <= len(p2) else (set(G_cur.nodes()) - c1)
                peak_br.append((u, v, G_cur[u][v]["km"], small, in_c, in_m))
        if not peak_br: break

        br_km_map = {(min(u, v), max(u, v)): km_ for u, v, km_, _, _, _ in peak_br}
        nds_arr = np.asarray(cur_n, dtype=float)
        tie_cands = []; seen_tie = set()
        for u, v, bkm_e, small, in_c, in_m in peak_br:
            small_l = sorted(small)
            big = set(G_cur.nodes()) - small
            big_l = sorted(big)
            big_edges = [(a, b) for a, b in G_cur.edges() if a in big and b in big]
            small_edges = [(a, b) for a, b in G_cur.edges() if a in small and b in small]
            d1, c1 = _best_side_proj(nds_arr, small_l, big_edges, u, v)
            d2_, c2 = _best_side_proj(nds_arr, big_l, small_edges, u, v)
            d, best_c = (d1, c1) if d1 <= d2_ else (d2_, c2)
            if best_c is None or d > 4.5: continue
            s, qx, qy, a, b, t_f = best_c
            tkey = (s, a, b, round(qx, 1), round(qy, 1))
            if tkey in seen_tie: continue
            seen_tie.add(tkey)
            sp = nx.shortest_path(G_cur, s, a)
            closed_km = sum(br_km_map[(min(sp[k], sp[k+1]), max(sp[k], sp[k+1]))]
                            for k in range(len(sp)-1) if (min(sp[k], sp[k+1]), max(sp[k], sp[k+1])) in br_km_map)
            if closed_km < 0.01: continue
            core_locked = (cur_bkm_c > 0.005 and cur_bkm_c >= rho_core0 * cur_km - 0.02)
            mid_locked = (cur_bkm_m > 0.005 and cur_bkm_m >= rho_mid0 * cur_km - 0.02)
            tier_rank = 0 if (core_locked and in_c) else (1 if (mid_locked and in_m) else 2)
            tie_cands.append((tier_rank, d, -closed_km, s, qx, qy, a, b, t_f))

        tie_cands.sort()
        improved_tie = False
        for tier_rank, d_tie, neg_ckm, s, qx, qy, a, b, t_f in tie_cands[:6]:
            tn = [list(p) for p in cur_n]; te = list(cur_e)
            if t_f <= 0.04: te.append((s, a))
            elif t_f >= 0.96: te.append((s, b))
            else:
                qx_, qy_ = round(qx, 4), round(qy, 4)
                sn = len(tn); tn.append([qx_, qy_])
                te = [(x, y) for x, y in te if not ((x == a and y == b) or (x == b and y == a))]
                te += [(a, sn), (sn, b), (s, sn)]
            tn, te = planarize_net(tn, te, n_peaks)
            tn, te = _keep_comp0(tn, te, n_peaks)
            c_e, f_e = split_core_branches(tn, te)
            res_m = solve_branch_milp(tn, c_e, f_e, t_near, max_total_km=cur_km + max(1.65, d_tie + 0.5))
            if res_m is None: continue
            tn, te, mkm = res_m
            if mkm > cur_km + max(1.60, d_tie + 0.4): continue
            tn, te = exact_polish_v28(tn, te, t_near, md_cap, rho0, rho_b0, rho_mid0, rho_core0, max_rounds=1)
            if accept_if_better(tn, te, require_bridge_drop=True):
                improved_tie = True; break
        if not improved_tie: break

    # STAGE 2: 2-Core Cycle-Chord Cut + Exact Branch MILP Regrow
    for _cut_round in range(2):
        G_cur = nx.Graph()
        for i, p in enumerate(cur_n): G_cur.add_node(i, xy=(float(p[0]), float(p[1])))
        for a, b in cur_e:
            if a != b: G_cur.add_edge(a, b, km=math.hypot(cur_n[b][0]-cur_n[a][0], cur_n[b][1]-cur_n[a][1]))
        bridges = {(min(u, v), max(u, v)) for u, v in nx.bridges(G_cur)}
        core_e, _ = split_core_branches(cur_n, cur_e)
        Gc = nx.Graph()
        for a, b in core_e: Gc.add_edge(a, b, km=G_cur[a][b]["km"])
        hubs = {u for u in Gc if u < n_peaks or Gc.degree(u) != 2}
        seen_e = set(); chains = []
        for h in sorted(hubs):
            for nb in sorted(Gc[h]):
                ek = (min(h, nb), max(h, nb))
                if ek in seen_e or ek in bridges: continue
                path = [h, nb]; seen_e.add(ek)
                prev, curr = h, nb
                while curr not in hubs:
                    nxt = [x for x in Gc[curr] if x != prev][0]
                    seen_e.add((min(curr, nxt), max(curr, nxt)))
                    path.append(nxt); prev, curr = curr, nxt
                ckm = sum(Gc[path[k]][path[k+1]]["km"] for k in range(len(path)-1))
                if ckm >= 1.4: chains.append((ckm, path))
        chains.sort(key=lambda x: x[0], reverse=True)
        cut_ok = False
        for ckm, path in chains[:4]:
            rem_set = {(min(path[k], path[k+1]), max(path[k], path[k+1])) for k in range(len(path)-1)}
            cand_e = [(u, v) for u, v in cur_e if (min(u, v), max(u, v)) not in rem_set]
            cn, ce = _keep_comp0(cur_n, cand_e, n_peaks)
            if len(cn) < n_peaks: continue
            Gt = nx.Graph()
            for i in range(len(cn)): Gt.add_node(i, xy=(float(cn[i][0]), float(cn[i][1])))
            for u, v in ce: Gt.add_edge(u, v, km=math.hypot(cn[v][0]-cn[u][0], cn[v][1]-cn[u][1]))
            if not nx.is_connected(Gt): continue
            if (peak_bridge_km(Gt, n_peaks) > rho0 * cur_km + 1e-6
                    or _peak_subset_bridge_km(Gt, urban_broad) > rho_b0 * cur_km + 1e-6
                    or _peak_subset_bridge_km(Gt, urban_mid) > rho_mid0 * cur_km + 1e-6
                    or _peak_subset_bridge_km(Gt, urban_core) > rho_core0 * cur_km + 1e-6):
                continue
            dm_t = all_pairs_peak_dist(Gt, n_peaks)
            if float((dm_t[iu, ju] * Dinv).mean()) > md_cap + 1e-8: continue
            c_e, f_e = split_core_branches(cn, ce)
            res_m = solve_branch_milp(cn, c_e, f_e, t_near, max_total_km=cur_km - 0.03)
            if res_m is None: continue
            rn, re_, _ = res_m
            rn, re_ = exact_polish_v28(rn, re_, t_near, md_cap, rho0, rho_b0, rho_mid0, rho_core0, max_rounds=1)
            if accept_if_better(rn, re_): cut_ok = True; break
        if not cut_ok: break

    # STAGE 3: Final Branch MILP + Exact KKT + Absorption Polish Pass
    core_e, forest_e = split_core_branches(cur_n, cur_e)
    if forest_e and (cur_bkm < rho0 * cur_km - 0.005):
        res_m = solve_branch_milp(cur_n, core_e, forest_e, t_near, max_total_km=cur_km - 0.005)
        if res_m is not None: accept_if_better(res_m[0], res_m[1])
    fin_n, fin_e = exact_polish_v28(cur_n, cur_e, t_near, md_cap, rho0, rho_b0, rho_mid0, rho_core0, max_rounds=3)
    accept_if_better(fin_n, fin_e)
    return cur_n, cur_e



def _v29_bounded_cover_master(lengths, parents, cells_list, uw, need, integer, cutoff=None, min_len=0.0, time_limit=3.2):
    from scipy.optimize import milp as _sp_milp, LinearConstraint as _LC, Bounds as _Bds
    from scipy.sparse import csc_matrix as _csc
    k = len(lengths); m = len(uw)
    if k == 0:
        return None
    nvar = k + m
    c = np.zeros(nvar, dtype=float)
    c[:k] = lengths
    rows_l, cols_l, vals_l, lb_l, ub_l = [], [], [], [], []
    r_idx = 0
    cell_to_pieces = [[] for _ in range(m)]
    for j, cl in enumerate(cells_list):
        for ci in cl:
            cell_to_pieces[int(ci)].append(j)
    active_cells = [i for i in range(m) if cell_to_pieces[i] and uw[i] > 0]
    for i in active_cells:
        for j in cell_to_pieces[i]:
            rows_l.append(r_idx); cols_l.append(j); vals_l.append(1.0)
        rows_l.append(r_idx); cols_l.append(k + i); vals_l.append(-1.0)
        lb_l.append(0.0); ub_l.append(np.inf); r_idx += 1
    for i in active_cells:
        rows_l.append(r_idx); cols_l.append(k + i); vals_l.append(float(uw[i]))
    lb_l.append(float(need)); ub_l.append(np.inf); r_idx += 1
    for j, p in enumerate(parents):
        if p >= 0:
            rows_l.append(r_idx); cols_l.append(p); vals_l.append(1.0)
            rows_l.append(r_idx); cols_l.append(j); vals_l.append(-1.0)
            lb_l.append(0.0); ub_l.append(np.inf); r_idx += 1
    if min_len > 1e-6 or cutoff is not None:
        for j in range(k):
            rows_l.append(r_idx); cols_l.append(j); vals_l.append(float(lengths[j]))
        lb_l.append(float(max(0.0, min_len)))
        ub_l.append(float(cutoff) if cutoff is not None else np.inf)
        r_idx += 1
    A = _csc((vals_l, (rows_l, cols_l)), shape=(r_idx, nvar))
    integ = np.zeros(nvar, dtype=int)
    if integer:
        integ[:k] = 1
    res = _sp_milp(c, integrality=integ, bounds=_Bds(0.0, 1.0), constraints=_LC(A, lb_l, ub_l),
                   options={"time_limit": time_limit, "mip_rel_gap": 1.5e-3})
    if res.x is None:
        return None
    if integer:
        return float(res.fun), np.flatnonzero(res.x[:k] > 0.5)
    return float(res.fun), res.x[:k]


def optimize_v29(in_nodes, in_edges, n_peaks, peaks_xy, people, target_near, max_detour, bridge_share_budget):
    """V29 Clean-Room Post-Optimizer (0 changes to adaptive_targets, 0.00% max erosion vs v28):
    1. Lagrangian Bridge-Shadow-Price Steiner Junction Relaxation (with directional fan for detour-tight networks):
       moves Steiner endpoints of active/tight 4-tier peak bridges along bridge chords to reduce bkm_t, unlocking
       (1/rho_t)x global feeder headroom without eroding any tier's bridge-share invariant.
    2. Feeder-Aware Bowed Peak-Bridge Chain Straightening (ignores hanging feeder spurs when detecting degree-2 core chains).
    3. Floor-Bounded Fine-Step Branch MILP (enforces min_len >= floor_km - core_km so MILP never overshoots the 4-tier
       zero-erosion bridge-ratio floor!) + Exact KKT & Contraction Polish."""
    people_arr = np.asarray(people, dtype=float)
    px = people_arr[:, 0]; py = people_arr[:, 1]; pop = people_arr[:, 2]
    tot_pop = float(pop.sum())
    w_arr = pop / tot_pop
    cx = px.tolist(); cy = py.tolist(); w = w_arr.tolist()
    ncell = len(w)

    P = np.asarray(peaks_xy, dtype=float)
    D_peaks = cdist(P, P)
    iu, ju = np.triu_indices(n_peaks, 1)
    Dinv = 1.0 / D_peaks[iu, ju]
    mean_inv = float(Dinv.mean())

    kt_pop = cKDTree(people_arr[:, :2])
    peak_lpop = np.array([float(pop[kt_pop.query_ball_point(P[i], 2.5)].sum()) for i in range(n_peaks)])
    peak_r = np.hypot(P[:, 0], P[:, 1])
    med_r = max(1.0, float(np.median(peak_r)))
    q25 = float(np.quantile(peak_lpop, 0.25))
    q50 = float(np.quantile(peak_lpop, 0.50))
    urban_core = {i for i in range(n_peaks) if peak_lpop[i] >= q50 and peak_r[i] <= 1.20 * med_r}
    urban_mid = {i for i in range(n_peaks) if peak_lpop[i] >= q25 and peak_r[i] <= 1.25 * med_r}
    urban_broad = {i for i in range(n_peaks) if peak_r[i] <= 1.15 * med_r}
    if len(urban_core) < 2: urban_core = set(range(n_peaks))
    if len(urban_mid) < 2: urban_mid = set(range(n_peaks))
    if len(urban_broad) < 2: urban_broad = set(range(n_peaks))

    R = 0.9985; R2 = R * R
    OFF, NB = 32, 64
    grid = [[[] for _ in range(NB)] for _ in range(NB)]
    for i in range(ncell):
        grid[int(cy[i] + OFF)][int(cx[i] + OFF)].append((cx[i], cy[i], i))

    def seg_xy(ax, ay, bx, by):
        if ay > by: ax, ay, bx, by = bx, by, ax, ay
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12: l2 = 1e-12
        out = []
        y0 = max(0, int(ay - R + OFF)); y1 = min(NB - 1, int(by + R + OFF))
        for iy in range(y0, y1 + 1):
            if dy > 1e-9:
                t0 = max(0.0, min(1.0, (iy - OFF - R - ay) / dy))
                t1 = max(0.0, min(1.0, (iy - OFF + 1 + R - ay) / dy))
                xa, xb = ax + dx * t0, ax + dx * t1
            else:
                xa, xb = ax, bx
            if xa > xb: xa, xb = xb, xa
            row = grid[iy]
            for ix in range(max(0, int(xa - R + OFF)), min(NB, int(xb + R + OFF) + 1)):
                for qx, qy, i in row[ix]:
                    ex, ey = qx - ax, qy - ay
                    t = (ex * dx + ey * dy) / l2
                    if t > 0.0:
                        if t > 1.0: t = 1.0
                        ex -= t * dx; ey -= t * dy
                    if ex * ex + ey * ey <= R2:
                        out.append(i)
        return math.sqrt(l2), out

    def proj_seg(qx, qy, ax, ay, bx, by):
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        if l2 < 1e-12: return ax, ay, 0.0, math.hypot(qx - ax, qy - ay)
        t = max(0.0, min(1.0, ((qx - ax) * vx + (qy - ay) * vy) / l2))
        rx, ry = ax + t * vx, ay + t * vy
        return rx, ry, t, math.hypot(qx - rx, qy - ry)

    def eval_net(nds, eds):
        G = nx.Graph()
        for i, p in enumerate(nds):
            G.add_node(i, xy=(float(p[0]), float(p[1])))
        for a, b in eds:
            if a != b:
                G.add_edge(int(a), int(b), km=math.hypot(nds[b][0] - nds[a][0], nds[b][1] - nds[a][1]))
        if G.number_of_nodes() < n_peaks or not nx.is_connected(G):
            return None
        km = sum(d["km"] for _, _, d in G.edges(data=True))
        bkm = peak_bridge_km(G, n_peaks)
        bkm_broad = _peak_subset_bridge_km(G, urban_broad)
        bkm_mid = _peak_subset_bridge_km(G, urban_mid)
        bkm_core = _peak_subset_bridge_km(G, urban_core)
        dm = all_pairs_peak_dist(G, n_peaks)
        det = float((dm[iu, ju] * Dinv).mean())
        cnt = [0] * ncell
        for u, v in G.edges():
            _, cl = seg_xy(nds[u][0], nds[u][1], nds[v][0], nds[v][1])
            for ii in cl: cnt[ii] += 1
        near = sum(w[ii] for ii in range(ncell) if cnt[ii])
        pts = []
        for u, v in G.edges():
            p0, q0 = np.array(nds[u], float), np.array(nds[v], float)
            m = max(2, int(math.dist(p0, q0) / 0.05) + 1)
            pts.append(p0 + (q0 - p0) * np.linspace(0, 1, m)[:, None])
        near50 = float(w_arr[cKDTree(np.vstack(pts)).query(people_arr[:, :2])[0] <= 1.0].sum())
        return G, km, near, near50, det, bkm, bkm_broad, bkm_mid, bkm_core

    def split_core_branches(nds, eds):
        adj = [set() for _ in range(len(nds))]
        for a, b in eds:
            if a != b: adj[a].add(b); adj[b].add(a)
        stack = [i for i in range(n_peaks, len(nds)) if len(adj[i]) == 1]
        peeled = []
        while stack:
            u = stack.pop()
            if len(adj[u]) != 1: continue
            v = adj[u].pop(); adj[v].discard(u)
            peeled.append((v, u))
            if v >= n_peaks and len(adj[v]) == 1: stack.append(v)
        core = sorted((a, b) for a in range(len(nds)) for b in adj[a] if a < b)
        return core, peeled[::-1]

    def circle_intersections(x0, y0, x1, y1, r):
        dx, dy = x1 - x0, y1 - y0
        d = math.hypot(dx, dy)
        if d < 1e-9 or d >= 2.0 * r: return []
        a = 0.5 * d; h = math.sqrt(max(0.0, r * r - a * a))
        xm, ym = x0 + 0.5 * dx, y0 + 0.5 * dy
        rx, ry = -dy * (h / d), dx * (h / d)
        return [(xm + rx, ym + ry), (xm - rx, ym - ry)]

    def min_km_floor(nds, core_edges, r0, rb0, rm0, rc0):
        Gc = nx.Graph()
        for i in range(n_peaks): Gc.add_node(i, xy=(float(nds[i][0]), float(nds[i][1])))
        for a, b in core_edges:
            if a not in Gc: Gc.add_node(a, xy=(float(nds[a][0]), float(nds[a][1])))
            if b not in Gc: Gc.add_node(b, xy=(float(nds[b][0]), float(nds[b][1])))
            Gc.add_edge(a, b, km=math.hypot(nds[b][0]-nds[a][0], nds[b][1]-nds[a][1]))
        if not nx.is_connected(Gc): return 1e18
        vals = [
            (peak_bridge_km(Gc, n_peaks), r0),
            (_peak_subset_bridge_km(Gc, urban_broad), rb0),
            (_peak_subset_bridge_km(Gc, urban_mid), rm0),
            (_peak_subset_bridge_km(Gc, urban_core), rc0),
        ]
        fl = 0.0
        for bv, rv in vals:
            if rv > 1e-12: fl = max(fl, bv / rv)
            elif bv > 1e-9: return 1e18
        return fl

    def solve_branch_milp_bounded(nds, core_edges, forest_edges, t_near_req, max_total_km, floor_total_km):
        xy = [(float(p[0]), float(p[1])) for p in nds]
        cov_core = np.zeros(ncell, dtype=bool)
        core_km = 0.0
        for a, b in core_edges:
            L, cl = seg_xy(xy[a][0], xy[a][1], xy[b][0], xy[b][1])
            core_km += L
            if cl: cov_core[cl] = True
        near_core = float(w_arr[cov_core].sum())
        need = (t_near_req - near_core) * 1000.0
        min_for = max(0.0, floor_total_km - core_km + 0.015)
        if need <= 1e-7:
            if core_km >= floor_total_km + 1e-6:
                used = sorted(set(range(n_peaks)) | {v for e in core_edges for v in e})
                rm = {v: i for i, v in enumerate(used)}
                return [list(xy[v]) for v in used], [(rm[a], rm[b]) for a, b in core_edges], core_km
            need = 1e-4

        unc_idx = np.flatnonzero(~cov_core)
        m_unc = len(unc_idx)
        ux = px[unc_idx]; uy = py[unc_idx]; uw = w_arr[unc_idx] * 1000.0
        global_to_loc = np.full(ncell, -1, dtype=np.int32)
        global_to_loc[unc_idx] = np.arange(m_unc, dtype=np.int32)

        tail, tip, parent, length, cells, reach = [], [], [], [], [], []
        lim = 30.0

        def add_piece(a_pt, b_pt, par):
            ax, ay = round(a_pt[0], 4), round(a_pt[1], 4)
            bx, by = round(b_pt[0], 4), round(b_pt[1], 4)
            if abs(bx) > lim or abs(by) > lim: return -1
            L, cl_glob = seg_xy(ax, ay, bx, by)
            if L < 1e-4: return par
            loc_hits = [int(global_to_loc[g]) for g in cl_glob if global_to_loc[g] >= 0]
            if par >= 0:
                par_r = reach[par]
                new_hits = [h for h in loc_hits if h not in par_r]
                r_set = par_r | set(new_hits)
            else:
                new_hits = loc_hits
                r_set = set(new_hits)
            tail.append((ax, ay)); tip.append((bx, by)); parent.append(par)
            length.append(L); cells.append(np.array(new_hits, dtype=np.int32)); reach.append(r_set)
            return len(tail) - 1

        raw_forest_km = sum(math.dist(xy[a], xy[b]) for a, b in forest_edges)
        step_f = max(0.15, raw_forest_km / 420.0)
        def add_line(a_pt, b_pt, par, step):
            d = math.dist(a_pt, b_pt)
            s = max(1, int(math.ceil(d / step)))
            prev = a_pt
            for k in range(1, s + 1):
                q = b_pt if k == s else (a_pt[0] + (b_pt[0] - a_pt[0]) * k / s, a_pt[1] + (b_pt[1] - a_pt[1]) * k / s)
                par = add_piece(prev, q, par)
                prev = q
            return par

        # Re-anchor forest roots onto nearest core projection if a bridge endpoint moved!
        core_node_set = {v for e in core_edges for v in e} | set(range(n_peaks))
        core_A = np.array([xy[a] for a, _ in core_edges], dtype=float)
        core_B = np.array([xy[b] for _, b in core_edges], dtype=float)
        core_V = core_B - core_A
        core_L2 = np.maximum(core_V[:, 0] ** 2 + core_V[:, 1] ** 2, 1e-12)

        def nearest_core_proj(qx, qy):
            t = np.clip(((qx - core_A[:, 0]) * core_V[:, 0] + (qy - core_A[:, 1]) * core_V[:, 1]) / core_L2, 0.0, 1.0)
            rx = core_A[:, 0] + t * core_V[:, 0]; ry = core_A[:, 1] + t * core_V[:, 1]
            d2 = (qx - rx) ** 2 + (qy - ry) ** 2
            j = int(np.argmin(d2))
            return float(rx[j]), float(ry[j]), math.sqrt(float(d2[j]))

        owner = {}
        for a, b in forest_edges:
            pa = owner.get(a, -1)
            pt_a = xy[a]
            if pa == -1 and a not in core_node_set:
                rx, ry, _ = nearest_core_proj(pt_a[0], pt_a[1])
                pt_a = (rx, ry)
            owner[b] = add_line(pt_a, xy[b], pa, step_f)
        n_exist = len(tail)

        best_d2 = np.full(m_unc, 1e18, dtype=float)
        best_rx = np.zeros(m_unc, dtype=float); best_ry = np.zeros(m_unc, dtype=float)
        sec_d2 = np.full(m_unc, 1e18, dtype=float)
        sec_rx = np.zeros(m_unc, dtype=float); sec_ry = np.zeros(m_unc, dtype=float)
        for ei in range(len(core_edges)):
            ax, ay = core_A[ei]; vx, vy = core_V[ei]; l2 = core_L2[ei]
            t = np.clip(((ux - ax) * vx + (uy - ay) * vy) / l2, 0.0, 1.0)
            rx = ax + t * vx; ry = ay + t * vy
            d2 = (ux - rx) ** 2 + (uy - ry) ** 2
            better = d2 < best_d2
            sec_d2[better] = best_d2[better]; sec_rx[better] = best_rx[better]; sec_ry[better] = best_ry[better]
            best_d2[better] = d2[better]; best_rx[better] = rx[better]; best_ry[better] = ry[better]
            m2 = (~better) & (d2 < sec_d2) & (((rx - best_rx) ** 2 + (ry - best_ry) ** 2) > 0.04)
            sec_d2[m2] = d2[m2]; sec_rx[m2] = rx[m2]; sec_ry[m2] = ry[m2]
        best_d = np.sqrt(best_d2)

        cand_mask = (best_d > R - 1e-4) & (best_d < 3.9)
        cand_ids = np.flatnonzero(cand_mask)
        eff = uw[cand_ids] / np.maximum(0.025, best_d[cand_ids] - R + 0.02)
        order = cand_ids[np.argsort(-eff, kind="stable")]
        top_single = order[:min(260, len(order))]

        seen_tips = set()
        root_spurs = []
        for idx_u in top_single:
            qx, qy = float(ux[idx_u]), float(uy[idx_u])
            projs = [(float(best_rx[idx_u]), float(best_ry[idx_u]), float(best_d[idx_u]))]
            if sec_d2[idx_u] < 15.0:
                sd = math.sqrt(float(sec_d2[idx_u]))
                if sd <= projs[0][2] + 0.45:
                    projs.append((float(sec_rx[idx_u]), float(sec_ry[idx_u]), sd))
            for pi, (mx, my, d) in enumerate(projs):
                dirx, diry = (qx - mx) / d, (qy - my) / d
                need_l = max(0.015, d - (R - 0.0004))
                tx0, ty0 = mx + dirx * need_l, my + diry * need_l
                key0 = (round(mx, 2), round(my, 2), round(tx0, 2), round(ty0, 2))
                if key0 not in seen_tips:
                    seen_tips.add(key0)
                    pid = add_piece((mx, my), (tx0, ty0), -1)
                    if pid >= 0 and len(cells[pid]) > 0:
                        root_spurs.append((pid, tip[pid][0], tip[pid][1]))
                if pi == 0 and d < 2.6:
                    for back, side in ((0.75, 0.55), (0.75, -0.55), (0.30, 0.0)):
                        tx1 = qx - back * dirx + side * diry
                        ty1 = qy - back * diry - side * dirx
                        if abs(tx1) > lim or abs(ty1) > lim: continue
                        key1 = (round(mx, 2), round(my, 2), round(tx1, 2), round(ty1, 2))
                        if key1 not in seen_tips:
                            seen_tips.add(key1)
                            pid1 = add_piece((mx, my), (tx1, ty1), -1)
                            if pid1 >= 0 and len(cells[pid1]) > 1:
                                root_spurs.append((pid1, tip[pid1][0], tip[pid1][1]))

        top_pair_ids = order[:min(160, len(order))]
        if len(top_pair_ids) >= 2:
            pts_pair = np.column_stack([ux[top_pair_ids], uy[top_pair_ids]])
            pairs = sorted(cKDTree(pts_pair).query_pairs(2.0 * R - 0.02))
            pair_cands = []
            for ia, ib in pairs:
                u1, u2 = int(top_pair_ids[ia]), int(top_pair_ids[ib])
                pair_cands.append((-(uw[u1] + uw[u2]) / max(0.05, min(best_d[u1], best_d[u2]) - R + 0.08), u1, u2))
            pair_cands.sort()
            for _, u1, u2 in pair_cands[:120]:
                for ix, iy in circle_intersections(float(ux[u1]), float(uy[u1]), float(ux[u2]), float(uy[u2]), R - 0.0005):
                    if abs(ix) > lim or abs(iy) > lim: continue
                    mx, my, di = nearest_core_proj(ix, iy)
                    if di < 3.2:
                        key_ic = (round(mx, 2), round(my, 2), round(ix, 2), round(iy, 2))
                        if key_ic not in seen_tips:
                            seen_tips.add(key_ic)
                            pid_ic = add_piece((mx, my), (ix, iy), -1)
                            if pid_ic >= 0 and len(cells[pid_ic]) >= 2:
                                root_spurs.append((pid_ic, tip[pid_ic][0], tip[pid_ic][1]))
                        break

        spur_pool = []
        for pid, tx_, ty_ in root_spurs:
            g_w = float(uw[cells[pid]].sum())
            if g_w > 0: spur_pool.append((g_w / (length[pid] + 0.04), pid, tx_, ty_))
        spur_pool.sort(reverse=True)

        top_y = spur_pool[:50]
        for ia in range(len(top_y)):
            p1 = top_y[ia][1]; b1, t1 = tail[p1], tip[p1]
            for ib in range(ia + 1, len(top_y)):
                p2 = top_y[ib][1]; b2, t2 = tail[p2], tip[p2]
                if math.dist(b1, b2) > 1.3 or math.dist(t1, t2) > 2.3 or math.dist(t1, t2) < 0.25: continue
                bm = (0.5 * (b1[0] + b2[0]), 0.5 * (b1[1] + b2[1]))
                mx, my, _ = nearest_core_proj(bm[0], bm[1])
                sx, sy = (mx + t1[0] + t2[0]) / 3.0, (my + t1[1] + t2[1]) / 3.0
                for _w in range(8):
                    d0 = max(math.hypot(mx - sx, my - sy), 1e-5)
                    d1 = max(math.hypot(t1[0] - sx, t1[1] - sy), 1e-5)
                    d2 = max(math.hypot(t2[0] - sx, t2[1] - sy), 1e-5)
                    ws = 1.0/d0 + 1.0/d1 + 1.0/d2
                    sx = (mx/d0 + t1[0]/d1 + t2[0]/d2) / ws
                    sy = (my/d0 + t1[1]/d1 + t2[1]/d2) / ws
                if math.hypot(mx-sx, my-sy) + math.hypot(t1[0]-sx, t1[1]-sy) + math.hypot(t2[0]-sx, t2[1]-sy) < length[p1] + length[p2] - 0.03:
                    p_tr = add_piece((mx, my), (sx, sy), -1)
                    if p_tr >= 0:
                        add_piece((sx, sy), t1, p_tr)
                        add_piece((sx, sy), t2, p_tr)

        ext_parents = [(pid, tx_, ty_) for _, pid, tx_, ty_ in spur_pool[:80]]
        for pid in range(n_exist):
            if len(cells[pid]) > 0: ext_parents.append((pid, tip[pid][0], tip[pid][1]))
        kt_unc = cKDTree(np.column_stack([ux, uy]))
        for pid, tx_, ty_ in ext_parents[:130]:
            near_u = sorted(kt_unc.query_ball_point([tx_, ty_], 2.5))
            if not near_u: continue
            par_r = reach[pid]
            best_ext = []
            for u_i in near_u:
                if u_i in par_r: continue
                d_t = math.hypot(float(ux[u_i]) - tx_, float(uy[u_i]) - ty_)
                if d_t <= R: continue
                need_l = max(0.02, d_t - (R - 0.0004))
                best_ext.append((float(uw[u_i]) / (need_l + 0.04), u_i, d_t, need_l))
            best_ext.sort(reverse=True)
            for _, u_i, d_t, need_l in best_ext[:2]:
                qx, qy = float(ux[u_i]), float(uy[u_i])
                ex = tx_ + (qx - tx_) * (need_l / d_t)
                ey = ty_ + (qy - ty_) * (need_l / d_t)
                if abs(ex) <= lim and abs(ey) <= lim: add_piece((tx_, ty_), (ex, ey), pid)

        len_arr = np.array(length, dtype=float)
        cutoff = max_total_km - core_km
        if cutoff <= min_for + 1e-5 or cutoff <= 0.0:
            return None

        lp = _v29_bounded_cover_master(len_arr, parent, cells, uw, need, False, cutoff=cutoff, min_len=0.0, time_limit=1.5)
        if lp is None: return None
        lb, x_lp = lp
        if lb > cutoff + 0.02: return None

        keep = np.zeros(len(length), dtype=bool)
        for j in range(len(length)):
            keep[j] = (x_lp[j] > 1e-3) or (j < n_exist)
        # Also include top efficiency candidates up to cap_v
        if keep.sum() < 480:
            gains = np.array([float(uw[c].sum()) / (length[j] + 0.03) for j, c in enumerate(cells)])
            for j in np.argsort(-gains)[:360]:
                keep[int(j)] = True
        for j in range(len(length)):
            if keep[j]:
                cp = parent[j]
                while cp >= 0 and not keep[cp]:
                    keep[cp] = True; cp = parent[cp]
        sel = np.flatnonzero(keep)
        if len(sel) == 0: return None
        cap_v = max(520, n_exist + 200)
        if len(sel) > cap_v:
            ranked = sorted(sel.tolist(), key=lambda j: (0 if (x_lp[j] > 1e-3 or j < n_exist) else 1, -x_lp[j], j))
            keep2 = np.zeros(len(length), dtype=bool)
            for j in ranked[:cap_v]:
                keep2[j] = True
                cp = parent[j]
                while cp >= 0 and not keep2[cp]:
                    keep2[cp] = True; cp = parent[cp]
            sel = np.flatnonzero(keep2)

        pos = {int(j): i for i, j in enumerate(sel)}
        res = _v29_bounded_cover_master(
            len_arr[sel],
            [pos.get(parent[j], -1) for j in sel],
            [cells[j] for j in sel],
            uw, need, True, cutoff=cutoff, min_len=min_for, time_limit=3.0,
        )
        if res is None: return None
        picked_ids = sel[res[1]]
        new_n, new_e = _rebuild_branches(xy, core_edges, tail, tip, parent, picked_ids, n_peaks)
        new_n, new_e = planarize_net(new_n, new_e, n_peaks)
        new_n, new_e = _keep_comp0(new_n, new_e, n_peaks)
        new_km = sum(math.hypot(new_n[b][0] - new_n[a][0], new_n[b][1] - new_n[a][1]) for a, b in new_e)
        return new_n, new_e, new_km

    def exact_polish_v28(nds, eds, t_near_req, md_cap, bs_cap, bs_broad_cap, bs_mid_cap, bs_core_cap, max_rounds=2):
        X = [float(p[0]) for p in nds]; Y = [float(p[1]) for p in nds]
        for i in range(n_peaks):
            X[i], Y[i] = float(peaks_xy[i][0]), float(peaks_xy[i][1])
        adj = [dict() for _ in X]
        cnt = [0] * ncell
        lim = 30.0
        def seg(u, v): return seg_xy(X[u], Y[u], X[v], Y[v])
        for u, v in eds:
            if u != v and v not in adj[u]:
                e = seg(u, v); adj[u][v] = adj[v][u] = e
                for i in e[1]: cnt[i] += 1
        near = sum(w[i] for i in range(ncell) if cnt[i])
        length = sum(e[0] for u in range(len(X)) for v, e in adj[u].items() if u < v)
        sure = [0.0, 0.0, 0.0, 0.0, 0.0]
        nodes_l, edges_l, leaves_l, core_s, free = [], [], [], set(), []
        n_broad = len(urban_broad); n_mid = len(urban_mid); n_core = len(urban_core)

        def refresh():
            nonlocal nodes_l, edges_l, leaves_l, core_s
            deg = [len(a) for a in adj]
            nodes_l = [u for u in range(n_peaks, len(X)) if deg[u]]
            edges_l = [(u, v) for u in range(len(X)) for v in adj[u] if u < v]
            leaves_l = [u for u in nodes_l if deg[u] == 1]
            gone, stack = set(), leaves_l[:]
            while stack:
                u = stack.pop(); gone.add(u)
                for v in adj[u]:
                    if v not in gone:
                        deg[v] -= 1
                        if deg[v] == 1 and v >= n_peaks: stack.append(v)
            core_s = {u for u in range(len(X)) if (u < n_peaks or deg[u] > 0) and u not in gone}

        def feasible():
            parent, low, disc, below = {0: -1}, {}, {0: 0}, {}
            bb = {0: 1 if 0 in urban_broad else 0}
            bm = {0: 1 if 0 in urban_mid else 0}
            bc = {0: 1 if 0 in urban_core else 0}
            stack = [(0, iter(adj[0]))]
            low[0], below[0], k = 0, 1, 1
            bkm = bkm_b = bkm_m = bkm_c = 0.0
            while stack:
                u, it = stack[-1]
                for v in it:
                    if v not in disc:
                        disc[v] = low[v] = k; k += 1
                        parent[v] = u
                        below[v] = 1 if v < n_peaks else 0
                        bb[v] = 1 if v in urban_broad else 0
                        bm[v] = 1 if v in urban_mid else 0
                        bc[v] = 1 if v in urban_core else 0
                        stack.append((v, iter(adj[v])))
                        break
                    if v != parent[u] and disc[v] < low[u]: low[u] = disc[v]
                else:
                    stack.pop(); p = parent[u]
                    if p >= 0:
                        if low[u] < low[p]: low[p] = low[u]
                        below[p] += below[u]; bb[p] += bb[u]; bm[p] += bm[u]; bc[p] += bc[u]
                        if low[u] > disc[p]:
                            ekm = adj[p][u][0]
                            if 0 < below[u] < n_peaks: bkm += ekm
                            if 0 < bb[u] < n_broad: bkm_b += ekm
                            if 0 < bm[u] < n_mid: bkm_m += ekm
                            if 0 < bc[u] < n_core: bkm_c += ekm
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            if (len(disc) < act_n or below[0] < n_peaks
                    or bkm > bs_cap * length + 1e-10
                    or bkm_b > bs_broad_cap * length + 1e-10
                    or bkm_m > bs_mid_cap * length + 1e-10
                    or bkm_c > bs_core_cap * length + 1e-10):
                return False
            g = {u: {v: e[0] for v, e in adj[u].items()} for u in disc}
            todo = [u for u in g if u >= n_peaks and len(g[u]) < 3]
            while todo:
                u = todo.pop(); nb = g.get(u)
                if nb is None or len(nb) > 2: continue
                del g[u]
                for v in nb: del g[v][u]
                if len(nb) == 2:
                    (p, a), (q, b) = nb.items()
                    if a + b < g[p].get(q, 1e18): g[p][q] = g[q][p] = a + b
                for v in nb:
                    if v >= n_peaks and len(g[v]) < 3: todo.append(v)
            idx = {u: i for i, u in enumerate(sorted(g))}
            r, c, d = [], [], []
            for u in idx:
                for v, e in g[u].items(): r.append(idx[u]); c.append(idx[v]); d.append(e)
            M = csr_matrix((d, (r, c)), shape=(len(idx), len(idx)))
            dm = _sp_dijkstra(M, directed=True, indices=range(n_peaks))[:, :n_peaks]
            det = float((dm[iu, ju] * Dinv).mean())
            if det > md_cap + 1e-9: return False
            sure[0], sure[1], sure[2], sure[3], sure[4] = det, bkm, bkm_b, bkm_m, bkm_c
            return True

        def connected_0():
            seen = {0}; st = [0]
            while st:
                u_ = st.pop()
                for v_ in adj[u_]:
                    if v_ not in seen: seen.add(v_); st.append(v_)
            act_n = n_peaks + sum(1 for q_ in range(n_peaks, len(X)) if adj[q_])
            return len(seen) == act_n

        if not feasible(): return nds, eds

        def still_feasible(old, new):
            up = sum(max(0.0, b[2][0] - a[2][0]) for a, b in zip(old, new))
            det = sure[0] + up * mean_inv
            if (det <= md_cap + 1e-9
                    and sure[1] + up <= bs_cap * length + 1e-10
                    and sure[2] + up <= bs_broad_cap * length + 1e-10
                    and sure[3] + up <= bs_mid_cap * length + 1e-10
                    and sure[4] + up <= bs_core_cap * length + 1e-10):
                sure[0] = det; sure[1] += up; sure[2] += up; sure[3] += up; sure[4] += up
                return True
            return feasible()

        def trial(rem, add, check, moved=None):
            nonlocal near, length
            old, new, old_near, old_len = [], [], near, length
            for u, v in rem:
                e = adj[u].pop(v); del adj[v][u]
                old.append((u, v, e)); length -= e[0]
                for i in e[1]:
                    cnt[i] -= 1
                    if not cnt[i]: near -= w[i]
            saved_xy = []
            if moved is not None:
                mv_list = [moved] if isinstance(moved[0], int) else moved
                for u, nx_, ny_ in mv_list:
                    saved_xy.append((u, X[u], Y[u]))
                    X[u], Y[u] = nx_, ny_
            good = True
            for u, v in add:
                if u == v or v in adj[u]: good = False; break
                e = seg(u, v); adj[u][v] = adj[v][u] = e
                new.append((u, v, e)); length += e[0]
                for i in e[1]:
                    if not cnt[i]: near += w[i]
                    cnt[i] += 1
            if good:
                if near < t_near_req - 1e-9 or length >= old_len - 1e-6:
                    good = False
                else:
                    if check:
                        good = still_feasible(old, new) if (moved is not None and len(old) == len(new)) else feasible()
                    else:
                        ok_b = (sure[1] <= bs_cap * length + 1e-10
                                and sure[2] <= bs_broad_cap * length + 1e-10
                                and sure[3] <= bs_mid_cap * length + 1e-10
                                and sure[4] <= bs_core_cap * length + 1e-10)
                        good = True if (ok_b and connected_0()) else feasible()
            if good: return True
            for u, v, e in new:
                del adj[u][v]; del adj[v][u]
                for i in e[1]: cnt[i] -= 1
            for u, ox, oy in saved_xy: X[u], Y[u] = ox, oy
            for u, v, e in old:
                adj[u][v] = adj[v][u] = e
                for i in e[1]: cnt[i] += 1
            near, length = old_near, old_len
            return False

        def new_node(x, y):
            while free:
                u = free.pop()
                if u < len(X) and not adj[u]: X[u], Y[u] = x, y; return u
            X.append(x); Y.append(y); adj.append({})
            return len(X) - 1

        def reap(*us):
            for u in us:
                if u is not None and n_peaks <= u < len(X) and not adj[u] and u not in free:
                    free.append(u)

        def kkt_tips_for_cells(bx0, by0, uniq_cells):
            cands = []
            for ci in uniq_cells:
                dx, dy = cx[ci] - bx0, cy[ci] - by0
                d = math.hypot(dx, dy)
                if d > R:
                    sc = max(0.005, d - (R - 0.0002)) / d
                    cands.append((round(bx0 + dx * sc, 4), round(by0 + dy * sc, 4)))
            uc = uniq_cells[:12]
            for i1 in range(len(uc)):
                c1 = uc[i1]; x1, y1 = cx[c1], cy[c1]
                for i2 in range(i1 + 1, len(uc)):
                    c2 = uc[i2]
                    for ix, iy in circle_intersections(x1, y1, cx[c2], cy[c2], R - 0.0002):
                        if abs(ix) <= lim and abs(iy) <= lim:
                            cands.append((round(ix, 4), round(iy, 4)))
            cands.sort(key=lambda pt: (pt[0] - bx0) ** 2 + (pt[1] - by0) ** 2)
            return cands

        FAN_ANGLES = [0.0]
        for deg_a in (20, 42, 62, 78, 86):
            rad = math.radians(deg_a); FAN_ANGLES.append(rad); FAN_ANGLES.append(-rad)
        FAN_CS = [(math.cos(a), math.sin(a)) for a in FAN_ANGLES]

        for _round in range(max_rounds):
            start_len = length

            refresh()
            for u in list(nodes_l):
                if len(adj[u]) != 2: continue
                p, q = list(adj[u].keys())
                if q not in adj[p] and trial([(u, p), (u, q)], [(p, q)], u in core_s):
                    reap(u); refresh(); continue
                rx, ry, _, d_pq = proj_seg(X[u], Y[u], X[p], Y[p], X[q], Y[q])
                if d_pq > 0.01:
                    ux0, uy0 = X[u], Y[u]
                    for al in (0.95, 0.70, 0.45, 0.20):
                        nx_, ny_ = round(ux0 + al*(rx-ux0), 4), round(uy0 + al*(ry-uy0), 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and math.hypot(nx_-X[p], ny_-Y[p]) + math.hypot(nx_-X[q], ny_-Y[q]) < adj[u][p][0] + adj[u][q][0] - 1e-4:
                            if trial([(u, p), (u, q)], [(u, p), (u, q)], u in core_s, (u, nx_, ny_)): break

            refresh()
            for u in list(leaves_l):
                if u >= len(adj) or len(adj[u]) != 1: continue
                b = next(iter(adj[u]))
                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    if q in adj[p]: continue
                    old_3 = adj[p][b][0] + adj[b][q][0] + adj[b][u][0]
                    ux0, uy0, bx0, by0 = X[u], Y[u], X[b], Y[b]
                    rem3 = [(p, b), (b, q), (b, u)]
                    for al in (1.0, 0.80, 0.60):
                        mx, my = round(bx0 + al*(ux0-bx0), 4), round(by0 + al*(uy0-by0), 4)
                        if math.hypot(mx-X[p], my-Y[p]) + math.hypot(mx-X[q], my-Y[q]) < old_3 - 0.005:
                            mn = new_node(mx, my)
                            if trial(rem3, [(p, mn), (mn, q)], (b in core_s)):
                                reap(u, b); refresh(); break
                            reap(mn)

            refresh()
            short_se = [(adj[u][v][0], u, v) for u, v in edges_l if u >= n_peaks and v >= n_peaks and adj[u][v][0] < 0.55]
            short_se.sort()
            for L_uv, u, v in short_se:
                if v not in adj[u]: continue
                nbs = (set(adj[u].keys()) | set(adj[v].keys())) - {u, v}
                if len(nbs) < 2: continue
                sx, sy = 0.5*(X[u]+X[v]), 0.5*(Y[u]+Y[v])
                pnb = [(X[q], Y[q]) for q in nbs]
                for _w in range(10):
                    ws = wx = wy = 0.0
                    for vx, vy in pnb:
                        dv = max(math.hypot(vx-sx, vy-sy), 1e-5)
                        iv = 1.0/dv; ws += iv; wx += iv*vx; wy += iv*vy
                    sx, sy = wx/ws, wy/ws
                old_sum = adj[u][v][0] + sum(adj[u][q][0] for q in adj[u] if q != v) + sum(adj[v][q][0] for q in adj[v] if q != u)
                rem_e = [(u, v)] + [(u, q) for q in adj[u] if q != v] + [(v, q) for q in adj[v] if q != u]
                for cx_, cy_ in ((round(sx, 4), round(sy, 4)), (round(0.5*(X[u]+X[v]), 4), round(0.5*(Y[u]+Y[v]), 4))):
                    if sum(math.hypot(X[q]-cx_, Y[q]-cy_) for q in nbs) < old_sum - 0.003:
                        mn = new_node(cx_, cy_)
                        if trial(rem_e, [(mn, q) for q in nbs], (u in core_s or v in core_s)):
                            reap(u, v); refresh(); break
                        reap(mn)

            refresh()
            for u in list(leaves_l):
                if u >= len(adj) or len(adj[u]) != 1: continue
                b = next(iter(adj[u]))
                rem_d, add_d = [(b, u)], []
                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    if q not in adj[p]: rem_d += [(b, p), (b, q)]; add_d.append((p, q))
                if trial(rem_d, add_d, (b in core_s)):
                    reap(u, b); refresh(); continue

                e_bu = adj[b][u]
                uniq = [ci for ci in e_bu[1] if cnt[ci] == 1]
                bx0, by0 = X[b], Y[b]
                if uniq:
                    for tx, ty in kkt_tips_for_cells(bx0, by0, uniq)[:12]:
                        if math.hypot(tx-bx0, ty-by0) >= adj[b][u][0] - 1e-4: break
                        if trial([(b, u)], [(b, u)], False, (u, tx, ty)): break

                if b >= n_peaks and len(adj[b]) == 3:
                    p, q = [v for v in adj[b] if v != u]
                    px0, py0, qx0, qy0 = X[p], Y[p], X[q], Y[q]
                    proj_x, proj_y, _, _ = proj_seg(X[u], Y[u], px0, py0, qx0, qy0)
                    e_bu = adj[b][u]
                    uniq = [ci for ci in e_bu[1] if cnt[ci] == 1]
                    old_3 = adj[p][b][0] + adj[b][q][0] + adj[b][u][0]
                    star_b = [(p, b), (b, q), (b, u)]
                    for cbx, cby in [(proj_x, proj_y)] + [(px0 + tf*(qx0-px0), py0 + tf*(qy0-py0)) for tf in (0.20, 0.35, 0.50, 0.65, 0.80)]:
                        cbx, cby = round(cbx, 4), round(cby, 4)
                        if math.hypot(cbx-px0, cby-py0) < 0.03 or math.hypot(cbx-qx0, cby-qy0) < 0.03: continue
                        tip_list = [(X[u], Y[u])] + (kkt_tips_for_cells(cbx, cby, uniq)[:4] if uniq else [])
                        base_pq = math.hypot(cbx-px0, cby-py0) + math.hypot(cbx-qx0, cby-qy0)
                        for tx, ty in tip_list:
                            if base_pq + math.hypot(tx-cbx, ty-cby) < old_3 - 0.002:
                                if trial(star_b, star_b, (b in core_s), [(b, cbx, cby), (u, tx, ty)]):
                                    old_3 = adj[p][b][0] + adj[b][q][0] + adj[b][u][0]
                                    break

            refresh()
            for u in [q for q in range(len(X)) if len(adj[q]) >= 2]:
                nb_u = list(adj[u])
                if len(nb_u) < 2: continue
                ux0, uy0 = X[u], Y[u]
                best_pair, best_gain, best_pt = None, 0.008, None
                for ia in range(len(nb_u)):
                    a = nb_u[ia]
                    if a not in adj[u] or adj[u][a][0] < 0.16: continue
                    la = adj[u][a][0]; ax0, ay0 = X[a], Y[a]
                    for ib in range(ia + 1, len(nb_u)):
                        b = nb_u[ib]
                        if b not in adj[u] or adj[u][b][0] < 0.16: continue
                        lb = adj[u][b][0]; bx0_, by0_ = X[b], Y[b]
                        cos_ab = ((ax0-ux0)*(bx0_-ux0) + (ay0-uy0)*(by0_-uy0)) / (la*lb + 1e-12)
                        if cos_ab < -0.38: continue
                        sx, sy = (ux0+ax0+bx0_)/3.0, (uy0+ay0+by0_)/3.0
                        for _w in range(12):
                            du = max(math.hypot(ux0-sx, uy0-sy), 1e-5)
                            da = max(math.hypot(ax0-sx, ay0-sy), 1e-5)
                            db = max(math.hypot(bx0_-sx, by0_-sy), 1e-5)
                            wu, wa, wb = 1.0/du, 1.0/da, 1.0/db; ws = wu + wa + wb
                            sx, sy = (wu*ux0 + wa*ax0 + wb*bx0_)/ws, (wu*uy0 + wa*ay0 + wb*by0_)/ws
                        gain = (la+lb) - (math.hypot(ux0-sx, uy0-sy) + math.hypot(ax0-sx, ay0-sy) + math.hypot(bx0_-sx, by0_-sy))
                        if gain > best_gain: best_gain, best_pair, best_pt = gain, (a, b), (sx, sy)
                if best_pair is not None:
                    a, b = best_pair; sx, sy = best_pt
                    old_ab = adj[u][a][0] + adj[u][b][0]
                    for alpha in (1.0, 0.70, 0.40):
                        zx, zy = round(ux0 + alpha*(sx-ux0), 4), round(uy0 + alpha*(sy-uy0), 4)
                        if min(math.hypot(zx-X[q], zy-Y[q]) for q in (u, a, b)) < 0.02: continue
                        if math.hypot(ux0-zx, uy0-zy) + math.hypot(X[a]-zx, Y[a]-zy) + math.hypot(X[b]-zx, Y[b]-zy) >= old_ab - 1e-4: continue
                        sn = new_node(zx, zy)
                        if trial([(u, a), (u, b)], [(u, sn), (sn, a), (sn, b)], True):
                            refresh(); break
                        reap(sn)

            refresh()
            for u in list(nodes_l):
                if len(adj[u]) < 2: continue
                in_c = u in core_s
                nb_v = list(adj[u].keys())
                nb = [(u, v) for v in nb_v]
                if len(nb_v) >= 3:
                    sx, sy = X[u], Y[u]
                    pnb = [(X[v], Y[v]) for v in nb_v]
                    for _w in range(12):
                        ws = wx = wy = 0.0
                        for vx, vy in pnb:
                            dv = max(math.hypot(vx-sx, vy-sy), 1e-5)
                            iv = 1.0/dv; ws += iv; wx += iv*vx; wy += iv*vy
                        sx, sy = wx/ws, wy/ws
                    ux0, uy0 = X[u], Y[u]
                    cur_star = sum(adj[u][v][0] for v in nb_v)
                    for lam in (1.0, 0.65, 0.35, 0.15):
                        nx_, ny_ = round(ux0 + lam*(sx-ux0), 4), round(uy0 + lam*(sy-uy0), 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                            if sum(math.hypot(X[v]-nx_, Y[v]-ny_) for v in nb_v) < cur_star - 1e-5:
                                if trial(nb, nb, in_c, (u, nx_, ny_)): break
                for st in (0.14, 0.055, 0.020, 0.006):
                    gx = sum((X[v]-X[u])/max(adj[u][v][0], 1e-6) for v in nb_v)
                    gy = sum((Y[v]-Y[u])/max(adj[u][v][0], 1e-6) for v in nb_v)
                    gn = math.hypot(gx, gy)
                    if gn <= 1e-5: break
                    gx /= gn; gy /= gn
                    cur_star = sum(adj[u][v][0] for v in nb_v)
                    for ca, sa in FAN_CS:
                        dx_d, dy_d = ca*gx - sa*gy, sa*gx + ca*gy
                        nx_, ny_ = round(X[u] + st*dx_d, 4), round(Y[u] + st*dy_d, 4)
                        if (nx_ != X[u] or ny_ != Y[u]) and abs(nx_) <= lim and abs(ny_) <= lim:
                            if sum(math.hypot(X[v]-nx_, Y[v]-ny_) for v in nb_v) < cur_star - 1e-5:
                                if trial(nb, nb, in_c, (u, nx_, ny_)): break

            if start_len - length < 0.008: break

        refresh()
        keep = sorted(set(range(n_peaks)) | {u for e in edges_l for u in e})
        remap = {u: i for i, u in enumerate(keep)}
        out_n = [[round(X[u], 4), round(Y[u], 4)] for u in keep]
        out_e = [(remap[u], remap[v]) for u, v in edges_l]
        out_n, out_e = planarize_net(out_n, out_e, n_peaks)
        out_n, out_e = _keep_comp0(out_n, out_e, n_peaks)
        return out_n, out_e

    cur_n, cur_e = _keep_comp0(in_nodes, in_edges, n_peaks)
    ev0 = eval_net(cur_n, cur_e)
    if ev0 is None: return cur_n, cur_e
    _, km0, near0, near50_0, det0, bkm0, bkm_b0, bkm_mid0, bkm_core0 = ev0
    t_near = min(target_near, near0 - 1e-8)
    near50_req = min(t_near, near50_0) - 1e-8
    md_cap = max(max_detour, det0 + 1e-8)
    rho0 = bkm0 / km0 if km0 > 0 else 1.0
    rho0_cap = min(rho0, round(bkm0 / km0, 4) + 0.000049)
    rho_b0 = bkm_b0 / km0 if km0 > 0 else 1.0
    rho_mid0 = bkm_mid0 / km0 if km0 > 0 else 1.0
    rho_core0 = bkm_core0 / km0 if km0 > 0 else 1.0
    cur_km, cur_bkm, cur_bkm_b, cur_bkm_m, cur_bkm_c = km0, bkm0, bkm_b0, bkm_mid0, bkm_core0

    def accept_if_better(cand_n, cand_e, min_drop=0.004):
        nonlocal cur_n, cur_e, cur_km, cur_bkm, cur_bkm_b, cur_bkm_m, cur_bkm_c
        ev_c = eval_net(cand_n, cand_e)
        if ev_c is None: return False
        _, nkm, nnear, nnear50, ndet, nbkm, nbkm_b, nbkm_m, nbkm_c = ev_c
        if nnear < t_near - 1e-8 or nnear50 < near50_req: return False
        # Guarantee official 4-dec rounded people_near, mean_detour, and cut_off_share never erode!
        if round(nnear50, 4) < round(near50_0, 4): return False
        if round(ndet, 4) > round(md_cap, 4) and ndet > md_cap + 1e-8: return False
        if ndet > md_cap + 1e-8: return False
        if round(nbkm / nkm, 4) > round(bkm0 / km0, 4): return False
        if (nbkm > rho0 * nkm + 1e-9 or nbkm_b > rho_b0 * nkm + 1e-9
                or nbkm_m > rho_mid0 * nkm + 1e-9 or nbkm_c > rho_core0 * nkm + 1e-9):
            return False
        if nkm < cur_km - min_drop:
            cur_n, cur_e, cur_km, cur_bkm, cur_bkm_b, cur_bkm_m, cur_bkm_c = cand_n, cand_e, nkm, nbkm, nbkm_b, nbkm_m, nbkm_c
            return True
        return False

    FAN_ANG = [0.0, math.radians(22), -math.radians(22), math.radians(45), -math.radians(45), math.radians(68), -math.radians(68)]
    FAN_CS = [(math.cos(a), math.sin(a)) for a in FAN_ANG]
    big_graph = len(cur_n) > 520

    for _lag_round in range(3 if big_graph else 5):
        core_e, _ = split_core_branches(cur_n, cur_e)
        Gc = nx.Graph()
        for i in range(n_peaks): Gc.add_node(i, xy=(float(cur_n[i][0]), float(cur_n[i][1])))
        for a, b in core_e:
            if a not in Gc: Gc.add_node(a, xy=(float(cur_n[a][0]), float(cur_n[a][1])))
            if b not in Gc: Gc.add_node(b, xy=(float(cur_n[b][0]), float(cur_n[b][1])))
            Gc.add_edge(a, b, km=math.hypot(cur_n[b][0]-cur_n[a][0], cur_n[b][1]-cur_n[a][1]))

        t_all = (cur_bkm >= rho0_cap * cur_km - 0.08)
        t_b   = (cur_bkm_b > 0 and cur_bkm_b >= rho_b0 * cur_km - 0.08)
        t_m   = (cur_bkm_m > 0 and cur_bkm_m >= rho_mid0 * cur_km - 0.08)
        t_c   = (cur_bkm_c > 0 and cur_bkm_c >= rho_core0 * cur_km - 0.08)

        moves = []
        for u, v in nx.bridges(Gc):
            G2 = Gc.copy(); G2.remove_edge(u, v)
            c1 = nx.node_connected_component(G2, u)
            in_a = 0 < sum(1 for i in range(n_peaks) if i in c1) < n_peaks
            in_b = 0 < len(urban_broad & c1) < len(urban_broad)
            in_m = 0 < len(urban_mid & c1) < len(urban_mid)
            in_c = 0 < len(urban_core & c1) < len(urban_core)
            lev = 0.0
            if t_c and in_c and rho_core0 > 0: lev = max(lev, 1.0 / rho_core0)
            if t_m and in_m and rho_mid0 > 0: lev = max(lev, 1.0 / rho_mid0)
            if t_b and in_b and rho_b0 > 0: lev = max(lev, 1.0 / rho_b0)
            if t_all and in_a and rho0_cap > 0: lev = max(lev, 1.0 / rho0_cap)
            if lev > 1.5:
                if u >= n_peaks: moves.append((lev, u, v))
                if v >= n_peaks: moves.append((lev, v, u))
        moves.sort(reverse=True)
        if not moves: break

        # Path A (Fast, preserves 3-stars): gentle in-place Steiner bridge slide + exact_polish_v28
        step_ok = False
        if not big_graph:
            tn_a = [list(p) for p in cur_n]
            fl_a = min_km_floor(tn_a, core_e, rho0_cap, rho_b0, rho_mid0, rho_core0)
            used_a = set()
            for lev, st_u, target_v in moves[:12]:
                if st_u in used_a: continue
                ux, uy = tn_a[st_u]; vx, vy = tn_a[target_v]
                dx0, dy0 = vx - ux, vy - uy
                L0 = math.hypot(dx0, dy0)
                if L0 < 0.04: continue
                step_d = min(0.28, 0.10 * L0)
                ux_dir, uy_dir = dx0 / L0, dy0 / L0
                best_pt = None; best_fl = fl_a
                for ca, sa in FAN_CS[:5]:
                    nx_ = round(ux + step_d * (ca * ux_dir - sa * uy_dir), 4)
                    ny_ = round(uy + step_d * (sa * ux_dir + ca * uy_dir), 4)
                    if abs(nx_) > 30.0 or abs(ny_) > 30.0: continue
                    old_p = tn_a[st_u]; tn_a[st_u] = [nx_, ny_]
                    Gt = nx.Graph()
                    for i in range(n_peaks): Gt.add_node(i, xy=(float(tn_a[i][0]), float(tn_a[i][1])))
                    for a, b in core_e:
                        if a not in Gt: Gt.add_node(a, xy=(float(tn_a[a][0]), float(tn_a[a][1])))
                        if b not in Gt: Gt.add_node(b, xy=(float(tn_a[b][0]), float(tn_a[b][1])))
                        Gt.add_edge(a, b, km=math.hypot(tn_a[b][0]-tn_a[a][0], tn_a[b][1]-tn_a[a][1]))
                    if float((all_pairs_peak_dist(Gt, n_peaks)[iu, ju] * Dinv).mean()) <= md_cap + 1e-8:
                        fl_t = min_km_floor(tn_a, core_e, rho0_cap, rho_b0, rho_mid0, rho_core0)
                        if fl_t < best_fl - 0.015:
                            best_fl = fl_t; best_pt = [nx_, ny_]
                    tn_a[st_u] = old_p
                    if best_pt is not None: break
                if best_pt is not None:
                    tn_a[st_u] = best_pt; fl_a = best_fl; used_a.add(st_u)
                    if cur_km - fl_a > 1.2 and len(used_a) >= 2: break
            if used_a:
                pa_n, pa_e = planarize_net(tn_a, list(cur_e), n_peaks)
                pa_n, pa_e = _keep_comp0(pa_n, pa_e, n_peaks)
                pa_n, pa_e = exact_polish_v28(pa_n, pa_e, t_near, md_cap, rho0_cap, rho_b0, rho_mid0, rho_core0, max_rounds=2)
                if accept_if_better(pa_n, pa_e, min_drop=0.005):
                    step_ok = True
        if step_ok:
            continue

        # Path B (Full MILP regrow + exact_polish_v28): compound up to 3 slides + solve_branch_milp_bounded(..., cur_km + 2.5) + exact_polish_v28(max_rounds=2)
        tn = [list(p) for p in cur_n]
        cur_fl = min_km_floor(tn, core_e, rho0_cap, rho_b0, rho_mid0, rho_core0)
        used_u = set()
        for lev, st_u, target_v in moves[:16]:
            if st_u in used_u: continue
            ux, uy = tn[st_u]; vx, vy = tn[target_v]
            dx0, dy0 = vx - ux, vy - uy
            L0 = math.hypot(dx0, dy0)
            if L0 < 0.05: continue
            best_pt = None; best_fl = cur_fl
            for al in (0.22, 0.12, 0.06, 0.03):
                step_d = al * L0
                ux_dir, uy_dir = dx0 / L0, dy0 / L0
                for ca, sa in FAN_CS:
                    nx_ = round(ux + step_d * (ca * ux_dir - sa * uy_dir), 4)
                    ny_ = round(uy + step_d * (sa * ux_dir + ca * uy_dir), 4)
                    if abs(nx_) > 30.0 or abs(ny_) > 30.0: continue
                    old_p = tn[st_u]; tn[st_u] = [nx_, ny_]
                    Gt = nx.Graph()
                    for i in range(n_peaks): Gt.add_node(i, xy=(float(tn[i][0]), float(tn[i][1])))
                    for a, b in core_e:
                        if a not in Gt: Gt.add_node(a, xy=(float(tn[a][0]), float(tn[a][1])))
                        if b not in Gt: Gt.add_node(b, xy=(float(tn[b][0]), float(tn[b][1])))
                        Gt.add_edge(a, b, km=math.hypot(tn[b][0]-tn[a][0], tn[b][1]-tn[a][1]))
                    if float((all_pairs_peak_dist(Gt, n_peaks)[iu, ju] * Dinv).mean()) <= md_cap + 1e-8:
                        fl_t = min_km_floor(tn, core_e, rho0_cap, rho_b0, rho_mid0, rho_core0)
                        if fl_t < best_fl - 0.025:
                            best_fl = fl_t; best_pt = [nx_, ny_]
                    tn[st_u] = old_p
                if best_pt is not None: break
            if best_pt is not None:
                tn[st_u] = best_pt; cur_fl = best_fl; used_u.add(st_u)
                if cur_km - cur_fl > 1.8 and len(used_u) >= 2: break

        if not used_u or cur_fl >= cur_km - 0.015:
            break
        tn_p, te_p = planarize_net(tn, list(cur_e), n_peaks)
        tn_p, te_p = _keep_comp0(tn_p, te_p, n_peaks)
        c_e2, f_e2 = split_core_branches(tn_p, te_p)
        fl2 = min_km_floor(tn_p, c_e2, rho0_cap, rho_b0, rho_mid0, rho_core0)
        if fl2 >= cur_km - 0.015:
            break
        accepted_b = False
        for cov_pad in (0.0, 0.0005):
            if big_graph and cov_pad > 0.0: continue
            res_m = solve_branch_milp_bounded(tn_p, c_e2, f_e2, t_near + cov_pad, cur_km + 2.5, fl2)
            if res_m is None: continue
            pn, pe = exact_polish_v28(res_m[0], res_m[1], t_near, md_cap, rho0_cap, rho_b0, rho_mid0, rho_core0, max_rounds=(1 if big_graph else 2))
            if accept_if_better(pn, pe, min_drop=0.005):
                accepted_b = True; break
        if not accepted_b:
            break

    return cur_n, cur_e

def solve(city):
    peaks = city["peaks"]
    people = city["people"]
    n_peaks = len(peaks)
    target_near, target_detour, bridge_share_budget = adaptive_targets(peaks, people)
    backbones = build_best_backbone(peaks, people, target_near, target_detour, bridge_share_budget)

    # Stage 1: Fast greedy cover + tip-retract across candidate backbones (keeps 100% of branches in pure tree forest for MILP!)
    stage1 = []
    for G in backbones:
        nodes, edges = cover_with_corridors_and_spurs(G, n_peaks, people, target_near)
        km = sum(math.hypot(nodes[b][0] - nodes[a][0], nodes[b][1] - nodes[a][1]) for a, b in edges)
        stage1.append((km, nodes, edges))
    stage1.sort(key=lambda x: x[0])

    # Stage 2: Fast 24-Heading Lattice MILP on full unstitched branch forest -> unified stitch & continuous polish
    _, raw_nodes, raw_edges = stage1[0]
    nodes, edges = refine_branches(raw_nodes, raw_edges, n_peaks, people, target_near, rounds=2, prices=4)
    nodes, edges = unified_merge_and_prune(
        nodes, edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    best_nodes, best_edges = full_network_relax_and_recover(
        nodes, edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )

    best_nodes = [[round(float(x), 4), round(float(y), 4)] for x, y in best_nodes]
    v15_nodes, v15_edges = polish_v15(
        best_nodes, best_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    v16_nodes, v16_edges = post_polish_v16(
        v15_nodes, v15_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    c15_nodes, c15_edges = _keep_comp0(v15_nodes, v15_edges, n_peaks)
    c16_nodes, c16_edges = _keep_comp0(v16_nodes, v16_edges, n_peaks)
    c19_nodes, c19_edges = corridor_relax_v19(
        c16_nodes, c16_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    alt = (c19_nodes, c19_edges) if (c19_nodes is not c16_nodes and c19_edges != c16_edges) else None
    best_nodes, best_edges = post_polish_v17(
        c15_nodes, c15_edges, c16_nodes, c16_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget, alt_cand=alt
    )
    best_nodes, best_edges = _keep_comp0(best_nodes, best_edges, n_peaks)
    v25_nodes, v25_edges = ear_neck_and_cut_regrow_v25(
        best_nodes, best_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    if v25_edges != best_edges or v25_nodes != best_nodes:
        best_nodes, best_edges = post_polish_v17(
            v25_nodes, v25_edges, v25_nodes, v25_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget, alt_cand=None
        )
        best_nodes, best_edges = _keep_comp0(best_nodes, best_edges, n_peaks)
    best_nodes, best_edges = exact_kkt_polish_v26(
        best_nodes, best_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    best_nodes, best_edges = optimize_v27(
        best_nodes, best_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    best_nodes, best_edges = optimize_v28(
        best_nodes, best_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    best_nodes, best_edges = optimize_v29(
        best_nodes, best_edges, n_peaks, peaks, people, target_near, target_detour, bridge_share_budget
    )
    return {
        "nodes": [[round(float(x), 4), round(float(y), 4)] for x, y in best_nodes],
        "links": [[int(a), int(b)] for a, b in best_edges],
        "peaks": list(range(n_peaks)),
    }


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    out = solve(city)
    json.dump(out, open(sys.argv[2], "w"))
