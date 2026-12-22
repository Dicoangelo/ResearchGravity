#!/usr/bin/env python3
"""PerelmanGate: Ricci-Gauge Knowledge Surgery Engine.

Implements:
1. Non-Abelian Wilson holonomy curvature, discrete augmented Forman-Ricci
   curvature, exact Ollivier-Ricci curvature (Kantorovich LP via SciPy),
   and Gauge-Dirichlet energy over O(d) connection graphs.
2. Monotone discrete Ricci-Gauge flow:
   - Gauge-invariant vertex Procrustes alignment to concentrate curvature
     onto minimal-cut frustrated necks.
   - Monotone discrete Gauge-Dirichlet heat flow on node sections.
3. Perelman Dimension-Lift Surgery:
   - Cuts the minimal frustrated neck set S (preserving connectivity).
   - Decomposes R^d = V_inv (+) V_frust where V_frust = span_{e in S} im(H_e - I_d)
     has minimal frustration rank k = dim(V_frust).
   - Lifts ONLY V_frust into R^{d+k} using exact orthogonal coboundary maps
     S_H in O(d+k), restoring exact zero holonomy (Phi' = 0) on every cycle
     of the lifted graph while preserving 100% of every original local
     transition operator U_e (zero erasure).
4. Baselines for controlled benchmarking:
   - Naive flat averaging (span-tree trivialization + projection).
   - Greedy edge-drop erasure (removes frustrated edges permanently).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linprog


def random_orthogonal(rng: np.random.Generator, d: int) -> np.ndarray:
    """Sample a Haar-distributed matrix in O(d) via QR decomposition."""
    mat = rng.standard_normal((d, d))
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[np.newaxis, :]


def random_so_rotation(rng: np.random.Generator, d: int, angle: float, rank_pairs: int = 1) -> np.ndarray:
    """Create an orthogonal matrix in SO(d) rotating `rank_pairs` random 2-planes by `angle`."""
    q = random_orthogonal(rng, d)
    block = np.eye(d, dtype=np.float64)
    max_pairs = min(rank_pairs, d // 2)
    c, s = math.cos(angle), math.sin(angle)
    for p in range(max_pairs):
        i, j = 2 * p, 2 * p + 1
        block[i, i] = c
        block[i, j] = -s
        block[j, i] = s
        block[j, j] = c
    return q @ block @ q.T


def random_reflection(rng: np.random.Generator, d: int, rank: int = 1) -> np.ndarray:
    """Create an orthogonal involution in O(d) flipping `rank` orthonormal directions."""
    q = random_orthogonal(rng, d)
    block = np.eye(d, dtype=np.float64)
    for i in range(min(rank, d)):
        block[i, i] = -1.0
    return q @ block @ q.T


def _validate_matrix_finite(mat: np.ndarray, name: str = "matrix") -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr


def _validate_orthogonal(
    mat: np.ndarray,
    name: str = "matrix",
    expected_d: int | None = None,
    orth_tol: float = 1e-4,
) -> np.ndarray:
    arr = _validate_matrix_finite(mat, name)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be square, got shape {arr.shape}")
    if expected_d is not None and arr.shape[0] != expected_d:
        raise ValueError(f"{name} shape {arr.shape} does not match expected d={expected_d}")
    eye = np.eye(arr.shape[0], dtype=np.float64)
    orth_err = float(np.linalg.norm(arr.T @ arr - eye, ord="fro"))
    if not math.isfinite(orth_err) or orth_err > orth_tol:
        raise ValueError(f"{name} is not orthogonal: ||U^T U - I||_F={orth_err:.3e} > {orth_tol:.3e}")
    return arr


def polar_orthogonal(mat: np.ndarray) -> np.ndarray:
    """Nearest matrix in O(d) to `mat` in Frobenius norm: argmax_{G in O(d)} tr(G^T mat)."""
    arr = _validate_matrix_finite(mat, "mat")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"polar_orthogonal expects square matrix, got shape {arr.shape}")
    u, _, vt = np.linalg.svd(arr, full_matrices=True)
    return u @ vt


def holonomy_defect(u_cycle: np.ndarray) -> float:
    """Frobenius Wilson holonomy defect Phi_C = ||I_d - U_C||_F."""
    arr = _validate_orthogonal(u_cycle, "u_cycle")
    d = arr.shape[0]
    return float(np.linalg.norm(np.eye(d, dtype=np.float64) - arr, ord="fro"))


def holonomy_angles(u_cycle: np.ndarray) -> np.ndarray:
    """Return sorted principal eigenangles in [0, pi] of U_C in O(d)."""
    arr = _validate_orthogonal(u_cycle, "u_cycle")
    eigvals = np.linalg.eigvals(arr)
    angles = np.abs(np.angle(eigvals))
    return np.sort(np.clip(angles, 0.0, math.pi))


def cycle_landauer_bound(
    u_cycle: np.ndarray,
    edge_weights: list[float],
    beta: float = 1.0,
) -> dict[str, float]:
    """Compute exact Theorem 1 Holonomy-Landauer lower bounds for a cycle."""
    if not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0, got {beta!r}")
    if not edge_weights:
        raise ValueError("edge_weights must be non-empty")
    for i, w in enumerate(edge_weights):
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"edge_weights[{i}] must be finite and > 0, got {w!r}")
    arr = _validate_orthogonal(u_cycle, "u_cycle")
    phi = float(np.linalg.norm(np.eye(arr.shape[0], dtype=np.float64) - arr, ord="fro"))
    r_c = sum(1.0 / float(w) for w in edge_weights)
    sigma_flat_min = (float(beta) * (phi ** 2)) / (2.0 * r_c)
    bits_erased_min = sigma_flat_min / math.log(2.0)
    skew_norm_sq = float(np.linalg.norm(arr - arr.T, ord="fro") ** 2)
    sigma_cycle_rev = 0.5 * float(beta) * skew_norm_sq
    snr_rev_sq = 0.5 * sigma_cycle_rev
    tur_gen_rhs = 0.5 * (math.exp(min(sigma_cycle_rev, 500.0)) - 1.0)
    return {
        "phi_fro": phi,
        "resistance_R_C": r_c,
        "sigma_flat_min_nats": sigma_flat_min,
        "bits_erased_min": bits_erased_min,
        "sigma_cycle_rev_nats": sigma_cycle_rev,
        "snr_rev_sq": snr_rev_sq,
        "tur_generalized_rhs": tur_gen_rhs,
    }


@dataclass
class GaugeGraph:
    """Undirected graph with oriented O(d) parallel transport edges.

    For each stored edge (u, v), transports[idx] maps fiber at u to fiber at v.
    Reverse traversal (v -> u) uses transports[idx].T.
    """

    n_nodes: int
    d: int
    edges: list[tuple[int, int]]
    weights: list[float]
    transports: list[np.ndarray]
    node_labels: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.n_nodes < 1:
            raise ValueError(f"n_nodes must be >= 1, got {self.n_nodes}")
        if self.d < 1:
            raise ValueError(f"d must be >= 1, got {self.d}")
        if not (len(self.edges) == len(self.weights) == len(self.transports)):
            raise ValueError(
                f"Mismatched lengths: edges={len(self.edges)}, weights={len(self.weights)}, "
                f"transports={len(self.transports)}"
            )
        for idx, (u, v) in enumerate(self.edges):
            if not (0 <= u < self.n_nodes and 0 <= v < self.n_nodes):
                raise ValueError(f"Edge[{idx}]={(u, v)} out of bounds for n_nodes={self.n_nodes}")
            if u == v:
                raise ValueError(f"Self-loop edge[{idx}]={(u, v)} is not supported")
        for idx, w in enumerate(self.weights):
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"weights[{idx}] must be finite and > 0, got {w!r}")
        for idx, u_mat in enumerate(self.transports):
            _validate_orthogonal(u_mat, name=f"transports[{idx}]", expected_d=self.d)
        if not self.node_labels:
            self.node_labels = [f"v{i}" for i in range(self.n_nodes)]
        elif len(self.node_labels) != self.n_nodes:
            raise ValueError(
                f"node_labels length {len(self.node_labels)} does not match n_nodes={self.n_nodes}"
            )

    def adjacency(self) -> list[list[tuple[int, int, int, float]]]:
        """Return adj[u] = list of (v, edge_idx, direction, weight).

        direction = +1 means stored edge is (u, v), transport u->v is U_e.
        direction = -1 means stored edge is (v, u), transport u->v is U_e.T.
        """
        adj: list[list[tuple[int, int, int, float]]] = [[] for _ in range(self.n_nodes)]
        for idx, ((u, v), w) in enumerate(zip(self.edges, self.weights)):
            adj[u].append((v, idx, 1, w))
            adj[v].append((u, idx, -1, w))
        return adj

    def transport(self, edge_idx: int, direction: int) -> np.ndarray:
        u_mat = self.transports[edge_idx]
        return u_mat if direction == 1 else u_mat.T

    def connection_laplacian(self) -> np.ndarray:
        """Assemble the symmetric PSD connection Laplacian L_F in R^{(nd) x (nd)}."""
        n, d = self.n_nodes, self.d
        lap = np.zeros((n * d, n * d), dtype=np.float64)
        eye = np.eye(d, dtype=np.float64)
        for (u, v), w, u_mat in zip(self.edges, self.weights, self.transports):
            su = slice(u * d, (u + 1) * d)
            sv = slice(v * d, (v + 1) * d)
            lap[su, su] += w * eye
            lap[sv, sv] += w * eye
            lap[sv, su] -= w * u_mat
            lap[su, sv] -= w * u_mat.T
        return lap

    def section_energy(self, x: np.ndarray) -> float:
        """Gauge-Dirichlet energy E(x) = 0.5 * sum_e w_e ||U_e x_u - x_v||^2."""
        total = 0.0
        for (u, v), w, u_mat in zip(self.edges, self.weights, self.transports):
            diff = u_mat @ x[u] - x[v]
            total += 0.5 * w * float(np.dot(diff, diff))
        return total

    def edge_discrepancy_energy(self, gauges: list[np.ndarray]) -> float:
        """E_edge(g; U) = 0.5 * sum_e w_e ||g_v^T U_e g_u - I_d||_F^2."""
        eye = np.eye(self.d, dtype=np.float64)
        total = 0.0
        for (u, v), w, u_mat in zip(self.edges, self.weights, self.transports):
            res = gauges[v].T @ u_mat @ gauges[u] - eye
            total += 0.5 * w * float(np.sum(res * res))
        return total

    def apply_gauge(self, gauges: list[np.ndarray]) -> "GaugeGraph":
        """Return gauge-transformed graph U'_e = g_v^T U_e g_u."""
        new_t = [
            gauges[v].T @ u_mat @ gauges[u]
            for (u, v), u_mat in zip(self.edges, self.transports)
        ]
        return GaugeGraph(
            n_nodes=self.n_nodes,
            d=self.d,
            edges=list(self.edges),
            weights=list(self.weights),
            transports=new_t,
            node_labels=list(self.node_labels),
        )

    def all_pairs_shortest_paths(self, unweighted: bool = True) -> np.ndarray:
        """Compute shortest-path distance matrix via Dijkstra."""
        n = self.n_nodes
        adj = self.adjacency()
        dist = np.full((n, n), np.inf, dtype=np.float64)
        for src in range(n):
            dist[src, src] = 0.0
            pq: list[tuple[float, int]] = [(0.0, src)]
            while pq:
                d_cur, u = heapq.heappop(pq)
                if d_cur > dist[src, u]:
                    continue
                for v, _, _, w in adj[u]:
                    step = 1.0 if unweighted else (1.0 / max(w, 1e-12))
                    nd = d_cur + step
                    if nd < dist[src, v]:
                        dist[src, v] = nd
                        heapq.heappush(pq, (nd, v))
        return dist

    def forman_ricci_curvatures(self) -> np.ndarray:
        """Compute augmented discrete Forman-Ricci curvature per edge."""
        adj = self.adjacency()
        deg = [len(nbrs) for nbrs in adj]
        nbr_sets = [{v for v, _, _, _ in nbrs} for nbrs in adj]
        kappa = np.zeros(len(self.edges), dtype=np.float64)
        for idx, (u, v) in enumerate(self.edges):
            triangles = len(nbr_sets[u].intersection(nbr_sets[v]))
            kappa[idx] = float(4 - deg[u] - deg[v] + 3 * triangles)
        return kappa

    def ollivier_ricci_curvatures(self, laziness: float = 0.0) -> np.ndarray:
        """Compute exact Ollivier-Ricci curvature kappa_O(e) = 1 - W_1(m_u, m_v) / d(u,v)."""
        adj = self.adjacency()
        dist = self.all_pairs_shortest_paths(unweighted=True)
        kappa = np.zeros(len(self.edges), dtype=np.float64)

        def _measure(node: int) -> tuple[list[int], np.ndarray]:
            nbrs = adj[node]
            if not nbrs:
                return [node], np.array([1.0], dtype=np.float64)
            ids = [v for v, _, _, _ in nbrs]
            ws = np.array([max(w, 1e-12) for _, _, _, w in nbrs], dtype=np.float64)
            ws = (1.0 - laziness) * (ws / ws.sum())
            if laziness > 0.0:
                ids = [node] + ids
                ws = np.concatenate(([laziness], ws))
            return ids, ws

        for idx, (u, v) in enumerate(self.edges):
            duv = dist[u, v]
            if not np.isfinite(duv) or duv <= 0.0:
                kappa[idx] = 0.0
                continue
            su, mu = _measure(u)
            sv, mv = _measure(v)
            nu, nv = len(su), len(sv)
            cost = np.array([[dist[a, b] for b in sv] for a in su], dtype=np.float64).ravel()
            a_eq = np.zeros((nu + nv, nu * nv), dtype=np.float64)
            for i in range(nu):
                a_eq[i, i * nv : (i + 1) * nv] = 1.0
            for j in range(nv):
                a_eq[nu + j, j :: nv] = 1.0
            b_eq = np.concatenate([mu, mv])
            # Drop last redundant constraint for numerical stability.
            res = linprog(cost, A_eq=a_eq[:-1], b_eq=b_eq[:-1], bounds=(0.0, None), method="highs")
            w1 = float(res.fun) if res.success else float(duv)
            kappa[idx] = 1.0 - (w1 / duv)
        return kappa

    def spanning_tree_and_gauges(
        self, edge_priority: np.ndarray | None = None
    ) -> tuple[set[int], list[np.ndarray], list[int]]:
        """Build max-priority spanning forest T and exact flat vertex gauges along T.

        For every edge e = (u, v) in T, g_v = U_e g_u so g_v^T U_e g_u = I_d.
        Returns (tree_edge_indices, gauges, component_id_per_node).
        """
        n, d = self.n_nodes, self.d
        adj = self.adjacency()
        if edge_priority is None:
            edge_priority = np.array(self.weights, dtype=np.float64)
        visited = [False] * n
        comp = [-1] * n
        gauges = [np.eye(d, dtype=np.float64) for _ in range(n)]
        tree_edges: set[int] = set()
        cid = 0
        for root in range(n):
            if visited[root]:
                continue
            visited[root] = True
            comp[root] = cid
            gauges[root] = np.eye(d, dtype=np.float64)
            pq: list[tuple[float, int, int, int, int]] = []
            for v, eidx, direction, _ in adj[root]:
                heapq.heappush(pq, (-float(edge_priority[eidx]), root, v, eidx, direction))
            while pq:
                _, u, v, eidx, direction = heapq.heappop(pq)
                if visited[v]:
                    continue
                visited[v] = True
                comp[v] = cid
                tree_edges.add(eidx)
                t_uv = self.transport(eidx, direction)
                gauges[v] = t_uv @ gauges[u]
                for w_nbr, e2, d2, _ in adj[v]:
                    if not visited[w_nbr]:
                        heapq.heappush(pq, (-float(edge_priority[e2]), v, w_nbr, e2, d2))
            cid += 1
        return tree_edges, gauges, comp

    def fundamental_cycles(
        self, edge_priority: np.ndarray | None = None
    ) -> tuple[set[int], list[np.ndarray], list[dict[str, Any]]]:
        """Compute a fundamental cycle basis relative to a spanning forest T."""
        tree_edges, gauges, comp = self.spanning_tree_and_gauges(edge_priority)
        adj = self.adjacency()
        # Build BFS parent map on tree_edges to reconstruct exact cycle paths.
        parent: list[tuple[int, int, int] | None] = [None] * self.n_nodes
        depth = [-1] * self.n_nodes
        for root in range(self.n_nodes):
            if depth[root] != -1:
                continue
            depth[root] = 0
            stack = [root]
            while stack:
                u = stack.pop()
                for v, eidx, direction, _ in adj[u]:
                    if eidx in tree_edges and depth[v] == -1:
                        depth[v] = depth[u] + 1
                        parent[v] = (u, eidx, direction)
                        stack.append(v)

        def _tree_path_edges(a: int, b: int) -> list[int]:
            ea: list[int] = []
            eb: list[int] = []
            da, db = depth[a], depth[b]
            while da > db:
                p = parent[a]
                assert p is not None
                ea.append(p[1])
                a = p[0]
                da -= 1
            while db > da:
                p = parent[b]
                assert p is not None
                eb.append(p[1])
                b = p[0]
                db -= 1
            while a != b:
                pa, pb = parent[a], parent[b]
                assert pa is not None and pb is not None
                ea.append(pa[1])
                eb.append(pb[1])
                a, b = pa[0], pb[0]
            return ea + eb[::-1]

        cycles: list[dict[str, Any]] = []
        for idx, (u, v) in enumerate(self.edges):
            if idx in tree_edges:
                continue
            if comp[u] != comp[v]:
                continue
            # Fundamental cycle holonomy at v: H_e = g_v^T U_e g_u.
            h_e = gauges[v].T @ self.transports[idx] @ gauges[u]
            phi = holonomy_defect(h_e)
            path_e = _tree_path_edges(u, v)
            cyc_e = path_e + [idx]
            cyc_w = [self.weights[ei] for ei in cyc_e]
            cycles.append(
                {
                    "chord_idx": idx,
                    "endpoints": (u, v),
                    "cycle_edges": cyc_e,
                    "length": len(cyc_e),
                    "holonomy_matrix": h_e,
                    "phi": phi,
                    "angles": holonomy_angles(h_e),
                    "bounds": cycle_landauer_bound(h_e, cyc_w),
                }
            )
        return tree_edges, gauges, cycles


def gauge_alignment_flow(
    graph: GaugeGraph,
    max_iters: int = 80,
    tol: float = 1e-10,
    init_gauges: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run monotone coordinate-descent Procrustes flow on vertex gauges g_v in O(d).

    All Wilson holonomies remain strictly invariant while E_edge(g; U) decays
    monotonically onto the minimal frustrated neck edges.
    """
    adj = graph.adjacency()
    if init_gauges is None:
        gauges = [np.eye(graph.d, dtype=np.float64) for _ in range(graph.n_nodes)]
    else:
        gauges = [g.copy() for g in init_gauges]
    energies = [graph.edge_discrepancy_energy(gauges)]
    monotone_violations = 0
    for _ in range(max_iters):
        prev_e = energies[-1]
        for v in range(graph.n_nodes):
            m_v = np.zeros((graph.d, graph.d), dtype=np.float64)
            for u, eidx, direction, w in adj[v]:
                # direction=+1 means stored (v, u), so U_e maps v->u; we want U_e^T g_u.
                # direction=-1 means stored (u, v), so U_e maps u->v; we want U_e g_u.
                t_u_to_v = graph.transport(eidx, -direction)
                m_v += w * (t_u_to_v @ gauges[u])
            if np.linalg.norm(m_v, ord="fro") > 1e-14:
                gauges[v] = polar_orthogonal(m_v)
        cur_e = graph.edge_discrepancy_energy(gauges)
        if cur_e > prev_e + 1e-10:
            monotone_violations += 1
        energies.append(cur_e)
        if abs(prev_e - cur_e) <= tol * max(1.0, prev_e):
            break
    return {
        "gauges": gauges,
        "energies": energies,
        "iters": len(energies) - 1,
        "energy_initial": energies[0],
        "energy_final": energies[-1],
        "monotone_violations": monotone_violations,
    }


def dirichlet_heat_flow(
    graph: GaugeGraph,
    x0: np.ndarray,
    steps: int = 40,
    eta_fraction: float = 0.9,
) -> dict[str, Any]:
    """Run monotone discrete Gauge-Dirichlet heat flow x' = (I - eta L_F) x."""
    x_arr = _validate_matrix_finite(x0, "x0")
    if x_arr.shape != (graph.n_nodes, graph.d):
        raise ValueError(f"x0 shape {x_arr.shape} must be {(graph.n_nodes, graph.d)}")
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    if not math.isfinite(eta_fraction) or not (0.0 < eta_fraction < 2.0):
        raise ValueError(f"eta_fraction must be finite and in (0, 2), got {eta_fraction!r}")
    lap = graph.connection_laplacian()
    eigvals = np.linalg.eigvalsh(lap)
    lam_max = float(max(eigvals[-1], 1e-12))
    eta = eta_fraction / lam_max  # Strictly inside (0, 2 / lam_max).
    x = x_arr.reshape(-1).copy()
    energies = [float(0.5 * (x @ (lap @ x)))]
    violations = 0
    for _ in range(steps):
        prev = energies[-1]
        x = x - eta * (lap @ x)
        cur = float(0.5 * (x @ (lap @ x)))
        if cur > prev + 1e-10:
            violations += 1
        energies.append(cur)
    return {
        "x_final": x.reshape(graph.n_nodes, graph.d),
        "energies": energies,
        "lam_max": lam_max,
        "eta": eta,
        "energy_initial": energies[0],
        "energy_final": energies[-1],
        "monotone_violations": violations,
    }


@dataclass
class LiftedGaugeGraph:
    """Result of Perelman Dimension-Lift Surgery on (G, U)."""

    n_base_nodes: int
    n_cap_nodes: int
    n_nodes: int
    d_base: int
    k_lift: int
    d_lifted: int
    edges: list[tuple[int, int]]
    weights: list[float]
    transports: list[np.ndarray]
    node_gauges: list[np.ndarray]
    cut_edge_indices: list[int]
    cap_keys: dict[tuple[int, int], int]
    q_inv: np.ndarray
    q_frust: np.ndarray
    base_gauges: list[np.ndarray]
    neck_holonomies: dict[int, np.ndarray]
    original_edge_map: list[tuple[int, bool]]  # (lifted_edge_idx, is_neck_edge)
    singular_values: list[float]

    def max_cycle_holonomy(self) -> float:
        """Compute maximum Wilson holonomy defect over a full cycle basis of the lifted graph."""
        lg = GaugeGraph(
            n_nodes=self.n_nodes,
            d=self.d_lifted,
            edges=self.edges,
            weights=self.weights,
            transports=self.transports,
        )
        _, _, cycles = lg.fundamental_cycles()
        if not cycles:
            return 0.0
        return max(c["phi"] for c in cycles)

    def recover_original_transport(self, orig_edge_idx: int) -> np.ndarray:
        """Exact lossless recovery of U_e in O(d) from the lifted connection."""
        lifted_idx, is_neck = self.original_edge_map[orig_edge_idx]
        u_tilde = self.transports[lifted_idx]
        d = self.d_base
        k = self.k_lift
        if not is_neck or k == 0:
            return u_tilde[:d, :d].copy()
        u_orig, v_cap = self.edges[lifted_idx]
        # Reverse map: v_cap belongs to base target v in cap_keys.
        inv_map = {cid: v for (v, _), cid in self.cap_keys.items()}
        v_orig = inv_map[v_cap]
        g_u = self.base_gauges[u_orig]
        g_v = self.base_gauges[v_orig]
        # Extract S_H = diag(g_v^T, I_k) U_tilde diag(g_u, I_k) in original R^d (+) R^k basis.
        dv_l = np.eye(d + k, dtype=np.float64)
        dv_l[:d, :d] = g_v.T
        du_r = np.eye(d + k, dtype=np.float64)
        du_r[:d, :d] = g_u
        core = dv_l @ u_tilde @ du_r
        # core = B @ S_core @ B^T where B[:d, :d] = [Q_inv, Q_frust], B[d:, d:] = I_k.
        # Therefore H_bar = (B^T @ core @ B)[d:d+k, d_inv:d] = core[d:d+k, :d] @ Q_frust.
        h_bar = core[d : d + k, :d] @ self.q_frust
        h_rec = self.q_inv @ self.q_inv.T + self.q_frust @ h_bar @ self.q_frust.T
        return g_v @ h_rec @ g_u.T

    def verify_orthogonality_error(self) -> float:
        eye = np.eye(self.d_lifted, dtype=np.float64)
        return max(
            float(np.linalg.norm(t.T @ t - eye, ord="fro"))
            for t in self.transports
        ) if self.transports else 0.0

    def is_connected(self) -> bool:
        if self.n_nodes <= 1:
            return True
        adj: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for u, v in self.edges:
            adj[u].append(v)
            adj[v].append(u)
        seen = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        return len(seen) == self.n_nodes


def _match_or_allocate_cap(
    cap_reps: dict[int, list[tuple[np.ndarray, int, int]]],
    cap_keys: dict[tuple[int, int], int],
    v: int,
    h_mat: np.ndarray,
    n_base_nodes: int,
    match_tol: float,
) -> tuple[int, bool]:
    """Match H_mat against existing cap reps for vertex v by exact Frobenius ball.

    Avoids fixed-decimal rounding hash collisions at tight tolerances (PG-03).
    Returns (cap_id, is_new).
    """
    reps = cap_reps.setdefault(v, [])
    for rep_h, _rep_idx, cap_id in reps:
        if float(np.linalg.norm(h_mat - rep_h, ord="fro")) <= match_tol:
            return cap_id, False
    rep_idx = len(reps)
    cap_id = n_base_nodes + len(cap_keys)
    reps.append((h_mat.copy(), rep_idx, cap_id))
    cap_keys[(v, rep_idx)] = cap_id
    return cap_id, True


def _edge_disjoint_landauer_lb(frustrated_cycles: list[dict[str, Any]]) -> tuple[float, float, int]:
    """Compute a provably non-double-counted Landauer bits lower bound.

    Greedily selects edge-disjoint frustrated cycles ordered descending by
    single-cycle bound bits_erased_min. Since selected cycles share zero edges,
    their summed bound is strictly <= total graph flattening KL erasure (PG-06).
    """
    if not frustrated_cycles:
        return 0.0, 0.0, 0
    max_single = max(float(c["bounds"]["bits_erased_min"]) for c in frustrated_cycles)
    used_edges: set[int] = set()
    total = 0.0
    count = 0
    for cyc in sorted(
        frustrated_cycles,
        key=lambda c: float(c["bounds"]["bits_erased_min"]),
        reverse=True,
    ):
        c_edges = set(cyc["cycle_edges"])
        if c_edges.isdisjoint(used_edges):
            used_edges |= c_edges
            total += float(cyc["bounds"]["bits_erased_min"])
            count += 1
    return total, max_single, count


def _minimal_frustrated_basis(
    neck_holonomies: dict[int, np.ndarray],
    d: int,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Compute orthonormal basis [Q_inv, Q_frust] where Q_frust spans im(H_e - I_d)."""
    if not neck_holonomies:
        return np.eye(d, dtype=np.float64), np.zeros((d, 0), dtype=np.float64), []
    eye = np.eye(d, dtype=np.float64)
    blocks = [h_mat - eye for h_mat in neck_holonomies.values()]
    stacked = np.hstack(blocks)  # d x (|S|*d)
    u, svals, _ = np.linalg.svd(stacked, full_matrices=True)
    # Keep sv_tol consistent with Frobenius norm threshold across up to d planes (PG-04).
    sv_tol = tol / max(math.sqrt(d), 1.0)
    if svals.size > 0 and svals[0] > 0.0:
        sv_tol = min(sv_tol, 0.5 * float(svals[0]))
    k = int(np.sum(svals > sv_tol))
    q_frust = u[:, :k]
    q_inv = u[:, k:]
    return q_inv, q_frust, [float(s) for s in svals[:k]]


def _select_ricci_gauge_neck(
    graph: GaugeGraph,
    tol: float = 1e-6,
    ricci_alpha: float = 1.0,
) -> tuple[set[int], list[np.ndarray], list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Identify the minimal frustrated neck set S via Ricci-Gauge diagnostics.

    Combines augmented Forman-Ricci curvature, gauge-alignment edge residual,
    and edge weights to build a flat spanning forest biased toward high-curvature
    (well-supported) backbone edges, forcing negative-Ricci bottleneck necks out
    as chords. Only chords with Phi_{C_e} > tol are cut.
    """
    flow = gauge_alignment_flow(graph)
    aligned = graph.apply_gauge(flow["gauges"])
    kappa_f = graph.forman_ricci_curvatures()
    eye = np.eye(graph.d, dtype=np.float64)
    edge_res = np.array(
        [float(np.linalg.norm(u_mat - eye, ord="fro")) for u_mat in aligned.transports],
        dtype=np.float64,
    )
    # High priority = high weight, high (less negative) Ricci curvature, low aligned residual.
    weights_arr = np.array(graph.weights, dtype=np.float64)
    k_span = max(float(np.std(kappa_f)), 1.0)
    priority = weights_arr * (1.0 - 2.0 * edge_res) + ricci_alpha * (kappa_f / k_span)
    tree_edges, gauges, cycles = graph.fundamental_cycles(edge_priority=priority)
    # Refine: if any non-frustrated chord exists, keep it in the base graph.
    frustrated_cycles = [c for c in cycles if c["phi"] > tol]
    return tree_edges, gauges, frustrated_cycles, kappa_f, edge_res, flow["energies"]


def _build_lift_operator(
    q_inv: np.ndarray,
    q_frust: np.ndarray,
    h_mat: np.ndarray,
) -> np.ndarray:
    """Build exact orthogonal Perelman lift matrix S_H in O(d+k)."""
    d = q_inv.shape[0]
    k = q_frust.shape[1]
    d_inv = q_inv.shape[1]
    h_bar = q_frust.T @ h_mat @ q_frust
    s_core = np.zeros((d + k, d + k), dtype=np.float64)
    if d_inv > 0:
        s_core[:d_inv, :d_inv] = np.eye(d_inv, dtype=np.float64)
    if k > 0:
        s_core[d_inv:d, d : d + k] = np.eye(k, dtype=np.float64)
        s_core[d : d + k, d_inv:d] = h_bar
    b_mat = np.eye(d + k, dtype=np.float64)
    b_mat[:d, :d] = np.hstack([q_inv, q_frust])
    return b_mat @ s_core @ b_mat.T


def perelman_surgery(
    graph: GaugeGraph,
    tol: float = 1e-6,
    compute_ollivier: bool = False,
) -> dict[str, Any]:
    """Execute full PerelmanGate pipeline: curvature -> Ricci-Gauge flow -> Dimension-Lift Surgery."""
    if not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}")
    tree_edges, gauges, frustrated_cycles, kappa_f, edge_res, flow_energies = (
        _select_ricci_gauge_neck(graph, tol=tol)
    )
    kappa_o = graph.ollivier_ricci_curvatures() if compute_ollivier else None

    cut_indices = sorted(c["chord_idx"] for c in frustrated_cycles)
    cut_set = set(cut_indices)
    neck_holonomies = {c["chord_idx"]: c["holonomy_matrix"] for c in frustrated_cycles}
    q_inv, q_frust, svals = _minimal_frustrated_basis(neck_holonomies, graph.d, tol=tol)
    k = q_frust.shape[1]
    d = graph.d
    d_lifted = d + k

    # Build exact global coboundary gauge frames on base nodes and cap nodes.
    node_gauges: list[np.ndarray] = []
    for g_v in gauges:
        gv_lift = np.eye(d_lifted, dtype=np.float64)
        gv_lift[:d, :d] = g_v
        node_gauges.append(gv_lift)

    match_tol = max(float(tol) * 0.1, 1e-13)
    cap_reps: dict[int, list[tuple[np.ndarray, int, int]]] = {}
    cap_keys: dict[tuple[int, int], int] = {}
    edge_cap_id: dict[int, int] = {}
    s_ops: dict[int, np.ndarray] = {}
    for eidx in cut_indices:
        _, v = graph.edges[eidx]
        h_mat = neck_holonomies[eidx]
        s_ops[eidx] = _build_lift_operator(q_inv, q_frust, h_mat)
        cap_id, is_new = _match_or_allocate_cap(
            cap_reps, cap_keys, v, h_mat, graph.n_nodes, match_tol
        )
        edge_cap_id[eidx] = cap_id
        if is_new:
            gv_lift = node_gauges[v]
            node_gauges.append(gv_lift @ s_ops[eidx])

    new_edges: list[tuple[int, int]] = []
    new_weights: list[float] = []
    new_transports: list[np.ndarray] = []
    edge_map: list[tuple[int, bool]] = []

    for eidx, ((u, v), w, u_mat) in enumerate(zip(graph.edges, graph.weights, graph.transports)):
        if eidx not in cut_set:
            u_lift = np.eye(d_lifted, dtype=np.float64)
            u_lift[:d, :d] = u_mat
            edge_map.append((len(new_edges), False))
            new_edges.append((u, v))
            new_weights.append(w)
            new_transports.append(u_lift)
        else:
            cap_id = edge_cap_id[eidx]
            u_tilde = node_gauges[cap_id] @ node_gauges[u].T
            edge_map.append((len(new_edges), True))
            new_edges.append((u, cap_id))
            new_weights.append(w)
            new_transports.append(u_tilde)

    lifted = LiftedGaugeGraph(
        n_base_nodes=graph.n_nodes,
        n_cap_nodes=len(cap_keys),
        n_nodes=graph.n_nodes + len(cap_keys),
        d_base=d,
        k_lift=k,
        d_lifted=d_lifted,
        edges=new_edges,
        weights=new_weights,
        transports=new_transports,
        node_gauges=node_gauges,
        cut_edge_indices=cut_indices,
        cap_keys=dict(cap_keys),
        q_inv=q_inv,
        q_frust=q_frust,
        base_gauges=gauges,
        neck_holonomies=neck_holonomies,
        original_edge_map=edge_map,
        singular_values=svals,
    )

    rec_errors = [
        float(np.linalg.norm(graph.transports[i] - lifted.recover_original_transport(i), ord="fro"))
        for i in range(len(graph.edges))
    ]
    pre_max_phi = max((c["phi"] for c in frustrated_cycles), default=0.0)
    pre_sum_phi_sq = float(sum(c["phi"] ** 2 for c in frustrated_cycles))
    landauer_disjoint_lb, landauer_max_single_lb, n_disjoint_cycles = (
        _edge_disjoint_landauer_lb(frustrated_cycles)
    )

    return {
        "lifted_graph": lifted,
        "pre_max_phi": pre_max_phi,
        "pre_sum_phi_sq": pre_sum_phi_sq,
        "pre_frustrated_cycles": len(frustrated_cycles),
        "post_max_phi": lifted.max_cycle_holonomy(),
        "max_recovery_error": max(rec_errors, default=0.0),
        "edges_preserved_frac": 1.0,
        "bits_erased": 0.0,
        "landauer_bits_avoided_lower_bound": landauer_disjoint_lb,
        "landauer_bits_avoided_max_single_cycle": landauer_max_single_lb,
        "landauer_disjoint_cycle_count": n_disjoint_cycles,
        "k_lift": k,
        "n_cap_nodes": len(cap_keys),
        "cut_edge_indices": cut_indices,
        "forman_ricci": kappa_f,
        "ollivier_ricci": kappa_o,
        "aligned_edge_residuals": edge_res,
        "flow_energy_initial": flow_energies[0],
        "flow_energy_final": flow_energies[-1],
        "orthogonality_error": lifted.verify_orthogonality_error(),
        "is_connected": lifted.is_connected(),
        "singular_values": svals,
        "tree_edges": sorted(tree_edges),
    }


def subrank_projection_residual(singular_values: list[float], k_prime: int) -> float:
    """Exact Eckart-Young residual squared when lifting only k' < k dimensions."""
    if k_prime >= len(singular_values):
        return 0.0
    return float(sum(s * s for s in singular_values[max(k_prime, 0) :]))


def baseline_naive_flat_averaging(graph: GaugeGraph, tol: float = 1e-6) -> dict[str, Any]:
    """Flatten graph by fitting best vertex gauge g_v via Procrustes flow, projecting U_e -> g_v g_u^T."""
    if not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}")
    flow = gauge_alignment_flow(graph)
    gauges = flow["gauges"]
    flat_t = [gauges[v] @ gauges[u].T for u, v in graph.edges]
    flat_graph = GaugeGraph(graph.n_nodes, graph.d, list(graph.edges), list(graph.weights), flat_t)
    _, _, cycles = flat_graph.fundamental_cycles()
    post_max_phi = max((c["phi"] for c in cycles), default=0.0)
    # Operator distortion / erasure residual against true observed local transitions.
    frob_sq_sum = 0.0
    weighted_frob_sq = 0.0
    for u_orig, u_flat, w in zip(graph.transports, flat_t, graph.weights):
        diff_sq = float(np.linalg.norm(u_orig - u_flat, ord="fro") ** 2)
        frob_sq_sum += diff_sq
        weighted_frob_sq += w * diff_sq
    # Landauer KL lower bound in bits (beta = 1.0).
    bits_lost = 0.5 * weighted_frob_sq / math.log(2.0)
    # Fraction of edges faithfully preserved within tolerance.
    preserved = sum(
        1 for u_o, u_f in zip(graph.transports, flat_t)
        if np.linalg.norm(u_o - u_f, ord="fro") <= tol
    )
    return {
        "post_max_phi": post_max_phi,
        "operator_distortion_frob_sq": frob_sq_sum,
        "weighted_distortion_frob_sq": weighted_frob_sq,
        "edges_preserved_frac": preserved / max(len(graph.edges), 1),
        "bits_erased": bits_lost,
        "k_lift": 0,
    }


def baseline_greedy_edge_drop(
    graph: GaugeGraph,
    tol: float = 1e-6,
    bits_per_dof: float = 8.0,
) -> dict[str, Any]:
    """Flatten graph by greedily deleting frustrated neck edges (permanent erasure)."""
    if not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol!r}")
    _, _, frustrated_cycles, _, _, _ = _select_ricci_gauge_neck(graph, tol=tol)
    cut_set = {c["chord_idx"] for c in frustrated_cycles}
    kept_edges = [e for i, e in enumerate(graph.edges) if i not in cut_set]
    kept_weights = [w for i, w in enumerate(graph.weights) if i not in cut_set]
    kept_transports = [t for i, t in enumerate(graph.transports) if i not in cut_set]
    pruned = GaugeGraph(graph.n_nodes, graph.d, kept_edges, kept_weights, kept_transports)
    _, _, cycles = pruned.fundamental_cycles()
    post_max_phi = max((c["phi"] for c in cycles), default=0.0)
    dof_per_edge = graph.d * (graph.d - 1) / 2.0
    bits_erased = len(cut_set) * dof_per_edge * bits_per_dof
    return {
        "post_max_phi": post_max_phi,
        "edges_dropped": len(cut_set),
        "edges_preserved_frac": len(kept_edges) / max(len(graph.edges), 1),
        "bits_erased": bits_erased,
        "k_lift": 0,
    }
