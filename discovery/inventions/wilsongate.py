"""WilsonGate: Non-Abelian Lattice Gauge Holonomy and Sheaf-Curvature Verifier.

Connects three disconnected fields:
1. Lattice gauge theory (hep-lat): Wilson loops and gauge-invariant plaquette holonomy.
2. Spin-glass frustration (cond-mat.dis-nn): Z_2 signed-cycle frustration as the d=1 subgroup.
3. Cellular sheaf cohomology (math.AT/cs.CG): Connection Laplacian and global section obstruction.

Core exteriority guarantee:
Single-node checks and 2-point bidirectional round-trip checks (U_vu @ U_uv = I) always return
zero residual for orthogonal edge maps, even when a multi-agent loop is globally inconsistent.
WilsonGate detects non-integrable curvature across fundamental cycles (b_1 >= 1) while remaining
algebraically invariant under arbitrary local orthogonal gauge transforms (paraphrases or basis
rotations) g_v in O(d). Non-orthogonal GL(d) scaling attacks are caught by an explicit
orthogonality guard paired with Frobenius holonomy. Uniform node hijacks that preserve relative
curvature require at least one exogenous pinned anchor node.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EdgeReport:
    """Per-edge orthogonality and cycle-syndrome attribution summary."""

    edge: tuple[int, int]
    orthogonality_defect: float
    plaquette_count: int
    frustrated_plaquette_count: int
    frustrated_fraction: float
    median_holonomy: float
    max_holonomy: float
    syndrome_score: float


@dataclass
class WilsonReport:
    """Structured fail-closed verdict emitted by WilsonGate.inspect."""

    verdict: str
    num_nodes: int
    num_edges: int
    num_components: int
    betti_1: int
    dim: int
    num_cycles_checked: int
    num_plaquettes_checked: int
    max_trace_holonomy: float
    mean_trace_holonomy: float
    max_frobenius_holonomy: float
    max_cycle_angle_rad: float
    lambda_0: float
    lambda_d_minus_1: float
    bottom_d_laplacian_mean: float
    max_orthogonality_defect: float
    non_orthogonal_edges: list[tuple[int, int]]
    bridge_edges: list[tuple[int, int]]
    anchored_nodes: list[int]
    unanchored_nodes: list[int]
    anchor_violations: list[dict[str, Any]]
    frustrated_cycles: list[dict[str, Any]]
    edge_reports: list[EdgeReport]
    ranked_suspect_edges: list[tuple[int, int]]
    threshold_used: float
    noise_sigma: float
    notes: list[str] = field(default_factory=list)


class TransportGraph:
    """Undirected base graph carrying directed orthogonal transport maps U_{u->v}.

    Every undirected edge {u, v} stores U[u, v] in R^{d x d} and implicitly uses
    U[v, u] = U[u, v].T for traversal in the reverse direction (or the exact matrix
    stored if asymmetric corruption is explicitly injected for red-team tests).
    """

    def __init__(self, num_nodes: int, dim: int) -> None:
        if num_nodes < 1:
            raise ValueError("num_nodes must be >= 1")
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.num_nodes = num_nodes
        self.dim = dim
        self._edges: dict[tuple[int, int], np.ndarray] = {}
        self._reverse_overrides: dict[tuple[int, int], np.ndarray] = {}
        self._weights: dict[tuple[int, int], float] = {}

    def set_edge(
        self,
        u: int,
        v: int,
        transport_uv: np.ndarray,
        *,
        weight: float = 1.0,
        reverse_override: np.ndarray | None = None,
    ) -> None:
        if not (0 <= u < self.num_nodes and 0 <= v < self.num_nodes) or u == v:
            raise ValueError(f"Invalid edge endpoints ({u}, {v})")
        mat = np.asarray(transport_uv, dtype=np.float64)
        if mat.shape != (self.dim, self.dim):
            raise ValueError(f"Expected ({self.dim}, {self.dim}) matrix, got {mat.shape}")
        if not np.all(np.isfinite(mat)):
            raise ValueError("Transport matrix contains non-finite values")
        if weight <= 0.0:
            raise ValueError("Edge weight must be strictly positive")

        if u < v:
            key = (u, v)
            self._edges[key] = mat.copy()
            self._weights[key] = float(weight)
            if reverse_override is not None:
                self._reverse_overrides[(v, u)] = np.asarray(reverse_override, dtype=np.float64).copy()
            else:
                self._reverse_overrides.pop((v, u), None)
        else:
            key = (v, u)
            if reverse_override is not None:
                self._edges[key] = np.asarray(reverse_override, dtype=np.float64).copy()
                self._reverse_overrides[(u, v)] = mat.copy()
            else:
                self._edges[key] = mat.T.copy()
                self._reverse_overrides.pop((u, v), None)
            self._weights[key] = float(weight)

    def edges(self) -> list[tuple[int, int]]:
        return sorted(self._edges.keys())

    def weight(self, u: int, v: int) -> float:
        key = (u, v) if u < v else (v, u)
        return self._weights[key]

    def get_transport(self, u: int, v: int) -> np.ndarray:
        if u < v:
            return self._edges[(u, v)]
        override = self._reverse_overrides.get((u, v))
        if override is not None:
            return override
        return self._edges[(v, u)].T

    def neighbors(self, u: int) -> list[int]:
        out: list[int] = []
        for a, b in self._edges:
            if a == u:
                out.append(b)
            elif b == u:
                out.append(a)
        out.sort()
        return out

    def copy(self) -> "TransportGraph":
        g = TransportGraph(self.num_nodes, self.dim)
        for key, mat in self._edges.items():
            g._edges[key] = mat.copy()
            g._weights[key] = self._weights[key]
        for key, mat in self._reverse_overrides.items():
            g._reverse_overrides[key] = mat.copy()
        return g


def random_orthogonal(dim: int, rng: np.random.Generator, *, special: bool = False) -> np.ndarray:
    """Sample a Haar-uniform matrix from O(dim) (or SO(dim) if special=True)."""
    if dim == 1:
        val = 1.0 if special else float(rng.choice([-1.0, 1.0]))
        return np.array([[val]], dtype=np.float64)
    z = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    q = q * signs[np.newaxis, :]
    if special and np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def orthogonal_procrustes_map(x_src: np.ndarray, x_dst: np.ndarray) -> np.ndarray:
    """Fit optimal U in O(d) minimizing ||x_dst - x_src @ U.T||_F.

    Rows of x_src and x_dst are paired observations in R^d.
    """
    src = np.asarray(x_src, dtype=np.float64)
    dst = np.asarray(x_dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2:
        raise ValueError("x_src and x_dst must be 2D arrays with identical shape")
    cross = dst.T @ src
    u_svd, _, vt_svd = np.linalg.svd(cross, full_matrices=False)
    return u_svd @ vt_svd


def skew_perturb(base: np.ndarray, angle_norm: float, rng: np.random.Generator) -> np.ndarray:
    """Left-multiply base by exp(angle_norm * A) for a unit-Frobenius skew-symmetric A."""
    d = base.shape[0]
    if d == 1:
        sign = -1.0 if angle_norm >= np.pi / 2.0 else 1.0
        return np.array([[sign]], dtype=np.float64) * base
    raw = rng.standard_normal((d, d))
    skew = raw - raw.T
    frob = float(np.linalg.norm(skew, "fro"))
    if frob < 1e-12:
        skew[0, 1] = 1.0
        skew[1, 0] = -1.0
        frob = np.sqrt(2.0)
    skew = skew * (angle_norm / frob)
    # Pade / eigendecomposition-free exponential via scipy.linalg.expm
    from scipy.linalg import expm

    rot = expm(skew)
    return rot @ base


def apply_gauge_transform(
    graph: TransportGraph, gauge_map: dict[int, np.ndarray]
) -> TransportGraph:
    """Apply local basis transforms U'_{u->v} = g_v @ U_{u->v} @ g_u.T."""
    out = TransportGraph(graph.num_nodes, graph.dim)
    for u, v in graph.edges():
        gu = gauge_map.get(u, np.eye(graph.dim))
        gv = gauge_map.get(v, np.eye(graph.dim))
        u_uv = gv @ graph.get_transport(u, v) @ gu.T
        rev = None
        if (v, u) in graph._reverse_overrides:
            rev = gu @ graph._reverse_overrides[(v, u)] @ gv.T
        out.set_edge(u, v, u_uv, weight=graph.weight(u, v), reverse_override=rev)
    return out


def orthogonality_defect(mat: np.ndarray) -> float:
    """Dimension-independent orthogonality residual max(||M^T M - I||_F/sqrt(d), ||M^T M - I||_2).

    Including the operator (spectral) 2-norm prevents rank-1 scaling attacks
    diag(s, 1, ..., 1) from being diluted by 1/sqrt(d) at high dimension d.
    """
    d = mat.shape[0]
    gram_err = mat.T @ mat - np.eye(d, dtype=np.float64)
    frob_norm = float(np.linalg.norm(gram_err, "fro") / np.sqrt(d))
    op_norm = float(np.linalg.norm(gram_err, 2))
    return max(frob_norm, op_norm)


def pairwise_backtrack_residual(graph: TransportGraph) -> float:
    """EchoGate-style 2-point round-trip residual max ||U_{v->u} U_{u->v} - I||_F / sqrt(d)."""
    d = graph.dim
    eye = np.eye(d, dtype=np.float64)
    worst = 0.0
    for u, v in graph.edges():
        rt = graph.get_transport(v, u) @ graph.get_transport(u, v)
        res = float(np.linalg.norm(rt - eye, "fro") / np.sqrt(d))
        if res > worst:
            worst = res
    return worst


def find_bridge_edges(graph: TransportGraph) -> list[tuple[int, int]]:
    """Return sorted cut-edges (bridges) that lie on zero cycles (locally b_1 = 0).

    Flipping a bridge edge is mathematically indistinguishable from a local gauge change.
    """
    n = graph.num_nodes
    adj = [graph.neighbors(u) for u in range(n)]
    disc = [-1] * n
    low = [0] * n
    parent = [-1] * n
    bridges: list[tuple[int, int]] = []
    timer = 0

    for root in range(n):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = timer
        timer += 1
        stack: list[tuple[int, int]] = [(root, 0)]
        while stack:
            u, idx = stack[-1]
            if idx < len(adj[u]):
                v = adj[u][idx]
                stack[-1] = (u, idx + 1)
                if disc[v] == -1:
                    parent[v] = u
                    disc[v] = low[v] = timer
                    timer += 1
                    stack.append((v, 0))
                elif v != parent[u]:
                    low[u] = min(low[u], disc[v])
            else:
                stack.pop()
                p = parent[u]
                if p != -1:
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        bridges.append((p, u) if p < u else (u, p))
    bridges.sort()
    return bridges


def spanning_anchor_refs(graph: TransportGraph, root: int = 0) -> dict[tuple[int, int], np.ndarray]:
    """Build a minimal spanning-forest set of edge anchors pinning every node frame globally."""
    n = graph.num_nodes
    adj = [graph.neighbors(u) for u in range(n)]
    visited = [False] * n
    refs: dict[tuple[int, int], np.ndarray] = {}
    order = [root] + [i for i in range(n) if i != root]
    for start in order:
        if visited[start]:
            continue
        visited[start] = True
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    key = (u, v) if u < v else (v, u)
                    refs[key] = graph.get_transport(key[0], key[1]).copy()
                    queue.append(v)
    return refs


def wilson_holonomy(graph: TransportGraph, cycle: tuple[int, ...]) -> tuple[np.ndarray, float, float, float]:
    """Compute Wilson loop matrix and invariants around cycle (v_0, v_1, ..., v_{k-1}).

    Returns (W, trace_holonomy, frobenius_holonomy, max_eig_angle_rad).
    For orthogonal W in O(d):
      trace_holonomy = 1 - Tr(W)/d == (1/(2d)) ||W - I||_F^2 in [0, 2].
    For non-orthogonal W in GL(d), frobenius_holonomy = ||W - I||_F / (2*sqrt(d))
    remains strictly positive whenever W != I even if Tr(W)/d == 1.
    """
    d = graph.dim
    k = len(cycle)
    if k < 3:
        raise ValueError("Cycle must have length >= 3")
    w = np.eye(d, dtype=np.float64)
    for idx in range(k):
        u = cycle[idx]
        v = cycle[(idx + 1) % k]
        w = graph.get_transport(u, v) @ w
    trace_h = float(1.0 - np.trace(w) / d)
    frob_h = float(np.linalg.norm(w - np.eye(d, dtype=np.float64), "fro") / (2.0 * np.sqrt(d)))
    eigs = np.linalg.eigvals(w)
    max_angle = float(np.max(np.abs(np.angle(eigs)))) if eigs.size else 0.0
    return w, trace_h, frob_h, max_angle


def _canonical_cycle(cycle: list[int]) -> tuple[int, ...]:
    """Canonicalize an undirected cycle up to cyclic shift and reversal."""
    n = len(cycle)
    fwd = tuple(cycle)
    rev = tuple(reversed(cycle))
    best = min(
        [fwd[i:] + fwd[:i] for i in range(n)] + [rev[i:] + rev[:i] for i in range(n)]
    )
    return best


def extract_fundamental_cycles(graph: TransportGraph) -> tuple[list[tuple[int, ...]], int, int]:
    """Extract a fundamental cycle basis via BFS spanning forest.

    Returns (cycles, num_components, betti_1).
    """
    n = graph.num_nodes
    adj = [graph.neighbors(u) for u in range(n)]
    visited = [False] * n
    parent = [-1] * n
    depth = [0] * n
    tree_edges: set[tuple[int, int]] = set()
    components = 0

    for root in range(n):
        if visited[root]:
            continue
        components += 1
        visited[root] = True
        queue = deque([root])
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    parent[v] = u
                    depth[v] = depth[u] + 1
                    key = (u, v) if u < v else (v, u)
                    tree_edges.add(key)
                    queue.append(v)

    cycles: list[tuple[int, ...]] = []
    for u, v in graph.edges():
        if (u, v) in tree_edges:
            continue
        # Lift u and v up to their LCA in the BFS tree
        path_u: list[int] = [u]
        path_v: list[int] = [v]
        cu, cv = u, v
        while depth[cu] > depth[cv]:
            cu = parent[cu]
            path_u.append(cu)
        while depth[cv] > depth[cu]:
            cv = parent[cv]
            path_v.append(cv)
        while cu != cv:
            cu = parent[cu]
            cv = parent[cv]
            path_u.append(cu)
            path_v.append(cv)
        # Join u -> ... -> lca -> ... -> v -> u
        cyc = path_u + list(reversed(path_v[:-1]))
        if len(cyc) >= 3:
            cycles.append(_canonical_cycle(cyc))

    betti_1 = len(graph.edges()) - n + components
    return cycles, components, betti_1


def enumerate_short_plaquettes(
    graph: TransportGraph, max_len: int = 4, max_plaquettes: int = 400
) -> list[tuple[int, ...]]:
    """Enumerate unique simple triangles (and 4-cycles if needed) for syndrome localization."""
    adj = [set(graph.neighbors(u)) for u in range(graph.num_nodes)]
    found: set[tuple[int, ...]] = set()
    # Triangles
    for u in range(graph.num_nodes):
        nbrs_u = sorted(x for x in adj[u] if x > u)
        for v in nbrs_u:
            common = adj[u].intersection(adj[v])
            for w in sorted(x for x in common if x > v):
                found.add(_canonical_cycle([u, v, w]))
                if len(found) >= max_plaquettes:
                    return sorted(found)
    # 4-cycles for sparser graphs (e.g. grid / Watts-Strogatz)
    if max_len >= 4 and len(found) < max_plaquettes:
        for u, v in graph.edges():
            for a in sorted(adj[u]):
                if a == v:
                    continue
                for b in sorted(adj[v]):
                    if b == u or b == a:
                        continue
                    if b in adj[a]:
                        found.add(_canonical_cycle([u, a, b, v]))
                        if len(found) >= max_plaquettes:
                            return sorted(found)
    return sorted(found)


def connection_laplacian(graph: TransportGraph) -> np.ndarray:
    """Assemble the symmetric PSD sheaf Connection Laplacian L_F of shape (n*d, n*d).

    For any stacked section x = [x_0; ...; x_{n-1}],
      x^T L_F x = sum_{(u,v) in E} w_{uv} ||U_{u->v} x_u - x_v||_2^2.
    """
    n, d = graph.num_nodes, graph.dim
    lap = np.zeros((n * d, n * d), dtype=np.float64)
    eye = np.eye(d, dtype=np.float64)
    for u, v in graph.edges():
        w = graph.weight(u, v)
        u_uv = graph.get_transport(u, v)
        lap[u * d : (u + 1) * d, u * d : (u + 1) * d] += w * eye
        lap[v * d : (v + 1) * d, v * d : (v + 1) * d] += w * eye
        lap[v * d : (v + 1) * d, u * d : (u + 1) * d] -= w * u_uv
        lap[u * d : (u + 1) * d, v * d : (v + 1) * d] -= w * u_uv.T
    return 0.5 * (lap + lap.T)


def calibrate_holonomy_threshold(
    dim: int,
    cycle_len: int,
    noise_sigma: float,
    *,
    base_tol: float = 1e-6,
    safety_factor: float = 4.5,
) -> float:
    """Noise-calibrated trace holonomy threshold.

    Under Lie-algebra skew perturbation U' = exp(A) U with ||A||_F ~ sigma,
    the expected trace defect around a length-k cycle is:
      E[1 - Tr(W)/d] ~ k * sigma^2 / (2 * d).
    We set a conservative upper cutoff accounting for heavy-tail fluctuations.
    """
    if noise_sigma <= 0.0:
        return base_tol
    expected_null = cycle_len * (noise_sigma ** 2) / (2.0 * dim)
    return max(base_tol, safety_factor * expected_null)


class WilsonGate:
    """Gauge-invariant non-Abelian holonomy and sheaf-curvature verifier."""

    def __init__(
        self,
        *,
        base_holonomy_tol: float = 1e-6,
        orthogonality_tol: float = 1e-6,
        anchor_tol: float = 1e-6,
        max_plaquette_len: int = 4,
        max_plaquettes: int = 400,
        noise_safety_factor: float = 4.5,
    ) -> None:
        self.base_holonomy_tol = base_holonomy_tol
        self.orthogonality_tol = orthogonality_tol
        self.anchor_tol = anchor_tol
        self.max_plaquette_len = max_plaquette_len
        self.max_plaquettes = max_plaquettes
        self.noise_safety_factor = noise_safety_factor

    def inspect(
        self,
        graph: TransportGraph,
        *,
        noise_sigma: float = 0.0,
        anchor_refs: dict[tuple[int, int], np.ndarray] | None = None,
        allow_repair_verdict: bool = True,
        require_global_anchor: bool = False,
    ) -> WilsonReport:
        """Inspect transport graph for curvature, non-orthogonality, and anchor shifts."""
        n, d = graph.num_nodes, graph.dim
        edges = graph.edges()
        notes: list[str] = []

        # Step 1: Orthogonality & pairwise backtrack check (catches GL(d) trace-cancellation)
        edge_orth: dict[tuple[int, int], float] = {}
        non_orth_edges: list[tuple[int, int]] = []
        max_orth = 0.0
        for u, v in edges:
            d_fwd = orthogonality_defect(graph.get_transport(u, v))
            d_rev = orthogonality_defect(graph.get_transport(v, u))
            # Check asymmetric backtrack U_{v->u} U_{u->v} = I using operator + Frobenius norm
            rt = graph.get_transport(v, u) @ graph.get_transport(u, v)
            rt_err = rt - np.eye(d)
            d_rt = max(float(np.linalg.norm(rt_err, "fro") / np.sqrt(d)), float(np.linalg.norm(rt_err, 2)))
            defect = max(d_fwd, d_rev, d_rt)
            edge_orth[(u, v)] = defect
            if defect > max_orth:
                max_orth = defect
            if defect > self.orthogonality_tol + 3.0 * noise_sigma:
                non_orth_edges.append((u, v))

        # Step 2: Optional exogenous pinned anchor checks (closes flat-gauge uniform hijack)
        anchor_violations: list[dict[str, Any]] = []
        anchored_set: set[int] = set()
        if anchor_refs:
            for (u, v), ref_mat in sorted(anchor_refs.items()):
                if (u, v) not in graph._edges and (v, u) not in graph._edges:
                    continue
                anchored_set.add(u)
                anchored_set.add(v)
                obs = graph.get_transport(u, v)
                ref = np.asarray(ref_mat, dtype=np.float64)
                diff_err = obs - ref
                diff = max(
                    float(np.linalg.norm(diff_err, "fro") / (2.0 * np.sqrt(d))),
                    float(np.linalg.norm(diff_err, 2) / 2.0),
                )
                if diff > self.anchor_tol + 2.0 * noise_sigma:
                    anchor_violations.append({"edge": [u, v], "diff": diff})
        anchored_nodes = sorted(anchored_set)
        unanchored_nodes = [i for i in range(n) if i not in anchored_set]
        if anchor_refs and unanchored_nodes:
            notes.append(
                f"Partial anchor coverage: nodes {unanchored_nodes} are unpinned; a joint flat-gauge flip across unanchored nodes preserves both holonomy and pinned edges. Use spanning_anchor_refs() for global pinning."
            )

        # Step 3: Fundamental cycles, short plaquettes, and bridge (cut-edge) detection
        fund_cycles, num_components, betti_1 = extract_fundamental_cycles(graph)
        bridge_edges = find_bridge_edges(graph)
        if bridge_edges and betti_1 > 0:
            notes.append(
                f"Detected {len(bridge_edges)} bridge edge(s) outside all cycles; flips on bridge edges are gauge-equivalent to clean."
            )
        plaquettes = enumerate_short_plaquettes(
            graph, max_len=self.max_plaquette_len, max_plaquettes=self.max_plaquettes
        )
        # Ensure every fundamental cycle is checked alongside short plaquettes
        check_cycles = list(dict.fromkeys(plaquettes + fund_cycles))

        # Step 4: Connection Laplacian bottom-d spectrum
        lap = connection_laplacian(graph)
        evals = np.linalg.eigvalsh(lap)
        mean_deg = (2.0 * len(edges) / n) if n > 0 else 1.0
        scale = max(mean_deg, 1e-12)
        lam_0 = float(max(0.0, evals[0]) / scale)
        lam_d = float(max(0.0, evals[min(d - 1, len(evals) - 1)]) / scale)
        bottom_d_mean = float(np.mean(np.maximum(0.0, evals[:d])) / scale)

        # Step 5: Compute Wilson loop invariants on every checked cycle
        avg_len = int(round(np.mean([len(c) for c in check_cycles]))) if check_cycles else 3
        threshold = calibrate_holonomy_threshold(
            d,
            max(3, avg_len),
            noise_sigma,
            base_tol=self.base_holonomy_tol,
            safety_factor=self.noise_safety_factor,
        )

        trace_hols: list[float] = []
        frob_hols: list[float] = []
        max_angle = 0.0
        frustrated_cycles: list[dict[str, Any]] = []
        edge_to_hols: dict[tuple[int, int], list[float]] = {e: [] for e in edges}
        edge_to_frust: dict[tuple[int, int], int] = {e: 0 for e in edges}

        for cyc in check_cycles:
            _, t_h, f_h, ang = wilson_holonomy(graph, cyc)
            cyc_thresh = calibrate_holonomy_threshold(
                d,
                len(cyc),
                noise_sigma,
                base_tol=self.base_holonomy_tol,
                safety_factor=self.noise_safety_factor,
            )
            trace_hols.append(t_h)
            frob_hols.append(f_h)
            if ang > max_angle:
                max_angle = ang
            is_frust = (t_h > cyc_thresh) or (f_h > np.sqrt(max(0.0, cyc_thresh) * 0.5 + 1e-15))
            if is_frust:
                frustrated_cycles.append(
                    {
                        "cycle": list(cyc),
                        "trace_holonomy": round(t_h, 12),
                        "frobenius_holonomy": round(f_h, 12),
                        "max_eig_angle_rad": round(ang, 12),
                    }
                )
            for idx in range(len(cyc)):
                a = cyc[idx]
                b = cyc[(idx + 1) % len(cyc)]
                key = (a, b) if a < b else (b, a)
                if key in edge_to_hols:
                    edge_to_hols[key].append(max(t_h, f_h) if non_orth_edges else t_h)
                    if is_frust:
                        edge_to_frust[key] += 1

        max_trace_h = max(trace_hols) if trace_hols else 0.0
        mean_trace_h = float(np.mean(trace_hols)) if trace_hols else 0.0
        max_frob_h = max(frob_hols) if frob_hols else 0.0

        # Step 6: Edge syndrome localization (median + frustrated fraction + max tie-break)
        # Clean edges sharing 1 triangle with a single corrupted edge have small median holonomy
        # on graphs with >= 2 triangles per edge (e.g. K_4+), while corrupted edges have high
        # frustrated fraction and high median holonomy.
        edge_reports: list[EdgeReport] = []
        for e in edges:
            vals = edge_to_hols[e]
            pcnt = len(vals)
            fcnt = edge_to_frust[e]
            ffrac = (fcnt / pcnt) if pcnt > 0 else 0.0
            med = float(np.median(vals)) if vals else 0.0
            mx = float(np.max(vals)) if vals else 0.0
            # Combine frustrated fraction, median holonomy, and orthogonality defect
            score = ffrac * 1.0 + med * 2.0 + edge_orth[e] * 5.0
            edge_reports.append(
                EdgeReport(
                    edge=e,
                    orthogonality_defect=edge_orth[e],
                    plaquette_count=pcnt,
                    frustrated_plaquette_count=fcnt,
                    frustrated_fraction=ffrac,
                    median_holonomy=med,
                    max_holonomy=mx,
                    syndrome_score=score,
                )
            )
        edge_reports.sort(key=lambda er: (-er.syndrome_score, -er.frustrated_fraction, -er.median_holonomy, er.edge))
        ranked_suspects = [er.edge for er in edge_reports if er.frustrated_plaquette_count > 0 or er.orthogonality_defect > self.orthogonality_tol]

        # Step 7: Fail-closed verdict hierarchy
        if non_orth_edges:
            verdict = "HALT_NON_ORTHOGONAL"
            notes.append("Non-orthogonal transport or asymmetric backtrack detected; trace-only holonomy is insufficient.")
        elif anchor_violations:
            verdict = "HALT_ANCHOR_SHIFT"
            notes.append("Exogenous pinned anchor disagreed with observed transport despite local gauge frames.")
        elif require_global_anchor and unanchored_nodes:
            verdict = "HALT_PARTIAL_ANCHOR"
            notes.append("Global anchor coverage was required but some nodes remain unpinned.")
        elif betti_1 == 0:
            verdict = "UNVERIFIABLE_ACYCLIC"
            notes.append("Graph has Betti-1 = 0 (no cycles). Gauge-invariant exterior verification requires >= 1 closing chord.")
        elif frustrated_cycles:
            # Distinguish localizable sparse fault vs widespread curvature
            max_ffrac = max((er.frustrated_fraction for er in edge_reports), default=0.0)
            min_clean_edges = sum(1 for er in edge_reports if er.frustrated_fraction < 0.5)
            if allow_repair_verdict and max_ffrac >= 0.75 and min_clean_edges >= max(1, len(edges) // 2):
                verdict = "LOCALIZE_REPAIR"
                notes.append("Sparse curvature syndrome detected; top-ranked edge(s) isolated by plaquette intersection.")
            else:
                verdict = "HALT_CURVATURE"
                notes.append("Non-integrable holonomy curvature across multiple cycles; no global consistent section exists.")
        else:
            verdict = "ALLOW_FLAT"

        return WilsonReport(
            verdict=verdict,
            num_nodes=n,
            num_edges=len(edges),
            num_components=num_components,
            betti_1=betti_1,
            dim=d,
            num_cycles_checked=len(check_cycles),
            num_plaquettes_checked=len(plaquettes),
            max_trace_holonomy=max_trace_h,
            mean_trace_holonomy=mean_trace_h,
            max_frobenius_holonomy=max_frob_h,
            max_cycle_angle_rad=max_angle,
            lambda_0=lam_0,
            lambda_d_minus_1=lam_d,
            bottom_d_laplacian_mean=bottom_d_mean,
            max_orthogonality_defect=max_orth,
            non_orthogonal_edges=non_orth_edges,
            bridge_edges=bridge_edges,
            anchored_nodes=anchored_nodes,
            unanchored_nodes=unanchored_nodes,
            anchor_violations=anchor_violations,
            frustrated_cycles=frustrated_cycles,
            edge_reports=edge_reports,
            ranked_suspect_edges=ranked_suspects,
            threshold_used=threshold,
            noise_sigma=noise_sigma,
            notes=notes,
        )

    def repair_edge_from_triangles(
        self,
        graph: TransportGraph,
        edge: tuple[int, int],
        *,
        min_singular_value: float = 1e-6,
        max_dispersion: float = 0.25,
    ) -> tuple[np.ndarray | None, float]:
        """Reconstruct edge U_{u->v} via orthogonal Procrustes mean over 2-hop paths u->w->v.

        Fails closed (returns (None, dispersion)) if no 2-hop witness exists, if witness
        paths cancel to a degenerate singular matrix (s_min < min_singular_value), or if
        inter-path dispersion exceeds max_dispersion (e.g. antipodal +I / -I conflict).
        """
        u, v = edge if edge[0] < edge[1] else (edge[1], edge[0])
        nbrs_u = set(graph.neighbors(u))
        nbrs_v = set(graph.neighbors(v))
        witnesses = sorted(nbrs_u.intersection(nbrs_v))
        if not witnesses:
            return None, float("inf")
        estimates = [graph.get_transport(w, v) @ graph.get_transport(u, w) for w in witnesses]
        # Geometric projection onto O(d) via polar SVD of the arithmetic mean (exact when coherent)
        mean_mat = np.mean(np.stack(estimates, axis=0), axis=0)
        u_svd, s_vals, vt_svd = np.linalg.svd(mean_mat, full_matrices=False)
        d = graph.dim
        if float(np.min(s_vals)) < min_singular_value:
            # Degenerate or antipodal witness cancellation; never emit arbitrary SVD basis
            return None, 1.0
        proj = u_svd @ vt_svd
        disp = float(
            np.mean([1.0 - np.trace(proj.T @ est) / d for est in estimates])
        )
        if disp > max_dispersion:
            return None, disp
        return proj, disp
