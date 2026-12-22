"""8-silo domain-exclusive classifier and strict 4-way Swanson bridge miner.

Extracts structural operator signatures (State X, Invariant I, Collapse Mode P,
Stabilizer U) and mines cross-silo bridges subject to four zero-overlap gates:
  1. Disjoint exclusive silos (silo_a != silo_b, neither None)
  2. Zero shared authors
  3. Zero shared sessions
  4. Zero existing lineage edges
  5. lexical_jaccard <= 0.14
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from discovery.silo_harvester import FindingRecord, LineageEdge, PaperRecord, VectorMatrix

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "been", "have", "has", "had", "not", "but", "can", "will", "would", "could",
        "should", "into", "over", "under", "between", "through", "about", "using",
        "use", "used", "based", "via", "per", "all", "any", "each", "both", "more",
        "most", "than", "then", "also", "only", "such", "when", "where", "which",
        "while", "who", "whom", "whose", "their", "there", "these", "those", "its",
        "our", "your", "one", "two", "three", "new", "show", "shows", "paper", "study",
        "method", "approach", "results", "result", "model", "models", "data", "system",
        "systems", "time", "state", "problem", "solution", "analysis",
    }
)

# Eight domain-exclusive silos aligned to RG-OMEGA-SPEC-1.0.
DEFAULT_SILOS: dict[str, dict[str, tuple[str, ...]]] = {
    "S1_PHYSICS_QUANTUM": {
        "arxiv": ("hep-th", "quant-ph"),
        "keywords": (
            "qubit", "stabilizer", "syndrome", "clifford", "entanglement", "decoherence",
            "pauli", "ancilla", "fidelity", "quantum", "hamiltonian", "hilbert", "anyon",
            "kraus", "lindblad", "de sitter", "ads/cft", "black hole", "m-theory",
        ),
    },
    "S2_COND_MAT": {
        "arxiv": ("cond-mat.stat-mech", "cond-mat.dis-nn"),
        "keywords": (
            "ising", "spin glass", "replica", "boltzmann", "partition function", "percolation",
            "renormalization", "gibbs", "ergodic", "metastable", "annealing", "free energy",
            "phase transition", "criticality", "susceptibility", "disordered",
        ),
    },
    "S3_NONLINEAR": {
        "arxiv": ("nlin.CD", "nlin.AO"),
        "keywords": (
            "lyapunov", "attractor", "bifurcation", "chaos", "soliton", "synchronization",
            "kuramoto", "hurst", "fractal", "ergodicity", "limit cycle", "poincare",
            "oscillator", "dynamical system", "turbulence",
        ),
    },
    "S4_BIO_NEURO": {
        "arxiv": ("q-bio.MN", "q-bio.NC"),
        "keywords": (
            "neuron", "synaptic", "cortical", "transcriptome", "single-cell", "gene regulatory",
            "morphogen", "spike train", "plasticity", "proteomic", "homeostasis", "hippocampal",
            "connectome", "biomarker", "metabolic",
        ),
    },
    "S5_FINANCE": {
        "arxiv": ("q-fin.RM", "q-fin.ST"),
        "keywords": (
            "volatility", "order book", "microstructure", "drawdown", "var", "cvar",
            "portfolio", "sharpe", "arbitrage", "liquidity", "tail risk", "contagion",
            "covariance matrix", "fx", "vix", "option pricing",
        ),
    },
    "S6_PROB_LOGIC": {
        "arxiv": ("math.PR", "math.LO"),
        "keywords": (
            "martingale", "markov", "ergodic theorem", "brownian", "concentration inequality",
            "borel", "godel", "tarski", "smt", "sat", "lean", "coq", "unsat", "hoare",
            "soundness", "completeness", "non-identifiability", "selection bias",
        ),
    },
    "S7_SYSTEMS_SEC_INFO": {
        "arxiv": ("cs.OS", "cs.CR", "cs.IT"),
        "keywords": (
            "cache", "eviction", "belady", "lru", "lfu", "kernel", "scheduler", "wal",
            "ed25519", "merkle", "signature", "commitment", "tamper", "attestation",
            "shannon", "rate distortion", "channel capacity", "ldpc", "codeword", "nullspace",
        ),
    },
    "S8_AI_ML": {
        "arxiv": ("cs.AI", "cs.LG"),
        "keywords": (
            "transformer", "rlvr", "rlhf", "diffusion", "llm", "embedding", "gradient descent",
            "overfitting", "generalization", "agent", "prompt", "attention head", "kv cache",
            "fine-tuning", "representation collapse", "benchmark",
        ),
    },
}

_OPERATOR_PATTERNS: dict[str, tuple[tuple[str, str], ...]] = {
    "state_x": (
        ("bounded_buffer", r"\b(cache|buffer|queue|window|memory|capacity|budget)\b"),
        ("graph_network", r"\b(graph|node|edge|network|topology|lattice|mesh|tree)\b"),
        ("vector_subspace", r"\b(subspace|nullspace|kernel|vector|matrix|eigen|orthogonal|rank)\b"),
        ("belief_distribution", r"\b(distribution|posterior|prior|belief|entropy|probability|density)\b"),
        ("state_machine", r"\b(automaton|transition|trace|log|ledger|replica|state)\b"),
    ),
    "invariant_i": (
        ("monotonicity", r"\b(monoton\w*|non-decreasing|non-increasing|submodular|supermodular)\b"),
        ("conservation", r"\b(conserv\w*|norm|mass|energy|invariant|checksum|budget)\b"),
        ("orthogonality", r"\b(orthogon\w*|uncorrelat\w*|independent|disjoint|zero-overlap|nullspace)\b"),
        ("liveness_safety", r"\b(safety|liveness|soundness|linearizab\w*|quorum|consensus)\b"),
        ("bounded_error", r"\b(lyapunov|regret|lipschitz|contraction|error bound|distortion|residual)\b"),
    ),
    "collapse_mode_p": (
        ("thrashing_eviction", r"\b(thrash\w*|evict\w*|miss|overflow|saturation|congestion|starvation)\b"),
        ("correlated_failure", r"\b(correlat\w*|blind spot|common-mode|cascade|decoherence|drift)\b"),
        ("tamper_forgery", r"\b(tamper\w*|forg\w*|equivocat\w*|byzantine|adversar\w*|injection|replay)\b"),
        ("oscillation_instability", r"\b(oscillat\w*|diverge\w*|instabil\w*|blow-up|metastab\w*|deadlock)\b"),
        ("information_loss", r"\b(aliasing|collision|hallucinat\w*|truncat\w*|leakage|bias|collapse)\b"),
    ),
    "stabilizer_u": (
        ("gating_projection", r"\b(gate|gating|project\w*|filter|mask|nullspace|orthogonalize|prune)\b"),
        ("adaptive_weighting", r"\b(weight\w*|fibonacci|decay|anneal\w*|damp\w*|discount\w*|reweight)\b"),
        ("cryptographic_seal", r"\b(merkle|signature|ed25519|commit\w*|hash|attest\w*|verify)\b"),
        ("feedback_control", r"\b(feedback|controller|lyapunov|kalman|threshold|hysteresis|barrier)\b"),
        ("formal_verification", r"\b(z3|smt|unsat|proof|invariant check|refinement|contract)\b"),
    ),
}


@dataclass(frozen=True)
class OperatorSignature:
    """Formal operator quadruple (State X, Invariant I, Collapse Mode P, Stabilizer U)."""

    state_x: tuple[str, ...]
    invariant_i: tuple[str, ...]
    collapse_mode_p: tuple[str, ...]
    stabilizer_u: tuple[str, ...]

    def all_tags(self) -> frozenset[str]:
        return frozenset(
            [*(f"X:{t}" for t in self.state_x), *(f"I:{t}" for t in self.invariant_i),
             *(f"P:{t}" for t in self.collapse_mode_p), *(f"U:{t}" for t in self.stabilizer_u)]
        )

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "state_x": list(self.state_x),
            "invariant_i": list(self.invariant_i),
            "collapse_mode_p": list(self.collapse_mode_p),
            "stabilizer_u": list(self.stabilizer_u),
        }


@dataclass(frozen=True)
class SiloNode:
    """Unified node representing a finding or paper placed in a single exclusive silo."""

    node_id: str
    node_type: str  # "finding" | "paper"
    silo: str
    text: str
    title: str
    tokens: frozenset[str]
    authors: frozenset[str]
    sessions: frozenset[str]
    linked_ids: frozenset[str]
    operators: OperatorSignature


@dataclass(frozen=True)
class SwansonBridge:
    """Verified cross-silo Swanson bridge with zero-overlap audit counters."""

    node_a_id: str
    node_b_id: str
    silo_a: str
    silo_b: str
    title_a: str
    title_b: str
    shared_authors: int
    shared_sessions: int
    lineage_edges: int
    lexical_jaccard: float
    operator_overlap: tuple[str, ...]
    operator_score: float
    operator_tuple_a: dict[str, list[str]]
    operator_tuple_b: dict[str, list[str]]
    embedding_cosine: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "bridge_id": f"{self.node_a_id}::{self.node_b_id}",
            "silo_pair": [self.silo_a, self.silo_b],
            "node_a_id": self.node_a_id,
            "node_b_id": self.node_b_id,
            "title_a": self.title_a,
            "title_b": self.title_b,
            "operator_tuple_a": self.operator_tuple_a,
            "operator_tuple_b": self.operator_tuple_b,
            "swanson_isolation": {
                "shared_authors": self.shared_authors,
                "shared_sessions": self.shared_sessions,
                "existing_lineage_edges": self.lineage_edges,
                "mutually_disjoint_silos": self.silo_a != self.silo_b,
            },
            "lexical_jaccard": round(self.lexical_jaccard, 6),
            "operator_overlap": list(self.operator_overlap),
            "bridge_score": round(self.operator_score, 6),
            "embedding_cosine": (
                round(self.embedding_cosine, 6) if self.embedding_cosine is not None else None
            ),
        }


def tokenize_content(text: str) -> frozenset[str]:
    """Extract normalized non-stopword alphanumeric tokens of length >= 3."""
    return frozenset(
        tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 3 and tok not in _STOPWORDS
    )


def lexical_jaccard(tokens_a: frozenset[str] | set[str], tokens_b: frozenset[str] | set[str]) -> float:
    """Compute Jaccard similarity over two token sets."""
    if not tokens_a and not tokens_b:
        return 0.0
    union = len(tokens_a | tokens_b)
    if union == 0:
        return 0.0
    return len(tokens_a & tokens_b) / union


def _normalize_author(name: str) -> str:
    return " ".join(name.lower().strip().split())


def _normalize_ref(ref: str) -> str:
    cleaned = ref.strip().lower()
    if cleaned.startswith("arxiv:"):
        cleaned = cleaned[len("arxiv:") :]
    return cleaned


def classify_silo(
    text: str,
    *,
    categories: Sequence[str] = (),
    silos: dict[str, dict[str, tuple[str, ...]]] | None = None,
) -> str | None:
    """Assign text/categories to a single domain-exclusive silo, or None if ambiguous."""
    registry = silos or DEFAULT_SILOS
    lowered_text = text.lower()
    cat_set = {c.strip() for c in categories if c.strip()}

    scores: dict[str, float] = {}
    for silo_name, spec in registry.items():
        score = 0.0
        for cat in spec.get("arxiv", ()):
            if cat in cat_set:
                score += 5.0
        for kw in spec.get("keywords", ()):
            if " " in kw or "-" in kw:
                if kw in lowered_text:
                    score += 1.5
            elif re.search(rf"\b{re.escape(kw)}\b", lowered_text):
                score += 1.0
        if score > 0.0:
            scores[silo_name] = score

    if not scores:
        return None
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def extract_operator_signature(text: str) -> OperatorSignature:
    """Extract structural (State X, Invariant I, Collapse Mode P, Stabilizer U) tags."""
    lowered = text.lower()
    extracted: dict[str, tuple[str, ...]] = {}
    for field_name, rules in _OPERATOR_PATTERNS.items():
        hits = tuple(tag for tag, pattern in rules if re.search(pattern, lowered))
        extracted[field_name] = hits
    return OperatorSignature(
        state_x=extracted["state_x"],
        invariant_i=extracted["invariant_i"],
        collapse_mode_p=extracted["collapse_mode_p"],
        stabilizer_u=extracted["stabilizer_u"],
    )


def build_nodes(
    *,
    findings: Iterable[FindingRecord] = (),
    papers: Iterable[PaperRecord] = (),
    silos: dict[str, dict[str, tuple[str, ...]]] | None = None,
) -> list[SiloNode]:
    """Convert raw findings and papers into silo-classified SiloNode records."""
    nodes: list[SiloNode] = []

    for f in findings:
        silo = classify_silo(f.content, silos=silos)
        if silo is None:
            continue
        linked = {_normalize_ref(f.id)}
        for ref in f.derived_from:
            linked.add(_normalize_ref(ref))
        for ref in f.enables:
            linked.add(_normalize_ref(ref))
        for src in f.sources:
            if "arxiv.org/abs/" in src:
                linked.add(_normalize_ref(src.rsplit("/", 1)[-1]))
            elif src.lower().startswith("arxiv:"):
                linked.add(_normalize_ref(src))
        sessions = frozenset([f.session_id]) if f.session_id else frozenset()
        authors = frozenset(_normalize_author(a) for a in f.authors if _normalize_author(a))
        nodes.append(
            SiloNode(
                node_id=f.id,
                node_type="finding",
                silo=silo,
                text=f.content,
                title=f.content[:96].replace("\n", " ").strip(),
                tokens=tokenize_content(f.content),
                authors=authors,
                sessions=sessions,
                linked_ids=frozenset(linked),
                operators=extract_operator_signature(f.content),
            )
        )

    for p in papers:
        combined = f"{p.title}\n{p.abstract}".strip()
        if not combined:
            continue
        silo = p.silo_hint if (p.silo_hint and (silos is None or p.silo_hint in silos)) else None
        if silo is None:
            silo = classify_silo(combined, categories=p.categories, silos=silos)
        if silo is None:
            continue
        authors = frozenset(_normalize_author(a) for a in p.authors if _normalize_author(a))
        sessions = frozenset(s for s in p.session_ids if s)
        nodes.append(
            SiloNode(
                node_id=p.paper_id,
                node_type="paper",
                silo=silo,
                text=combined,
                title=p.title[:120].strip() or p.paper_id,
                tokens=tokenize_content(combined),
                authors=authors,
                sessions=sessions,
                linked_ids=frozenset({_normalize_ref(p.paper_id)}),
                operators=extract_operator_signature(combined),
            )
        )

    return nodes


def build_lineage_adjacency(
    edges: Iterable[LineageEdge],
    nodes: Iterable[SiloNode] = (),
) -> dict[str, set[str]]:
    """Build undirected adjacency map over normalized node and linked IDs."""
    adj: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        src = _normalize_ref(edge.source_id)
        dst = _normalize_ref(edge.target_id)
        if not src or not dst or src == dst:
            continue
        adj[src].add(dst)
        adj[dst].add(src)
    for node in nodes:
        nid = _normalize_ref(node.node_id)
        for ref in node.linked_ids:
            if ref and ref != nid:
                adj[nid].add(ref)
                adj[ref].add(nid)
    return adj


def _lineage_edge_count(node_a: SiloNode, node_b: SiloNode, adj: dict[str, set[str]]) -> int:
    refs_a = node_a.linked_ids | {_normalize_ref(node_a.node_id)}
    refs_b = node_b.linked_ids | {_normalize_ref(node_b.node_id)}
    if refs_a & refs_b:
        return len(refs_a & refs_b)
    hits = 0
    for ra in refs_a:
        neighbors = adj.get(ra)
        if neighbors:
            hits += len(neighbors & refs_b)
    return hits


def mine_swanson_bridges(
    nodes: Sequence[SiloNode],
    lineage_edges: Iterable[LineageEdge] = (),
    *,
    max_jaccard: float = 0.14,
    min_operator_overlap: int = 1,
    top_k: int = 50,
    vectors: VectorMatrix | None = None,
) -> list[SwansonBridge]:
    """Mine cross-silo bridges enforcing strict 4-way zero-overlap constraints."""
    adj = build_lineage_adjacency(lineage_edges, nodes)
    bridges: list[SwansonBridge] = []

    by_silo: dict[str, list[SiloNode]] = defaultdict(list)
    for node in nodes:
        by_silo[node.silo].append(node)

    silo_names = sorted(by_silo.keys())
    for i, silo_a in enumerate(silo_names):
        group_a = by_silo[silo_a]
        for silo_b in silo_names[i + 1 :]:
            group_b = by_silo[silo_b]
            for na in group_a:
                tags_a = na.operators.all_tags()
                if not tags_a:
                    continue
                for nb in group_b:
                    tags_b = nb.operators.all_tags()
                    if not tags_b:
                        continue
                    shared_ops = sorted(tags_a & tags_b)
                    if len(shared_ops) < min_operator_overlap:
                        continue

                    shared_authors = len(na.authors & nb.authors)
                    if shared_authors != 0:
                        continue
                    shared_sessions = len(na.sessions & nb.sessions)
                    if shared_sessions != 0:
                        continue
                    edge_hits = _lineage_edge_count(na, nb, adj)
                    if edge_hits != 0:
                        continue

                    jaccard = lexical_jaccard(na.tokens, nb.tokens)
                    if jaccard > max_jaccard:
                        continue

                    op_union = len(tags_a | tags_b)
                    op_score = len(shared_ops) / op_union if op_union else 0.0
                    emb_cos: float | None = None
                    if vectors is not None and na.node_type == "finding" and nb.node_type == "finding":
                        emb_cos = vectors.cosine(na.node_id, nb.node_id)

                    bridges.append(
                        SwansonBridge(
                            node_a_id=na.node_id,
                            node_b_id=nb.node_id,
                            silo_a=na.silo,
                            silo_b=nb.silo,
                            title_a=na.title,
                            title_b=nb.title,
                            shared_authors=shared_authors,
                            shared_sessions=shared_sessions,
                            lineage_edges=edge_hits,
                            lexical_jaccard=jaccard,
                            operator_overlap=tuple(shared_ops),
                            operator_score=op_score,
                            operator_tuple_a=na.operators.to_dict(),
                            operator_tuple_b=nb.operators.to_dict(),
                            embedding_cosine=emb_cos,
                        )
                    )

    bridges.sort(
        key=lambda b: (b.operator_score, len(b.operator_overlap), -b.lexical_jaccard),
        reverse=True,
    )
    return bridges[:top_k]
