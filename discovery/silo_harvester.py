"""Read-only harvester for local SQLite corpora, raw vec0 float32 chunks, and arXiv silos.

Reads antigravity.db in strict SQLite read-only URI mode and extracts float32
embeddings directly from vec_findings_vector_chunks00 using NumPy with zero
dependency on the sqlite-vec loadable extension.
"""

from __future__ import annotations

import json
import sqlite3
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_DB_PATH = Path.home() / ".agent-core" / "storage" / "antigravity.db"
DEFAULT_VEC_DB_PATH = Path.home() / ".agent-core" / "storage" / "antigravity_vec.db"
ARXIV_API_ENDPOINT = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

DEFAULT_ARXIV_QUERIES: dict[str, str] = {
    "S1_PHYSICS_QUANTUM": "cat:hep-th OR cat:quant-ph",
    "S2_COND_MAT": "cat:cond-mat.stat-mech OR cat:cond-mat.dis-nn",
    "S3_NONLINEAR": "cat:nlin.CD OR cat:nlin.AO",
    "S4_BIO_NEURO": "cat:q-bio.MN OR cat:q-bio.NC",
    "S5_FINANCE": "cat:q-fin.RM OR cat:q-fin.ST",
    "S6_PROB_LOGIC": "cat:math.PR OR cat:math.LO",
    "S7_SYSTEMS_SEC_INFO": "cat:cs.OS OR cat:cs.CR OR cat:cs.IT",
    "S8_AI_ML": "cat:cs.AI OR cat:cs.LG",
}


@dataclass(frozen=True)
class FindingRecord:
    """Normalized finding extracted from antigravity.db."""

    id: str
    session_id: str | None
    content: str
    finding_type: str
    confidence: float | None
    derived_from: tuple[str, ...]
    enables: tuple[str, ...]
    sources: tuple[str, ...]
    authors: tuple[str, ...]
    project: str | None
    created_at: str | None


@dataclass(frozen=True)
class PaperRecord:
    """Normalized paper record from local DB or live export.arxiv.org API."""

    paper_id: str
    title: str
    authors: tuple[str, ...]
    abstract: str
    url: str
    categories: tuple[str, ...] = ()
    session_ids: tuple[str, ...] = ()
    silo_hint: str | None = None
    source: str = "local"


@dataclass(frozen=True)
class LineageEdge:
    """Directed edge from the lineage table."""

    source_type: str
    source_id: str
    target_type: str
    target_id: str
    relation: str
    weight: float = 1.0


@dataclass
class VectorMatrix:
    """Dense float32 embedding matrix decoded from vec_findings_vector_chunks00."""

    finding_ids: list[str]
    vectors: np.ndarray  # shape (N, dim), dtype float32
    dim: int
    embedding_model: str | None = None
    _id_to_index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._id_to_index = {fid: idx for idx, fid in enumerate(self.finding_ids)}

    def get(self, finding_id: str) -> np.ndarray | None:
        idx = self._id_to_index.get(finding_id)
        if idx is None:
            return None
        return self.vectors[idx]

    def cosine(self, finding_a: str, finding_b: str) -> float | None:
        va = self.get(finding_a)
        vb = self.get(finding_b)
        if va is None or vb is None:
            return None
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom == 0.0:
            return None
        return float(np.dot(va, vb) / denom)


@dataclass
class HarvestResult:
    """Combined read-only harvest output."""

    findings: list[FindingRecord]
    papers: list[PaperRecord]
    lineage_edges: list[LineageEdge]
    vectors: VectorMatrix | None = None
    source_db: str | None = None
    source_vec_db: str | None = None
    arxiv_silos_fetched: list[str] = field(default_factory=list)


def open_sqlite_readonly(path: str | Path) -> sqlite3.Connection:
    """Open an existing SQLite database strictly in read-only URI mode."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")
    quoted = urllib.parse.quote(str(resolved))
    conn = sqlite3.connect(f"file:{quoted}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_json_str_list(raw: Any) -> tuple[str, ...]:
    if raw is None or raw == "":
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(str(x).strip() for x in raw if str(x).strip())
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return ()
        if isinstance(parsed, list):
            return tuple(str(x).strip() for x in parsed if str(x).strip())
    return ()


def _parse_evidence_metadata(raw: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if raw is None or raw == "":
        return (), ()
    parsed: Any = raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return (), ()
    if not isinstance(parsed, dict):
        return (), ()
    sources = _parse_json_str_list(parsed.get("sources"))
    authors = _parse_json_str_list(parsed.get("authors"))
    return sources, authors


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def _is_bit_set(bitmap: bytes, offset: int) -> bool:
    byte_idx = offset >> 3
    if byte_idx >= len(bitmap):
        return False
    return bool(bitmap[byte_idx] & (1 << (offset & 7)))


def load_findings_vec_matrix(
    vec_db_path: str | Path,
    *,
    allowed_ids: set[str] | None = None,
) -> VectorMatrix:
    """Load float32 finding embeddings directly from vec_findings_vector_chunks00.

    Requires zero SQLite vec0 loadable extension. Reads the chunk metadata,
    validity bitmask, rowid mapping, and raw float32 BLOB buffers with NumPy.
    """
    conn = open_sqlite_readonly(vec_db_path)
    try:
        for req in (
            "finding_vectors",
            "vec_findings_chunks",
            "vec_findings_rowids",
            "vec_findings_vector_chunks00",
        ):
            if not _table_exists(conn, req):
                raise ValueError(f"Missing required vec0 shadow table: {req}")

        embedding_model: str | None = None
        dim: int | None = None
        if _table_exists(conn, "vec_index_meta"):
            meta = dict(conn.execute("SELECT key, value FROM vec_index_meta").fetchall())
            embedding_model = meta.get("embedding_model")
            raw_dim = meta.get("embedding_dim")
            if raw_dim is not None:
                dim = int(raw_dim)

        rowid_to_fid: dict[int, str] = {}
        for row in conn.execute("SELECT finding_id, vec_rowid FROM finding_vectors"):
            fid = str(row["finding_id"])
            if allowed_ids is not None and fid not in allowed_ids:
                continue
            vec_rowid = int(row["vec_rowid"])
            rowid_to_fid[vec_rowid] = fid

        if not rowid_to_fid:
            resolved_dim = dim or 1024
            return VectorMatrix(
                finding_ids=[],
                vectors=np.zeros((0, resolved_dim), dtype=np.float32),
                dim=resolved_dim,
                embedding_model=embedding_model,
            )

        chunk_blobs: dict[int, bytes] = {}
        for row in conn.execute("SELECT rowid, vectors FROM vec_findings_vector_chunks00"):
            chunk_blobs[int(row["rowid"])] = bytes(row["vectors"])

        chunk_validity: dict[int, tuple[int, bytes, bytes]] = {}
        for row in conn.execute(
            "SELECT chunk_id, size, validity, rowids FROM vec_findings_chunks"
        ):
            chunk_validity[int(row["chunk_id"])] = (
                int(row["size"]),
                bytes(row["validity"]),
                bytes(row["rowids"]),
            )

        if dim is None:
            for cid, blob in chunk_blobs.items():
                if cid in chunk_validity and chunk_validity[cid][0] > 0:
                    dim = len(blob) // (chunk_validity[cid][0] * 4)
                    break
        if dim is None or dim <= 0:
            raise ValueError("Unable to infer embedding dimension from vec_findings_vector_chunks00")

        chunk_arrays: dict[int, np.ndarray] = {}
        for cid, blob in chunk_blobs.items():
            float_count = len(blob) // 4
            if float_count % dim != 0:
                raise ValueError(
                    f"Chunk {cid} byte length {len(blob)} is not divisible by dim={dim} float32"
                )
            chunk_arrays[cid] = np.frombuffer(blob, dtype=np.float32).reshape(-1, dim)

        finding_ids: list[str] = []
        rows: list[np.ndarray] = []

        query = "SELECT rowid, chunk_id, chunk_offset FROM vec_findings_rowids ORDER BY rowid"
        for row in conn.execute(query):
            vec_rowid = int(row["rowid"])
            fid = rowid_to_fid.get(vec_rowid)
            if fid is None:
                continue
            cid = int(row["chunk_id"])
            offset = int(row["chunk_offset"])
            arr = chunk_arrays.get(cid)
            if arr is None or offset < 0 or offset >= arr.shape[0]:
                continue
            meta_chunk = chunk_validity.get(cid)
            if meta_chunk is not None:
                size, validity_blob, rowids_blob = meta_chunk
                if offset >= size or not _is_bit_set(validity_blob, offset):
                    continue
                if len(rowids_blob) >= (offset + 1) * 8:
                    stored_rid = struct.unpack_from("<q", rowids_blob, offset * 8)[0]
                    if stored_rid != vec_rowid:
                        continue
            finding_ids.append(fid)
            rows.append(arr[offset])

        if rows:
            matrix = np.vstack(rows).astype(np.float32, copy=True)
        else:
            matrix = np.zeros((0, dim), dtype=np.float32)

        return VectorMatrix(
            finding_ids=finding_ids,
            vectors=matrix,
            dim=dim,
            embedding_model=embedding_model,
        )
    finally:
        conn.close()


def harvest_local_db(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    vec_db_path: str | Path | None = None,
    active_only: bool = True,
    limit_findings: int | None = None,
    include_papers: bool = True,
    include_lineage: bool = True,
) -> HarvestResult:
    """Harvest findings, papers, lineage edges, and optional embeddings read-only."""
    conn = open_sqlite_readonly(db_path)
    try:
        table = "findings_active" if (active_only and _table_exists(conn, "findings_active")) else "findings"
        if not _table_exists(conn, table):
            raise ValueError(f"Missing required table/view '{table}' in {db_path}")

        sql = (
            f"SELECT id, session_id, content, type, evidence, confidence, "
            f"derived_from, enables, project, created_at FROM {table} ORDER BY id"
        )
        params: tuple[Any, ...] = ()
        if limit_findings is not None:
            sql += " LIMIT ?"
            params = (int(limit_findings),)

        findings: list[FindingRecord] = []
        for row in conn.execute(sql, params):
            sources, authors = _parse_evidence_metadata(row["evidence"])
            findings.append(
                FindingRecord(
                    id=str(row["id"]),
                    session_id=str(row["session_id"]) if row["session_id"] else None,
                    content=str(row["content"] or ""),
                    finding_type=str(row["type"] or "unknown"),
                    confidence=float(row["confidence"]) if row["confidence"] is not None else None,
                    derived_from=_parse_json_str_list(row["derived_from"]),
                    enables=_parse_json_str_list(row["enables"]),
                    sources=sources,
                    authors=authors,
                    project=str(row["project"]) if row["project"] else None,
                    created_at=str(row["created_at"]) if row["created_at"] else None,
                )
            )

        papers: list[PaperRecord] = []
        if include_papers and _table_exists(conn, "papers"):
            for row in conn.execute(
                "SELECT id, title, authors, abstract, url, session_ids FROM papers ORDER BY id"
            ):
                papers.append(
                    PaperRecord(
                        paper_id=str(row["id"]),
                        title=str(row["title"] or ""),
                        authors=_parse_json_str_list(row["authors"]),
                        abstract=str(row["abstract"] or ""),
                        url=str(row["url"] or ""),
                        session_ids=_parse_json_str_list(row["session_ids"]),
                        source="local_db",
                    )
                )

        lineage_edges: list[LineageEdge] = []
        if include_lineage and _table_exists(conn, "lineage"):
            for row in conn.execute(
                "SELECT source_type, source_id, target_type, target_id, relation, weight "
                "FROM lineage"
            ):
                lineage_edges.append(
                    LineageEdge(
                        source_type=str(row["source_type"]),
                        source_id=str(row["source_id"]),
                        target_type=str(row["target_type"]),
                        target_id=str(row["target_id"]),
                        relation=str(row["relation"]),
                        weight=float(row["weight"]) if row["weight"] is not None else 1.0,
                    )
                )
    finally:
        conn.close()

    vectors: VectorMatrix | None = None
    resolved_vec_path: str | None = None
    if vec_db_path is not None:
        vp = Path(vec_db_path).expanduser().resolve()
        allowed = {f.id for f in findings}
        vectors = load_findings_vec_matrix(vp, allowed_ids=allowed)
        resolved_vec_path = str(vp)

    return HarvestResult(
        findings=findings,
        papers=papers,
        lineage_edges=lineage_edges,
        vectors=vectors,
        source_db=str(Path(db_path).expanduser().resolve()),
        source_vec_db=resolved_vec_path,
    )


def _normalize_arxiv_id(raw_url: str) -> str:
    tail = raw_url.rstrip("/").rsplit("/", 1)[-1]
    if "v" in tail:
        stem, version = tail.rsplit("v", 1)
        if version.isdigit():
            return stem
    return tail


def _parse_arxiv_atom(xml_bytes: bytes, silo_name: str) -> list[PaperRecord]:
    root = ET.fromstring(xml_bytes)
    papers: list[PaperRecord] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        if not raw_id:
            continue
        paper_id = _normalize_arxiv_id(raw_id)
        title = " ".join((entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").split())
        abstract = " ".join(
            (entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or "").split()
        )
        authors = tuple(
            name
            for a in entry.findall("atom:author", ATOM_NS)
            if (name := (a.findtext("atom:name", default="", namespaces=ATOM_NS) or "").strip())
        )
        categories = tuple(
            term
            for c in entry.findall("atom:category", ATOM_NS)
            if (term := c.attrib.get("term", "").strip())
        )
        papers.append(
            PaperRecord(
                paper_id=paper_id,
                title=title,
                authors=authors,
                abstract=abstract,
                url=raw_id,
                categories=categories,
                silo_hint=silo_name,
                source="arxiv_live",
            )
        )
    return papers


def fetch_arxiv_silo(
    silo_name: str,
    search_query: str,
    *,
    max_results: int = 8,
    timeout: float = 20.0,
    max_retries: int = 3,
    backoff_sec: float = 2.0,
    user_agent: str = "ResearchGravity-Omega/0.1 (mailto:dicoangelo@metaventionsai.com)",
) -> list[PaperRecord]:
    """Query export.arxiv.org for one silo with retry and exponential backoff."""
    params = urllib.parse.urlencode(
        {
            "search_query": search_query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    url = f"{ARXIV_API_ENDPOINT}?{params}"
    if not url.startswith("https://export.arxiv.org/"):
        raise ValueError(f"Refusing non-export.arxiv.org URL: {url}")

    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status == 429 or status >= 500:
                    raise urllib.error.HTTPError(url, status, f"HTTP {status}", resp.headers, None)
                body = resp.read()
            return _parse_arxiv_atom(body, silo_name)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ET.ParseError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500 and exc.code != 429:
                raise
            if attempt + 1 < max_retries:
                time.sleep(backoff_sec * (2**attempt))
    raise RuntimeError(f"Failed to fetch arXiv silo '{silo_name}' after {max_retries} attempts: {last_err}")


def harvest_arxiv_silos(
    silos: dict[str, str] | None = None,
    *,
    max_per_silo: int = 8,
    min_interval_sec: float = 3.0,
    timeout: float = 20.0,
    max_retries: int = 3,
    subject_filter: str | None = None,
) -> tuple[list[PaperRecord], list[str]]:
    """Harvest all configured arXiv silos politely with inter-request rate limiting."""
    active_silos = silos or DEFAULT_ARXIV_QUERIES
    collected: list[PaperRecord] = []
    fetched_names: list[str] = []
    for idx, (silo_name, base_query) in enumerate(active_silos.items()):
        if idx > 0 and min_interval_sec > 0:
            time.sleep(min_interval_sec)
        query = base_query
        if subject_filter:
            terms = [t for t in subject_filter.replace('"', "").split() if len(t) >= 3][:4]
            if terms:
                joined = " OR ".join(f"all:{t}" for t in terms)
                query = f"({base_query}) AND ({joined})"
        papers = fetch_arxiv_silo(
            silo_name,
            query,
            max_results=max_per_silo,
            timeout=timeout,
            max_retries=max_retries,
        )
        collected.extend(papers)
        fetched_names.append(silo_name)
    return collected, fetched_names
