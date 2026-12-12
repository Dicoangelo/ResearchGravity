"""
Coherence Dashboard API Routes

Provides REST endpoints for the UCW coherence web dashboard.
All data sourced from PostgreSQL (ucw_cognitive database).

Endpoints:
    GET /api/v2/coherence/overview   — Aggregate stats
    GET /api/v2/coherence/moments    — List coherence moments
    GET /api/v2/coherence/network    — Platform-pair graph data
    GET /api/v2/coherence/pulse      — Real-time activity + arcs
    GET /api/v2/coherence/moment/{id}/signals — Signal breakdown
"""

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Optional

import asyncpg
from fastapi import APIRouter, Query

from coherence_engine import config as cfg

log = logging.getLogger("coherence.routes")

router = APIRouter(prefix="/api/v2/coherence", tags=["coherence"])

_pool: Optional[asyncpg.Pool] = None
_pool_loop: Optional[asyncio.AbstractEventLoop] = None


async def _get_pool() -> asyncpg.Pool:
    global _pool, _pool_loop
    current_loop = asyncio.get_running_loop()
    if _pool is None or getattr(_pool, "_closed", False) or _pool_loop is not current_loop:
        _pool = await asyncpg.create_pool(
            cfg.PG_DSN, min_size=1, max_size=5, command_timeout=60
        )
        _pool_loop = current_loop
    return _pool


def _ns_to_iso(ns: int) -> str:
    """Convert nanosecond timestamp to ISO string."""
    if not ns:
        return ""
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat()


def _dt_to_iso(dt) -> Optional[str]:
    """Convert datetime to ISO string, handling None."""
    if dt is None:
        return None
    return dt.isoformat()


# ── Overview ─────────────────────────────────────────────


@router.get("/overview")
async def coherence_overview():
    """Aggregate dashboard stats in a single call."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        platforms = await conn.fetch("""
            SELECT platform, COUNT(*) AS total,
                   COUNT(*) FILTER (WHERE created_at > NOW() - INTERVAL '24 hours') AS today,
                   MAX(created_at) AS last_seen
            FROM cognitive_events
            GROUP BY platform ORDER BY total DESC
        """)

        moments_total = await conn.fetchval("SELECT COUNT(*) FROM coherence_moments")
        moments_24h = await conn.fetchval(
            "SELECT COUNT(*) FROM coherence_moments "
            "WHERE created_at > NOW() - INTERVAL '24 hours'"
        )

        by_type = await conn.fetch("""
            SELECT coherence_type, COUNT(*) AS count,
                   AVG(confidence) AS avg_confidence
            FROM coherence_moments
            GROUP BY coherence_type ORDER BY count DESC
        """)

        conf_dist = await conn.fetchrow("""
            SELECT
                COUNT(*) FILTER (WHERE confidence >= 0.90) AS tier_90,
                COUNT(*) FILTER (WHERE confidence >= 0.80 AND confidence < 0.90) AS tier_80,
                COUNT(*) FILTER (WHERE confidence >= 0.70 AND confidence < 0.80) AS tier_70,
                COUNT(*) FILTER (WHERE confidence >= 0.60 AND confidence < 0.70) AS tier_60,
                COUNT(*) FILTER (WHERE confidence < 0.60) AS tier_low
            FROM coherence_moments
        """)

        embedded_count = await conn.fetchval("SELECT COUNT(*) FROM embedding_cache")

    return {
        "platforms": [
            {
                "platform": r["platform"],
                "total": r["total"],
                "today": r["today"],
                "last_seen": _dt_to_iso(r["last_seen"]),
            }
            for r in platforms
        ],
        "moments_total": moments_total or 0,
        "moments_24h": moments_24h or 0,
        "by_type": [
            {
                "coherence_type": r["coherence_type"],
                "count": r["count"],
                "avg_confidence": float(r["avg_confidence"] or 0),
            }
            for r in by_type
        ],
        "confidence_distribution": dict(conf_dist) if conf_dist else {},
        "embedded_count": embedded_count or 0,
    }


# ── Moments ──────────────────────────────────────────────


@router.get("/moments")
async def coherence_moments(
    limit: int = Query(100, ge=1, le=500),
    since_hours: int = Query(168, ge=1, le=8760),
    type: Optional[str] = Query(None),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
):
    """List coherence moments with optional filters."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT moment_id, detected_ns, event_ids, platforms,
                   coherence_type, confidence, description,
                   insight_summary, insight_category, insight_novelty,
                   time_window_s, metadata, created_at
            FROM coherence_moments
            WHERE created_at > NOW() - make_interval(hours => $1)
              AND ($2::text IS NULL OR coherence_type = $2)
              AND confidence >= $3
            ORDER BY created_at DESC
            LIMIT $4
            """,
            since_hours,
            type,
            min_confidence,
            limit,
        )

        total = await conn.fetchval(
            """
            SELECT COUNT(*) FROM coherence_moments
            WHERE created_at > NOW() - make_interval(hours => $1)
              AND ($2::text IS NULL OR coherence_type = $2)
              AND confidence >= $3
            """,
            since_hours,
            type,
            min_confidence,
        )

    return {
        "moments": [
            {
                "moment_id": r["moment_id"],
                "detected_at": _ns_to_iso(r["detected_ns"]),
                "event_ids": r["event_ids"],
                "platforms": r["platforms"],
                "coherence_type": r["coherence_type"],
                "confidence": float(r["confidence"]),
                "description": r["description"],
                "time_window_s": r["time_window_s"],
                "signals": _extract_signals(r),
                "insight_summary": r.get("insight_summary"),
                "insight_category": r.get("insight_category"),
                "insight_novelty": float(r["insight_novelty"])
                if r.get("insight_novelty")
                else None,
                "created_at": _dt_to_iso(r["created_at"]),
            }
            for r in rows
        ],
        "total": total or 0,
    }


def _extract_signals(row) -> dict:
    """Extract signals from metadata or synthesize from type."""
    meta = row.get("metadata")
    if meta:
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except (json.JSONDecodeError, TypeError):
                meta = {}
        if isinstance(meta, dict) and "signals" in meta:
            return meta["signals"]

    # Synthesize based on type
    ctype = row.get("coherence_type", "")
    conf = float(row.get("confidence", 0))

    if ctype == "signature_match":
        return {
            "temporal": 1.0,
            "semantic": conf,
            "meta_cognitive": 0.5,
            "instinct_alignment": 0.5,
            "concept_overlap": conf,
        }
    elif ctype == "semantic_echo":
        return {
            "temporal": 0.3,
            "semantic": conf,
            "meta_cognitive": 0.2,
            "instinct_alignment": 0.3,
            "concept_overlap": conf * 0.7,
        }
    else:  # synchronicity or unknown
        return {
            "temporal": conf * 0.6,
            "semantic": conf * 0.8,
            "meta_cognitive": conf * 0.5,
            "instinct_alignment": conf * 0.4,
            "concept_overlap": conf * 0.3,
        }


# ── Network ──────────────────────────────────────────────


@router.get("/network")
async def coherence_network():
    """Platform-pair graph data for network visualization."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        # Platform node sizes
        nodes = await conn.fetch("""
            SELECT platform, COUNT(*) AS event_count
            FROM cognitive_events
            GROUP BY platform ORDER BY event_count DESC
        """)

        # Platform-pair coherence links
        links = await conn.fetch("""
            SELECT
                platforms[1] AS source,
                platforms[2] AS target,
                COUNT(*) AS count,
                AVG(confidence) AS avg_confidence,
                MAX(confidence) AS max_confidence
            FROM coherence_moments
            WHERE array_length(platforms, 1) = 2
            GROUP BY platforms[1], platforms[2]
            ORDER BY count DESC
        """)

    return {
        "nodes": [
            {
                "id": r["platform"],
                "event_count": r["event_count"],
                "label": r["platform"].replace("-", " ").title(),
            }
            for r in nodes
        ],
        "links": [
            {
                "source": r["source"],
                "target": r["target"],
                "count": r["count"],
                "avg_confidence": float(r["avg_confidence"] or 0),
                "max_confidence": float(r["max_confidence"] or 0),
            }
            for r in links
        ],
    }


# ── Pulse ────────────────────────────────────────────────


@router.get("/pulse")
async def coherence_pulse(hours: int = Query(24, ge=1, le=168)):
    """Real-time platform activity + recent coherence arcs."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        activity = await conn.fetch(
            """
            SELECT platform,
                   date_trunc('hour', created_at) +
                     INTERVAL '30 min' * floor(extract(minute from created_at) / 30)
                     AS bucket,
                   COUNT(*) AS event_count
            FROM cognitive_events
            WHERE created_at > NOW() - make_interval(hours => $1)
            GROUP BY platform, bucket
            ORDER BY bucket DESC
            """,
            hours,
        )

        arcs = await conn.fetch(
            """
            SELECT moment_id, platforms, confidence, coherence_type,
                   detected_ns, created_at
            FROM coherence_moments
            WHERE created_at > NOW() - make_interval(hours => $1)
            ORDER BY created_at DESC
            LIMIT 50
            """,
            hours,
        )

    return {
        "activity": [
            {
                "platform": r["platform"],
                "bucket": _dt_to_iso(r["bucket"]),
                "event_count": r["event_count"],
            }
            for r in activity
        ],
        "arcs": [
            {
                "moment_id": r["moment_id"],
                "platforms": r["platforms"],
                "confidence": float(r["confidence"]),
                "coherence_type": r["coherence_type"],
                "detected_at": _ns_to_iso(r["detected_ns"]),
                "created_at": _dt_to_iso(r["created_at"]),
            }
            for r in arcs
        ],
    }


# ── Signals ──────────────────────────────────────────────


@router.get("/moment/{moment_id}/signals")
async def moment_signals(moment_id: str):
    """Signal breakdown for a specific coherence moment."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT moment_id, coherence_type, confidence,
                   metadata, description, event_ids, platforms
            FROM coherence_moments WHERE moment_id = $1
            """,
            moment_id,
        )

    if not row:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail="Moment not found")

    return {
        "moment_id": row["moment_id"],
        "coherence_type": row["coherence_type"],
        "confidence": float(row["confidence"]),
        "description": row["description"],
        "platforms": row["platforms"],
        "signals": _extract_signals(dict(row)),
    }


# ── Insights ────────────────────────────────────────────


@router.get("/moment/{moment_id}/insight")
async def moment_insight(moment_id: str):
    """Get the extracted insight for a coherence moment.

    Returns the LLM-synthesized insight summary, category, and novelty score.
    If no insight exists yet, triggers extraction on-demand.
    """
    pool = await _get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT moment_id, coherence_type, confidence, description,
                   event_ids, platforms, insight_summary, insight_category,
                   insight_novelty
            FROM coherence_moments WHERE moment_id = $1
            """,
            moment_id,
        )

    if not row:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail="Moment not found")

    # If insight doesn't exist yet, extract on-demand
    if not row["insight_summary"]:
        from coherence_engine.insight_extractor import extract_insight_for_moment

        result = await extract_insight_for_moment(pool, moment_id)
        if result:
            return {
                "moment_id": moment_id,
                "insight_summary": result.summary,
                "insight_category": result.category,
                "insight_novelty": result.novelty,
                "coherence_type": row["coherence_type"],
                "confidence": float(row["confidence"]),
                "platforms": row["platforms"],
                "extracted_now": True,
            }

    return {
        "moment_id": row["moment_id"],
        "insight_summary": row["insight_summary"],
        "insight_category": row["insight_category"],
        "insight_novelty": float(row["insight_novelty"])
        if row["insight_novelty"]
        else None,
        "coherence_type": row["coherence_type"],
        "confidence": float(row["confidence"]),
        "platforms": row["platforms"],
        "extracted_now": False,
    }


@router.get("/insights")
async def list_insights(
    limit: int = Query(50, ge=1, le=500),
    category: Optional[str] = Query(None),
    min_novelty: float = Query(0.0, ge=0.0, le=1.0),
):
    """List all moments that have extracted insights."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT moment_id, detected_ns, platforms, coherence_type,
                   confidence, insight_summary, insight_category,
                   insight_novelty, created_at
            FROM coherence_moments
            WHERE insight_summary IS NOT NULL
              AND ($1::text IS NULL OR insight_category = $1)
              AND COALESCE(insight_novelty, 0) >= $2
            ORDER BY COALESCE(insight_novelty, 0) DESC, confidence DESC
            LIMIT $3
            """,
            category,
            min_novelty,
            limit,
        )

    return {
        "insights": [
            {
                "moment_id": r["moment_id"],
                "detected_at": _ns_to_iso(r["detected_ns"]),
                "platforms": r["platforms"],
                "coherence_type": r["coherence_type"],
                "confidence": float(r["confidence"]),
                "insight_summary": r["insight_summary"],
                "insight_category": r["insight_category"],
                "insight_novelty": float(r["insight_novelty"])
                if r["insight_novelty"]
                else None,
                "created_at": _dt_to_iso(r["created_at"]),
            }
            for r in rows
        ],
        "total": len(rows),
    }


# ── Capture (Chrome Extension) ──────────────────────────


from pydantic import BaseModel


class ExtensionEvent(BaseModel):
    """Event captured by the UCW Chrome extension."""

    platform: str
    content: str
    direction: str = "in"  # "in" (assistant) or "out" (user)
    url: Optional[str] = None
    topic: Optional[str] = None
    intent: Optional[str] = None
    concepts: Optional[list] = None
    session_hint: Optional[str] = None
    metadata: Optional[dict] = None


def _build_extension_event(event: ExtensionEvent):
    """Build event fields for a single extension capture."""
    import hashlib
    import time

    from capture.quality import score_event

    now_ns = time.time_ns()

    # Deterministic event_id from content hash (enables dedup)
    sig_text = f"{event.platform}:{event.direction}:{event.content[:200]}"
    coherence_sig = hashlib.sha256(sig_text.encode()).hexdigest()[:32]
    event_id = f"ext-{coherence_sig[:16]}"

    session_id = (
        event.session_hint
        or f"ext-{event.platform}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H')}"
    )

    content_trimmed = event.content[:10000]

    # Estimate coherence potential from content structure
    content_len = len(content_trimmed)
    has_concepts = bool(event.concepts)
    coherence_potential = min(
        0.3 + (content_len / 5000) * 0.3 + (0.2 if has_concepts else 0), 0.9
    )

    data_layer = json.dumps({"content": content_trimmed, "source_url": event.url})
    light_layer = json.dumps(
        {
            "topic": event.topic or "",
            "intent": event.intent or "",
            "concepts": event.concepts or [],
            "summary": content_trimmed[:200],
        }
    )
    instinct_layer = json.dumps(
        {
            "coherence_potential": round(coherence_potential, 2),
            "gut_signal": "extension_capture",
        }
    )

    # Quality score + cognitive mode classification
    quality_score, cognitive_mode = score_event(
        content_trimmed,
        event.direction,
        event.platform,
    )

    return {
        "event_id": event_id,
        "session_id": session_id,
        "now_ns": now_ns,
        "platform": event.platform,
        "direction": event.direction,
        "data_layer": data_layer,
        "light_layer": light_layer,
        "instinct_layer": instinct_layer,
        "coherence_sig": coherence_sig,
        "content_trimmed": content_trimmed,
        "quality_score": quality_score,
        "cognitive_mode": cognitive_mode,
    }


async def _store_extension_event(conn, fields: dict) -> dict:
    """Store a single extension event in a connection (no pool.acquire)."""
    # Dedup: check coherence_sig before insert (belt-and-suspenders with event_id PK)
    existing = await conn.fetchval(
        """SELECT event_id FROM cognitive_events
           WHERE coherence_sig = $1 LIMIT 1""",
        fields["coherence_sig"],
    )
    if existing:
        return {
            "status": "duplicate",
            "event_id": existing,
            "session_id": fields["session_id"],
            "platform": fields["platform"],
            "timestamp_ns": fields["now_ns"],
            "quality_score": fields["quality_score"],
            "cognitive_mode": fields["cognitive_mode"],
        }

    # Upsert session
    await conn.execute(
        """INSERT INTO cognitive_sessions
               (session_id, platform, started_ns, status, event_count)
           VALUES ($1, $2, $3, 'active', 1)
           ON CONFLICT (session_id) DO UPDATE SET
               event_count = cognitive_sessions.event_count + 1,
               last_event_ns = $3""",
        fields["session_id"],
        fields["platform"],
        fields["now_ns"],
    )

    # Insert event with ON CONFLICT for dedup
    result = await conn.execute(
        """INSERT INTO cognitive_events
               (event_id, session_id, timestamp_ns, platform,
                direction, method,
                data_layer, light_layer, instinct_layer,
                coherence_sig, quality_score, cognitive_mode)
           VALUES ($1, $2, $3, $4, $5, 'extension',
                   $6::jsonb, $7::jsonb, $8::jsonb, $9, $10, $11)
           ON CONFLICT (event_id) DO NOTHING""",
        fields["event_id"],
        fields["session_id"],
        fields["now_ns"],
        fields["platform"],
        fields["direction"],
        fields["data_layer"],
        fields["light_layer"],
        fields["instinct_layer"],
        fields["coherence_sig"],
        fields["quality_score"],
        fields["cognitive_mode"],
    )

    inserted = result != "INSERT 0 0"

    return {
        "status": "captured" if inserted else "duplicate",
        "event_id": fields["event_id"],
        "session_id": fields["session_id"],
        "platform": fields["platform"],
        "timestamp_ns": fields["now_ns"],
        "quality_score": fields["quality_score"],
        "cognitive_mode": fields["cognitive_mode"],
    }


async def _trigger_embedding(pool, fields: dict):
    """Fire-and-forget embedding for a captured extension event."""
    try:
        from coherence_engine.embeddings import embed_event_row

        event_row = {
            "event_id": fields["event_id"],
            "data_layer": json.loads(fields["data_layer"]),
            "light_layer": json.loads(fields["light_layer"]),
            "platform": fields["platform"],
            "cognitive_mode": fields["cognitive_mode"],
        }
        await embed_event_row(pool, event_row)
    except Exception as e:
        log.warning(f"Embedding trigger failed for {fields['event_id']}: {e}")


@router.post("/capture/extension")
async def capture_extension_event(event: ExtensionEvent):
    """
    Receive a cognitive event from the UCW Chrome extension.

    Stores the event in cognitive_events with full UCW semantic layers.
    Uses deterministic event_id for dedup (ON CONFLICT DO NOTHING).
    Triggers async embedding for immediate hybrid search availability.
    """
    pool = await _get_pool()
    fields = _build_extension_event(event)

    async with pool.acquire() as conn:
        result = await _store_extension_event(conn, fields)

    # Fire-and-forget embedding (don't block response)
    if result.get("status") == "captured":
        asyncio.create_task(_trigger_embedding(pool, fields))

    return result


@router.post("/capture/extension/batch")
async def capture_extension_batch(events: list[ExtensionEvent]):
    """
    Batch capture multiple events from the Chrome extension.

    Uses a single transaction for atomicity. Deduplicates via coherence_sig.
    Cap: 50 events per batch.
    """
    pool = await _get_pool()
    results = []
    captured_fields = []

    async with pool.acquire() as conn:
        async with conn.transaction():
            for event in events[:50]:
                try:
                    fields = _build_extension_event(event)
                    result = await _store_extension_event(conn, fields)
                    results.append(result)
                    if result.get("status") == "captured":
                        captured_fields.append(fields)
                except Exception as e:
                    results.append({"status": "error", "error": str(e)})

    # Fire-and-forget batch embedding (after transaction commits)
    for fields in captured_fields:
        asyncio.create_task(_trigger_embedding(pool, fields))

    captured = len([r for r in results if r.get("status") == "captured"])
    dupes = len([r for r in results if r.get("status") == "duplicate"])
    errors = len([r for r in results if r.get("status") == "error"])

    return {
        "captured": captured,
        "duplicates": dupes,
        "errors": errors,
        "total": len(results),
    }


# ── Session Coherence ──────────────────────────────────


@router.get("/session-coherence")
async def session_coherence(
    hours: int = Query(168, ge=1, le=8760),
    min_similarity: float = Query(0.55, ge=0.0, le=1.0),
    limit: int = Query(20, ge=1, le=100),
):
    """Find cross-platform session coherence pairs."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                a.session_id AS session_a,
                b.session_id AS session_b,
                a.platform AS platform_a,
                b.platform AS platform_b,
                a.session_summary AS summary_a,
                b.session_summary AS summary_b,
                1 - (a.session_embedding <=> b.session_embedding) AS similarity
            FROM cognitive_sessions a
            CROSS JOIN cognitive_sessions b
            WHERE a.session_id < b.session_id
              AND a.session_embedding IS NOT NULL
              AND b.session_embedding IS NOT NULL
              AND a.platform != b.platform
              AND a.started_ns > EXTRACT(EPOCH FROM (NOW() - make_interval(hours => $1))) * 1e9
              AND 1 - (a.session_embedding <=> b.session_embedding) >= $2
            ORDER BY similarity DESC
            LIMIT $3
            """,
            hours,
            min_similarity,
            limit,
        )

    return {
        "pairs": [
            {
                "session_a": r["session_a"],
                "session_b": r["session_b"],
                "platform_a": r["platform_a"],
                "platform_b": r["platform_b"],
                "summary_a": r["summary_a"],
                "summary_b": r["summary_b"],
                "similarity": float(r["similarity"]),
            }
            for r in rows
        ],
        "total": len(rows),
    }


@router.get("/concept-evolution")
async def concept_evolution(
    concept: Optional[str] = Query(None),
    min_versions: int = Query(2, ge=1),
    limit: int = Query(20, ge=1, le=100),
):
    """Get concept evolution chains from the knowledge graph."""
    pool = await _get_pool()
    async with pool.acquire() as conn:
        if concept:
            rows = await conn.fetch(
                """SELECT concept, version, definition, first_seen_ns,
                          last_seen_ns, platform, session_id, evolved_from
                   FROM concept_versions
                   WHERE concept = $1
                   ORDER BY version ASC""",
                concept.lower(),
            )
            return {
                "concept": concept.lower(),
                "versions": [
                    {
                        "version": r["version"],
                        "definition": r["definition"],
                        "platform": r["platform"],
                        "session_id": r["session_id"],
                        "evolved_from": r["evolved_from"],
                        "first_seen": _ns_to_iso(r["first_seen_ns"]),
                        "last_seen": _ns_to_iso(r["last_seen_ns"]),
                    }
                    for r in rows
                ],
                "total_versions": len(rows),
            }
        else:
            rows = await conn.fetch(
                """SELECT concept, COUNT(*) AS version_count,
                          MAX(version) AS latest_version,
                          COUNT(DISTINCT platform) AS platform_count
                   FROM concept_versions
                   GROUP BY concept
                   HAVING COUNT(*) >= $1
                   ORDER BY version_count DESC
                   LIMIT $2""",
                min_versions,
                limit,
            )
            return {
                "evolving_concepts": [
                    {
                        "concept": r["concept"],
                        "version_count": r["version_count"],
                        "latest_version": r["latest_version"],
                        "platform_count": r["platform_count"],
                    }
                    for r in rows
                ],
                "total": len(rows),
            }


@router.get("/breakthroughs")
async def list_breakthroughs(
    limit: int = Query(20, ge=1, le=100),
):
    """List detected cognitive breakthroughs with employer-confidential terms excluded."""
    try:
        pool = await _get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT breakthrough_id, detected_at, breakthrough_type,
                       title, narrative, evidence_moment_ids, platforms,
                       concepts, novelty_score, impact_score
                FROM cognitive_breakthroughs
                WHERE LOWER(COALESCE(title, '')) !~ $1
                  AND LOWER(COALESCE(narrative, '')) !~ $1
                ORDER BY detected_at DESC
                LIMIT $2
                """,
                _EXCLUDED_EMPLOYER_REGEX,
                limit,
            )
            total_count = await conn.fetchval(
                """
                SELECT COUNT(*)
                FROM cognitive_breakthroughs
                WHERE LOWER(COALESCE(title, '')) !~ $1
                  AND LOWER(COALESCE(narrative, '')) !~ $1
                """,
                _EXCLUDED_EMPLOYER_REGEX,
            )

        breakthroughs = []
        for r in rows:
            title = r["title"] or ""
            narrative = r["narrative"] or ""
            concepts = list(r["concepts"] or [])
            if (
                _contains_excluded_term(title)
                or _contains_excluded_term(narrative)
                or any(_contains_excluded_term(c) for c in concepts)
            ):
                continue
            breakthroughs.append(
                {
                    "breakthrough_id": r["breakthrough_id"],
                    "detected_at": _dt_to_iso(r["detected_at"]),
                    "type": r["breakthrough_type"],
                    "title": title,
                    "narrative": narrative,
                    "evidence_moment_ids": r["evidence_moment_ids"],
                    "platforms": list(r["platforms"] or []),
                    "concepts": concepts,
                    "novelty_score": float(r["novelty_score"])
                    if r["novelty_score"]
                    else None,
                    "impact_score": float(r["impact_score"])
                    if r["impact_score"]
                    else None,
                }
            )

        return {
            "breakthroughs": breakthroughs,
            "total": int(total_count if total_count is not None else len(breakthroughs)),
        }
    except Exception as exc:
        log.warning("Breakthroughs query degraded (PostgreSQL unavailable): %s", exc)
        return {"breakthroughs": [], "total": 0, "degraded": True}


# -- UCW Knowledge Graph & Coherence Arcs (Tier-1 isolated) ----------------

_EXCLUDED_EMPLOYER_TERMS = ("ezra", "adecco", "lhh", "helloezra")
_EXCLUDED_EMPLOYER_REGEX = r"(ezra|adecco|lhh|helloezra)"


def _contains_excluded_term(value: Optional[str]) -> bool:
    """Return True if text contains any excluded employer-confidential term."""
    if not value:
        return False
    lowered = value.lower()
    return any(term in lowered for term in _EXCLUDED_EMPLOYER_TERMS)


@router.get("/knowledge-graph")
async def coherence_knowledge_graph(
    limit: int = Query(32, ge=1, le=200),
    edge_limit: int = Query(90, ge=1, le=500),
):
    """Return top UCW knowledge graph entities by degree and strongest edges between them."""
    empty_response = {
        "totals": {"entities": 0, "edges": 0, "by_type": {}},
        "nodes": [],
        "edges": [],
    }
    try:
        pool = await _get_pool()
        async with pool.acquire() as conn:
            type_rows = await conn.fetch(
                """
                SELECT entity_type, COUNT(*) AS cnt
                FROM cognitive_entities
                WHERE LOWER(name) !~ $1
                GROUP BY entity_type
                ORDER BY cnt DESC
                """,
                _EXCLUDED_EMPLOYER_REGEX,
            )
            by_type = {r["entity_type"]: int(r["cnt"]) for r in type_rows}
            total_entities = sum(by_type.values())

            total_edges = await conn.fetchval(
                """
                SELECT COUNT(*)
                FROM cognitive_edges ed
                JOIN cognitive_entities s ON s.entity_id = ed.source_entity
                JOIN cognitive_entities t ON t.entity_id = ed.target_entity
                WHERE LOWER(s.name) !~ $1
                  AND LOWER(t.name) !~ $1
                """,
                _EXCLUDED_EMPLOYER_REGEX,
            )

            node_rows = await conn.fetch(
                """
                WITH safe_entities AS (
                    SELECT entity_id, name, entity_type, mention_count
                    FROM cognitive_entities
                    WHERE LOWER(name) !~ $1
                ),
                degrees AS (
                    SELECT entity_id, COUNT(*) AS degree
                    FROM (
                        SELECT ed.source_entity AS entity_id
                        FROM cognitive_edges ed
                        JOIN safe_entities s ON s.entity_id = ed.source_entity
                        JOIN safe_entities t ON t.entity_id = ed.target_entity
                        UNION ALL
                        SELECT ed.target_entity AS entity_id
                        FROM cognitive_edges ed
                        JOIN safe_entities s ON s.entity_id = ed.source_entity
                        JOIN safe_entities t ON t.entity_id = ed.target_entity
                    ) incident
                    GROUP BY entity_id
                )
                SELECT se.entity_id, se.name, se.entity_type,
                       COALESCE(d.degree, 0) AS degree
                FROM safe_entities se
                LEFT JOIN degrees d ON d.entity_id = se.entity_id
                ORDER BY degree DESC, se.mention_count DESC, se.name ASC
                LIMIT $2
                """,
                _EXCLUDED_EMPLOYER_REGEX,
                limit,
            )

            nodes = [
                {
                    "id": r["entity_id"],
                    "name": r["name"],
                    "type": r["entity_type"],
                    "degree": int(r["degree"] or 0),
                }
                for r in node_rows
                if not _contains_excluded_term(r["name"])
            ]
            node_ids = [n["id"] for n in nodes]

            edges = []
            if node_ids:
                edge_rows = await conn.fetch(
                    """
                    SELECT source_entity, target_entity, relation_type, weight
                    FROM cognitive_edges
                    WHERE source_entity = ANY($1::text[])
                      AND target_entity = ANY($1::text[])
                    ORDER BY weight DESC, evidence_count DESC
                    LIMIT $2
                    """,
                    node_ids,
                    edge_limit,
                )
                edges = [
                    {
                        "source": r["source_entity"],
                        "target": r["target_entity"],
                        "relation": r["relation_type"],
                        "weight": float(r["weight"] or 1.0),
                    }
                    for r in edge_rows
                ]

        return {
            "totals": {
                "entities": total_entities,
                "edges": int(total_edges or 0),
                "by_type": by_type,
            },
            "nodes": nodes,
            "edges": edges,
        }
    except Exception as exc:
        log.warning("Knowledge graph query degraded (PostgreSQL unavailable): %s", exc)
        return {**empty_response, "degraded": True}


@router.get("/arcs")
async def coherence_arcs_list(
    limit: int = Query(20, ge=1, le=100),
):
    """List cross-platform coherence arcs with employer-confidential titles excluded."""
    empty_response = {"total": 0, "active": 0, "arcs": []}
    try:
        pool = await _get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT arc_id, title, status, moment_count, platforms, key_entities
                FROM coherence_arcs
                WHERE LOWER(COALESCE(title, '')) !~ $1
                ORDER BY (status = 'active') DESC, moment_count DESC, last_activity_ns DESC
                LIMIT $2
                """,
                _EXCLUDED_EMPLOYER_REGEX,
                limit,
            )

            counts = await conn.fetchrow(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE status = 'active') AS active
                FROM coherence_arcs
                WHERE LOWER(COALESCE(title, '')) !~ $1
                """,
                _EXCLUDED_EMPLOYER_REGEX,
            )

        arcs = []
        for r in rows:
            title = r["title"] or ""
            raw_topics = list(r["key_entities"] or [])
            if _contains_excluded_term(title) or any(
                _contains_excluded_term(t) for t in raw_topics
            ):
                continue
            arcs.append(
                {
                    "arc_id": r["arc_id"],
                    "title": title,
                    "status": r["status"] or "dormant",
                    "moment_count": int(r["moment_count"] or 0),
                    "platforms": list(r["platforms"] or []),
                    "topics": raw_topics,
                }
            )

        return {
            "total": int((counts["total"] if counts else len(arcs)) or 0),
            "active": int((counts["active"] if counts else 0) or 0),
            "arcs": arcs,
        }
    except Exception as exc:
        log.warning("Coherence arcs query degraded (PostgreSQL unavailable): %s", exc)
        return {**empty_response, "degraded": True}
