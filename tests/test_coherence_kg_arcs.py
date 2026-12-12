"""Unit tests for UCW Knowledge Graph and Coherence Arcs REST endpoints."""

from unittest.mock import AsyncMock, patch

import pytest

from api.routes.coherence import (
    coherence_arcs_list,
    coherence_knowledge_graph,
    list_breakthroughs,
)


class _FakeAcquire:
    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakePool:
    def __init__(self, conn):
        self._conn = conn

    def acquire(self):
        return _FakeAcquire(self._conn)


@pytest.mark.asyncio
async def test_knowledge_graph_returns_expected_schema_and_excludes_employer_terms():
    conn = AsyncMock()
    conn.fetch.side_effect = [
        [
            {"entity_type": "concept", "cnt": 10},
            {"entity_type": "project", "cnt": 5},
        ],
        [
            {"entity_id": "e1", "name": "coherence", "entity_type": "concept", "degree": 42},
            {"entity_id": "e2", "name": "ResearchGravity", "entity_type": "project", "degree": 31},
            {"entity_id": "e-ezra", "name": "EZRA Internal", "entity_type": "project", "degree": 99},
        ],
        [
            {"source_entity": "e1", "target_entity": "e2", "relation_type": "co_occurs", "weight": 8.5},
        ],
    ]
    conn.fetchval.return_value = 144

    with patch("api.routes.coherence._get_pool", new=AsyncMock(return_value=_FakePool(conn))):
        data = await coherence_knowledge_graph(limit=32, edge_limit=90)

    assert data["totals"] == {
        "entities": 15,
        "edges": 144,
        "by_type": {"concept": 10, "project": 5},
    }
    assert len(data["nodes"]) == 2
    assert data["nodes"][0] == {"id": "e1", "name": "coherence", "type": "concept", "degree": 42}
    assert all("ezra" not in n["name"].lower() for n in data["nodes"])
    assert data["edges"] == [
        {"source": "e1", "target": "e2", "relation": "co_occurs", "weight": 8.5}
    ]


@pytest.mark.asyncio
async def test_knowledge_graph_degrades_gracefully_without_postgres():
    with patch(
        "api.routes.coherence._get_pool",
        new=AsyncMock(side_effect=OSError("postgres unreachable")),
    ):
        data = await coherence_knowledge_graph(limit=10, edge_limit=20)

    assert data["degraded"] is True
    assert data["totals"] == {"entities": 0, "edges": 0, "by_type": {}}
    assert data["nodes"] == []
    assert data["edges"] == []


@pytest.mark.asyncio
async def test_coherence_arcs_returns_expected_schema_and_excludes_employer_terms():
    conn = AsyncMock()
    conn.fetch.return_value = [
        {
            "arc_id": "arc-1",
            "title": "Cross-platform agentic memory synthesis",
            "status": "active",
            "moment_count": 30,
            "platforms": ["chatgpt", "claude-code"],
            "key_entities": ["ai_agents", "research"],
        },
        {
            "arc_id": "arc-ezra",
            "title": "Adecco EZRA platform sync",
            "status": "dormant",
            "moment_count": 12,
            "platforms": ["claude-code"],
            "key_entities": ["ezra"],
        },
    ]
    conn.fetchrow.return_value = {"total": 1, "active": 1}

    with patch("api.routes.coherence._get_pool", new=AsyncMock(return_value=_FakePool(conn))):
        data = await coherence_arcs_list(limit=20)

    assert data["total"] == 1
    assert data["active"] == 1
    assert len(data["arcs"]) == 1
    assert data["arcs"][0] == {
        "arc_id": "arc-1",
        "title": "Cross-platform agentic memory synthesis",
        "status": "active",
        "moment_count": 30,
        "platforms": ["chatgpt", "claude-code"],
        "topics": ["ai_agents", "research"],
    }


@pytest.mark.asyncio
async def test_coherence_arcs_degrades_gracefully_without_postgres():
    with patch(
        "api.routes.coherence._get_pool",
        new=AsyncMock(side_effect=OSError("postgres unreachable")),
    ):
        data = await coherence_arcs_list(limit=10)

    assert data["degraded"] is True
    assert data["total"] == 0
    assert data["active"] == 0
    assert data["arcs"] == []


@pytest.mark.asyncio
async def test_breakthroughs_excludes_employer_terms_and_returns_total():
    conn = AsyncMock()
    conn.fetch.return_value = [
        {
            "breakthrough_id": "bt-1",
            "detected_at": None,
            "breakthrough_type": "synthesis",
            "title": "Cross-domain synthesis: research + memory",
            "narrative": "Bridge between sovereign memory and research lineage",
            "evidence_moment_ids": ["cm-1"],
            "platforms": ["chatgpt", "claude-code"],
            "concepts": ["memory", "lineage"],
            "novelty_score": 0.91,
            "impact_score": 0.85,
        },
        {
            "breakthrough_id": "bt-ezra",
            "detected_at": None,
            "breakthrough_type": "synthesis",
            "title": "EZRA Adecco rollout note",
            "narrative": "Internal LHH migration notes",
            "evidence_moment_ids": ["cm-2"],
            "platforms": ["claude-code"],
            "concepts": ["ezra"],
            "novelty_score": 0.5,
            "impact_score": 0.5,
        },
    ]
    conn.fetchval.return_value = 79

    with patch("api.routes.coherence._get_pool", new=AsyncMock(return_value=_FakePool(conn))):
        data = await list_breakthroughs(limit=10)

    assert data["total"] == 79
    assert len(data["breakthroughs"]) == 1
    assert data["breakthroughs"][0]["breakthrough_id"] == "bt-1"


@pytest.mark.asyncio
async def test_breakthroughs_degrades_gracefully_without_postgres():
    with patch(
        "api.routes.coherence._get_pool",
        new=AsyncMock(side_effect=OSError("postgres unreachable")),
    ):
        data = await list_breakthroughs(limit=10)

    assert data["degraded"] is True
    assert data["total"] == 0
    assert data["breakthroughs"] == []
