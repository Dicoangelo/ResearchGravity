"""Unit tests for PaperBananaCritic (session archive + antigravity.db visual_assets)."""

import json
import sqlite3
from pathlib import Path

import pytest

from critic.paperbanana_critic import PaperBananaCritic


def _create_visual_assets_db(db_path: Path, rows: list[tuple]) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE visual_assets (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            diagram_type TEXT,
            methodology_text TEXT,
            caption TEXT,
            png_path TEXT,
            metadata TEXT,
            critic_scores TEXT,
            created_at TEXT
        )
        """
    )
    conn.executemany(
        """
        INSERT INTO visual_assets
        (id, session_id, diagram_type, methodology_text, caption, png_path, metadata, critic_scores, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    conn.close()


@pytest.mark.asyncio
async def test_validates_standalone_db_visual_asset(tmp_path):
    png = tmp_path / "architecture-dark.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    db_path = tmp_path / "antigravity.db"
    _create_visual_assets_db(
        db_path,
        [
            (
                "rg-arch-dark-20261211",
                None,
                "architecture",
                "6-tier sovereign intelligence architecture",
                "Architecture Dark",
                str(png),
                json.dumps({"model": "gemini-nano-banana-3", "resolution": "5440x3060"}),
                json.dumps({"pixel_qa": "pass", "quadrants_checked": 4}),
                "2026-12-11T16:26:21",
            )
        ],
    )

    critic = PaperBananaCritic(db_path=db_path, sessions_dir=tmp_path / "sessions")
    result = await critic.validate("rg-arch-dark-20261211")

    assert result.valid is True
    assert result.confidence >= 0.9
    assert result.metrics["db_asset_count"] == 1
    assert result.metrics["verified_files"] == 1
    assert result.metrics["models"] == ["gemini-nano-banana-3"]
    assert result.metrics["pixel_qa"] == "pass"
    assert result.issues == []


@pytest.mark.asyncio
async def test_validates_standalone_collection_lookup(tmp_path):
    png1 = tmp_path / "dark.png"
    png2 = tmp_path / "light.png"
    png1.write_bytes(b"\x89PNG\r\n\x1a\n1")
    png2.write_bytes(b"\x89PNG\r\n\x1a\n2")
    db_path = tmp_path / "antigravity.db"
    _create_visual_assets_db(
        db_path,
        [
            (
                "asset-dark",
                None,
                "architecture",
                "dark",
                "Dark",
                str(png1),
                json.dumps({"model": "gemini-nano-banana-3"}),
                json.dumps({"pixel_qa": "pass"}),
                "2026-12-11T16:26:21",
            ),
            (
                "asset-light",
                None,
                "architecture",
                "light",
                "Light",
                str(png2),
                json.dumps({"model": "gemini-nano-banana-3"}),
                json.dumps({"pixel_qa": "pass"}),
                "2026-12-11T16:26:22",
            ),
        ],
    )

    critic = PaperBananaCritic(db_path=db_path, sessions_dir=tmp_path / "sessions")
    result = await critic.validate("standalone")

    assert result.valid is True
    assert result.metrics["db_asset_count"] == 2
    assert result.metrics["verified_files"] == 2


@pytest.mark.asyncio
async def test_flags_missing_db_png_file(tmp_path):
    db_path = tmp_path / "antigravity.db"
    _create_visual_assets_db(
        db_path,
        [
            (
                "asset-missing",
                "sess-1",
                "architecture",
                "missing file",
                "Missing",
                str(tmp_path / "does-not-exist.png"),
                json.dumps({"model": "gemini-nano-banana-3"}),
                json.dumps({"pixel_qa": "pass"}),
                "2026-12-11T16:26:21",
            )
        ],
    )

    critic = PaperBananaCritic(db_path=db_path, sessions_dir=tmp_path / "sessions")
    result = await critic.validate("sess-1")

    assert any(i.code == "VIS_MISSING_FILE" for i in result.issues)
    assert result.metrics["missing_files"] == 1


@pytest.mark.asyncio
async def test_preserves_legacy_session_dir_validation(tmp_path):
    sess_dir = tmp_path / "sessions" / "sess-legacy"
    diag_dir = sess_dir / "diagrams"
    diag_dir.mkdir(parents=True)
    (diag_dir / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\nfig")
    (sess_dir / "session.json").write_text(
        json.dumps({"visual_stats": {"diagrams_generated": 1, "total_cost": 0.25}})
    )

    critic = PaperBananaCritic(
        db_path=tmp_path / "missing.db", sessions_dir=tmp_path / "sessions"
    )
    result = await critic.validate("sess-legacy")

    assert result.valid is True
    assert result.confidence == 0.9
    assert result.metrics["verified_files"] == 1
