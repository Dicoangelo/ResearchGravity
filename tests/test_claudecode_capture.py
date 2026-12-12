"""Unit tests for multi-project Claude Code transcript capture."""

import json
import os
import time
from pathlib import Path

import pytest

from capture.claudecode.adapter import ClaudeCodeAdapter


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def _make_user_record(text: str, cwd: str = "/Users/dicoangelo/projects/apps/OS-App") -> dict:
    return {
        "type": "user",
        "timestamp": "2026-12-12T10:00:00Z",
        "cwd": cwd,
        "gitBranch": "main",
        "version": "2.1.0",
        "message": {"role": "user", "content": text},
    }


def _make_assistant_record(text: str, cwd: str = "/Users/dicoangelo/projects/apps/OS-App") -> dict:
    return {
        "type": "assistant",
        "timestamp": "2026-12-12T10:00:05Z",
        "cwd": cwd,
        "gitBranch": "main",
        "version": "2.1.0",
        "message": {
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": 100, "output_tokens": 50},
        },
    }


@pytest.mark.asyncio
async def test_discovers_all_project_dirs_and_excludes_ezra(tmp_path):
    projects = tmp_path / "projects"
    watermark = tmp_path / "state" / "claudecode.json"

    _write_jsonl(
        projects / "-Users-dicoangelo" / "sess-home-0001.jsonl",
        [_make_user_record("Inspect ResearchGravity v7.0 storage triad and HNSW index")],
    )
    _write_jsonl(
        projects / "-Users-dicoangelo-projects-apps-OS-App" / "sess-osapp-0002.jsonl",
        [_make_assistant_record("Updated OS-App Predictions view with live stats polling")],
    )
    _write_jsonl(
        projects / "-Users-dicoangelo-Documents-New-project-ezra-cvent-workspace" / "sess-ezra-0003.jsonl",
        [_make_user_record("Confidential EZRA employer ticket notes for Adecco")],
    )
    # Non-ezra dir containing a single record whose cwd points to an Adecco repo
    _write_jsonl(
        projects / "-Users-dicoangelo-projects-apps-researchgravity" / "sess-mixed-0004.jsonl",
        [
            _make_user_record(
                "Personal research note on multi-agent verification loops",
                cwd="/Users/dicoangelo/projects/apps/researchgravity",
            ),
            _make_user_record(
                "Work note that must be skipped by cwd exclusion filter",
                cwd="/Users/dicoangelo/work/adecco-internal/repo",
            ),
        ],
    )

    adapter = ClaudeCodeAdapter(projects_dir=projects, watermark_path=watermark)
    ok = await adapter.initialize(pool=None)
    assert ok is True

    included_dirs, excluded_count = adapter._discover_project_dirs()
    assert excluded_count == 1
    assert len(included_dirs) == 3

    events = await adapter.poll()
    assert len(events) == 3

    by_project = {e.metadata["project_dir"]: e for e in events}
    assert "-Users-dicoangelo" in by_project
    assert "-Users-dicoangelo-projects-apps-OS-App" in by_project
    assert "-Users-dicoangelo-projects-apps-researchgravity" in by_project
    assert all("ezra" not in e.content.lower() for e in events)
    assert all("adecco" not in e.metadata.get("cwd", "").lower() for e in events)


@pytest.mark.asyncio
async def test_preserves_existing_session_id_watermark_and_reads_incrementally(tmp_path):
    projects = tmp_path / "projects"
    watermark = tmp_path / "state" / "claudecode.json"
    watermark.parent.mkdir(parents=True, exist_ok=True)

    f1 = projects / "-Users-dicoangelo" / "existing-session-id.jsonl"
    f2 = projects / "-Users-dicoangelo-projects-apps-OS-App" / "new-session-id.jsonl"
    _write_jsonl(f1, [_make_user_record("Already captured message that must not re-ingest")])
    _write_jsonl(f2, [_make_user_record("First line from OS-App project transcript session")])

    # Seed legacy watermark keyed by bare session_id (stem)
    watermark.write_text(
        json.dumps(
            {
                "seen_sessions": {
                    "existing-session-id": {"mtime": f1.stat().st_mtime + 1.0, "lines": 1}
                }
            }
        )
    )

    adapter = ClaudeCodeAdapter(projects_dir=projects, watermark_path=watermark)
    await adapter.initialize(pool=None)

    first_batch = await adapter.poll()
    assert len(first_batch) == 1
    assert first_batch[0].metadata["session_id"] == "new-session-id"

    # Second poll with no file modifications yields zero events
    second_batch = await adapter.poll()
    assert second_batch == []

    # Append a new line and bump mtime: only the new line is captured
    with open(f2, "a") as fh:
        fh.write(
            json.dumps(
                _make_assistant_record("Second appended assistant message in OS-App session")
            )
            + "\n"
        )
    future = time.time() + 10.0
    os.utime(f2, (future, future))

    third_batch = await adapter.poll()
    assert len(third_batch) == 1
    assert "Second appended assistant message" in third_batch[0].content


@pytest.mark.asyncio
async def test_single_project_dir_override_still_supported(tmp_path):
    single_dir = tmp_path / "-Users-dicoangelo"
    watermark = tmp_path / "claudecode.json"
    _write_jsonl(
        single_dir / "direct-session.jsonl",
        [_make_user_record("Direct single-project transcript override works cleanly")],
    )

    adapter = ClaudeCodeAdapter(projects_dir=single_dir, watermark_path=watermark)
    assert await adapter.initialize(pool=None) is True
    events = await adapter.poll()
    assert len(events) == 1
    assert events[0].metadata["session_id"] == "direct-session"
