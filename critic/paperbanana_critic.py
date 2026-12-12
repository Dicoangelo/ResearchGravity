"""
PaperBanana Critic — evaluates visual assets using PaperBanana's
4-dimension scoring (faithfulness, readability, conciseness, aesthetics).

Integrates into ResearchGravity's existing critic pipeline as a third
perspective alongside ArchiveCritic and EvidenceCritic.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import CriticBase, Issue, Severity, ValidationResult

# Lazy import
VISUAL_AVAILABLE = False
try:
    from visual import PaperBananaAdapter, get_visual_config

    VISUAL_AVAILABLE = True
except ImportError:
    pass


class PaperBananaCritic(CriticBase):
    """
    Critic that evaluates generated diagrams using PaperBanana's VLM judge.

    Validates:
    - Faithfulness to source methodology
    - Readability of visual layout
    - Conciseness (no unnecessary elements)
    - Aesthetics (NeurIPS-quality standards)
    """

    name = "paperbanana_critic"
    description = "Visual quality evaluation using PaperBanana 4-dimension scoring"

    def __init__(
        self,
        min_confidence: float = 0.7,
        db_path: Optional[Path] = None,
        sessions_dir: Optional[Path] = None,
    ):
        super().__init__(min_confidence=min_confidence)
        self.db_path = (
            Path(db_path)
            if db_path is not None
            else Path.home() / ".agent-core" / "storage" / "antigravity.db"
        )
        self.sessions_dir = (
            Path(sessions_dir)
            if sessions_dir is not None
            else Path.home() / ".agent-core" / "sessions"
        )

    async def validate(self, target_id: str, **kwargs) -> ValidationResult:
        """
        Validate visual assets for a session or standalone visual_assets record.

        Args:
            target_id: Session ID, standalone visual asset ID, or "standalone"/"all"
            **kwargs: Optional overrides (min_score, diagram_paths)
        """
        evidence = await self._gather_evidence(target_id, **kwargs)
        issues = await self._run_checks(evidence)
        confidence = self._calculate_confidence(evidence, issues)

        result = ValidationResult(
            valid=confidence >= self.min_confidence,
            confidence=round(confidence, 3),
            issues=issues,
            metrics=evidence.get("scores_summary", {}),
            critic_name=self.name,
            target_id=target_id,
        )
        self.record_result(result)
        return result

    def _query_db_visual_assets(self, target_id: str) -> List[Dict[str, Any]]:
        """Query antigravity.db visual_assets by asset id or session_id (read-only)."""
        if not self.db_path.exists():
            return []

        import json
        import sqlite3

        rows: List[Dict[str, Any]] = []
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=2.0)
            conn.row_factory = sqlite3.Row
            try:
                if target_id in ("standalone", "all"):
                    query = (
                        "SELECT id, session_id, diagram_type, caption, png_path, metadata, critic_scores, created_at "
                        "FROM visual_assets"
                        + (" WHERE session_id IS NULL" if target_id == "standalone" else "")
                        + " ORDER BY created_at DESC"
                    )
                    db_rows = conn.execute(query).fetchall()
                else:
                    db_rows = conn.execute(
                        "SELECT id, session_id, diagram_type, caption, png_path, metadata, critic_scores, created_at "
                        "FROM visual_assets WHERE id = ? OR session_id = ? ORDER BY created_at DESC",
                        (target_id, target_id),
                    ).fetchall()
            finally:
                conn.close()

            for r in db_rows:
                item = dict(r)
                for field in ("metadata", "critic_scores"):
                    raw = item.get(field)
                    if isinstance(raw, str) and raw.strip():
                        try:
                            item[field] = json.loads(raw)
                        except json.JSONDecodeError:
                            item[field] = {}
                    elif not isinstance(raw, dict):
                        item[field] = {}
                rows.append(item)
        except Exception:
            return []

        return rows

    async def _gather_evidence(self, target_id: str, **kwargs) -> Dict[str, Any]:
        """Gather visual asset data from session archive and antigravity.db."""
        evidence: Dict[str, Any] = {
            "session_id": target_id,
            "visual_assets": [],
            "db_assets": [],
            "missing_files": [],
            "scores_summary": {},
            "has_diagrams": False,
        }

        if not VISUAL_AVAILABLE:
            evidence["scores_summary"]["error"] = "Visual layer not available"
            return evidence

        # 1. Session directory diagrams (legacy session archive layout)
        session_dir = self.sessions_dir / target_id
        diagrams_dir = session_dir / "diagrams"

        seen_paths = set()
        if diagrams_dir.exists():
            for png in sorted(diagrams_dir.glob("*.png")):
                resolved = str(png)
                seen_paths.add(resolved)
                evidence["visual_assets"].append(resolved)

        # Load session metadata for visual_stats
        session_meta = session_dir / "session.json"
        if session_meta.exists():
            import json

            try:
                meta = json.loads(session_meta.read_text())
                evidence["visual_stats"] = meta.get("visual_stats", {})
            except (json.JSONDecodeError, IOError):
                pass

        # 2. antigravity.db visual_assets table (by asset id or session_id)
        db_assets = self._query_db_visual_assets(target_id)
        if db_assets:
            evidence["db_assets"] = db_assets
            models = set()
            resolutions = set()
            qa_statuses = []
            for asset in db_assets:
                png_path = asset.get("png_path") or ""
                if png_path:
                    if Path(png_path).is_file():
                        if png_path not in seen_paths:
                            seen_paths.add(png_path)
                            evidence["visual_assets"].append(png_path)
                    else:
                        evidence["missing_files"].append(png_path)

                meta_dict = asset.get("metadata", {})
                if meta_dict.get("model"):
                    models.add(meta_dict["model"])
                if meta_dict.get("resolution"):
                    resolutions.add(meta_dict["resolution"])

                scores_dict = asset.get("critic_scores", {})
                if scores_dict.get("pixel_qa"):
                    qa_statuses.append(str(scores_dict["pixel_qa"]).lower())

            evidence["scores_summary"].update(
                {
                    "db_asset_count": len(db_assets),
                    "verified_files": len(evidence["visual_assets"]),
                    "missing_files": len(evidence["missing_files"]),
                    "models": sorted(models),
                    "resolutions": sorted(resolutions),
                    "pixel_qa": qa_statuses[0] if len(set(qa_statuses)) == 1 else qa_statuses,
                }
            )

            stats = evidence.setdefault("visual_stats", {})
            stats.setdefault("diagrams_generated", len(db_assets))

        evidence["has_diagrams"] = bool(evidence["visual_assets"] or evidence["db_assets"])
        if evidence["visual_assets"] and "verified_files" not in evidence["scores_summary"]:
            evidence["scores_summary"]["verified_files"] = len(evidence["visual_assets"])

        return evidence

    async def _run_checks(self, evidence: Dict[str, Any]) -> List[Issue]:
        """Run quality checks on visual assets."""
        issues = []

        if not VISUAL_AVAILABLE:
            issues.append(
                self.add_issue(
                    code="VIS_UNAVAILABLE",
                    message="Visual layer (PaperBanana) not installed",
                    severity=Severity.INFO,
                    suggestion="Install with: pip install paperbanana",
                )
            )
            return issues

        if not evidence.get("has_diagrams"):
            issues.append(
                self.add_issue(
                    code="VIS_NO_DIAGRAMS",
                    message="No diagrams found in session archive or visual_assets DB",
                    severity=Severity.INFO,
                    suggestion="Session may not have had diagrammable findings",
                )
            )
            return issues

        # Verify all DB-referenced PNG files exist on disk
        for missing in evidence.get("missing_files", []):
            issues.append(
                self.add_issue(
                    code="VIS_MISSING_FILE",
                    message=f"Indexed visual asset file is missing on disk: {missing}",
                    severity=Severity.ERROR,
                    suggestion="Regenerate the missing PNG or update visual_assets.png_path",
                )
            )

        # Evaluate DB critic_scores when present
        for asset in evidence.get("db_assets", []):
            scores = asset.get("critic_scores", {})
            if str(scores.get("pixel_qa", "")).lower() == "fail":
                issues.append(
                    self.add_issue(
                        code="VIS_PIXEL_QA_FAIL",
                        message=f"Visual asset {asset.get('id')} failed pixel QA",
                        severity=Severity.WARNING,
                    )
                )
            for dim in ("faithfulness", "readability", "conciseness", "aesthetics"):
                val = scores.get(dim)
                if isinstance(val, (int, float)) and val < 0.5:
                    issues.append(
                        self.add_issue(
                            code="VIS_LOW_DIMENSION_SCORE",
                            message=f"Visual asset {asset.get('id')} scored {val:.2f} on {dim}",
                            severity=Severity.WARNING,
                        )
                    )

        visual_stats = evidence.get("visual_stats", {})

        # Check diagram count
        count = visual_stats.get("diagrams_generated", len(evidence.get("visual_assets", [])))
        if count == 0:
            issues.append(
                self.add_issue(
                    code="VIS_ZERO_GENERATED",
                    message="Visual layer ran but generated 0 diagrams",
                    severity=Severity.WARNING,
                    suggestion="Check if findings have sufficient methodology text (>50 chars)",
                )
            )

        # Check cost
        cost = visual_stats.get("total_cost", 0)
        if cost > 2.0:
            issues.append(
                self.add_issue(
                    code="VIS_BUDGET_HIGH",
                    message=f"Visual generation cost (${cost:.2f}) exceeds session budget ($2.00)",
                    severity=Severity.WARNING,
                )
            )

        return issues

    def _calculate_confidence(
        self, evidence: Dict[str, Any], issues: List[Issue]
    ) -> float:
        """Calculate confidence based on visual quality."""
        if not evidence.get("has_diagrams"):
            return 0.5  # Neutral — no diagrams isn't a failure

        # Start from high confidence and deduct for issues
        confidence = 0.9

        error_count = sum(
            1 for i in issues if i.severity in (Severity.ERROR, Severity.CRITICAL)
        )
        warning_count = sum(1 for i in issues if i.severity == Severity.WARNING)

        confidence -= error_count * 0.2
        confidence -= warning_count * 0.1

        return max(0.0, min(1.0, confidence))
