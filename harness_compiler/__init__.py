"""Sovereign Meta-Harness Compiler core package."""

from __future__ import annotations

from .agy_exporter import ConvergenceReport, export_antigravity_plugin
from .backfill import DEFAULT_AUDIT_JSON, backfill_top100, fetch_arxiv_metadata
from .models import (
    CompileRunReceipt,
    EvalTask,
    FileRotSummary,
    FreehandMeter,
    ModelRoutingStats,
    PaperBridgeProposal,
    PersonalEvalSuite,
    RotAuditReport,
    RuleRecord,
    SkillAuditEntry,
    SkillCurationReport,
    estimate_tokens,
    is_ezra_path,
    to_dict,
    utc_now_iso,
)
from .store import (
    ANTIGRAVITY_DB,
    COMPILER_DB,
    COMPILER_HOME,
    CompilerStore,
    open_antigravity_ro,
)

__version__ = "0.1.0"

__all__ = [
    "ANTIGRAVITY_DB",
    "COMPILER_DB",
    "COMPILER_HOME",
    "CompilerStore",
    "CompileRunReceipt",
    "ConvergenceReport",
    "DEFAULT_AUDIT_JSON",
    "EvalTask",
    "FileRotSummary",
    "FreehandMeter",
    "ModelRoutingStats",
    "PaperBridgeProposal",
    "PersonalEvalSuite",
    "RotAuditReport",
    "RuleRecord",
    "SkillAuditEntry",
    "SkillCurationReport",
    "__version__",
    "backfill_top100",
    "estimate_tokens",
    "export_antigravity_plugin",
    "fetch_arxiv_metadata",
    "is_ezra_path",
    "open_antigravity_ro",
    "to_dict",
    "utc_now_iso",
]
