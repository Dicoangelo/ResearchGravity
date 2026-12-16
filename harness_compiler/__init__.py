"""Sovereign Meta-Harness Compiler core package."""

from __future__ import annotations

from .agy_exporter import ConvergenceReport, export_antigravity_plugin
from .backfill import DEFAULT_AUDIT_JSON, backfill_top100, fetch_arxiv_metadata
from .frontier_arbitrage import (
    ArbitrageMatch,
    ColosseumAuditResult,
    CureRotReport,
    FrontierArbitrageReport,
    MindVirusAlert,
    PlaceboControlResult,
    RotPatchArtifact,
    audit_colosseum_collusion,
    cure_rot_patches,
    detect_mind_viruses,
    run_dead_salmon_placebo,
    run_frontier_arbitrage,
)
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
    "ArbitrageMatch",
    "COMPILER_DB",
    "COMPILER_HOME",
    "ColosseumAuditResult",
    "CompilerStore",
    "CompileRunReceipt",
    "ConvergenceReport",
    "CureRotReport",
    "DEFAULT_AUDIT_JSON",
    "EvalTask",
    "FileRotSummary",
    "FreehandMeter",
    "FrontierArbitrageReport",
    "MindVirusAlert",
    "ModelRoutingStats",
    "PaperBridgeProposal",
    "PersonalEvalSuite",
    "PlaceboControlResult",
    "RotAuditReport",
    "RotPatchArtifact",
    "RuleRecord",
    "SkillAuditEntry",
    "SkillCurationReport",
    "__version__",
    "audit_colosseum_collusion",
    "backfill_top100",
    "cure_rot_patches",
    "detect_mind_viruses",
    "estimate_tokens",
    "export_antigravity_plugin",
    "fetch_arxiv_metadata",
    "is_ezra_path",
    "open_antigravity_ro",
    "run_dead_salmon_placebo",
    "run_frontier_arbitrage",
    "to_dict",
    "utc_now_iso",
]
