"""
╔══════════════════════════════════════════════════════════════════╗
║  CHRONICLE — agent.py                                            ║
║  Session 11.2: Model Quantization                                ║
╚══════════════════════════════════════════════════════════════════╝

Changes in Session 11.2 (all additions — nothing removed):
  - CHRONICLE_AGENTS extended: precision, model_size_b, gpu_tier,
    monthly_gpu_cost_usd added to each agent entry
  - TASK_SURVIVABILITY_MATRIX: new constant
  - CHRONICLE_CALIBRATION_DATASET: 30 domain-specific samples
  - GPU_TIER_COSTS: monthly GPU cost reference dict
  - calculate_tiered_vram_budget(): per-agent precision, replaces
    uniform budget for production planning
  - calculate_monthly_gpu_cost(): three deployment scenarios
  - task_survivability_matrix(): queryable function
  - chronicle_infer(): updated with tier-aware system prompt
  - run_session_verification(): replaced with 5 new S11.2 checks
"""

# ── Imports (Session 11.1 — unchanged) ───────────────────────────
import asyncio
import aiohttp
import ssl
import certifi
import time
import statistics
import json
import os
from typing import Optional
from pydantic import BaseModel
from google import genai

# ── Configuration (Session 11.1 — unchanged) ─────────────────────
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL = "gemini-2.5-flash"
GEMINI_REST_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{MODEL}:generateContent"
)

if not GEMINI_API_KEY:
    raise EnvironmentError(
        "GEMINI_API_KEY environment variable is not set. "
        "Export it before running Chronicle."
    )

genai_client = genai.Client(api_key=GEMINI_API_KEY)

# ── Chronicle Agent Roles (Session 11.2 — EXTENDED) ──────────────
# Session 11.1 left: 'role' and 'tier' keys per agent.
# Session 11.2 adds: 'precision', 'model_size_b', 'gpu_tier',
#   'monthly_gpu_cost_usd', 'survivability_note'.
# These are the permanent tier assignments for Chronicle.
# Session 11.3 uses these to configure max_model_len per agent.
CHRONICLE_AGENTS = {
    "ingestion": {
        "role":                 "Parse and normalise raw data from all 5 sources",
        "tier":                 "utility",
        "precision":            "int4",           # S11.2: locked
        "model_size_b":         7,                # S11.2: 7B AWQ
        "gpu_tier":             "L4",             # S11.2: 24GB tier
        "monthly_gpu_cost_usd": 450,              # S11.2: ~$450/mo
        "survivability_note":   "Structured parsing — survives INT4",
    },
    "pattern": {
        "role":                 "Find cross-source correlations between data signals",
        "tier":                 "utility",
        "precision":            "int4",           # S11.2: locked
        "model_size_b":         7,
        "gpu_tier":             "L4",
        "monthly_gpu_cost_usd": 450,
        "survivability_note":   "Statistical pattern matching — survives INT4",
    },
    "timeline": {
        "role":                 "Sequence life events from data across all sources",
        "tier":                 "utility",
        "precision":            "int4",           # S11.2: locked
        "model_size_b":         7,
        "gpu_tier":             "L4",
        "monthly_gpu_cost_usd": 450,
        "survivability_note":   "Temporal classification — survives INT4",
    },
    "brutality": {
        "role":                 "Deliver honest cross-source analysis, no softening",
        "tier":                 "frontier",
        "precision":            "fp16",           # S11.2: locked — long-context, multi-constraint
        "model_size_b":         13,               # S11.2: 13B FP16
        "gpu_tier":             "A100-40",        # S11.2: 40GB tier
        "monthly_gpu_cost_usd": 1500,
        "survivability_note":   "Long-context multi-constraint reasoning — requires FP16",
    },
    "synthesis": {
        "role":                 "Produce the final structured analyst brief",
        "tier":                 "frontier",
        "precision":            "fp16",           # S11.2: locked — structured multi-source generation
        "model_size_b":         13,
        "gpu_tier":             "A100-40",
        "monthly_gpu_cost_usd": 1500,
        "survivability_note":   "Multi-source structured generation — requires FP16",
    },
}

# ── VRAM Constants (Session 11.1 — unchanged) ────────────────────
VRAM_BYTES_PER_PARAM = {
    "fp32": 4, "fp16": 2, "int8": 1, "int4": 0.5,
}
KV_CACHE_GB_PER_AGENT_4K  = 2.0
MODEL_WEIGHT_GB_7B_FP16    = 14.0
MODEL_WEIGHT_GB_7B_INT4    = 3.5
CUDA_OVERHEAD_GB           = 2.0
SAFETY_HEADROOM_GB         = 8.0

# ── GPU Tier Cost Reference (Session 11.2) ────────────────────────
# Monthly on-demand cost per GPU instance (approximate, 2024–2025).
# Used by calculate_monthly_gpu_cost().
# Permanent from Session 11.2 onward.
GPU_TIER_COSTS = {
    "T4":      200,    # 16 GB  — dev only
    "L4":      450,    # 24 GB  — utility tier (INT4 7B–13B)
    "A10G":    550,    # 24 GB  — utility tier alternative
    "A100-40": 1500,   # 40 GB  — frontier tier (FP16 13B)
    "A100-80": 1875,   # 80 GB  — frontier tier (FP16 34B–70B)
    "H100-80": 2800,   # 80 GB  — highest throughput
}

# ── Task Survivability Matrix (Session 11.2) ──────────────────────
# Empirical INT4 quality retention across task types.
# Used by task_survivability_matrix() and the /survivability endpoint.
# Permanent from Session 11.2 onward.
TASK_SURVIVABILITY_MATRIX = {
    "intent_classification": {
        "int4_retention_pct": 98,
        "passes_90pct":       True,
        "agent_tier":         "supervisor_int4",
        "reason":             "Coarse category boundary; tolerates individual weight errors",
    },
    "named_entity_extraction": {
        "int4_retention_pct": 95,
        "passes_90pct":       True,
        "agent_tier":         "supervisor_int4",
        "reason":             "Pattern-matching on broad statistical regularities",
    },
    "sentiment_analysis": {
        "int4_retention_pct": 97,
        "passes_90pct":       True,
        "agent_tier":         "supervisor_int4",
        "reason":             "Coarse 3-way classification; extremely error-tolerant",
    },
    "summarisation": {
        "int4_retention_pct": 93,
        "passes_90pct":       True,
        "agent_tier":         "supervisor_int4",
        "reason":             "Broad statistical task; minor fluency variation acceptable",
    },
    "structured_data_parsing": {
        "int4_retention_pct": 93,
        "passes_90pct":       True,
        "agent_tier":         "supervisor_int4",
        "reason":             "Chronicle ingestion task — tolerates INT4 well",
    },
    "temporal_sequencing": {
        "int4_retention_pct": 94,
        "passes_90pct":       True,
        "agent_tier":         "supervisor_int4",
        "reason":             "Timeline ordering is pattern-based; survives INT4",
    },
    "cross_source_correlation": {
        "int4_retention_pct": 91,
        "passes_90pct":       True,
        "agent_tier":         "supervisor_int4",
        "reason":             "Statistical pattern finding — marginal but passes threshold",
    },
    "structured_generation": {
        "int4_retention_pct": 88,
        "passes_90pct":       False,
        "agent_tier":         "specialist_fp16",
        "reason":             "JSON schema compliance degrades at INT4; downstream failures",
    },
    "long_context_coherence": {
        "int4_retention_pct": 85,
        "passes_90pct":       False,
        "agent_tier":         "specialist_fp16",
        "reason":             "Attention weight errors cause contradiction across long outputs",
    },
    "multi_constraint_reasoning": {
        "int4_retention_pct": 83,
        "passes_90pct":       False,
        "agent_tier":         "specialist_fp16",
        "reason":             "Simultaneous constraint satisfaction degrades under quantization",
    },
    "code_generation": {
        "int4_retention_pct": 81,
        "passes_90pct":       False,
        "agent_tier":         "specialist_fp16",
        "reason":             "Syntax correctness and multi-step logic degrade significantly at INT4",
    },
}

# ── Chronicle Calibration Dataset (Session 11.2) ──────────────────
# 30 domain-specific samples for AWQ calibration.
# These are passed to AutoAWQ during quantization of Chronicle's
# utility-tier agents to identify which weight channels to protect.
# Categories map to the 5 Chronicle data sources.
# Permanent from Session 11.2 onward.
CHRONICLE_CALIBRATION_DATASET = [
    # ── Spotify / listening data (6 samples) ──────────────────────
    {
        "sample_id": 1, "source": "spotify",
        "text": "My Spotify data for the last 30 days: top artists are Radiohead (42 plays), Kendrick Lamar (38 plays), Mac DeMarco (31 plays). Listening sessions peak between 11pm and 2am on weekdays. Skip rate is highest on Monday mornings. Average session length has dropped from 47 minutes to 22 minutes over the last 6 weeks.",
        "expected_task": "structured_data_parsing",
    },
    {
        "sample_id": 2, "source": "spotify",
        "text": "Playlist: Late Night Coding. 94 songs. Total duration 6h 12m. Most played: Boards of Canada - Roygbiv (11 plays this month). Genre distribution: 62% ambient/electronic, 28% lo-fi hip hop, 10% post-rock. Added 14 new songs this week, removed 0.",
        "expected_task": "structured_data_parsing",
    },
    {
        "sample_id": 3, "source": "spotify",
        "text": "Listening history export. 2024-03-01 23:14: Thom Yorke - Unmade (skipped at 0:42). 2024-03-01 23:15: Burial - Archangel (played full). 2024-03-01 23:21: The National - Bloodbuzz Ohio (played full). 2024-03-01 23:25: Bon Iver - Holocene (skipped at 1:03). Pattern: skips increase after midnight.",
        "expected_task": "temporal_sequencing",
    },
    {
        "sample_id": 4, "source": "spotify",
        "text": "Monthly wrapped summary. Minutes listened: 4,847. Top genre: Indie Rock (34%). Mood index (Spotify valence average): 0.28 out of 1.0 — below baseline of 0.41 from 6 months ago. New artists discovered: 3. Listening streak: 31 consecutive days.",
        "expected_task": "structured_data_parsing",
    },
    {
        "sample_id": 5, "source": "spotify",
        "text": "Cross-reference: Spotify listening peaks correlate with GitHub commit timestamps. On days with commits after 10pm, Radiohead plays increased 40%. On days with no commits, listening sessions start 2 hours earlier on average and genre shifts toward upbeat pop.",
        "expected_task": "cross_source_correlation",
    },
    {
        "sample_id": 6, "source": "spotify",
        "text": "Artist loyalty analysis. Artists with 3+ months of continuous listening: Radiohead (14 months), Burial (9 months), Mac DeMarco (7 months). Artists dropped after 1 listen this year: 47. Artists started in 2024 still active: 2 of 31. Churn rate: 94%.",
        "expected_task": "temporal_sequencing",
    },

    # ── Finance / transactions (6 samples) ────────────────────────
    {
        "sample_id": 7, "source": "finance",
        "text": "Transaction log March 2024. Uber Eats: £147 (9 orders). Deliveroo: £93 (6 orders). Tesco: £38 (2 visits). Gym membership: £45 (cancelled 14 March). Netflix: £15.99. Spotify Premium: £10.99. Amazon: £234 (3 orders, all placed between 11pm and 1am). Total outflow: £1,847.",
        "expected_task": "structured_data_parsing",
    },
    {
        "sample_id": 8, "source": "finance",
        "text": "Savings rate by month. January: 18%. February: 12%. March: 4%. April: -3% (net withdrawal). Savings account balance: £2,140 down from £3,890 in January. Emergency fund target: 3 months expenses = £6,300. Current coverage: 10 days.",
        "expected_task": "temporal_sequencing",
    },
    {
        "sample_id": 9, "source": "finance",
        "text": "Spending category breakdown Q1 2024. Food delivery: £428 (23%). Subscriptions: £89 (5%). Transport: £312 (17%). Groceries: £156 (8%). Entertainment: £203 (11%). Impulse purchases flagged by bank: 14 transactions totalling £387. All 14 placed after 10pm.",
        "expected_task": "structured_data_parsing",
    },
    {
        "sample_id": 10, "source": "finance",
        "text": "Recurring charge audit. Active subscriptions: 11. Subscriptions not used in 30 days: 4 (Adobe £54, Notion £16, Duolingo £7, unused gym £45). Total monthly spend on unused subscriptions: £122. Annual waste projection: £1,464.",
        "expected_task": "named_entity_extraction",
    },
    {
        "sample_id": 11, "source": "finance",
        "text": "Finance + GitHub correlation. Highest spend months (March, July) align with lowest commit months. In months with 100+ commits, food delivery spend drops 34% and grocery spend increases 28%. Hypothesis: high-output work periods correlate with better self-maintenance.",
        "expected_task": "cross_source_correlation",
    },
    {
        "sample_id": 12, "source": "finance",
        "text": "Income vs expenditure timeline. January surplus: £890. February surplus: £340. March deficit: £210. April deficit: £580. Current trajectory: 6-week cash-flow negative. Last 4 Amazon purchases total: £612. All placed within 2 hours of GitHub force-push events.",
        "expected_task": "temporal_sequencing",
    },

    # ── GitHub / commit activity (6 samples) ──────────────────────
    {
        "sample_id": 13, "source": "github",
        "text": "Commit activity last 90 days. Total commits: 847. Commits between 9pm and 1am: 619 (73%). Commits on weekends: 0. Force pushes to main: 14. PRs opened: 22. PRs merged: 8. PRs open >30 days: 6. Longest PR open: 67 days. Repositories: 4 active, 11 abandoned.",
        "expected_task": "structured_data_parsing",
    },
    {
        "sample_id": 14, "source": "github",
        "text": "Language drift analysis. 2022: 80% Python, 20% JavaScript. 2023: 65% Python, 30% JavaScript, 5% TypeScript. 2024: 45% Python, 20% JavaScript, 35% TypeScript. Commit message quality score (using conventional commits): 2022: 71%, 2023: 58%, 2024: 41%.",
        "expected_task": "temporal_sequencing",
    },
    {
        "sample_id": 15, "source": "github",
        "text": "Repository health audit. chronicle: last commit 2 days ago, 0 tests, 0 CI, README complete. side-project-alpha: last commit 8 months ago, 847 commits, 0 releases. side-project-beta: created January, 3 commits, never opened again. abandoned-saas: 1,200 commits, deleted by author.",
        "expected_task": "named_entity_extraction",
    },
    {
        "sample_id": 16, "source": "github",
        "text": "Commit pattern analysis by hour. Peak hours: 22:00 (127 commits), 23:00 (198 commits), 00:00 (143 commits), 01:00 (89 commits). Trough hours: 09:00 (3 commits), 10:00 (7 commits), 14:00 (11 commits). No commits in any calendar year between 06:00 and 08:00.",
        "expected_task": "temporal_sequencing",
    },
    {
        "sample_id": 17, "source": "github",
        "text": "Force push events correlated with finance data. 14 force pushes to main this year. Within 3 hours of each force push: 11 of 14 cases show a transaction on Uber Eats or Amazon. Mean spend within the 3-hour window: £43. Interpretation: force pushes may correlate with stress-spend episodes.",
        "expected_task": "cross_source_correlation",
    },
    {
        "sample_id": 18, "source": "github",
        "text": "PR review lag analysis. Average time from PR open to first review: 12 days. Average time from first review to merge: 31 days. All 6 PRs open >30 days are authored by the same user. Pattern: code is written in late-night bursts but review follow-through consistently stalls.",
        "expected_task": "structured_data_parsing",
    },

    # ── Fitness / health (6 samples) ──────────────────────────────
    {
        "sample_id": 19, "source": "fitness",
        "text": "Apple Health export March 2024. Steps per day average: 3,847 (recommended: 8,000). Active calories: 187/day (target: 400). Exercise minutes: 12/day (target: 30). Resting heart rate trend: 68 bpm January → 74 bpm March (+9%). Sleep average: 5h 42m. Deep sleep: 48 minutes.",
        "expected_task": "structured_data_parsing",
    },
    {
        "sample_id": 20, "source": "fitness",
        "text": "Gym attendance log. January: 11 sessions. February: 6 sessions. March: 2 sessions (membership cancelled mid-month). Last gym session: 19 March. Reason for cancellation noted in bank statement memo: 'not using it'. Body weight log: +4.2 kg since January.",
        "expected_task": "temporal_sequencing",
    },
    {
        "sample_id": 21, "source": "fitness",
        "text": "Sleep timeline. Bedtime average: 01:47. Wake time average: 09:12. Sleep duration: 7h 25m average, but sleep quality score (Oura): 62/100. REM sleep: 18% (recommended: 20–25%). Sleep debt accumulated this week: 4h 20m. Nights with sleep <6h: 8 of last 30.",
        "expected_task": "temporal_sequencing",
    },
    {
        "sample_id": 22, "source": "fitness",
        "text": "Fitness + GitHub correlation. On days with >50 commits, step count averages 2,100 (vs 4,900 on low-commit days). High-commit weeks show resting heart rate 6 bpm higher than baseline. Deep sleep duration drops 31% in weeks with >200 commits.",
        "expected_task": "cross_source_correlation",
    },
    {
        "sample_id": 23, "source": "fitness",
        "text": "Movement pattern analysis. Sedentary time average: 14.2 hours per day. Longest sedentary streak this month: 22 hours continuous. Movement breaks (stand alerts dismissed): 147 of 210 (70% dismissed). Days with zero outdoor movement: 18 of 31.",
        "expected_task": "structured_data_parsing",
    },
    {
        "sample_id": 24, "source": "fitness",
        "text": "Heart rate variability trend. HRV average January: 52ms. HRV average February: 48ms. HRV average March: 41ms. Below 40ms threshold (indicator of physiological stress): 7 days in March. Correlation with late-night commits: HRV lowest on days following >3 hours of late-night coding.",
        "expected_task": "cross_source_correlation",
    },

    # ── Journal / notes (6 samples) ───────────────────────────────
    {
        "sample_id": 25, "source": "journal",
        "text": "2024-03-04. Couldn't focus today. Opened 14 browser tabs about side project ideas. Closed all of them. Spent 3 hours on Twitter. Ordered Uber Eats at 11pm. Pushed one commit at 00:30 that immediately got force-pushed to main. Going to sleep.",
        "expected_task": "sentiment_analysis",
    },
    {
        "sample_id": 26, "source": "journal",
        "text": "2024-03-11. Good day. Shipped the auth module. 47 commits. PR up. Actually went outside for 40 minutes. Cooked dinner instead of ordering. Listened to Tame Impala not Radiohead. Bedtime 11:30pm which is early for me. HRV was 58ms this morning — highest in weeks.",
        "expected_task": "sentiment_analysis",
    },
    {
        "sample_id": 27, "source": "journal",
        "text": "2024-02-28. The side project has 1,200 commits and zero users. I keep telling people I'm working on it. I deleted the repo tonight. I don't know if that was the right call. Ordered food. Listened to Radiohead. Didn't commit to anything else.",
        "expected_task": "sentiment_analysis",
    },
    {
        "sample_id": 28, "source": "journal",
        "text": "Recurring themes in journal entries this quarter. Mentioned: 'tired' (34 times), 'tomorrow' (67 times), 'should have' (28 times), 'eventually' (41 times), 'just need to' (53 times). Words not appearing: 'done', 'shipped', 'finished'. Single most common phrase: 'going to sleep'.",
        "expected_task": "named_entity_extraction",
    },
    {
        "sample_id": 29, "source": "journal",
        "text": "2024-03-19. Cancelled the gym. Told myself it was because I wasn't using it. The truth is I stopped going in February when the project started going badly and I was embarrassed to leave the house for something non-essential when the code wasn't working.",
        "expected_task": "sentiment_analysis",
    },
    {
        "sample_id": 30, "source": "journal",
        "text": "Journal + all-source pattern summary. 8 of the 10 worst journal sentiment days align with: Radiohead in top 3 plays, food delivery >£25, GitHub commits between midnight and 2am, step count <2,000, HRV <45ms. 3 of these 5 signals appearing on the same day predicts a negative journal entry with 84% accuracy.",
        "expected_task": "cross_source_correlation",
    },
]


# ── Pydantic Schemas (Session 11.1 — unchanged) ───────────────────

class AnalysisRequest(BaseModel):
    """
    What it does:   Defines a valid Chronicle analysis request.
    When called:    On every POST to /analyze (api.py).
    Returns:        Validated request object.
    Introduced:     Session 11.1. Permanent.
    """
    question:     str
    data_sources: list[str] = []
    depth:        str = "standard"


class BenchmarkResult(BaseModel):
    """
    What it does:   Stores timing metrics for a single inference request.
    When called:    Populated by chronicle_infer().
    Returns:        Structured metrics dict.
    Introduced:     Session 11.1. Permanent.
    """
    request_id:                int
    ttft_seconds:              Optional[float] = None
    total_latency_seconds:     Optional[float] = None
    approximate_output_tokens: int = 0
    tpot_seconds:              Optional[float] = None
    status:                    str = "error"
    error_message:             Optional[str] = None
    response_text:             Optional[str] = None  # S11.2: added for richer UI


# ── VRAM Budget — Uniform (Session 11.1 — unchanged) ─────────────

def calculate_chronicle_vram_budget(precision: str = "fp16") -> dict:
    """
    What it does:   Calculates VRAM assuming ONE precision for all 5 agents.
                    Kept from Session 11.1 for backward compatibility.
                    Use calculate_tiered_vram_budget() for production planning.
    When called:    /vram-budget?precision= endpoint and VRAM toggle in UI.
    Returns:        Dict with per-component VRAM breakdown and total.
    Introduced:     Session 11.1. Permanent.
    """
    bytes_per_param = VRAM_BYTES_PER_PARAM.get(precision, 2)
    weight_gb = (7_000_000_000 * bytes_per_param) / (1024 ** 3)
    kv_total  = len(CHRONICLE_AGENTS) * KV_CACHE_GB_PER_AGENT_4K
    total_gb  = weight_gb + kv_total + CUDA_OVERHEAD_GB + SAFETY_HEADROOM_GB

    return {
        "precision":         precision,
        "weight_gb":         round(weight_gb, 1),
        "kv_cache_total_gb": round(kv_total, 1),
        "agents":            len(CHRONICLE_AGENTS),
        "kv_per_agent_gb":   KV_CACHE_GB_PER_AGENT_4K,
        "cuda_overhead_gb":  CUDA_OVERHEAD_GB,
        "safety_buffer_gb":  SAFETY_HEADROOM_GB,
        "total_required_gb": round(total_gb, 1),
        "recommended_gpu":   "A100-40GB" if total_gb <= 40 else "A100-80GB",
        "note":              "Uniform precision — use /vram-budget/tiered for production",
    }


# ── VRAM Budget — Tiered (Session 11.2) ──────────────────────────

def calculate_tiered_vram_budget() -> dict:
    """
    What it does:   Calculates Chronicle's VRAM budget using the ACTUAL
                    precision tier assigned to each agent in CHRONICLE_AGENTS.
                    Utility agents run INT4 (3.5 GB for 7B).
                    Frontier agents run FP16 (26 GB for 13B).
                    This is the production-accurate VRAM requirement.
    When called:    /vram-budget/tiered endpoint, cost model, S11.3 config.
    Returns:        Dict with per-agent VRAM breakdown and two totals:
                    s11_1_baseline (uniform FP16) vs s11_2_tiered.
    Introduced:     Session 11.2. Permanent.
    """
    per_agent = {}
    total_weights_gb = 0.0

    for name, info in CHRONICLE_AGENTS.items():
        bytes_pp    = VRAM_BYTES_PER_PARAM[info["precision"]]
        weight_gb   = (info["model_size_b"] * 1_000_000_000 * bytes_pp) / (1024 ** 3)
        kv_gb       = KV_CACHE_GB_PER_AGENT_4K
        agent_total = weight_gb + kv_gb
        total_weights_gb += weight_gb

        per_agent[name] = {
            "precision":      info["precision"],
            "model_size_b":   info["model_size_b"],
            "gpu_tier":       info["gpu_tier"],
            "weight_gb":      round(weight_gb, 1),
            "kv_cache_gb":    kv_gb,
            "agent_total_gb": round(agent_total, 1),
        }

    kv_total     = len(CHRONICLE_AGENTS) * KV_CACHE_GB_PER_AGENT_4K
    tiered_total = total_weights_gb + kv_total + CUDA_OVERHEAD_GB + 4.0  # reduced buffer

    # S11.1 baseline for comparison (uniform 7B FP16)
    s11_1_baseline = (
        len(CHRONICLE_AGENTS) * MODEL_WEIGHT_GB_7B_FP16
        + kv_total
        + CUDA_OVERHEAD_GB
        + SAFETY_HEADROOM_GB
    )

    return {
        "per_agent":         per_agent,
        "total_weights_gb":  round(total_weights_gb, 1),
        "kv_cache_total_gb": round(kv_total, 1),
        "cuda_overhead_gb":  CUDA_OVERHEAD_GB,
        "safety_buffer_gb":  4.0,
        "tiered_total_gb":   round(tiered_total, 1),
        "s11_1_baseline_gb": round(s11_1_baseline, 1),
        "vram_saved_gb":     round(s11_1_baseline - tiered_total, 1),
        "recommended_gpu":   "A100-40GB" if tiered_total <= 40 else "A100-80GB",
        "note": (
            "Tiered budget: utility agents INT4, frontier agents FP16. "
            "Session 11.3 applies max_model_len per agent to lock KV cache growth."
        ),
    }


# ── Monthly GPU Cost Model (Session 11.2) ────────────────────────

def calculate_monthly_gpu_cost() -> dict:
    """
    What it does:   Calculates monthly GPU infrastructure cost for
                    Chronicle's 5-agent swarm across three deployment scenarios.
    When called:    /cost-model endpoint and cost card in dashboard.
    Returns:        Dict with three scenarios and per-agent cost breakdown.
    Introduced:     Session 11.2. Permanent.
    """
    per_agent_cost = {
        name: info["monthly_gpu_cost_usd"]
        for name, info in CHRONICLE_AGENTS.items()
    }

    # Scenario A: all agents on A100-80 (naive, no tiering)
    scenario_a_monthly = len(CHRONICLE_AGENTS) * GPU_TIER_COSTS["A100-80"]

    # Scenario B: utility on L4, frontier on A100-40 (S11.2 tiered)
    scenario_b_monthly = sum(per_agent_cost.values())

    # Scenario C: utility on A10G (slight throughput bump), frontier on A100-40
    scenario_c_monthly = (
        3 * GPU_TIER_COSTS["A10G"]
        + 2 * GPU_TIER_COSTS["A100-40"]
    )

    return {
        "per_agent_monthly_usd": per_agent_cost,
        "scenarios": {
            "A_all_a100_no_tiering": {
                "label":                "All A100-80, no tiering (naive)",
                "monthly_usd":          scenario_a_monthly,
                "annual_usd":           scenario_a_monthly * 12,
                "annual_savings_vs_a":  0,
            },
            "B_tiered_l4_a100": {
                "label":                "Tiered: L4 utility + A100-40 frontier (S11.2)",
                "monthly_usd":          scenario_b_monthly,
                "annual_usd":           scenario_b_monthly * 12,
                "annual_savings_vs_a":  (scenario_a_monthly - scenario_b_monthly) * 12,
            },
            "C_tiered_a10g_a100": {
                "label":                "Tiered: A10G utility + A100-40 frontier",
                "monthly_usd":          scenario_c_monthly,
                "annual_usd":           scenario_c_monthly * 12,
                "annual_savings_vs_a":  (scenario_a_monthly - scenario_c_monthly) * 12,
            },
        },
        "recommended_scenario": "B_tiered_l4_a100",
        "note": "Session 11.2 baseline. Semantic caching in S14.1 reduces effective GPU-hours further.",
    }


# ── Task Survivability Query (Session 11.2) ───────────────────────

def task_survivability_matrix(task_type: str = None) -> dict:
    """
    What it does:   Returns the survivability profile for one task type
                    or the full matrix if no task_type is given.
    When called:    /survivability endpoint in api.py.
    Returns:        Dict with INT4 retention %, tier assignment, and reason.
    Introduced:     Session 11.2. Permanent.
    """
    if task_type:
        result = TASK_SURVIVABILITY_MATRIX.get(task_type)
        if not result:
            return {
                "error":       f"Unknown task type: {task_type}",
                "valid_types": list(TASK_SURVIVABILITY_MATRIX.keys()),
            }
        return {task_type: result}
    return TASK_SURVIVABILITY_MATRIX


# ── Tier-Aware Inference (Session 11.2 — UPDATED) ────────────────

async def chronicle_infer(
    session: aiohttp.ClientSession,
    question: str,
    agent_name: str,
    request_id: int,
) -> BenchmarkResult:
    """
    What it does:   Fires one inference request for a named Chronicle agent.
                    Session 11.2 update: system prompt is now tier-aware.
                    Utility agents (INT4) receive a concise, pattern-focused prompt.
                    Frontier agents (FP16) receive a deep, multi-constraint prompt.
    When called:    By run_concurrent_analysis() for each agent slot.
    Returns:        BenchmarkResult with TTFT, TPOT, and response_text.
    Introduced:     Session 11.1. Updated Session 11.2. Permanent.
    """
    result     = BenchmarkResult(request_id=request_id)
    agent_info = CHRONICLE_AGENTS[agent_name]
    tier       = agent_info["tier"]

    # ── Tier-aware prompt construction (Session 11.2) ─────────────
    if tier == "utility":
        agent_prompt = (
            f"You are Chronicle's {agent_name} agent running on an INT4-quantized model. "
            f"Your role: {agent_info['role']}. "
            f"Task type this agent handles: {agent_info['survivability_note']}. "
            f"The user's question: {question}. "
            f"Respond with a brief, structured 2-sentence analysis. "
            f"Focus on patterns and classifications, not nuanced reasoning."
        )
    else:
        agent_prompt = (
            f"You are Chronicle's {agent_name} agent running on a full-precision FP16 model. "
            f"Your role: {agent_info['role']}. "
            f"Task type: {agent_info['survivability_note']}. "
            f"The user's question: {question}. "
            f"Respond with a substantive 3-4 sentence analysis. "
            f"This agent requires full precision because it performs multi-constraint "
            f"reasoning across data sources. Do not soften findings."
        )

    payload = {
        "contents": [{"parts": [{"text": agent_prompt}]}],
        "generationConfig": {"maxOutputTokens": 512, "temperature": 0.7},
    }

    try:
        request_start = time.monotonic()

        async with session.post(
            GEMINI_REST_URL,
            json=payload,
            params={"key": GEMINI_API_KEY},
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            first_token_time = time.monotonic()
            body = await response.json()
            complete_time = time.monotonic()

            if response.status != 200:
                err = body.get("error", {}).get("message", f"HTTP {response.status}")
                result.error_message = err
                return result

            candidates = body.get("candidates", [])
            if not candidates:
                result.error_message = "No candidates returned"
                return result

            text = ""
            for part in candidates[0].get("content", {}).get("parts", []):
                text += part.get("text", "")

            approx_tokens = max(len(text.split()), 1)
            ttft  = first_token_time - request_start
            total = complete_time - request_start
            tpot  = (total - ttft) / approx_tokens

            result.ttft_seconds              = round(ttft, 4)
            result.total_latency_seconds     = round(total, 4)
            result.approximate_output_tokens = approx_tokens
            result.tpot_seconds              = round(tpot, 6)
            result.status                    = "success"
            result.response_text             = text   # S11.2: now returned

    except aiohttp.ClientError as e:
        result.error_message = f"ClientError: {str(e)}"
    except Exception as e:
        result.error_message = f"Exception: {str(e)}"

    return result


# ── Concurrent Analysis Runner (Session 11.1 — unchanged) ─────────

async def run_concurrent_analysis(question: str) -> dict:
    """
    What it does:   Fires all 5 Chronicle agents simultaneously.
    When called:    By /analyze endpoint in api.py.
    Returns:        Per-agent results and aggregate timing metrics.
    Introduced:     Session 11.1. Permanent.
    """
    ssl_ctx   = ssl.create_default_context(cafile=certifi.where())
    connector = aiohttp.TCPConnector(limit=len(CHRONICLE_AGENTS), ssl=ssl_ctx)
    agent_names = list(CHRONICLE_AGENTS.keys())

    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            asyncio.create_task(
                chronicle_infer(session, question, name, idx + 1)
            )
            for idx, name in enumerate(agent_names)
        ]
        wall_start   = time.monotonic()
        raw_results  = await asyncio.gather(*tasks, return_exceptions=True)
        wall_elapsed = time.monotonic() - wall_start

    results     = {}
    ttft_values = []

    for name, raw in zip(agent_names, raw_results):
        if isinstance(raw, Exception):
            results[name] = {"status": "error", "error_message": str(raw)}
        else:
            results[name] = raw.model_dump()
            if raw.status == "success" and raw.ttft_seconds is not None:
                ttft_values.append(raw.ttft_seconds)

    metrics = {
        "wall_clock_seconds": round(wall_elapsed, 3),
        "agents_succeeded":   sum(1 for r in results.values() if r.get("status") == "success"),
        "agents_total":       len(CHRONICLE_AGENTS),
    }
    if ttft_values:
        metrics["mean_ttft_seconds"] = round(statistics.mean(ttft_values), 3)
        metrics["max_ttft_seconds"]  = round(max(ttft_values), 3)
        metrics["min_ttft_seconds"]  = round(min(ttft_values), 3)

    return {"agent_results": results, "metrics": metrics}


# ── Session Verification (Session 11.2 — REPLACED) ───────────────

def run_session_verification() -> dict:
    """
    ┌─────────────────────────────────────────────────────────────┐
    │  SESSION 11.2 — VERIFICATION TEST                           │
    ├─────────────────────────────────────────────────────────────┤
    │  WHAT THIS TESTS:                                           │
    │    - All 5 agents have precision, model_size_b, gpu_tier    │
    │    - Tiered VRAM budget is lower than uniform FP16 budget   │
    │    - Task survivability matrix returns correct tier for     │
    │      at least one INT4-safe and one FP16-required task      │
    │    - Monthly cost model returns 3 scenarios                 │
    │    - Calibration dataset has 30 samples across 5 sources    │
    ├─────────────────────────────────────────────────────────────┤
    │  PASS CRITERIA:                                             │
    │    ✓ All 5 agents have 'precision' key set                  │
    │    ✓ Tiered VRAM total < uniform FP16 total                 │
    │    ✓ Survivability: summarisation passes, code_gen fails    │
    │    ✓ Cost model returns 3 scenarios with annual savings     │
    │    ✓ Calibration dataset has exactly 30 samples, 5 sources  │
    ├─────────────────────────────────────────────────────────────┤
    │  WHAT A PASS PROVES:                                        │
    │    Chronicle's quantization tier assignments are locked.    │
    │    The VRAM budget is accurate for tiered deployment.       │
    │    Cost model is ready for Session 11.3 GPU configuration.  │
    └─────────────────────────────────────────────────────────────┘
    """
    checks = []
    start  = time.monotonic()

    # CHECK 1: All 5 agents have precision key locked
    required_keys = {"precision", "model_size_b", "gpu_tier", "monthly_gpu_cost_usd"}
    agents_complete = all(
        required_keys.issubset(info.keys())
        for info in CHRONICLE_AGENTS.values()
    )
    precision_summary = {
        name: info.get("precision", "MISSING")
        for name, info in CHRONICLE_AGENTS.items()
    }
    checks.append({
        "label":  "All 5 agents have precision, model_size_b, gpu_tier assigned",
        "passed": agents_complete,
        "note":   str(precision_summary),
    })

    # CHECK 2: Tiered VRAM < S11.1 naive baseline (5 × 7B FP16 per agent)
    try:
        tiered    = calculate_tiered_vram_budget()
        tiered_ok = tiered["tiered_total_gb"] < tiered["s11_1_baseline_gb"]
        checks.append({
            "label":  "Tiered VRAM budget < uniform FP16 budget",
            "passed": tiered_ok,
            "note": (
                f"Tiered: {tiered['tiered_total_gb']} GB  "
                f"vs  S11.1 naive baseline: {tiered['s11_1_baseline_gb']} GB  "
                f"— saved {tiered['vram_saved_gb']} GB"
            ),
        })
    except Exception as e:
        checks.append({"label": "Tiered VRAM budget calculation", "passed": False, "note": str(e)})

    # CHECK 3: Survivability matrix — summarisation passes, code_gen fails
    try:
        summ_result = task_survivability_matrix("summarisation")
        code_result = task_survivability_matrix("code_generation")
        surv_ok = (
            summ_result.get("summarisation", {}).get("passes_90pct") is True
            and code_result.get("code_generation", {}).get("passes_90pct") is False
        )
        checks.append({
            "label":  "Survivability matrix: summarisation=INT4 safe, code_gen=FP16 required",
            "passed": surv_ok,
            "note": (
                f"summarisation passes_90pct: {summ_result.get('summarisation', {}).get('passes_90pct')}  |  "
                f"code_generation passes_90pct: {code_result.get('code_generation', {}).get('passes_90pct')}"
            ),
        })
    except Exception as e:
        checks.append({"label": "Task survivability matrix", "passed": False, "note": str(e)})

    # CHECK 4: Cost model returns 3 scenarios with positive savings in scenario B
    try:
        cost = calculate_monthly_gpu_cost()
        scenarios_ok = (
            len(cost["scenarios"]) == 3
            and cost["scenarios"]["B_tiered_l4_a100"]["annual_savings_vs_a"] > 0
        )
        b_savings = cost["scenarios"]["B_tiered_l4_a100"]["annual_savings_vs_a"]
        checks.append({
            "label":  "Cost model returns 3 scenarios with positive annual savings",
            "passed": scenarios_ok,
            "note":   f"Scenario B annual savings vs A: ${b_savings:,}",
        })
    except Exception as e:
        checks.append({"label": "Monthly GPU cost model", "passed": False, "note": str(e)})

    # CHECK 5: Calibration dataset — 30 samples, exactly 5 unique sources
    try:
        sources  = {s["source"] for s in CHRONICLE_CALIBRATION_DATASET}
        calib_ok = len(CHRONICLE_CALIBRATION_DATASET) == 30 and len(sources) == 5
        checks.append({
            "label":  "Calibration dataset: 30 samples across 5 Chronicle sources",
            "passed": calib_ok,
            "note":   f"{len(CHRONICLE_CALIBRATION_DATASET)} samples · sources: {sorted(sources)}",
        })
    except Exception as e:
        checks.append({"label": "Calibration dataset", "passed": False, "note": str(e)})

    duration_ms = round((time.monotonic() - start) * 1000)
    passed      = sum(1 for c in checks if c["passed"])
    total       = len(checks)

    return {
        "passed":      passed == total,
        "checks":      checks,
        "summary":     f"{passed}/{total} checks passed in {duration_ms}ms",
        "duration_ms": duration_ms,
    }


# ── CLI Entry Point (Session 11.2 — UPDATED) ─────────────────────

if __name__ == "__main__":
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║  Chronicle — Session 11.2 Verification               ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    # Print tiered VRAM budget
    tiered = calculate_tiered_vram_budget()
    print("  Tiered VRAM Budget (S11.2 — per-agent precision):\n")
    for name, data in tiered["per_agent"].items():
        print(f"    {name:<12} {data['precision'].upper():<6} "
              f"{data['model_size_b']}B  →  {data['weight_gb']} GB weights  "
              f"+ {data['kv_cache_gb']} GB KV  =  {data['agent_total_gb']} GB")
    print(f"\n    ─────────────────────────────────────────────────")
    print(f"    Total weights:    {tiered['total_weights_gb']} GB")
    print(f"    KV cache (5):     {tiered['kv_cache_total_gb']} GB")
    print(f"    CUDA overhead:    {tiered['cuda_overhead_gb']} GB")
    print(f"    Safety buffer:    {tiered['safety_buffer_gb']} GB")
    print(f"    TIERED TOTAL:     {tiered['tiered_total_gb']} GB  "
          f"(was {tiered['s11_1_baseline_gb']} GB in S11.1  —  saved {tiered['vram_saved_gb']} GB)")
    print(f"    Recommended GPU:  {tiered['recommended_gpu']}\n")

    # Print cost model
    cost = calculate_monthly_gpu_cost()
    print("  Monthly GPU Cost Scenarios:\n")
    for key, sc in cost["scenarios"].items():
        savings_str = f"  saves ${sc['annual_savings_vs_a']:,}/yr" if sc["annual_savings_vs_a"] > 0 else "  (baseline)"
        print(f"    {sc['label']}")
        print(f"      ${sc['monthly_usd']:,}/mo  ·  ${sc['annual_usd']:,}/yr{savings_str}\n")

    # Run verification
    result = run_session_verification()
    print(f"  Verification: {result['summary']}\n")
    for check in result["checks"]:
        icon = "✓" if check["passed"] else "✗"
        print(f"  {icon} {check['label']}")
        print(f"      {check['note']}")
    print()

    if result["passed"]:
        print("  ✓ Session 11.2 COMPLETE. Start the API: python api.py")
    else:
        print("  ✗ Fix failing checks before proceeding.")
    print()

# ══════════════════════════════════════════════════════════════════
# SESSION 11.3 HANDOFF — "GPU Resource Allocation"
# ══════════════════════════════════════════════════════════════════
#
# What gets ADDED in Session 11.3 (extend, never remove):
#   vllm_config_per_agent(): dict mapping agent → vLLM server config
#     keys: model_id, quantization, max_model_len, gpu_memory_utilization,
#           tensor_parallel_size, dtype
#   oom_prevention_formula(): calculates max safe concurrent requests
#     from (VRAM - weights - overhead - buffer) / kv_per_request
#   configure_tensor_parallelism(): sets tensor_parallel_size=2 for
#     Brutality + Synthesis agents (FP16, 13B — benefit from 2-GPU split)
#   vram_monitor_daemon(): async loop that polls GPU memory utilization
#     every 10s and logs warning when KV cache occupancy > 80%
#   chronicle_infer() updated: routes to local vLLM endpoint instead
#     of Gemini API — the Gemini API is replaced in Session 11.3
#
# What stays UNCHANGED from Session 11.2:
#   CHRONICLE_AGENTS (all keys including precision, model_size_b, gpu_tier)
#   TASK_SURVIVABILITY_MATRIX
#   CHRONICLE_CALIBRATION_DATASET
#   GPU_TIER_COSTS
#   calculate_tiered_vram_budget()
#   calculate_monthly_gpu_cost()
#   task_survivability_matrix()
#   calculate_chronicle_vram_budget() (uniform, kept for /vram-budget endpoint)
#   run_concurrent_analysis()
#   AnalysisRequest / BenchmarkResult schemas
# ══════════════════════════════════════════════════════════════════