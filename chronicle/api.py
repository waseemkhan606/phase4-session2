"""
╔══════════════════════════════════════════════════════════════════╗
║  CHRONICLE — api.py                                              ║
║  Session 11.2: Quantization Endpoints Added                      ║
╚══════════════════════════════════════════════════════════════════╝

Changes in Session 11.2 (additions only — nothing removed):
  - /health updated: session → "11.2", new capabilities unlocked
  - GET /vram-budget/tiered: per-agent tiered VRAM breakdown
  - GET /cost-model: three deployment cost scenarios
  - GET /survivability: task survivability matrix query
  - GET /calibration-stats: calibration dataset summary
"""

# ── Imports (Session 11.1 — unchanged) ───────────────────────────
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import uvicorn

from agent import (
    AnalysisRequest,
    run_concurrent_analysis,
    calculate_chronicle_vram_budget,
    calculate_tiered_vram_budget,     # S11.2
    calculate_monthly_gpu_cost,       # S11.2
    task_survivability_matrix,        # S11.2
    CHRONICLE_AGENTS,
    CHRONICLE_CALIBRATION_DATASET,    # S11.2
    TASK_SURVIVABILITY_MATRIX,        # S11.2
)

# ── App Setup (Session 11.1 — unchanged) ──────────────────────────
app = FastAPI(
    title="Chronicle API",
    description="Local-first personal AI analyst. Session 11.2 — Quantization.",
    version="11.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Endpoints ─────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """
    Session 11.2 update: session → "11.2", version → "11.2.0",
    tier_assignments added to response, new capabilities unlocked.
    """
    budget = calculate_tiered_vram_budget()
    cost   = calculate_monthly_gpu_cost()
    return {
        "status":  "ok",
        "session": "11.2",
        "version": "11.2.0",
        "agents": {
            name: {
                "role":      info["role"],
                "tier":      info["tier"],
                "precision": info["precision"],  # S11.2: now included
                "gpu_tier":  info["gpu_tier"],   # S11.2: now included
            }
            for name, info in CHRONICLE_AGENTS.items()
        },
        "vram_summary": {
            "tiered_total_gb":   budget["tiered_total_gb"],
            "s11_1_baseline_gb": budget["s11_1_baseline_gb"],
            "vram_saved_gb":     budget["vram_saved_gb"],
            "recommended_gpu":   budget["recommended_gpu"],
        },
        "cost_summary": {
            "recommended_scenario":    cost["recommended_scenario"],
            "monthly_usd":             cost["scenarios"]["B_tiered_l4_a100"]["monthly_usd"],
            "annual_savings_vs_naive": cost["scenarios"]["B_tiered_l4_a100"]["annual_savings_vs_a"],
        },
        "capabilities": [
            "concurrent_5_agent_inference",    # S11.1
            "uniform_vram_budget_calculator",  # S11.1
            "tiered_quantization_assignments", # S11.2
            "task_survivability_matrix",       # S11.2
            "tiered_vram_budget",              # S11.2
            "monthly_gpu_cost_model",          # S11.2
            "chronicle_calibration_dataset",   # S11.2
            # "vllm_local_inference",          # S11.3 — not yet
            # "mcp_live_data_ingestion",       # S12.1 — not yet
            # "sse_streaming",                 # S12.2 — not yet
        ],
    }


@app.post("/analyze")
async def analyze(request: AnalysisRequest):
    """
    Session 11.2 update: response now includes per-agent tier and
    precision in the results, and response_text from each agent.
    """
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    try:
        result = await run_concurrent_analysis(request.question)
        # Enrich each agent result with tier info (S11.2)
        for name, agent_result in result["agent_results"].items():
            agent_result["precision"] = CHRONICLE_AGENTS[name]["precision"]
            agent_result["gpu_tier"]  = CHRONICLE_AGENTS[name]["gpu_tier"]
        return {
            "question":      request.question,
            "agent_results": result["agent_results"],
            "metrics":       result["metrics"],
            "session":       "11.2",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/vram-budget")
async def vram_budget(precision: str = "fp16"):
    """Session 11.1: uniform VRAM budget at a given precision. Unchanged."""
    valid = {"fp32", "fp16", "int8", "int4"}
    if precision not in valid:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid precision '{precision}'. Must be one of: {sorted(valid)}",
        )
    return calculate_chronicle_vram_budget(precision)


@app.get("/vram-budget/tiered")
async def vram_budget_tiered():
    """
    Session 11.2: per-agent VRAM breakdown using locked precision tiers.
    Utility agents at INT4, frontier agents at FP16.
    Returns per-agent breakdown and comparison to S11.1 uniform baseline.
    """
    return calculate_tiered_vram_budget()


@app.get("/cost-model")
async def cost_model():
    """
    Session 11.2: monthly GPU cost across three deployment scenarios.
    Scenario A: all A100-80 (naive). B: L4 utility + A100-40 frontier.
    C: A10G utility + A100-40 frontier.
    """
    return calculate_monthly_gpu_cost()


@app.get("/survivability")
async def survivability(task_type: str = None):
    """
    Session 11.2: task survivability matrix query.
    Pass ?task_type=summarisation to get one entry.
    Omit to get the full matrix.
    """
    return task_survivability_matrix(task_type)


@app.get("/calibration-stats")
async def calibration_stats():
    """
    Session 11.2: summary of Chronicle's domain-specific calibration dataset.
    Returns sample count, source distribution, and task type distribution.
    """
    from collections import Counter
    sources = Counter(s["source"] for s in CHRONICLE_CALIBRATION_DATASET)
    tasks   = Counter(s["expected_task"] for s in CHRONICLE_CALIBRATION_DATASET)
    return {
        "total_samples":  len(CHRONICLE_CALIBRATION_DATASET),
        "sources":        dict(sources),
        "task_types":     dict(tasks),
        "unique_sources": len(sources),
        "note": (
            "These samples are passed to AutoAWQ during quantization of "
            "Chronicle's utility-tier agents. Each source covers 6 samples "
            "across parsing, temporal, correlation, and sentiment tasks."
        ),
    }


# ── Server Entry Point ────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  Chronicle API — Session 11.2")
    print("  Starting on http://localhost:8000")
    print("  Swagger UI: http://localhost:8000/docs\n")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)