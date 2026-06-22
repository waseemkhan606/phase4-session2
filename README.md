# Chronicle — Personal AI Analyst
**Session 11.2: Model Quantization**

Chronicle is a local-first personal AI analyst. It connects to your real data — Spotify, GitHub, finances, fitness records, journal entries — and tells you what your data says about you that you haven't admitted yet.

Five agents fire concurrently. Each is assigned a quantization tier based on task complexity: utility agents run INT4-quantized 7B models on L4 GPUs, frontier agents run full FP16 13B models on A100s.

---

## How It Works — Step by Step

### 1. You ask a question
You type a question into the chat panel — e.g. *"What does my late-night GitHub activity say about my mental state?"* Chronicle doesn't answer this with one model. It splits the work across five specialist agents that fire simultaneously.

### 2. Five agents fire concurrently
All five agents receive your question at the same moment via `asyncio.gather`. Each agent runs its own inference request against the Gemini API (Session 11.1–11.2) or a local vLLM server (Session 11.3+). There is no sequential chain — wall-clock time is bounded by the slowest single agent, not the sum of all five.

```
User question
     │
     ├──▶ ingestion  (INT4 / L4)    parse & normalise
     ├──▶ pattern    (INT4 / L4)    cross-source correlations
     ├──▶ timeline   (INT4 / L4)    sequence life events
     ├──▶ brutality  (FP16 / A100)  honest analysis, no softening
     └──▶ synthesis  (FP16 / A100)  final structured brief
```

### 3. Each agent runs at the right precision
Not all tasks need the same model quality. Chronicle uses a **task survivability matrix** to decide which agents can run on cheap INT4-quantized hardware and which need full FP16 precision:

- **Utility agents** (ingestion, pattern, timeline) — structured parsing, pattern matching, temporal sequencing. These tasks retain >90% quality at INT4. They run on 7B AWQ models on L4 GPUs at $450/mo each.
- **Frontier agents** (brutality, synthesis) — multi-constraint reasoning, long-context coherence, structured generation. Quality degrades below the 90% threshold at INT4. They run on full-precision 13B FP16 models on A100-40 GPUs at $1,500/mo each.

This tiering saves $60,300/year vs running everything on A100-80s.

### 4. Tier-aware prompts are sent
`chronicle_infer()` constructs a different system prompt depending on the agent's tier. Utility agents receive a concise, pattern-focused prompt (suited to INT4's strengths). Frontier agents receive a deep, multi-constraint prompt that demands the full-precision model's reasoning capacity.

### 5. Results stream back to the dashboard
As each agent completes, its response appears in the chat panel with a label showing which agent spoke. The dashboard updates in real time:
- **Agent status cards** flip from `running` → `done` or `error`, showing the precision badge (INT4 green / FP16 purple)
- **Inference metrics** show wall-clock time, mean/min/max TTFT across all five agents, and success count
- **Tiered VRAM card** shows the per-agent memory footprint
- **Cost model card** shows the three deployment scenarios with savings vs naive

### 6. The API exposes everything
`api.py` is a FastAPI gateway that makes every Chronicle capability queryable over HTTP. You can hit `/analyze` to run a full 5-agent analysis, `/survivability` to inspect the task matrix, `/vram-budget/tiered` for the per-agent memory breakdown, or `/cost-model` for the three GPU cost scenarios.

### 7. The session build sequence
Chronicle is built incrementally across sessions. Each session adds capability without removing anything prior:

| Session | What it adds | Why |
|---------|-------------|-----|
| **11.1** | Concurrent 5-agent inference via Gemini API. VRAM budget calculator. FastAPI gateway. | Prove the concurrent firing pattern works before optimising it. |
| **11.2** | Quantization tier per agent. Task survivability matrix. Tiered VRAM budget. Cost model. 30-sample calibration dataset. | Determine which agents can run on cheaper hardware and quantify the savings. |
| **11.3** | vLLM config per agent. OOM prevention formula. Tensor parallelism for frontier agents. VRAM monitor daemon. Inference routed to local vLLM. | Move off the Gemini API onto self-hosted GPU inference. |
| **12.1** | MCP connectors for Spotify, GitHub, finance, fitness, journal. | Replace synthetic example prompts with real live data. |
| **12.2** | SSE streaming on `/analyze`. | Show agent responses token-by-token instead of waiting for all five to finish. |
| **13.1** | OpenTelemetry tracing. | Observe per-agent latency, KV cache pressure, and inter-agent scheduling in production. |
| **14.2** | Per-agent spend ledger. | Track actual GPU-hour cost per query, per agent, per user. |

---

## Prerequisites

- Python 3.11+ **or** Docker Desktop
- A Gemini API key — get one free at [aistudio.google.com](https://aistudio.google.com)

---

## Option A — Run with Python

### 1. Clone the repo

```bash
git clone https://github.com/waseemkhan606/phase4-session1.git
cd phase4-session1/chronicle
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Requires: `aiohttp`, `pydantic`, `fastapi`, `uvicorn`, `google-generativeai`, `certifi`

### 3. Add your Gemini API key

```bash
echo "GEMINI_API_KEY=your_key_here" > .env
export $(cat .env | xargs)
```

### 4. Verify the session (must show 5/5)

```bash
python agent.py
```

Expected output:
```
╔══════════════════════════════════════════════════════╗
║  Chronicle — Session 11.2 Verification               ║
╚══════════════════════════════════════════════════════╝

  Tiered VRAM Budget (S11.2 — per-agent precision):
    ingestion    INT4   7B  →  3.3 GB weights + 2.0 GB KV = 5.3 GB
    pattern      INT4   7B  →  3.3 GB weights + 2.0 GB KV = 5.3 GB
    timeline     INT4   7B  →  3.3 GB weights + 2.0 GB KV = 5.3 GB
    brutality    FP16   13B →  24.2 GB weights + 2.0 GB KV = 26.2 GB
    synthesis    FP16   13B →  24.2 GB weights + 2.0 GB KV = 26.2 GB

  Verification: 5/5 checks passed

  ✓ All 5 agents have precision, model_size_b, gpu_tier assigned
  ✓ Tiered VRAM budget < uniform FP16 budget
  ✓ Survivability matrix: summarisation=INT4 safe, code_gen=FP16 required
  ✓ Cost model returns 3 scenarios with positive annual savings
  ✓ Calibration dataset: 30 samples across 5 Chronicle sources

  ✓ Session 11.2 COMPLETE. Start the API: python api.py
```

### 5. Start the API

```bash
python api.py
```

- API: [http://localhost:8000](http://localhost:8000)
- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health check: [http://localhost:8000/health](http://localhost:8000/health)

### 6. Open the dashboard

```bash
open index.html        # macOS
xdg-open index.html    # Linux
start index.html       # Windows
```

---

## Option B — Run with Docker

### 1. Clone the repo

```bash
git clone https://github.com/waseemkhan606/phase4-session1.git
cd phase4-session1/chronicle
```

### 2. Add your Gemini API key

```bash
echo "GEMINI_API_KEY=your_key_here" > .env
```

The `.env` file is read automatically by `docker-compose.yml` — no export needed.

### 3. Build and start both services

```bash
docker compose up --build
```

This starts two containers:
- **api** — FastAPI server built from `Dockerfile`, exposed on port `8000`
- **ui** — nginx serving `index.html`, exposed on port `3000`

### 4. Open in browser

| Service | URL |
|---------|-----|
| Dashboard | [http://localhost:3000](http://localhost:3000) |
| API | [http://localhost:8000](http://localhost:8000) |
| Swagger UI | [http://localhost:8000/docs](http://localhost:8000/docs) |
| Health check | [http://localhost:8000/health](http://localhost:8000/health) |

### 5. Stop

```bash
docker compose down
```

---

## The 5 Agents

| Agent | Tier | Precision | Model | GPU | Cost/mo |
|-------|------|-----------|-------|-----|---------|
| ingestion | utility | INT4 | 7B AWQ | L4 | $450 |
| pattern | utility | INT4 | 7B AWQ | L4 | $450 |
| timeline | utility | INT4 | 7B AWQ | L4 | $450 |
| brutality | frontier | FP16 | 13B | A100-40 | $1,500 |
| synthesis | frontier | FP16 | 13B | A100-40 | $1,500 |

Utility tasks (structured parsing, temporal sequencing, pattern matching) retain >90% quality at INT4. Frontier tasks (multi-constraint reasoning, structured generation) require FP16.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Session, agent tiers, VRAM summary, cost summary |
| POST | `/analyze` | Fire all 5 agents concurrently, return responses + metrics |
| GET | `/vram-budget` | Uniform VRAM budget at a given `?precision=` |
| GET | `/vram-budget/tiered` | Per-agent VRAM breakdown using locked precision tiers |
| GET | `/cost-model` | Monthly GPU cost across 3 deployment scenarios |
| GET | `/survivability` | Task survivability matrix (`?task_type=` optional) |
| GET | `/calibration-stats` | Calibration dataset summary (30 samples, 5 sources) |

---

## VRAM Budget (Session 11.2 Tiered)

| Component | GB |
|-----------|----|
| ingestion (INT4 7B) | 5.3 |
| pattern (INT4 7B) | 5.3 |
| timeline (INT4 7B) | 5.3 |
| brutality (FP16 13B) | 26.2 |
| synthesis (FP16 13B) | 26.2 |
| CUDA overhead | 2.0 |
| Safety buffer | 4.0 |
| **Tiered total** | **74.2 GB** |

Saves 15.8 GB vs the naive 5×7B-FP16 baseline (90 GB). Recommended GPU: A100-80GB (74.2 GB exceeds the 40 GB tier).

---

## Monthly Cost Scenarios

| Scenario | Monthly | Annual | Savings/yr |
|----------|---------|--------|------------|
| A — All A100-80, no tiering | $9,375 | $112,500 | — |
| **B — L4 utility + A100-40 frontier (recommended)** | **$4,350** | **$52,200** | **$60,300** |
| C — A10G utility + A100-40 frontier | $4,650 | $55,800 | $56,700 |

---

## Task Survivability Matrix

| Task | INT4 Retention | Passes 90%? | Tier |
|------|---------------|-------------|------|
| intent_classification | 98% | ✓ | INT4 |
| sentiment_analysis | 97% | ✓ | INT4 |
| named_entity_extraction | 95% | ✓ | INT4 |
| temporal_sequencing | 94% | ✓ | INT4 |
| summarisation | 93% | ✓ | INT4 |
| structured_data_parsing | 93% | ✓ | INT4 |
| cross_source_correlation | 91% | ✓ | INT4 |
| structured_generation | 88% | ✗ | FP16 |
| long_context_coherence | 85% | ✗ | FP16 |
| multi_constraint_reasoning | 83% | ✗ | FP16 |
| code_generation | 81% | ✗ | FP16 |

---

## Session Roadmap

| Session | Topic | Status |
|---------|-------|--------|
| 11.1 | High-Throughput Inference Foundation | ✅ Done |
| 11.2 | Model Quantization | ✅ Done |
| 11.3 | GPU Resource Allocation | Planned |
| 12.1 | FastAPI + MCP Live Data | Planned |
| 12.2 | SSE Streaming | Planned |
| 13.1 | OpenTelemetry Tracing | Planned |
| 14.2 | Per-Agent Spend Ledger | Planned |

---

## Project Structure

```
phase4-session1/             ← repo root
├── README.md
└── chronicle/
    ├── agent.py             # Inference core: agents, VRAM budget, cost model, calibration
    ├── api.py               # FastAPI gateway: 7 endpoints
    ├── index.html           # Dashboard: chat + agent status + tiered VRAM + cost cards
    ├── requirements.txt     # Python dependencies
    ├── Dockerfile           # Builds the API service
    ├── docker-compose.yml   # Starts API (port 8000) + UI via nginx (port 3000)
    └── .env                 # GEMINI_API_KEY — create this, never committed
```