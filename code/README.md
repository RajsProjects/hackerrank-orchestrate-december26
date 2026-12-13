# Marketing Budget Agent — HackerRank Orchestrate (December 2026)

## Overview

This directory contains the multimodal tool-using agent, deterministic constraint verifier, LLM-as-a-Judge evaluator, and submission packager for the **Are the Campaigns Working?** challenge.

### Architecture
1. **Evidence & Cutoff Engine (`data_store.py`, `tools.py`):**
   - Read-only SQLite + CSV + markdown brief retrieval across all 8 databases and 30 campaign briefs.
   - Enforces `reported_on <= as_of`, `effective_on <= as_of`, and `delivery_date <= as_of` (selecting the latest snapshot per `(delivery_id, event/metric)`, preserving `pending` `settles_on` states and separating `upcoming_ad_limits`).
   - Computes exact precision arithmetic via `compute_metrics_and_caps` (allocation totals, test budget feasibility, max tolerable failures, and reservation `net_value` projections).
2. **Multimodal VLM Creative Inspector (`media_analyzer.py`):**
   - Handles single `.jpg` creatives, newline-separated multi-slide carousels, and `.mp4` videos with audio (`60` images + `28` videos across `80` unique media entries).
   - Uses `ffmpeg`/`ffprobe` (with OpenCV fallback) to extract timestamped keyframes aligned to `video_segment_metrics` plus mono audio tracks, and `Pillow` for percentage crops (`crop_top_pct`).
   - Caches structured VLM descriptions in `code/.cache/creative_index.json` and supports live focused re-inspection via `inspect_creative_media`.
3. **Tool-Using Agent + Verifier/Self-Repair Loop (`agent.py`, `verifier.py`, `llm_client.py`):**
   - `MarketingAgent` retrieves the `as_of`-filtered evidence bundle (`tool_get_case_evidence_bundle`), inspects creatives (`tool_inspect_creative_media`), checks math (`tool_compute_metrics_and_caps`), and synthesizes a strict Pydantic `CampaignPlan`.
   - `verify_plan` audits budget conservation (`sum + unallocated == budget_usd`), scope eligibility, scope-level total caps (`sum(allocations in scope_id) <= scope.max_spend_usd`), `ad_limits` caps, secondary metric compliance, cutoff citations, and arithmetic sanity. Failures or warnings trigger targeted repair turns.
4. **How A/B Comparisons Are Used:**
   - `get_ab_tests` retrieves completed comparisons (`reported_on <= as_of`) with both per-delivery `assignment_method` notes and pooled arm summaries.
   - The agent isolates single-variable vs multi-variable (confounded) changes, explains metric tradeoffs against the primary objective and secondary limit, checks peer comparability, and designs follow-up A/B tests with `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` when requested.
5. **How the Evaluator Reviews Decisions (`evaluator.py`):**
   - Runs **deterministic grounded checks** (Evidence cutoff/tool retrieval, Reasoning metric/test consistency, Decision budget/cap/limit compliance, plus parity metrics on sample cases) paired with an **LLM-as-a-Judge** (`JudgeVerdictSchema` / `BatchJudgeVerdictSchema`) producing per-case verdicts in `evaluation/evaluation.md` and token/cost analysis in `evaluation/usage_report.md`.

---

## Setup

### Requirements
- Python `3.11+` (tested on Python `3.14.3`)
- Optional `ffmpeg` / `ffprobe` on `PATH` (falls back to `opencv-python-headless` if absent)
- A Google AI Studio key set in `GEMINI_API_KEY` (never stored in files or archives)

```bash
pip install -r code/requirements.txt
```

Set your API key in the environment:

```powershell
# PowerShell
$env:GEMINI_API_KEY = "<YOUR_GOOGLE_AI_STUDIO_KEY>"
```

```bash
# macOS / Linux
export GEMINI_API_KEY="<YOUR_GOOGLE_AI_STUDIO_KEY>"
```

---

## Reproduction Commands

Run from the repository root (`hackerrank-orchestrate-december26`):

1. **Generate `output.csv` (Full 500 Scored Requests):**
   ```bash
   python code/main.py
   ```
   *(Supports `--workers 2`, automatic per-case checkpointing/resume under `code/traces/full/`, and `429` RPM backoff.)*

2. **Run Full Pipeline + Evaluation Reports (`output.csv`, `evaluation/evaluation.md`, `evaluation/usage_report.md`):**
   ```bash
   python code/main.py --dataset full --workers 2 --evaluate
   ```

3. **Run Sample Benchmark (37 Worked Cases) & Unit Tests:**
   ```bash
   python code/main.py --dataset sample --workers 2 --evaluate
   pytest -v code/tests/
   ```

4. **Validate & Package Submission Artifacts (`output.csv`, `code.zip`, `chat_transcript.zip`):**
   ```bash
   python code/package_submission.py --validate-only --dataset full
   python code/package_submission.py --all
   ```

---

## Model Routing, Costs & Nondeterminism

- **Provider & Models:** Uses Google AI Studio (`google-genai`) with `temperature=0.0`, `thinking_budget=2048` on thinking-capable Gemini models during synthesis/repair, and quota-aware fallback across `gemini-4-hydrogen`, `gemini-3.6-flash`, `gemini-2.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, and `gemma-4-26b-a4b-it`.
- **Nondeterminism:** Even at `temperature=0.0`, LLM sampling, thinking traces, and dynamic model fallback under free-tier RPM/RPD limits can introduce slight phrasing or tie-break variation across independent runs. Deterministic `verify_plan` constraints and `as_of` SQL filtering hold strictly invariant across runs, and exact per-case traces/token logs are saved under `code/traces/`.
