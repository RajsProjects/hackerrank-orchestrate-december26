"""End-to-end grounded + LLM-as-a-Judge evaluator and report generator."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from config import EVALUATION_DIR, TRACES_DIR, AppConfig
from data_store import DataStore, get_default_store
from llm_client import GeminiClient, UsageLedger
from schemas import CampaignPlan
from tools import (
    get_ab_tests,
    get_campaign_brief,
    get_case_scopes_and_limits,
    get_delivery_performance,
)
from verifier import verify_plan

VerdictLevel = Literal["PASS", "PARTIAL", "FAIL"]


class JudgeVerdictSchema(BaseModel):
    evidence_verdict: VerdictLevel
    evidence_reason: str
    reasoning_verdict: VerdictLevel
    reasoning_reason: str
    decision_verdict: VerdictLevel
    decision_reason: str
    overall_verdict: Literal["PASS", "WARN", "FAIL"]
    judge_notes: str


class BatchJudgeItem(BaseModel):
    case_id: str
    evidence_verdict: VerdictLevel
    evidence_reason: str
    reasoning_verdict: VerdictLevel
    reasoning_reason: str
    decision_verdict: VerdictLevel
    decision_reason: str
    overall_verdict: Literal["PASS", "WARN", "FAIL"]
    judge_notes: str


class BatchJudgeVerdictSchema(BaseModel):
    verdicts: list[BatchJudgeItem]


JUDGE_SYSTEM_INSTRUCTION = """You are an impartial marketing analytics auditor evaluating an AI agent's campaign budget plan.
Evaluate strictly against the client's request, `as_of` cutoff, campaign brief, retrieved SQLite metrics, and creative evidence.

Score each pillar:
- Evidence (PASS / PARTIAL / FAIL): Did the agent retrieve the campaign brief, correct scopes/caps, and only evidence reported/effective on or before `as_of`? Did it avoid citing post-cutoff reports or pending results as confirmed?
- Reasoning (PASS / PARTIAL / FAIL): Are primary/secondary metrics accurate to the retrieved records? Do creative claims/timestamps/copy edits match the creative evidence? For A/B tests, did it correctly note confounded changes vs isolated tests, and check test cost/deadline when requested?
- Decision (PASS / PARTIAL / FAIL): Does the allocation maximize the client's objective (`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`), respect scope eligibility, active `ad_limits` caps, secondary metric limit, and leave unsupported budget unallocated? Note: `max_spend_usd` in `case_scopes` and `ad_limits` is TODAY'S NEW allocation cap (`allocation_usd <= max_spend_usd`), NOT reduced by historical `spend_usd`.

Overall verdict:
- PASS: All three pillars are PASS (no material errors).
- WARN: Decision is PASS and no hard constraint violation exists, but minor omissions/PARTIAL in Evidence or Reasoning.
- FAIL: Any pillar is FAIL (wrong allocation, cap/limit/cutoff violation, or fabricated claim).
"""


def _load_plan_from_trace_file(path: Path) -> tuple[CampaignPlan, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    plan = CampaignPlan.model_validate(data["plan"])
    return plan, data


def compute_sample_parity(plan: CampaignPlan, sample_row: dict[str, str]) -> dict[str, Any]:
    """Compare a generated CampaignPlan against a worked row in sample_output.csv."""
    exp_allocs = {
        (a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2)
        for a in json.loads(sample_row["allocations_json"])
    }
    got_allocs = {
        (a.ad_variant_id, a.scope.scope_id): round(float(a.allocation_usd), 2)
        for a in plan.allocations_json
    }
    exp_unalloc = round(float(sample_row["unallocated_budget_usd"]), 2)
    got_unalloc = round(float(plan.unallocated_budget_usd), 2)

    alloc_exact = got_allocs == exp_allocs and abs(got_unalloc - exp_unalloc) <= 0.01
    alloc_keys_match = set(got_allocs.keys()) == set(exp_allocs.keys())

    exp_dm = {
        (d["ad_variant_id"], d["scope"]["scope_id"]): d
        for d in json.loads(sample_row["decision_metrics_json"])
    }
    got_dm = {(d.ad_variant_id, d.scope.scope_id): d for d in plan.decision_metrics_json}
    dm_keys_covered = set(exp_dm.keys()).issubset(set(got_dm.keys()))
    dm_status_matches = 0
    dm_total = len(exp_dm)
    for k, ed in exp_dm.items():
        gd = got_dm.get(k)
        if not gd:
            continue
        if (
            gd.primary.status == ed["primary"]["status"]
            and gd.secondary.status == ed["secondary"]["status"]
            and gd.secondary.meets_limit == ed["secondary"]["meets_limit"]
        ):
            dm_status_matches += 1

    exp_comps = json.loads(sample_row["comparisons_json"])
    exp_analyzed = {c["comparison_id"] for c in exp_comps if c.get("status") == "analyzed"}
    got_analyzed = {c.comparison_id for c in plan.comparisons_json if c.status == "analyzed"}
    exp_has_proposed = any(c.get("status") == "proposed" for c in exp_comps)
    got_has_proposed = any(c.status == "proposed" for c in plan.comparisons_json)

    exp_creatives = json.loads(sample_row["creative_recommendations_json"])
    exp_creative_ads = {c.get("ad_variant_id") for c in exp_creatives}
    got_creative_ads = {c.ad_variant_id for c in plan.creative_recommendations_json}

    return {
        "alloc_exact_match": alloc_exact,
        "alloc_keys_match": alloc_keys_match,
        "expected_allocs": {f"{k[0]}@{k[1]}": v for k, v in exp_allocs.items()},
        "got_allocs": {f"{k[0]}@{k[1]}": v for k, v in got_allocs.items()},
        "expected_unallocated": exp_unalloc,
        "got_unallocated": got_unalloc,
        "dm_keys_covered": dm_keys_covered,
        "dm_status_matches": dm_status_matches,
        "dm_total_expected": dm_total,
        "analyzed_ab_match": exp_analyzed.issubset(got_analyzed),
        "proposed_test_match": (exp_has_proposed == got_has_proposed),
        "creative_ads_overlap": (not exp_creative_ads) or bool(exp_creative_ads & got_creative_ads),
    }


def evaluate_case_deterministic(
    plan: CampaignPlan,
    req: dict[str, str],
    trace: dict[str, Any],
    *,
    store: DataStore | None = None,
) -> dict[str, Any]:
    """Run grounded deterministic Evidence / Reasoning / Decision audit on a single case."""
    ds = store or get_default_store()
    verif = verify_plan(plan, req, store=ds)
    tool_calls = trace.get("tool_calls", [])
    called_bundle = any(tc.get("tool") == "tool_get_case_evidence_bundle" for tc in tool_calls)

    evidence_ok = called_bundle and not any("post-cutoff" in e for e in verif.errors)
    reasoning_errors = [
        e
        for e in verif.errors
        if any(tok in e for tok in ("decision_metrics", "comparison", "fits_budget", "available_for_test"))
    ]
    decision_errors = [
        e
        for e in verif.errors
        if any(
            tok in e
            for tok in ("Budget", "Allocation", "Scope", "Allocated", "secondary limit", "unconfirmed")
        )
    ]

    sample_row = ds.get_sample_output(req["case_id"])
    sample_parity = compute_sample_parity(plan, sample_row) if sample_row else None

    return {
        "evidence_pass": evidence_ok,
        "reasoning_pass": len(reasoning_errors) == 0,
        "decision_pass": len(decision_errors) == 0,
        "deterministic_pass": verif.passed,
        "errors": verif.errors,
        "warnings": verif.warnings,
        "confidence": verif.confidence,
        "tool_calls_count": len(tool_calls),
        "repairs_count": len(trace.get("repairs", [])),
        "sample_parity": sample_parity,
    }


def evaluate_case_llm_judge(
    plan: CampaignPlan,
    req: dict[str, str],
    trace: dict[str, Any],
    *,
    client: GeminiClient,
    store: DataStore | None = None,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Run independent LLM-as-a-Judge audit over the retrieved evidence and generated plan."""
    ds = store or get_default_store()
    cfg = config or AppConfig()
    cid = req["case_id"]
    as_of = req["as_of"]

    brief = get_campaign_brief(req["campaign_id"], store=ds)
    scopes = get_case_scopes_and_limits(cid, as_of=as_of, store=ds)
    perf = get_delivery_performance(cid, as_of=as_of, store=ds)
    ab = get_ab_tests(cid, as_of=as_of, store=ds)
    det_verif = verify_plan(plan, req, store=ds)

    judge_prompt = (
        f"Audit case {cid}.\n\n"
        f"Request:\n{json.dumps(req, indent=2)}\n\n"
        f"Campaign Brief:\n{brief['content']}\n\n"
        f"Ground-Truth Scopes & Active Limits at {as_of}:\n{json.dumps(scopes, indent=2)}\n\n"
        f"Ground-Truth Candidates at {as_of}:\n{json.dumps(perf['candidates'], indent=2)}\n\n"
        f"Ground-Truth Completed A/B Tests at {as_of}:\n{json.dumps(ab['comparisons'], indent=2)}\n\n"
        f"Deterministic Verifier Result:\n{json.dumps(det_verif.to_dict(), indent=2)}\n\n"
        f"Agent Tool Calls Summary:\n{json.dumps([{'tool': t.get('tool'), 'args': t.get('args')} for t in trace.get('tool_calls', [])], indent=2)}\n\n"
        f"Agent Final Plan:\n{json.dumps(plan.to_csv_row(), indent=2)}\n"
    )

    resp, judge_model = client.generate(
        contents=judge_prompt,
        models=cfg.judge_models,
        role="evaluator_judge",
        case_id=cid,
        system_instruction=JUDGE_SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=JudgeVerdictSchema,
    )
    verdict = JudgeVerdictSchema.model_validate_json(resp.text)
    return {"judge_model": judge_model, **verdict.model_dump()}


def evaluate_cases_llm_judge_batch(
    items: list[tuple[CampaignPlan, dict[str, str], dict[str, Any]]],
    *,
    client: GeminiClient,
    store: DataStore | None = None,
    config: AppConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate a small batch of cases in one structured LLM-as-a-Judge call."""
    ds = store or get_default_store()
    cfg = config or AppConfig()
    if not items:
        return {}
    if len(items) == 1:
        plan, req, trace = items[0]
        return {
            req["case_id"]: evaluate_case_llm_judge(
                plan, req, trace, client=client, store=ds, config=cfg
            )
        }

    blocks: list[str] = []
    expected_ids: list[str] = []
    for plan, req, trace in items:
        cid = req["case_id"]
        expected_ids.append(cid)
        as_of = req["as_of"]
        brief = get_campaign_brief(req["campaign_id"], store=ds)
        scopes = get_case_scopes_and_limits(cid, as_of=as_of, store=ds)
        perf = get_delivery_performance(cid, as_of=as_of, store=ds)
        ab = get_ab_tests(cid, as_of=as_of, store=ds)
        det_verif = verify_plan(plan, req, store=ds)
        blocks.append(
            f"=== CASE {cid} ===\n"
            f"Request: {json.dumps(req)}\n"
            f"Brief Title: {brief['title']}\n"
            f"Brief Content:\n{brief['content']}\n"
            f"Eligible Scopes: {json.dumps(scopes['eligible_scopes'])}\n"
            f"Active Candidate Metrics at {as_of}: {json.dumps([{'ad': c['ad_variant_id'], 'scope': c['scope_id'], 'elig': c['scope_eligible'], 'spend': c['spend_usd'], 'out': c['qualifying_outcomes'], 'pri': c['primary'], 'sec': c['secondary'], 'cap': c['effective_max_spend_usd']} for c in perf['candidates']])}\n"
            f"Completed A/B Tests at {as_of}: {json.dumps(ab['comparisons'])}\n"
            f"Deterministic Verifier: {json.dumps(det_verif.to_dict())}\n"
            f"Tool Calls: {json.dumps([{'tool': t.get('tool'), 'args': t.get('args')} for t in trace.get('tool_calls', [])])}\n"
            f"Agent Final Plan: {json.dumps(plan.to_csv_row())}\n"
        )

    batch_prompt = (
        f"Audit ALL {len(items)} cases below independently and emit one verdict object per case_id ({expected_ids}).\n\n"
        + "\n".join(blocks)
    )
    resp, judge_model = client.generate(
        contents=batch_prompt,
        models=cfg.judge_models,
        role="evaluator_judge_batch",
        case_id=",".join(expected_ids),
        system_instruction=JUDGE_SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_schema=BatchJudgeVerdictSchema,
    )
    parsed = BatchJudgeVerdictSchema.model_validate_json(resp.text)
    out: dict[str, dict[str, Any]] = {}
    for item in parsed.verdicts:
        d = item.model_dump()
        cid = d.pop("case_id")
        out[cid] = {"judge_model": judge_model, **d}
    return out


def evaluate_dataset(
    *,
    dataset: str = "sample",
    case_ids: list[str] | None = None,
    use_judge: bool = True,
    judge_batch_size: int = 1,
    workers: int = 4,
    resume: bool = True,
    eval_out_path: Path | None = None,
    usage_out_path: Path | None = None,
    config: AppConfig | None = None,
    store: DataStore | None = None,
    client: GeminiClient | None = None,
) -> list[dict[str, Any]]:
    """Evaluate all checkpointed cases in traces/<dataset>/ and write evaluation + usage reports."""
    cfg = config or AppConfig()
    ds = store or get_default_store()
    trace_dir = TRACES_DIR / dataset
    reqs = ds.list_requests(dataset)
    if case_ids:
        wanted = set(case_ids)
        reqs = [r for r in reqs if r["case_id"] in wanted]

    ledger = client.ledger if client else UsageLedger()
    judge_client = client if (client or not use_judge) else GeminiClient(config=cfg, ledger=ledger)

    loaded_cases: dict[str, tuple[dict[str, str], CampaignPlan, dict[str, Any], dict[str, Any]]] = {}
    missing_results: dict[str, dict[str, Any]] = {}
    cached_judge: dict[str, dict[str, Any]] = {}
    need_judge: list[tuple[CampaignPlan, dict[str, str], dict[str, Any]]] = []

    for req in reqs:
        cid = req["case_id"]
        trace_file = trace_dir / f"{cid}.json"
        if not trace_file.exists():
            missing_results[cid] = {
                "case_id": cid,
                "status": "MISSING_TRACE",
                "overall_verdict": "FAIL",
                "reason": f"Trace file not found: {trace_file}",
            }
            continue
        plan, trace_payload = _load_plan_from_trace_file(trace_file)
        trace = trace_payload.get("trace", {})
        det = evaluate_case_deterministic(plan, req, trace, store=ds)
        loaded_cases[cid] = (req, plan, trace, trace_payload | {"_det": det})

        eval_cache = trace_dir / f"eval_{cid}.json"
        if use_judge:
            if resume and eval_cache.exists():
                cached_judge[cid] = json.loads(eval_cache.read_text(encoding="utf-8"))
            else:
                need_judge.append((plan, req, trace))

    if use_judge and need_judge:
        assert judge_client is not None
        bs = max(1, judge_batch_size)
        chunks = [need_judge[i : i + bs] for i in range(0, len(need_judge), bs)]

        def _eval_chunk(chunk: list[tuple[CampaignPlan, dict[str, str], dict[str, Any]]]) -> dict[str, dict[str, Any]]:
            if len(chunk) == 1:
                pl, rq, tr = chunk[0]
                res_one = evaluate_case_llm_judge(pl, rq, tr, client=judge_client, store=ds, config=cfg)
                return {rq["case_id"]: res_one}
            batch_res = evaluate_cases_llm_judge_batch(chunk, client=judge_client, store=ds, config=cfg)
            # Backfill any missing case_id individually so every case has an explicit verdict.
            for pl, rq, tr in chunk:
                cid = rq["case_id"]
                if cid not in batch_res:
                    batch_res[cid] = evaluate_case_llm_judge(
                        pl, rq, tr, client=judge_client, store=ds, config=cfg
                    )
            return batch_res

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_eval_chunk, ch) for ch in chunks]
            for fut in as_completed(futs):
                chunk_map = fut.result()
                for cid, jres in chunk_map.items():
                    cached_judge[cid] = jres
                    (trace_dir / f"eval_{cid}.json").write_text(
                        json.dumps(jres, indent=2, ensure_ascii=False), encoding="utf-8"
                    )

    ordered_results: list[dict[str, Any]] = []
    for req in reqs:
        cid = req["case_id"]
        if cid in missing_results:
            ordered_results.append(missing_results[cid])
            continue
        _, plan, trace, payload = loaded_cases[cid]
        det = payload["_det"]
        judge_res = cached_judge.get(cid)

        if not det["deterministic_pass"]:
            overall = "FAIL"
        elif judge_res and judge_res["overall_verdict"] == "FAIL":
            overall = "FAIL"
        elif det["warnings"] or (judge_res and judge_res["overall_verdict"] == "WARN"):
            overall = "WARN"
        else:
            overall = "PASS"

        ordered_results.append(
            {
                "case_id": cid,
                "campaign_id": req["campaign_id"],
                "objective": req["objective"],
                "model_used": payload.get("model_used"),
                "overall_verdict": overall,
                "deterministic": det,
                "judge": judge_res,
            }
        )

    if eval_out_path is not None:
        write_evaluation_report(ordered_results, eval_out_path, dataset=dataset)
    if usage_out_path is not None:
        ledger_file = trace_dir / "usage_ledger.json"
        events = ledger.dump_events()
        if ledger_file.exists():
            saved = json.loads(ledger_file.read_text(encoding="utf-8"))
            if isinstance(saved, list) and len(saved) >= len(events):
                events = saved
        write_usage_report(events, num_requests=len(ordered_results), dest_path=usage_out_path)

    return ordered_results


def write_evaluation_report(
    results: list[dict[str, Any]], dest_path: Path, *, dataset: str
) -> None:
    """Write per-case evaluation report to evaluation.md."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(results)
    n_pass = sum(1 for r in results if r["overall_verdict"] == "PASS")
    n_warn = sum(1 for r in results if r["overall_verdict"] == "WARN")
    n_fail = sum(1 for r in results if r["overall_verdict"] == "FAIL")
    det_pass = sum(1 for r in results if r.get("deterministic", {}).get("deterministic_pass"))

    sample_items = [
        r["deterministic"]["sample_parity"]
        for r in results
        if r.get("deterministic", {}).get("sample_parity") is not None
    ]

    lines = [
        f"# Evaluation Report ({dataset} dataset, {total} cases)",
        "",
        "## Summary",
        "",
        f"- **Total evaluated:** {total}",
        f"- **Overall Verdicts:** PASS={n_pass}, WARN={n_warn}, FAIL={n_fail}",
        f"- **Deterministic Constraint & Grounding Pass:** {det_pass}/{total}",
    ]

    if sample_items:
        n_s = len(sample_items)
        alloc_exact = sum(1 for s in sample_items if s["alloc_exact_match"])
        alloc_keys = sum(1 for s in sample_items if s["alloc_keys_match"])
        dm_cov = sum(1 for s in sample_items if s["dm_keys_covered"])
        ab_ok = sum(1 for s in sample_items if s["analyzed_ab_match"])
        prop_ok = sum(1 for s in sample_items if s["proposed_test_match"])
        cr_ok = sum(1 for s in sample_items if s["creative_ads_overlap"])
        lines.extend(
            [
                f"- **Sample Benchmark Exact Allocation Match:** {alloc_exact}/{n_s}",
                f"- **Sample Benchmark Placement Key Match:** {alloc_keys}/{n_s}",
                f"- **Sample Decision Metrics Coverage:** {dm_cov}/{n_s}",
                f"- **Sample Analyzed A/B Match:** {ab_ok}/{n_s}",
                f"- **Sample Proposed Test Presence Match:** {prop_ok}/{n_s}",
                f"- **Sample Creative Ad Overlap:** {cr_ok}/{n_s}",
            ]
        )

    lines.extend(
        [
            "",
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Tools | Repairs | Reason / Notes |",
            "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |",
        ]
    )

    for r in results:
        cid = r["case_id"]
        verdict = r["overall_verdict"]
        det = r.get("deterministic", {})
        judge = r.get("judge") or {}

        ev_v = judge.get("evidence_verdict") or ("PASS" if det.get("evidence_pass") else "FAIL")
        re_v = judge.get("reasoning_verdict") or ("PASS" if det.get("reasoning_pass") else "FAIL")
        de_v = judge.get("decision_verdict") or ("PASS" if det.get("decision_pass") else "FAIL")
        tools_cnt = det.get("tool_calls_count", 0)
        repairs_cnt = det.get("repairs_count", 0)

        notes_parts: list[str] = []
        if det.get("errors"):
            notes_parts.append("Errors: " + "; ".join(det["errors"]))
        if det.get("warnings"):
            notes_parts.append("Warnings: " + "; ".join(det["warnings"]))
        if det.get("sample_parity") and not det["sample_parity"]["alloc_exact_match"]:
            sp = det["sample_parity"]
            notes_parts.append(
                f"Sample alloc diff: got={sp['got_allocs']} (unalloc={sp['got_unallocated']}) "
                f"vs exp={sp['expected_allocs']} (unalloc={sp['expected_unallocated']})"
            )
        if judge.get("judge_notes"):
            notes_parts.append(judge["judge_notes"])
        note_text = " | ".join(notes_parts).replace("\n", " ").replace("|", "/") or "All checks passed."

        lines.append(
            f"| {cid} | {verdict} | {ev_v} | {re_v} | {de_v} | {tools_cnt} | {repairs_cnt} | {note_text} |"
        )

    dest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_usage_report(
    events: list[dict[str, Any]], *, num_requests: int, dest_path: Path
) -> None:
    """Write token usage and cost breakdown to usage_report.md."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    by_model: dict[str, dict[str, Any]] = {}
    tot_calls = tot_in = tot_out = tot_think = tot_all = 0
    tot_cost = 0.0

    for ev in events:
        m_name = ev.get("model", "unknown")
        b = by_model.setdefault(
            m_name,
            {
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thinking_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            },
        )
        in_t = int(ev.get("input_tokens", 0))
        out_t = int(ev.get("output_tokens", 0))
        th_t = int(ev.get("thinking_tokens", 0))
        all_t = int(ev.get("total_tokens", in_t + out_t + th_t))
        c_usd = float(ev.get("estimated_cost_usd", 0.0))

        b["calls"] += 1
        b["input_tokens"] += in_t
        b["output_tokens"] += out_t
        b["thinking_tokens"] += th_t
        b["total_tokens"] += all_t
        b["estimated_cost_usd"] += c_usd

        tot_calls += 1
        tot_in += in_t
        tot_out += out_t
        tot_think += th_t
        tot_all += all_t
        tot_cost += c_usd

    denom = max(1, num_requests)
    avg_tokens = round(tot_all / denom, 1)
    avg_cost = round(tot_cost / denom, 6)

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        "- **Provider:** Google AI Studio (`google-genai`)",
        f"- **Requests covered:** {num_requests}",
        f"- **Total model calls:** {tot_calls}",
        f"- **Total input tokens:** {tot_in:,}",
        f"- **Total output tokens:** {tot_out:,}",
        f"- **Total thinking tokens:** {tot_think:,}",
        f"- **Total tokens:** {tot_all:,}",
        f"- **Average tokens per request:** {avg_tokens:,}",
        f"- **Estimated total list-rate cost (USD):** ${tot_cost:.4f} *(billed $0.00 on Google AI Studio free tier)*",
        f"- **Estimated list-rate cost per request (USD):** ${avg_cost:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Est. List Cost (USD) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_name, b in sorted(by_model.items()):
        lines.append(
            f"| Google AI Studio | `{m_name}` | {b['calls']} | {b['input_tokens']:,} | "
            f"{b['output_tokens']:,} | {b['thinking_tokens']:,} | {b['total_tokens']:,} | ${b['estimated_cost_usd']:.4f} |"
        )
    lines.append(
        f"| **Total** | **All Models** | **{tot_calls}** | **{tot_in:,}** | **{tot_out:,}** | "
        f"**{tot_think:,}** | **{tot_all:,}** | **${tot_cost:.4f}** |"
    )
    dest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Marketing Budget Agent runs.")
    parser.add_argument("--dataset", choices=("sample", "full"), default="sample")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--judge-batch-size", type=int, default=1)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--eval-out", type=Path, default=EVALUATION_DIR / "evaluation.md")
    parser.add_argument("--usage-out", type=Path, default=EVALUATION_DIR / "usage_report.md")
    args = parser.parse_args()

    res = evaluate_dataset(
        dataset=args.dataset,
        use_judge=not args.no_judge,
        judge_batch_size=args.judge_batch_size,
        workers=args.workers,
        resume=not args.no_resume,
        eval_out_path=args.eval_out,
        usage_out_path=args.usage_out,
    )
    n_pass = sum(1 for r in res if r["overall_verdict"] == "PASS")
    print(f"Evaluated {len(res)} cases ({args.dataset}): PASS={n_pass}/{len(res)}")


if __name__ == "__main__":
    main()
