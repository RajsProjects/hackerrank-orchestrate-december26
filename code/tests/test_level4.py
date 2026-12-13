"""Level 4 unit tests for evaluator, sample parity scoring, and report generation."""

from __future__ import annotations

import json
from pathlib import Path

from data_store import DataStore
from evaluator import (
    compute_sample_parity,
    evaluate_case_deterministic,
    write_evaluation_report,
    write_usage_report,
)
from schemas import CampaignPlan


def _sample_to_plan(row: dict[str, str]) -> CampaignPlan:
    return CampaignPlan(
        case_id=row["case_id"],
        allocations_json=json.loads(row["allocations_json"]),
        unallocated_budget_usd=float(row["unallocated_budget_usd"]),
        decision_metrics_json=json.loads(row["decision_metrics_json"]),
        creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
        comparisons_json=json.loads(row["comparisons_json"]),
        evidence_refs_json=json.loads(row["evidence_refs_json"]),
        rationale=row["rationale"],
    )


def test_deterministic_eval_and_sample_parity_on_all_37_samples(tmp_path: Path) -> None:
    ds = DataStore()
    results = []
    for req in ds.list_requests("sample"):
        cid = req["case_id"]
        sample_row = ds.get_sample_output(cid)
        assert sample_row is not None
        plan = _sample_to_plan(sample_row)
        trace = {"tool_calls": [{"tool": "tool_get_case_evidence_bundle", "args": {"target_case_id": cid}}], "repairs": []}
        det = evaluate_case_deterministic(plan, req, trace, store=ds)
        assert det["deterministic_pass"], f"{cid}: {det['errors']}"
        assert det["evidence_pass"]
        assert det["reasoning_pass"]
        assert det["decision_pass"]

        parity = compute_sample_parity(plan, sample_row)
        assert parity["alloc_exact_match"], f"{cid} parity mismatch"
        assert parity["dm_keys_covered"]
        assert parity["analyzed_ab_match"]
        assert parity["proposed_test_match"]
        results.append(
            {
                "case_id": cid,
                "overall_verdict": "PASS",
                "deterministic": det,
                "judge": None,
            }
        )

    eval_md = tmp_path / "evaluation.md"
    write_evaluation_report(results, eval_md, dataset="sample")
    text = eval_md.read_text(encoding="utf-8")
    assert "PASS=37, WARN=0, FAIL=0" in text
    assert "Sample Benchmark Exact Allocation Match:** 37/37" in text


def test_usage_report_generation(tmp_path: Path) -> None:
    events = [
        {
            "role": "agent_tool_turn",
            "case_id": "case_01",
            "model": "gemini-2.5-flash",
            "input_tokens": 1000,
            "output_tokens": 100,
            "thinking_tokens": 0,
            "total_tokens": 1100,
            "estimated_cost_usd": 0.00055,
        },
        {
            "role": "agent_synthesize",
            "case_id": "case_01",
            "model": "gemini-4-hydrogen",
            "input_tokens": 2000,
            "output_tokens": 300,
            "thinking_tokens": 400,
            "total_tokens": 2700,
            "estimated_cost_usd": 0.0,
        },
    ]
    out_md = tmp_path / "usage_report.md"
    write_usage_report(events, num_requests=1, dest_path=out_md)
    txt = out_md.read_text(encoding="utf-8")
    assert "gemini-2.5-flash" in txt
    assert "gemini-4-hydrogen" in txt
    assert "3,800" in txt
