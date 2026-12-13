"""Level 3 tests: deterministic verifier invariants, schema mapping, and 5-case live agent smoke."""

from __future__ import annotations

import json

import pytest

from agent import AgentPlanSchema, MarketingAgent, to_campaign_plan
from config import AppConfig
from data_store import DataStore
from llm_client import GeminiClient, UsageLedger
from schemas import (
    AllocationItem,
    CampaignPlan,
    EvidenceRefItem,
    ScopeRef,
)
from verifier import verify_plan


def _sample_row_to_plan(row: dict[str, str]) -> CampaignPlan:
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


def test_verifier_passes_all_37_worked_sample_outputs() -> None:
    ds = DataStore()
    for req in ds.list_requests("sample"):
        cid = req["case_id"]
        sample_row = ds.get_sample_output(cid)
        assert sample_row is not None
        plan = _sample_row_to_plan(sample_row)
        res = verify_plan(plan, req, store=ds)
        assert res.passed, f"Verifier falsely rejected sample {cid}: {res.errors}"


def test_verifier_catches_constraint_violations() -> None:
    ds = DataStore()
    req = ds.get_request("case_01")
    sample_plan = _sample_row_to_plan(ds.get_sample_output("case_01"))

    # 1. Budget mismatch
    bad_budget = sample_plan.model_copy(deep=True)
    bad_budget.unallocated_budget_usd = 999
    assert not verify_plan(bad_budget, req, store=ds).passed

    # 2. Exceed active ad_limit ($55 on ad_12 / scope_110)
    bad_cap = sample_plan.model_copy(deep=True)
    bad_cap.allocations_json[0].allocation_usd = 70
    bad_cap.unallocated_budget_usd = 0
    res_cap = verify_plan(bad_cap, req, store=ds)
    assert not res_cap.passed
    assert any("exceeds active effective cap" in e for e in res_cap.errors)

    # 3. Allocate to failing secondary metric (ad_13 in scope_110 has 12% > 10%)
    bad_sec = sample_plan.model_copy(deep=True)
    bad_sec.allocations_json = [
        AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_110"), allocation_usd=50)
    ]
    bad_sec.unallocated_budget_usd = 130
    res_sec = verify_plan(bad_sec, req, store=ds)
    assert not res_sec.passed
    assert any("fails secondary limit" in e for e in res_sec.errors)

    # 4. Allocate to pending secondary metric (ad_12 in scope_29)
    bad_pend = sample_plan.model_copy(deep=True)
    bad_pend.allocations_json = [
        AllocationItem(ad_variant_id="ad_12", scope=ScopeRef(scope_id="scope_29"), allocation_usd=50)
    ]
    bad_pend.unallocated_budget_usd = 130
    res_pend = verify_plan(bad_pend, req, store=ds)
    assert not res_pend.passed
    assert any("unconfirmed secondary" in e for e in res_pend.errors)


def test_agent_smoke_5_diverse_samples() -> None:
    cfg = AppConfig()
    if not cfg.gemini_api_key:
        pytest.skip("GEMINI_API_KEY not configured")

    ds = DataStore()
    ledger = UsageLedger()
    client = GeminiClient(config=cfg, ledger=ledger)
    agent = MarketingAgent(config=cfg, client=client, store=ds)

    smoke_cases = ["case_01", "case_12", "case_32", "case_34", "case_636"]
    for cid in smoke_cases:
        res = agent.run_case(cid)
        print(
            f"[{cid}] model={res.model_used} dur={res.trace['duration_s']}s "
            f"tools={len(res.trace['tool_calls'])} repairs={len(res.trace['repairs'])} "
            f"allocs={[(a.ad_variant_id, a.scope.scope_id, a.allocation_usd) for a in res.plan.allocations_json]} "
            f"unalloc={res.plan.unallocated_budget_usd}",
            flush=True,
        )
        assert res.verification.passed, f"{cid} failed verification: {res.verification.errors}"
        assert len(res.trace["tool_calls"]) >= 1, f"{cid} did not call any tools"
        assert res.trace["tool_calls"][0]["tool"] == "tool_get_case_evidence_bundle"

        sample_out = ds.get_sample_output(cid)
        exp_allocs = {
            (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
            for a in json.loads(sample_out["allocations_json"])
        }
        got_allocs = {
            (a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd)
            for a in res.plan.allocations_json
        }
        assert got_allocs == exp_allocs, f"{cid} allocation mismatch: got={got_allocs}, exp={exp_allocs}"
        assert float(res.plan.unallocated_budget_usd) == pytest.approx(
            float(sample_out["unallocated_budget_usd"]), abs=0.01
        )
