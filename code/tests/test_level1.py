"""Level 0 & Level 1 verification tests including 37-sample ground-truth validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from config import AppConfig, DEFAULT_OUTPUT_CSV, OUTPUT_TEMPLATE_CSV
from data_store import DataStore
from llm_client import GeminiClient, UsageLedger
from schemas import (
    AllocationItem,
    CSV_COLUMNS,
    CampaignPlan,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
    write_output_csv,
)
from tools import (
    compute_metrics_and_caps,
    get_ab_tests,
    get_campaign_and_peer_ads,
    get_campaign_brief,
    get_case_scopes_and_limits,
    get_delivery_performance,
    get_video_segments,
)


@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore()


def test_schemas_and_csv_contract(tmp_path: Path) -> None:
    template_cols = OUTPUT_TEMPLATE_CSV.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert template_cols == CSV_COLUMNS

    plan = CampaignPlan(
        case_id="case_test",
        allocations_json=[
            AllocationItem(ad_variant_id="ad_12", scope=ScopeRef(scope_id="scope_110"), allocation_usd=55)
        ],
        unallocated_budget_usd=15.0,
        decision_metrics_json=[
            DecisionMetricItem(
                ad_variant_id="ad_12",
                scope=ScopeRef(scope_id="scope_110"),
                primary=PrimaryMetric(name="cost_per_outcome", value=0, unit="USD", status="confirmed"),
                secondary=SecondaryMetric(
                    name="seven_day_uninstall_rate",
                    value=None,
                    unit="percent",
                    status="pending",
                    operator="<=",
                    limit=10,
                    meets_limit=None,
                ),
            )
        ],
        creative_recommendations_json=[
            CreativeRecommendationItem(
                ad_variant_id=None,
                element="opening shot",
                proposed_change="Show app screen first.",
            )
        ],
        comparisons_json=[
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=["A", "B"],
                varied=["opening"],
                held_fixed=["audience", "offer"],
                decision_rule="Switch if better.",
            )
        ],
        evidence_refs_json=[EvidenceRefItem(source_id="case_test", detail="Budget $70")],
        rationale="Line 1\nLine 2",
    )
    out_csv = tmp_path / "out.csv"
    write_output_csv([plan], out_csv)

    raw_bytes = out_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")

    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = rows[0]
    assert row["unallocated_budget_usd"] == "15"
    assert row["rationale"] == "Line 1 Line 2"
    dm = json.loads(row["decision_metrics_json"])
    assert dm[0]["primary"]["value"] == 0
    assert dm[0]["secondary"]["value"] is None
    assert dm[0]["secondary"]["meets_limit"] is None
    comp = json.loads(row["comparisons_json"])
    assert comp[0]["comparison_id"] is None
    cr = json.loads(row["creative_recommendations_json"])
    assert cr[0]["ad_variant_id"] is None


def test_cutoff_snapshot_and_effective_limit_rules(store: DataStore) -> None:
    # 1. secondary-report_04 (pending on 2026-06-05) vs secondary-report_05 (confirmed 0/28 on 2026-06-08)
    sec_june5, _ = store.get_latest_secondary(["delivery_04"], "2026-06-05")
    assert sec_june5["delivery_04"][0]["report_id"] == "secondary-report_04"
    assert sec_june5["delivery_04"][0]["numerator"] is None

    sec_june8, _ = store.get_latest_secondary(["delivery_04"], "2026-06-08")
    assert sec_june8["delivery_04"][0]["report_id"] == "secondary-report_05"
    assert sec_june8["delivery_04"][0]["numerator"] == 0

    # 2. outcome_reports multi-snapshot update on delivery_1000 (140 on Aug 20 -> 70 on Aug 28)
    out_aug25, excl_aug25 = store.get_latest_outcomes(["delivery_1000"], "2026-08-25")
    by_ev_25 = {r["event"]: r for r in out_aug25["delivery_1000"]}
    assert by_ev_25["verified_first_sandbox_campaign_published"]["count"] == 140
    assert by_ev_25["sandbox_campaign_draft_created"]["count"] == 202
    assert any(r["report_id"] == "outcome-report_2059" for r in excl_aug25)

    out_aug28, _ = store.get_latest_outcomes(["delivery_1000"], "2026-08-28")
    by_ev_28 = {r["event"]: r for r in out_aug28["delivery_1000"]}
    assert by_ev_28["verified_first_sandbox_campaign_published"]["count"] == 70

    # 3. ad_limits effective_on vs reported_on on scope_1006 / ad_117
    active_15, upcoming_15 = store.get_ad_limits(["scope_1006"], "2026-07-15")
    assert active_15[("scope_1006", "ad_117")]["limit_id"] == "ad-limit_419"
    assert any(u["limit_id"] == "ad-limit_420" for u in upcoming_15)

    active_19, upcoming_19 = store.get_ad_limits(["scope_1006"], "2026-07-19")
    assert active_19[("scope_1006", "ad_117")]["limit_id"] == "ad-limit_420"
    assert upcoming_19 == []


def test_calculator_tool_edge_cases() -> None:
    # case_03 style max tolerable failures: floor(denom * 6 / 100)
    res_tol = compute_metrics_and_caps(
        budget_usd=185.0,
        objective="max_confirmed_outcomes",
        secondary_operator="<=",
        secondary_limit_pct=6.0,
        max_tolerable_failures_denominator=45,
    )
    assert res_tol["max_tolerable_failures"]["max_count"] == 2

    # case_636 vs case_637 test feasibility
    res_fit = compute_metrics_and_caps(
        budget_usd=150.0,
        objective="cost_per_outcome",
        secondary_operator="<=",
        secondary_limit_pct=6.0,
        proposed_allocations=[{"allocation_usd": 90}],
        test_arm_cost_usd=25.0,
        test_num_arms=2,
    )
    assert res_fit["allocation_reconciliation"]["unallocated_budget_usd"] == 60.0
    assert res_fit["test_feasibility"]["estimated_cost_usd"] == 50.0
    assert res_fit["test_feasibility"]["fits_budget"] is True

    # case_59 style reservation projection
    res_proj = compute_metrics_and_caps(
        budget_usd=135.0,
        objective="net_value",
        secondary_operator="<=",
        secondary_limit_pct=8.0,
        reservation_price_usd=135.0,
        historical_spend_usd=100.0,
        historical_outcomes=25,
        signed_contribution_per_outcome_usd=5.0,
        incentive_cost_usd=0.55,
    )
    assert res_proj["reservation_projection"]["projected_whole_outcomes"] == 33
    assert res_proj["reservation_projection"]["positive_net_value"] is True


def test_all_37_samples_retrieval_and_metric_parity(store: DataStore) -> None:
    samples = store.list_requests("sample")
    assert len(samples) == 37

    for req in samples:
        cid = req["case_id"]
        camp_id = req["campaign_id"]
        as_of = req["as_of"]

        brief = get_campaign_brief(camp_id, store=store)
        assert brief["campaign_id"] == camp_id and brief["content"]

        scopes_info = get_case_scopes_and_limits(cid, as_of=as_of, store=store)
        perf = get_delivery_performance(cid, as_of=as_of, store=store)
        ab = get_ab_tests(cid, as_of=as_of, store=store)
        segs = get_video_segments(cid, as_of=as_of, store=store)
        ads_info = get_campaign_and_peer_ads(camp_id, as_of=as_of, store=store)
        assert len(ads_info["ads"]) > 0
        assert isinstance(segs["segments"], list)
        assert isinstance(scopes_info["eligible_scopes"], list)

        cand_map = {(c["ad_variant_id"], c["scope_id"]): c for c in perf["candidates"]}

        sample_out = store.get_sample_output(cid)
        assert sample_out is not None

        # 1. Verify allocations respect eligibility, caps, and budget conservation.
        allocs = json.loads(sample_out["allocations_json"])
        unalloc = float(sample_out["unallocated_budget_usd"])
        assert round(sum(float(a["allocation_usd"]) for a in allocs) + unalloc, 2) == round(
            float(req["budget_usd"]), 2
        )
        for a in allocs:
            key = (a["ad_variant_id"], a["scope"]["scope_id"])
            assert key in cand_map, f"{cid}: missing candidate for allocation {key}"
            cand = cand_map[key]
            assert cand["scope_eligible"] is True, f"{cid}: allocated to ineligible {key}"
            cap = cand["effective_max_spend_usd"]
            if cap is not None:
                assert float(a["allocation_usd"]) <= cap + 1e-6, f"{cid}: {key} exceeds cap {cap}"

        # 2. Verify every confirmed/pending decision metric in sample_output matches Level 1 tools.
        dms = json.loads(sample_out["decision_metrics_json"])
        for dm in dms:
            key = (dm["ad_variant_id"], dm["scope"]["scope_id"])
            assert key in cand_map, f"{cid}: missing candidate for decision_metric {key}"
            got = cand_map[key]

            if "spend_usd" in dm and dm["spend_usd"] is not None:
                assert got["spend_usd"] == pytest.approx(float(dm["spend_usd"]), abs=0.02), cid
            if "qualifying_outcomes" in dm and dm["qualifying_outcomes"] is not None:
                assert got["qualifying_outcomes"] == dm["qualifying_outcomes"], cid

            exp_p = dm["primary"]
            got_p = got["primary"]
            assert got_p["status"] == exp_p["status"], f"{cid} {key} primary status mismatch"
            if exp_p["status"] == "confirmed" and exp_p["value"] is not None:
                assert got_p["value"] == pytest.approx(float(exp_p["value"]), abs=0.05), f"{cid} {key} primary value"

            exp_s = dm["secondary"]
            got_s = got["secondary"]
            assert got_s["status"] == exp_s["status"], f"{cid} {key} secondary status mismatch"
            assert got_s["meets_limit"] == exp_s["meets_limit"], f"{cid} {key} meets_limit mismatch"
            if exp_s["status"] == "confirmed" and exp_s["value"] is not None:
                assert got_s["value"] == pytest.approx(float(exp_s["value"]), abs=0.05), f"{cid} {key} secondary value"

        # 3. Verify every analyzed comparison_id in sample_output is retrieved by get_ab_tests.
        ab_ids = {c["comparison_id"] for c in ab["comparisons"]}
        for comp in json.loads(sample_out["comparisons_json"]):
            if comp["status"] == "analyzed":
                assert comp["comparison_id"] in ab_ids, f"{cid}: missing analyzed test {comp['comparison_id']}"


def test_all_500_scored_requests_retrieval_smoke(store: DataStore) -> None:
    full_reqs = store.list_requests("full")
    assert len(full_reqs) == 500
    for req in full_reqs:
        cid = req["case_id"]
        camp_id = req["campaign_id"]
        as_of = req["as_of"]
        brief = get_campaign_brief(camp_id, store=store)
        assert brief["campaign_id"] == camp_id
        scopes_info = get_case_scopes_and_limits(cid, as_of=as_of, store=store)
        perf = get_delivery_performance(cid, as_of=as_of, store=store)
        ab = get_ab_tests(cid, as_of=as_of, store=store)
        segs = get_video_segments(cid, as_of=as_of, store=store)
        ads_info = get_campaign_and_peer_ads(camp_id, as_of=as_of, store=store)
        assert isinstance(scopes_info["eligible_scopes"], list)
        assert isinstance(perf["candidates"], list)
        assert isinstance(ab["comparisons"], list)
        assert isinstance(segs["segments"], list)
        assert len(ads_info["ads"]) > 0


def test_gemini_client_live_smoke() -> None:
    cfg = AppConfig()
    if not cfg.gemini_api_key:
        pytest.skip("GEMINI_API_KEY not configured")
    ledger = UsageLedger()
    client = GeminiClient(config=cfg, ledger=ledger)
    resp, used_model = client.generate(
        contents="Reply with exact word: READY",
        models=("gemini-3.5-flash-lite", "gemini-3.8-flash"),
        role="smoke_test",
        case_id="smoke",
    )
    assert "READY" in (resp.text or "").upper()
    summary = ledger.summarize()
    assert summary["total_calls"] == 1
    assert used_model in summary["by_model"]
    assert summary["input_tokens"] > 0
