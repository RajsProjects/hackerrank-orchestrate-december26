"""Hard constraint and grounding verifier for CampaignPlan outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from data_store import DataStore, get_default_store
from schemas import CampaignPlan
from tools import get_ab_tests, get_delivery_performance


@dataclass
class VerificationResult:
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "errors": self.errors,
            "warnings": self.warnings,
            "confidence": round(self.confidence, 3),
        }


def verify_plan(
    plan: CampaignPlan,
    req: dict[str, str],
    *,
    store: DataStore | None = None,
) -> VerificationResult:
    """Audit a CampaignPlan against exact DB ground truth, caps, cutoffs, and secondary limits."""
    ds = store or get_default_store()
    errors: list[str] = []
    warnings: list[str] = []

    case_id = req["case_id"]
    as_of = req["as_of"]
    budget_usd = float(req["budget_usd"])

    if plan.case_id != case_id:
        errors.append(f"case_id mismatch: got {plan.case_id!r}, expected {case_id!r}")

    perf = get_delivery_performance(case_id, as_of=as_of, store=ds)
    cand_map = {(c["ad_variant_id"], c["scope_id"]): c for c in perf["candidates"]}
    scopes_by_id = {s["scope_id"]: s for s in ds.get_case_scopes(case_id)}
    ab_data = get_ab_tests(case_id, as_of=as_of, store=ds)
    valid_ab_ids = {c["comparison_id"] for c in ab_data["comparisons"]}

    excluded_report_ids = (
        set(perf["excluded_post_cutoff_report_ids"]["outcome_reports"])
        | set(perf["excluded_post_cutoff_report_ids"]["secondary_reports"])
    )

    # 1. Budget reconciliation
    alloc_sum = round(sum(float(a.allocation_usd) for a in plan.allocations_json), 2)
    unalloc = round(float(plan.unallocated_budget_usd), 2)
    if abs((alloc_sum + unalloc) - round(budget_usd, 2)) > 0.02:
        errors.append(
            f"Budget mismatch: sum(allocations)={alloc_sum} + unallocated={unalloc} != budget_usd={budget_usd}"
        )

    # 2. Allocations validity: eligibility, caps, scope total caps, secondary limit, presence in decision_metrics
    dm_map = {(d.ad_variant_id, d.scope.scope_id): d for d in plan.decision_metrics_json}
    seen_allocs: set[tuple[str, str]] = set()
    scope_totals: dict[str, float] = {}
    for alloc in plan.allocations_json:
        key = (alloc.ad_variant_id, alloc.scope.scope_id)
        amt = float(alloc.allocation_usd)
        if amt <= 0:
            errors.append(f"Allocation for {key} has non-positive amount {amt}; omit zero allocations.")
            continue
        if key in seen_allocs:
            errors.append(f"Duplicate allocation row for {key}.")
        seen_allocs.add(key)
        scope_totals[alloc.scope.scope_id] = round(scope_totals.get(alloc.scope.scope_id, 0.0) + amt, 2)

        sc = scopes_by_id.get(alloc.scope.scope_id)
        if not sc:
            errors.append(f"Scope {alloc.scope.scope_id} does not belong to {case_id}.")
            continue
        if not bool(sc["eligible"]):
            errors.append(f"Scope {alloc.scope.scope_id} is ineligible (eligible=0) for {case_id}.")

        cand = cand_map.get(key)
        if not cand:
            errors.append(f"Allocated pair {key} has no historical delivery record in {case_id} up to {as_of}.")
            continue

        cap = cand["effective_max_spend_usd"]
        if cap is not None and amt > float(cap) + 0.01:
            errors.append(
                f"Allocation {amt} for {key} exceeds active effective cap {cap} "
                f"(scope cap={cand['scope_summary']['max_spend_usd']}, ad_limit={cand['ad_limit']})."
            )

        ad_lim = cand.get("ad_limit")
        if ad_lim and ad_lim.get("remaining_capacity") == 0 and amt > 0:
            errors.append(f"Allocation {amt} for {key} violates ad_limit remaining_capacity=0.")

        sec = cand["secondary"]
        if sec["status"] == "confirmed" and sec["meets_limit"] is False:
            errors.append(
                f"Allocated {key} fails secondary limit ({sec['name']}={sec['value']}% "
                f"vs {sec['operator']} {sec['limit']}%)."
            )
        elif sec["status"] in ("pending", "unavailable"):
            errors.append(
                f"Allocated {key} has unconfirmed secondary metric status={sec['status']} "
                f"(cannot confirm {sec['operator']} {sec['limit']}% at cutoff {as_of})."
            )

        if key not in dm_map:
            errors.append(f"Allocated pair {key} is missing from decision_metrics_json.")

    # Scope-level total cap across all ads allocated to the same scope_id
    for sid, total_amt in scope_totals.items():
        sc = scopes_by_id.get(sid)
        if sc and sc.get("max_spend_usd") is not None:
            sc_cap = float(sc["max_spend_usd"])
            if total_amt > sc_cap + 0.01:
                errors.append(
                    f"Total allocation across all ads in {sid} is {total_amt}, exceeding scope cap {sc_cap}."
                )

    # 3. Decision metrics grounding against DB values
    for dm in plan.decision_metrics_json:
        key = (dm.ad_variant_id, dm.scope.scope_id)
        cand = cand_map.get(key)
        if not cand:
            errors.append(f"decision_metrics_json references unknown candidate {key} for {case_id}.")
            continue

        db_sec = cand["secondary"]
        if dm.secondary.operator != req["secondary_operator"]:
            errors.append(
                f"decision_metrics {key} secondary.operator={dm.secondary.operator!r} "
                f"!= {req['secondary_operator']!r}."
            )
        if abs(float(dm.secondary.limit) - float(req["secondary_limit_pct"])) > 0.01:
            errors.append(
                f"decision_metrics {key} secondary.limit={dm.secondary.limit} "
                f"!= {req['secondary_limit_pct']}."
            )
        if dm.secondary.status in ("confirmed", "pending") and db_sec["status"] in ("confirmed", "pending"):
            if dm.secondary.status != db_sec["status"]:
                errors.append(
                    f"decision_metrics {key} secondary.status={dm.secondary.status!r} "
                    f"!= DB status {db_sec['status']!r} at {as_of}."
                )
            elif db_sec["status"] == "confirmed" and dm.secondary.value is not None:
                if abs(float(dm.secondary.value) - float(db_sec["value"])) > 0.15:
                    errors.append(
                        f"decision_metrics {key} secondary.value={dm.secondary.value} "
                        f"!= DB value {db_sec['value']}."
                    )
                if dm.secondary.meets_limit != db_sec["meets_limit"]:
                    errors.append(
                        f"decision_metrics {key} secondary.meets_limit={dm.secondary.meets_limit} "
                        f"!= DB meets_limit={db_sec['meets_limit']}."
                    )

        db_pri = cand["primary"]
        if dm.primary.status == "confirmed" and db_pri["status"] == "confirmed":
            if db_pri["value"] is not None and dm.primary.value is not None:
                if abs(float(dm.primary.value) - float(db_pri["value"])) > 0.25:
                    errors.append(
                        f"decision_metrics {key} primary.value={dm.primary.value} "
                        f"!= DB value {db_pri['value']}."
                    )
        if dm.primary.status == "confirmed" and db_pri["status"] == "pending":
            errors.append(f"decision_metrics {key} marks primary confirmed while DB is pending at {as_of}.")

    # 4. Cutoff compliance on evidence_refs_json and comparisons_json
    for ref in plan.evidence_refs_json:
        if ref.source_id in excluded_report_ids:
            errors.append(
                f"evidence_refs_json cites post-cutoff report {ref.source_id} (reported_on > {as_of})."
            )

    for comp in plan.comparisons_json:
        if comp.status == "analyzed":
            if not comp.comparison_id:
                errors.append("Analyzed comparison is missing comparison_id.")
            elif comp.comparison_id not in valid_ab_ids:
                errors.append(
                    f"Analyzed comparison_id {comp.comparison_id!r} not found for {case_id} up to {as_of}."
                )
        elif comp.status == "proposed":
            if comp.comparison_id is not None:
                errors.append("Proposed comparison must have comparison_id=null.")
            if comp.available_for_test_usd is not None:
                if abs(float(comp.available_for_test_usd) - unalloc) > 0.02:
                    errors.append(
                        f"Proposed comparison available_for_test_usd={comp.available_for_test_usd} "
                        f"!= unallocated_budget_usd={unalloc}."
                    )
            if (
                comp.estimated_cost_usd is not None
                and comp.available_for_test_usd is not None
                and comp.fits_budget is not None
            ):
                expected_fit = float(comp.available_for_test_usd) >= float(comp.estimated_cost_usd) - 1e-6
                if comp.fits_budget != expected_fit:
                    errors.append(
                        f"Proposed comparison fits_budget={comp.fits_budget} inconsistent with "
                        f"available={comp.available_for_test_usd} vs estimated={comp.estimated_cost_usd}."
                    )

    # 5. Soft completeness & arithmetic sanity warnings for repair consideration
    q_lower = req["question"].lower()
    if not plan.evidence_refs_json:
        errors.append("evidence_refs_json must cite supporting source_ids.")
    if not plan.rationale.strip():
        errors.append("rationale must not be empty.")
    if ("propose" in q_lower or "follow-up" in q_lower or "future test" in q_lower or "sketch" in q_lower):
        if not any(c.status == "proposed" for c in plan.comparisons_json):
            warnings.append("Question appears to request a proposed follow-up test, none present in comparisons_json.")
    if ab_data["comparisons"] and any(c["touches_current_case_deliveries"] for c in ab_data["comparisons"]):
        if not any(c.status == "analyzed" for c in plan.comparisons_json):
            warnings.append("Case has completed A/B test touching its deliveries, none analyzed in comparisons_json.")

    # Check if an allocation looks like (cap - historical_spend) or left eligible passing capacity unused
    alloc_by_key = {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in plan.allocations_json}
    if unalloc > 0.01:
        for key, amt in alloc_by_key.items():
            cand = cand_map.get(key)
            if not cand:
                continue
            cap = cand.get("effective_max_spend_usd")
            hist_spend = float(cand.get("spend_usd") or 0.0)
            if cap is not None and float(cap) > hist_spend + 0.01:
                if abs(amt - round(float(cap) - hist_spend, 2)) <= 0.05 or abs(amt - hist_spend) <= 0.05:
                    warnings.append(
                        f"Sanity check on {key}: allocated {amt} equals (cap - historical_spend) or historical_spend "
                        f"while unallocated_budget_usd={unalloc}. Remember max_spend_usd={cap} is TODAY'S NEW allocation cap, "
                        f"so do NOT subtract historical spend_usd ({hist_spend}) unless a specific rule requires it."
                    )

        # Check for unutilized eligible scope capacity with confirmed passing candidates
        for sid, sc in scopes_by_id.items():
            if not bool(sc["eligible"]):
                continue
            sc_cap = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else budget_usd
            rem_sc = round(sc_cap - scope_totals.get(sid, 0.0), 2)
            if rem_sc > 0.5:
                avail_cands = [
                    c["ad_variant_id"]
                    for c in perf["candidates"]
                    if c["scope_id"] == sid
                    and c["secondary"]["meets_limit"] is True
                    and c["primary"]["status"] == "confirmed"
                    and (c["effective_max_spend_usd"] is None or alloc_by_key.get((c["ad_variant_id"], sid), 0.0) < float(c["effective_max_spend_usd"]) - 0.01)
                    and not (c.get("ad_limit") and c["ad_limit"].get("remaining_capacity") == 0)
                ]
                if avail_cands and req["objective"] != "net_value":
                    warnings.append(
                        f"Eligible scope {sid} still has ${rem_sc} remaining capacity and passing candidates {avail_cands} "
                        f"while unallocated_budget_usd=${unalloc}. Verify whether remaining budget should be allocated."
                    )

    # Check greedy efficiency order on cost_per_outcome (strictly cheaper passing candidate has unused cap)
    if req["objective"] == "cost_per_outcome" and alloc_by_key:
        for sid, sc in scopes_by_id.items():
            if not bool(sc["eligible"]):
                continue
            sc_cap = float(sc["max_spend_usd"]) if sc.get("max_spend_usd") is not None else budget_usd
            rem_sc = round(sc_cap - scope_totals.get(sid, 0.0), 2)
            if rem_sc <= 0.5:
                continue
            for c in perf["candidates"]:
                if c["scope_id"] != sid or c["secondary"]["meets_limit"] is not True or c["primary"]["status"] != "confirmed":
                    continue
                if c.get("ad_limit") and c["ad_limit"].get("remaining_capacity") == 0:
                    continue
                cand_cap = c["effective_max_spend_usd"]
                cur_amt = alloc_by_key.get((c["ad_variant_id"], sid), 0.0)
                rem_cand = rem_sc if cand_cap is None else min(rem_sc, round(float(cand_cap) - cur_amt, 2))
                if rem_cand <= 0.5 or c["primary"]["value"] is None:
                    continue
                c_val = float(c["primary"]["value"])
                costlier = [
                    f"{ok[0]}@{ok[1]} (${cand_map[ok]['primary']['value']})"
                    for ok in alloc_by_key
                    if ok in cand_map
                    and cand_map[ok]["primary"]["status"] == "confirmed"
                    and cand_map[ok]["primary"]["value"] is not None
                    and float(cand_map[ok]["primary"]["value"]) > c_val + 0.05
                ]
                if costlier:
                    warnings.append(
                        f"Efficiency check: {c['ad_variant_id']}@{sid} (${c_val}/outcome) still has ${rem_cand} unused capacity "
                        f"while budget went to costlier {costlier}. Verify whether {c['ad_variant_id']}@{sid} should fill its cap first."
                    )

    missing_eligible_dm = [
        f"{c['ad_variant_id']}@{c['scope_id']}"
        for c in perf["candidates"]
        if c["scope_eligible"]
        and (c["effective_max_spend_usd"] is None or c["effective_max_spend_usd"] > 0)
        and (c["ad_variant_id"], c["scope_id"]) not in dm_map
    ]
    if missing_eligible_dm:
        warnings.append(
            f"decision_metrics_json is missing eligible candidate(s) {missing_eligible_dm}; include all evaluated eligible candidates."
        )

    penalty = 0.25 * len(errors) + 0.08 * len(warnings)
    confidence = max(0.0, 1.0 - penalty)
    return VerificationResult(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        confidence=confidence,
    )
