"""Agent retrieval and precision arithmetic tools over DataStore."""

from __future__ import annotations

import math
from typing import Any

from data_store import DataStore, get_default_store


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _format_ms(ms: int) -> str:
    total_s = ms / 1000.0
    mins = int(total_s // 60)
    secs = total_s - mins * 60
    if abs(secs - round(secs)) < 1e-6:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:04.1f}"


def _eval_secondary_limit(value_pct: float | None, operator: str, limit_pct: float) -> bool | None:
    if value_pct is None:
        return None
    if operator == "<=":
        return value_pct <= limit_pct + 1e-9
    if operator == ">=":
        return value_pct >= limit_pct - 1e-9
    raise ValueError(f"Unsupported secondary_operator: {operator}")


def _compute_primary_metric(
    *,
    objective: str,
    spend_usd: float,
    outcomes: int | None,
    outcome_status: str,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
) -> dict[str, Any]:
    unit = "count" if objective == "max_confirmed_outcomes" else "USD"
    if outcome_status != "confirmed" or outcomes is None:
        return {
            "name": objective,
            "value": None,
            "unit": unit,
            "status": outcome_status,
        }

    if objective == "cost_per_outcome":
        if outcomes <= 0:
            return {
                "name": objective,
                "value": None,
                "unit": "USD",
                "status": "unavailable",
            }
        return {
            "name": objective,
            "value": round(spend_usd / outcomes, 2),
            "unit": "USD",
            "status": "confirmed",
        }
    if objective == "max_confirmed_outcomes":
        return {
            "name": objective,
            "value": int(outcomes),
            "unit": "count",
            "status": "confirmed",
        }
    if objective == "net_value":
        if outcome_value_usd is None:
            return {
                "name": objective,
                "value": None,
                "unit": "USD",
                "status": "unavailable",
            }
        inc = incentive_cost_usd or 0.0
        val = outcomes * (outcome_value_usd - inc) - spend_usd
        return {
            "name": objective,
            "value": round(val, 2),
            "unit": "USD",
            "status": "confirmed",
        }
    raise ValueError(f"Unknown objective: {objective}")


def _summarize_deliveries_group(
    *,
    deliveries: list[dict[str, Any]],
    outcomes_by_deliv: dict[str, list[dict[str, Any]]],
    secondary_by_deliv: dict[str, list[dict[str, Any]]],
    success_event: str,
    secondary_metric: str,
    objective: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
) -> dict[str, Any]:
    total_spend = round(sum(float(d["spend_usd"]) for d in deliveries), 2)
    total_impressions = sum(int(d["impressions"]) for d in deliveries)
    total_clicks = sum(int(d["clicks"]) for d in deliveries)

    outcome_reports_used: list[dict[str, Any]] = []
    funnel_reports_used: list[dict[str, Any]] = []
    outcome_counts: list[int] = []
    outcome_pending_dates: list[str] = []
    outcome_missing = False

    sec_reports_used: list[dict[str, Any]] = []
    sec_num = 0
    sec_den = 0
    sec_pending_dates: list[str] = []
    sec_missing = False

    for d in deliveries:
        did = d["delivery_id"]
        o_list = outcomes_by_deliv.get(did, [])
        matched_o = [o for o in o_list if o["event"] == success_event]
        for o in o_list:
            if o["stage"] == "funnel":
                funnel_reports_used.append(o)
        if not matched_o:
            outcome_missing = True
        else:
            rep = matched_o[-1]
            outcome_reports_used.append(rep)
            if rep["count"] is None:
                if rep.get("settles_on"):
                    outcome_pending_dates.append(rep["settles_on"])
                else:
                    outcome_missing = True
            else:
                outcome_counts.append(int(rep["count"]))

        s_list = [s for s in secondary_by_deliv.get(did, []) if s["metric"] == secondary_metric]
        if not s_list:
            sec_missing = True
        else:
            srep = s_list[-1]
            sec_reports_used.append(srep)
            if srep["numerator"] is None or srep["denominator"] is None:
                if srep.get("settles_on"):
                    sec_pending_dates.append(srep["settles_on"])
                else:
                    sec_missing = True
            else:
                sec_num += int(srep["numerator"])
                sec_den += int(srep["denominator"])

    if outcome_pending_dates:
        out_status = "pending"
        total_outcomes = None
    elif outcome_missing or len(outcome_counts) != len(deliveries):
        out_status = "unavailable"
        total_outcomes = None
    else:
        out_status = "confirmed"
        total_outcomes = sum(outcome_counts)

    primary = _compute_primary_metric(
        objective=objective,
        spend_usd=total_spend,
        outcomes=total_outcomes,
        outcome_status=out_status,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
    )

    if sec_pending_dates:
        sec_status = "pending"
        sec_val = None
    elif sec_missing or sec_den <= 0:
        sec_status = "unavailable"
        sec_val = None
    else:
        sec_status = "confirmed"
        sec_val = round((sec_num / sec_den) * 100.0, 2)

    secondary = {
        "name": secondary_metric,
        "value": sec_val,
        "unit": "percent",
        "status": sec_status,
        "operator": secondary_operator,
        "limit": secondary_limit_pct,
        "meets_limit": _eval_secondary_limit(sec_val, secondary_operator, secondary_limit_pct),
        "numerator": sec_num if sec_status == "confirmed" else None,
        "denominator": sec_den if sec_status == "confirmed" else None,
        "pending_settles_on": sorted(set(sec_pending_dates)),
    }

    outcomes_per_dollar = (
        round(total_outcomes / total_spend, 4)
        if (total_outcomes is not None and total_spend > 0)
        else None
    )
    net_val_per_dollar = (
        round(float(primary["value"]) / total_spend, 4)
        if (objective == "net_value" and primary["value"] is not None and total_spend > 0)
        else None
    )

    return {
        "delivery_ids": [d["delivery_id"] for d in deliveries],
        "delivery_dates": sorted({d["delivery_date"] for d in deliveries}),
        "spend_usd": total_spend,
        "impressions": total_impressions,
        "clicks": total_clicks,
        "qualifying_outcomes": total_outcomes,
        "outcomes_per_dollar_spent": outcomes_per_dollar,
        "net_value_per_dollar_spent": net_val_per_dollar,
        "primary": primary,
        "secondary": secondary,
        "outcome_pending_settles_on": sorted(set(outcome_pending_dates)),
        "outcome_report_ids": [r["report_id"] for r in outcome_reports_used],
        "secondary_report_ids": [r["report_id"] for r in sec_reports_used],
        "funnel_reports": [
            {
                "report_id": r["report_id"],
                "delivery_id": r["delivery_id"],
                "event": r["event"],
                "count": r["count"],
                "reported_on": r["reported_on"],
                "settles_on": r["settles_on"],
            }
            for r in funnel_reports_used
        ],
    }


def get_campaign_brief(campaign_id: str, store: DataStore | None = None) -> dict[str, Any]:
    """Retrieve the campaign markdown brief for a given campaign_id."""
    ds = store or get_default_store()
    return ds.get_campaign_brief(campaign_id)


def get_case_scopes_and_limits(
    case_id: str, as_of: str | None = None, store: DataStore | None = None
) -> dict[str, Any]:
    """Retrieve all scopes for a case (eligible and ineligible) and active/upcoming ad_limits at as_of."""
    ds = store or get_default_store()
    req = ds.get_request(case_id)
    cutoff = as_of or req["as_of"]
    scopes = ds.get_case_scopes(case_id)
    scope_ids = [s["scope_id"] for s in scopes]
    active_limits, upcoming_limits = ds.get_ad_limits(scope_ids, cutoff)

    enriched_scopes = []
    for s in scopes:
        sid = s["scope_id"]
        limits_for_scope = [
            lim for (l_sid, _), lim in active_limits.items() if l_sid == sid
        ]
        enriched_scopes.append(
            {
                **s,
                "eligible": bool(s["eligible"]),
                "active_ad_limits": limits_for_scope,
            }
        )

    return {
        "case_id": case_id,
        "as_of": cutoff,
        "eligible_scopes": [s for s in enriched_scopes if s["eligible"]],
        "ineligible_scopes": [s for s in enriched_scopes if not s["eligible"]],
        "upcoming_ad_limits": upcoming_limits,
    }


def get_delivery_performance(
    case_id: str, as_of: str | None = None, store: DataStore | None = None
) -> dict[str, Any]:
    """Retrieve per-(ad_id, scope_id) performance and delivery details up to as_of."""
    ds = store or get_default_store()
    req = ds.get_request(case_id)
    cutoff = as_of or req["as_of"]
    scopes = ds.get_case_scopes(case_id)
    scope_by_id = {s["scope_id"]: s for s in scopes}
    scope_ids = list(scope_by_id.keys())

    deliveries = ds.get_deliveries_for_scopes(scope_ids, cutoff)
    deliv_ids = [d["delivery_id"] for d in deliveries]
    outcomes_by_deliv, excluded_outcomes = ds.get_latest_outcomes(deliv_ids, cutoff)
    secondary_by_deliv, excluded_secondary = ds.get_latest_secondary(deliv_ids, cutoff)
    active_limits, upcoming_limits = ds.get_ad_limits(scope_ids, cutoff)
    ad_ids = sorted({d["ad_id"] for d in deliveries})
    ads_map = ds.get_ads_by_ids(ad_ids)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in deliveries:
        grouped.setdefault((d["ad_id"], d["scope_id"]), []).append(d)

    objective = req["objective"]
    success_event = req["success_event"]
    secondary_metric = req["secondary_metric"]
    secondary_op = req["secondary_operator"]
    secondary_limit = float(req["secondary_limit_pct"])
    outcome_val = _safe_float(req.get("outcome_value_usd"))
    incentive_cost = _safe_float(req.get("incentive_cost_usd"))

    candidates: list[dict[str, Any]] = []
    for (ad_id, scope_id), group in sorted(grouped.items()):
        sc = scope_by_id[scope_id]
        summary = _summarize_deliveries_group(
            deliveries=group,
            outcomes_by_deliv=outcomes_by_deliv,
            secondary_by_deliv=secondary_by_deliv,
            success_event=success_event,
            secondary_metric=secondary_metric,
            objective=objective,
            secondary_operator=secondary_op,
            secondary_limit_pct=secondary_limit,
            outcome_value_usd=outcome_val,
            incentive_cost_usd=incentive_cost,
        )
        ad_limit = active_limits.get((scope_id, ad_id))
        scope_cap = _safe_float(sc.get("max_spend_usd"))
        ad_cap = _safe_float(ad_limit["max_spend_usd"]) if ad_limit else None
        effective_cap = None
        if scope_cap is not None and ad_cap is not None:
            effective_cap = min(scope_cap, ad_cap)
        elif scope_cap is not None:
            effective_cap = scope_cap
        elif ad_cap is not None:
            effective_cap = ad_cap

        ad_info = ads_map.get(ad_id, {})
        candidates.append(
            {
                "ad_variant_id": ad_id,
                "scope_id": scope_id,
                "scope_eligible": bool(sc["eligible"]),
                "scope_summary": {
                    "country": sc["country"],
                    "region": sc["region"],
                    "audience": sc["audience"],
                    "platform": sc["platform"],
                    "channel": sc["channel"],
                    "language": sc["language"],
                    "os": sc["os"],
                    "max_spend_usd": scope_cap,
                },
                "ad_limit": ad_limit,
                "effective_max_spend_usd": effective_cap,
                "ad_source": ad_info.get("ad_source"),
                "brand": ad_info.get("brand"),
                "cta": ad_info.get("cta"),
                **summary,
            }
        )

    candidates.sort(
        key=lambda c: (
            not c["scope_eligible"],
            c["secondary"]["meets_limit"] is not True,
            c["primary"]["status"] != "confirmed",
            (
                c["primary"]["value"]
                if (objective == "cost_per_outcome" and c["primary"]["value"] is not None)
                else (
                    -(c["net_value_per_dollar_spent"] or -1e9)
                    if objective == "net_value"
                    else -(c["outcomes_per_dollar_spent"] or -1e9)
                )
            ),
            c["scope_id"],
            c["ad_variant_id"],
        )
    )

    return {
        "case_id": case_id,
        "campaign_id": req["campaign_id"],
        "as_of": cutoff,
        "decision_deadline": req["decision_deadline"],
        "budget_usd": float(req["budget_usd"]),
        "objective": objective,
        "success_event": success_event,
        "outcome_value_usd": outcome_val,
        "incentive_cost_usd": incentive_cost,
        "secondary_metric": secondary_metric,
        "secondary_operator": secondary_op,
        "secondary_limit_pct": secondary_limit,
        "candidates": candidates,
        "upcoming_ad_limits": upcoming_limits,
        "excluded_post_cutoff_report_ids": {
            "outcome_reports": [r["report_id"] for r in excluded_outcomes],
            "secondary_reports": [r["report_id"] for r in excluded_secondary],
        },
    }


def get_ab_tests(case_id: str, as_of: str | None = None, store: DataStore | None = None) -> dict[str, Any]:
    """Retrieve completed A/B comparisons touching this case's deliveries or campaign deliveries at as_of."""
    ds = store or get_default_store()
    req = ds.get_request(case_id)
    cutoff = as_of or req["as_of"]

    case_scopes = ds.get_case_scopes(case_id)
    case_scope_ids = [s["scope_id"] for s in case_scopes]
    case_deliveries = ds.get_deliveries_for_scopes(case_scope_ids, cutoff)
    case_deliv_ids = [d["delivery_id"] for d in case_deliveries]

    # Also check all campaign ad deliveries in case an A/B test ran on a sister scope of the campaign.
    campaign_ads = ds.get_campaign_ads(req["campaign_id"])
    camp_delivs = ds.get_deliveries_for_ads([a["ad_id"] for a in campaign_ads], cutoff)
    search_deliv_ids = sorted(set(case_deliv_ids) | {d["delivery_id"] for d in camp_delivs})

    ab_rows = ds.get_ab_tests_for_deliveries(search_deliv_ids, cutoff)
    if not ab_rows:
        return {"case_id": case_id, "as_of": cutoff, "comparisons": []}

    all_ab_deliv_ids = sorted({r["delivery_id"] for r in ab_rows})
    delivs_by_id = ds.get_deliveries_by_ids(all_ab_deliv_ids)
    scopes_by_id = ds.get_scopes_by_ids(sorted({d["scope_id"] for d in delivs_by_id.values()}))
    ads_by_id = ds.get_ads_by_ids(sorted({d["ad_id"] for d in delivs_by_id.values()}))
    outcomes_by_deliv, _ = ds.get_latest_outcomes(all_ab_deliv_ids, cutoff)
    secondary_by_deliv, _ = ds.get_latest_secondary(all_ab_deliv_ids, cutoff)

    objective = req["objective"]
    success_event = req["success_event"]
    secondary_metric = req["secondary_metric"]
    secondary_op = req["secondary_operator"]
    secondary_limit = float(req["secondary_limit_pct"])
    outcome_val = _safe_float(req.get("outcome_value_usd"))
    incentive_cost = _safe_float(req.get("incentive_cost_usd"))

    by_comp: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in ab_rows:
        by_comp.setdefault(row["comparison_id"], {}).setdefault(row["arm_id"], []).append(row)

    case_deliv_set = set(case_deliv_ids)
    comparisons: list[dict[str, Any]] = []
    for comp_id, arms_map in sorted(by_comp.items()):
        arm_entries = []
        touches_case = False
        changed_elements = set()
        held_fixed_notes = set()
        reported_dates = set()

        for arm_id, arm_rows in sorted(arms_map.items()):
            arm_delivs = []
            per_delivery_details = []
            for r in arm_rows:
                did = r["delivery_id"]
                if did in case_deliv_set:
                    touches_case = True
                changed_elements.add(r["changed_element"])
                held_fixed_notes.add(r["held_fixed"])
                reported_dates.add(r["reported_on"])
                d = delivs_by_id.get(did)
                if not d or d["delivery_date"] > cutoff:
                    continue
                arm_delivs.append(d)
                single_sum = _summarize_deliveries_group(
                    deliveries=[d],
                    outcomes_by_deliv=outcomes_by_deliv,
                    secondary_by_deliv=secondary_by_deliv,
                    success_event=success_event,
                    secondary_metric=secondary_metric,
                    objective=objective,
                    secondary_operator=secondary_op,
                    secondary_limit_pct=secondary_limit,
                    outcome_value_usd=outcome_val,
                    incentive_cost_usd=incentive_cost,
                )
                sc = scopes_by_id.get(d["scope_id"], {})
                ad = ads_by_id.get(d["ad_id"], {})
                per_delivery_details.append(
                    {
                        "delivery_id": did,
                        "ad_id": d["ad_id"],
                        "scope_id": d["scope_id"],
                        "scope_case_id": sc.get("case_id"),
                        "region": sc.get("region"),
                        "audience": sc.get("audience"),
                        "delivery_date": d["delivery_date"],
                        "assignment_method": r["assignment_method"],
                        "ad_copy": ad.get("ad_copy"),
                        "cta": ad.get("cta"),
                        **single_sum,
                    }
                )

            pooled = _summarize_deliveries_group(
                deliveries=arm_delivs,
                outcomes_by_deliv=outcomes_by_deliv,
                secondary_by_deliv=secondary_by_deliv,
                success_event=success_event,
                secondary_metric=secondary_metric,
                objective=objective,
                secondary_operator=secondary_op,
                secondary_limit_pct=secondary_limit,
                outcome_value_usd=outcome_val,
                incentive_cost_usd=incentive_cost,
            )
            arm_entries.append(
                {
                    "arm_id": arm_id,
                    "deliveries": per_delivery_details,
                    "pooled_summary": pooled,
                }
            )

        comparisons.append(
            {
                "comparison_id": comp_id,
                "touches_current_case_deliveries": touches_case,
                "reported_on": sorted(reported_dates),
                "changed_element": sorted(changed_elements),
                "held_fixed": sorted(held_fixed_notes),
                "arms": arm_entries,
            }
        )

    # Put comparisons directly touching current case deliveries first.
    comparisons.sort(key=lambda c: (not c["touches_current_case_deliveries"], c["comparison_id"]))
    return {"case_id": case_id, "as_of": cutoff, "comparisons": comparisons}


def get_video_segments(
    case_id: str,
    ad_id: str | None = None,
    as_of: str | None = None,
    store: DataStore | None = None,
) -> dict[str, Any]:
    """Retrieve timestamped video segment engagement metrics up to as_of."""
    ds = store or get_default_store()
    req = ds.get_request(case_id)
    cutoff = as_of or req["as_of"]

    scopes = ds.get_case_scopes(case_id)
    delivs = ds.get_deliveries_for_scopes([s["scope_id"] for s in scopes], cutoff)
    if ad_id:
        delivs = [d for d in delivs if d["ad_id"] == ad_id]
    deliv_map = {d["delivery_id"]: d for d in delivs}

    # Include campaign-wide deliveries for ad_id if case scope had none or caller wants ad segments.
    if ad_id and not delivs:
        camp_delivs = ds.get_deliveries_for_ads([ad_id], cutoff)
        deliv_map = {d["delivery_id"]: d for d in camp_delivs}

    segs = ds.get_video_segments(list(deliv_map.keys()), cutoff)
    enriched = []
    for s in segs:
        d = deliv_map.get(s["delivery_id"], {})
        starts = int(s["playbacks_at_start"])
        ends = int(s["playbacks_at_end"])
        cta_clicks = s["cta_clicks"]
        ctr_per_100 = round((cta_clicks / starts) * 100.0, 2) if (cta_clicks is not None and starts > 0) else None
        retention_pct = round((ends / starts) * 100.0, 2) if starts > 0 else None
        enriched.append(
            {
                **s,
                "ad_id": d.get("ad_id"),
                "scope_id": d.get("scope_id"),
                "timestamp_label": f"{_format_ms(int(s['segment_start_ms']))}\u2013{_format_ms(int(s['segment_end_ms']))}",
                "cta_clicks_per_100_starts": ctr_per_100,
                "segment_retention_pct": retention_pct,
            }
        )
    return {"case_id": case_id, "as_of": cutoff, "segments": enriched}


def get_campaign_and_peer_ads(
    campaign_id: str, as_of: str | None = None, store: DataStore | None = None
) -> dict[str, Any]:
    """Retrieve all campaign and peer creatives, including peer delivery/outcome summaries at as_of."""
    ds = store or get_default_store()
    ads = ds.get_campaign_ads(campaign_id)
    peer_ids = [a["ad_id"] for a in ads if a["ad_source"] == "peer"]
    peer_perf: dict[str, list[dict[str, Any]]] = {}

    if peer_ids and as_of:
        peer_delivs = ds.get_deliveries_for_ads(peer_ids, as_of)
        deliv_ids = [d["delivery_id"] for d in peer_delivs]
        outcomes_by_deliv, _ = ds.get_latest_outcomes(deliv_ids, as_of)
        secondary_by_deliv, _ = ds.get_latest_secondary(deliv_ids, as_of)
        scopes_by_id = ds.get_scopes_by_ids(sorted({d["scope_id"] for d in peer_delivs}))

        for d in peer_delivs:
            did = d["delivery_id"]
            sc = scopes_by_id.get(d["scope_id"], {})
            peer_perf.setdefault(d["ad_id"], []).append(
                {
                    "delivery_id": did,
                    "scope_id": d["scope_id"],
                    "delivery_date": d["delivery_date"],
                    "spend_usd": d["spend_usd"],
                    "impressions": d["impressions"],
                    "clicks": d["clicks"],
                    "scope": {
                        "country": sc.get("country"),
                        "region": sc.get("region"),
                        "audience": sc.get("audience"),
                        "platform": sc.get("platform"),
                        "channel": sc.get("channel"),
                        "language": sc.get("language"),
                    },
                    "outcomes": outcomes_by_deliv.get(did, []),
                    "secondary": secondary_by_deliv.get(did, []),
                }
            )

    enriched = []
    for a in ads:
        enriched.append(
            {
                **a,
                "peer_deliveries": peer_perf.get(a["ad_id"], []),
            }
        )
    return {"campaign_id": campaign_id, "ads": enriched}


def compute_metrics_and_caps(
    *,
    budget_usd: float,
    objective: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    proposed_allocations: list[dict[str, Any]] | None = None,
    test_arm_cost_usd: float | None = None,
    test_num_arms: int = 2,
    test_one_time_fee_usd: float = 0.0,
    max_tolerable_failures_denominator: int | None = None,
    reservation_price_usd: float | None = None,
    historical_spend_usd: float | None = None,
    historical_outcomes: int | None = None,
    signed_contribution_per_outcome_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
) -> dict[str, Any]:
    """Precision arithmetic helper for allocations, test feasibility, failure thresholds, and reservations."""
    result: dict[str, Any] = {"budget_usd": round(budget_usd, 2)}

    alloc_total = 0.0
    if proposed_allocations is not None:
        alloc_total = round(sum(float(a.get("allocation_usd", 0.0)) for a in proposed_allocations), 2)
        unalloc = round(budget_usd - alloc_total, 2)
        result["allocation_reconciliation"] = {
            "total_allocated_usd": alloc_total,
            "unallocated_budget_usd": unalloc,
            "within_budget": unalloc >= -1e-9,
        }
    else:
        unalloc = round(budget_usd, 2)

    if test_arm_cost_usd is not None:
        est_cost = round(test_arm_cost_usd * test_num_arms + test_one_time_fee_usd, 2)
        result["test_feasibility"] = {
            "estimated_cost_usd": est_cost,
            "available_for_test_usd": unalloc,
            "fits_budget": unalloc >= est_cost - 1e-9,
            "surplus_or_shortfall_usd": round(unalloc - est_cost, 2),
        }

    if max_tolerable_failures_denominator is not None and secondary_operator == "<=":
        max_failures = math.floor(
            max_tolerable_failures_denominator * (secondary_limit_pct / 100.0) + 1e-9
        )
        result["max_tolerable_failures"] = {
            "denominator": max_tolerable_failures_denominator,
            "limit_pct": secondary_limit_pct,
            "max_count": max_failures,
        }

    if (
        reservation_price_usd is not None
        and historical_spend_usd is not None
        and historical_spend_usd > 0
        and historical_outcomes is not None
        and signed_contribution_per_outcome_usd is not None
    ):
        proj_outcomes = math.floor(reservation_price_usd * (historical_outcomes / historical_spend_usd))
        net_per_outcome = signed_contribution_per_outcome_usd - incentive_cost_usd
        proj_net_val = round(proj_outcomes * net_per_outcome - reservation_price_usd, 2)
        result["reservation_projection"] = {
            "reservation_price_usd": reservation_price_usd,
            "projected_whole_outcomes": proj_outcomes,
            "net_contribution_per_outcome_usd": round(net_per_outcome, 4),
            "projected_net_value_usd": proj_net_val,
            "positive_net_value": proj_net_val > 0,
        }

    return result


def inspect_creative_media(
    ad_id: str,
    *,
    focus_question: str | None = None,
    timestamp_range_ms: tuple[int, int] | None = None,
    crop_top_pct: float | None = None,
    store: DataStore | None = None,
    analyzer: Any = None,
) -> dict[str, Any]:
    """Inspect an ad's copy, CTA, and multimodal VLM analysis (image, carousel, or video)."""
    from media_analyzer import MediaAnalyzer

    ma = analyzer or MediaAnalyzer(store=store or get_default_store())
    return ma.inspect_creative(
        ad_id,
        focus_question=focus_question,
        timestamp_range_ms=timestamp_range_ms,
        crop_top_pct=crop_top_pct,
    )

