"""Tool-using Gemini marketing budget agent with verification and self-repair."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field

from config import AppConfig
from data_store import DataStore, get_default_store
from llm_client import GeminiClient, UsageLedger
from media_analyzer import MediaAnalyzer
from schemas import (
    AllocationItem,
    CampaignPlan,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    MetricStatus,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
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
from verifier import VerificationResult, verify_plan


# Gemini Developer API rejects JSON Schema additionalProperties/extra=allow,
# so we use strict explicit Pydantic models for structured output, then map to CampaignPlan.
class AgentScopeRef(BaseModel):
    scope_id: str


class AgentAllocation(BaseModel):
    ad_variant_id: str
    scope: AgentScopeRef
    allocation_usd: float


class AgentPrimaryMetric(BaseModel):
    name: str
    value: float | None = None
    unit: str
    status: MetricStatus


class AgentSecondaryMetric(BaseModel):
    name: str
    value: float | None = None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None = None
    numerator: int | None = None
    denominator: int | None = None


class AgentDecisionMetric(BaseModel):
    ad_variant_id: str
    scope: AgentScopeRef
    primary: AgentPrimaryMetric
    secondary: AgentSecondaryMetric
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None


class AgentCreativeRecommendation(BaseModel):
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class AgentComparison(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class AgentEvidenceRef(BaseModel):
    source_id: str
    detail: str


class AgentPlanSchema(BaseModel):
    case_id: str
    allocations_json: list[AgentAllocation] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics_json: list[AgentDecisionMetric] = Field(default_factory=list)
    creative_recommendations_json: list[AgentCreativeRecommendation] = Field(default_factory=list)
    comparisons_json: list[AgentComparison] = Field(default_factory=list)
    evidence_refs_json: list[AgentEvidenceRef] = Field(default_factory=list)
    rationale: str


def to_campaign_plan(agent_plan: AgentPlanSchema) -> CampaignPlan:
    """Convert strict AgentPlanSchema into canonical CampaignPlan."""
    return CampaignPlan(
        case_id=agent_plan.case_id,
        allocations_json=[
            AllocationItem(
                ad_variant_id=a.ad_variant_id,
                scope=ScopeRef(scope_id=a.scope.scope_id),
                allocation_usd=a.allocation_usd,
            )
            for a in agent_plan.allocations_json
        ],
        unallocated_budget_usd=agent_plan.unallocated_budget_usd,
        decision_metrics_json=[
            DecisionMetricItem(
                ad_variant_id=d.ad_variant_id,
                scope=ScopeRef(scope_id=d.scope.scope_id),
                primary=PrimaryMetric(
                    name=d.primary.name,
                    value=d.primary.value,
                    unit=d.primary.unit,
                    status=d.primary.status,
                ),
                secondary=SecondaryMetric(
                    name=d.secondary.name,
                    value=d.secondary.value,
                    unit=d.secondary.unit,
                    status=d.secondary.status,
                    operator=d.secondary.operator,
                    limit=d.secondary.limit,
                    meets_limit=d.secondary.meets_limit,
                    numerator=d.secondary.numerator,
                    denominator=d.secondary.denominator,
                ),
                spend_usd=d.spend_usd,
                qualifying_outcomes=d.qualifying_outcomes,
            )
            for d in agent_plan.decision_metrics_json
        ],
        creative_recommendations_json=[
            CreativeRecommendationItem(
                ad_variant_id=c.ad_variant_id,
                element=c.element,
                proposed_change=c.proposed_change,
                reference=c.reference,
                reason=c.reason,
                source_id=c.source_id,
            )
            for c in agent_plan.creative_recommendations_json
        ],
        comparisons_json=[
            ComparisonItem(
                status=cp.status,
                comparison_id=cp.comparison_id,
                arms=cp.arms,
                varied=cp.varied,
                held_fixed=cp.held_fixed,
                finding=cp.finding,
                decision_rule=cp.decision_rule,
                estimated_cost_usd=cp.estimated_cost_usd,
                available_for_test_usd=cp.available_for_test_usd,
                fits_budget=cp.fits_budget,
                fits_deadline=cp.fits_deadline,
            )
            for cp in agent_plan.comparisons_json
        ],
        evidence_refs_json=[
            EvidenceRefItem(source_id=e.source_id, detail=e.detail)
            for e in agent_plan.evidence_refs_json
        ],
        rationale=agent_plan.rationale,
    )


SYSTEM_INSTRUCTION = """You are a senior media-buying and experimentation analyst at a marketing agency.
Given a client marketing request, you MUST use the provided tools to gather all evidence up to `as_of`, inspect relevant creative assets, verify calculations, and produce an accurate campaign budget plan.

Strict Domain Rules:
1. ALWAYS call `tool_get_case_evidence_bundle(case_id)` first to inspect the campaign brief, scopes/caps, delivery performance, A/B tests, video segments, and ads.
2. Creative inspection: `campaign_and_peer_ads` already includes `cached_creative_analysis` for pre-inspected ads. Call `tool_inspect_creative_media(...)` ONLY when an ad relevant to the question/decision has `cached_creative_analysis: null`, or when you need a live focused check (`crop_top_pct`, `timestamp_start_ms`/`timestamp_end_ms`, or `focus_question`). Call multiple needed tools in the same turn when possible.
3. Call `tool_compute_metrics_and_caps(...)` whenever verifying allocation sums, test budget feasibility, max tolerable failure counts, or reservation `net_value` projections.
4. Cutoff & Settlement (`as_of`):
   - NEVER rely on records reported after `as_of` (`excluded_post_cutoff_report_ids`) or `ad_limits` with `effective_on > as_of` (`upcoming_ad_limits`) for today's spend.
   - Do NOT allocate spend to any `(ad_id, scope_id)` whose secondary metric is `pending`, `unavailable`, or fails (`meets_limit == false`), nor to ineligible scopes (`scope_eligible == false`), nor beyond `effective_max_spend_usd` (or `remaining_capacity == 0`).
   - Always enforce the exact `secondary_operator` (`<=` or `>=`) and `secondary_limit_pct` from the request metadata (`meets_limit` in DB), even if the question mentions a reviewer mistakenly treating a boundary match as a failure.
   - Reconcile `sum(allocations_json.allocation_usd) + unallocated_budget_usd == budget_usd`. Leave unsupported/capped/negative-net-value budget in `unallocated_budget_usd`.
5. Objectives & Greedy Allocation Up To Scope & Ad Caps:
   - `candidates` are pre-sorted with eligible, limit-passing winners first. When a question asks you to identify an early-funnel leader (e.g., clicks or installs) before allocating budget, report that funnel leader in your reasoning/metrics, and allocate budget using the primary objective (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) winner among passing ads. Always verify the #1 ranked candidate against any creative/copy/question constraints (e.g., location text, asset rules, reservations).
     - `cost_per_outcome`: lowest `primary.value` (USD per outcome) first.
     - `max_confirmed_outcomes`: highest `outcomes_per_dollar_spent` (and confirmed volume) first.
     - `net_value`: highest `net_value_per_dollar_spent` first (unless the request explicitly defines full-budget alternative reservations or finance terms in `ad_limits.reason`, in which case use `tool_compute_metrics_and_caps` to compare net values and do not book negative net value).
   - CRITICAL CAP RULE: `request.budget_usd` is TODAY'S remaining budget to allocate. `scope_summary.max_spend_usd` and `ad_limit.max_spend_usd` are MAXIMUM NEW ALLOCATION CAPS for today (`allocation_usd <= effective_max_spend_usd`). NEVER subtract historical `spend_usd` from `max_spend_usd`!
   - `scope_summary.max_spend_usd` is the **TOTAL spend cap for the entire `scope_id`** across all ads funded in that scope. Once a scope's winning ad fills `scope_summary.max_spend_usd` (or its `ad_limit`), do NOT add a second ad into that same full scope—move remaining budget to the next eligible scope (or leave it in `unallocated_budget_usd` if no eligible scope capacity remains).
6. A/B Comparisons & Creative Recommendations:
   - Only include `analyzed` comparisons in `comparisons_json` if a completed A/B test touches this case's deliveries OR is directly relevant to the client's question (do NOT include unrelated sister-scope tests). Note if multiple attributes changed simultaneously (confounded attribution—credit only the tested whole, and isolate single changes in follow-up tests).
   - Only include a `proposed` test (`status="proposed"`, `comparison_id=null`) when the question asks for a follow-up test/experiment OR when pending/confounded evidence prevents committing budget cleanly; otherwise leave `comparisons_json` as `[]`. When proposing a test, specify `arms`, `varied`, `held_fixed`, and `decision_rule` (plus `estimated_cost_usd`, `available_for_test_usd` = `unallocated_budget_usd`, `fits_budget`, and `fits_deadline` when prices/deadlines are given).
   - Cite concrete `source_id`s (`case_XX`, `scope_XX`, `ad-limit_XX`, `delivery_XX`, `outcome-report_XX`, `secondary-report_XX`, `ab-test_XX`, `video-segment_XX`, `ad_XX`) in `evidence_refs_json`.
   - Include ALL candidate `(ad_variant_id, scope_id)` rows from eligible scopes (plus any ineligible ones specifically evaluated/mentioned in the question) in `decision_metrics_json`, and keep `rationale` concise (2-4 factual sentences).
"""


@dataclass
class AgentRunResult:
    plan: CampaignPlan
    verification: VerificationResult
    model_used: str
    trace: dict[str, Any] = field(default_factory=dict)


class MarketingAgent:
    """Tool-calling agent with grounded verification and self-repair."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        client: GeminiClient | None = None,
        store: DataStore | None = None,
        media_analyzer: MediaAnalyzer | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.store = store or get_default_store()
        self.client = client or GeminiClient(config=self.config)
        self.media_analyzer = media_analyzer or MediaAnalyzer(
            config=self.config, client=self.client, store=self.store
        )

    def _build_tools(self, req: dict[str, str], trace_calls: list[dict[str, Any]]) -> tuple[list[Any], dict[str, Any]]:
        case_id = req["case_id"]
        as_of = req["as_of"]
        campaign_id = req["campaign_id"]

        def tool_get_case_evidence_bundle(target_case_id: str) -> dict[str, Any]:
            """Retrieve the complete as_of-filtered evidence bundle (brief, scopes, limits, performance, A/B tests, video segments, ads)."""
            cid = target_case_id or case_id
            r = self.store.get_request(cid)
            ads_bundle = get_campaign_and_peer_ads(r["campaign_id"], as_of=r["as_of"], store=self.store)
            # Attach cached VLM creative analysis inline when already analyzed to avoid redundant calls.
            for ad_row in ads_bundle["ads"]:
                norm_key = "\n".join(
                    ln.strip() for ln in (ad_row.get("media_path") or "").splitlines() if ln.strip()
                )
                if not norm_key:
                    ad_row["cached_creative_analysis"] = {"media_type": "text_only"}
                elif norm_key in self.media_analyzer._cache:
                    ad_row["cached_creative_analysis"] = self.media_analyzer._cache[norm_key]["analysis"]
                else:
                    ad_row["cached_creative_analysis"] = None

            # Trim ab_tests to comparisons touching this case (plus compact index of sister tests).
            ab_full = get_ab_tests(cid, as_of=r["as_of"], store=self.store)
            ab_compact = []
            for comp in ab_full["comparisons"]:
                if comp["touches_current_case_deliveries"]:
                    ab_compact.append(comp)
                else:
                    ab_compact.append(
                        {
                            "comparison_id": comp["comparison_id"],
                            "touches_current_case_deliveries": False,
                            "reported_on": comp["reported_on"],
                            "changed_element": comp["changed_element"],
                            "held_fixed": comp["held_fixed"],
                            "arms": [
                                {"arm_id": a["arm_id"], "pooled_summary": a["pooled_summary"]}
                                for a in comp["arms"]
                            ],
                        }
                    )

            return {
                "request": r,
                "campaign_brief": get_campaign_brief(r["campaign_id"], store=self.store),
                "scopes_and_limits": get_case_scopes_and_limits(cid, as_of=r["as_of"], store=self.store),
                "delivery_performance": get_delivery_performance(cid, as_of=r["as_of"], store=self.store),
                "ab_tests": {"case_id": cid, "as_of": r["as_of"], "comparisons": ab_compact},
                "video_segments": get_video_segments(cid, as_of=r["as_of"], store=self.store),
                "campaign_and_peer_ads": ads_bundle,
            }

        def tool_inspect_creative_media(
            ad_id: str,
            focus_question: str = "",
            timestamp_start_ms: int = -1,
            timestamp_end_ms: int = -1,
            crop_top_pct: float = -1.0,
        ) -> dict[str, Any]:
            """Inspect an ad's copy, CTA, and VLM multimodal visual/audio/text breakdown; pass optional focus_question, ms range, or crop_top_pct for live re-inspection."""
            ts_range = (
                (timestamp_start_ms, timestamp_end_ms)
                if timestamp_start_ms >= 0 and timestamp_end_ms > timestamp_start_ms
                else None
            )
            crop = crop_top_pct if 0 < crop_top_pct < 100 else None
            return self.media_analyzer.inspect_creative(
                ad_id,
                focus_question=focus_question or None,
                timestamp_range_ms=ts_range,
                crop_top_pct=crop,
            )

        def tool_compute_metrics_and_caps(
            proposed_allocations_json: str = "[]",
            test_arm_cost_usd: float = -1.0,
            test_num_arms: int = 2,
            test_one_time_fee_usd: float = 0.0,
            max_tolerable_failures_denominator: int = -1,
            reservation_price_usd: float = -1.0,
            historical_spend_usd: float = -1.0,
            historical_outcomes: int = -1,
            signed_contribution_per_outcome_usd: float = -1.0,
            incentive_cost_usd: float = -1.0,
        ) -> dict[str, Any]:
            """Compute exact allocation reconciliation, test budget feasibility, max tolerable failures, and reservation net_value projections."""
            try:
                allocs = json.loads(proposed_allocations_json) if proposed_allocations_json else []
            except json.JSONDecodeError:
                allocs = []
            inc_default = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0
            return compute_metrics_and_caps(
                budget_usd=float(req["budget_usd"]),
                objective=req["objective"],
                secondary_operator=req["secondary_operator"],
                secondary_limit_pct=float(req["secondary_limit_pct"]),
                proposed_allocations=allocs if allocs else None,
                test_arm_cost_usd=test_arm_cost_usd if test_arm_cost_usd >= 0 else None,
                test_num_arms=test_num_arms,
                test_one_time_fee_usd=test_one_time_fee_usd,
                max_tolerable_failures_denominator=(
                    max_tolerable_failures_denominator if max_tolerable_failures_denominator >= 0 else None
                ),
                reservation_price_usd=reservation_price_usd if reservation_price_usd >= 0 else None,
                historical_spend_usd=historical_spend_usd if historical_spend_usd > 0 else None,
                historical_outcomes=historical_outcomes if historical_outcomes >= 0 else None,
                signed_contribution_per_outcome_usd=(
                    signed_contribution_per_outcome_usd if signed_contribution_per_outcome_usd >= 0 else None
                ),
                incentive_cost_usd=incentive_cost_usd if incentive_cost_usd >= 0 else inc_default,
            )

        tool_funcs = [
            tool_get_case_evidence_bundle,
            tool_inspect_creative_media,
            tool_compute_metrics_and_caps,
        ]
        dispatch = {fn.__name__: fn for fn in tool_funcs}
        return tool_funcs, dispatch

    def run_case(
        self,
        case_id: str,
        *,
        max_tool_turns: int = 8,
        max_repairs: int = 2,
    ) -> AgentRunResult:
        """Execute full tool-calling + structured synthesis + verification/repair loop for one case."""
        t_start = time.perf_counter()
        req = self.store.get_request(case_id)
        trace_calls: list[dict[str, Any]] = []
        tool_funcs, dispatch = self._build_tools(req, trace_calls)

        user_prompt = (
            "Analyze this client marketing request and prepare the recommended campaign plan.\n\n"
            f"Request Metadata:\n{json.dumps(req, indent=2)}\n\n"
            "Step 1: Call `tool_get_case_evidence_bundle` for this case_id. "
            "Step 2: Only call `tool_inspect_creative_media` if `cached_creative_analysis` is null or you need a specific crop/timestamp zoom, and call `tool_compute_metrics_and_caps` in the same turn if arithmetic verification is needed. "
            "If no additional tool calls are needed after reviewing the bundle, reply briefly with `READY` (do not write a long prose summary before final JSON synthesis)."
        )

        contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]
        last_model = self.config.agent_models[0]

        for turn_idx in range(max_tool_turns):
            resp, last_model = self.client.generate(
                contents=contents,
                models=self.config.agent_models,
                role="agent_tool_turn",
                case_id=case_id,
                system_instruction=SYSTEM_INSTRUCTION,
                tools=tool_funcs,
            )

            cand_content = resp.candidates[0].content if resp.candidates else None
            if cand_content:
                contents.append(cand_content)

            fcalls = list(resp.function_calls or [])
            if not fcalls:
                break

            fn_response_parts: list[types.Part] = []
            called_names: list[str] = []
            for fc in fcalls:
                fname = fc.name
                called_names.append(fname)
                fargs = dict(fc.args or {})
                fn = dispatch.get(fname)
                if fn is None:
                    result_obj: Any = {"error": f"Unknown tool: {fname}"}
                else:
                    try:
                        result_obj = fn(**fargs)
                    except Exception as exc:
                        result_obj = {"error": str(exc)}

                trace_calls.append(
                    {
                        "turn": turn_idx,
                        "tool": fname,
                        "args": fargs,
                        "result_preview": json.dumps(result_obj, ensure_ascii=False)[:800],
                    }
                )
                fn_response_parts.append(
                    types.Part.from_function_response(
                        name=fname,
                        response={"result": result_obj},
                    )
                )
            contents.append(types.Content(role="user", parts=fn_response_parts))

            # After the bundle is loaded in an earlier turn, once arithmetic verification completes
            # without needing further creative inspection, proceed straight to JSON synthesis.
            bundle_loaded = any(
                tc.get("tool") == "tool_get_case_evidence_bundle" for tc in trace_calls
            )
            if (
                turn_idx >= 1
                and bundle_loaded
                and "tool_compute_metrics_and_caps" in called_names
                and "tool_inspect_creative_media" not in called_names
            ):
                break

        # Structured synthesis turn into strict AgentPlanSchema.
        synth_prompt = (
            "Now emit the final campaign plan strictly matching the required JSON schema. "
            "Double-check:\n"
            f"- case_id is {case_id!r}\n"
            "- sum(allocations_json.allocation_usd) + unallocated_budget_usd == budget_usd\n"
            "- Only fund eligible scopes within active caps and confirmed passing secondary limits\n"
            "- Use explicit null for pending/unavailable values and comparison_id on proposed tests\n"
            "- Include concrete source_ids in evidence_refs_json and concise rationale."
        )
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=synth_prompt)]))

        synth_resp, last_model = self.client.generate(
            contents=contents,
            models=self.config.synthesis_models,
            role="agent_synthesize",
            case_id=case_id,
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=AgentPlanSchema,
            thinking_budget=2048,
        )
        agent_plan = AgentPlanSchema.model_validate_json(synth_resp.text)
        plan = to_campaign_plan(agent_plan)
        verif = verify_plan(plan, req, store=self.store)

        repair_history: list[dict[str, Any]] = []
        for repair_idx in range(max_repairs):
            if verif.passed and not verif.warnings:
                break
            # Trigger repair on hard errors OR soft missing-test/missing-analyzed warnings.
            needs_repair = (not verif.passed) or bool(verif.warnings)
            if not needs_repair:
                break

            repair_msg = (
                "The verification audit flagged the following issues with your draft JSON plan:\n"
                f"Errors (MUST FIX): {json.dumps(verif.errors)}\n"
                f"Warnings (check carefully): {json.dumps(verif.warnings)}\n\n"
                f"Previous draft JSON:\n{json.dumps(plan.to_csv_row(), indent=2)}\n\n"
                "Fix every error and address applicable warnings strictly using the retrieved evidence "
                "at cutoff, then output the corrected JSON matching the schema."
            )
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=repair_msg)]))
            repair_models = (
                self.config.judge_models if repair_idx >= 1 else self.config.agent_models
            )
            rep_resp, last_model = self.client.generate(
                contents=contents,
                models=repair_models,
                role=f"agent_repair_{repair_idx + 1}",
                case_id=case_id,
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=AgentPlanSchema,
                thinking_budget=2048,
            )
            candidate_plan = to_campaign_plan(AgentPlanSchema.model_validate_json(rep_resp.text))
            candidate_verif = verify_plan(candidate_plan, req, store=self.store)
            repair_history.append(
                {
                    "attempt": repair_idx + 1,
                    "model": last_model,
                    "before": verif.to_dict(),
                    "after": candidate_verif.to_dict(),
                }
            )
            # Keep corrected plan if it improved or passed hard errors.
            if len(candidate_verif.errors) <= len(verif.errors):
                plan = candidate_plan
                verif = candidate_verif

        trace = {
            "case_id": case_id,
            "model_used": last_model,
            "duration_s": round(time.perf_counter() - t_start, 2),
            "tool_calls": trace_calls,
            "repairs": repair_history,
            "verification": verif.to_dict(),
        }
        return AgentRunResult(plan=plan, verification=verif, model_used=last_model, trace=trace)
