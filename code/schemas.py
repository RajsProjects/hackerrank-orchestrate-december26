"""Pydantic v2 output schemas and strict CSV writer matching dataset/output_json.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


def _compact_json(items: list[dict[str, Any]]) -> str:
    return json.dumps(items, separators=(",", ":"), ensure_ascii=False)


def _clean_number(value: float | int) -> float | int:
    rounded = round(float(value), 4)
    if rounded.is_integer():
        return int(rounded)
    return round(float(value), 2)


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float | int = Field(ge=0)

    def to_output_dict(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
            "allocation_usd": _clean_number(self.allocation_usd),
        }


class PrimaryMetric(BaseModel):
    name: str
    value: float | int | None = None
    unit: str
    status: MetricStatus

    def to_output_dict(self) -> dict[str, Any]:
        val = _clean_number(self.value) if self.value is not None else None
        return {
            "name": self.name,
            "value": val,
            "unit": self.unit,
            "status": self.status,
        }


class SecondaryMetric(BaseModel):
    name: str
    value: float | int | None = None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float | int
    meets_limit: bool | None = None
    numerator: int | None = None
    denominator: int | None = None

    def to_output_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "value": _clean_number(self.value) if self.value is not None else None,
            "unit": self.unit,
            "status": self.status,
            "operator": self.operator,
            "limit": _clean_number(self.limit),
            "meets_limit": self.meets_limit,
        }
        if self.numerator is not None:
            out["numerator"] = self.numerator
        if self.denominator is not None:
            out["denominator"] = self.denominator
        return out


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    primary: PrimaryMetric
    secondary: SecondaryMetric
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None

    def to_output_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
        }
        if self.spend_usd is not None:
            out["spend_usd"] = _clean_number(self.spend_usd)
        if self.qualifying_outcomes is not None:
            out["qualifying_outcomes"] = self.qualifying_outcomes
        out["primary"] = self.primary.to_output_dict()
        out["secondary"] = self.secondary.to_output_dict()
        return out


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None

    def to_output_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        if self.reference is not None:
            out["reference"] = self.reference
        if self.reason is not None:
            out["reason"] = self.reason
        if self.source_id is not None:
            out["source_id"] = self.source_id
        return out


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    def to_output_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": self.arms,
            "varied": self.varied,
            "held_fixed": self.held_fixed,
        }
        if self.finding is not None:
            out["finding"] = self.finding
        if self.estimated_cost_usd is not None:
            out["estimated_cost_usd"] = _clean_number(self.estimated_cost_usd)
        if self.available_for_test_usd is not None:
            out["available_for_test_usd"] = _clean_number(self.available_for_test_usd)
        if self.fits_budget is not None:
            out["fits_budget"] = self.fits_budget
        if self.fits_deadline is not None:
            out["fits_deadline"] = self.fits_deadline
        if self.decision_rule is not None:
            out["decision_rule"] = self.decision_rule
        if self.model_extra:
            for k, v in self.model_extra.items():
                if v is not None:
                    out[k] = v
        return out


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str

    def to_output_dict(self) -> dict[str, Any]:
        return {"source_id": self.source_id, "detail": self.detail}


class CampaignPlan(BaseModel):
    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float | int = Field(ge=0)
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self) -> dict[str, str]:
        clean_unalloc = _clean_number(self.unallocated_budget_usd)
        clean_rationale = " ".join(self.rationale.splitlines()).strip()
        return {
            "case_id": self.case_id,
            "allocations_json": _compact_json([a.to_output_dict() for a in self.allocations_json]),
            "unallocated_budget_usd": str(clean_unalloc),
            "decision_metrics_json": _compact_json([d.to_output_dict() for d in self.decision_metrics_json]),
            "creative_recommendations_json": _compact_json(
                [c.to_output_dict() for c in self.creative_recommendations_json]
            ),
            "comparisons_json": _compact_json([c.to_output_dict() for c in self.comparisons_json]),
            "evidence_refs_json": _compact_json([e.to_output_dict() for e in self.evidence_refs_json]),
            "rationale": clean_rationale,
        }


def write_output_csv(plans: list[CampaignPlan], dest_path: Path) -> None:
    """Write campaign plans to UTF-8 CSV with LF line endings and exact submission headers."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for plan in plans:
            writer.writerow(plan.to_csv_row())
