"""Read-only dataset access layer with strict as_of cutoff enforcement."""

from __future__ import annotations

import csv
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import (
    CAMPAIGN_BRIEFS_DIR,
    MARKETING_REQUESTS_CSV,
    SAMPLE_OUTPUT_CSV,
    SAMPLE_REQUESTS_CSV,
    SQLITE_FILES,
)


def _ro_connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


class DataStore:
    """Thread-safe read-only query interface across all hackathon CSVs, briefs, and SQLite DBs."""

    def __init__(self) -> None:
        self._briefs_by_campaign = self._load_campaign_briefs()
        self._sample_requests = self._load_csv(SAMPLE_REQUESTS_CSV)
        self._full_requests = self._load_csv(MARKETING_REQUESTS_CSV)
        self._sample_outputs = self._load_csv(SAMPLE_OUTPUT_CSV)

    @staticmethod
    def _load_csv(path: Path) -> dict[str, dict[str, str]]:
        with path.open("r", encoding="utf-8", newline="") as f:
            return {row["case_id"]: row for row in csv.DictReader(f)}

    @staticmethod
    def _load_campaign_briefs() -> dict[str, dict[str, Any]]:
        briefs: dict[str, dict[str, Any]] = {}
        for md_path in sorted(CAMPAIGN_BRIEFS_DIR.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            m_id = re.search(r"`(campaign_\d+)`", text)
            if not m_id:
                continue
            cid = m_id.group(1)
            title = ""
            for line in text.splitlines():
                if line.startswith("# "):
                    title = line[2:].strip()
                    break
            briefs[cid] = {
                "campaign_id": cid,
                "title": title,
                "filename": md_path.name,
                "content": text,
            }
        return briefs

    def list_requests(self, dataset: str = "sample") -> list[dict[str, str]]:
        if dataset == "sample":
            return list(self._sample_requests.values())
        if dataset == "full":
            return list(self._full_requests.values())
        raise ValueError(f"Unknown dataset '{dataset}'; expected 'sample' or 'full'.")

    def get_request(self, case_id: str) -> dict[str, str]:
        if case_id in self._full_requests:
            return self._full_requests[case_id]
        if case_id in self._sample_requests:
            return self._sample_requests[case_id]
        raise KeyError(f"Unknown case_id: {case_id}")

    def get_sample_output(self, case_id: str) -> dict[str, str] | None:
        return self._sample_outputs.get(case_id)

    def get_campaign_brief(self, campaign_id: str) -> dict[str, Any]:
        brief = self._briefs_by_campaign.get(campaign_id)
        if not brief:
            raise KeyError(f"No brief found for campaign_id: {campaign_id}")
        return dict(brief)

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        with _ro_connect(SQLITE_FILES["case_scopes"]) as conn:
            rows = conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        return _rows_to_dicts(rows)

    def get_scopes_by_ids(self, scope_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not scope_ids:
            return {}
        ph = ",".join("?" * len(scope_ids))
        with _ro_connect(SQLITE_FILES["case_scopes"]) as conn:
            rows = conn.execute(
                f"SELECT * FROM case_scopes WHERE scope_id IN ({ph})",
                scope_ids,
            ).fetchall()
        return {r["scope_id"]: dict(r) for r in rows}

    def get_campaign_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        with _ro_connect(SQLITE_FILES["ads"]) as conn:
            rows = conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id",
                (campaign_id,),
            ).fetchall()
        return _rows_to_dicts(rows)

    def get_ads_by_ids(self, ad_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not ad_ids:
            return {}
        ph = ",".join("?" * len(ad_ids))
        with _ro_connect(SQLITE_FILES["ads"]) as conn:
            rows = conn.execute(f"SELECT * FROM ads WHERE ad_id IN ({ph})", ad_ids).fetchall()
        return {r["ad_id"]: dict(r) for r in rows}

    def get_ad_limits(
        self, scope_ids: list[str], as_of: str
    ) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
        """Return (active_limits_by_scope_ad, upcoming_limits) respecting reported_on & effective_on."""
        if not scope_ids:
            return {}, []
        ph = ",".join("?" * len(scope_ids))
        with _ro_connect(SQLITE_FILES["ad_limits"]) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM ad_limits
                WHERE scope_id IN ({ph}) AND reported_on <= ?
                ORDER BY effective_on ASC, reported_on ASC, limit_id ASC
                """,
                [*scope_ids, as_of],
            ).fetchall()
        active: dict[tuple[str, str], dict[str, Any]] = {}
        upcoming: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            if d["effective_on"] <= as_of:
                # Latest effective_on (then reported_on, limit_id) wins for active cap.
                active[(d["scope_id"], d["ad_id"])] = d
            else:
                upcoming.append(d)
        return active, upcoming

    def get_deliveries_for_scopes(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not scope_ids:
            return []
        ph = ",".join("?" * len(scope_ids))
        with _ro_connect(SQLITE_FILES["delivery_report"]) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({ph}) AND delivery_date <= ?
                ORDER BY delivery_date ASC, delivery_id ASC
                """,
                [*scope_ids, as_of],
            ).fetchall()
        return _rows_to_dicts(rows)

    def get_deliveries_for_ads(self, ad_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not ad_ids:
            return []
        ph = ",".join("?" * len(ad_ids))
        with _ro_connect(SQLITE_FILES["delivery_report"]) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE ad_id IN ({ph}) AND delivery_date <= ?
                ORDER BY delivery_date ASC, delivery_id ASC
                """,
                [*ad_ids, as_of],
            ).fetchall()
        return _rows_to_dicts(rows)

    def get_deliveries_by_ids(self, delivery_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not delivery_ids:
            return {}
        ph = ",".join("?" * len(delivery_ids))
        with _ro_connect(SQLITE_FILES["delivery_report"]) as conn:
            rows = conn.execute(
                f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph})",
                delivery_ids,
            ).fetchall()
        return {r["delivery_id"]: dict(r) for r in rows}

    def get_latest_outcomes(
        self, delivery_ids: list[str], as_of: str
    ) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        """Return latest snapshot per (delivery_id, event) with reported_on <= as_of, plus excluded rows."""
        if not delivery_ids:
            return {}, []
        ph = ",".join("?" * len(delivery_ids))
        with _ro_connect(SQLITE_FILES["outcome_reports"]) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM outcome_reports
                WHERE delivery_id IN ({ph})
                ORDER BY delivery_id ASC, event ASC, reported_on ASC, report_id ASC
                """,
                delivery_ids,
            ).fetchall()
        latest_map: dict[tuple[str, str], dict[str, Any]] = {}
        excluded: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            if d["reported_on"] <= as_of:
                latest_map[(d["delivery_id"], d["event"])] = d
            else:
                excluded.append(d)

        by_delivery: dict[str, list[dict[str, Any]]] = {}
        for item in latest_map.values():
            by_delivery.setdefault(item["delivery_id"], []).append(item)
        return by_delivery, excluded

    def get_latest_secondary(
        self, delivery_ids: list[str], as_of: str
    ) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        """Return latest snapshot per (delivery_id, metric) with reported_on <= as_of, plus excluded rows."""
        if not delivery_ids:
            return {}, []
        ph = ",".join("?" * len(delivery_ids))
        with _ro_connect(SQLITE_FILES["secondary_reports"]) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM secondary_reports
                WHERE delivery_id IN ({ph})
                ORDER BY delivery_id ASC, metric ASC, reported_on ASC, report_id ASC
                """,
                delivery_ids,
            ).fetchall()
        latest_map: dict[tuple[str, str], dict[str, Any]] = {}
        excluded: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            if d["reported_on"] <= as_of:
                latest_map[(d["delivery_id"], d["metric"])] = d
            else:
                excluded.append(d)

        by_delivery: dict[str, list[dict[str, Any]]] = {}
        for item in latest_map.values():
            by_delivery.setdefault(item["delivery_id"], []).append(item)
        return by_delivery, excluded

    def get_ab_tests_for_deliveries(
        self, delivery_ids: list[str], as_of: str
    ) -> list[dict[str, Any]]:
        """Return all ab_tests rows for comparisons touching delivery_ids with reported_on <= as_of."""
        if not delivery_ids:
            return []
        ph = ",".join("?" * len(delivery_ids))
        with _ro_connect(SQLITE_FILES["ab_tests"]) as conn:
            cids = [
                r["comparison_id"]
                for r in conn.execute(
                    f"""
                    SELECT DISTINCT comparison_id FROM ab_tests
                    WHERE delivery_id IN ({ph}) AND reported_on <= ?
                    """,
                    [*delivery_ids, as_of],
                ).fetchall()
            ]
            if not cids:
                return []
            ph2 = ",".join("?" * len(cids))
            rows = conn.execute(
                f"""
                SELECT * FROM ab_tests
                WHERE comparison_id IN ({ph2}) AND reported_on <= ?
                ORDER BY comparison_id ASC, arm_id ASC, delivery_id ASC
                """,
                [*cids, as_of],
            ).fetchall()
        return _rows_to_dicts(rows)

    def get_video_segments(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        ph = ",".join("?" * len(delivery_ids))
        with _ro_connect(SQLITE_FILES["video_segment_metrics"]) as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({ph}) AND reported_on <= ?
                ORDER BY delivery_id ASC, segment_start_ms ASC, segment_report_id ASC
                """,
                [*delivery_ids, as_of],
            ).fetchall()
        return _rows_to_dicts(rows)


@lru_cache(maxsize=1)
def get_default_store() -> DataStore:
    return DataStore()
