"""Level 5 unit tests for batch judge, CSV validation, submission packaging, and model compatibility."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import evaluator
import package_submission
from config import CACHE_DIR, CODE_DIR, AppConfig
from data_store import DataStore
from evaluator import BatchJudgeVerdictSchema, JudgeVerdictSchema, evaluate_dataset
from llm_client import GeminiClient, UsageLedger
from package_submission import (
    build_chat_transcript_zip,
    build_code_zip,
    redact_secrets,
    scan_tree_for_secrets,
    validate_output_csv,
)
from schemas import CSV_COLUMNS, CampaignPlan


def _sample_row_to_plan_dict(row: dict[str, str]) -> dict[str, Any]:
    return {
        "case_id": row["case_id"],
        "allocations_json": json.loads(row["allocations_json"]),
        "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
        "decision_metrics_json": json.loads(row["decision_metrics_json"]),
        "creative_recommendations_json": json.loads(row["creative_recommendations_json"]),
        "comparisons_json": json.loads(row["comparisons_json"]),
        "evidence_refs_json": json.loads(row["evidence_refs_json"]),
        "rationale": row["rationale"],
    }


def _fake_token(prefix: str, fill: str, length: int = 24) -> str:
    """Build synthetic secret strings at runtime so static source scans stay clean."""
    return prefix + (fill * length)


def test_llm_client_thinking_budget_support_and_config() -> None:
    assert GeminiClient._supports_thinking_budget("gemini-4-hydrogen") is True
    assert GeminiClient._supports_thinking_budget("gemini-3.6-flash") is True
    assert GeminiClient._supports_thinking_budget("gemini-2.5-flash") is True
    assert GeminiClient._supports_thinking_budget("gemini-3.5-flash-lite") is False
    assert GeminiClient._supports_thinking_budget("gemini-3.1-flash-lite") is False
    assert GeminiClient._supports_thinking_budget("gemma-4-26b-a4b-it") is False

    dummy_client = GeminiClient.__new__(GeminiClient)
    dummy_client.config = AppConfig(gemini_api_key="dummy-test-key")

    def _dummy_tool(x: str) -> str:
        return x

    cfg_gemini = dummy_client._build_gen_config(
        model_name="gemini-2.5-flash",
        temp=0.0,
        system_instruction="sys",
        tools=[_dummy_tool],
        response_mime_type=None,
        response_schema=None,
        thinking_budget=2048,
    )
    assert cfg_gemini.thinking_config is not None
    assert cfg_gemini.thinking_config.thinking_budget == 2048
    assert cfg_gemini.automatic_function_calling is not None
    assert cfg_gemini.automatic_function_calling.disable is True

    for model_no_think in ("gemini-3.5-flash-lite", "gemma-4-26b-a4b-it"):
        cfg_no_think = dummy_client._build_gen_config(
            model_name=model_no_think,
            temp=0.0,
            system_instruction="sys",
            tools=None,
            response_mime_type="application/json",
            response_schema=BatchJudgeVerdictSchema,
            thinking_budget=2048,
        )
        assert cfg_no_think.thinking_config is None
        assert cfg_no_think.automatic_function_calling is None
        assert cfg_no_think.response_schema is BatchJudgeVerdictSchema


class _FakeBatchJudgeClient:
    """Mock GeminiClient supporting BatchJudgeVerdictSchema and single-case backfill."""

    def __init__(self, *, omit_case_in_batch: str | None = None) -> None:
        self.ledger = UsageLedger()
        self.calls: list[dict[str, Any]] = []
        self.omit_case_in_batch = omit_case_in_batch

    def generate(
        self,
        *,
        contents: Any,
        models: Any = None,
        role: str = "evaluator_judge",
        case_id: str | None = None,
        system_instruction: str | None = None,
        tools: Any = None,
        response_mime_type: str | None = None,
        response_schema: Any = None,
        temperature: float | None = None,
        thinking_budget: int | None = None,
    ) -> tuple[SimpleNamespace, str]:
        self.calls.append({"role": role, "case_id": case_id, "schema": response_schema})
        self.ledger.record(
            role=role,
            model="gemma-4-26b-a4b-it",
            case_id=case_id,
            input_tokens=400,
            output_tokens=120,
            thinking_tokens=0,
            total_tokens=520,
            latency_s=0.01,
        )
        if response_schema is BatchJudgeVerdictSchema:
            cids = [c for c in (case_id or "").split(",") if c and c != self.omit_case_in_batch]
            payload = {
                "verdicts": [
                    {
                        "case_id": cid,
                        "evidence_verdict": "PASS",
                        "evidence_reason": "Retrieved evidence obeys as_of cutoff.",
                        "reasoning_verdict": "PASS",
                        "reasoning_reason": "Metrics and comparisons match ground truth.",
                        "decision_verdict": "PASS",
                        "decision_reason": "Allocation stays within caps and maximizes objective.",
                        "overall_verdict": "PASS",
                        "judge_notes": "Batch verified.",
                    }
                    for cid in cids
                ]
            }
            return SimpleNamespace(text=json.dumps(payload)), "gemma-4-26b-a4b-it"

        assert response_schema is JudgeVerdictSchema
        single = {
            "evidence_verdict": "PASS",
            "evidence_reason": "Single audit PASS.",
            "reasoning_verdict": "PASS",
            "reasoning_reason": "Single audit PASS.",
            "decision_verdict": "PASS",
            "decision_reason": "Single audit PASS.",
            "overall_verdict": "PASS",
            "judge_notes": "Single/backfill verified.",
        }
        return SimpleNamespace(text=json.dumps(single)), "gemma-4-26b-a4b-it"


def test_batch_judge_and_evaluate_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = DataStore()
    reqs = ds.list_requests("sample")[:3]
    case_ids = [r["case_id"] for r in reqs]

    traces_root = tmp_path / "traces"
    sample_trace_dir = traces_root / "sample"
    sample_trace_dir.mkdir(parents=True, exist_ok=True)
    for cid in case_ids:
        row = ds.get_sample_output(cid)
        assert row is not None
        trace_payload = {
            "case_id": cid,
            "model_used": "gemini-2.5-flash",
            "plan": _sample_row_to_plan_dict(row),
            "trace": {
                "tool_calls": [
                    {"tool": "tool_get_case_evidence_bundle", "args": {"target_case_id": cid}},
                ],
                "repairs": [],
            },
        }
        (sample_trace_dir / f"{cid}.json").write_text(
            json.dumps(trace_payload, indent=2), encoding="utf-8"
        )

    monkeypatch.setattr(evaluator, "TRACES_DIR", traces_root)

    # 3 cases with judge_batch_size=2 -> chunk(2) batch call + chunk(1) single call,
    # plus backfill when batch intentionally omits case_ids[1].
    fake_client = _FakeBatchJudgeClient(omit_case_in_batch=case_ids[1])
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    results = evaluate_dataset(
        dataset="sample",
        case_ids=case_ids,
        use_judge=True,
        judge_batch_size=2,
        workers=1,
        resume=False,
        eval_out_path=eval_md,
        usage_out_path=usage_md,
        store=ds,
        client=fake_client,  # type: ignore[arg-type]
    )

    assert len(results) == 3
    assert all(r["overall_verdict"] == "PASS" for r in results)
    assert all((sample_trace_dir / f"eval_{cid}.json").exists() for cid in case_ids)
    # Expected 3 LLM calls: 1 batch(2), 1 backfill single for omitted case_ids[1], 1 single for chunk(1)
    assert len(fake_client.calls) == 3
    assert fake_client.calls[0]["role"] == "evaluator_judge_batch"
    assert any(c["role"] == "evaluator_judge" and c["case_id"] == case_ids[1] for c in fake_client.calls)
    assert eval_md.exists() and "PASS=3, WARN=0, FAIL=0" in eval_md.read_text(encoding="utf-8")
    assert usage_md.exists() and "gemma-4-26b-a4b-it" in usage_md.read_text(encoding="utf-8")


def _write_clean_sample_csv(dest: Path, ds: DataStore) -> list[dict[str, str]]:
    rows = []
    for req in ds.list_requests("sample"):
        row = ds.get_sample_output(req["case_id"])
        assert row is not None
        rows.append({col: row[col] for col in CSV_COLUMNS})
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    dest.write_text(buf.getvalue(), encoding="utf-8", newline="\n")
    return rows


def test_validate_output_csv_sample_and_failures(tmp_path: Path) -> None:
    ds = DataStore()

    cached_sample = CACHE_DIR / "sample_predictions.csv"
    if cached_sample.exists():
        res_cached = validate_output_csv(cached_sample, dataset="sample", store=ds)
        assert res_cached["valid"] is True, res_cached["errors"]
        assert res_cached["rows"] == 37
        assert res_cached["verification_failures"] == 0

    good_csv = tmp_path / "good_sample.csv"
    rows = _write_clean_sample_csv(good_csv, ds)
    res_good = validate_output_csv(good_csv, dataset="sample", store=ds)
    assert res_good["valid"] is True, res_good["errors"]
    assert res_good["rows"] == 37
    assert res_good["expected_rows"] == 37

    # Missing file
    assert validate_output_csv(tmp_path / "nope.csv", dataset="sample", store=ds)["valid"] is False

    # BOM check
    bom_csv = tmp_path / "bom.csv"
    bom_csv.write_bytes(b"\xef\xbb\xbf" + good_csv.read_bytes())
    res_bom = validate_output_csv(bom_csv, dataset="sample", store=ds)
    assert res_bom["valid"] is False
    assert any("BOM" in e for e in res_bom["errors"])

    # CRLF check
    crlf_csv = tmp_path / "crlf.csv"
    crlf_csv.write_bytes(good_csv.read_bytes().replace(b"\n", b"\r\n"))
    res_crlf = validate_output_csv(crlf_csv, dataset="sample", store=ds)
    assert res_crlf["valid"] is False
    assert any("CRLF" in e for e in res_crlf["errors"])

    # Header mismatch
    bad_hdr = tmp_path / "bad_header.csv"
    bad_hdr.write_text("wrong_col\nfoo\n", encoding="utf-8", newline="\n")
    assert validate_output_csv(bad_hdr, dataset="sample", store=ds)["valid"] is False

    # Missing row & verification failure
    bad_rows_csv = tmp_path / "bad_rows.csv"
    mutated = [dict(r) for r in rows[:-1]]  # drops last case_id
    mutated[0]["unallocated_budget_usd"] = "999999.0"  # breaks budget conservation
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(mutated)
    bad_rows_csv.write_text(buf.getvalue(), encoding="utf-8", newline="\n")
    res_mut = validate_output_csv(bad_rows_csv, dataset="sample", store=ds)
    assert res_mut["valid"] is False
    assert res_mut["missing_count"] == 1
    assert res_mut["verification_failures"] >= 1


def test_secret_redaction_and_code_zip_packaging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s1 = _fake_token("AQ.", "Ab12_")
    s2 = _fake_token("AIza", "Xy90_")
    s3 = _fake_token("sk-or-v1-", "z8w7")
    s4 = "GEMINI_API_KEY=" + _fake_token("", "k9m8", length=16)

    mixed = f"key1={s1}\nkey2={s2}\nkey3={s3}\n{s4}\n"
    redacted, count = redact_secrets(mixed)
    assert count == 4
    for secret in (s1, s2, s3, s4):
        assert secret not in redacted
    assert "[REDACTED_SECRET]" in redacted

    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    (scan_dir / "clean.py").write_text("x = 1\n", encoding="utf-8")
    (scan_dir / "leak.txt").write_text(f"token={s1}\n", encoding="utf-8")
    (scan_dir / "ignored.png").write_bytes(s1.encode("utf-8"))
    hits = scan_tree_for_secrets(scan_dir)
    assert hits == ["leak.txt"]

    # Package real code/ directory into tmp_path/code.zip (verifies zero secrets & clean exclusions)
    dest_zip = tmp_path / "code.zip"
    info = build_code_zip(dest_zip=dest_zip, dataset="full", require_reports=False)
    assert dest_zip.exists()
    assert info["size_bytes"] > 0

    with zipfile.ZipFile(dest_zip, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        for expected in (
            "README.md",
            "main.py",
            "requirements.txt",
            "package_submission.py",
            "evaluation/evaluation.md",
            "evaluation/usage_report.md",
            "tests/test_level5.py",
        ):
            assert expected in names
        assert not any(
            part in n for n in names for part in ("__pycache__", ".cache/", ".pytest_cache", ".env")
        )
        assert not any(n.endswith(".pyc") for n in names)

    # require_reports=True must reject missing/empty reports
    empty_eval = tmp_path / "empty_eval"
    empty_eval.mkdir()
    monkeypatch.setattr(package_submission, "EVALUATION_DIR", empty_eval)
    with pytest.raises(FileNotFoundError):
        build_code_zip(dest_zip=tmp_path / "should_fail.zip", dataset="full", require_reports=True)


def test_build_chat_transcript_zip_with_redaction(tmp_path: Path) -> None:
    fake_log = tmp_path / "log.txt"
    fake_log.write_text(
        "# SESSION START: 2026-12-12T10:00:00+05:30 tool=Antigravity model=Gemini 4\nUser Prompt:\nhi\n",
        encoding="utf-8",
        newline="\n",
    )

    conv_dir = tmp_path / "brain" / "conv-test-123"
    t_dir = conv_dir / ".system_generated" / "logs"
    t_dir.mkdir(parents=True)
    secret_val = _fake_token("AQ.", "Q7mP9")
    (t_dir / "transcript.jsonl").write_text(
        json.dumps({"role": "user", "text": f"my key is {secret_val}"}) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    agent_trace_zip = tmp_path / "agent-trace.zip"
    chat_zip = tmp_path / "chat_transcript.zip"
    res = build_chat_transcript_zip(
        log_path=fake_log,
        agent_trace_zip=agent_trace_zip,
        chat_zip=chat_zip,
        conversation_dirs=[conv_dir],
    )
    assert res["conversations_included"] == 1
    assert res["staged_trace_files"] == 1
    assert res["redactions_applied"] >= 1

    with zipfile.ZipFile(chat_zip, "r") as outer:
        assert sorted(outer.namelist()) == ["agent-trace.zip", "log.txt"]
        nested_bytes = outer.read("agent-trace.zip")

    with zipfile.ZipFile(io.BytesIO(nested_bytes), "r") as inner:
        inner_names = inner.namelist()
        expected_member = "agent-trace/antigravity/conv-test-123/.system_generated/logs/transcript.jsonl"
        assert expected_member in inner_names
        archived_text = inner.read(expected_member).decode("utf-8")
        assert secret_val not in archived_text
        assert "[REDACTED_SECRET]" in archived_text

    # Unredacted secret in log.txt must be refused
    leaky_log = tmp_path / "leaky_log.txt"
    leaky_log.write_text(f"SESSION START\nleaked={secret_val}\n", encoding="utf-8", newline="\n")
    with pytest.raises(RuntimeError):
        build_chat_transcript_zip(
            log_path=leaky_log,
            agent_trace_zip=tmp_path / "a2.zip",
            chat_zip=tmp_path / "c2.zip",
            conversation_dirs=[conv_dir],
        )


def test_code_readme_present_and_complete() -> None:
    readme = CODE_DIR / "README.md"
    assert readme.exists()
    txt = readme.read_text(encoding="utf-8")
    for token in (
        "python code/main.py",
        "output.csv",
        "package_submission.py",
        "evaluator.py",
        "media_analyzer.py",
        "A/B",
        "Nondeterminism",
    ):
        assert token in txt, f"Missing {token!r} in code/README.md"
