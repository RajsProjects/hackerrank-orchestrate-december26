"""Validate output.csv and package code.zip + chat_transcript.zip per SUBMISSION.md."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from config import (
    AGENT_TRACE_ZIP_PATH,
    CHAT_TRANSCRIPT_ZIP_PATH,
    CODE_DIR,
    CODE_ZIP_PATH,
    DEFAULT_OUTPUT_CSV,
    EVALUATION_DIR,
    LOG_TXT_PATH,
    REPO_ROOT,
    TRACES_DIR,
)
from data_store import DataStore, get_default_store
from schemas import CSV_COLUMNS, CampaignPlan
from verifier import verify_plan

SECRET_PATTERNS = [
    re.compile(r"AQ\.[A-Za-z0-9_-]{20,}"),
    re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"GEMINI_API_KEY\s*=\s*['\"]?[A-Za-z0-9._-]{12,}"),
]

EXCLUDE_DIR_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "node_modules",
    ".cache",
    ".git",
}


def redact_secrets(text: str) -> tuple[str, int]:
    """Replace sensitive token/key patterns with [REDACTED_SECRET]."""
    count = 0
    out = text
    for pat in SECRET_PATTERNS:
        out, n = pat.subn("[REDACTED_SECRET]", out)
        count += n
    return out, count


def scan_tree_for_secrets(root: Path) -> list[str]:
    """Return relative file paths that match any known API key/token pattern."""
    hits: list[str] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".mp4", ".sqlite", ".zip", ".pyc"}:
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if any(pat.search(content) for pat in SECRET_PATTERNS):
            hits.append(str(p.relative_to(root)))
    return hits


def validate_output_csv(
    csv_path: Path,
    *,
    dataset: str = "full",
    store: DataStore | None = None,
) -> dict[str, Any]:
    """Validate CSV headers, encoding, LF endings, JSON structure, coverage, and verify_plan."""
    ds = store or get_default_store()
    if not csv_path.exists():
        return {"valid": False, "errors": [f"Missing CSV file: {csv_path}"]}

    raw = csv_path.read_bytes()
    errors: list[str] = []
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("CSV has UTF-8 BOM; expected UTF-8 without BOM.")
    if b"\r\n" in raw:
        errors.append("CSV uses CRLF line endings; expected LF only.")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CSV_COLUMNS:
            errors.append(f"Header mismatch: got {reader.fieldnames}, expected {CSV_COLUMNS}")
            return {"valid": False, "errors": errors}
        rows = list(reader)

    expected_reqs = {r["case_id"]: r for r in ds.list_requests(dataset)}
    seen_ids: list[str] = []
    verif_failures: list[dict[str, Any]] = []

    for row in rows:
        cid = row.get("case_id", "")
        seen_ids.append(cid)
        if cid not in expected_reqs:
            errors.append(f"Unexpected case_id in CSV: {cid!r}")
            continue
        try:
            plan = CampaignPlan(
                case_id=cid,
                allocations_json=json.loads(row["allocations_json"]),
                unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                decision_metrics_json=json.loads(row["decision_metrics_json"]),
                creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
                comparisons_json=json.loads(row["comparisons_json"]),
                evidence_refs_json=json.loads(row["evidence_refs_json"]),
                rationale=row["rationale"],
            )
            res = verify_plan(plan, expected_reqs[cid], store=ds)
            if not res.passed:
                verif_failures.append({"case_id": cid, "errors": res.errors})
        except Exception as exc:
            verif_failures.append({"case_id": cid, "errors": [f"Parse/schema error: {exc}"]})

    missing = sorted(set(expected_reqs.keys()) - set(seen_ids))
    dups = sorted({x for x in seen_ids if seen_ids.count(x) > 1})
    if missing:
        errors.append(f"Missing {len(missing)} case_ids (sample: {missing[:5]})")
    if dups:
        errors.append(f"Duplicate case_ids: {dups[:5]}")
    if verif_failures:
        errors.append(
            f"{len(verif_failures)} rows failed verify_plan (first: {verif_failures[0]})"
        )

    return {
        "valid": len(errors) == 0,
        "rows": len(rows),
        "expected_rows": len(expected_reqs),
        "missing_count": len(missing),
        "verification_failures": len(verif_failures),
        "errors": errors,
    }


def build_code_zip(
    *,
    dest_zip: Path = CODE_ZIP_PATH,
    dataset: str = "full",
    require_reports: bool = True,
) -> dict[str, Any]:
    """Stage clean code/ contents and package code.zip with zero caches or secrets."""
    eval_md = EVALUATION_DIR / "evaluation.md"
    usage_md = EVALUATION_DIR / "usage_report.md"
    if require_reports:
        for p in (eval_md, usage_md):
            if not p.exists() or p.stat().st_size == 0:
                raise FileNotFoundError(f"Required evaluation report missing or empty: {p}")

    with tempfile.TemporaryDirectory() as tmpdir:
        stage = Path(tmpdir) / "stage"
        stage.mkdir(parents=True, exist_ok=True)

        # Copy runnable code files, README, requirements, tests, and evaluation reports.
        for item in CODE_DIR.rglob("*"):
            rel = item.relative_to(CODE_DIR)
            if any(part in EXCLUDE_DIR_NAMES for part in rel.parts):
                continue
            # Exclude sample traces & raw eval caches when packaging full submission; keep full case traces.
            if rel.parts[0] == "traces":
                if len(rel.parts) < 3 or rel.parts[1] != dataset:
                    continue
                if item.name.startswith("eval_") or item.name.endswith(".tmp"):
                    continue
            if item.is_dir():
                (stage / rel).mkdir(parents=True, exist_ok=True)
            else:
                if item.suffix.lower() in {".pyc", ".pyo", ".zip"}:
                    continue
                if item.name.startswith(".env"):
                    continue
                target = stage / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)

        secret_hits = scan_tree_for_secrets(stage)
        if secret_hits:
            raise RuntimeError(f"Refusing to package code.zip; secret patterns found in: {secret_hits}")

        if dest_zip.exists():
            dest_zip.unlink()
        with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(stage.rglob("*")):
                if f.is_file():
                    zf.write(f, arcname=f.relative_to(stage).as_posix())

        # Verify archive integrity and required entries.
        with zipfile.ZipFile(dest_zip, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupt entry in {dest_zip}: {bad}")
            names = set(zf.namelist())
        for req_member in ("README.md", "main.py", "requirements.txt", "evaluation/evaluation.md", "evaluation/usage_report.md"):
            if req_member not in names:
                raise RuntimeError(f"Expected {req_member} inside {dest_zip}")

    return {
        "code_zip": str(dest_zip),
        "members_count": len(names),
        "size_bytes": dest_zip.stat().st_size,
    }


def _find_relevant_antigravity_conversations(repo_marker: str = "hackerRankOrchrestration") -> list[Path]:
    brain_root = Path.home() / ".gemini" / "antigravity" / "brain"
    if not brain_root.exists():
        return []
    matched: list[Path] = []
    for conv_dir in sorted(brain_root.iterdir()):
        if not conv_dir.is_dir():
            continue
        t_path = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
        if not t_path.exists():
            continue
        txt = t_path.read_text(encoding="utf-8", errors="ignore")
        if repo_marker.lower() in txt.lower() or "hackerrank-orchestrate-december26" in txt.lower():
            matched.append(conv_dir)
    return matched


def build_chat_transcript_zip(
    *,
    log_path: Path = LOG_TXT_PATH,
    agent_trace_zip: Path = AGENT_TRACE_ZIP_PATH,
    chat_zip: Path = CHAT_TRANSCRIPT_ZIP_PATH,
    conversation_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Stage redacted Antigravity session traces into agent-trace.zip and package chat_transcript.zip."""
    if not log_path.exists():
        raise FileNotFoundError(f"Missing {log_path}")
    log_text = log_path.read_text(encoding="utf-8")
    if "SESSION START" not in log_text:
        raise ValueError("log.txt is missing SESSION START header.")
    clean_log, log_redactions = redact_secrets(log_text)
    if log_redactions > 0:
        raise RuntimeError("Secret pattern detected inside log.txt; redact before packaging.")

    convs = conversation_dirs if conversation_dirs is not None else _find_relevant_antigravity_conversations()
    total_redactions = 0
    staged_files = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        stage = Path(tmpdir) / "agent-trace"
        ag_root = stage / "antigravity"
        ag_root.mkdir(parents=True, exist_ok=True)

        for conv_dir in convs:
            t_src = conv_dir / ".system_generated" / "logs" / "transcript.jsonl"
            if not t_src.exists():
                continue
            conv_dest = ag_root / conv_dir.name / ".system_generated" / "logs"
            conv_dest.mkdir(parents=True, exist_ok=True)
            redacted, n = redact_secrets(t_src.read_text(encoding="utf-8", errors="replace"))
            total_redactions += n
            (conv_dest / "transcript.jsonl").write_text(redacted, encoding="utf-8", newline="\n")
            staged_files += 1

        if agent_trace_zip.exists():
            agent_trace_zip.unlink()
        with zipfile.ZipFile(agent_trace_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(stage.rglob("*")):
                if f.is_file():
                    zf.write(f, arcname=f"agent-trace/{f.relative_to(stage).as_posix()}")

        if chat_zip.exists():
            chat_zip.unlink()
        with zipfile.ZipFile(chat_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(log_path, arcname="log.txt")
            zf.write(agent_trace_zip, arcname="agent-trace.zip")

        with zipfile.ZipFile(chat_zip, "r") as zf:
            if zf.testzip() is not None:
                raise RuntimeError(f"Corrupt entry in {chat_zip}")
            root_names = sorted(zf.namelist())
            if root_names != ["agent-trace.zip", "log.txt"]:
                raise RuntimeError(f"Unexpected chat_transcript.zip members: {root_names}")

    return {
        "agent_trace_zip": str(agent_trace_zip),
        "chat_transcript_zip": str(chat_zip),
        "conversations_included": len(convs),
        "staged_trace_files": staged_files,
        "redactions_applied": total_redactions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and package orchestrate submission artifacts.")
    parser.add_argument("--dataset", choices=("sample", "full"), default="full")
    parser.add_argument("--csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--all", action="store_true", help="Validate output.csv and build code.zip + chat_transcript.zip.")
    args = parser.parse_args()

    out: dict[str, Any] = {"csv_validation": validate_output_csv(args.csv, dataset=args.dataset)}
    if args.all and not args.validate_only:
        out["code_zip"] = build_code_zip(dataset=args.dataset)
        out["chat_transcript_zip"] = build_chat_transcript_zip()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
