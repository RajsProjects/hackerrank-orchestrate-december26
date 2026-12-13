"""CLI entrypoint to run the Marketing Budget Agent on sample (37) or full (500) requests."""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm import tqdm

from agent import AgentRunResult, MarketingAgent
from config import CACHE_DIR, DEFAULT_OUTPUT_CSV, EVALUATION_DIR, TRACES_DIR, AppConfig
from data_store import DataStore, get_default_store
from evaluator import evaluate_dataset, write_usage_report
from llm_client import GeminiClient, UsageLedger
from media_analyzer import MediaAnalyzer
from schemas import CampaignPlan, write_output_csv
from verifier import verify_plan


def _save_case_trace(trace_file: Path, result: AgentRunResult, case_events: list[dict[str, Any]]) -> None:
    trace_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": result.plan.case_id,
        "model_used": result.model_used,
        "plan": result.plan.model_dump(),
        "verification": result.verification.to_dict(),
        "trace": result.trace,
        "usage_events": case_events,
    }
    tmp = trace_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(trace_file)


def run_batch(
    *,
    dataset: str = "full",
    output_path: Path | None = None,
    workers: int = 4,
    limit: int | None = None,
    case_ids: list[str] | None = None,
    resume: bool = True,
    run_eval: bool = False,
    use_judge: bool = True,
    judge_batch_size: int | None = None,
) -> dict[str, Any]:
    """Execute the agent across the requested dataset with checkpointing and CSV output."""
    cfg = AppConfig()
    store = get_default_store()
    ledger = UsageLedger()
    client = GeminiClient(config=cfg, ledger=ledger)
    media_analyzer = MediaAnalyzer(config=cfg, client=client, store=store)

    reqs = store.list_requests(dataset)
    if case_ids:
        wanted = set(case_ids)
        reqs = [r for r in reqs if r["case_id"] in wanted]
    if limit is not None:
        reqs = reqs[:limit]

    trace_dir = TRACES_DIR / dataset
    trace_dir.mkdir(parents=True, exist_ok=True)
    dest_csv = output_path or (
        DEFAULT_OUTPUT_CSV if dataset == "full" else CACHE_DIR / "sample_predictions.csv"
    )

    agent = MarketingAgent(
        config=cfg,
        client=client,
        store=store,
        media_analyzer=media_analyzer,
    )

    plans_by_id: dict[str, CampaignPlan] = {}
    resumed_usage_events: list[dict[str, Any]] = []
    ledger_lock = threading.Lock()
    failures: list[dict[str, str]] = []

    pending_reqs: list[dict[str, str]] = []
    for req in reqs:
        cid = req["case_id"]
        trace_file = trace_dir / f"{cid}.json"
        if resume and trace_file.exists():
            try:
                saved = json.loads(trace_file.read_text(encoding="utf-8"))
                plan = CampaignPlan.model_validate(saved["plan"])
                if verify_plan(plan, req, store=store).passed:
                    plans_by_id[cid] = plan
                    resumed_usage_events.extend(saved.get("usage_events", []))
                    continue
            except Exception:
                pass
        pending_reqs.append(req)

    def _run_one(req: dict[str, str]) -> AgentRunResult:
        cid = req["case_id"]
        res = agent.run_case(cid)
        with ledger_lock:
            case_events = [
                e for e in ledger.dump_events() if e.get("case_id") == cid
            ]
        _save_case_trace(trace_dir / f"{cid}.json", res, case_events)
        return res

    if pending_reqs:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(_run_one, req): req["case_id"] for req in pending_reqs}
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Running {dataset}"):
                cid = futs[fut]
                try:
                    res = fut.result()
                    plans_by_id[cid] = res.plan
                except Exception as exc:
                    failures.append({"case_id": cid, "error": str(exc)})

    ordered_plans = [plans_by_id[r["case_id"]] for r in reqs if r["case_id"] in plans_by_id]
    write_output_csv(ordered_plans, dest_csv)

    all_usage_events = resumed_usage_events + ledger.dump_events()
    ledger_path = trace_dir / "usage_ledger.json"
    ledger_path.write_text(json.dumps(all_usage_events, indent=2), encoding="utf-8")

    eval_out = (
        EVALUATION_DIR / "evaluation.md"
        if dataset == "full"
        else CACHE_DIR / "sample_evaluation.md"
    )
    usage_out = (
        EVALUATION_DIR / "usage_report.md"
        if dataset == "full"
        else CACHE_DIR / "sample_usage_report.md"
    )

    if run_eval:
        effective_jbs = judge_batch_size if judge_batch_size is not None else (5 if dataset == "full" else 1)
        eval_results = evaluate_dataset(
            dataset=dataset,
            case_ids=[r["case_id"] for r in reqs],
            use_judge=use_judge,
            judge_batch_size=effective_jbs,
            workers=workers,
            resume=resume,
            eval_out_path=eval_out,
            usage_out_path=usage_out,
            config=cfg,
            store=store,
            client=client,
        )
        all_usage_events = resumed_usage_events + ledger.dump_events()
        ledger_path.write_text(json.dumps(all_usage_events, indent=2), encoding="utf-8")
        write_usage_report(all_usage_events, num_requests=len(ordered_plans), dest_path=usage_out)
        eval_summary = {
            "total": len(eval_results),
            "pass": sum(1 for x in eval_results if x["overall_verdict"] == "PASS"),
            "warn": sum(1 for x in eval_results if x["overall_verdict"] == "WARN"),
            "fail": sum(1 for x in eval_results if x["overall_verdict"] == "FAIL"),
        }
    else:
        write_usage_report(all_usage_events, num_requests=len(ordered_plans), dest_path=usage_out)
        eval_summary = None

    return {
        "dataset": dataset,
        "requested": len(reqs),
        "resumed_from_cache": len(reqs) - len(pending_reqs),
        "newly_executed": len(pending_reqs),
        "succeeded": len(ordered_plans),
        "failed": failures,
        "output_csv": str(dest_csv),
        "eval_summary": eval_summary,
        "eval_report": str(eval_out) if run_eval else None,
        "usage_report": str(usage_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Marketing Budget Agent.")
    parser.add_argument("--dataset", choices=("sample", "full"), default="full")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--judge-batch-size", type=int, default=None)
    args = parser.parse_args()

    summary = run_batch(
        dataset=args.dataset,
        output_path=args.output,
        workers=args.workers,
        limit=args.limit,
        case_ids=args.case_ids,
        resume=not args.no_resume,
        run_eval=args.evaluate,
        use_judge=not args.no_judge,
        judge_batch_size=args.judge_batch_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
