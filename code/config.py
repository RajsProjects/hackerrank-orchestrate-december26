"""Configuration, paths, and model routing for the Marketing Budget Agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
EVALUATION_DIR = CODE_DIR / "evaluation"
CACHE_DIR = CODE_DIR / ".cache"
TRACES_DIR = CODE_DIR / "traces"

SQLITE_FILES = {
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ads": DATASET_DIR / "ads.sqlite",
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}

MARKETING_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV = DATASET_DIR / "sample_output.csv"
OUTPUT_TEMPLATE_CSV = DATASET_DIR / "output.csv"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "output.csv"
CODE_ZIP_PATH = REPO_ROOT / "code.zip"
AGENT_TRACE_DIR = REPO_ROOT / "agent-trace"
AGENT_TRACE_ZIP_PATH = REPO_ROOT / "agent-trace.zip"
CHAT_TRANSCRIPT_ZIP_PATH = REPO_ROOT / "chat_transcript.zip"
LOG_TXT_PATH = REPO_ROOT / "log.txt"

# Verified working free-tier Google AI Studio models ordered by preference, accuracy, and quota.
DEFAULT_AGENT_MODEL_CHAIN = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemma-4-26b-a4b-it",
]
DEFAULT_SYNTHESIS_MODEL_CHAIN = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemma-4-26b-a4b-it",
]
DEFAULT_VLM_MODEL_CHAIN = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
]
DEFAULT_JUDGE_MODEL_CHAIN = [
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "gemma-4-26b-a4b-it",
]

# Reference API list rates (USD per 1M tokens) for usage_report.md cost estimation.
# Free-tier AI Studio calls cost $0 billed; both billed-equivalent and free-tier notes are tracked.
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.825, 4.125),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-flash-latest": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.1-flash-lite-preview": (0.25, 1.50),
    "gemini-flash-lite-latest": (0.25, 1.50),
    "gemini-4-hydrogen": (0.00, 0.00),
    "gemma-4-26b-a4b-it": (0.00, 0.00),
    "gemma-4-31b-it": (0.00, 0.00),
}


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings resolved from environment variables."""

    gemini_api_key: str = field(default_factory=lambda: get_gemini_api_key())
    agent_models: tuple[str, ...] = tuple(DEFAULT_AGENT_MODEL_CHAIN)
    synthesis_models: tuple[str, ...] = tuple(DEFAULT_SYNTHESIS_MODEL_CHAIN)
    vlm_models: tuple[str, ...] = tuple(DEFAULT_VLM_MODEL_CHAIN)
    judge_models: tuple[str, ...] = tuple(DEFAULT_JUDGE_MODEL_CHAIN)
    temperature: float = 0.0
    max_retries_per_model: int = 2
    request_timeout_seconds: float = 25.0


def get_gemini_api_key() -> str:
    """Resolve GEMINI_API_KEY from process env, .env fallback, or Windows User env."""
    val = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if val:
        return val.strip()

    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v.strip():
                return v.strip().strip('"').strip("'")

    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as reg:
                for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
                    try:
                        val, _ = winreg.QueryValueEx(reg, name)
                        if val:
                            return str(val).strip()
                    except FileNotFoundError:
                        continue
        except OSError:
            pass
    return ""
