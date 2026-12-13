"""Google AI Studio Gemini client wrapper with quota-aware model fallback and token ledger."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import httpx
from google import genai
from google.genai import types

from config import MODEL_PRICING_PER_1M_USD, AppConfig


@dataclass
class UsageEvent:
    role: str
    case_id: str | None
    model: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    total_tokens: int
    latency_s: float
    estimated_cost_usd: float


@dataclass
class UsageLedger:
    events: list[UsageEvent] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        *,
        role: str,
        case_id: str | None,
        model: str,
        input_tokens: int,
        output_tokens: int,
        thinking_tokens: int,
        total_tokens: int,
        latency_s: float,
    ) -> UsageEvent:
        in_rate, out_rate = MODEL_PRICING_PER_1M_USD.get(model, (0.0, 0.0))
        est_cost = (input_tokens / 1_000_000.0) * in_rate + (
            (output_tokens + thinking_tokens) / 1_000_000.0
        ) * out_rate
        ev = UsageEvent(
            role=role,
            case_id=case_id,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            total_tokens=total_tokens,
            latency_s=round(latency_s, 3),
            estimated_cost_usd=round(est_cost, 6),
        )
        with self._lock:
            self.events.append(ev)
        return ev

    def summarize(self) -> dict[str, Any]:
        with self._lock:
            snapshot = list(self.events)
        by_model: dict[str, dict[str, Any]] = {}
        total_in = total_out = total_think = total_all = 0
        total_cost = 0.0
        for ev in snapshot:
            m = by_model.setdefault(
                ev.model,
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thinking_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            m["calls"] += 1
            m["input_tokens"] += ev.input_tokens
            m["output_tokens"] += ev.output_tokens
            m["thinking_tokens"] += ev.thinking_tokens
            m["total_tokens"] += ev.total_tokens
            m["estimated_cost_usd"] = round(m["estimated_cost_usd"] + ev.estimated_cost_usd, 6)
            total_in += ev.input_tokens
            total_out += ev.output_tokens
            total_think += ev.thinking_tokens
            total_all += ev.total_tokens
            total_cost += ev.estimated_cost_usd
        return {
            "total_calls": len(snapshot),
            "input_tokens": total_in,
            "output_tokens": total_out,
            "thinking_tokens": total_think,
            "total_tokens": total_all,
            "estimated_cost_usd": round(total_cost, 6),
            "by_model": by_model,
        }

    def dump_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(e) for e in self.events]


def _extract_cooldown_seconds(exc: Exception) -> float | None:
    msg = str(exc)
    upper = msg.upper()
    if "504" in upper or "DEADLINE_EXCEEDED" in upper:
        return 120.0
    if "503" in upper or "UNAVAILABLE" in upper:
        return 30.0
    if "429" in upper or "RESOURCE_EXHAUSTED" in upper:
        if "PERDAY" in upper or "PER_DAY" in upper or "PER DAY" in upper or "DAILY" in upper:
            return 3600.0
        m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
        if m:
            return min(70.0, max(10.0, float(m.group(1)) + 2.0))
        return 45.0
    return None


def _is_retryable_or_quota_error(exc: Exception) -> bool:
    if isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError, OSError)):
        return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "429",
            "RESOURCE_EXHAUSTED",
            "503",
            "UNAVAILABLE",
            "500",
            "504",
            "DEADLINE",
            "TIMEOUT",
            "10053",
            "10054",
            "READERROR",
            "CONNECTERROR",
            "REMOTEPROTOCOLERROR",
            "CONNECTION ABORTED",
            "CONNECTION RESET",
        )
    )


class GeminiClient:
    """Thin wrapper over google-genai with model fallback, cooldowns, and exact usage tracking."""

    def __init__(self, config: AppConfig | None = None, ledger: UsageLedger | None = None) -> None:
        self.config = config or AppConfig()
        if not self.config.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Set GEMINI_API_KEY in your environment before running."
            )
        self._http_options = types.HttpOptions(
            timeout=int(self.config.request_timeout_seconds * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        self.client = genai.Client(api_key=self.config.gemini_api_key, http_options=self._http_options)
        self.ledger = ledger or UsageLedger()
        self._client_lock = threading.Lock()
        self._cooldown_lock = threading.Lock()
        self._cooldown_until: dict[str, float] = {}

    def _order_models_by_health(self, model_chain: list[str]) -> tuple[list[str], float]:
        now = time.monotonic()
        with self._cooldown_lock:
            healthy = [m for m in model_chain if self._cooldown_until.get(m, 0.0) <= now]
            cooling = sorted(
                (m for m in model_chain if self._cooldown_until.get(m, 0.0) > now),
                key=lambda m: self._cooldown_until.get(m, 0.0),
            )
            min_wait = 0.0
            if not healthy and cooling:
                min_wait = max(0.0, self._cooldown_until[cooling[0]] - now)
        return healthy + cooling, min_wait

    def _mark_cooldown(self, model_name: str, seconds: float = 45.0) -> None:
        with self._cooldown_lock:
            self._cooldown_until[model_name] = time.monotonic() + seconds

    @staticmethod
    def _supports_thinking_budget(model_name: str) -> bool:
        lower = model_name.lower()
        return lower.startswith("gemini-") and "flash-lite" not in lower

    def _build_gen_config(
        self,
        *,
        model_name: str,
        temp: float,
        system_instruction: str | None,
        tools: Sequence[Any] | None,
        response_mime_type: str | None,
        response_schema: Any,
        thinking_budget: int | None,
    ) -> types.GenerateContentConfig:
        cfg_kwargs: dict[str, Any] = {"temperature": temp}
        if system_instruction:
            cfg_kwargs["system_instruction"] = system_instruction
        if tools:
            cfg_kwargs["tools"] = list(tools)
            cfg_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        if response_mime_type:
            cfg_kwargs["response_mime_type"] = response_mime_type
        if response_schema is not None:
            cfg_kwargs["response_schema"] = response_schema
        if thinking_budget is not None and thinking_budget > 0 and self._supports_thinking_budget(model_name):
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
        return types.GenerateContentConfig(**cfg_kwargs)

    def generate(
        self,
        *,
        contents: Any,
        models: Sequence[str] | None = None,
        role: str = "agent",
        case_id: str | None = None,
        system_instruction: str | None = None,
        tools: Sequence[Any] | None = None,
        response_mime_type: str | None = None,
        response_schema: Any = None,
        temperature: float | None = None,
        thinking_budget: int | None = None,
    ) -> tuple[Any, str]:
        """Call generate_content with retries, RPM cooldown backoff, and model fallback."""
        base_chain = list(models or self.config.agent_models)
        temp = self.config.temperature if temperature is None else temperature

        last_err: Exception | None = None
        for wave in range(5):
            model_chain, wait_s = self._order_models_by_health(base_chain)
            if wait_s > 0:
                if wait_s > 80.0 and wave > 0:
                    break
                time.sleep(min(wait_s, 65.0))
                model_chain, _ = self._order_models_by_health(base_chain)

            for model_name in model_chain:
                gen_cfg = self._build_gen_config(
                    model_name=model_name,
                    temp=temp,
                    system_instruction=system_instruction,
                    tools=tools,
                    response_mime_type=response_mime_type,
                    response_schema=response_schema,
                    thinking_budget=thinking_budget,
                )
                for attempt in range(self.config.max_retries_per_model):
                    t0 = time.perf_counter()
                    try:
                        with self._client_lock:
                            client = self.client
                        resp = client.models.generate_content(
                            model=model_name,
                            contents=contents,
                            config=gen_cfg,
                        )
                        dt = time.perf_counter() - t0
                        um = getattr(resp, "usage_metadata", None)
                        in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
                        out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
                        think_tok = int(getattr(um, "thoughts_token_count", 0) or 0)
                        tot_tok = int(getattr(um, "total_token_count", 0) or (in_tok + out_tok + think_tok))
                        self.ledger.record(
                            role=role,
                            case_id=case_id,
                            model=model_name,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            thinking_tokens=think_tok,
                            total_tokens=tot_tok,
                            latency_s=dt,
                        )
                        return resp, model_name
                    except Exception as exc:
                        last_err = exc
                        if not _is_retryable_or_quota_error(exc):
                            raise
                        if isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError, OSError)):
                            with self._client_lock:
                                self.client = genai.Client(
                                    api_key=self.config.gemini_api_key, http_options=self._http_options
                                )
                        cd = _extract_cooldown_seconds(exc)
                        if cd is not None:
                            self._mark_cooldown(model_name, cd)
                            # If strong model hit a short RPM pause (<70s) and next fallback is weaker,
                            # wait briefly once if needed rather than jumping straight to daily-exhausted models.
                            break
                        time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"All Gemini models failed ({base_chain}): {last_err}") from last_err
