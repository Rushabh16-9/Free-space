"""Persistent per-model usage counter and cooldown router for Freefall.

Tracks rolling 60-second RPM/TPM usage and error cooldowns in a JSON file so
rate-limited models are skipped immediately (for their exact reload time) even
across restarts, without needing Ollama running just to count usage.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_STATE_FILE = Path(__file__).resolve().parents[2] / ".model_usage.json"

_RETRY_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*s", re.I)


@dataclass(frozen=True)
class ModelSpec:
    spec: str
    label: str
    rpm: int
    tpm: int


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec("gemini:gemini-3-flash-preview", "Gemini 3 Flash", rpm=5, tpm=250_000),
    ModelSpec("ollama:qwen2.5vl:7b", "Ollama Qwen 2.5 VL", rpm=999, tpm=9_999_999),
    ModelSpec("gemini:gemini-3.8-flash", "Gemini 3.8 Flash", rpm=10, tpm=250_000),
    ModelSpec("gemini:gemini-3.5-flash", "Gemini 3.5 Flash", rpm=10, tpm=250_000),
    ModelSpec("gemini:gemini-3.1-flash-lite", "Gemini 3.1 Flash Lite", rpm=15, tpm=250_000),
    ModelSpec("gemini:gemma-4-31b-it", "Gemma 4 31B", rpm=15, tpm=16_000),
]

_SPEC_MAP = {m.spec: m for m in MODEL_SPECS}


class ModelRouter:
    """Tracks rolling 60s usage and cooldown timers across sessions."""

    def __init__(self, state_file: Path = DEFAULT_STATE_FILE) -> None:
        self.state_file = state_file
        self._state: dict[str, dict] = self._load()

    def _load(self) -> dict[str, dict]:
        if not self.state_file.exists():
            return {}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save(self) -> None:
        try:
            self.state_file.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _entry(self, spec: str) -> dict:
        ent = self._state.setdefault(spec, {"calls": [], "cooldown_until": 0.0, "reason": ""})
        cutoff = time.time() - 60.0
        ent["calls"] = [c for c in ent.get("calls", []) if c.get("t", 0.0) > cutoff]
        return ent

    def record_turn(self, spec: str, input_tokens: int = 3500) -> None:
        """Record one completed/attempted model turn and apply rolling cap if reached."""
        now = time.time()
        ent = self._entry(spec)
        ent["calls"].append({"t": now, "tok": max(1, int(input_tokens))})
        ms = _SPEC_MAP.get(spec)
        if ms is not None:
            used_rpm = len(ent["calls"])
            used_tpm = sum(c["tok"] for c in ent["calls"])
            if used_rpm >= ms.rpm or used_tpm >= ms.tpm:
                oldest = ent["calls"][0]["t"]
                ent["cooldown_until"] = max(ent.get("cooldown_until", 0.0), oldest + 61.0)
                ent["reason"] = "RPM/TPM limit reached"
        self._save()

    def mark_cooldown(self, spec: str, error_text: str = "") -> int:
        """Put `spec` on cooldown and return remaining cooldown seconds."""
        now = time.time()
        ent = self._entry(spec)
        low = (error_text or "").lower()
        m = _RETRY_RE.search(error_text or "")
        if "free_tier_requests" in low and ("limit: 20" in low or "perday" in low or "daily" in low):
            # Daily RPD limit exhausted: skip for 1 hour so we don't keep retrying it
            wait_s = 3600
        elif m:
            wait_s = max(10, int(float(m.group(1))) + 2)
        elif "503" in low or "high demand" in low or "timeout" in low:
            wait_s = 300
        else:
            wait_s = 60
        ent["cooldown_until"] = max(ent.get("cooldown_until", 0.0), now + wait_s)
        ent["reason"] = (error_text or "rate limit")[:80]
        self._save()
        return max(1, int(ent["cooldown_until"] - now))

    def cooldown_remaining(self, spec: str) -> int:
        """Seconds until `spec` reloads and is usable again (0 = available now)."""
        now = time.time()
        ent = self._entry(spec)
        rem = ent.get("cooldown_until", 0.0) - now
        if rem > 0:
            return int(rem) + 1
        ms = _SPEC_MAP.get(spec)
        if ms is not None and ent["calls"]:
            used_rpm = len(ent["calls"])
            used_tpm = sum(c["tok"] for c in ent["calls"])
            if used_rpm >= ms.rpm or used_tpm >= ms.tpm:
                oldest = ent["calls"][0]["t"]
                until = oldest + 61.0
                if until > now:
                    ent["cooldown_until"] = until
                    self._save()
                    return int(until - now) + 1
        return 0

    def pick_best(self, start_idx: int = 0) -> tuple[int, list[str]]:
        """Return (best_available_index, skipped_notices) starting from `start_idx`."""
        skipped: list[str] = []
        for idx in range(start_idx, len(MODEL_SPECS)):
            ms = MODEL_SPECS[idx]
            rem = self.cooldown_remaining(ms.spec)
            if rem <= 0:
                return idx, skipped
            skipped.append(f"{ms.label} ({rem}s)")
        return len(MODEL_SPECS) - 1, skipped
