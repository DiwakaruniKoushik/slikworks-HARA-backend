# tests/integration/fake_anthropic.py
"""
Fake Anthropic clients for the HARA integration tier.

Unlike RBD/HAZOP (single module-global _aclient), HARA constructs a client at
FIVE call sites, four async + one sync:

    async  app.api.v1.hara_mapping.AsyncAnthropic
    async  app.services.acceptance_criteria_service.AsyncAnthropic
    async  app.services.risk_assessment_service.AsyncAnthropic   (get_anthropic_client)
    async  app.services.text_quality.AsyncAnthropic
    sync   anthropic.Anthropic   (hara_image_processor, `import anthropic` in __init__)

conftest patches AsyncAnthropic at each of the four module namespaces, and
anthropic.Anthropic at source, all pointing at these fakes. Both fakes read the
per-test AnthropicHandler installed on this module (set_handler / current fixture),
so a single handler drives every site in a request.

The handler is prompt-aware: generate_all fires per-pair generation calls, a
dedup call, and (SOTIF) crash-type calls within ONE request, so responses must
branch on the create() kwargs (system text / messages), not be a single canned
blob. Register rules with handler.add(predicate, text=..., stop_reason=...);
first matching rule wins; unmatched calls get the JSON `{}` default.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Callable, Optional


# ── Module-global "current handler" the fakes read from ──────────────────────
_CURRENT_HANDLER: "AnthropicHandler | None" = None


def set_handler(handler: "AnthropicHandler | None") -> None:
    global _CURRENT_HANDLER
    _CURRENT_HANDLER = handler


def _require_handler() -> "AnthropicHandler":
    if _CURRENT_HANDLER is None:
        raise AssertionError(
            "No AnthropicHandler installed — a test hit the LLM without registering "
            "one. Use the `anthropic` fixture and set rules on it."
        )
    return _CURRENT_HANDLER


# ── Fake response object matching the shapes the code reads ──────────────────
class FakeMessage:
    """Mimics anthropic Message: .content[0].text and .stop_reason."""
    def __init__(self, text: str, stop_reason: str = "end_turn"):
        self.content = [SimpleNamespace(text=text)]
        self.stop_reason = stop_reason


def _system_text(kwargs: dict) -> str:
    """Flatten the `system` kwarg to a searchable string.

    Handlers commonly key off the system prompt. It may be a plain string or a
    list of {type,text,cache_control} blocks (prompt caching)."""
    sys = kwargs.get("system")
    if sys is None:
        return ""
    if isinstance(sys, str):
        return sys
    parts = []
    for block in sys:
        if isinstance(block, dict):
            parts.append(str(block.get("text", "")))
        else:
            parts.append(str(getattr(block, "text", "")))
    return "\n".join(parts)


def _user_text(kwargs: dict) -> str:
    """Flatten the first user message's content to a searchable string.

    content may be a str or a list of blocks (text/image/document)."""
    for msg in kwargs.get("messages", []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            return "\n".join(parts)
    return ""


class AnthropicHandler:
    """Per-test dispatcher. Register (predicate, responder) rules; first match
    wins. Records every call's kwargs on `.calls` for assertions."""

    def __init__(self):
        self._rules: list[tuple[Callable[[dict], bool], Callable[[dict], FakeMessage]]] = []
        self.default_text: str = "{}"
        self.default_stop: str = "end_turn"
        self.calls: list[dict] = []

    def add(
        self,
        predicate: Callable[[dict], bool],
        *,
        text: Optional[str] = None,
        json_obj=None,
        stop_reason: str = "end_turn",
        responder: Optional[Callable[[dict], FakeMessage]] = None,
    ) -> "AnthropicHandler":
        """Register a rule. Provide exactly one of: text, json_obj, or responder."""
        if responder is None:
            if json_obj is not None:
                payload = json.dumps(json_obj)
            elif text is not None:
                payload = text
            else:
                payload = self.default_text
            responder = lambda _kw, _p=payload, _s=stop_reason: FakeMessage(_p, _s)
        self._rules.append((predicate, responder))
        return self

    # Convenience predicate builders -----------------------------------------
    @staticmethod
    def system_contains(needle: str) -> Callable[[dict], bool]:
        low = needle.lower()
        return lambda kw: low in _system_text(kw).lower()

    @staticmethod
    def user_contains(needle: str) -> Callable[[dict], bool]:
        low = needle.lower()
        return lambda kw: low in _user_text(kw).lower()

    # Dispatch ----------------------------------------------------------------
    def respond(self, kwargs: dict) -> FakeMessage:
        self.calls.append(kwargs)
        for predicate, responder in self._rules:
            if predicate(kwargs):
                return responder(kwargs)
        return FakeMessage(self.default_text, self.default_stop)

    # Assertion helpers -------------------------------------------------------
    @property
    def call_count(self) -> int:
        return len(self.calls)


# ── The two fake client classes patched into the code ────────────────────────
class FakeAsyncAnthropic:
    def __init__(self, *args, **kwargs):
        self.messages = self

    async def create(self, **kwargs) -> FakeMessage:
        return _require_handler().respond(kwargs)


class FakeSyncAnthropic:
    def __init__(self, *args, **kwargs):
        self.messages = self

    def create(self, **kwargs) -> FakeMessage:
        return _require_handler().respond(kwargs)