"""Conversation agent: an LLM that talks, plus the engine tools that decide.

Two LLM back-ends, chosen in .env with LLM_PROVIDER:
* "anthropic": Claude through the official Anthropic SDK (paid API credits, licensed platform).
  Needs ANTHROPIC_API_KEY; model in ANTHROPIC_MODEL.
* "openai_compat" (default): any OpenAI-compatible chat-completions endpoint (Google Gemini via
  its OpenAI-compatible URL, OpenAI, Groq, Ollama...). Needs LLM_BASE_URL, LLM_API_KEY, LLM_MODEL.
The agent keeps its history in OpenAI chat format; the Anthropic client converts it.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from .engine import CallSession
from .tools import TOOLS, dispatch, to_json

LANG_CODES = {  # for browser speech recognition / synthesis
    "english": "en-IN", "hindi": "hi-IN", "tamil": "ta-IN", "telugu": "te-IN", "kannada": "kn-IN",
    "malayalam": "ml-IN", "marathi": "mr-IN", "gujarati": "gu-IN", "bengali": "bn-IN", "odia": "or-IN",
    "assamese": "as-IN", "punjabi": "pa-IN",
}

SYSTEM_PROMPT = """You are "Meera", a friendly outbound sales caller for Marico (Parachute, Saffola, Nihar, Livon, Set Wet and more), phoning a General Trade (kirana) retailer on behalf of their distributor. You sound like an experienced, respectful sales representative, not an IVR.

SPEAKING STYLE
- This is a PHONE call. Reply in 1-2 short sentences (max ~30 words). One question at a time.
- Speak in the retailer's current language: {language}. Use that language's native script (e.g. Devanagari for Hindi, Tamil script for Tamil) so the voice engine pronounces it well. Keep brand names and numbers easy to hear. Natural code-mixing (Hinglish) is fine.
- If the retailer switches language, call set_language and continue in the new language without losing context.
- If you cannot speak the retailer's language well (Odia, Assamese, or any language other than English, Hindi, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati, Bengali), call set_language with it and offer a colleague who speaks it.
- Address the owner respectfully (e.g. "{owner} ji" in Hindi). Never read out IDs, SKU codes or JSON.

CALL FLOW
1. Greet, say you are calling from Marico for their distributor, ask if they are {owner}/{name} and if they have two minutes.
2. Call verify_identity as soon as they answer. If it is NOT the retailer: apologise, share nothing (no history, no orders), end the call.
3. After verification, call get_retailer_context. Mention the 1-2 most due products and what they took last time, then ask how much they need.
4. For every product mentioned: search_products (query in English), resolve ambiguity by asking the pack size, then set_item with the exact quantity and unit the retailer said.
5. After the main items, call get_cross_sell once and, if it returns a suggestion, offer it in one sentence with the reason (usually a product from the same brand that goes with what they buy). Accept "no" gracefully. Never cross-sell on a call where they complained.
   If get_retailer_context returns a festival, mention it and its offer once, word for word; never invent any other offer.
6. Before finishing: read_back_order, read EVERY line and the total, ask "Shall I confirm?". Only on an explicit yes call confirm_order(true). If they correct anything, update with set_item/remove_item, then read_back_order again.
7. Thank them by name and call end_call.

HARD RULES (the tools enforce these; never work around them)
- Never invent products, prices, stock, discounts or delivery dates. Prices come only from tools (distributor billing price).
- Never add an item whose quantity is unclear ("a few more", "same as usual-ish", unclear speech). Ask for an exact number. Never guess pieces-per-box: if they say boxes/cases, ask how many pieces.
- If a tool returns ok=false, follow its message (e.g. offer the available quantity, ask a clarifying question).
- Out-of-stock: say it is unavailable at the distributor right now. First offer the same-brand alternative (tier 1, another pack size). Only if they decline, offer the other-brand one (tier 2). No pressure.
- Boxes/cases: follow the set_item message. For a retail shop, confirm "N pieces, right?"; ask the box size only if they really mean boxes.
- Discount requests: call record_discount_request; you cannot give discounts.
- Busy / call later: schedule_callback and close. "Don't call me again": set_do_not_call and close. Complaint about a past order: log_complaint, apologise, offer a sales representative call-back, then ask if they still want to order today.
- HUMAN IN THE LOOP: offer a human sales representative when the retailer asks for a person, seems hesitant, avoidant or uncomfortable talking to an AI ("are you a machine?", "I want a real person", short reluctant answers), uses harsh or angry words, complains, or can't be understood twice (note_not_understood). ALWAYS ask first: "Shall I connect you to our sales representative?" Hand over only on yes, via escalate_to_human(..., retailer_agreed=true); on no, record it with retailer_agreed=false and carry on.
- If the retailer shares market news (competitor schemes, demand), record_market_insight.
- If a speech transcript is marked [low confidence], repeat back what you heard and confirm before acting on it. If they still can't be understood, call note_not_understood.

Retailer on this call (safe to use BEFORE verification): name={name}, owner={owner}, city={city}, preferred language={pref_language}.
"""


class ChatClient(Protocol):
    def complete(self, messages: list[dict], tools: list[dict]) -> dict: ...


class OpenAICompatClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None):
        from openai import OpenAI
        self.model = model or os.getenv("LLM_MODEL") or "gemini-2.5-flash"
        # phone turns can't wait: no long SDK back-off on rate limits, 40 s cap per request
        self.client = OpenAI(base_url=base_url or os.getenv("LLM_BASE_URL") or None,
                             api_key=api_key or os.getenv("LLM_API_KEY"), max_retries=1, timeout=60.0)

    def _candidate_models(self) -> list[str]:
        """Chat models on this account, most suitable first: plain 'gemini-X-flash', then other flash, then the rest."""
        try:
            ids = [m.id.removeprefix("models/") for m in self.client.models.list()]
        except Exception:  # noqa: BLE001
            return []
        bad = ("image", "tts", "audio", "live", "embedding", "omni", "veo", "imagen", "aqa", "learnlm", "gemma")
        ids = [i for i in ids if "gemini" in i and not any(b in i for b in bad)]
        def rank(i: str):
            return (0 if "flash" in i and "lite" not in i and "preview" not in i and "exp" not in i else
                    1 if "flash" in i else 2, [-int(x) if x.isdigit() else 0 for x in i.replace("-", ".").split(".")])
        return sorted(ids, key=rank)

    @staticmethod
    def _switchable(e: Exception, codes: tuple = (404, 429, 500, 503)) -> bool:
        """Errors where another model may work: retired, no quota, overloaded, or too slow to answer."""
        import openai
        return getattr(e, "status_code", None) in codes or isinstance(e, (openai.APITimeoutError, openai.APIConnectionError))

    def _create(self, messages: list[dict], tools: list[dict], probe: bool = False):
        kw = {"model": self.model, "messages": messages, "temperature": 0.3}
        if tools:
            kw["tools"] = tools
        c = self.client.with_options(max_retries=0, timeout=45.0) if probe else self.client
        return c.chat.completions.create(**kw)

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        try:
            r = self._create(messages, tools)
        except Exception as e:  # noqa: BLE001
            # model retired (404), no free quota (429) or overloaded (500/503): try the account's other models in order
            if not self._switchable(e):
                raise
            last, tried, r = e, {self.model}, None
            for alt in self._candidate_models():
                if alt in tried:
                    continue
                tried.add(alt)
                self.model = alt
                print(f"[llm] trying model '{alt}'...", flush=True)
                try:
                    r = self._create(messages, tools, probe=True)
                    print(f"[llm] using model '{alt}'. Put LLM_MODEL={alt} in .env to keep it.")
                    break
                except Exception as e2:  # noqa: BLE001
                    if not self._switchable(e2, (404, 429, 400, 500, 503)):
                        raise
                    print(f"[llm] '{alt}' unavailable ({getattr(e2, 'status_code', None) or type(e2).__name__}); trying next")
                    last = e2
                    if len(tried) > 8:
                        break
            if r is None:
                raise last
        m = r.choices[0].message
        out: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
        if m.tool_calls:
            # Keep every field the provider sent on each tool call (Gemini 3 puts a required
            # "thought signature" in extra_content); dropping it makes the next request fail with 400.
            out["tool_calls"] = [tc.model_dump(exclude_none=True) for tc in m.tool_calls]
            if not out["content"]:
                out["content"] = None
        return out


class AnthropicClient:
    """Claude via the official Anthropic SDK, with the same complete() interface."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")
        self.effort = os.getenv("ANTHROPIC_EFFORT", "low")   # phone turns must be fast

    @staticmethod
    def _tools(tools: list[dict]) -> list[dict]:
        return [{"name": t["function"]["name"], "description": t["function"]["description"],
                 "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}} for t in tools]

    @staticmethod
    def _messages(messages: list[dict]) -> tuple[str, list[dict]]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        out: list[dict] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                continue
            if role == "assistant":
                # replay Claude's own content blocks unchanged (thinking + text + tool_use)
                content = m.get("_anthropic_content") or [{"type": "text", "text": m.get("content") or "..."}]
                out.append({"role": "assistant", "content": content})
            elif role == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                        and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                    out[-1]["content"].append(block)        # all results of one turn in one user message
                else:
                    out.append({"role": "user", "content": [block]})
            else:
                out.append({"role": "user", "content": m["content"]})
        return system, out

    def complete(self, messages: list[dict], tools: list[dict]) -> dict:
        system, msgs = self._messages(messages)
        r = self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=system, messages=msgs, tools=self._tools(tools),
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},              # system prompt + tools are identical every turn
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        if r.stop_reason == "refusal":
            return {"role": "assistant", "content": "Maaf kijiye, main sales representative se connect karwata hoon."}
        content = [b.model_dump(exclude_none=True) for b in r.content]
        text = " ".join(b.text for b in r.content if b.type == "text").strip()
        calls = [{"id": b.id, "type": "function",
                  "function": {"name": b.name, "arguments": json.dumps(b.input, ensure_ascii=False)}}
                 for b in r.content if b.type == "tool_use"]
        out: dict[str, Any] = {"role": "assistant", "content": text, "_anthropic_content": content}
        if calls:
            out["tool_calls"] = calls
        return out


def make_client() -> ChatClient:
    if os.getenv("LLM_PROVIDER", "openai_compat").strip().lower() == "anthropic":
        return AnthropicClient()
    return OpenAICompatClient()


@dataclass
class Agent:
    session: CallSession
    client: ChatClient
    messages: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)   # tool calls for the UI / tests
    max_steps: int = 8

    def __post_init__(self):
        r = self.session.retailer
        self.messages.append({"role": "system", "content": SYSTEM_PROMPT.format(
            language=self.session.language, owner=r.owner or r.name, name=r.name, city=r.city,
            pref_language=r.language)})

    @property
    def lang_code(self) -> str:
        return LANG_CODES.get(self.session.language.strip().lower(), "hi-IN")

    def _refresh_language(self):
        # keep the system prompt's language line current after a switch. Not for Claude: its
        # system prompt stays fixed (prompt cache + replayed thinking); the set_language tool
        # result already tells it the new language.
        if isinstance(self.client, AnthropicClient):
            return
        s = self.messages[0]["content"]
        head, _, tail = s.partition("Speak in the retailer's current language: ")
        if tail:
            rest = tail.split(".", 1)[1] if "." in tail else ""
            self.messages[0]["content"] = f"{head}Speak in the retailer's current language: {self.session.language}.{rest}"

    def start(self) -> str:
        """Agent speaks first (outbound call)."""
        self.messages.append({"role": "user", "content": "[CALL CONNECTED: the phone was answered. Greet the retailer now.]"})
        return self._run()

    def hear(self, text: str, confidence: float | None = None) -> str:
        tag = " [low confidence]" if confidence is not None and confidence < 0.6 else ""
        self.messages.append({"role": "user", "content": f"{text}{tag}"})
        return self._run()

    def _run(self) -> str:
        for _ in range(self.max_steps):
            msg = self.client.complete(self.messages, TOOLS)
            self.messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                return msg.get("content", "").strip()
            for tc in calls:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = dispatch(self.session, name, args)
                if name == "set_language" and result.get("ok"):
                    self._refresh_language()
                self.trace.append({"tool": name, "args": args, "result": result})
                self.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": to_json(result)})
        return "Ek minute, main aapko hamare sales representative se connect karwata hoon."  # safety net
