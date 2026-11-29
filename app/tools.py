"""Tool (function-calling) schemas exposed to the language model, and dispatch."""
from __future__ import annotations

import json
from typing import Any

from .engine import CallSession


def _fn(name: str, desc: str, props: dict | None = None, required: list[str] | None = None) -> dict:
    fn: dict = {"name": name, "description": desc}
    if props:   # Gemini rejects an OBJECT schema with empty properties, so omit parameters for no-arg tools
        fn["parameters"] = {"type": "object", "properties": props, "required": required or []}
    return {"type": "function", "function": fn}


TOOLS = [
    _fn("verify_identity", "Record whether the person on the phone confirmed they are the named retailer/owner. "
        "Call once, right after they answer. If false, never reveal any account details.",
        {"confirmed": {"type": "boolean"}, "note": {"type": "string"}}, ["confirmed"]),
    _fn("get_retailer_context", "Get the verified retailer's profile, purchase history and ranked replenishment suggestions."),
    _fn("search_products", "Find catalogue SKUs from what the retailer said (write the query in English: brand, product, pack size). "
        "Returns price, pack size and distributor stock. If ambiguous, ask which pack.",
        {"query": {"type": "string"}}, ["query"]),
    _fn("check_stock", "Check distributor stock for one SKU; returns in-stock alternatives when unavailable.",
        {"sku_id": {"type": "string"}}, ["sku_id"]),
    _fn("set_item", "Set the quantity of one SKU in the draft order (replaces any earlier quantity for that SKU). "
        "Pass the number and unit exactly as the retailer said (piece, dozen, box, litre, kg...). Only call when SKU and quantity are both clear. "
        "For boxes, pass pieces_per_box only if the retailer told you the box size.",
        {"sku_id": {"type": "string"}, "quantity": {"type": "number"},
         "unit": {"type": "string", "description": "piece | dozen | box | case | litre | ml | kg | g"},
         "pieces_per_box": {"type": "integer", "description": "only when the retailer stated how many pieces are in their box"}},
        ["sku_id", "quantity", "unit"]),
    _fn("remove_item", "Remove a SKU from the draft order.", {"sku_id": {"type": "string"}}, ["sku_id"]),
    _fn("get_cross_sell", "Get at most ONE relevant, in-stock cross-sell/up-sell for this retailer. Use after the main items are captured."),
    _fn("read_back_order", "Get the full current order to read back to the retailer. Must be called after the last change and before confirm_order."),
    _fn("confirm_order", "Finalise the order after reading it back AND hearing an explicit yes.",
        {"retailer_said_yes": {"type": "boolean"}}, ["retailer_said_yes"]),
    _fn("schedule_callback", "Record a callback request (busy, call later, wants to think).",
        {"when": {"type": "string", "description": "e.g. 'today after 17:00'"}, "reason": {"type": "string"}}, ["when"]),
    _fn("log_complaint", "Record a complaint (wrong/short/damaged previous delivery, billing issue). Also escalates to a human.",
        {"description": {"type": "string"}, "category": {"type": "string"}}, ["description"]),
    _fn("escalate_to_human", "Hand the retailer to a human sales representative, ONLY after asking them "
        "'Shall I connect you to our sales representative?'. Offer it when they ask for a person, seem reluctant or "
        "uncomfortable talking to an AI, use harsh or angry words, complain, or need something you cannot handle. "
        "Pass retailer_agreed=true/false with their answer.",
        {"reason": {"type": "string"},
         "category": {"type": "string", "description": "asked_for_human | reluctant_to_talk_to_ai | angry | not_understood | language | complaint | other"},
         "retailer_agreed": {"type": "boolean", "description": "the retailer's answer to 'shall I connect you?'"}},
        ["reason", "category"]),
    _fn("note_not_understood", "Call each time you could not understand the retailer (unclear speech, product or quantity). "
        "The second time, offer a human representative.",
        {"what": {"type": "string"}}),
    _fn("set_do_not_call", "Retailer asked not to be called again.", {"reason": {"type": "string"}}),
    _fn("record_market_insight", "Note market intelligence the retailer shares (competitor schemes, demand trends, stock-outs).",
        {"insight": {"type": "string"}}, ["insight"]),
    _fn("record_discount_request", "Retailer asked for a discount/scheme. You cannot grant it; this logs it for the sales rep.",
        {"request": {"type": "string"}}, ["request"]),
    _fn("set_language", "Switch the conversation language when the retailer switches (e.g. Hindi -> English).",
        {"language": {"type": "string", "description": "English, Hindi, Tamil, Telugu, Kannada, Malayalam, Marathi, Gujarati, Bengali, Odia, Assamese"}},
        ["language"]),
    _fn("end_call", "Close the call with an outcome once the conversation is finished.",
        {"outcome": {"type": "string", "description": "order_placed | no_order | callback | escalated | do_not_call | wrong_person"},
         "summary": {"type": "string"}}, ["outcome"]),
]


def dispatch(session: CallSession, name: str, args: dict[str, Any]) -> dict:
    fn = getattr(session, name, None)
    if fn is None or name.startswith("_") or name not in {t["function"]["name"] for t in TOOLS}:
        return {"ok": False, "error": "UNKNOWN_TOOL", "message": f"No tool named {name}"}
    try:
        return fn(**args)
    except TypeError as e:
        return {"ok": False, "error": "BAD_ARGUMENTS", "message": str(e)}


def to_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, default=str)
