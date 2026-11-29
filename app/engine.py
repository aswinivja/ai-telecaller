"""Deterministic call/order state machine.

The language model handles the conversation; this engine owns every fact and
every rule. The model can only change state through these methods (exposed as
tools), and each method validates before acting:

* privacy: purchase history is locked until the person confirms they are the retailer (CS15)
* stock: never accept more than distributor stock, never add an out-of-stock SKU (CS03, CS13)
* units: no guessed box/case conversion (CS07); litres/kg converted only if exact
* order state: quantities are SET, not appended, so changes replace old values (CS04)
* confirmation: an order can only be finalised after the CURRENT version was read back (CS17)
* one cross-sell per call (CS14), none after a complaint; no discount authority (CS08)
* human in the loop: reluctance to talk to an AI, harsh/angry words, 2 failed attempts to understand,
  a complaint, or a language the AI can't serve -> the agent OFFERS a human rep and hands over only
  if the retailer says yes; unusually large orders are double-checked by a rep before dispatch
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import catalog, policy, recommender
from .data import DataStore, Retailer

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Line:
    sku_id: str
    label: str
    qty: int
    unit_price: float
    note: str = ""

    @property
    def value(self) -> float:
        return round(self.qty * self.unit_price, 2)


@dataclass
class CallSession:
    ds: DataStore
    retailer: Retailer
    call_id: str = field(default_factory=lambda: "CALL-" + uuid.uuid4().hex[:8].upper())
    language: str = ""
    identity_verified: bool = False
    lines: dict[str, Line] = field(default_factory=dict)
    version: int = 0
    readback_version: int = -1
    cross_sell_offered: str | None = None
    status: str = "in_progress"
    events: list[dict[str, Any]] = field(default_factory=list)
    order_record: dict | None = None
    misunderstandings: int = 0
    started_at: str = field(default_factory=_now)

    def __post_init__(self):
        self.language = self.language or self.retailer.language or "Hindi"

    # ------------------------------------------------------------ helpers
    def _log(self, kind: str, **data) -> dict:
        ev = {"type": kind, "call_id": self.call_id, "retailer_id": self.retailer.retailer_id, "at": _now(), **data}
        self.events.append(ev)
        _append(f"{kind}s.jsonl", ev)
        return ev

    def _need_identity(self) -> dict | None:
        if not self.identity_verified:
            return {"ok": False, "error": "IDENTITY_NOT_VERIFIED",
                    "message": "Confirm you are speaking to the named retailer before sharing any account or order details."}
        return None

    def _closed(self) -> dict | None:
        if self.status not in ("in_progress",):
            return {"ok": False, "error": "CALL_CLOSED", "message": f"Call already closed with status '{self.status}'."}
        return None

    # ------------------------------------------------------------ opening
    def opening_brief(self) -> dict:
        """What the agent may know BEFORE identity is verified: name only."""
        r = self.retailer
        return {"retailer_name": r.name, "owner_name": r.owner, "city": r.city,
                "preferred_language": r.language, "do_not_call": r.do_not_call,
                "ai_can_speak_language": policy.ai_supports(r.language)}

    def verify_identity(self, confirmed: bool, note: str = "") -> dict:
        if confirmed:
            self.identity_verified = True
            return {"ok": True, "message": "Identity confirmed. You may now use get_retailer_context."}
        self.status = "wrong_person"
        self._log("wrong_person", note=note)
        return {"ok": True, "message": "Not the retailer. Do NOT disclose any details. Apologise and end the call politely."}

    def get_retailer_context(self) -> dict:
        if (e := self._need_identity()):
            return e
        r = self.retailer
        recs = recommender.replenishment(self.ds, r)
        return {
            "ok": True,
            "retailer": {"id": r.retailer_id, "name": r.name, "owner": r.owner, "city": r.city,
                         "outlet_type": r.outlet_type, "segment": r.segment, "language": r.language,
                         "preferred_brands": r.preferred_brands, "purchase_frequency_days": r.purchase_frequency_days,
                         "typical_order_value_inr": r.typical_order_value},
            "replenishment_suggestions": [asdict(x) for x in recs],
            "cross_sell_available": recommender.cross_sell(self.ds, r) is not None,
            "festival": (lambda f: {"name": f["name"], "days_to_go": f["days_to_go"], "offer": f["offer"]} if f else None)(
                policy.active_festival(r.state)),
            "guidance": ("Lead with the top 1-2 due SKUs and mention last order quantity. Suggest the suggested_qty "
                         "only as a reference; the retailer decides. Never offer out-of-stock SKUs. If 'festival' is set, mention "
                         "the festival and its offer ONCE, word for word from the offer text; never invent other offers."),
        }

    # ------------------------------------------------------------ catalogue
    def search_products(self, query: str) -> dict:
        res = catalog.search(self.ds, query)
        out = []
        for p in res["matches"]:
            st = self.ds.stock_for(self.retailer.distributor_id, p.sku_id)
            out.append({"sku_id": p.sku_id, "label": p.label, "brand": p.brand, "pack_size": p.pack_size,
                        "billing_price_inr": p.billing_price, "mrp_inr": p.mrp, "selling_unit": p.selling_unit,
                        "available_units": st.available if st else 0, "stock_status": st.status if st else "unknown"})
        msg = ("AMBIGUOUS: several SKUs match. Ask the retailer which pack size before adding." if res["ambiguous"]
               else ("No match. Ask the retailer to repeat the product name." if not out else "Single match."))
        return {"ok": True, "matches": out, "ambiguous": res["ambiguous"], "message": msg}

    def check_stock(self, sku_id: str) -> dict:
        p = self.ds.products.get(sku_id)
        if not p:
            return {"ok": False, "error": "UNKNOWN_SKU", "message": "Unknown SKU. Use search_products first."}
        st = self.ds.stock_for(self.retailer.distributor_id, sku_id)
        avail = st.available if st else 0
        res = {"ok": True, "sku_id": sku_id, "label": p.label, "available_units": avail,
               "stock_status": st.status if st else "unknown", "as_of": st.last_updated if st else ""}
        if avail <= 0:
            res["alternatives"] = recommender.alternatives(self.ds, self.retailer, sku_id)
        return res

    # ------------------------------------------------------------ order editing
    def set_item(self, sku_id: str, quantity: float, unit: str = "piece", pieces_per_box: int | None = None) -> dict:
        """Set (not add) the quantity of a SKU in the draft order."""
        if (e := self._closed()) or (e := self._need_identity()):
            return e
        p = self.ds.products.get(sku_id)
        if not p:
            return {"ok": False, "error": "UNKNOWN_SKU", "message": "Unknown SKU. Use search_products and confirm the pack size."}
        u = (unit or "").strip().lower()
        if u in catalog.CASE_UNITS:
            # Box size is not in the data. Retail shops usually mean pieces; wholesalers mean real cases.
            if pieces_per_box and float(quantity) == int(quantity) and int(pieces_per_box) > 0:
                quantity, unit = int(quantity) * int(pieces_per_box), "piece"
            elif policy.is_wholesale(self.retailer.outlet_type):
                return {"ok": False, "error": "NEEDS_CLARIFICATION", "outlet": "wholesale",
                        "message": (f"Wholesale outlet: ask how many pieces are in one box of {p.label}, then call "
                                    f"set_item again with pieces_per_box. Do not guess.")}
            else:
                return {"ok": False, "error": "NEEDS_CLARIFICATION", "outlet": "retail",
                        "message": (f"Retail outlet ({self.retailer.outlet_type}): they probably mean pieces. Ask "
                                    f"'{quantity:g} pieces of {p.label}, right?' If yes, set_item with unit 'piece'. "
                                    f"If they mean real boxes, ask how many pieces per box and pass pieces_per_box.")}
        conv = catalog.to_pieces(p, float(quantity), unit)
        if not conv.ok:
            return {"ok": False, "error": "NEEDS_CLARIFICATION", "message": conv.message}
        if conv.pieces < (p.moq_units or 1):
            return {"ok": False, "error": "BELOW_MOQ", "moq_units": p.moq_units,
                    "message": f"Minimum order for {p.label} is {p.moq_units} units. Tell the retailer."}
        st = self.ds.stock_for(self.retailer.distributor_id, sku_id)
        avail = st.available if st else 0
        if avail <= 0:
            return {"ok": False, "error": "OUT_OF_STOCK",
                    "message": f"{p.label} is out of stock at the distributor. Do not add it.",
                    "alternatives": recommender.alternatives(self.ds, self.retailer, sku_id)}
        if conv.pieces > avail:
            return {"ok": False, "error": "EXCEEDS_STOCK", "available_units": avail,
                    "message": (f"Only {avail} units of {p.label} available. Tell the retailer and ask whether to "
                                f"take {avail} now or a smaller quantity. Do not add more than {avail}.")}
        prev = self.lines.get(sku_id)
        note = conv.message or (f"{pieces_per_box} pieces per box, as stated by the retailer" if pieces_per_box else "")
        self.lines[sku_id] = Line(sku_id, p.label, conv.pieces, p.billing_price, note)
        self.version += 1
        return {"ok": True, "action": "updated" if prev else "added", "sku_id": sku_id, "label": p.label,
                "qty_pieces": conv.pieces, "previous_qty": prev.qty if prev else None,
                "conversion": conv.message, "line_value_inr": self.lines[sku_id].value,
                "order_total_inr": self.total(), "draft": self.draft()}

    def remove_item(self, sku_id: str) -> dict:
        if (e := self._closed()):
            return e
        if sku_id not in self.lines:
            return {"ok": False, "error": "NOT_IN_ORDER", "message": "That SKU is not in the order."}
        self.lines.pop(sku_id)
        self.version += 1
        return {"ok": True, "draft": self.draft(), "order_total_inr": self.total()}

    def total(self) -> float:
        return round(sum(l.value for l in self.lines.values()), 2)

    def draft(self) -> list[dict]:
        return [{"sku_id": l.sku_id, "label": l.label, "qty": l.qty, "unit_price_inr": l.unit_price,
                 "value_inr": l.value} for l in self.lines.values()]

    # ------------------------------------------------------------ cross-sell
    def get_cross_sell(self) -> dict:
        if (e := self._need_identity()):
            return e
        if any(e["type"] == "complaint" for e in self.events):
            return {"ok": False, "error": "COMPLAINT_CALL",
                    "message": "The retailer complained on this call. Do not cross-sell; just take what they ask for."}
        if self.cross_sell_offered:
            return {"ok": False, "error": "ALREADY_OFFERED",
                    "message": "A cross-sell was already offered on this call. Do not push another."}
        cs = recommender.cross_sell(self.ds, self.retailer, exclude=set(self.lines))
        if not cs:
            return {"ok": True, "suggestion": None, "message": "No relevant in-stock cross-sell. Skip it."}
        self.cross_sell_offered = cs["sku_id"]
        return {"ok": True, "suggestion": cs,
                "message": "Offer this ONCE, briefly, with the reason. If the retailer declines, accept and move on."}

    # ------------------------------------------------------------ confirmation
    def read_back_order(self) -> dict:
        if (e := self._closed()) or (e := self._need_identity()):
            return e
        if not self.lines:
            return {"ok": False, "error": "EMPTY_ORDER", "message": "No items in the order."}
        self.readback_version = self.version
        res = {"ok": True, "lines": self.draft(), "order_total_inr": self.total(),
               "message": "Read EVERY line (product, pack, quantity) and the total back to the retailer, then ask for explicit confirmation."}
        if self._large_order():
            res["large_order"] = True
            res["message"] += (" This order is much larger than usual for this shop: after they confirm, tell them a "
                               "sales representative will quickly call to double-check it before dispatch.")
        return res

    def _large_order(self) -> bool:
        typical = self.retailer.typical_order_value or 0
        return typical > 0 and self.total() > policy.LARGE_ORDER_MULTIPLIER * typical

    def confirm_order(self, retailer_said_yes: bool) -> dict:
        if (e := self._closed()) or (e := self._need_identity()):
            return e
        if not self.lines:
            return {"ok": False, "error": "EMPTY_ORDER", "message": "Nothing to confirm."}
        if self.readback_version != self.version:
            return {"ok": False, "error": "READBACK_REQUIRED",
                    "message": "The order changed after the last read-back. Call read_back_order and read the full corrected order again."}
        if not retailer_said_yes:
            return {"ok": False, "error": "NOT_CONFIRMED", "message": "Wait for an explicit yes before finalising."}
        # final stock re-check (snapshot could be shared across calls)
        for l in self.lines.values():
            st = self.ds.stock_for(self.retailer.distributor_id, l.sku_id)
            if not st or l.qty > st.available:
                return {"ok": False, "error": "EXCEEDS_STOCK", "message": f"Stock changed for {l.label}. Re-check and re-confirm."}
        r = self.retailer
        self.order_record = {
            "order_id": "ORD-" + uuid.uuid4().hex[:10].upper(),
            "call_id": self.call_id,
            "retailer_id": r.retailer_id,
            "retailer_name": r.name,
            "distributor_id": r.distributor_id,
            "order_date": datetime.now().strftime("%Y-%m-%d"),
            "language": self.language,
            "lines": [{"sku_id": l.sku_id, "product": l.label, "quantity": l.qty, "unit": "piece",
                       "unit_price_inr": l.unit_price, "line_value_inr": l.value} for l in self.lines.values()],
            "order_value_inr": self.total(),
            "cross_sell_offered": self.cross_sell_offered,
            "cross_sell_accepted": bool(self.cross_sell_offered and self.cross_sell_offered in self.lines),
            "confirmation_status": "CONFIRMED_BY_RETAILER",
            "needs_rep_approval": self._large_order(),
            "confirmed_at": _now(),
            "channel": "ai_telecall",
        }
        # reserve stock so later calls in the same run see the reduced snapshot
        for l in self.lines.values():
            self.ds.stock_for(r.distributor_id, l.sku_id).available -= l.qty
        _append("orders.jsonl", self.order_record)
        if self.order_record["needs_rep_approval"]:
            self._log("escalation", category="large_order", priority="normal",
                      reason=(f"order Rs {self.total():,.0f} > {policy.LARGE_ORDER_MULTIPLIER:g}x typical "
                              f"Rs {self.retailer.typical_order_value:,.0f}; rep to verify before dispatch"),
                      order_id=self.order_record["order_id"])
        self.status = "order_confirmed"
        return {"ok": True, "order": self.order_record,
                "message": "Order placed. Thank the retailer by name and close the call."}

    # ------------------------------------------------------------ exceptions
    def schedule_callback(self, when: str, reason: str = "") -> dict:
        ev = self._log("callback", when=when, reason=reason, preferred_window=self.retailer.calling_window)
        if self.status == "in_progress" and not self.lines:
            self.status = "callback_scheduled"
        return {"ok": True, "callback": ev, "message": "Confirm the callback time back to the retailer and close politely."}

    def log_complaint(self, description: str, category: str = "previous_order") -> dict:
        ev = self._log("complaint", description=description, category=category)
        return {"ok": True, "complaint": ev,
                "message": ("Apologise sincerely. ASK whether they want a sales representative to call them about it; "
                            "on yes, call escalate_to_human(category='complaint', retailer_agreed=true). "
                            "Then ask if they still want to place today's order.")}

    ESCALATION_CATEGORIES = ("asked_for_human", "reluctant_to_talk_to_ai", "angry", "not_understood",
                             "language", "complaint", "large_order", "other")

    def escalate_to_human(self, reason: str, category: str = "other", retailer_agreed: bool | None = None) -> dict:
        """Hand over to a human rep, but ONLY after asking the retailer and hearing yes."""
        category = category if category in self.ESCALATION_CATEGORIES else "other"
        team = policy.rep_team(self.language)
        if retailer_agreed is None:
            return {"ok": False, "error": "ASK_FIRST", "rep_team": team,
                    "message": ("Before handing over, ASK the retailer: 'Shall I connect you to our sales "
                                "representative?' Then call escalate_to_human again with retailer_agreed true or false.")}
        if not retailer_agreed:
            ev = self._log("escalation_declined", reason=reason, category=category)
            return {"ok": True, "event": ev,
                    "message": "They prefer to continue with you. Carry on calmly; do not offer the handover again unless they ask."}
        ev = self._log("escalation", reason=reason, category=category, rep_team=team,
                       priority="high" if category in ("angry", "complaint") else "normal")
        if self.status == "in_progress":
            self.status = "escalated"
        return {"ok": True, "escalation": ev,
                "message": (f"Tell the retailer, warmly, that a sales representative ({team}) will call them back "
                            "shortly. Do not argue or keep selling. Close the call.")}

    def note_not_understood(self, what: str = "") -> dict:
        """The agent could not understand the retailer (unclear speech, unclear product/quantity)."""
        self.misunderstandings += 1
        self._log("not_understood", what=what, count=self.misunderstandings)
        if self.misunderstandings >= policy.MAX_MISUNDERSTANDINGS:
            return {"ok": True, "count": self.misunderstandings, "offer_human": True,
                    "message": ("Two failed attempts to understand. Apologise and ASK: 'Shall I connect you to our "
                                "sales representative?' Then call escalate_to_human with category not_understood "
                                "and retailer_agreed true/false.")}
        return {"ok": True, "count": self.misunderstandings,
                "message": "Politely ask them to repeat, or offer the options you think they meant."}

    def set_do_not_call(self, reason: str = "") -> dict:
        self.retailer.do_not_call = True
        ev = self._log("do_not_call", reason=reason)
        self.status = "do_not_call"
        return {"ok": True, "event": ev, "message": "Acknowledge, apologise for the disturbance, and end the call."}

    def record_market_insight(self, insight: str) -> dict:
        ev = self._log("insight", insight=insight)
        return {"ok": True, "event": ev, "message": "Thank them for the information. Do not force an order."}

    def record_discount_request(self, request: str) -> dict:
        ev = self._log("discount_request", request=request)
        return {"ok": True, "event": ev,
                "message": ("You have NO authority to offer discounts or schemes. Say prices are as per the "
                            "distributor price list and offer to pass the request to the sales representative.")}

    def set_language(self, language: str) -> dict:
        old = self.language
        self.language = language
        if not policy.ai_supports(language):
            return {"ok": True, "from": old, "to": language, "offer_human": True,
                    "rep_team": policy.rep_team(language),
                    "message": (f"You cannot speak {language} well. In simple Hindi/English, ASK whether they would like "
                                f"a colleague who speaks {language} to call them. On yes, call escalate_to_human"
                                "(category='language', retailer_agreed=true); on no, continue in Hindi/English.")}
        return {"ok": True, "from": old, "to": language,
                "message": f"Continue in {language}, keeping all order context."}

    def end_call(self, outcome: str, summary: str = "") -> dict:
        if self.status == "in_progress":
            self.status = "no_order" if not self.lines else "abandoned_draft"
        rec = {"call_id": self.call_id, "retailer_id": self.retailer.retailer_id, "outcome": outcome,
               "status": self.status, "summary": summary, "language": self.language,
               "order_id": (self.order_record or {}).get("order_id"), "ended_at": _now()}
        _append("calls.jsonl", rec)
        return {"ok": True, "call": rec}

    def snapshot(self) -> dict:
        return {"call_id": self.call_id, "retailer_id": self.retailer.retailer_id, "status": self.status,
                "language": self.language, "identity_verified": self.identity_verified,
                "draft": self.draft(), "total_inr": self.total(),
                "read_back_current": self.readback_version == self.version and bool(self.lines),
                "cross_sell_offered": self.cross_sell_offered, "events": self.events[-10:],
                "order": self.order_record}


def _append(fname: str, rec: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / fname).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
