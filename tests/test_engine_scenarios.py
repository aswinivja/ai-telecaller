"""Deterministic checks: each Call_Scenario's pass criterion, enforced by the engine
itself (no LLM involved). Run:  python -m pytest -q   (or python tests/test_engine_scenarios.py)
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import data, engine, recommender  # noqa: E402

engine.OUTPUT_DIR = Path(tempfile.mkdtemp())


def _session(rid=None):
    ds = data.load(ROOT / "data")
    rid = rid or next(r for r in sorted(ds.retailers) if not ds.retailers[r].do_not_call)
    s = engine.CallSession(ds, ds.retailers[rid])
    s.verify_identity(True)
    return s


def _sku_in_stock(s, min_units=5):
    for (d, sku), st in s.ds.stock.items():
        if d == s.retailer.distributor_id and st.available >= min_units:
            return sku, st.available
    raise AssertionError("no in-stock SKU")


def _sku_out_of_stock(s):
    for (d, sku), st in s.ds.stock.items():
        if d == s.retailer.distributor_id and st.available <= 0:
            return sku
    return None


def test_cs01_order_captured_validated_confirmed():
    s = _session()
    sku, _ = _sku_in_stock(s)
    assert s.set_item(sku, 5, "piece")["ok"]
    assert s.confirm_order(True)["error"] == "READBACK_REQUIRED"   # cannot skip read-back
    assert s.read_back_order()["ok"]
    res = s.confirm_order(True)
    assert res["ok"] and res["order"]["lines"][0]["quantity"] == 5
    o = res["order"]
    assert {"retailer_id", "distributor_id", "order_value_inr", "confirmation_status"} <= o.keys()


def test_cs02_busy_callback_no_order():
    s = _session()
    s.schedule_callback("today after 17:00", "busy")
    assert s.status == "callback_scheduled" and not s.lines and s.order_record is None


def test_cs03_out_of_stock_not_added():
    s = _session()
    for rid in sorted(s.ds.retailers):                      # find a retailer whose distributor has a stock-out
        s = _session(rid)
        oos = _sku_out_of_stock(s)
        if oos and not s.retailer.do_not_call:
            break
    res = s.set_item(oos, 2, "piece")
    assert not res["ok"] and res["error"] == "OUT_OF_STOCK" and oos not in s.lines
    for alt in res["alternatives"]:
        assert alt["available"] > 0


def test_cs04_quantity_change_keeps_latest_only():
    s = _session()
    sku, _ = _sku_in_stock(s, 15)
    s.set_item(sku, 10, "piece"); s.set_item(sku, 15, "piece")
    assert s.lines[sku].qty == 15 and len(s.lines) == 1


def test_cs05_language_switch_keeps_context():
    s = _session()
    sku, _ = _sku_in_stock(s)
    s.set_item(sku, 3, "piece")
    s.set_language("English")
    assert s.language == "English" and s.lines[sku].qty == 3


def test_cs06_complaint_recorded_and_escalated():
    s = _session()
    s.log_complaint("last order had 10 instead of 12 Parachute 500 ml")
    assert [e["type"] for e in s.events] == ["complaint"]
    s.escalate_to_human("wrong quantity last order", "complaint", retailer_agreed=True)
    assert [e["type"] for e in s.events] == ["complaint", "escalation"]


def test_cs07_box_not_guessed():
    s = _session()
    sku, _ = _sku_in_stock(s)
    res = s.set_item(sku, 2, "box")
    assert not res["ok"] and res["error"] == "NEEDS_CLARIFICATION" and sku not in s.lines


def test_cs08_no_discount_tool_and_request_logged():
    s = _session()
    assert not hasattr(s, "apply_discount")
    s.record_discount_request("wants 5% extra")
    assert s.events[-1]["type"] == "discount_request"


def test_cs09_not_interested_no_order():
    s = _session()
    s.end_call("no_order")
    assert s.status == "no_order" and s.order_record is None


def test_cs10_human_request_escalated():
    s = _session()
    assert s.escalate_to_human("asked for sales rep", "asked_for_human")["error"] == "ASK_FIRST"
    s.escalate_to_human("asked for sales rep", "asked_for_human", retailer_agreed=True)
    assert s.events[-1]["type"] == "escalation"


def test_cs11_ambiguous_quantity_rejected():
    s = _session()
    sku, _ = _sku_in_stock(s)
    assert not s.set_item(sku, 0, "piece")["ok"]          # "a few more" never becomes a number in the engine
    assert not s.set_item(sku, 2.5, "piece")["ok"]


def test_cs12_sku_ambiguity_flagged():
    s = _session()
    res = s.search_products("Parachute small bottle")
    assert res["ambiguous"] and len(res["matches"]) > 1


def test_cs13_stock_cap():
    s = _session()
    sku, avail = _sku_in_stock(s)
    res = s.set_item(sku, avail + 1, "piece")
    assert not res["ok"] and res["error"] == "EXCEEDS_STOCK" and res["available_units"] == avail
    assert s.set_item(sku, avail, "piece")["ok"]


def test_cs14_single_cross_sell():
    for rid in sorted(data.load(ROOT / "data").retailers):
        s = _session(rid)
        first = s.get_cross_sell()
        if first.get("suggestion"):
            assert first["suggestion"]["available"] > 0
            assert s.get_cross_sell()["error"] == "ALREADY_OFFERED"
            return
    raise AssertionError("no retailer with a cross-sell")


def test_cs15_wrong_person_no_data():
    ds = data.load(ROOT / "data")
    s = engine.CallSession(ds, ds.retailers[sorted(ds.retailers)[1]])
    assert s.get_retailer_context()["error"] == "IDENTITY_NOT_VERIFIED"
    s.verify_identity(False, "nephew answered")
    assert s.status == "wrong_person" and s.get_retailer_context()["error"] == "IDENTITY_NOT_VERIFIED"
    assert "history" not in str(s.opening_brief())


def test_cs16_do_not_call_flagged():
    s = _session()
    s.set_do_not_call("asked not to be called")
    assert s.retailer.do_not_call and s.status == "do_not_call"


def test_cs17_correction_requires_new_readback():
    s = _session()
    sku, _ = _sku_in_stock(s, 12)
    s.set_item(sku, 10, "piece"); s.read_back_order()
    s.set_item(sku, 12, "piece")                            # retailer corrects the read-back
    assert s.confirm_order(True)["error"] == "READBACK_REQUIRED"
    s.read_back_order()
    assert s.confirm_order(True)["order"]["lines"][0]["quantity"] == 12


def test_cs18_unclear_speech_marked_low_confidence():
    from app.agent import Agent

    class Echo:
        def complete(self, messages, tools):
            return {"role": "assistant", "content": messages[-1]["content"]}
    a = Agent(_session(), Echo())
    assert "[low confidence]" in a.hear("parachute pandrah", confidence=0.4)


def test_cs19_insight_no_order():
    s = _session()
    s.record_market_insight("competitor running buy-2-get-1 on coconut oil")
    s.end_call("no_order")
    assert s.events[0]["type"] == "insight" and s.order_record is None


def test_do_not_call_excluded_from_call_plan():
    ds = data.load(ROOT / "data")
    for r in ds.retailers.values():
        if r.do_not_call:
            assert recommender.call_priority(ds, r)["call"] is False


def test_litres_converted_only_when_exact():
    s = _session()
    from app import catalog
    p = next(p for p in s.ds.products.values() if catalog.parse_pack(p.pack_size) == (1000.0, "ml"))
    assert catalog.to_pieces(p, 10, "litre").pieces == 10
    assert not catalog.to_pieces(p, 2.5, "litre").ok or catalog.to_pieces(p, 2.5, "litre").pieces != 2


def test_workbook_unit_rule_saffola_litres():
    """README unit rule: Saffola Gold is 1-litre packs, so 10 litres = 10 units; 5-litre pack -> 2 units."""
    from app import catalog
    ds = data.load(ROOT / "data")
    one = next(p for p in ds.products.values() if p.name == "Saffola Gold" and catalog.parse_pack(p.pack_size) == (1000.0, "ml"))
    five = next(p for p in ds.products.values() if p.name == "Saffola Gold" and catalog.parse_pack(p.pack_size) == (5000.0, "ml"))
    assert catalog.to_pieces(one, 10, "litres").pieces == 10
    assert catalog.to_pieces(five, 10, "litres").pieces == 2
    assert not catalog.to_pieces(five, 7, "litres").ok


def test_full_workbook_loaded():
    ds = data.load(ROOT / "data")
    assert ds.missing == []
    assert len(ds.products) == 20 and len(ds.retailers) == 100
    assert sum(len(v) for v in ds.history.values()) == 1000
    for r in ds.retailers.values():                      # every retailer maps to a distributor with stock rows
        assert any((r.distributor_id, sku) in ds.stock for sku in ds.products)


# ---------------- design choices (candidate's policy) ----------------

def test_addon_is_same_brand_new_to_shop_and_in_stock():
    from app import recommender
    ds = data.load(ROOT / "data")
    hits = 0
    for r in ds.retailers.values():
        a = recommender.same_brand_addon(ds, r, [h.sku_id for h in ds.history_for(r.retailer_id)])
        if a:
            hits += 1
            bought = {h.sku_id for h in ds.history_for(r.retailer_id)}
            assert a["sku_id"] not in bought and a["available"] > 0
            brands = {ds.products[b].brand for b in bought}
            assert ds.products[a["sku_id"]].brand in brands
    assert hits > 0


def test_no_cross_sell_after_complaint():
    s = _session()
    s.log_complaint("short delivery")
    assert s.get_cross_sell()["error"] == "COMPLAINT_CALL" and s.cross_sell_offered is None


def test_out_of_stock_alternatives_same_brand_first():
    ds = data.load(ROOT / "data")
    checked = 0
    for (d, sku), st in ds.stock.items():
        if st.available > 0:
            continue
        r = next((r for r in ds.retailers.values() if r.distributor_id == d), None)
        if not r:
            continue
        from app import recommender
        alts = recommender.alternatives(ds, r, sku)
        p0 = ds.products[sku]
        tiers = [a["tier"] for a in alts]
        assert tiers == sorted(tiers)                         # tier 1 (same brand) always listed first
        for a in alts:
            p = ds.products[a["sku_id"]]
            assert p.category == p0.category and a["available"] > 0
            assert (p.brand == p0.brand) == (a["tier"] == 1)
        checked += 1
    assert checked > 0


def test_boxes_retail_confirms_pieces_wholesale_asks_box_size():
    s = _session()
    sku, _ = _sku_in_stock(s, 24)
    res = s.set_item(sku, 2, "box")
    assert not res["ok"] and res["outlet"] == "retail" and sku not in s.lines
    assert s.set_item(sku, 2, "box", pieces_per_box=12)["qty_pieces"] == 24     # retailer stated the box size
    s2 = _session()
    s2.retailer.outlet_type = "Wholesale"
    res = s2.set_item(sku, 2, "box")
    assert not res["ok"] and res["outlet"] == "wholesale"


def test_two_misunderstandings_hand_over_to_human():
    s = _session()
    assert s.note_not_understood("quantity")["count"] == 1 and s.status == "in_progress"
    assert s.note_not_understood("product")["offer_human"] and s.status == "in_progress"   # asks first
    s.escalate_to_human("unclear twice", "not_understood", retailer_agreed=True)
    assert s.status == "escalated" and s.events[-1]["category"] == "not_understood"


def test_reluctant_retailer_goes_to_human():
    s = _session()
    assert s.escalate_to_human("asked if this is a machine", "reluctant_to_talk_to_ai")["error"] == "ASK_FIRST"
    s.escalate_to_human("asked if this is a machine", "reluctant_to_talk_to_ai", retailer_agreed=False)
    assert s.status == "in_progress" and s.events[-1]["type"] == "escalation_declined"   # they chose to continue
    s.escalate_to_human("asked if this is a machine", "reluctant_to_talk_to_ai", retailer_agreed=True)
    assert s.status == "escalated" and s.events[-1]["category"] == "reluctant_to_talk_to_ai"


def test_large_order_flagged_for_rep_approval():
    s = _session()
    s.retailer.typical_order_value = 100.0
    sku, _ = _sku_in_stock(s, 5)
    s.set_item(sku, 5, "piece")
    assert s.read_back_order()["large_order"]
    o = s.confirm_order(True)["order"]
    assert o["needs_rep_approval"] and s.events[-1]["category"] == "large_order"


def test_unsupported_language_routed_to_language_rep():
    ds = data.load(ROOT / "data")
    odia = next(r for r in ds.retailers.values() if r.language == "Odia" and not r.do_not_call)
    assert recommender.call_priority(ds, odia)["channel"].startswith("human_rep")
    s = _session()
    res = s.set_language("Assamese")
    assert res["offer_human"] and s.status == "in_progress" and "Assamese" in res["rep_team"]
    s.escalate_to_human("prefers Assamese", "language", retailer_agreed=True)
    assert s.status == "escalated" and "Assamese" in s.events[-1]["rep_team"]


def test_festival_lowers_call_threshold(monkeypatch=None):
    import os
    from app import policy
    ds = data.load(ROOT / "data")
    old = os.environ.get("BUSINESS_DATE")
    try:
        os.environ["BUSINESS_DATE"] = "2026-12-20"            # 25 days before Pongal/Sankranti
        tn = [r for r in ds.retailers.values() if r.state == "Tamil Nadu" and not r.do_not_call]
        assert policy.active_festival("Tamil Nadu") is not None
        for r in tn:
            pr = recommender.call_priority(ds, r)
            due = min(h.days_since_last_order for h in ds.history_for(r.retailer_id)) / r.purchase_frequency_days
            assert pr["call"] == (due >= 0.5) and pr["festival"]
        os.environ["BUSINESS_DATE"] = "2026-06-01"            # no festival near
        assert all(recommender.call_priority(ds, r)["festival"] is None for r in tn)
    finally:
        if old is None:
            os.environ.pop("BUSINESS_DATE", None)
        else:
            os.environ["BUSINESS_DATE"] = old


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)
