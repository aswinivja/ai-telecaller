"""Business logic: whom to call, what to recommend, how much, and when to cross-sell.

Every rule here is deliberately simple and explainable, so a sales manager can
audit why the agent suggested something.
"""
from __future__ import annotations

from dataclasses import dataclass

from .data import DataStore, Retailer
from . import catalog, policy


# ------------------------- how much to recommend -------------------------

def suggested_qty(last_qty: int, avg_monthly_qty: float, frequency_days: int, available: int) -> int:
    """Expected need for one buying cycle, anchored on the last order.

    cycle_need = avg_monthly_qty * frequency_days / 30   (run-rate for one cycle)
    suggestion = round((last_qty + cycle_need) / 2)      (blend habit with run-rate)
    capped at distributor stock; never below 1 for an active SKU.
    """
    cycle_need = avg_monthly_qty * max(frequency_days, 1) / 30.0
    s = round((last_qty + cycle_need) / 2) if last_qty else round(cycle_need)
    s = max(1, int(s))
    return min(s, available) if available > 0 else 0


@dataclass
class Recommendation:
    sku_id: str
    label: str
    last_qty: int
    previous_qty: int
    suggested_qty: int
    days_since_last_order: int
    due_ratio: float          # days since last order / purchase frequency
    available: int
    stock_status: str
    unit_price: float
    reason: str


def replenishment(ds: DataStore, r: Retailer, top: int = 5) -> list[Recommendation]:
    """SKUs the retailer already buys, ranked by how overdue they are x value."""
    recs = []
    for h in ds.history_for(r.retailer_id):
        p = ds.products.get(h.sku_id)
        st = ds.stock_for(r.distributor_id, h.sku_id)
        avail = st.available if st else 0
        due = h.days_since_last_order / max(r.purchase_frequency_days, 1)
        label = p.label if p else h.sku_id
        price = p.billing_price if p else 0.0
        q = suggested_qty(h.last_qty, h.avg_monthly_qty, r.purchase_frequency_days, avail)
        if avail <= 0:
            reason = "regular SKU but OUT OF STOCK at distributor: do not offer; suggest an in-stock alternative only if asked"
        elif due >= 1.0:
            reason = f"due: {h.days_since_last_order} days since last order vs {r.purchase_frequency_days}-day cycle"
        else:
            reason = "regular SKU, not yet due"
        recs.append(Recommendation(h.sku_id, label, h.last_qty, h.previous_qty, q, h.days_since_last_order,
                                   round(due, 2), avail, st.status if st else "unknown", price, reason))
    recs.sort(key=lambda x: (x.available <= 0, -(x.due_ratio * max(x.unit_price, 1) * max(x.suggested_qty, 1))))
    return recs[:top]


# ------------------------- when to cross-sell -------------------------

def same_brand_addon(ds: DataStore, r: Retailer, anchors: list[str], exclude: set[str] | None = None) -> dict | None:
    """Design choice: introduce a complementary product of the SAME brand that the shop has
    never bought (e.g. Parachute oil -> Parachute Hair Cream), anchored on what they are ordering
    now, else on what they buy most. Must be in stock at their distributor."""
    exclude = exclude or set()
    bought = {h.sku_id for h in ds.history_for(r.retailer_id)}
    for anchor in anchors:
        for sku in policy.COMPLEMENTS.get(anchor, []):
            p, a = ds.products.get(sku), ds.products.get(anchor)
            st = ds.stock_for(r.distributor_id, sku)
            if not p or not a or sku in bought or sku in exclude or not st or st.available <= 0:
                continue
            return {"sku_id": sku, "label": p.label, "unit_price": p.billing_price, "available": st.available,
                    "kind": "same_brand_addon",
                    "reason": f"goes with {a.label}, which they {'are ordering now' if anchor in exclude else 'buy regularly'}; "
                              f"same {p.brand} brand, new to this shop"}
    return None


def cross_sell(ds: DataStore, r: Retailer, exclude: set[str] | None = None) -> dict | None:
    """ONE relevant, in-stock suggestion per call: a same-brand add-on the shop has never
    bought (anchored on today's order, then on their top-selling SKUs); if none, the
    retailer's Cross_Sell_Opportunity flag from the data."""
    exclude = exclude or set()
    top_bought = [h.sku_id for h in sorted(ds.history_for(r.retailer_id), key=lambda h: -h.avg_monthly_qty)]
    addon = same_brand_addon(ds, r, list(exclude) + top_bought, exclude)
    if addon:
        return addon
    opp = (r.cross_sell_opportunity or "").lower()
    if not opp or "no clear" in opp:
        return None
    exclude = exclude or set()
    bought = {h.sku_id for h in ds.history_for(r.retailer_id)}

    def in_stock(p):
        st = ds.stock_for(r.distributor_id, p.sku_id)
        return st is not None and st.available > 0

    cands = []
    if "trade-up" in opp or "trade up" in opp:
        # e.g. "Parachute 200 ml to 500 ml trade-up"
        res = catalog.search(ds, opp.split(" to ")[-1].replace("trade-up", "").replace("trade up", ""))
        cands = res["matches"]
        why = "trade-up to a bigger pack (better value per ml for the retailer, higher order value for us)"
    else:
        terms = [t.strip() for t in opp.replace("cross-sell", "").replace("replenishment", "").replace("personal care", "").split("/")]
        for t in terms:
            if t:
                cands += catalog.search(ds, t, limit=10)["matches"] or [
                    p for p in ds.products.values() if t.split()[0] in p.brand.lower() or t.split()[0] in p.name.lower()]
        why = "replenishment" if "replenishment" in opp else "category the retailer under-indexes on"
    bought_brands = {ds.products[s].brand for s in bought if s in ds.products}
    if "replenishment" not in opp and "trade" not in opp:
        # true cross-sell: prefer brands the retailer does not stock yet
        cands = sorted(cands, key=lambda p: p.brand in bought_brands)
    for p in cands:
        if p.sku_id in exclude or not in_stock(p):
            continue
        if "replenishment" not in opp and p.sku_id in bought:
            continue
        return {"sku_id": p.sku_id, "label": p.label, "unit_price": p.billing_price, "kind": "data_flag",
                "reason": f"{r.cross_sell_opportunity}: {why}",
                "available": ds.stock_for(r.distributor_id, p.sku_id).available}
    return None


def alternatives(ds: DataStore, r: Retailer, sku_id: str, limit: int = 2) -> list[dict]:
    """In-stock alternatives for an unavailable SKU, in the order they must be offered:
    tier 1 = same brand, same category, another pack size (same product line first);
    tier 2 = another brand in the same category, offered ONLY if tier 1 is declined."""
    p0 = ds.products.get(sku_id)
    if not p0:
        return []
    out = []
    for tier, same_brand in ((1, True), (2, False)):
        cands = [p for p in ds.products.values() if p.sku_id != sku_id and p.category == p0.category
                 and (p.brand == p0.brand) == same_brand]
        cands.sort(key=lambda p: (p.name != p0.name, p.sku_id))
        n = 0
        for p in cands:
            st = ds.stock_for(r.distributor_id, p.sku_id)
            if st and st.available > 0:
                out.append({"sku_id": p.sku_id, "label": p.label, "available": st.available,
                            "unit_price": p.billing_price, "tier": tier,
                            "offer_when": "first" if tier == 1 else "only if the same-brand option is declined"})
                n += 1
            if n >= limit:
                break
    return out


# ------------------------- when to call -------------------------

def call_priority(ds: DataStore, r: Retailer) -> dict:
    """Score for today's outbound call list. Excludes do-not-call retailers."""
    if r.do_not_call:
        return {"retailer_id": r.retailer_id, "call": False, "reason": "do-not-call flag"}
    # languages the AI voice stack can't serve well go straight to a human rep who speaks them
    channel = "ai_agent" if policy.ai_supports(r.language) else f"human_rep: {policy.rep_team(r.language)}"
    hist = ds.history_for(r.retailer_id)
    if not hist:
        return {"retailer_id": r.retailer_id, "call": True, "score": 0.5, "reason": "no history: discovery call",
                "window": r.calling_window, "channel": channel, "festival": None}
    min_days = min(h.days_since_last_order for h in hist)
    due = min_days / max(r.purchase_frequency_days, 1)
    oos_share = sum(1 for h in hist if (ds.stock_for(r.distributor_id, h.sku_id) or None) and
                    ds.stock_for(r.distributor_id, h.sku_id).available <= 0) / len(hist)
    # value-weighted due-ness; skip if well before the next cycle
    score = round(due * (1 + r.typical_order_value / 5000) * (1 - 0.5 * oos_share), 3)
    fest = policy.active_festival(r.state)
    threshold = policy.FESTIVAL_DUE_THRESHOLD if fest else policy.DUE_THRESHOLD
    call = due >= threshold
    reason = (f"{min_days} days since last order vs {r.purchase_frequency_days}-day cycle"
              + ("; " + f"{int(oos_share*100)}% of usual SKUs out of stock" if oos_share else "")
              + (f"; {fest['name']} in {fest['days_to_go']} days (call from 50% of cycle)" if fest else ""))
    return {"retailer_id": r.retailer_id, "call": call, "score": score, "reason": reason, "window": r.calling_window,
            "channel": channel, "festival": fest["name"] if fest else None}
