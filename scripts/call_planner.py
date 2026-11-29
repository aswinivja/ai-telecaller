"""Business logic 'when to call': build today's prioritised outbound call list.

Rule: skip do-not-call; call when days since the last order >= 80% of the
retailer's purchase cycle (50% in the 30 days before a festival in their state); rank by due-ness x typical order value, discounted
when many of the retailer's usual SKUs are out of stock at their distributor;
schedule inside the retailer's preferred calling window. Odia/Assamese shops are routed
to a human rep who speaks the language.
Usage: python scripts/call_planner.py  -> outputs/call_plan.csv
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import data, recommender  # noqa: E402

ds = data.load(ROOT / "data")
rows = []
for r in ds.retailers.values():
    pr = recommender.call_priority(ds, r)
    top = recommender.replenishment(ds, r, top=2) if pr.get("call") else []
    rows.append({"retailer_id": r.retailer_id, "name": r.name, "language": r.language, "distributor_id": r.distributor_id,
                 "call_today": pr.get("call"), "channel": pr.get("channel", ""), "festival": pr.get("festival") or "", "priority_score": pr.get("score", 0), "calling_window": r.calling_window,
                 "reason": pr["reason"], "lead_skus": "; ".join(f"{x.label} x{x.suggested_qty}" for x in top if x.available > 0)})
rows.sort(key=lambda x: (not x["call_today"], -(x["priority_score"] or 0)))
out = ROOT / "outputs" / "call_plan.csv"
out.parent.mkdir(exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
n = sum(1 for x in rows if x["call_today"])
print(f"{n} of {len(rows)} retailers due today ({sum(1 for r in ds.retailers.values() if r.do_not_call)} do-not-call excluded). Wrote {out}")
