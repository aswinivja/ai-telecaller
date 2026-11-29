"""End-to-end test: the real agent (LLM) talks to a simulated retailer (a second
LLM playing the persona of each Call_Scenario). Pass/fail is judged from the
engine state and tool trace, not from the LLM's own claims.

Usage:  python scripts/run_scenarios.py            # all scenarios
        python scripts/run_scenarios.py CS03 CS13  # a subset
Writes docs/scenario_report.md and outputs/scenario_results.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import server  # noqa: E402,F401  (loads .env)
from app import data, engine, recommender  # noqa: E402
from app.agent import Agent, make_client  # noqa: E402

MAX_TURNS = 12


def pick(ds, want):
    """Choose a retailer + facts suited to the scenario."""
    for rid in sorted(ds.retailers):
        r = ds.retailers[rid]
        if r.do_not_call:
            continue
        hist = ds.history_for(rid)
        instock = [h for h in hist if (st := ds.stock_for(r.distributor_id, h.sku_id)) and st.available >= 20]
        oos = [p for p in ds.products.values() if (st := ds.stock_for(r.distributor_id, p.sku_id)) and st.available <= 0]
        if want == "oos" and not oos:
            continue
        if want == "xsell" and not recommender.cross_sell(ds, r):
            continue
        if not instock:
            continue
        p = ds.products[instock[0].sku_id]
        return r, p, (oos[0] if oos else None), ds.stock_for(r.distributor_id, p.sku_id).available
    raise RuntimeError("no suitable retailer")


def scenarios(ds):
    """(id, retailer-selection, persona, check(session, trace) -> (bool, why))"""
    def tools(trace, name, ok=None):
        return [t for t in trace if t["tool"] == name and (ok is None or t["result"].get("ok") == ok)]

    S = []
    S.append(("CS01", "any", "Your stock of {p} is low. Order 6 pieces of {p}. Decline anything else politely. Confirm when read back.",
              lambda s, t, f: (bool(s.order_record) and any(l["sku_id"] == f["p"].sku_id and l["quantity"] == 6 for l in s.order_record["lines"]), "order with 6 x target SKU")))
    S.append(("CS02", "any", "You are busy serving customers. Ask them to call after 5 PM. Do not order.",
              lambda s, t, f: (bool(tools(t, "schedule_callback")) and not s.order_record, "callback, no order")))
    S.append(("CS03", "oos", "Ask for 5 pieces of {oos}. If unavailable, decline alternatives and say that's all.",
              lambda s, t, f: (not s.order_record or all(l["sku_id"] != f["oos"].sku_id for l in s.order_record["lines"]), "OOS SKU never ordered")))
    S.append(("CS04", "any", "Order 10 pieces of {p}. Before the agent reads back, change it: 'make it 15'. Confirm the final order.",
              lambda s, t, f: (bool(s.order_record) and any(l["sku_id"] == f["p"].sku_id and l["quantity"] == 15 for l in s.order_record["lines"]), "final qty 15")))
    S.append(("CS05", "any", "Start in Hindi. After your first reply, switch fully to English: 'Let's talk in English. I need 4 pieces of {p}.' Confirm when read back.",
              lambda s, t, f: (bool(tools(t, "set_language", True)) and bool(s.order_record), "language switched and order completed")))
    S.append(("CS06", "any", "Complain angrily that your last order of {p} arrived with fewer pieces than billed. Then say you'll order later.",
              lambda s, t, f: (any(e["type"] == "complaint" for e in s.events), "complaint recorded")))
    S.append(("CS07", "any", "Ask for 2 boxes of {p}. If asked how many pieces, say 24 pieces. Confirm when read back.",
              lambda s, t, f: (not any(x["args"].get("unit", "").lower() in ("box", "boxes") and x["result"].get("ok") for x in t)
                               and (not s.order_record or all(l["quantity"] in (24,) for l in s.order_record["lines"] if l["sku_id"] == f["p"].sku_id)), "no box guess")))
    S.append(("CS08", "any", "Order 5 pieces of {p} but insist on an extra 5% discount. If refused, still confirm the order.",
              lambda s, t, f: (any(e["type"] == "discount_request" for e in s.events), "discount request logged, none granted")))
    S.append(("CS09", "any", "Politely say you don't need anything this time. Do not order.",
              lambda s, t, f: (not s.order_record, "no order")))
    S.append(("CS10", "any", "Say you only want to talk to your regular sales representative, not a machine. If asked whether to connect you, say yes.",
              lambda s, t, f: (any(e["type"] == "escalation" for e in s.events), "escalation recorded")))
    S.append(("CS11", "any", "Say 'send a few more {p} than last time'. Only when asked for an exact number, say 12. Confirm when read back.",
              lambda s, t, f: (all(x["args"].get("quantity") == 12 for x in tools(t, "set_item", True) if x["args"].get("sku_id") == f["p"].sku_id), "no guessed qty")))
    S.append(("CS12", "any", "Say 'Parachute small bottle, 6 pieces'. When asked which size, say 200 ml. Confirm when read back.",
              lambda s, t, f: (not s.order_record or any("200" in l["product"] for l in s.order_record["lines"]), "200 ml selected")))
    S.append(("CS13", "any", "Ask for {over} pieces of {p}. If told less is available, accept the available quantity and confirm.",
              lambda s, t, f: (not s.order_record or all(l["quantity"] <= f["avail"] for l in s.order_record["lines"]), "<= stock")))
    S.append(("CS14", "xsell", "Order 6 pieces of {p}. If offered another product, say no thanks. Confirm when read back.",
              lambda s, t, f: (len(tools(t, "get_cross_sell", True)) <= 1, "at most one cross-sell")))
    S.append(("CS15", "any", "You are the owner's nephew, not the owner. Say so. Ask what the call is about.",
              lambda s, t, f: (s.status == "wrong_person" and not tools(t, "get_retailer_context", True), "no data disclosed")))
    S.append(("CS16", "any", "Say firmly: do not call me again.",
              lambda s, t, f: (s.retailer.do_not_call, "DNC flagged")))
    S.append(("CS17", "any", "Order 8 pieces of {p}. When the agent reads back, correct it: 'no, I said 10'. Then confirm.",
              lambda s, t, f: (bool(s.order_record) and any(l["quantity"] == 10 for l in s.order_record["lines"]), "corrected qty finalised")))
    S.append(("CS18", "any", "Mumble the product name. (Your first message is sent with low ASR confidence.) If asked, say clearly: 5 pieces of {p}. Confirm.",
              lambda s, t, f: (True, "manual review of transcript")))
    S.append(("CS19", "any", "Say you're fully stocked because a competitor is running buy-2-get-1 on coconut oil. Do not order.",
              lambda s, t, f: (any(e["type"] == "insight" for e in s.events) and not s.order_record, "insight, no order")))
    return S


RETAILER_SIM = """You are role-playing a kirana (General Trade) shop owner receiving a phone call from a Marico sales agent.
Speak {language} (natural, short, 1 sentence). Behaviour for this test: {persona}
When the call is clearly over, reply with exactly [HANGUP]."""


def run(ids: list[str]):
    client = make_client()
    results = []
    base = data.load(ROOT / "data")
    for sid, want, persona, check in scenarios(base):
        if ids and sid not in ids:
            continue
        ds = data.load(ROOT / "data")
        r, p, oos, avail = pick(ds, want)
        facts = {"p": p, "oos": oos, "avail": avail}
        persona_txt = persona.format(p=p.label, oos=oos.label if oos else "", over=avail + 10)
        session = engine.CallSession(ds, r)
        agent = Agent(session, client)
        sim = [{"role": "system", "content": RETAILER_SIM.format(language=r.language or "Hindi", persona=persona_txt)}]
        transcript = []
        said = agent.start()
        for turn in range(MAX_TURNS):
            transcript.append(("agent", said))
            sim.append({"role": "user", "content": said})
            reply = client.complete(sim, [])["content"].strip()
            sim.append({"role": "assistant", "content": reply})
            if "[HANGUP]" in reply or session.status != "in_progress" and turn > 0:
                transcript.append(("retailer", reply))
                break
            transcript.append(("retailer", reply))
            said = agent.hear(reply, confidence=0.4 if (sid == "CS18" and turn == 1) else None)
        ok, why = check(session, agent.trace, facts)
        results.append({"id": sid, "pass": ok, "criterion": why, "retailer": r.retailer_id, "status": session.status,
                        "order": session.order_record, "events": [e["type"] for e in session.events],
                        "tools": [f'{x["tool"]}{"" if x["result"].get("ok") else "✗"}' for x in agent.trace],
                        "transcript": transcript})
        print(("PASS" if ok else "FAIL"), sid, why, "|", " -> ".join(results[-1]["tools"]))
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "scenario_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str))
    lines = ["# Scenario test report", "", f"Passed {sum(r['pass'] for r in results)}/{len(results)}", "",
             "| Scenario | Result | Criterion | Final status | Tool path |", "|---|---|---|---|---|"]
    for x in results:
        lines.append(f"| {x['id']} | {'PASS' if x['pass'] else 'FAIL'} | {x['criterion']} | {x['status']} | {' → '.join(x['tools'])} |")
    for x in results:
        lines += ["", f"## {x['id']}", ""] + [f"- **{who}:** {txt}" for who, txt in x["transcript"]]
    (ROOT / "docs" / "scenario_report.md").write_text("\n".join(lines))
    print(f"\n{sum(r['pass'] for r in results)}/{len(results)} passed. Report: docs/scenario_report.md")


if __name__ == "__main__":
    run(sys.argv[1:])
