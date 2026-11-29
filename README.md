# Marico AI Telecaller: an AI sales agent for General Trade

A working prototype of an outbound voice agent that phones a kirana retailer, works out what they need, recommends products, takes the order in their language and sends a structured order to the distributor.

**Core idea:** the language model only *talks*. Every fact and rule (identity, stock, price, units, read-back, confirmation, escalation) lives in a deterministic order engine that the model can reach only through tools. The agent can sound natural in Hindi, Tamil or English, and it still cannot invent a price, exceed stock or place an unconfirmed order.

## Run it (Mac / Windows / Linux, about 5 minutes)

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then paste a free Gemini API key from https://aistudio.google.com/apikey (or switch to Claude: LLM_PROVIDER=anthropic)
uvicorn app.server:app --reload
```

Open **http://localhost:8000 in Google Chrome** and allow the microphone. Then:

1. Pick a retailer from today's call list.
2. Press **Call retailer**. The agent speaks first, and you play the shopkeeper.
3. Talk, or type if you prefer.

The right-hand panel shows the live order, events (callbacks, complaints, escalations) and the final order JSON.

## Architecture

```
 Chrome (retailer side)                     Python server (FastAPI)
 ┌──────────────────────┐   text + conf   ┌─────────────────────────────────────────┐
 │ Speech-to-text        │ ─────────────▶ │ Agent (LLM, function calling)           │
 │ (Web Speech API,      │                 │   system prompt: persona, call flow,    │
 │  hi-IN, ta-IN, en-IN…)│                 │   language, hard rules                  │
 │ Text-to-speech        │ ◀───────────── │        │ tool calls                     │
 │ Live order panel      │  reply + state  │        ▼                                │
 └──────────────────────┘                 │ Order engine (deterministic)            │
                                          │   identity gate · stock check · units   │
                                          │   order state + versioned read-back     │
                                          │   callbacks · complaints · escalation   │
                                          │        │                                │
                                          │ Recommender      Data layer (Excel/CSV) │
                                          │   when to call     retailers, SKUs,     │
                                          │   what / how much  history, inventory   │
                                          │   cross-sell                             │
                                          └────────┬────────────────────────────────┘
                                                   ▼
                          outputs/orders.jsonl (distributor OMS feed), callbacks, complaints,
                          escalations, insights, do_not_call, calls
```

| Layer | Prototype | Production path |
|---|---|---|
| Telephony | Browser (simulated call) | SIP/PSTN via Exotel / Twilio / Plivo, consented numbers |
| Speech-to-text | Chrome Web Speech API | Streaming ASR tuned for Indian languages (e.g. AI4Bharat IndicConformer, Sarvam, Google Chirp) |
| Text-to-speech | Chrome voices | Neural Indic TTS with a consistent brand voice |
| Language model | Gemini (free key) through an OpenAI-compatible API, or Claude via the official Anthropic SDK; switched in `.env` | Same interface; route by language and cost; small fine-tuned model for high volume |
| Business logic | `app/engine.py`, `app/recommender.py` | Same rules as services, plus a pricing/scheme engine |
| Data | Supplied Excel | Distributor DMS/OMS APIs, real-time stock |

## Business logic (how the agent decides)

| Question | Rule | Code |
|---|---|---|
| **When to call** | Skip do-not-call. Call when days since last order ≥ 80% of the retailer's purchase cycle, or ≥ 50% in the 30 days before a festival in their state. Rank by due-ness × typical order value, lowered when their usual SKUs are out of stock. Call inside the preferred window. Odia and Assamese shops go straight to a human rep who speaks the language. | `recommender.call_priority`, `scripts/call_planner.py` |
| **What to recommend** | SKUs the retailer already buys, ranked by how overdue they are × value. Never offer an out-of-stock SKU. If out of stock: the same brand in another pack size first; another brand in the same category only if that is declined. | `recommender.replenishment`, `recommender.alternatives` |
| **How much** | `round((last order qty + avg monthly qty × cycle days / 30) / 2)`: habit blended with run-rate, capped at distributor stock. Shown only as a reference; the retailer decides. | `recommender.suggested_qty` |
| **When to cross-sell** | Once per call, after the main items, never on a call with a complaint. First choice: a product of the **same brand that goes with what they buy** and that the shop has never stocked (Parachute oil → Parachute Hair Cream, Saffola Gold → Saffola Oats). Otherwise the opportunity flagged in the data. Festival offers are quoted only from the scheme table. | `recommender.cross_sell`, `policy.COMPLEMENTS`, `policy.FESTIVALS` |
| **When to escalate** | **Human in the loop, with consent**: the agent offers a human rep when the retailer asks for one, seems reluctant to talk to an AI, uses harsh or angry words, can't be understood twice, complains, or speaks a language the AI can't serve. It always asks "Shall I connect you to our sales representative?" and hands over only on yes (the engine refuses a handover without the retailer's answer). Orders above 2× the shop's typical value are confirmed and then double-checked by a rep before dispatch. | `engine.escalate_to_human`, `note_not_understood`, `policy.py` |
| **Units** | "10 boxes" from a retail shop: the agent confirms "10 pieces, right?". From a wholesaler, or if they really mean boxes: it asks the box size. It never guesses. | `engine.set_item` |

All thresholds and tables are in `app/policy.py`. The festival calendar, offers and rep roster there are **illustrative** stand-ins (kept in code, separate from Marico's data file, which is used unchanged) for Marico's trade-scheme calendar and team roster. Set `BUSINESS_DATE=2026-12-20` to demo a festival run-up.

## Reliability: the 19 supplied call scenarios

`python tests/test_engine_scenarios.py` checks each scenario's pass criterion against the engine, without an LLM. **32/32 pass**: the 19 scenarios, plus litre/pack conversion, full-workbook loading, and one test for each design rule (same-brand add-on, out-of-stock order, boxes, human handover triggers, large orders, language routing, festival calls).

| Scenario | How it is guaranteed |
|---|---|
| CS03 out of stock, CS13 over stock | `set_item` refuses; returns available qty and in-stock alternatives |
| CS04, CS17 changes and corrections | Quantities are *set*, not appended; the order is versioned, and `confirm_order` fails unless the **current** version was read back |
| CS07 boxes, litres | No case size in the data → must ask for pieces; litres/kg converted only when it divides exactly |
| CS11, CS18 unclear quantity or speech | Engine accepts only whole positive numbers; low-confidence speech is flagged to the model |
| CS12 "Parachute small bottle" | Search returns `ambiguous`, so the model must ask the pack size |
| CS15 wrong person | Purchase history is locked until identity is confirmed |
| CS02, CS06, CS08, CS10, CS16, CS19 | Callback / complaint + escalation / discount log / human hand-off / do-not-call / market insight records |

`python scripts/run_scenarios.py` runs the **real agent** against a simulated retailer (a second LLM playing each scenario's persona). It judges pass/fail from engine state and writes `docs/scenario_report.md` with full transcripts.

## Repository map

```
app/data.py         loads the workbook(s); recognises tables by columns
app/catalog.py      product search, pack sizes, unit conversion
app/recommender.py  when to call, what/how much to recommend, cross-sell, alternatives
app/engine.py       call/order state machine + structured outputs
app/policy.py       design choices: thresholds, same-brand add-ons, festival offers, language reps
app/tools.py        function-calling schemas exposed to the LLM
app/agent.py        persona/system prompt and the tool-calling loop
app/server.py       FastAPI API + serves the voice console
app/static/         browser voice console (speech in/out, live order)
scripts/            call_planner.py, run_scenarios.py
tests/              engine scenario tests
```

## Data

Put the Marico workbook(s) in `data/`. Tables are recognised by their columns, so one workbook or one file per sheet both work.

> `data/Marico_Synthetic_Data_Final_Excel_Data.xlsx` is Marico's synthetic data pack (100 retailers, 20 SKUs, 1,000 purchase-history rows, 10 distributors' stock, preferences, 19 call scenarios). Tables are recognised by their columns, so the same data also loads as separate CSV/XLSX files per table. All records are fictional.

All data is synthetic. No real calls are placed.
