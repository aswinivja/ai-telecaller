"""FastAPI server: call API + the browser voice console.
 
Run:  uvicorn app.server:app --reload   then open http://localhost:8000 in Chrome.
"""
from __future__ import annotations
 
import os
from pathlib import Path
 
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
 
ROOT = Path(__file__).resolve().parent.parent
 
 
def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
 
 
_load_env(ROOT / ".env")
 
from . import data as data_mod, recommender  # noqa: E402
from .agent import Agent, make_client  # noqa: E402
from .engine import CallSession  # noqa: E402
 
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
DS = data_mod.load(DATA_DIR)
CALLS: dict[str, Agent] = {}
 
app = FastAPI(title="Marico AI Telecaller")
app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")
 
 
@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")
 
 
@app.get("/api/health")
def health():
    return {"products": len(DS.products), "retailers": len(DS.retailers),
            "history_rows": sum(len(v) for v in DS.history.values()), "stock_rows": len(DS.stock),
            "missing_tables": DS.missing, **_llm_info()}
 
 
def _llm_info() -> dict:
    if os.getenv("LLM_PROVIDER", "").strip().lower() == "anthropic":
        return {"llm_model": os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5"),
                "llm_key_set": bool(os.getenv("ANTHROPIC_API_KEY"))}
    return {"llm_model": os.getenv("LLM_MODEL", "gemini-2.5-flash"), "llm_key_set": bool(os.getenv("LLM_API_KEY"))}
 
 
@app.get("/api/retailers")
def retailers():
    out = []
    for r in DS.retailers.values():
        pr = recommender.call_priority(DS, r)
        out.append({"id": r.retailer_id, "name": r.name, "owner": r.owner, "city": r.city, "language": r.language,
                    "do_not_call": r.do_not_call, "call_today": pr.get("call"), "score": pr.get("score", 0),
                    "reason": pr.get("reason"), "window": r.calling_window})
    out.sort(key=lambda x: (not x["call_today"], -(x["score"] or 0)))
    return out
 
 
class StartReq(BaseModel):
    retailer_id: str
    language: str | None = None
 
 
class SayReq(BaseModel):
    text: str
    confidence: float | None = None
 
 
def _payload(agent: Agent, reply: str, since: int) -> dict:
    return {"call_id": agent.session.call_id, "reply": reply, "language": agent.session.language,
            "lang_code": agent.lang_code, "state": agent.session.snapshot(), "tools": agent.trace[since:]}
 
 
@app.post("/api/calls")
def start_call(req: StartReq):
    r = DS.retailers.get(req.retailer_id)
    if not r:
        raise HTTPException(404, "Unknown retailer")
    if r.do_not_call:
        raise HTTPException(409, f"{r.name} is flagged do-not-call; the dialler will not place this call.")
    if not _llm_info()["llm_key_set"]:
        raise HTTPException(500, "API key is not set. Copy .env.example to .env and add your key.")
    session = CallSession(DS, r, language=req.language or "")
    agent = Agent(session, make_client())
    CALLS[session.call_id] = agent
    reply = _llm_call(agent.start)
    return _payload(agent, reply, 0)
 
 
@app.post("/api/calls/{call_id}/say")
def say(call_id: str, req: SayReq):
    agent = CALLS.get(call_id)
    if not agent:
        raise HTTPException(404, "Unknown call")
    n = len(agent.trace)
    reply = _llm_call(agent.hear, req.text, req.confidence)
    return _payload(agent, reply, n)
 
 
def _llm_call(fn, *args):
    """Surface LLM/API errors (bad key, quota, model name...) to the browser instead of a bare 500."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        body = getattr(e, "body", None)
        msg = (str(e) + (f" | {body}" if body else "")).replace("\n", " ")[:600]
        print("[llm] error body:", body, flush=True)
        raise HTTPException(502, f"LLM error ({type(e).__name__}): {msg}") from e
 
 
@app.post("/api/calls/{call_id}/end")
def end(call_id: str):
    agent = CALLS.get(call_id)
    if not agent:
        raise HTTPException(404, "Unknown call")
    if agent.session.status == "in_progress" or not any(t["tool"] == "end_call" for t in agent.trace):
        agent.session.end_call("hung_up" if agent.session.status == "in_progress" else agent.session.status)
    return {"state": agent.session.snapshot()}
 