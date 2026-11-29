// Browser voice console: Chrome Web Speech API for speech-to-text and text-to-speech.
const $ = (id) => document.getElementById(id);
let callId = null, langCode = "hi-IN", retailers = [], busy = false, closed = false;

const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let rec = null, listening = false;

async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

function add(cls, text) {
  const d = document.createElement("div");
  d.className = cls.startsWith("tool") ? cls : "msg " + cls;
  if (cls === "sys") d.className = "sys";
  d.textContent = text;
  $("log").appendChild(d);
  $("log").scrollTop = 1e9;
}

function showTools(tools) {
  for (const t of tools || []) {
    const r = t.result || {};
    const brief = r.ok === false ? `✗ ${r.error}: ${r.message || ""}` : "✓";
    add("tool" + (r.ok === false ? " tool err" : ""), `⚙ ${t.tool}(${JSON.stringify(t.args)}) ${brief}`);
  }
}

function render(state) {
  $("status").textContent = state.status;
  $("status").className = "pill" + (state.status === "order_confirmed" ? " ok" : state.status === "in_progress" ? "" : " bad");
  $("lines").innerHTML = (state.draft || []).map(l =>
    `<tr><td>${l.label}</td><td class="num">${l.qty}</td><td class="num">${l.value_inr.toFixed(2)}</td></tr>`).join("");
  $("total").textContent = (state.total_inr || 0).toFixed(2);
  $("readback").textContent = state.draft?.length ? (state.read_back_current ? "✓ Current order has been read back" : "Order not yet read back in its current form") : "";
  $("events").innerHTML = (state.events || []).length
    ? state.events.map(e => `• <b>${e.type}</b> ${e.when || e.reason || e.description || e.insight || e.request || ""}`).join("<br>") : "None";
  $("order").textContent = state.order ? JSON.stringify(state.order, null, 2) : "Not confirmed yet";
  closed = state.status !== "in_progress";
}

function pickVoice(code) {
  const vs = speechSynthesis.getVoices();
  return vs.find(v => v.lang === code) || vs.find(v => v.lang.startsWith(code.split("-")[0])) || null;
}

function speak(text) {
  return new Promise((resolve) => {
    if (!$("speak").checked || !text) return resolve();
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = langCode;
    const v = pickVoice(langCode);
    if (v) u.voice = v; else add("sys", `(No ${langCode} voice installed in this browser; showing text only)`);
    u.rate = 1.0;
    u.onend = resolve; u.onerror = resolve;
    speechSynthesis.speak(u);
  });
}

async function agentSaid(res) {
  showTools(res.tools);
  langCode = res.lang_code; $("lang").textContent = `${res.language} · ${langCode}`;
  if (res.reply) add("agent", res.reply);
  render(res.state);
  await speak(res.reply);
  if (!closed && $("handsFree").checked) listen();
  if (closed) { add("sys", `Call ended: ${res.state.status}`); setCallUI(false); }
}

async function send(text, confidence) {
  if (!callId || busy || !text.trim()) return;
  busy = true;
  add("retailer", text + (confidence != null && confidence < 0.6 ? `  (ASR conf ${confidence.toFixed(2)})` : ""));
  try { await agentSaid(await api(`/api/calls/${callId}/say`, { text, confidence })); }
  catch (e) { add("sys", "Error: " + e.message); }
  busy = false;
}

function listen() {
  if (!SR) { add("sys", "Speech recognition not available: use Chrome, or type."); return; }
  if (listening) { rec.stop(); return; }
  rec = new SR(); rec.lang = langCode; rec.interimResults = true; rec.maxAlternatives = 1;
  rec.onstart = () => { listening = true; $("mic").classList.add("listening"); };
  rec.onresult = (ev) => {
    const r = ev.results[ev.results.length - 1];
    $("interim").textContent = r[0].transcript;
    if (r.isFinal) { $("interim").textContent = ""; send(r[0].transcript, r[0].confidence || null); }
  };
  rec.onerror = (e) => { if (e.error !== "no-speech") add("sys", "Mic: " + e.error); };
  rec.onend = () => { listening = false; $("mic").classList.remove("listening"); };
  rec.start();
}

function setCallUI(active) {
  $("callBtn").disabled = active; $("hangBtn").disabled = !active; $("retailer").disabled = active;
}

async function startCall() {
  const id = $("retailer").value; if (!id) return;
  $("log").innerHTML = ""; closed = false;
  add("sys", `Dialling ${id}… (simulated call)`);
  setCallUI(true);
  try {
    const res = await api("/api/calls", { retailer_id: id, language: $("langOverride").value || null });
    callId = res.call_id;
    await agentSaid(res);
  } catch (e) { add("sys", "Cannot call: " + e.message); setCallUI(false); }
}

async function hangUp() {
  if (rec && listening) rec.stop();
  speechSynthesis.cancel();
  if (callId) { const r = await api(`/api/calls/${callId}/end`, {}); render(r.state); }
  add("sys", "Call ended."); setCallUI(false); callId = null;
}

function showRetailer() {
  const r = retailers.find(x => x.id === $("retailer").value); if (!r) return;
  $("retailerInfo").innerHTML = `<b>${r.name}</b>${r.owner ? " · " + r.owner : ""}<br>${r.city || ""} · ${r.language} · window ${r.window || "-"}<br>` +
    (r.do_not_call ? `<span class="pill bad">Do-not-call</span>` : r.call_today ? `<span class="pill ok">Call today</span>` : `<span class="pill">Not due</span>`) +
    `<br><span class="muted">${r.reason || ""}</span>`;
}

async function init() {
  const h = await api("/api/health");
  $("health").textContent = `${h.retailers} retailers · ${h.products} SKUs · ${h.llm_model}` + (h.missing_tables.length ? ` · missing: ${h.missing_tables.join(", ")}` : "");
  if (h.missing_tables.length || !h.llm_key_set) $("health").className = "pill bad";
  retailers = await api("/api/retailers");
  $("retailer").innerHTML = retailers.map(r =>
    `<option value="${r.id}">${r.do_not_call ? "⛔ " : r.call_today ? "● " : "○ "}${r.id} ${r.name} (${r.language})</option>`).join("");
  $("retailer").onchange = showRetailer;
  $("callBtn").onclick = startCall; $("hangBtn").onclick = hangUp;
  $("mic").onclick = listen;
  $("send").onclick = () => { send($("text").value); $("text").value = ""; };
  $("text").onkeydown = (e) => { if (e.key === "Enter") { send($("text").value); $("text").value = ""; } };
  speechSynthesis.getVoices();
}
init();
