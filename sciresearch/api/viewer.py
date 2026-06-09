"""The single-page trace viewer (HTML/JS) served at ``/``. Kept as a string to avoid
static-file packaging. It holds a multi-turn conversation: each turn streams the agent's live
trajectory over SSE and the server keeps per-session memory, so follow-ups resolve references."""

VIEWER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>SciResearch-Agent · live</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background:#0d1117;
         color:#c9d1d9; margin:0; padding:24px; max-width:1000px; }
  h1 { font-size:18px; color:#58a6ff; margin:0 0 4px; }
  .sub { color:#8b949e; font-size:12px; margin-bottom:16px; }
  #bar { display:flex; gap:8px; margin-bottom:12px; align-items:center; flex-wrap:wrap; }
  #q { flex:1; min-width:280px; padding:10px; background:#161b22; border:1px solid #30363d;
       color:#c9d1d9; border-radius:6px; font:inherit; }
  button { padding:10px 16px; background:#238636; color:white; border:0; border-radius:6px;
           cursor:pointer; font:inherit; }
  button.ghost { background:#21262d; border:1px solid #30363d; }
  button:disabled { background:#30363d; cursor:not-allowed; }
  select { padding:9px; background:#161b22; border:1px solid #30363d; color:#c9d1d9;
           border-radius:6px; font:inherit; max-width:280px; }
  label { font-size:13px; color:#8b949e; user-select:none; }
  .turn { margin:14px 0; border:1px solid #30363d; border-radius:8px; overflow:hidden; }
  .you { background:#161b22; padding:10px 12px; color:#79c0ff; border-bottom:1px solid #30363d; }
  .timeline { padding:8px 12px; background:#0d1117; }
  .ev { padding:3px 6px; border-left:3px solid #30363d; margin:3px 0; white-space:pre-wrap;
        font-size:12.5px; line-height:1.45; }
  .step { border-color:#58a6ff; color:#79c0ff; }
  .tool_call { border-color:#d29922; }
  .observation { border-color:#3fb950; }
  .plan, .subagent_start, .subagent_done, .synthesize { border-color:#bc8cff; color:#d2a8ff; }
  .loop_guard, .force_finish, .error { border-color:#f85149; color:#ff7b72; }
  .done { border-color:#a371f7; color:#d2a8ff; }
  .report { padding:12px; background:#161b22; white-space:pre-wrap; font-size:13px;
            border-top:1px solid #30363d; }
</style>
</head>
<body>
  <h1>SciResearch-Agent — watch it research</h1>
  <div class="sub">Multi-turn session with memory — follow-ups like "compare that with X" work.</div>
  <div id="bar">
    <input id="q" placeholder="Ask a research question…"
           value="What is the main contribution of LoRA?" />
    <button id="go">Ask</button>
    <button id="reset" class="ghost">New session</button>
    <label><input type="checkbox" id="multi" /> multi-agent</label>
    <select id="sessions" title="切换到已保存的会话"><option value="">— conversations —</option></select>
  </div>
  <div id="conv"></div>

<script>
const conv = document.getElementById('conv');
const go = document.getElementById('go');
const resetBtn = document.getElementById('reset');
const q = document.getElementById('q');
const multi = document.getElementById('multi');
const sessions = document.getElementById('sessions');
// Persist the session id so reopening the page (or restarting the server) resumes the same
// conversation — the server replays its memory from SQLite for this id.
function newId() { return Math.random().toString(36).slice(2); }
let sessionId = localStorage.getItem('sid');
if (!sessionId) { sessionId = newId(); localStorage.setItem('sid', sessionId); }

function add(tl, cls, text) {
  const d = document.createElement('div');
  d.className = 'ev ' + cls;
  d.textContent = text;
  tl.appendChild(d);
  window.scrollTo(0, document.body.scrollHeight);
}

function ask() {
  const question = q.value.trim();
  if (!question) return;
  go.disabled = true;

  const turn = document.createElement('div');
  turn.className = 'turn';
  turn.innerHTML = '<div class="you">you › ' + question.replace(/</g, '&lt;') +
                   '</div><div class="timeline"></div><div class="report" style="display:none"></div>';
  conv.appendChild(turn);
  const tl = turn.querySelector('.timeline');
  const rep = turn.querySelector('.report');
  q.value = '';

  const url = '/stream?session=' + sessionId + '&multi=' + (multi.checked ? 'true' : 'false') +
              '&q=' + encodeURIComponent(question);
  const es = new EventSource(url);

  es.addEventListener('start', e => add(tl, 'step', '▶ ' + JSON.parse(e.data).goal));
  es.addEventListener('plan', e => { const d = JSON.parse(e.data);
    add(tl, 'plan', '⌗ decomposed into ' + d.subquestions.length + ' sub-questions:');
    d.subquestions.forEach((s, i) => add(tl, 'plan', '   ' + (i+1) + '. ' + s)); });
  es.addEventListener('subagent_start', e => { const d = JSON.parse(e.data);
    add(tl, 'subagent_start', '  ⇉ sub-agent ' + (d.index+1) + ': ' + d.question); });
  es.addEventListener('subagent_done', e => { const d = JSON.parse(e.data);
    add(tl, 'subagent_done', '  ⇇ sub-agent ' + (d.index+1) + ' done (conf=' + d.confidence.toFixed(2) + ' steps=' + d.steps + ')'); });
  es.addEventListener('synthesize', e => add(tl, 'synthesize', '⊕ synthesizing ' + JSON.parse(e.data).n_subagents + ' sub-reports'));
  es.addEventListener('model_step', e => { const d = JSON.parse(e.data);
    add(tl, 'step', '· step ' + d.step + ' → ' + (d.tool_calls.join(', ') || '(thinking)') + '  [tok=' + d.budget.tokens + ']'); });
  es.addEventListener('tool_call', e => { const d = JSON.parse(e.data);
    add(tl, 'tool_call', '  → ' + d.tool + '  ' + JSON.stringify(d.args)); });
  es.addEventListener('observation', e => { const d = JSON.parse(e.data);
    add(tl, 'observation', '  ← ' + (d.ok ? '✓' : '✗') + ' ' + d.summary + ' (' + d.latency_ms + 'ms)'); });
  es.addEventListener('loop_guard', e => add(tl, 'loop_guard', '  ⟳ loop guard: ' + JSON.parse(e.data).tool));
  es.addEventListener('force_finish', e => add(tl, 'force_finish', '  ‖ force finish: ' + JSON.parse(e.data).reason));
  es.addEventListener('done', e => { const d = JSON.parse(e.data);
    add(tl, 'done', '■ done · confidence=' + d.confidence.toFixed(2) + ' steps=' + d.steps); });
  es.addEventListener('report', e => { const d = JSON.parse(e.data);
    rep.style.display = 'block';
    rep.textContent = d.markdown + '\\n\\n[tokens=' + d.tokens + '  est_usd=' + d.usd + ']';
    go.disabled = false; es.close(); window.scrollTo(0, document.body.scrollHeight);
    loadSessions(); });
  es.addEventListener('error', e => {
    let msg = 'stream error'; try { msg = JSON.parse(e.data).error; } catch (_) {}
    add(tl, 'error', '✗ ' + msg); go.disabled = false; es.close(); });
}

function renderPast(question, answer, confidence) {
  const turn = document.createElement('div');
  turn.className = 'turn';
  turn.innerHTML = '<div class="you">you › ' + question.replace(/</g, '&lt;') +
                   '</div><div class="report"></div>';
  turn.querySelector('.report').textContent = answer + '\\n\\n[restored · conf=' + confidence.toFixed(2) + ']';
  conv.appendChild(turn);
}

async function loadHistory() {
  try {
    const r = await fetch('/history?session=' + sessionId);
    const d = await r.json();
    if (d.turns && d.turns.length) {
      const note = document.createElement('div');
      note.className = 'sub';
      note.textContent = '↻ restored ' + d.turns.length + ' earlier turn(s) for this session';
      conv.appendChild(note);
      d.turns.forEach(t => renderPast(t.question, t.answer, t.confidence));
    }
  } catch (_) {}
}

async function loadSessions() {
  try {
    const r = await fetch('/sessions');
    const d = await r.json();
    sessions.innerHTML = '<option value="">— conversations —</option>';
    (d.sessions || []).forEach(s => {
      const o = document.createElement('option');
      o.value = s.session_id;
      o.textContent = (s.title || s.session_id).slice(0, 40) + '  (' + s.turns + ')';
      if (s.session_id === sessionId) o.selected = true;
      sessions.appendChild(o);
    });
  } catch (_) {}
}

function switchTo(id) {
  sessionId = id;
  localStorage.setItem('sid', id);
  conv.innerHTML = '';
  loadHistory();
}

go.onclick = ask;
q.addEventListener('keydown', e => { if (e.key === 'Enter') ask(); });
sessions.onchange = () => { if (sessions.value) switchTo(sessions.value); };
resetBtn.onclick = () => {            // start a fresh conversation; saved ones stay in the picker
  sessionId = newId();
  localStorage.setItem('sid', sessionId);
  conv.innerHTML = '';
  sessions.value = '';
};

loadSessions();
loadHistory();
</script>
</body>
</html>
"""
