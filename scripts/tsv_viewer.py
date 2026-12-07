#!/usr/bin/env python3
"""Turn example_data_llm.tsv into a single-file, browsable HTML viewer.

A "glossary" column, written by annotate.py from the Rickmers-Linie glossary, is
rendered as a "Terms in this message" card and is searchable along with the rest.

Usage:  python tsv_viewer.py [input.tsv] [output.html]   (default output: output/<input>.html)
"""
import csv, json, sys, html, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
src = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "example_data_llm.tsv"
out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "output" / (src.stem + ".html")

csv.field_size_limit(10**9)

records = []
with src.open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        try:
            parsed = json.loads(row["parsed_result"]) if row["parsed_result"] else None
        except json.JSONDecodeError:
            parsed = {"_raw": row["parsed_result"]}
        rec = {
            "id": row["id"].strip('"'),
            "source": row["source"],
            "medium": row["medium"],
            "created_at": row["created_at"],
            "created_by": row["created_by"],
            "category": row["category"],
            "text": row["text"],
            "parsed": parsed,
        }
        # prompt_text is identical to text in ~95% of rows; only keep it when it differs
        if row["prompt_text"] != row["text"]:
            rec["prompt_text"] = row["prompt_text"]
        # "TERM = meaning | TERM = meaning" from annotate.py, if it was run with
        # the glossary layer on
        if row.get("glossary"):
            rec["terms"] = [t.split(" = ", 1) for t in row["glossary"].split(" | ")
                            if " = " in t]
        records.append(rec)

payload = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  :root{--bg:#fbfbfa;--panel:#fff;--line:#e3e2df;--ink:#22201d;--muted:#78736c;--accent:#2f6f4f;--chip:#efeeea}
  @media (prefers-color-scheme:dark){:root{--bg:#16151a;--panel:#1e1d23;--line:#33323a;--ink:#e8e6e3;--muted:#9b968f;--accent:#7fc8a0;--chip:#2a2930}}
  *{box-sizing:border-box}
  body{margin:0;height:100vh;display:flex;flex-direction:column;background:var(--bg);color:var(--ink);
       font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif}
  header{padding:10px 14px;border-bottom:1px solid var(--line);display:flex;gap:8px;align-items:center;flex-wrap:wrap;background:var(--panel)}
  header h1{font-size:14px;margin:0 12px 0 0;font-weight:600}
  input,select{font:inherit;padding:6px 9px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink)}
  #q{flex:1;min-width:200px}
  #count{color:var(--muted);font-size:12px;margin-left:auto}
  main{flex:1;display:grid;grid-template-columns:340px 1fr;min-height:0}
  #list{overflow-y:auto;border-right:1px solid var(--line);background:var(--panel)}
  .row{padding:9px 12px;border-bottom:1px solid var(--line);cursor:pointer}
  .row:hover{background:var(--chip)}
  .row.sel{background:var(--chip);box-shadow:inset 3px 0 0 var(--accent)}
  .row .top{display:flex;gap:6px;align-items:center;font-size:11px;color:var(--muted)}
  .row .snip{margin-top:3px;font-size:12px;color:var(--ink);opacity:.85;
             display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
  .tag{font-size:10px;letter-spacing:.04em;padding:1px 6px;border-radius:999px;background:var(--chip);border:1px solid var(--line)}
  #detail{overflow-y:auto;padding:18px 22px}
  #detail h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:22px 0 8px;font-weight:600}
  #detail h2:first-child{margin-top:0}
  .meta{display:grid;grid-template-columns:120px 1fr;gap:2px 14px;font-size:13px}
  .meta dt{color:var(--muted)}
  .meta dd{margin:0;word-break:break-word}
  pre.body{white-space:pre-wrap;word-break:break-word;background:var(--panel);border:1px solid var(--line);
           border-radius:8px;padding:14px;font:13px/1.55 ui-monospace,Consolas,monospace;margin:0}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin-bottom:10px}
  .card h3{margin:0 0 8px;font-size:12px;color:var(--accent);letter-spacing:.04em}
  table{border-collapse:collapse;width:100%;font-size:13px}
  td{padding:3px 8px 3px 0;vertical-align:top;border-bottom:1px solid var(--line)}
  td.k{color:var(--muted);width:180px;white-space:nowrap}
  td.term{color:var(--accent);font-weight:600;white-space:normal;width:150px}
  .null{color:var(--muted);opacity:.55}
  mark{background:#ffe08a;color:#000}
  .empty{color:var(--muted);padding:40px;text-align:center}
  @media (max-width:820px){main{grid-template-columns:1fr;grid-template-rows:220px 1fr}
    #list{border-right:0;border-bottom:1px solid var(--line)}}
</style></head><body>
<header>
  <h1>__TITLE__</h1>
  <input id="q" placeholder="Search text, sender, commodity, area...">
  <select id="cat"><option value="">All categories</option></select>
  <select id="med"><option value="">All media</option></select>
  <span id="count"></span>
</header>
<main><div id="list"></div><div id="detail" class="empty">Select a message on the left.</div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('data').textContent);
DATA.forEach(r => r._hay = [r.source, r.created_by, r.category, r.text,
  JSON.stringify(r.parsed), (r.terms || []).map(t => t[0]).join(' ')].join(' ').toLowerCase());
const $ = s => document.querySelector(s);
const uniq = k => [...new Set(DATA.map(r => r[k]))].sort();
for (const [sel, key] of [['#cat','category'], ['#med','medium']])
  uniq(key).forEach(v => $(sel).add(new Option(v, v)));

let view = [], sel = null;
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const hl = (s, q) => !q ? esc(s)
  : esc(s).replace(new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'gi'), m => '<mark>' + m + '</mark>');

function render() {
  const q = $('#q').value.trim().toLowerCase(), cat = $('#cat').value, med = $('#med').value;
  view = DATA.filter(r => (!cat || r.category === cat) && (!med || r.medium === med) && (!q || r._hay.includes(q)));
  $('#count').textContent = view.length + ' / ' + DATA.length + ' messages';
  $('#list').innerHTML = view.map((r, i) =>
    `<div class="row${r === sel ? ' sel' : ''}" data-i="${i}">
       <div class="top"><span class="tag">${esc(r.category)}</span>
         <span>${esc(r.created_at.slice(0, 16).replace('T', ' '))}</span></div>
       <div class="snip"><b>${esc(r.created_by)}</b> &mdash; ${esc(r.text.replace(/\s+/g, ' ').slice(0, 160))}</div>
     </div>`).join('') || '<div class="empty">No matches.</div>';
  if (view.length && !view.includes(sel)) show(view[0]);
}

function kv(obj) {
  return '<table>' + Object.entries(obj).map(([k, v]) => {
    let cell;
    if (v === null || v === '') cell = '<span class="null">&mdash;</span>';
    else if (Array.isArray(v)) cell = esc(v.join(', '));
    else if (typeof v === 'object') cell = kv(v);
    else cell = esc(v);
    return `<tr><td class="k">${esc(k)}</td><td>${cell}</td></tr>`;
  }).join('') + '</table>';
}

function show(r) {
  sel = r;
  const q = $('#q').value.trim();
  const p = r.parsed;
  const cards = !p ? '<div class="null">no parsed result</div>'
    : (Array.isArray(p) ? p : [p]).map((o, i) =>
        `<div class="card"><h3>${esc(r.category)} #${i + 1}</h3>${kv(o)}</div>`).join('');
  $('#detail').className = '';
  $('#detail').innerHTML = `
    <h2>Message</h2>
    <dl class="meta">
      <dt>from</dt><dd>${esc(r.created_by)}</dd>
      <dt>to</dt><dd>${esc(r.source)}</dd>
      <dt>received</dt><dd>${esc(r.created_at.replace('T', ' ').replace('Z', ' UTC'))}</dd>
      <dt>medium</dt><dd>${esc(r.medium)}</dd>
      <dt>id</dt><dd>${esc(r.id)}</dd>
    </dl>
    <h2>Original text</h2><pre class="body">${hl(r.text.trim(), q)}</pre>
    ${r.prompt_text ? '<h2>Prompt text (differs)</h2><pre class="body">' + hl(r.prompt_text.trim(), q) + '</pre>' : ''}
    <h2>Parsed result</h2>${cards}
    ${r.terms ? '<h2>Terms in this message</h2><div class="card"><table>' +
      r.terms.map(([t, d]) => `<tr><td class="k term">${esc(t)}</td><td>${esc(d)}</td></tr>`).join('') +
      '</table></div>' : ''}`;
  document.querySelectorAll('.row').forEach(e => e.classList.toggle('sel', view[e.dataset.i] === r));
  $('#detail').scrollTop = 0;
}

$('#list').addEventListener('click', e => {
  const row = e.target.closest('.row');
  if (row) show(view[row.dataset.i]);
});
['#q', '#cat', '#med'].forEach(s => $(s).addEventListener('input', render));
render();
</script></body></html>
"""

out.write_text(
    TEMPLATE.replace("__DATA__", payload).replace("__TITLE__", html.escape(src.name)),
    encoding="utf-8",
)
print(f"{len(records)} records -> {out}  ({out.stat().st_size/1e6:.1f} MB)")
