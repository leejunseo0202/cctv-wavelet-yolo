"""Status page for the GPU server, in Korean (standard library + PyYAML).

    python scripts/status_page.py --port 8384
    python scripts/status_page.py --once > page.html      # render once

Shows the whole experiment sequence from configs/pipeline.yaml: every stage and
step with its state and percentage, and per step a [내용] button (what is done,
why, what it decides) and a [결과] button (result tables / figures, sweep
progress, per-epoch validation metrics of every run). The side column shows auto-stop, server load, recent training runs
and the newest log. States are derived from result files and running
processes, so the page needs no bookkeeping. Opened panels and the scroll
position survive the 30 s auto-refresh. The page only reads files; nothing on
it can change the server. Expose it through the instance portal (token auth),
never on an open port.
"""

import argparse
import csv
import glob
import html
import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KST = timezone(timedelta(hours=9))
SERVE_DIRS = ("results",)  # files under these folders can be fetched by the page (figures)
REFRESH_S = 30
CSS = """
:root{color-scheme:light dark;--bg:#f6f7f9;--fg:#17181c;--mut:#666a73;--card:#fff;--soft:#f1f3f6;--line:#e2e5ea;
 --acc:#2457d6;--acc-bg:#e8efff;--ok:#16803c;--ok-bg:#e5f6eb;--warn:#a85a00;--warn-bg:#fff2df;--wait-bg:#eef0f3}
@media(prefers-color-scheme:dark){:root{--bg:#101114;--fg:#e9eaee;--mut:#9da1aa;--card:#191b20;--soft:#22252b;--line:#2d3038;
 --acc:#7aa2ff;--acc-bg:#1d2a4a;--ok:#5bd08a;--ok-bg:#163223;--warn:#f3b45a;--warn-bg:#3a2a12;--wait-bg:#262930}}
*{box-sizing:border-box}
body{margin:0 auto;padding:18px 16px 40px;max-width:1320px;background:var(--bg);color:var(--fg);
 font:16px/1.65 system-ui,-apple-system,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;word-break:keep-all}
h1{font-size:22px;margin:0}h2{font-size:17px;margin:0 0 10px}
.sub{color:var(--mut);font-size:14px;margin-top:2px}
.mut{color:var(--mut);font-size:14px}
.cols{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.7fr);gap:0 20px;align-items:start;margin-top:14px}
@media(max-width:900px){.cols{grid-template-columns:minmax(0,1fr)}.col-main{order:-1}}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin:0 0 14px}
.now{border:2px solid var(--acc)}
.now .stage-name{color:var(--mut);font-size:14px}
.now .step-name{font-size:19px;font-weight:700;margin:2px 0 8px;line-height:1.4}
.bar{height:8px;border-radius:5px;background:var(--wait-bg);overflow:hidden;margin:6px 0}
.bar>i{display:block;height:100%;background:var(--acc);border-radius:5px}
.bar.ok>i{background:var(--ok)}
.chip{display:inline-block;font-size:13px;font-weight:600;padding:1px 9px;border-radius:999px;white-space:nowrap}
.chip.done{color:var(--ok);background:var(--ok-bg)}.chip.run{color:var(--acc);background:var(--acc-bg)}
.chip.wait{color:var(--mut);background:var(--wait-bg)}.chip.warn{color:var(--warn);background:var(--warn-bg)}
.stage{background:var(--card);border:1px solid var(--line);border-radius:14px;margin:0 0 14px;overflow:hidden}
.stage.run{border-color:var(--acc)}
.stage-head{padding:14px 18px 10px}
.stage-top{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.stage-title{font-size:17px;font-weight:700;flex:1;min-width:200px}
.pct{font-variant-numeric:tabular-nums;font-weight:700;font-size:15px;min-width:44px;text-align:right}
.step{border-top:1px solid var(--line);padding:12px 18px}
.step.run{background:color-mix(in srgb,var(--acc-bg) 45%,transparent)}
.step-top{display:flex;align-items:flex-start;gap:10px}
.dot{flex:none;width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-size:13px;font-weight:700;margin-top:2px}
.dot.done{background:var(--ok-bg);color:var(--ok)}.dot.run{background:var(--acc);color:#fff}.dot.wait{background:var(--wait-bg);color:var(--mut)}
.step-title{flex:1;font-weight:600;line-height:1.45}
.step.wait .step-title{color:var(--mut);font-weight:500}
.btns{display:flex;gap:8px;margin:8px 0 0 32px;flex-wrap:wrap}
button.tg{font:inherit;font-size:14px;padding:4px 14px;border-radius:9px;border:1px solid var(--line);background:var(--soft);
 color:var(--fg);cursor:pointer}
button.tg:hover{border-color:var(--acc)}
button.tg[aria-expanded=true]{background:var(--acc);border-color:var(--acc);color:#fff}
button.tg:disabled{opacity:.45;cursor:default}
.panel{display:none;margin:10px 0 2px 32px;padding:12px 14px;background:var(--soft);border-radius:10px;font-size:15px}
.panel.open{display:block}
.panel h4{margin:10px 0 4px;font-size:14px;color:var(--mut);font-weight:700}
.panel h4:first-child{margin-top:0}
.panel p{margin:0 0 4px}
.stage .panel{margin:10px 0 0}
.decide{border-left:3px solid var(--acc);padding-left:10px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;font-size:15px}.kv b{font-weight:600}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;background:var(--card)}
td,th{padding:5px 8px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--mut);font-weight:600}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
.scroll{overflow-x:auto;margin:6px 0 10px;border-radius:8px}
.file{color:var(--mut);font-size:13px;margin-top:8px}
pre{white-space:pre-wrap;word-break:break-all;font-size:12.5px;margin:6px 0 0}
img{max-width:100%;border-radius:8px;background:#fff;margin-top:6px}
.ok{color:var(--ok)}.warn{color:var(--warn)}.acc{color:var(--acc)}
details{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 18px;margin:0 0 14px}
summary{cursor:pointer;font-weight:600}
.proc{font-size:13px;color:var(--mut);margin-top:4px;word-break:break-all}
.panel details{margin:8px 0;padding:8px 12px;border-radius:10px}
.panel details>summary{font-size:14px}
.panel details table{font-size:13px}
td.best{font-weight:700;color:var(--ok)}
tr.mos td{border-top:2px dashed var(--line)}
table.num td:nth-child(2),table.num th:nth-child(2){text-align:right}
.chart{position:relative;background:var(--card);border-radius:10px;padding:8px 10px;margin:10px 0}
.chart .ctl{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;font-size:13px;margin-bottom:6px}
.chart select{font:inherit;font-size:13px;padding:3px 6px;border-radius:8px;border:1px solid var(--line);background:var(--soft);color:var(--fg)}
.chart .tg{font-size:12.5px;padding:2px 10px}
.chart label.sw{display:inline-flex;align-items:center;gap:4px;cursor:pointer;white-space:nowrap}
.chart svg{width:100%;height:auto;display:block}
.chart .gl{stroke:var(--line);stroke-width:1}.chart .ax{fill:var(--mut);font-size:11px}
.chart .mosl{stroke:var(--mut);stroke-width:1;stroke-dasharray:3 3}.chart .cross{stroke:var(--mut);stroke-width:1}
.chart .tip{display:none;position:absolute;pointer-events:none;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 9px;font-size:12.5px;box-shadow:0 2px 8px rgba(0,0,0,.15);z-index:5;min-width:170px}
.chart .tip div{display:flex;align-items:center;gap:6px}.chart .tip span{margin-left:auto;font-variant-numeric:tabular-nums;padding-left:10px}
.chart .tip i{width:9px;height:9px;border-radius:2px;display:inline-block}
"""
# panel toggles; open panels and the scroll position are kept across the auto-refresh
JS = """
const KEY='exp-status-open';
const openSet=new Set(JSON.parse(sessionStorage.getItem(KEY)||'[]'));
function apply(){document.querySelectorAll('button.tg[data-t]').forEach(b=>{
  const on=openSet.has(b.dataset.t);b.setAttribute('aria-expanded',on);
  const p=document.getElementById(b.dataset.t);if(p)p.classList.toggle('open',on);});}
document.addEventListener('click',e=>{const b=e.target.closest('button.tg[data-t]');if(!b||b.disabled)return;
  const t=b.dataset.t;
  // one panel per row: closing the sibling keeps the layout calm
  document.querySelectorAll(`button.tg[data-g="${b.dataset.g}"]`).forEach(o=>{if(o!==b)openSet.delete(o.dataset.t);});
  openSet.has(t)?openSet.delete(t):openSet.add(t);
  sessionStorage.setItem(KEY,JSON.stringify([...openSet]));apply();});
apply();
// per-epoch tables: open <details> survive the refresh; per-run tables are fetched when opened
const DKEY='exp-status-det';
const openDet=new Set(JSON.parse(sessionStorage.getItem(DKEY)||'[]'));
function load(d){if(d.dataset.src&&!d.dataset.done){d.dataset.done=1;
  fetch(d.dataset.src).then(r=>r.text()).then(h=>{d.querySelector('.body').innerHTML=h;});}}
document.querySelectorAll('details[id]').forEach(d=>{
  if(openDet.has(d.id)){d.open=true;load(d);}
  d.addEventListener('toggle',()=>{d.open?openDet.add(d.id):openDet.delete(d.id);
    sessionStorage.setItem(DKEY,JSON.stringify([...openDet]));if(d.open)load(d);});});
const y=sessionStorage.getItem('exp-status-y');if(y!==null)window.scrollTo(0,+y);
setTimeout(()=>{sessionStorage.setItem('exp-status-y',window.scrollY);location.reload();},%d000);
""" % REFRESH_S
CHART_JS = r"""
// per-sweep line chart: metric picker, one toggle per run, crosshair tooltip; choices survive the refresh
const PAL_L=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300','#6250d6','#e34948'];
const PAL_D=['#3987e5','#d95926','#199e70','#c98500','#d55181','#0ca30c','#9085e9','#e66767'];
const DASH=['', '6 4', '2 3', '10 3 2 3'];
const METRICS={best:'최고 mAP50-95 (그때까지)',m95:'mAP50-95',m50:'mAP50',P:'Precision (P)',R:'Recall (R)'};
function groupOf(n){const m=n.match(/^(.*?)(?:_s|_seed)(\d+)$/);return m?[m[1],+m[2]]:[n,0];}
function drawChart(box){
  const data=JSON.parse(box.querySelector('script').textContent), key='exp-chart-'+box.dataset.sweep;
  const st=JSON.parse(sessionStorage.getItem(key)||'{}'); st.off=st.off||[]; st.metric=st.metric||'best'; st.from=st.from||11;
  const dark=matchMedia('(prefers-color-scheme: dark)').matches, pal=dark?PAL_D:PAL_L;
  const groups=[...new Set(data.runs.map(r=>groupOf(r.name)[0]))];
  data.runs.forEach(r=>{const [g,s]=groupOf(r.name);r.color=pal[groups.indexOf(g)%pal.length];
    r.dash=DASH[(s+Math.floor(groups.indexOf(g)/pal.length))%DASH.length];});
  const save=()=>sessionStorage.setItem(key,JSON.stringify(st));
  const ctl=box.querySelector('.ctl'), svg=box.querySelector('svg'), tip=box.querySelector('.tip');
  ctl.innerHTML='<select>'+Object.entries(METRICS).map(([k,v])=>`<option value="${k}"${k==st.metric?' selected':''}>${v}</option>`).join('')+'</select>'
    +'<select class="rng">'+[[1,'전체 epoch'],[11,'11 epoch부터'],[31,'31 epoch부터']].map(([v,t])=>`<option value="${v}"${v==st.from?' selected':''}>${t}</option>`).join('')+'</select>'
    +'<button class="tg" data-a="all">모두</button><button class="tg" data-a="none">없음</button>'
    +data.runs.map(r=>`<label class="sw"><input type="checkbox" data-r="${r.name}"${st.off.includes(r.name)?'':' checked'}>`
      +`<svg width="22" height="10"><line x1="1" y1="5" x2="21" y2="5" stroke="${r.color}" stroke-width="2.5" stroke-dasharray="${r.dash}"/></svg>${r.name}</label>`).join('');
  ctl.querySelector('select').onchange=e=>{st.metric=e.target.value;save();render();};
  ctl.querySelector('select.rng').onchange=e=>{st.from=+e.target.value;save();render();};
  ctl.querySelectorAll('input').forEach(c=>c.onchange=()=>{const n=c.dataset.r;
    st.off=c.checked?st.off.filter(x=>x!==n):[...st.off,n];save();render();});
  ctl.querySelectorAll('button').forEach(b=>b.onclick=()=>{st.off=b.dataset.a=='all'?[]:data.runs.map(r=>r.name);
    ctl.querySelectorAll('input').forEach(c=>c.checked=!st.off.includes(c.dataset.r));save();render();});
  const W=720,H=300,L=46,R=12,T=10,B=30;
  function render(){
    const on=data.runs.filter(r=>!st.off.includes(r.name)), m=st.metric;
    const xs=Math.max(...data.runs.map(r=>r.epoch.length)), f0=Math.min(st.from,Math.max(1,xs-1));
    const vals=on.flatMap(r=>r[m].filter((v,i)=>v!==null&&r.epoch[i]>=f0));
    let lo=vals.length?Math.min(...vals):0, hi=vals.length?Math.max(...vals):1;
    const pad=(hi-lo)*0.06||0.01; lo=Math.max(0,lo-pad); hi=hi+pad;
    const X=e=>L+(e-f0)/Math.max(xs-f0,1)*(W-L-R), Y=v=>T+(1-(v-lo)/(hi-lo))*(H-T-B);
    let g='';
    for(let i=0;i<=5;i++){const v=lo+(hi-lo)*i/5;g+=`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" class="gl"/><text x="${L-6}" y="${Y(v)+4}" class="ax" text-anchor="end">${v.toFixed(3)}</text>`;}
    for(let e=10;e<=xs;e+=10)if(e>=f0)g+=`<text x="${X(e)}" y="${H-10}" class="ax" text-anchor="middle">${e}</text>`;
    if(data.moff&&data.moff<=xs&&data.moff>=f0)g+=`<line x1="${X(data.moff)}" x2="${X(data.moff)}" y1="${T}" y2="${H-B}" class="mosl"/><text x="${X(data.moff)+4}" y="${T+12}" class="ax">mosaic 끔</text>`;
    on.forEach(r=>{const pts=r.epoch.map((e,i)=>r[m][i]!==null&&e>=f0?`${X(e).toFixed(1)},${Y(r[m][i]).toFixed(1)}`:null).filter(Boolean);
      g+=`<polyline points="${pts.join(' ')}" fill="none" stroke="${r.color}" stroke-width="2" stroke-dasharray="${r.dash}" stroke-linejoin="round"/>`;});
    g+=`<line class="cross" x1="0" x2="0" y1="${T}" y2="${H-B}" visibility="hidden"/><rect x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" fill="transparent" class="hit"/>`;
    svg.setAttribute('viewBox',`0 0 ${W} ${H}`);svg.innerHTML=g;
    const hit=svg.querySelector('.hit'), cross=svg.querySelector('.cross');
    hit.onmousemove=ev=>{const p=svg.createSVGPoint();p.x=ev.clientX;p.y=ev.clientY;const q=p.matrixTransform(svg.getScreenCTM().inverse());
      const e=Math.min(xs,Math.max(f0,Math.round(f0+(q.x-L)/(W-L-R)*Math.max(xs-f0,1))));
      cross.setAttribute('x1',X(e));cross.setAttribute('x2',X(e));cross.setAttribute('visibility','visible');
      const rows=on.map(r=>[r,r[m][e-1]]).filter(x=>x[1]!==undefined&&x[1]!==null).sort((a,b)=>b[1]-a[1]);
      tip.innerHTML=`<b>${e} epoch · ${METRICS[m]}</b>`+rows.map(([r,v])=>`<div><i style="background:${r.color}"></i>${r.name} <span>${v.toFixed(4)}</span></div>`).join('');
      tip.style.display='block';const bx=box.getBoundingClientRect();
      tip.style.left=Math.min(ev.clientX-bx.left+14,bx.width-tip.offsetWidth-4)+'px';tip.style.top=(ev.clientY-bx.top+14)+'px';};
    hit.onmouseleave=()=>{tip.style.display='none';cross.setAttribute('visibility','hidden');};
  }
  render();
}
document.querySelectorAll('.chart').forEach(drawChart);
"""
ICON = {"done": "✓", "run": "▶", "wait": ""}
LABEL = {"done": "완료", "run": "진행 중", "wait": "대기"}

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def esc(x):
    return html.escape(str(x))


def rel(p):
    return os.path.join(ROOT, p)


def bar(frac):
    return f'<div class="bar"><i style="width:{max(0.0, min(1.0, frac)) * 100:.1f}%"></i></div>'


def ago(ts):
    s = int(time.time() - ts)
    return f"{s}초" if s < 60 else f"{s // 60}분" if s < 3600 else f"{s / 3600:.1f}시간"


# ---------------------------------------------------------------- state ----

def processes():
    return sh("ps -eo etimes,args")


def upload_state():
    up = rel("data/.upload")
    man = os.path.join(up, "manifest.tsv")
    if not os.path.exists(man):
        return None
    rows = [l.split("\t") for l in open(man, encoding="utf-8").read().splitlines() if l]
    done = [r for r in rows if os.path.exists(os.path.join(up, r[0] + ".done"))]
    st = {"n": len(rows), "done": len(done), "bytes": sum(int(r[1]) for r in rows),
          "done_bytes": sum(int(r[1]) for r in done), "rate": 0.0, "last": None,
          "complete": os.path.exists(os.path.join(up, "manifest.complete"))}
    p = os.path.join(up, "progress")
    # rate from the finish times of the extracted shards (the manifest is re-copied while packing,
    # so its mtime is not the start time): bytes finished after the first shard / time since it
    marks = sorted((os.path.getmtime(os.path.join(up, r[0] + ".done")), int(r[1])) for r in done)
    if len(marks) >= 2:
        span = max(marks[-1][0] - marks[0][0], 1)
        st["rate"] = sum(s for _, s in marks[1:]) / 1e6 / span
    if os.path.exists(p):
        st["last"] = os.path.getmtime(p)
    return st


def sweep_state(sweep_yaml):
    cfg = yaml.safe_load(open(rel(sweep_yaml), encoding="utf-8"))
    names = [r["name"] for r in cfg["runs"]]
    scored = set()
    res = rel(f"results/sweeps/{cfg['name']}.csv")
    if os.path.exists(res):
        with open(res, encoding="utf-8") as f:
            scored = {r["run"] for r in csv.DictReader(f)}
    runs = []
    for n in names:
        d = rel(f"runs/sweeps/{cfg['name']}/{n}")
        ep, total = run_epochs(d)
        runs.append({"name": n, "scored": n in scored, "trained": os.path.exists(os.path.join(d, ".train_done")),
                     "epoch": ep, "epochs": total})
    return {"name": cfg["name"], "runs": runs, "complete": all(r["scored"] for r in runs)}


def run_epochs(run_dir):
    ep, total = 0, 0
    p = os.path.join(run_dir, "results.csv")
    if os.path.exists(p):
        with open(p) as f:
            ep = max(0, sum(1 for _ in f) - 1)
    a = os.path.join(run_dir, "args.yaml")
    if os.path.exists(a):
        m = re.search(r"^epochs:\s*(\d+)", open(a).read(), re.M)
        total = int(m.group(1)) if m else 0
    return ep, total


def step_state(step, procs, upload):
    """(state, detail, fraction done). The fraction is measured where possible:
    upload bytes, finished epochs / scored runs of a sweep, or the share of done-conditions met."""
    conds = step.get("done") or []
    detail = None
    parts = []  # per condition: fraction in [0, 1]
    for c in conds:
        if "exists" in c:
            parts.append(1.0 if glob.glob(rel(c["exists"])) else 0.0)
        elif "upload_complete" in c:
            if upload and upload["complete"] and upload["done"] == upload["n"]:
                parts.append(1.0)
            else:
                parts.append(upload["done_bytes"] / max(upload["bytes"], 1) * (1 if upload["complete"] else 0.99)
                             if upload else 0.0)
        elif "sweep" in c:
            detail = sweep_state(c["sweep"])
            runs = detail["runs"]
            parts.append(1.0 if detail["complete"] else sum(
                1.0 if r["scored"] else 0.95 if r["trained"] else 0.95 * r["epoch"] / max(r["epochs"] or 1, 1)
                for r in runs) / len(runs))
    frac = sum(parts) / len(parts) if parts else 0.0
    if parts and all(x >= 1.0 for x in parts):
        return "done", detail, 1.0
    pat = step.get("running")
    if pat and any(re.search(pat, l) for l in procs.splitlines() if "status_page" not in l):
        return "run", detail, frac
    if frac > 0:
        return "run", detail, frac
    return "wait", detail, frac


def pipeline_state():
    cfg = yaml.safe_load(open(rel("configs/pipeline.yaml"), encoding="utf-8"))
    procs, upload = processes(), upload_state()
    stages = []
    for s in cfg["stages"]:
        steps = []
        for st in s["steps"]:
            state, detail, frac = step_state(st, procs, upload)
            steps.append({**st, "state": state, "detail": detail, "frac": frac})
        states = {x["state"] for x in steps}
        sstate = "done" if states == {"done"} else "run" if states & {"run", "done"} else "wait"
        stages.append({**s, "steps": steps, "state": sstate, "frac": sum(x["frac"] for x in steps) / len(steps)})
    current = next(((s, t) for s in stages for t in s["steps"] if t["state"] == "run"), None) \
        or next(((s, t) for s in stages for t in s["steps"] if t["state"] == "wait"), None)
    return stages, current, upload, procs



# ------------------------------------------------------------- rendering ----

def md_tables(path):
    parts, rows = [], []

    def flush():
        if rows:
            head, *body = rows
            t = "<tr>" + "".join(f"<th>{esc(c)}</th>" for c in head) + "</tr>"
            t += "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in body)
            parts.append(f'<div class="scroll"><table>{t}</table></div>')
            rows.clear()

    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("|"):
            cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                rows.append(cells)
        else:
            flush()
            if line.strip():
                parts.append(f'<div class="mut">{esc(line.lstrip("# "))}</div>')
    flush()
    return "".join(parts)


def csv_table(path, limit=20):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return ""
    head, body = rows[0], rows[1:]
    more = f'<div class="mut">… 외 {len(body) - limit}행</div>' if len(body) > limit else ""

    def cell(v):
        try:
            x = float(v)
            return f"{x:.4f}" if abs(x) < 10 and not v.isdigit() else v
        except ValueError:
            return v

    t = "<tr>" + "".join(f"<th>{esc(c)}</th>" for c in head) + "</tr>"
    t += "".join("<tr>" + "".join(f"<td>{esc(cell(c))}</td>" for c in r) + "</tr>" for r in body[:limit])
    return f'<div class="scroll"><table>{t}</table></div>{more}'


def render_result(path):
    full = rel(path)
    if not os.path.exists(full):
        return ""
    name = f'<div class="mut">{esc(path)} · {ago(os.path.getmtime(full))} 전</div>'
    if path.endswith(".md"):
        return name + md_tables(full)
    if path.endswith(".csv"):
        return name + csv_table(full)
    if path.endswith((".png", ".jpg", ".svg")):
        return name + f'<img src="/file?p={urllib.parse.quote(path)}&t={int(os.path.getmtime(full))}" loading="lazy">'
    return name


def sweep_detail_html(d):
    rows = []
    for r in d["runs"]:
        if r["scored"]:
            s = '<span class="ok">✓ 평가 완료</span>'
        elif r["trained"]:
            s = '<span class="acc">평가 중</span>'
        elif r["epoch"]:
            s = f'<span class="acc">학습 {r["epoch"]}/{r["epochs"] or "?"} epoch</span>'
        else:
            s = '<span class="mut">대기</span>'
        rows.append(f"<tr><td>{esc(r['name'])}</td><td>{s}</td></tr>")
    n_done = sum(r["scored"] for r in d["runs"])
    return f'<div class="mut">실행 {n_done}/{len(d["runs"])}개 완료</div><table>{"".join(rows)}</table>'



def read_curve(run_dir):
    """Per-epoch validation metrics of one Ultralytics run (results.csv), [] if there is none."""
    p = os.path.join(run_dir, "results.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]

    def num(r, k):
        try:
            return float(r.get(k) or "nan")
        except ValueError:
            return float("nan")

    out, best = [], 0.0
    for r in rows:
        m95 = num(r, "metrics/mAP50-95(B)")
        best = max(best, m95) if m95 == m95 else best
        out.append({"epoch": int(num(r, "epoch")), "P": num(r, "metrics/precision(B)"), "R": num(r, "metrics/recall(B)"),
                    "m50": num(r, "metrics/mAP50(B)"), "m95": m95, "best": best,
                    "tl": num(r, "train/box_loss"), "vl": num(r, "val/box_loss")})
    return out


def mosaic_off_epoch(run_dir):
    """First epoch trained without mosaic (close_mosaic), or None."""
    a = os.path.join(run_dir, "args.yaml")
    if not os.path.exists(a):
        return None
    args = yaml.safe_load(open(a, encoding="utf-8")) or {}
    ep, close = int(args.get("epochs") or 0), int(args.get("close_mosaic") or 0)
    return ep - close + 1 if args.get("mosaic", 1.0) and 0 < close < ep else None


def epochs_compare_html(d):
    """Epoch x run table of the validation mAP50-95 of every run of a sweep, plus lazy per-run tables."""
    curves = {}
    for r in d["runs"]:
        c = read_curve(rel(f"runs/sweeps/{d['name']}/{r['name']}"))
        if c:
            curves[r["name"]] = c
    if not curves:
        return ""
    names = list(curves)
    n = max(len(c) for c in curves.values())
    best_ep = {k: max(c, key=lambda x: x["m95"])["epoch"] for k, c in curves.items()}
    moff = mosaic_off_epoch(rel(f"runs/sweeps/{d['name']}/{names[0]}"))
    head = "<tr><th>epoch</th>" + "".join(f"<th>{esc(k)}</th>" for k in names) + "</tr>"
    body = []
    for i in range(n):
        cells = []
        for k in names:
            c = curves[k]
            if i < len(c):
                cls = ' class="best"' if c[i]["epoch"] == best_ep[k] else ""
                cells.append(f"<td{cls}>{c[i]['m95']:.4f}</td>")
            else:
                cells.append("<td></td>")
        mos = ' class="mos"' if moff and i + 1 == moff else ""
        body.append(f"<tr{mos}><td>{i + 1}</td>{''.join(cells)}</tr>")
    note = (f'<div class="mut">검증셋 mAP50-95 (Ultralytics, 학습 중 매 epoch). 초록 굵은 글씨 = 실행별 최고 epoch'
            + (f", 점선 = mosaic을 끈 첫 epoch({moff})" if moff else "") + ". 최종 점수(COCO)는 위 표.</div>")
    payload = {"moff": moff, "runs": [{"name": k, **{m: [round(x[m], 4) if x[m] == x[m] else None for x in curves[k]]
                                                    for m in ("best", "m95", "m50", "P", "R")},
                                        "epoch": [x["epoch"] for x in curves[k]]} for k in names]}
    payload_json = json.dumps(payload).replace("</", "<\\/")
    chart = (f'<div class="chart" data-sweep="{esc(d["name"])}"><div class="ctl"></div><svg></svg><div class="tip"></div>'
             f'<script type="application/json">{payload_json}</script></div>'
             '<div class="mut">그래프(가로축 epoch): 지표와 구간을 고르고 실행을 켜고 끄며 비교합니다. 마우스를 올리면 그 epoch의 값이 나옵니다.</div>')
    out = [chart, f'<details id="ep-{esc(d["name"])}"><summary>에포크별 mAP50-95 비교 (실행 {len(names)}개)</summary>'
           f'{note}<div class="scroll"><table class="num">{head}{"".join(body)}</table></div></details>']
    for k in names:
        c = curves[k]
        b = max(c, key=lambda x: x["m95"])
        src = "/epochs?r=" + urllib.parse.quote(f"{d['name']}/{k}")
        out.append(f'<details id="ep-{esc(d["name"])}-{esc(k)}" data-src="{src}"><summary>{esc(k)} 에포크별 상세 · '
                   f'{len(c)} epoch · 최고 mAP50-95 {b["m95"]:.4f} ({b["epoch"]} epoch)</summary>'
                   f'<div class="body mut">불러오는 중…</div></details>')
    return "".join(out)


def run_epochs_html(sweep_run):
    """Full per-epoch table of runs/sweeps/<sweep>/<run> (served lazily at /epochs)."""
    base = os.path.realpath(rel("runs/sweeps"))
    d = os.path.realpath(os.path.join(base, sweep_run))
    if not d.startswith(base + os.sep):
        return '<p class="mut">잘못된 경로</p>'
    c = read_curve(d)
    if not c:
        return '<p class="mut">아직 기록이 없습니다.</p>'
    moff = mosaic_off_epoch(d)
    bi = max(range(len(c)), key=lambda i: c[i]["m95"])
    head = ("<tr><th>epoch</th><th>P</th><th>R</th><th>mAP50</th><th>mAP50-95</th><th>최고 mAP50-95</th>"
            "<th>학습 box loss</th><th>검증 box loss</th></tr>")
    rows = []
    for i, x in enumerate(c):
        mos = ' class="mos"' if moff and x["epoch"] == moff else ""
        b = ' class="best"' if i == bi else ""
        rows.append(f"<tr{mos}><td>{x['epoch']}</td><td>{x['P']:.4f}</td><td>{x['R']:.4f}</td><td>{x['m50']:.4f}</td>"
                    f"<td{b}>{x['m95']:.4f}</td><td>{x['best']:.4f}</td><td>{x['tl']:.4f}</td><td>{x['vl']:.4f}</td></tr>")
    note = f'<div class="mut">점선 = mosaic을 끈 첫 epoch({moff})</div>' if moff else ""
    return f'{note}<div class="scroll"><table class="num">{head}{"".join(rows)}</table></div>'


def section_runs(limit=6):
    files = sorted(glob.glob(rel("runs/**/results.csv"), recursive=True), key=os.path.getmtime, reverse=True)[:limit]
    if not files:
        return ""
    out = ["<tr><th>실행</th><th>epoch</th><th>mAP50</th><th>최고 mAP50-95</th><th>갱신</th></tr>"]
    for p in files:
        d = os.path.dirname(p)
        try:
            with open(p, newline="") as f:
                rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
        except Exception:
            continue
        ep, total = run_epochs(d)
        last = rows[-1] if rows else {}
        best = max((float(r.get("metrics/mAP50-95(B)", 0) or 0) for r in rows), default=0)
        out.append(f"<tr><td>{esc(os.path.relpath(d, rel('runs')))}</td><td>{ep}/{total or '?'}</td>"
                   f"<td>{float(last.get('metrics/mAP50(B)', 0) or 0):.3f}</td><td>{best:.3f}</td>"
                   f"<td>{ago(os.path.getmtime(p))} 전</td></tr>")
    return f'<div class="card"><h2>최근 학습</h2><div class="scroll"><table>{"".join(out)}</table></div></div>'


def section_system(procs):
    q = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
           "--format=csv,noheader,nounits").split(",")
    gpu = ""
    if len(q) == 5:
        util, mu, mt, temp, pw = (x.strip() for x in q)
        gpu = (f"<b>GPU</b><span>사용률 {util}% · 메모리 {float(mu) / 1024:.1f}/{float(mt) / 1024:.0f} GB · "
               f"{temp}°C · {float(pw):.0f} W</span>")
    du = shutil.disk_usage(ROOT)
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0
    mem = {}
    if os.path.exists("/proc/meminfo"):
        for line in open("/proc/meminfo"):
            k, v = line.split(":")
            mem[k] = int(v.split()[0]) / 1024 / 1024
    ram = f"{mem.get('MemTotal', 0) - mem.get('MemAvailable', 0):.0f}/{mem.get('MemTotal', 0):.0f} GB" if mem else "?"
    exp = []
    for line in procs.splitlines():
        if re.search(r"scripts/(train|sweep|phase0_probe|run_phase0|run_queue|scene_heatmaps|check_views|evaluate|make_splits|compute_scene_priors|setup_server|prepare_dataset)", line) \
                and "status_page" not in line:
            t, _, cmd = line.strip().partition(" ")
            cmd = re.sub(r"\S*python\S*\s+", "", cmd)
            exp.append(f"<div class='mut'>{int(t) // 3600}시간 {int(t) % 3600 // 60}분 · {esc(cmd[:120])}</div>")
    exp_html = "".join(exp[:4]) or '<div class="mut">실행 중인 실험 없음</div>'
    return (f'<div class="card"><h2>서버</h2><div class="kv">{gpu}'
            f"<b>CPU 부하</b><span>{load:.1f}</span><b>RAM</b><span>{ram}</span>"
            f"<b>디스크</b><span>{du.used / 1e9:.0f}/{du.total / 1e9:.0f} GB</span></div>"
            f"{bar(du.used / du.total)}<h3>실행 중인 프로세스</h3>{exp_html}</div>")


def section_autostop():
    p = rel("logs/autostop.json")
    if not os.path.exists(p):
        return ""
    try:
        s = json.load(open(p))
    except Exception:
        return ""
    msg = s.get("message", "")
    ko = msg
    m = re.match(r"busy: (.*)", msg)
    if m:
        why = m.group(1)
        why = (why.replace("experiment running: ", "실험 실행 중: ").replace("GPU busy", "GPU 사용 중")
               .replace("dataset upload in progress", "데이터 업로드 중"))
        ko = f"작업 중이라 정지하지 않음 ({why})"
    elif "working time" in msg:
        ko = f"유휴 상태지만 작업 시간대(19~23시)라 정지하지 않음 · {msg.split(';')[0].replace('idle', '유휴').replace('min', '분')}"
    elif "stopping in" in msg:
        ko = f"유휴 상태 · 약 {s.get('will_stop_in_min')}분 뒤 인스턴스 정지 예정"
    elif "stopping the instance" in msg:
        ko = "유휴 상태가 길어 인스턴스를 정지합니다"
    elif "disabled" in msg:
        ko = "자동 정지 꺼짐 (logs/autostop.off)"
    elif "FAILED" in msg:
        ko = f"정지 실패: {msg}"
    cls = "warn" if s.get("will_stop_in_min") is not None else "mut"
    return f'<div class="card"><h2>자동 정지</h2><div class="{cls}">{esc(ko)}</div></div>'


def section_log():
    logs = sorted(glob.glob(rel("logs/**/*.log"), recursive=True), key=os.path.getmtime, reverse=True)
    logs = [l for l in logs if "autostop" not in l and "status_page" not in l]
    if not logs:
        return ""
    p = logs[0]
    with open(p, "rb") as f:
        f.seek(max(0, os.path.getsize(p) - 6000))
        text = f.read().decode("utf-8", "replace")
    lines = [l.split("\r")[-1] for l in text.splitlines()][-15:]
    return (f'<details><summary>최근 로그 · {esc(os.path.relpath(p, ROOT))} ({ago(os.path.getmtime(p))} 전)</summary>'
            f'<pre>{esc(chr(10).join(lines))}</pre></details>')




def pct_text(frac, state):
    if state == "done":
        return "100%"
    if frac > 0:
        return f"{frac * 100:.0f}%"
    return "진행 중" if state == "run" else "0%"


def para(text):
    return "".join(f"<p>{esc(p.strip())}</p>" for p in str(text).split("\n") if p.strip())


def step_content(t):
    parts = []
    if t.get("what"):
        parts.append(f"<h4>무엇을 하나요</h4>{para(t['what'])}")
    if t.get("why"):
        parts.append(f"<h4>왜 하나요</h4>{para(t['why'])}")
    if t.get("decide"):
        parts.append(f'<h4>결과로 정하는 것</h4><div class="decide">{para(t["decide"])}</div>')
    return "".join(parts) or '<p class="mut">설명이 없습니다.</p>'


def step_results(t):
    body = ""
    if t.get("detail") and t["state"] != "wait":
        body += sweep_detail_html(t["detail"]) + epochs_compare_html(t["detail"])
    body += "".join(render_result(p) for p in t.get("results") or [])
    return body


def section_now(current, upload):
    if not current:
        return '<div class="card now"><h2>지금</h2><div class="step-name ok">모든 단계를 마쳤습니다</div></div>'
    stage, step = current
    chip = ('<span class="chip run">진행 중</span>' if step["state"] == "run"
            else '<span class="chip warn">다음 작업 · 아직 시작 전</span>')
    body = ""
    if step["id"] == "upload" and upload and step["state"] != "done":
        eta = ""
        if upload["rate"]:
            left = (upload["bytes"] - upload["done_bytes"]) / 1e6 / upload["rate"] / 60
            eta = f" · {upload['rate']:.1f} MB/s · 남은 시간 약 {left:.0f}분"
        body = (bar(upload["done_bytes"] / max(upload["bytes"], 1)) +
                f'<div class="mut">{upload["done"]}/{upload["n"]} 묶음 · {upload["done_bytes"] / 1e9:.1f}/'
                f'{upload["bytes"] / 1e9:.1f} GB{eta}</div>')
    elif step.get("detail"):
        body = bar(step["frac"]) + sweep_detail_html(step["detail"])
    elif step["state"] == "run":
        body = bar(step["frac"])
    why = f'<div class="mut" style="margin-top:8px">{esc(step["why"])}</div>' if step.get("why") else ""
    return (f'<div class="card now"><div style="display:flex;justify-content:space-between;gap:8px;align-items:center">'
            f'<h2 style="margin:0">지금</h2>{chip}</div>'
            f'<div class="stage-name">{esc(stage["title"])} · 단계 {stage["frac"] * 100:.0f}%</div>'
            f'<div class="step-name">{esc(step["title"])} · {pct_text(step["frac"], step["state"])}</div>'
            f'{body}{why}</div>')


def section_pipeline(stages):
    done = sum(t["state"] == "done" for s in stages for t in s["steps"])
    total = sum(len(s["steps"]) for s in stages)
    overall = sum(t["frac"] for s in stages for t in s["steps"]) / max(total, 1)
    out = [f'<div class="card"><div style="display:flex;justify-content:space-between;align-items:baseline">'
           f'<h2 style="margin:0">전체 실험 순서</h2><span class="pct">{overall * 100:.0f}%</span></div>{bar(overall)}'
           f'<div class="mut">작업 {done}/{total}개 완료 · 각 작업의 [내용]에서 무엇을 왜 하는지, '
           f'[결과]에서 결과표와 그림을 볼 수 있습니다.</div></div>']
    for s in stages:
        sid = f"s-{s['id']}"
        gate = ""
        if s.get("gate"):
            gate = f"<h4>게이트 {esc(s['gate'])} · 통과 기준</h4>{para(s.get('gate_rule', ''))}"
            gp = rel(f"results/gates/{s['gate']}.md")
            if os.path.exists(gp):
                gate += f'<h4>게이트 {esc(s["gate"])} · 판단</h4>{md_tables(gp)}'
        steps_html = []
        for t in s["steps"]:
            tid = f"{sid}-{t['id']}"
            res = step_results(t)
            n_res = "" if res else " disabled"
            bar_html = (f'<div style="margin-left:32px">{bar(t["frac"])}</div>'
                        if t["state"] == "run" and t["frac"] > 0 else "")
            steps_html.append(
                f'<div class="step {t["state"]}"><div class="step-top">'
                f'<span class="dot {t["state"]}">{ICON[t["state"]]}</span>'
                f'<span class="step-title">{esc(t["title"])}</span>'
                f'<span class="pct {"ok" if t["state"] == "done" else "acc" if t["state"] == "run" else "mut"}">'
                f'{pct_text(t["frac"], t["state"])}</span></div>{bar_html}'
                f'<div class="btns"><button class="tg" data-g="{tid}" data-t="{tid}-c">내용</button>'
                f'<button class="tg" data-g="{tid}" data-t="{tid}-r"{n_res}>결과</button></div>'
                f'<div class="panel" id="{tid}-c">{step_content(t)}</div>'
                f'<div class="panel" id="{tid}-r">{res or ""}</div></div>')
        sbar = bar(s["frac"]).replace('class="bar"', 'class="bar ok"') if s["state"] == "done" else bar(s["frac"])
        out.append(
            f'<div class="stage {s["state"]}"><div class="stage-head"><div class="stage-top">'
            f'<span class="stage-title">{esc(s["title"])}</span><span class="chip {s["state"]}">{LABEL[s["state"]]}</span>'
            f'<span class="pct">{s["frac"] * 100:.0f}%</span></div>'
            f'{sbar}'
            f'<button class="tg" data-g="{sid}" data-t="{sid}-d">단계 설명</button>'
            f'<div class="panel" id="{sid}-d">{para(s.get("desc", ""))}{gate}</div></div>'
            f'{"".join(steps_html)}</div>')
    return "".join(out)


def page():
    now = datetime.now(KST).strftime("%m월 %d일 %H:%M:%S")
    try:
        stages, current, upload, procs = pipeline_state()
        main = section_now(current, upload) + section_pipeline(stages)
    except Exception as e:
        procs, main = processes(), f'<div class="card warn">실험 순서를 읽지 못했습니다: {esc(e)}</div>'
    side = ""
    for fn in (section_autostop, lambda: section_system(procs), section_runs, section_log):
        try:
            side += fn()
        except Exception as e:  # one broken section must not take the page down
            side += f'<div class="card mut">{esc(e)}</div>'
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>실험 현황 · CCTV-Wavelet-YOLO</title>'
            f"<style>{CSS}</style></head><body>"
            f'<h1>실험 현황</h1><div class="sub">CCTV-Wavelet-YOLO · {now} KST · {REFRESH_S}초마다 새로고침</div>'
            f'<div class="cols"><div class="col-side">{side}</div><div class="col-main">{main}</div></div>'
            f"<script>{JS}</script><script>{CHART_JS}</script></body></html>")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == "/file":
            return self.send_file(urllib.parse.parse_qs(url.query).get("p", [""])[0])
        if url.path == "/epochs":
            r = urllib.parse.parse_qs(url.query).get("r", [""])[0]
            return self.reply(200, "text/html; charset=utf-8", run_epochs_html(r).encode("utf-8"))
        self.reply(200, "text/html; charset=utf-8", page().encode("utf-8"))

    def send_file(self, path):
        full = os.path.realpath(rel(path))
        allowed = any(full.startswith(os.path.realpath(rel(d)) + os.sep) for d in SERVE_DIRS)
        ctype = {".png": "image/png", ".jpg": "image/jpeg", ".svg": "image/svg+xml"}.get(os.path.splitext(full)[1])
        if not (allowed and ctype and os.path.isfile(full)):
            return self.reply(404, "text/plain", b"not found")
        with open(full, "rb") as f:
            self.reply(200, ctype, f.read())

    def reply(self, code, ctype, data):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8384)
    p.add_argument("--once", action="store_true", help="print the page to stdout and exit")
    a = p.parse_args()
    if a.once:
        print(page())
    else:
        ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
