"""Mobile status page for the GPU server, in Korean (standard library + PyYAML).

    python scripts/status_page.py --port 8384
    python scripts/status_page.py --once > page.html      # render once

Shows the whole experiment sequence from configs/pipeline.yaml with the current
step highlighted, each stage's results (markdown / csv tables, png figures),
the running training runs, upload progress, GPU / disk, auto-stop state and the
newest log. Step states are derived from result files and running processes,
so the page needs no bookkeeping. It only reads files; nothing on the page can
change the server. Expose it through the instance portal (token auth), never on
an open port.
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
CSS = """
:root{color-scheme:light dark;--bg:#fff;--fg:#1b1b1f;--mut:#6b6b76;--card:#f4f4f7;--line:#d9d9e0;--acc:#2563eb;--ok:#15803d;--warn:#b45309}
@media(prefers-color-scheme:dark){:root{--bg:#121216;--fg:#ececf1;--mut:#9a9aa6;--card:#1e1e24;--line:#33333c;--acc:#60a5fa;--ok:#4ade80;--warn:#fbbf24}}
*{box-sizing:border-box}body{margin:0;padding:14px;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;max-width:1280px;margin:auto}
.cols{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:0 18px;align-items:start}
.col-right{position:sticky;top:0}
@media(max-width:820px){.cols{grid-template-columns:minmax(0,1fr)}.col-right{order:-1;position:static}}
h1{font-size:19px;margin:0}h2{font-size:15px;margin:0 0 8px}h3{font-size:14px;margin:12px 0 6px}.mut{color:var(--mut);font-size:13px}
.card{background:var(--card);border-radius:12px;padding:12px 14px;margin:12px 0}
.now{border:2px solid var(--acc)}.now .big{font-size:17px;font-weight:650;margin:2px 0 6px}
.bar{height:8px;border-radius:4px;background:var(--line);overflow:hidden;margin:4px 0 8px}.bar>i{display:block;height:100%;background:var(--acc)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 12px}.kv b{font-weight:600}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
td,th{padding:4px 6px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
.scroll{overflow-x:auto}pre{white-space:pre-wrap;word-break:break-all;font-size:12px;margin:0}
.ok{color:var(--ok)}.warn{color:var(--warn)}.acc{color:var(--acc)}
ol.tl{list-style:none;padding:0;margin:0}ol.tl>li{padding:6px 0;border-bottom:1px solid var(--line)}ol.tl>li:last-child{border:0}
ol.tl ul{list-style:none;padding:2px 0 0 22px;margin:0;font-size:13px}
.ic{display:inline-block;width:20px}.row{display:flex;justify-content:space-between;gap:8px}
.pct{font-variant-numeric:tabular-nums;font-size:13px;white-space:nowrap}.bar.thin{height:4px;margin:3px 0 2px 20px}.st-done{color:var(--ok)}.st-run{color:var(--acc);font-weight:650}.st-wait{color:var(--mut)}
details{background:var(--card);border-radius:12px;padding:10px 14px;margin:10px 0}summary{cursor:pointer;font-weight:600}
img{max-width:100%;border-radius:8px;background:#fff}
"""
ICON = {"done": "✓", "run": "▶", "wait": "○"}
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


def section_now(current, upload):
    if not current:
        return '<div class="card now"><h2>지금</h2><div class="big ok">모든 단계 완료</div></div>'
    stage, step = current
    head = (f'<div class="mut">{esc(stage["title"])} · 단계 {stage["frac"] * 100:.0f}%</div>'
            f'<div class="big">{esc(step["title"])} · {step["frac"] * 100:.0f}%</div>')
    state = (f'<span class="acc">진행 중</span>' if step["state"] == "run"
             else '<span class="warn">다음 작업 (아직 시작 안 함)</span>')
    body = ""
    if step["id"] == "upload" and upload:
        eta = ""
        if upload["rate"]:
            left = (upload["bytes"] - upload["done_bytes"]) / 1e6 / upload["rate"] / 60
            eta = f" · {upload['rate']:.1f} MB/s · 남은 시간 약 {left:.0f}분"
        body = (bar(upload["done_bytes"] / max(upload["bytes"], 1)) +
                f'<div>{upload["done"]}/{upload["n"]} 묶음 · {upload["done_bytes"] / 1e9:.1f}/'
                f'{upload["bytes"] / 1e9:.1f} GB{eta}</div>' +
                ('' if upload["complete"] else '<div class="mut">PC에서 묶음을 만드는 중이라 전체 개수가 늘어납니다</div>'))
    elif step.get("detail"):
        d = step["detail"]
        body = bar(sum(r["scored"] for r in d["runs"]) / len(d["runs"])) + sweep_detail_html(d)
    return f'<div class="card now"><h2>지금 · {state}</h2>{head}{body}</div>'


def section_timeline(stages):
    items = []
    for s in stages:
        n_done = sum(t["state"] == "done" for t in s["steps"])
        sub = "".join(
            f'<li class="st-{t["state"]}"><span class="ic">{ICON[t["state"]]}</span>{esc(t["title"])}'
            f'{pct(t)}</li>' for t in s["steps"])
        items.append(
            f'<li><div class="row"><span class="st-{s["state"]}"><span class="ic">{ICON[s["state"]]}</span>'
            f'{esc(s["title"])}</span><span class="pct st-{s["state"]}">{s["frac"] * 100:.0f}%</span></div>'
            f'{mini_bar(s["frac"]) if s["state"] == "run" else ""}<ul>{sub}</ul></li>')
    done = sum(t["state"] == "done" for s in stages for t in s["steps"])
    total = sum(len(s["steps"]) for s in stages)
    overall = sum(t["frac"] for s in stages for t in s["steps"]) / max(total, 1)
    return (f'<div class="card"><h2>전체 실험 순서 · {overall * 100:.0f}%</h2>{bar(overall)}'
            f'<div class="mut">작업 {done}/{total}개 완료 · ✓ 완료 ▶ 진행 중 ○ 대기 · 단계 %는 작업 진행률의 평균</div>'
            f'<ol class="tl">{"".join(items)}</ol></div>')


def pct(t):
    if t["state"] == "done":
        return ' <span class="pct st-done">100%</span>'
    if t["frac"] > 0:
        return f' <span class="pct st-run">{t["frac"] * 100:.0f}%</span>'
    if t["state"] == "run":
        return ' <span class="pct st-run">진행 중</span>'
    return ""


def mini_bar(frac):
    return f'<div class="bar thin"><i style="width:{max(0.0, min(1.0, frac)) * 100:.1f}%"></i></div>'


def section_results(stages, current):
    out = []
    cur_stage = current[0]["id"] if current else None
    for s in stages:
        parts = []
        for t in s["steps"]:
            body = "".join(render_result(p) for p in t.get("results") or [])
            if t.get("detail") and t["state"] != "wait":
                body = sweep_detail_html(t["detail"]) + body
            if body:
                parts.append(f'<h3><span class="st-{t["state"]}">{ICON[t["state"]]}</span> {esc(t["title"])}</h3>{body}')
        gate = s.get("gate")
        gp = rel(f"results/gates/{gate}.md") if gate else None
        if gp and os.path.exists(gp):
            parts.append(f'<h3>게이트 {esc(gate)} 판단</h3>{md_tables(gp)}')
        if not parts:
            continue
        opened = " open" if s["id"] == cur_stage else ""
        out.append(f'<details{opened}><summary>{ICON[s["state"]]} {esc(s["title"])} · {LABEL[s["state"]]}</summary>'
                   f'{"".join(parts)}</details>')
    if not out:
        return '<div class="card"><h2>단계별 결과</h2><div class="mut">아직 결과가 없습니다.</div></div>'
    return '<h2 style="margin:18px 0 0">단계별 결과</h2>' + "".join(out)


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


def page():
    now = datetime.now(KST).strftime("%m월 %d일 %H:%M:%S")
    try:
        stages, current, upload, procs = pipeline_state()
        top = section_now(current, upload) + section_timeline(stages)
        bottom = section_results(stages, current)
    except Exception as e:
        procs, top, bottom = processes(), f'<div class="card warn">실험 순서를 읽지 못했습니다: {esc(e)}</div>', ""
    left = ""
    for fn in (section_autostop, lambda: section_system(procs), section_runs):
        try:
            left += fn()
        except Exception as e:  # one broken section must not take the page down
            left += f'<div class="card mut">{esc(e)}</div>'
    left += bottom + section_log()
    # wide screens: status and results on the left, current step and full sequence on the right;
    # phones: one column with the current step and sequence first
    return (f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30">'
            f"<title>실험 현황 · CCTV-Wavelet-YOLO</title><style>{CSS}</style></head><body>"
            f'<h1>실험 현황</h1><div class="mut">CCTV-Wavelet-YOLO · {now} KST · 30초마다 새로고침</div>'
            f'<div class="cols"><div class="col-left">{left}</div><div class="col-right">{top}</div></div>'
            f"</body></html>")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == "/file":
            return self.send_file(urllib.parse.parse_qs(url.query).get("p", [""])[0])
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
