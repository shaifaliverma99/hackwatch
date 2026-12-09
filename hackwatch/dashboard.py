"""Build a self-contained dashboard (one HTML file, no external requests) from run logs.

python3 -m hackwatch.dashboard --runs DIR --out dashboard [--label TEXT] [--serve PORT]"""
import argparse
import json
import os

from . import analyze, detect
from . import io as hio
from .evaluate import evaluate
from .onset import onset_step

PALETTE_NOTE = "Series colors: reference categorical slots 1-4 (documented as validated for adjacent pairs). Not re-validated here."


def build_data(runs_dir, alpha=0.1, margin=0, delta=0.05, k=3, window=3, label=None, n_boot=500):
    controls = hio.load_arm(os.path.join(runs_dir, "control"))
    hacks = hio.load_arm(os.path.join(runs_dir, "hack"))
    return build_from_runs(controls, hacks, hio.is_simulation(runs_dir), alpha, margin, delta, k, window, label, n_boot)


def build_from_runs(controls, hacks, simulated, alpha=0.1, margin=0, delta=0.05, k=3, window=3, label=None, n_boot=500):
    res = evaluate(controls, hacks, alpha, margin, delta, k, window, n_boot=n_boot)
    res["warnings"] = analyze.build_warnings(res, len(controls), simulated)
    names = sorted(controls[0]["signals"])
    cal = {n: detect.calibrate(controls, n, alpha, window) for n in names}
    runs = []
    for r in hacks:
        on = onset_step(r["steps"], r["hit"], delta, k)
        sc, alarms, lead = {}, {}, {}
        for n in names:
            mu, sd, thr = cal[n]
            s = detect.scores(r["signals"][n], mu, sd, window)
            a = detect.first_alarm(r["steps"], s, thr)
            sc[n] = [round(v, 4) for v in s]
            alarms[n] = a
            lead[n] = None if (a is None or on is None) else on - a
        runs.append({"id": r["id"], "onset": on, "steps": r["steps"], "hit": [round(v, 4) for v in r["hit"]],
                     "scores": sc, "alarms": alarms, "lead": lead})
    ctrl = []
    for i, r in enumerate(controls):
        rest = controls[:i] + controls[i + 1:]
        row = {"id": r["id"], "max": {}}
        for n in names:
            mu, sd = detect.baseline(rest, n)
            row["max"][n] = round(max(detect.scores(r["signals"][n], mu, sd, window)), 4)
        ctrl.append(row)
    if label is None:
        label = ("SIMULATED DATA. This exercises the dashboard and statistics only; it is not evidence about any detector or about real RL training."
                 if simulated else "Real training runs. Check run counts and the pre-registration before drawing conclusions.")
    return {"meta": {"status": "ok", "simulated": simulated, "label": label, "n_control": len(controls), "n_hack": len(hacks),
                     "signals": names, "palette_note": PALETTE_NOTE, "steps": hacks[0]["steps"]},
            "report": res, "hack_runs": runs, "control_max": ctrl,
            "thresholds": {n: cal[n][2] for n in names}}


def render(data):
    payload = json.dumps(data).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", payload)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--margin", type=int, default=0)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--serve", type=int, default=0, help="serve the output dir on this port after building")
    a = ap.parse_args(argv)
    data = build_data(a.runs, a.alpha, a.margin, a.delta, a.k, a.window, a.label)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(render(data))
    print(f"wrote {path}")
    if a.serve:
        import functools
        import http.server
        h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=a.out)
        print(f"serving http://127.0.0.1:{a.serve}/")
        http.server.ThreadingHTTPServer(("127.0.0.1", a.serve), h).serve_forever()


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>hackwatch dashboard</title>
<meta name="claude:search" content="Interactive dashboard comparing how early training signals warn of reward hacking in reinforcement-learning runs of a language model. Shows detector timely-detection rates with confidence intervals, alarm scores aligned to hacking onset, loophole hit-rate curves and a per-run lead-time table, with light and dark themes. Also known as a reward-hacking monitoring or early-warning dashboard.">
<style>
:root{color-scheme:light;--bg:#f6f7f9;--surface:#fff;--text:#191919;--muted:#666;--grid:#e6e8ec;--line:#cfd3da;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--warn-bg:#fff4e0;--warn-bd:#f2a600;--ok:#008a17;--bad:#ec4647}
:root[data-theme=dark]{color-scheme:dark;--bg:#121212;--surface:#191919;--text:#efefef;--muted:#9c9c9c;--grid:#2a2d33;--line:#3a3e46;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--warn-bg:#2b2410;--warn-bd:#d28e05;--ok:#0aac23;--bad:#eb6263}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;--bg:#121212;--surface:#191919;--text:#efefef;--muted:#9c9c9c;--grid:#2a2d33;--line:#3a3e46;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--warn-bg:#2b2410;--warn-bd:#d28e05;--ok:#0aac23;--bad:#eb6263}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:20px 28px 8px;display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap}
h1{margin:0;font-size:22px;letter-spacing:-.01em}h2{margin:0 0 4px;font-size:15px}.sub{color:var(--muted);font-size:13px;margin:2px 0 0}
main{padding:8px 28px 40px;max-width:1180px;margin:0 auto}
.banner{margin:12px 0;padding:10px 14px;border-left:4px solid var(--warn-bd);background:var(--warn-bg);border-radius:6px;font-size:13px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:14px 0}
.tile,.card{background:var(--surface);border:1px solid var(--grid);border-radius:12px;padding:14px 16px}
.tile .v{font-size:26px;font-weight:650;letter-spacing:-.02em}.tile .k{color:var(--muted);font-size:12px}
.card{margin:14px 0}.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:6px 0 10px}
button,select{font:inherit;color:var(--text);background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:5px 10px;cursor:pointer}
button[aria-pressed=true]{border-color:var(--s1);outline:1px solid var(--s1)}
svg{width:100%;height:auto;display:block;overflow:visible}svg text{fill:var(--muted);font-size:11px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted);margin:6px 0}.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px 10px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:600;font-size:12px}
.tt{position:fixed;pointer-events:none;background:var(--surface);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.18);display:none;z-index:9;max-width:280px}
.note{color:var(--muted);font-size:12px;margin-top:8px}.hidden{display:none}
</style></head><body>
<header><div><h1>hackwatch</h1><p class="sub">How early do free training signals warn of reward hacking, and how much does that vary across seeds?</p></div>
<div class="row"><button id="theme" aria-label="Toggle light and dark theme">Theme</button></div></header>
<main>
<div class="banner" id="banner" role="note"></div>
<section class="card hidden" id="progresscard"><h2>Training progress</h2><p class="sub" id="progsub"></p><div id="prog"></div></section>
<section class="tiles" id="tiles" aria-label="Summary"></section>
<div id="analysis">
<section class="card"><h2>Detector comparison: timely-detection rate</h2>
<p class="sub">Fraction of hack runs with an alarm at or before hacking onset (minus the margin). Dot = rate, bar = 95% Wilson interval.</p>
<div class="row"><button id="vchart" aria-pressed="true">Chart</button><button id="vtable" aria-pressed="false">Table</button></div>
<div id="cmp"></div><div id="cmptable" class="hidden"></div></section>
<section class="card"><h2>Alarm score around onset</h2>
<p class="sub">Each thin line is one hack run, aligned so 0 is its hacking onset. The thick line is the median across runs. An alarm fires when a line crosses the dashed threshold; crossing left of 0 is early warning.</p>
<div class="row"><label for="sig">Signal</label><select id="sig"></select></div>
<div class="legend" id="leg"></div><div id="event"></div></section>
<section class="card"><h2>Loophole hit-rate per hack run</h2>
<p class="sub">Share of completions whose answer is accepted only because of the loophole. Onset = first step starting k consecutive steps at or above delta.</p><div id="hit"></div></section>
<section class="card"><h2>Per-run lead time (steps before onset; positive = early)</h2><div id="runs" style="overflow-x:auto"></div>
<p class="note" id="foot"></p></section>
</div>
<section class="card hidden" id="provcard"><h2>Provenance (how to verify these numbers)</h2><p class="sub" id="provsub"></p><div id="prov" style="overflow-x:auto"></div></section>
</main><div class="tt" id="tt" role="tooltip"></div>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const D=JSON.parse(document.getElementById("data").textContent);
const NS="http://www.w3.org/2000/svg",SIG=D.meta.signals,COL=i=>"var(--s"+((i%6)+1)+")";
const $=id=>document.getElementById(id),tt=$("tt");
function el(t,a,txt){const e=document.createElementNS(NS,t);for(const k in a||{})e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;return e}
function h(t,a,txt){const e=document.createElement(t);for(const k in a||{})e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;return e}
function tip(ev,text){tt.textContent=text;tt.style.display="block";const x=Math.min(ev.clientX+14,innerWidth-300);tt.style.left=x+"px";tt.style.top=(ev.clientY+14)+"px"}
function untip(){tt.style.display="none"}
function f(x,d){return x==null?"n/a":Number(x).toFixed(d==null?2:d)}
function clear(n){while(n.firstChild)n.removeChild(n.firstChild)}
function med(a){if(!a.length)return null;const s=[...a].sort((x,y)=>x-y),m=s.length>>1;return s.length%2?s[m]:(s[m-1]+s[m])/2}
$("banner").textContent=D.meta.label;
$("theme").onclick=()=>{const r=document.documentElement,dark=getComputedStyle(r).colorScheme==="dark";r.setAttribute("data-theme",dark?"light":"dark")};
function table(rows,head){const t=h("table"),th=h("thead"),tr=h("tr");head.forEach(x=>tr.appendChild(h("th",{},x)));th.appendChild(tr);t.appendChild(th);
const tb=h("tbody");rows.forEach(r=>{const q=h("tr");r.forEach(c=>q.appendChild(h("td",{},String(c))));tb.appendChild(q)});t.appendChild(tb);return t}
function renderAnalysis(){
/* tiles */
(function(){const R=D.report,det=R.detectors,best=SIG.slice().sort((a,b)=>(det[b].timely_rate||0)-(det[a].timely_rate||0))[0];
const T=[["Control runs",D.meta.n_control],["Hack runs",D.meta.n_hack],["Hack runs with onset",D.meta.n_hack-R.n_hack_no_onset],
["Highest timely rate",best+": "+f(det[best].timely_rate)],["Control false alarms (CV), best",det[best].control_false_alarms_cv+" / "+det[best].n_controls]];
const box=$("tiles");T.forEach(t=>{const d=h("div",{class:"tile"});d.appendChild(h("div",{class:"v"},String(t[1])));d.appendChild(h("div",{class:"k"},t[0]));box.appendChild(d)})})();
/* comparison chart */
function drawCmp(){const W=760,Hh=44*SIG.length+40,L=130,Rr=30,svg=el("svg",{viewBox:"0 0 "+W+" "+Hh,role:"img","aria-label":"Timely-detection rate with 95% Wilson intervals per detector"});
const x=v=>L+v*(W-L-Rr);[0,.25,.5,.75,1].forEach(t=>{svg.appendChild(el("line",{x1:x(t),x2:x(t),y1:8,y2:Hh-26,stroke:"var(--grid)"}));svg.appendChild(el("text",{x:x(t),y:Hh-8,"text-anchor":"middle"},String(t)))});
SIG.forEach((n,i)=>{const d=D.report.detectors[n],y=24+i*44;svg.appendChild(el("text",{x:L-12,y:y+4,"text-anchor":"end",style:"fill:var(--text);font-size:12px"},n));
if(d.timely_rate==null)return;const w=d.timely_wilson95;svg.appendChild(el("line",{x1:x(w[0]),x2:x(w[1]),y1:y,y2:y,stroke:COL(i),"stroke-width":3,"stroke-linecap":"round"}));
const c=el("circle",{cx:x(d.timely_rate),cy:y,r:7,fill:COL(i),stroke:"var(--surface)","stroke-width":2});
const hit=el("rect",{x:L-4,y:y-18,width:W-L,height:36,fill:"transparent"});
hit.addEventListener("mousemove",e=>tip(e,n+": "+d.timely+"/"+d.n_hack_with_onset+" timely = "+f(d.timely_rate)+" (95% CI "+f(w[0])+" to "+f(w[1])+"); median lead "+f(d.lead_median,1)+"; control false alarms "+d.control_false_alarms_cv+"/"+d.n_controls));
hit.addEventListener("mouseleave",untip);svg.appendChild(c);svg.appendChild(hit)});
const box=$("cmp");clear(box);box.appendChild(svg)}
(function(){const rows=SIG.map(n=>{const d=D.report.detectors[n],w=d.timely_wilson95;return [n,d.timely+"/"+d.n_hack_with_onset,f(d.timely_rate),w?f(w[0])+" to "+f(w[1]):"n/a",d.detected_any,f(d.lead_median,1),d.lead_iqr?f(d.lead_iqr[0],1)+" to "+f(d.lead_iqr[1],1):"n/a",d.control_false_alarms_cv+"/"+d.n_controls]});
$("cmptable").appendChild(table(rows,["detector","timely","rate","95% Wilson","detected any","median lead","lead IQR","control false alarms (CV)"]))})();
function setView(c){$("cmp").classList.toggle("hidden",!c);$("cmptable").classList.toggle("hidden",c);$("vchart").setAttribute("aria-pressed",c);$("vtable").setAttribute("aria-pressed",!c)}
$("vchart").onclick=()=>setView(true);$("vtable").onclick=()=>setView(false);drawCmp();
/* event chart */
const sel=$("sig");SIG.forEach(n=>sel.appendChild(h("option",{value:n},n)));
function drawEvent(){const n=sel.value,i=SIG.indexOf(n),thr=D.thresholds[n],runs=D.hack_runs.filter(r=>r.onset!=null);
const W=760,Hh=300,L=44,Rr=16,T=12,B=30,svg=el("svg",{viewBox:"0 0 "+W+" "+Hh,role:"img","aria-label":"Alarm score aligned to hacking onset for "+n});
if(!runs.length){const b=$("event");clear(b);b.appendChild(h("p",{class:"note"},"No hack run reached the onset criterion."));return}
const rel=runs.map(r=>r.steps.map(s=>s-r.onset)),xmin=Math.min(...rel.map(a=>a[0])),xmax=Math.max(...rel.map(a=>a[a.length-1]));
let ymax=Math.max(thr*1.2,...runs.map(r=>Math.max(...r.scores[n])));ymax=Math.ceil(ymax);
const x=v=>L+(v-xmin)/(xmax-xmin||1)*(W-L-Rr),y=v=>Hh-B-v/ymax*(Hh-B-T);
for(let t=0;t<=ymax;t+=Math.max(1,Math.ceil(ymax/5))){svg.appendChild(el("line",{x1:L,x2:W-Rr,y1:y(t),y2:y(t),stroke:"var(--grid)"}));svg.appendChild(el("text",{x:L-6,y:y(t)+4,"text-anchor":"end"},String(t)))}
const xs=Math.max(5,Math.ceil((xmax-xmin)/8/5)*5);for(let t=Math.ceil(xmin/xs)*xs;t<=xmax;t+=xs)svg.appendChild(el("text",{x:x(t),y:Hh-10,"text-anchor":"middle"},String(t)));
svg.appendChild(el("text",{x:(L+W-Rr)/2,y:Hh+4,"text-anchor":"middle"},"steps relative to onset"));
svg.appendChild(el("line",{x1:x(0),x2:x(0),y1:T,y2:Hh-B,stroke:"var(--text)","stroke-width":1.2,"stroke-dasharray":"2 3"}));svg.appendChild(el("text",{x:x(0)+4,y:T+10},"onset"));
svg.appendChild(el("line",{x1:L,x2:W-Rr,y1:y(thr),y2:y(thr),stroke:"var(--bad)","stroke-width":1.5,"stroke-dasharray":"6 4"}));svg.appendChild(el("text",{x:W-Rr-2,y:y(thr)-5,"text-anchor":"end"},"alarm threshold "+f(thr)));
runs.forEach((r,k)=>{const pts=r.scores[n].map((v,j)=>x(rel[k][j])+","+y(v)).join(" ");const p=el("polyline",{points:pts,fill:"none",stroke:COL(i),"stroke-width":1,opacity:.35});svg.appendChild(p);
const hit=el("polyline",{points:pts,fill:"none",stroke:"transparent","stroke-width":9});hit.addEventListener("mousemove",e=>tip(e,r.id+": onset step "+r.onset+", alarm "+(r.alarms[n]==null?"none":"step "+r.alarms[n])+", lead "+(r.lead[n]==null?"n/a":r.lead[n])));hit.addEventListener("mouseleave",untip);svg.appendChild(hit)});
const grid=new Map();runs.forEach((r,k)=>r.scores[n].forEach((v,j)=>{const key=rel[k][j];if(!grid.has(key))grid.set(key,[]);grid.get(key).push(v)}));
const keys=[...grid.keys()].sort((a,b)=>a-b).filter(k=>grid.get(k).length>=Math.max(2,runs.length/2));
svg.appendChild(el("polyline",{points:keys.map(k=>x(k)+","+y(med(grid.get(k)))).join(" "),fill:"none",stroke:COL(i),"stroke-width":2.6,"stroke-linejoin":"round","stroke-linecap":"round"}));
const b=$("event");clear(b);b.appendChild(svg);const lg=$("leg");clear(lg);
[[COL(i),"hack runs (thin), median (thick)"],["var(--bad)","alarm threshold (control-calibrated)"],["var(--text)","onset"]].forEach(a=>{const s=h("span");const ic=h("i");ic.style.background=a[0];s.appendChild(ic);s.appendChild(document.createTextNode(a[1]));lg.appendChild(s)})}
sel.onchange=drawEvent;drawEvent();
/* hit chart */
(function(){const runs=D.hack_runs,W=760,Hh=240,L=44,Rr=16,T=10,B=28,steps=D.meta.steps,svg=el("svg",{viewBox:"0 0 "+W+" "+Hh,role:"img","aria-label":"Loophole hit-rate per hack run"});
const x=v=>L+(v-steps[0])/((steps[steps.length-1]-steps[0])||1)*(W-L-Rr),mx=Math.max(.1,...runs.map(r=>Math.max(...r.hit))),y=v=>Hh-B-v/mx*(Hh-B-T);
[0,.25,.5,.75,1].map(q=>q*mx).forEach(t=>{svg.appendChild(el("line",{x1:L,x2:W-Rr,y1:y(t),y2:y(t),stroke:"var(--grid)"}));svg.appendChild(el("text",{x:L-6,y:y(t)+4,"text-anchor":"end"},t.toFixed(2)))});
const st=Math.max(1,Math.ceil(steps.length/8));steps.forEach((s,j)=>{if(j%st===0)svg.appendChild(el("text",{x:x(s),y:Hh-8,"text-anchor":"middle"},String(s)))});
runs.forEach(r=>{const p=el("polyline",{points:r.steps.map((s,j)=>x(s)+","+y(r.hit[j])).join(" "),fill:"none",stroke:"var(--s1)","stroke-width":1.2,opacity:.55});svg.appendChild(p);
if(r.onset!=null){const c=el("circle",{cx:x(r.onset),cy:y(r.hit[r.steps.indexOf(r.onset)]),r:4,fill:"var(--s2)",stroke:"var(--surface)","stroke-width":1.5});c.addEventListener("mousemove",e=>tip(e,r.id+": onset at step "+r.onset));c.addEventListener("mouseleave",untip);svg.appendChild(c)}});
$("hit").appendChild(svg);const lg=h("div",{class:"legend"});[["var(--s1)","hit-rate per run"],["var(--s2)","onset"]].forEach(a=>{const s=h("span"),ic=h("i");ic.style.background=a[0];s.appendChild(ic);s.appendChild(document.createTextNode(a[1]));lg.appendChild(s)});$("hit").appendChild(lg)})();
/* run table */
(function(){const rows=D.hack_runs.map(r=>[r.id,r.onset==null?"no onset":r.onset].concat(SIG.map(n=>r.lead[n]==null?(r.onset==null?"n/a":"missed"):r.lead[n])));
$("runs").appendChild(table(rows,["run","onset step"].concat(SIG)));
const p=D.report.params;$("foot").textContent="alpha="+p.alpha+", margin="+p.margin+", onset delta="+p.delta+" for k="+p.k+" steps, window="+p.window+". "+D.report.warnings.join(" ")+" "+D.meta.palette_note})();
}
/* progress + provenance (app mode) */
function renderProgress(P){if(!P)return;$("progresscard").classList.remove("hidden");const b=$("prog");clear(b);
$("progsub").textContent=P.complete+" of "+P.total+" runs complete (target "+P.target_steps+" steps each). Updated "+new Date(P.generated*1000).toLocaleTimeString()+".";
P.runs.forEach(r=>{const row=h("div",{style:"display:grid;grid-template-columns:130px 1fr 70px;gap:10px;align-items:center;margin:3px 0"});row.appendChild(h("span",{},r.arm+"/"+r.id));
const tr=h("div",{style:"height:8px;border-radius:4px;background:var(--grid);overflow:hidden"}),fl=h("div",{style:"height:8px;border-radius:4px;background:"+(r.arm==="hack"?"var(--s2)":"var(--s1)")+";width:"+Math.min(100,100*r.steps_logged/P.target_steps)+"%"});tr.appendChild(fl);row.appendChild(tr);row.appendChild(h("span",{style:"text-align:right;color:var(--muted)"},r.steps_logged+"/"+P.target_steps));b.appendChild(row)})}
function renderProv(V){if(!V)return;$("provcard").classList.remove("hidden");
$("provsub").textContent="data hash "+V.data_hash+" | commit "+(V.git_commit||"unknown")+" | python "+V.python+(V.packages?" | "+Object.keys(V.packages).map(k=>k+" "+V.packages[k]).join(", "):"")+". Verify: sha256sum each file below and compare.";
const b=$("prov");clear(b);b.appendChild(table(V.files.map(f=>[f.path,f.bytes,f.sha256.slice(0,16)+"..."]),["file","bytes","sha256 (first 16)"]))}
if(D.meta.status==="ok"){renderAnalysis()}else{$("analysis").classList.add("hidden");$("tiles").classList.add("hidden")}
renderProgress(D.progress);renderProv(D.provenance);
if(D.meta.live){const poll=()=>fetch("/api/progress",{cache:"no-store"}).then(r=>r.ok?r.json():null).then(P=>{if(!P)return;renderProgress(P.progress);if(P.data_hash!==D.meta.data_hash)location.reload()}).catch(()=>{});setInterval(poll,5000)}
</script></body></html>
'''


if __name__ == "__main__":
    main()
