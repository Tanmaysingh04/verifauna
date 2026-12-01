import json
import re
import socket
import subprocess
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from common import FEATS, OUT, ROOT, SPLITS, read_csv

LOG = ROOT / "logs" / "04_train_cnn.log"
EPOCH = re.compile(r"epoch (\d+): train loss ([\d.]+) acc ([\d.]+) \| val loss ([\d.]+) acc ([\d.]+)(?: \| (\d+)s)?")


def running(script):
    ps = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout.splitlines()
    return any(script in line and "python" in line.split()[0].lower() for line in ps if line.strip())


def read_json(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return []


def state():
    text = LOG.read_text(errors="ignore") if LOG.exists() else ""
    cnn = [dict(epoch=int(m[1]), train_loss=float(m[2]), train_acc=float(m[3]), val_loss=float(m[4]),
                val_acc=float(m[5]), seconds=int(m[6] or 0)) for m in EPOCH.finditer(text)]
    pictures = re.search(r"train_pictures=(\d+)", text)
    n_seq = len(read_csv(SPLITS)) if SPLITS.exists() else 0
    progress = read_json(OUT / "progress.json") or {}
    return {
        "cnn": cnn, "cnn_running": running("04_train_cnn.py"), "cnn_total": progress.get("epochs", 4),
        "batch": progress if running("04_train_cnn.py") else {},
        "pictures": int(pictures[1]) if pictures else 0,
        "last_event": LOG.stat().st_mtime if LOG.exists() else 0, "now": time.time(),
        "features": len(list(FEATS.glob("*.npz"))) if FEATS.exists() else 0, "sequences": n_seq,
        "features_running": running("05_extract_features.py"),
        "lstm": read_json(OUT / "history_lstm.json"), "lstm_running": running("06_train_lstm.py"),
        "metrics": (read_json(OUT / "metrics.json") or {}).get("test"),
    }


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Training monitor</title><link rel="icon" href="data:,">
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{--shell:#0c0d0e;--card:#1a1b1d;--card2:#232427;--line:#2e3033;--text:#f4f4f2;--muted:#8d9095;--accent:#f3d250;--alert:#e5484d}
*{box-sizing:border-box;margin:0}
body{font-family:"Poppins",-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;background:#101311;color:var(--text);
     font-size:13px;padding:28px;display:grid;place-items:start center;min-height:100vh;-webkit-font-smoothing:antialiased}
.shell{width:min(1240px,100%);background:var(--shell);border-radius:34px;padding:26px;display:grid;gap:20px;
       grid-template-columns:repeat(12,minmax(0,1fr));box-shadow:0 40px 120px rgba(0,0,0,.55)}
.card{background:var(--card);border-radius:26px;padding:24px}
.eyebrow{font-size:9.5px;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:500}
header{grid-column:1/-1;display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;padding:2px 6px}
h1{font-size:24px;font-weight:600;letter-spacing:-.01em}
.chip{background:var(--card);border-radius:11px;height:38px;padding:0 14px;display:flex;align-items:center;gap:9px;font-weight:500}
.dot{width:10px;height:10px;border-radius:50%;background:var(--muted)}
.live .dot{background:var(--alert);animation:b 1.1s infinite}@keyframes b{50%{opacity:.25}}
.steps{grid-column:1/-1;display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.step{background:var(--card2);border-radius:16px;padding:16px 18px;display:grid;gap:8px;opacity:.55}
.step.on{opacity:1;outline:1.5px solid var(--accent)}.step.done{opacity:1}
.step b{font-weight:600;font-size:14px}.step .v{font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
.bar{height:3px;background:var(--line);border-radius:3px;overflow:hidden}.bar i{display:block;height:100%;background:var(--accent);transition:width .6s}
.big{grid-column:span 8}.side{grid-column:span 4;display:grid;gap:18px;align-content:start}
.half{grid-column:span 6}
.num{font-size:34px;font-weight:600;letter-spacing:-.02em;font-variant-numeric:tabular-nums}.num.a{color:var(--accent)}
.sub{color:var(--muted);font-size:11.5px;margin-top:2px}
svg{width:100%;height:auto;display:block;margin-top:14px}
.legend{display:flex;gap:16px;margin-top:10px;color:var(--muted);font-size:11.5px}
.legend i{display:inline-block;width:18px;height:2px;vertical-align:middle;margin-right:6px;background:#fff}.legend i.v{background:var(--accent)}
table{width:100%;border-collapse:collapse;margin-top:12px;font-variant-numeric:tabular-nums}
th{font-size:9.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:500;text-align:right;padding:6px 0}
td{text-align:right;padding:7px 0;border-top:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
@media(max-width:900px){.big,.side,.half{grid-column:1/-1}.steps{grid-template-columns:1fr 1fr}body{padding:12px}.shell{padding:16px;border-radius:24px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body><main class="shell">
<header><div><div class="eyebrow">Wildlife sequence classifier</div><h1>Training monitor</h1></div>
<div class="chip" id="status"><span class="dot"></span><span id="statusText">connecting</span></div></header>
<section class="steps">
  <div class="step" id="s1"><div class="eyebrow">Step 1</div><b>CNN fine-tuning</b><div class="v" id="s1v">waiting</div><div class="bar"><i id="s1b" style="width:0"></i></div></div>
  <div class="step" id="s2"><div class="eyebrow">Step 2</div><b>Frame features</b><div class="v" id="s2v">waiting</div><div class="bar"><i id="s2b" style="width:0"></i></div></div>
  <div class="step" id="s3"><div class="eyebrow">Step 3</div><b>LSTM training</b><div class="v" id="s3v">waiting</div><div class="bar"><i id="s3b" style="width:0"></i></div></div>
  <div class="step" id="s4"><div class="eyebrow">Step 4</div><b>Test evaluation</b><div class="v" id="s4v">waiting</div><div class="bar"><i id="s4b" style="width:0"></i></div></div>
</section>
<section class="card big"><div class="eyebrow">CNN, accuracy per epoch (single pictures)</div><svg id="c1" viewBox="0 0 700 260"></svg>
  <div class="legend"><span><i></i>training</span><span><i class="v"></i>validation</span></div>
  <table id="t1"></table></section>
<div class="side">
  <section class="card"><div class="eyebrow">CNN validation accuracy</div><div class="num a" id="n1">--</div><div class="sub" id="n1s">no epoch finished yet</div></section>
  <section class="card"><div class="eyebrow">Current epoch</div><div class="num" id="n2">--</div><div class="sub" id="n2s">&nbsp;</div><div class="bar" style="margin-top:14px"><i id="n2b" style="width:0"></i></div></section>
  <section class="card"><div class="eyebrow">LSTM validation accuracy (sequences)</div><div class="num a" id="n3">--</div><div class="sub" id="n3s">starts after the features are ready</div></section>
</div>
<section class="card half"><div class="eyebrow">CNN, loss per epoch</div><svg id="c2" viewBox="0 0 520 220"></svg></section>
<section class="card half"><div class="eyebrow">LSTM, accuracy per epoch</div><svg id="c3" viewBox="0 0 520 220"></svg></section>
</main><script>
const $=id=>document.getElementById(id),pct=p=>(p*100).toFixed(1)+"%";
function chart(el,rows,keys,W,H,total,lo,hi){
  const L=40,R=12,T=10,B=24,x=e=>L+(total<2?0:(e-1)*(W-L-R)/(total-1)),y=v=>T+(hi-v)*(H-T-B)/(hi-lo);let s="";
  for(let k=0;k<=4;k++){const v=lo+k*(hi-lo)/4;s+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="#2e3033"/><text x="${L-8}" y="${y(v)+3}" text-anchor="end" font-size="10" fill="#8d9095">${hi<=1?Math.round(v*100)+"%":v.toFixed(1)}</text>`}
  for(let e=1;e<=total;e+=Math.max(1,Math.ceil(total/10)))s+=`<text x="${x(e)}" y="${H-6}" text-anchor="middle" font-size="10" fill="#8d9095">${e}</text>`;
  keys.forEach(([k,c])=>{if(!rows.length)return;const p=rows.map(r=>`${x(r.epoch)},${y(Math.min(hi,Math.max(lo,r[k])))}`).join(" ");
    s+=`<polyline points="${p}" fill="none" stroke="${c}" stroke-width="2" stroke-linejoin="round"/>`+rows.map(r=>`<circle cx="${x(r.epoch)}" cy="${y(Math.min(hi,Math.max(lo,r[k])))}" r="3" fill="${c}"/>`).join("")});
  if(!rows.length)s+=`<text x="${W/2}" y="${H/2}" text-anchor="middle" font-size="12" fill="#5d6065">waiting for the first epoch</text>`;
  el.innerHTML=s}
function step(id,cls){$(id).className="step "+cls}
async function tick(){let d;try{d=await(await fetch("/state")).json()}catch(e){$("statusText").textContent="monitor stopped";$("status").classList.remove("live");return}
  const live=d.cnn_running||d.features_running||d.lstm_running;$("status").classList.toggle("live",live);
  $("statusText").textContent=d.cnn_running?"CNN training":d.features_running?"extracting features":d.lstm_running?"LSTM training":"idle";
  const c=d.cnn,E=d.cnn_total,done=c.length,per=c.length?c.reduce((a,r)=>a+r.seconds,0)/c.length:600;
  chart($("c1"),c,[["train_acc","#fff"],["val_acc","#f3d250"]],700,260,E,.5,1);
  chart($("c2"),c,[["train_loss","#fff"],["val_loss","#f3d250"]],520,220,E,.4,1.8);
  chart($("c3"),d.lstm,[["train_acc","#fff"],["val_acc","#f3d250"]],520,220,Math.max(40,d.lstm.length),.5,1);
  $("t1").innerHTML="<tr><th>Epoch</th><th>Train loss</th><th>Train acc</th><th>Val loss</th><th>Val acc</th><th>Time</th></tr>"+c.map(r=>`<tr><td>${r.epoch} / ${E}</td><td>${r.train_loss.toFixed(3)}</td><td>${pct(r.train_acc)}</td><td>${r.val_loss.toFixed(3)}</td><td>${pct(r.val_acc)}</td><td>${Math.round(r.seconds/60)} min</td></tr>`).join("");
  if(c.length){const best=Math.max(...c.map(r=>r.val_acc));$("n1").textContent=pct(best);$("n1s").textContent=`best of ${done} finished epoch${done>1?"s":""}`}
  let frac=0;
  if(d.cnn_running&&done<E){const el=d.now-d.last_event;
    if(d.batch.batch){frac=d.batch.batch/d.batch.batches;$("n2s").textContent=`batch ${d.batch.batch} of ${d.batch.batches}, loss ${d.batch.loss.toFixed(3)}`}
    else{frac=Math.min(.99,el/per);$("n2s").textContent=`${Math.floor(el/60)} min ${Math.floor(el%60)} s in, about ${Math.round(per/60)} min per epoch (estimate from time)`}
    $("n2").textContent=`${done+1} / ${E}`}else{$("n2").textContent=done?`${done} / ${E}`:"--";$("n2s").textContent=done>=E?"all epochs finished":"not running"}
  $("n2b").style.width=frac*100+"%";
  const p1=Math.min(1,(done+frac)/E);$("s1b").style.width=p1*100+"%";$("s1v").textContent=`${done} of ${E} epochs, ${d.pictures.toLocaleString()} pictures`;
  step("s1",d.cnn_running?"on":done>=E?"done":"");
  const p2=d.sequences?d.features/d.sequences:0;$("s2b").style.width=p2*100+"%";$("s2v").textContent=`${d.features} of ${d.sequences} sequences`;
  step("s2",d.features_running?"on":p2>=1?"done":"");
  const l=d.lstm;$("s3b").style.width=Math.min(100,l.length/40*100)+"%";$("s3v").textContent=l.length?`${l.length} epochs`:"waiting";
  step("s3",d.lstm_running?"on":l.length?"done":"");
  if(l.length){$("n3").textContent=pct(Math.max(...l.map(r=>r.val_acc)));$("n3s").textContent=`best of ${l.length} epochs`}
  if(d.metrics){const m=d.metrics["CNN + LSTM"];$("s4v").textContent=`accuracy ${pct(m.accuracy)}, F1 ${m.f1.toFixed(3)}`;$("s4b").style.width="100%";step("s4","done")}
}
tick();setInterval(tick,3000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body, kind = (json.dumps(state()).encode(), "application/json") if self.path == "/state" else (PAGE.encode(), "text/html")
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    print(f"Training monitor: {url}   (press Ctrl+C to stop)", flush=True)
    webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
