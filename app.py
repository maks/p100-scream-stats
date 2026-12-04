#!/usr/bin/env python3
"""p100-scream-stats: live generation / prefill t/s for the ink2 engine.

Polls the engine's /metrics endpoint (Prometheus text format, llama-server's names)
and serves a small auto-refreshing page on port 9090.

    python3 app.py [--port 9090] [--metrics http://127.0.0.1:8080/metrics]

Stdlib only. The page refreshes every second; the JSON API is at /api/stats.
"""
import argparse
import json
import re
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WINDOW = 5.0          # seconds of samples used for the "current" rate
SAMPLE_EVERY = 1.0    # seconds between /metrics polls
HISTORY_SECONDS = 600 # how long the graph keeps (10 min)

STATE = {
    "samples": [],        # [(t, {name: value}), ...]
    "last_ok": None,      # timestamp of the last successful /metrics fetch
    "last_error": None,   # last fetch error message
    "last_raw": None,     # last parsed counters
    "history": [],        # [(t, gen_t_s, prefill_t_s), ...]
    "sys": None,          # latest system stats dict
    "cpu_prev": None,     # (t, total, idle) for CPU% delta
    "sys_history": [],    # [(t, cpu, ram_pct, gpu_pct, vram_pct), ...]
}
LOCK = threading.Lock()

METRIC_RE = re.compile(r"^llamacpp:([a-z_]+)\s+([0-9.eE+-]+)\s*$")


def fetch_metrics(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        text = r.read().decode("utf-8", "replace")
    out = {}
    for line in text.splitlines():
        m = METRIC_RE.match(line.strip())
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def read_cpu_times():
    with open("/proc/stat") as f:
        line = f.readline()
    parts = line.split()
    vals = list(map(int, parts[1:]))
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)  # idle + iowait
    return sum(vals), idle


def read_ram():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
            if m:
                info[m.group(1)] = int(m.group(2)) * 1024
    total = info.get("MemTotal", 0)
    avail = info.get("MemAvailable", 0)
    return total, total - avail


def read_gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,utilization.memory,temperature.gpu,fan.speed",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5)
        gpus = []
        for line in out.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [x.strip() for x in line.split(",")]
            util, used, total, mem_util = [float(x) for x in parts[:4]]
            temp = float(parts[4]) if len(parts) > 4 and parts[4] not in ("[N/A]", "") else None
            fan = float(parts[5]) if len(parts) > 5 and parts[5] not in ("[N/A]", "") else None
            gpus.append({"gpu_percent": util, "gpu_mem_used_mib": used,
                         "gpu_mem_total_mib": total,
                         "gpu_mem_percent": (100.0 * used / total) if total else None,
                         "temperature_c": temp, "fan_percent": fan})
        if not gpus:
            return None
        return {"gpus": gpus, "gpu_count": len(gpus)}
    except Exception:
        return None


def sample_system():
    now = time.time()
    total, idle = read_cpu_times()
    with LOCK:
        prev = STATE["cpu_prev"]
        STATE["cpu_prev"] = (now, total, idle)
    cpu_pct = None
    if prev:
        dt = now - prev[0]
        d_total = total - prev[1]
        d_idle = idle - prev[2]
        if dt > 0 and d_total > 0:
            cpu_pct = 100.0 * (1.0 - d_idle / d_total)
    ram_total, ram_used = read_ram()
    gpu = read_gpu() or {"gpus": [], "gpu_count": 0}
    sys_stats = {
        "cpu_percent": cpu_pct,
        "ram_total": ram_total,
        "ram_used": ram_used,
        "ram_percent": (100.0 * ram_used / ram_total) if ram_total else None,
        **gpu,
    }
    with LOCK:
        STATE["sys"] = sys_stats
        STATE["sys_history"].append((now, sys_stats.get("cpu_percent"),
                                     sys_stats.get("ram_percent"),
                                     [g["gpu_percent"] for g in gpu["gpus"]],
                                     [g["gpu_mem_percent"] for g in gpu["gpus"]],
                                     [g.get("temperature_c") for g in gpu["gpus"]],
                                     [g.get("fan_percent") for g in gpu["gpus"]]))
        hcut = now - HISTORY_SECONDS
        STATE["sys_history"] = [h for h in STATE["sys_history"] if h[0] >= hcut]


def sample_loop(url):
    while True:
        try:
            counters = fetch_metrics(url)
            with LOCK:
                STATE["last_ok"] = time.time()
                STATE["last_error"] = None
                STATE["last_raw"] = counters
                STATE["samples"].append((time.time(), counters))
                cutoff = time.time() - WINDOW - 2.0
                STATE["samples"] = [s for s in STATE["samples"] if s[0] >= cutoff]
                gen = rate(STATE["samples"], "tokens_predicted_total", "tokens_predicted_seconds_total")
                prefill = rate(STATE["samples"], "prompt_tokens_total", "prompt_seconds_total")
                STATE["history"].append((time.time(), gen, prefill))
                hcut = time.time() - HISTORY_SECONDS
                STATE["history"] = [h for h in STATE["history"] if h[0] >= hcut]
        except Exception as ex:
            with LOCK:
                STATE["last_error"] = str(ex)
        try:
            sample_system()
        except Exception:
            pass
        time.sleep(SAMPLE_EVERY)


def rate(samples, num_key, den_key):
    """delta(num) / delta(den) over the window; 0.0 when nothing changed (idle)."""
    if len(samples) < 2:
        return None
    t0, c0 = samples[0]
    t1, c1 = samples[-1]
    d_num = c1.get(num_key, 0) - c0.get(num_key, 0)
    d_den = c1.get(den_key, 0) - c0.get(den_key, 0)
    if d_den <= 0 or d_num <= 0:
        return 0.0  # engine idle: current rate is 0, not unknown
    return d_num / d_den


def stats():
    with LOCK:
        samples = list(STATE["samples"])
        last_ok = STATE["last_ok"]
        last_error = STATE["last_error"]
        raw = dict(STATE["last_raw"] or {})
        sys_stats = dict(STATE["sys"] or {})

    gen_avg = raw.get("tokens_predicted_total", 0) / raw["tokens_predicted_seconds_total"] \
        if raw.get("tokens_predicted_seconds_total", 0) > 0 else None
    prefill_avg = raw.get("prompt_tokens_total", 0) / raw["prompt_seconds_total"] \
        if raw.get("prompt_seconds_total", 0) > 0 else None

    return {
        "ok": last_error is None,
        "last_ok": last_ok,
        "last_error": last_error,
        "requests_processing": int(raw.get("requests_processing", 0)),
        "generation_t_s": rate(samples, "tokens_predicted_total", "tokens_predicted_seconds_total"),
        "prefill_t_s": rate(samples, "prompt_tokens_total", "prompt_seconds_total"),
        "generation_avg_t_s": gen_avg,
        "prefill_avg_t_s": prefill_avg,
        "prompt_tokens_total": int(raw.get("prompt_tokens_total", 0)),
        "prompt_seconds_total": raw.get("prompt_seconds_total", 0.0),
        "prompt_tokens_cached_total": int(raw.get("prompt_tokens_cached_total", 0)),
        "tokens_predicted_total": int(raw.get("tokens_predicted_total", 0)),
        "tokens_predicted_seconds_total": raw.get("tokens_predicted_seconds_total", 0.0),
        "n_drafted_total": int(raw.get("n_drafted_total", 0)),
        "n_drafted_accepted_total": int(raw.get("n_drafted_accepted_total", 0)),
        "loop_turns_total": int(raw.get("loop_turns_total", 0)),
        "loop_calls_dropped_total": int(raw.get("loop_calls_dropped_total", 0)),
        **sys_stats,
    }


def history():
    with LOCK:
        return {"now": time.time(), "samples": [[t, g, p] for t, g, p in STATE["history"]]}


def sys_history():
    with LOCK:
        return {"now": time.time(), "samples": [[t, c, r, g, v, tp, f] for t, c, r, g, v, tp, f in STATE["sys_history"]]}


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>P100 Scream Stats</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
         background: #0d1117; color: #e6edf3; padding: 24px; }
  h1 { font-size: 1.1rem; font-weight: 600; letter-spacing: .04em; color: #8b949e; margin: 0 0 20px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px 18px; }
  .card .label { font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; color: #8b949e; }
  .card .value { font-size: 2rem; font-weight: 700; margin: 6px 0 2px; }
  .card .sub { font-size: .78rem; color: #8b949e; }
  .gen .value { color: #3fb950; }
  .prefill .value { color: #58a6ff; }
  .busy { color: #d29922; }
  .ok { color: #3fb950; }
  .bad { color: #f85149; }
  .totals { margin-top: 18px; display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; }
  .totals .t { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 10px 12px; font-size: .8rem; }
  .totals .t b { display: block; font-size: 1.05rem; color: #e6edf3; margin-top: 2px; }
  .totals .t span { color: #8b949e; }
  footer { margin-top: 18px; font-size: .75rem; color: #6e7681; }
  .bar { height: 8px; background: #21262d; border-radius: 4px; overflow: hidden; margin-top: 8px; }
  .bar > div { height: 100%; background: #58a6ff; border-radius: 4px; transition: width .5s; }
  .bar.cpu > div { background: #d29922; }
  .bar.ram > div { background: #bc8cff; }
  .bar.gpu > div { background: #3fb950; }
  .bar.vram > div { background: #f778ba; }
  .sys-graphs { margin-top: 18px; display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }
  .sys-graph { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px 14px; }
  .sys-graph h2 { font-size: .72rem; font-weight: 600; letter-spacing: .06em; color: #8b949e; margin: 0 0 8px; text-transform: uppercase; }
  .sys-graph canvas { width: 100%; height: 90px; display: block; }
  .graph-wrap { margin-top: 18px; background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px 16px; }
  .graph-wrap h2 { font-size: .8rem; font-weight: 600; letter-spacing: .06em; color: #8b949e; margin: 0 0 10px; text-transform: uppercase; }
  .legend { display: flex; gap: 18px; font-size: .75rem; color: #8b949e; margin-bottom: 8px; }
  .legend span::before { content: ""; display: inline-block; width: 12px; height: 3px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
  .legend .lg-gen span::before { background: #3fb950; }
  .legend .lg-prefill span::before { background: #58a6ff; }
  canvas#graph { width: 100%; height: 260px; display: block; }
</style>
</head>
<body>
<h1>😱 P100 SCREAM STATS — ink2 engine</h1>
<div class="grid">
  <div class="card gen">
    <div class="label">Generation</div>
    <div class="value" id="gen">—</div>
    <div class="sub" id="gen-avg">avg —</div>
  </div>
  <div class="card prefill">
    <div class="label">Prefill</div>
    <div class="value" id="prefill">—</div>
    <div class="sub" id="prefill-avg">avg —</div>
  </div>
  <div class="card">
    <div class="label">Status</div>
    <div class="value" id="status">—</div>
    <div class="sub" id="status-sub">—</div>
  </div>
  <div class="card">
    <div class="label">CPU</div>
    <div class="value" id="cpu">—</div>
    <div class="bar cpu"><div id="cpu-bar" style="width:0%"></div></div>
  </div>
  <div class="card">
    <div class="label">RAM</div>
    <div class="value" id="ram">—</div>
    <div class="sub" id="ram-sub">—</div>
    <div class="bar ram"><div id="ram-bar" style="width:0%"></div></div>
  </div>
  <div id="gpu-cards" style="display: contents"></div>
</div>
<div class="totals">
  <div class="t"><span>Prompt tokens</span><b id="t-prompt">—</b></div>
  <div class="t"><span>Cached tokens</span><b id="t-cached">—</b></div>
  <div class="t"><span>Predicted tokens</span><b id="t-pred">—</b></div>
  <div class="t"><span>Drafted / accepted</span><b id="t-draft">—</b></div>
  <div class="t"><span>Loop turns / dropped</span><b id="t-loop">—</b></div>
</div>
<div class="sys-graphs">
  <div class="sys-graph"><h2>CPU %</h2><canvas id="sg-cpu"></canvas></div>
  <div class="sys-graph"><h2>RAM %</h2><canvas id="sg-ram"></canvas></div>
  <div id="gpu-graphs" style="display: contents"></div>
</div>
<div class="graph-wrap">
  <h2>Last 10 minutes</h2>
  <div class="legend">
    <span class="lg-gen">Generation t/s</span>
    <span class="lg-prefill">Prefill t/s</span>
  </div>
  <canvas id="graph"></canvas>
</div>
<footer id="foot">—</footer>
<script>
const fmt = (n, d=1) => n == null ? "—" : n.toFixed(d);
const fmtInt = n => n == null ? "—" : n.toLocaleString();
const fmtBytes = b => {
  if (b == null) return "—";
  const u = ["B","KiB","MiB","GiB","TiB"];
  let i = 0, v = b;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return v.toFixed(1) + " " + u[i];
};
const setBar = (id, pct) => { document.getElementById(id).style.width = Math.max(0, Math.min(100, pct || 0)) + "%"; };
async function tick() {
  try {
    const r = await fetch("/api/stats", {cache: "no-store"});
    const s = await r.json();
    document.getElementById("gen").textContent = fmt(s.generation_t_s) + " t/s";
    document.getElementById("gen-avg").textContent = "avg " + fmt(s.generation_avg_t_s) + " t/s since start";
    document.getElementById("prefill").textContent = fmt(s.prefill_t_s) + " t/s";
    document.getElementById("prefill-avg").textContent = "avg " + fmt(s.prefill_avg_t_s) + " t/s since start";
    const st = document.getElementById("status");
    if (!s.ok) { st.textContent = "OFFLINE"; st.className = "value bad"; }
    else if (s.requests_processing) { st.textContent = "BUSY"; st.className = "value busy"; }
    else { st.textContent = "IDLE"; st.className = "value ok"; }
    document.getElementById("status-sub").textContent = s.ok ? "engine reachable" : (s.last_error || "unreachable");
    document.getElementById("t-prompt").textContent = fmtInt(s.prompt_tokens_total);
    document.getElementById("t-cached").textContent = fmtInt(s.prompt_tokens_cached_total);
    document.getElementById("t-pred").textContent = fmtInt(s.tokens_predicted_total);
    document.getElementById("t-draft").textContent = fmtInt(s.n_drafted_accepted_total) + " / " + fmtInt(s.n_drafted_total);
    document.getElementById("t-loop").textContent = fmtInt(s.loop_turns_total) + " / " + fmtInt(s.loop_calls_dropped_total);
    document.getElementById("foot").textContent = "last /metrics fetch: " + (s.last_ok ? new Date(s.last_ok * 1000).toLocaleTimeString() : "never");
    document.getElementById("cpu").textContent = fmt(s.cpu_percent) + "%";
    setBar("cpu-bar", s.cpu_percent);
    document.getElementById("ram").textContent = fmt(s.ram_percent) + "%";
    document.getElementById("ram-sub").textContent = fmtBytes(s.ram_used) + " / " + fmtBytes(s.ram_total);
    setBar("ram-bar", s.ram_percent);
    const gpus = s.gpus || [];
    const cards = document.getElementById("gpu-cards");
    if (cards.childElementCount !== gpus.length) {
      cards.innerHTML = gpus.map((g, i) => `
        <div class="card">
          <div class="label">GPU ${i}</div>
          <div class="value" id="gpu-${i}">—</div>
          <div class="bar gpu"><div id="gpu-bar-${i}" style="width:0%"></div></div>
          <div class="sub" id="vram-${i}">—</div>
          <div class="bar vram"><div id="vram-bar-${i}" style="width:0%"></div></div>
          <div class="sub" id="temp-${i}">—</div>
        </div>`).join("");
    }
    gpus.forEach((g, i) => {
      document.getElementById("gpu-" + i).textContent = fmt(g.gpu_percent) + "%";
      setBar("gpu-bar-" + i, g.gpu_percent);
      document.getElementById("vram-" + i).textContent = (g.gpu_mem_used_mib / 1024).toFixed(1) + " / " + (g.gpu_mem_total_mib / 1024).toFixed(1) + " GiB (" + fmt(g.gpu_mem_percent) + "%)";
      setBar("vram-bar-" + i, g.gpu_mem_percent);
      const temp = g.temperature_c != null ? g.temperature_c.toFixed(0) + " °C" : "—";
      const fan = g.fan_percent != null ? "fan " + g.fan_percent.toFixed(0) + "%" : "fan N/A";
      document.getElementById("temp-" + i).textContent = temp + " · " + fan;
    });
  } catch (e) {
    document.getElementById("status").textContent = "ERROR";
    document.getElementById("status").className = "value bad";
  }
}
async function drawHistory() {
  try {
    const r = await fetch("/api/history", {cache: "no-store"});
    const d = await r.json();
    const samples = d.samples || [];
    const now = d.now || Date.now() / 1000;
    const canvas = document.getElementById("graph");
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.offsetWidth, H = 260;
    canvas.width = W * dpr; canvas.height = H * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, W, H);
    const padL = 46, padR = 10, padT = 8, padB = 22;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const t0 = now - 600, t1 = now;
    const vals = samples.flatMap(s => [s[1], s[2]]).filter(v => v != null);
    const maxY = Math.max(10, ...vals) * 1.15;
    const x = t => padL + (t - t0) / (t1 - t0) * plotW;
    const y = v => padT + plotH - (v / maxY) * plotH;
    // grid + y labels
    ctx.strokeStyle = "#21262d"; ctx.fillStyle = "#6e7681"; ctx.font = "10px ui-monospace, monospace"; ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const v = maxY * i / 4, yy = y(v);
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(v.toFixed(0), padL - 6, yy + 3);
    }
    // x labels every 2 min
    ctx.textAlign = "center";
    for (let m = 10; m >= 0; m -= 2) {
      const t = t0 + (10 - m) * 60, xx = x(t);
      ctx.fillText(m === 0 ? "now" : "-" + m + "m", xx, H - 6);
    }
    // lines
    function line(idx, color) {
      ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.beginPath();
      let started = false;
      for (const [t, g, p] of samples) {
        const v = idx === 1 ? g : p;
        if (v == null) { started = false; continue; }
        const xx = x(t), yy = y(v);
        if (!started) { ctx.moveTo(xx, yy); started = true; } else ctx.lineTo(xx, yy);
      }
      ctx.stroke();
    }
    line(1, "#3fb950");
    line(2, "#58a6ff");
  } catch (e) { /* ignore */ }
}
async function drawSysGraphs() {
  try {
    const r = await fetch("/api/sys_history", {cache: "no-store"});
    const d = await r.json();
    const samples = d.samples || [];
    const now = d.now || Date.now() / 1000;
    const t0 = now - 600, t1 = now;
    const gpuCount = samples.length ? Math.max(...samples.map(s => (s[3] || []).length)) : 0;
    const graphsEl = document.getElementById("gpu-graphs");
    const hasFan = samples.some(s => (s[6] || []).some(f => f != null));
    const perGpu = hasFan ? 4 : 3;
    if (graphsEl.childElementCount !== gpuCount * perGpu) {
      graphsEl.innerHTML = Array.from({length: gpuCount}, (_, i) => `
        <div class="sys-graph"><h2>GPU ${i} %</h2><canvas id="sg-gpu-${i}"></canvas></div>
        <div class="sys-graph"><h2>GPU ${i} VRAM %</h2><canvas id="sg-vram-${i}"></canvas></div>
        <div class="sys-graph"><h2>GPU ${i} Temp °C</h2><canvas id="sg-temp-${i}"></canvas></div>
        ${hasFan ? `<div class="sys-graph"><h2>GPU ${i} Fan %</h2><canvas id="sg-fan-${i}"></canvas></div>` : ""}`).join("");
    }
    const defs = [
      ["sg-cpu", s => s[1], "#d29922"],
      ["sg-ram", s => s[2], "#bc8cff"],
      ...Array.from({length: gpuCount}, (_, i) => ["sg-gpu-" + i, s => (s[3] || [])[i], "#3fb950"]),
      ...Array.from({length: gpuCount}, (_, i) => ["sg-vram-" + i, s => (s[4] || [])[i], "#f778ba"]),
      ...Array.from({length: gpuCount}, (_, i) => ["sg-temp-" + i, s => (s[5] || [])[i], "#ff7b72"]),
      ...(hasFan ? Array.from({length: gpuCount}, (_, i) => ["sg-fan-" + i, s => (s[6] || [])[i], "#79c0ff"]) : []),
    ];
    for (const [id, get, color] of defs) {
      const canvas = document.getElementById(id);
      const isTemp = id.startsWith("sg-temp-");
      const vals = samples.map(get).filter(v => v != null);
      const maxY = isTemp ? Math.max(70, ...vals) * 1.15 : 100;
      const dpr = window.devicePixelRatio || 1;
      const W = canvas.offsetWidth, H = 90;
      canvas.width = W * dpr; canvas.height = H * dpr;
      const ctx = canvas.getContext("2d");
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, W, H);
      const padL = 30, padR = 6, padT = 6, padB = 6;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const x = t => padL + (t - t0) / (t1 - t0) * plotW;
      const y = v => padT + plotH - (v / maxY) * plotH;
      ctx.strokeStyle = "#21262d"; ctx.fillStyle = "#6e7681"; ctx.font = "9px ui-monospace, monospace"; ctx.lineWidth = 1;
      for (const v of [0, maxY / 2, maxY]) {
        const yy = y(v);
        ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
        ctx.textAlign = "right"; ctx.fillText(v.toFixed(0) + (isTemp ? "°" : "%"), padL - 4, yy + 3);
      }
      ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
      let started = false;
      for (const s of samples) {
        const v = get(s);
        if (v == null) { started = false; continue; }
        const xx = x(s[0]), yy = y(v);
        if (!started) { ctx.moveTo(xx, yy); started = true; } else ctx.lineTo(xx, yy);
      }
      ctx.stroke();
    }
  } catch (e) { /* ignore */ }
}
tick(); setInterval(tick, 1000);
drawSysGraphs(); setInterval(drawSysGraphs, 1000);
window.addEventListener("resize", drawSysGraphs);
drawHistory(); setInterval(drawHistory, 1000);
window.addEventListener("resize", drawHistory);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if path == "/api/stats":
            return self._send(200, json.dumps(stats()), "application/json")
        if path == "/api/history":
            return self._send(200, json.dumps(history()), "application/json")
        if path == "/api/sys_history":
            return self._send(200, json.dumps(sys_history()), "application/json")
        return self._send(404, "not found", "text/plain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9090)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--metrics", default="http://127.0.0.1:8080/metrics")
    args = ap.parse_args()

    t = threading.Thread(target=sample_loop, args=(args.metrics,), daemon=True)
    t.start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"p100-scream-stats: serving on http://{args.host}:{args.port} (metrics: {args.metrics})")
    server.serve_forever()


if __name__ == "__main__":
    main()
