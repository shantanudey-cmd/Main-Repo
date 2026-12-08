#!/usr/bin/env python3
"""
Digital Twin Demo  -  one file, Python standard library only (no pip install).

What it shows
-------------
  PHYSICAL MACHINE (a simulated motor-driven machine)
        |  uplink:   sensor data  (temperature, vibration, speed, power)   --> HTTP POST
        v
  DIGITAL TWIN (physics model + state estimation + what-if + optimiser)
        |  downlink: commands     (speed setpoint, cooling setpoint)       <-- HTTP GET
        v
  PHYSICAL MACHINE applies the new setpoints and operations improve.

Run:   python digital_twin_demo.py        then open  http://127.0.0.1:8000
Stop:  press Ctrl+C in the console window.

All numbers are ILLUSTRATIVE teaching values, not data from a real machine.
Simulated time: 1 real second = 1 minute of machine time.
"""

import argparse
import collections
import http.client
import json
import math
import random
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

# --------------------------------------------------------------------------
# 1. THE PHYSICS (shared equations). The plant uses the TRUE parameters,
#    the twin uses its ESTIMATED parameters in the very same equations.
# --------------------------------------------------------------------------
NOMINAL_RPM = 1500.0
AMBIENT_C = 25.0
T_WARN = 80.0        # deg C : above this the machine derates (loses output)
V_WARN = 3.0         # mm/s  : above this the machine derates
V_TRIP = 4.5         # mm/s  : at this level output is zero (protective trip)
IMB_FAIL = 0.60      # imbalance level treated as end of life
TAU_THERMAL = 15.0   # ticks (minutes) : thermal time constant
WEAR_K = 0.004       # imbalance growth per hour = WEAR_K * vibration^2
ROTOR_COST = 1500.0  # cost of a full wear-out (rebalance/replace), illustrative
UNIT_VALUE = 1.0     # value of one unit produced
KWH_COST = 1.0       # cost of one kWh (illustrative)


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def vib_model(speed, imb):
    """Vibration (mm/s) rises with speed squared and with rotor imbalance."""
    s = speed / NOMINAL_RPM
    return 0.4 + 1.2 * s * s * (0.5 + 3.0 * imb)


def temp_eq(speed, cooling, imb, eff):
    """Steady-state temperature (deg C). Heat = friction/load + vibration losses.
    Cooling removes up to 60% of the heat, scaled by cooler effectiveness."""
    s = speed / NOMINAL_RPM
    heat = 40.0 * s * s + 8.0 * vib_model(speed, imb)
    return AMBIENT_C + heat * (1.0 - 0.6 * (cooling / 100.0) * eff)


def power_kw(speed, cooling):
    s = speed / NOMINAL_RPM
    return 4.0 * s ** 3 + 2.0 * cooling / 100.0


def derate(temp, vib):
    d_t = 1.0 - clamp((temp - T_WARN) / 20.0, 0.0, 1.0)
    d_v = 1.0 - clamp((vib - V_WARN) / (V_TRIP - V_WARN), 0.0, 1.0)
    return d_t * d_v


def kpis_at(speed, temp, vib, cooling, imb):
    """Operating KPIs for a given operating point."""
    s = speed / NOMINAL_RPM
    out = 100.0 * s * derate(temp, vib)            # units per hour
    kw = power_kw(speed, cooling)
    wear = WEAR_K * vib * vib                      # imbalance growth per hour
    wear_cost = wear / IMB_FAIL * ROTOR_COST       # cost per hour
    net = out * UNIT_VALUE - kw * KWH_COST - wear_cost
    rul = (IMB_FAIL - imb) / wear if imb < IMB_FAIL else 0.0
    return {"temp": temp, "vib": vib, "output": out, "power": kw,
            "rul_h": rul, "net": net}


def steady_kpis(speed, cooling, imb, eff):
    return kpis_at(speed, temp_eq(speed, cooling, imb, eff),
                   vib_model(speed, imb), cooling, imb)


# --------------------------------------------------------------------------
# 2. THE PHYSICAL MACHINE (simulated). Think of this as the real world.
#    It has hidden "true" health values that the twin can only estimate.
# --------------------------------------------------------------------------
class Plant:
    def __init__(self):
        self.speed = 1600.0
        self.cmd_speed = 1600.0
        self.cmd_cooling = 30.0
        self.cooling = 30.0
        self.imb = 0.12            # TRUE rotor imbalance (hidden)
        self.eff = 1.0             # TRUE cooler effectiveness (hidden)
        self.temp = temp_eq(self.speed, self.cooling, self.imb, self.eff)
        self.vib = vib_model(self.speed, self.imb)
        self.output = 0.0
        self.units = 0.0
        self.value = 0.0
        self.cmd_seq = 0
        self.tick = 0

    def step(self):
        """Advance one tick (= 1 minute of machine time)."""
        self.tick += 1
        self.speed += (self.cmd_speed - self.speed) * 0.25
        self.cooling += (self.cmd_cooling - self.cooling) * 0.25
        self.vib = vib_model(self.speed, self.imb)
        t_eq = temp_eq(self.speed, self.cooling, self.imb, self.eff)
        self.temp += (t_eq - self.temp) / TAU_THERMAL
        self.imb = clamp(self.imb + WEAR_K * self.vib ** 2 / 60.0, 0.0, 0.9)
        k = kpis_at(self.speed, self.temp, self.vib, self.cooling, self.imb)
        self.output = k["output"]
        self.units += k["output"] / 60.0
        self.value += k["net"] / 60.0
        # What the sensors report = truth + measurement noise
        return {"t": self.tick,
                "speed_rpm": round(self.speed + random.gauss(0, 3), 1),
                "cooling_pct": round(self.cooling, 1),
                "temp_c": round(self.temp + random.gauss(0, 0.4), 2),
                "vib_mms": round(max(0.0, self.vib + random.gauss(0, 0.05)), 3),
                "power_kw": round(power_kw(self.speed, self.cooling) + random.gauss(0, 0.05), 2)}


# --------------------------------------------------------------------------
# 3. THE DIGITAL TWIN. Model + estimation + what-if + optimisation.
# --------------------------------------------------------------------------
class Twin:
    def __init__(self):
        self.imb_est = 0.10
        self.eff_est = 1.0
        self.temp_pred = AMBIENT_C + 30.0
        self.vib_pred = 1.5
        self.last = None            # last telemetry
        self.uplink = None
        self.downlink = None
        self.command = {"seq": 0, "speed_rpm": 1600.0, "cooling_pct": 30.0}
        self.autopilot = False
        self.seen = 0

    # ---- uplink: physical -> twin -------------------------------------
    def ingest(self, m):
        self.uplink = dict(m)
        self.last = m
        self.seen += 1
        speed, cool = m["speed_rpm"], m["cooling_pct"]
        s = speed / NOMINAL_RPM
        # (a) estimate rotor imbalance by inverting the vibration equation
        if s > 0.3:
            raw = ((m["vib_mms"] - 0.4) / (1.2 * s * s) - 0.5) / 3.0
            self.imb_est += 0.10 * (clamp(raw, 0.0, 0.9) - self.imb_est)
        # (b) twin's own predicted vibration and temperature
        self.vib_pred = vib_model(speed, self.imb_est)
        t_eq = temp_eq(speed, cool, self.imb_est, self.eff_est)
        if self.seen == 1:
            self.temp_pred = m["temp_c"]
        self.temp_pred += (t_eq - self.temp_pred) / TAU_THERMAL
        # (c) self-calibration: hotter than predicted -> cooler is less effective
        err = m["temp_c"] - self.temp_pred
        if cool >= 10:
            self.eff_est = clamp(self.eff_est - 0.003 * err, 0.2, 1.0)
        # (d) optional autopilot: re-optimise every 8 ticks
        if self.autopilot and self.seen % 8 == 0:
            best = self.optimize()
            cmd = self.command
            if abs(best["speed"] - cmd["speed_rpm"]) >= 50 or abs(best["cooling"] - cmd["cooling_pct"]) >= 10:
                self.issue(best["speed"], best["cooling"], "twin autopilot")

    # ---- downlink: twin -> physical -----------------------------------
    def issue(self, speed, cooling, source):
        c = self.command
        c["seq"] += 1
        c["speed_rpm"] = float(speed)
        c["cooling_pct"] = float(cooling)
        self.downlink = {"seq": c["seq"], "speed_rpm": c["speed_rpm"],
                         "cooling_pct": c["cooling_pct"], "from": source}

    # ---- what-if and optimisation -------------------------------------
    def whatif(self, speed, cooling):
        return steady_kpis(speed, cooling, self.imb_est, self.eff_est)

    def optimize(self):
        best = None
        for sp in range(600, 1801, 50):
            for co in range(0, 101, 10):
                k = steady_kpis(sp, co, self.imb_est, self.eff_est)
                if k["temp"] > T_WARN - 2 or k["vib"] > V_WARN:
                    continue                       # keep safety margins
                if best is None or k["net"] > best["k"]["net"]:
                    best = {"speed": sp, "cooling": co, "k": k}
        if best is None:                           # nothing safe: be conservative
            best = {"speed": 600, "cooling": 100, "k": steady_kpis(600, 100, self.imb_est, self.eff_est)}
        return best

    def alerts(self, measured):
        a = []
        if self.eff_est < 0.75:
            a.append(["warn", "Cooler looks fouled: only about %d%% effective. Clean it, or raise cooling." % round(self.eff_est * 100)])
        if self.imb_est > 0.45:
            a.append(["crit", "Rotor imbalance is high (%.2f). Balance the rotor soon." % self.imb_est])
        elif self.imb_est > 0.30:
            a.append(["warn", "Rotor imbalance is rising (%.2f). Slower speed slows the wear." % self.imb_est])
        if measured:
            if measured["temp_c"] > T_WARN:
                a.append(["crit", "Temperature above %d C: output is being derated." % T_WARN])
            if measured["vib_mms"] > V_WARN:
                a.append(["crit", "Vibration above %.1f mm/s: output is being derated." % V_WARN])
        if not a:
            a.append(["ok", "Machine healthy. No action needed."])
        return a


# --------------------------------------------------------------------------
# 4. WORLD STATE + the "physical machine" loop (talks to the twin over HTTP)
# --------------------------------------------------------------------------
class World:
    def __init__(self):
        self.lock = threading.Lock()
        self.plant = Plant()
        self.twin = Twin()
        self.hist = collections.deque(maxlen=240)

    def reset(self):
        with self.lock:
            auto = self.twin.autopilot
            self.plant = Plant()
            self.twin = Twin()
            self.twin.autopilot = auto
            self.hist.clear()


W = World()
PORT = 8000
TICK = 1.0


def http_json(method, path, body=None):
    """Tiny HTTP client. Using http.client (not urllib) ignores any proxy settings."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)
    try:
        payload = json.dumps(body) if body is not None else None
        conn.request(method, path, body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        return json.loads(data) if data else {}
    finally:
        conn.close()


def physical_machine_loop():
    """Runs like a separate device: read sensors -> send -> poll for commands."""
    while True:
        t0 = time.time()
        try:
            with W.lock:
                reading = W.plant.step()
                plant = W.plant
            http_json("POST", "/api/telemetry", reading)            # UPLINK
            cmd = http_json("GET", "/api/command")                   # DOWNLINK
            with W.lock:
                if W.plant is plant and cmd.get("seq", 0) > plant.cmd_seq:
                    plant.cmd_seq = cmd["seq"]
                    plant.cmd_speed = float(cmd["speed_rpm"])
                    plant.cmd_cooling = float(cmd["cooling_pct"])
        except Exception:
            pass                                                     # server busy / restarting
        time.sleep(max(0.0, TICK - (time.time() - t0)))


# --------------------------------------------------------------------------
# 5. WEB SERVER (API + dashboard)
# --------------------------------------------------------------------------
def state_json():
    with W.lock:
        p, tw = W.plant, W.twin
        m = tw.last
        cmd = tw.command
        now = tw.whatif(cmd["speed_rpm"], cmd["cooling_pct"])
        health = clamp(100.0 * (1.0 - tw.imb_est / IMB_FAIL), 0.0, 100.0)
        return {
            "tick": p.tick,
            "plant": {"speed": p.speed, "cmd_speed": p.cmd_speed, "cooling": p.cooling,
                      "cmd_cooling": p.cmd_cooling, "temp": p.temp, "vib": p.vib,
                      "power": power_kw(p.speed, p.cooling), "output": p.output,
                      "units": p.units, "value": p.value,
                      "truth_imb": p.imb, "truth_eff": p.eff},
            "twin": {"imb_est": tw.imb_est, "eff_est": tw.eff_est, "temp_pred": tw.temp_pred,
                     "vib_pred": tw.vib_pred, "health": health,
                     "residual": (m["temp_c"] - tw.temp_pred) if m else 0.0,
                     "alerts": tw.alerts(m), "now": now, "autopilot": tw.autopilot},
            "uplink": tw.uplink, "downlink": tw.downlink, "command": cmd,
            "history": {k: [h.get(k) for h in W.hist] for k in ("temp", "vib", "tpred", "vpred")},
            "limits": {"t_warn": T_WARN, "v_warn": V_WARN, "v_trip": V_TRIP},
        }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, obj, code=200, ctype="application/json; charset=utf-8"):
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            return json.loads(raw) if raw else {}
        except ValueError:
            return {}

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ("/", "/index.html"):
            self._send(PAGE.encode("utf-8"), ctype="text/html; charset=utf-8")
        elif u.path == "/api/state":
            self._send(state_json())
        elif u.path == "/api/command":
            with W.lock:
                self._send(W.twin.command)
        elif u.path == "/api/whatif":
            try:
                sp = clamp(float(q["speed"][0]), 600, 1800)
                co = clamp(float(q["cooling"][0]), 0, 100)
            except (KeyError, ValueError, IndexError):
                return self._send({"error": "speed and cooling required"}, 400)
            with W.lock:
                self._send({"proposed": W.twin.whatif(sp, co)})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        b = self._body()
        if u.path == "/api/telemetry":                    # physical -> twin
            with W.lock:
                tw = W.twin
                tw.ingest(b)
                W.hist.append({"temp": b.get("temp_c"), "vib": b.get("vib_mms"),
                               "tpred": round(tw.temp_pred, 2), "vpred": round(tw.vib_pred, 3)})
            self._send({"ok": True})
        elif u.path == "/api/optimize":
            with W.lock:
                best = W.twin.optimize()
            self._send({"speed": best["speed"], "cooling": best["cooling"], "k": best["k"]})
        elif u.path == "/api/apply":                      # twin -> physical (queued)
            sp = clamp(float(b.get("speed", 1500)), 600, 1800)
            co = clamp(float(b.get("cooling", 30)), 0, 100)
            with W.lock:
                W.twin.issue(sp, co, "operator via twin UI")
            self._send({"ok": True})
        elif u.path == "/api/autopilot":
            with W.lock:
                W.twin.autopilot = bool(b.get("on"))
            self._send({"ok": True})
        elif u.path == "/api/fault":                      # real-world events
            kind = b.get("type")
            with W.lock:
                p = W.plant
                if kind == "imbalance":
                    p.imb = clamp(p.imb + 0.25, 0.0, 0.9)
                elif kind == "fouling":
                    p.eff = 0.45
                elif kind == "repair":
                    p.imb, p.eff = 0.05, 1.0
            self._send({"ok": True})
        elif u.path == "/api/reset":
            W.reset()
            self._send({"ok": True})
        else:
            self._send({"error": "not found"}, 404)


# --------------------------------------------------------------------------
# 6. THE DASHBOARD (HTML/CSS/JS, no external libraries, works offline)
# --------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Digital Twin Demo</title>
<style>
:root{--bg:#f5f6f8;--card:#fff;--ink:#1d2430;--mut:#667085;--line:#e3e6ec;--phys:#c2410c;--twin:#0b6bcb;
--ok:#12805c;--warn:#b7791f;--crit:#c0262d;--good:#12805c;--bad:#c0262d}
@media(prefers-color-scheme:dark){:root{--bg:#12151b;--card:#1b2029;--ink:#e8ebf1;--mut:#9aa4b5;--line:#2b3240;--phys:#fb923c;--twin:#5aa9ff;--ok:#3fcf9b;--warn:#f0b64d;--crit:#ff6b73;--good:#3fcf9b;--bad:#ff6b73}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
header{padding:16px 20px;display:flex;flex-wrap:wrap;gap:10px 20px;align-items:center;justify-content:space-between}
h1{font-size:20px;margin:0}
.sub{color:var(--mut);font-size:13px}
main{padding:0 16px 32px;max-width:1280px;margin:0 auto}
.grid{display:grid;grid-template-columns:1fr 230px 1fr;gap:14px;align-items:stretch}
@media(max-width:960px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.card h2{font-size:14px;letter-spacing:.04em;text-transform:uppercase;margin:0 0 8px}
.phys h2{color:var(--phys)} .twin h2{color:var(--twin)}
.kv{display:grid;grid-template-columns:1fr auto;gap:2px 10px;font-variant-numeric:tabular-nums}
.kv span:nth-child(odd){color:var(--mut)} .kv span:nth-child(even){text-align:right;font-weight:600}
svg.machine{width:100%;max-height:150px}
.body{transition:fill .5s} .fan{transform-box:fill-box;transform-origin:center;animation:spin 1.5s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.shake{animation:shake .12s linear infinite}
@keyframes shake{0%{transform:translate(0,0)}25%{transform:translate(var(--a),0)}50%{transform:translate(0,var(--a))}75%{transform:translate(calc(var(--a)*-1),0)}100%{transform:translate(0,0)}}
.flow{display:flex;flex-direction:column;justify-content:center;gap:10px;text-align:center}
.flow .lbl{font-size:12px;font-weight:600}
.flow pre{margin:0;padding:6px;border-radius:8px;background:var(--bg);border:1px solid var(--line);font-size:11px;text-align:left;white-space:pre-wrap;word-break:break-all;min-height:62px}
.arrow{width:100%;height:26px} .arrow line{stroke-width:3;stroke-dasharray:8 6}
.up line{stroke:var(--phys);animation:dash 0.8s linear infinite} .down line{stroke:var(--twin);animation:dash2 0.8s linear infinite}
@keyframes dash{to{stroke-dashoffset:-14}} @keyframes dash2{to{stroke-dashoffset:14}}
.btns{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
button{font:inherit;padding:7px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button:hover{border-color:var(--mut)} button.p{background:var(--twin);border-color:var(--twin);color:#fff}
button.f{border-color:var(--phys);color:var(--phys)}
.bar{height:10px;border-radius:6px;background:var(--line);overflow:hidden;margin:4px 0 8px}
.bar>div{height:100%;background:var(--ok);transition:width .5s,background .5s}
.alert{padding:6px 10px;border-radius:8px;margin-top:6px;font-size:13px;border-left:4px solid}
.alert.ok{border-color:var(--ok);background:rgba(18,128,92,.1)} .alert.warn{border-color:var(--warn);background:rgba(183,121,31,.12)} .alert.crit{border-color:var(--crit);background:rgba(192,38,45,.12)}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:14px}
@media(max-width:960px){.charts{grid-template-columns:1fr}}
canvas{width:100%;height:190px;display:block}
.legend{font-size:12px;color:var(--mut);margin-top:4px}
.legend b{display:inline-block;width:18px;height:0;border-top:3px solid;vertical-align:middle;margin:0 4px 0 8px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;text-align:right;border-bottom:1px solid var(--line)} th:first-child,td:first-child{text-align:left}
th{color:var(--mut);font-weight:600;font-size:13px}
.good{color:var(--good);font-weight:600}.bad{color:var(--bad);font-weight:600}
.sl{display:grid;grid-template-columns:110px 1fr 90px;gap:8px;align-items:center;margin:6px 0}
input[type=range]{width:100%}
.two{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:14px}
@media(max-width:960px){.two{grid-template-columns:1fr}}
details{margin-top:10px;color:var(--mut);font-size:13px}
.big{font-size:22px;font-weight:700}
</style></head><body>
<header>
 <div><h1>Digital Twin Demo: a machine and its digital copy</h1>
 <div class="sub">Simulated data. 1 real second = 1 minute of machine time. <span id="conn"></span></div></div>
 <div class="btns" style="margin:0"><button id="reset">Reset demo</button></div>
</header>
<main>
<div class="grid">
 <section class="card phys">
  <h2>Physical machine (real world)</h2>
  <svg class="machine" viewBox="0 0 240 130" id="svgP"></svg>
  <div class="kv">
   <span>Speed</span><span id="p_speed">-</span>
   <span>Temperature</span><span id="p_temp">-</span>
   <span>Vibration</span><span id="p_vib">-</span>
   <span>Power</span><span id="p_pow">-</span>
   <span>Output</span><span id="p_out">-</span>
   <span>Units produced</span><span id="p_units">-</span>
   <span>Net value earned</span><span id="p_val" class="big">-</span>
  </div>
  <div class="sub" style="margin-top:8px">Cause real-world problems:</div>
  <div class="btns">
   <button class="f" data-fault="imbalance">Add rotor imbalance</button>
   <button class="f" data-fault="fouling">Foul the cooler</button>
   <button data-fault="repair">Maintenance (fix both)</button>
  </div>
 </section>

 <section class="flow">
  <div><div class="lbl" style="color:var(--phys)">UPLINK: sensor data</div>
   <svg class="arrow up" viewBox="0 0 200 26"><line x1="4" y1="13" x2="180" y2="13"/><polygon points="196,13 180,5 180,21" fill="var(--phys)"/></svg>
   <pre id="uplink">waiting...</pre></div>
  <div><div class="lbl" style="color:var(--twin)">DOWNLINK: commands</div>
   <svg class="arrow down" viewBox="0 0 200 26"><line x1="20" y1="13" x2="196" y2="13"/><polygon points="4,13 20,5 20,21" fill="var(--twin)"/></svg>
   <pre id="downlink">no command sent yet</pre></div>
 </section>

 <section class="card twin">
  <h2>Digital twin (software copy)</h2>
  <svg class="machine" viewBox="0 0 240 130" id="svgT"></svg>
  <div class="kv">
   <span>Predicted temperature</span><span id="t_temp">-</span>
   <span>Model error (measured - predicted)</span><span id="t_res">-</span>
   <span>Estimated rotor imbalance</span><span id="t_imb">-</span>
   <span>Estimated cooler effectiveness</span><span id="t_eff">-</span>
  </div>
  <div class="sub" style="margin-top:6px">Health (rotor condition): <b id="t_health">-</b></div>
  <div class="bar"><div id="t_bar" style="width:100%"></div></div>
  <div id="alerts"></div>
  <label class="sub"><input type="checkbox" id="truth"> Teacher view: show hidden true values</label>
  <div id="truthbox" class="sub" style="display:none"></div>
 </section>
</div>

<div class="charts">
 <section class="card"><h2 style="color:var(--mut)">Temperature (deg C)</h2><canvas id="c1"></canvas>
  <div class="legend"><b style="border-color:var(--phys)"></b>measured by sensor<b style="border-color:var(--twin);border-top-style:dashed"></b>twin prediction<b style="border-color:var(--crit);border-top-style:dotted"></b>derating limit</div></section>
 <section class="card"><h2 style="color:var(--mut)">Vibration (mm/s)</h2><canvas id="c2"></canvas>
  <div class="legend"><b style="border-color:var(--phys)"></b>measured by sensor<b style="border-color:var(--twin);border-top-style:dashed"></b>twin prediction<b style="border-color:var(--crit);border-top-style:dotted"></b>derating limit</div></section>
</div>

<section class="card twin" style="margin-top:14px">
 <h2>What-if lab: improve parameters in the twin first, then apply to the machine</h2>
 <div class="two">
  <div>
   <div class="sl"><label>Speed setpoint</label><input type="range" id="sp" min="600" max="1800" step="50" value="1600"><b id="spv">1600 rpm</b></div>
   <div class="sl"><label>Cooling setpoint</label><input type="range" id="co" min="0" max="100" step="5" value="30"><b id="cov">30 %</b></div>
   <div class="btns">
    <button id="opt">1. Ask twin to find best setpoints</button>
    <button id="apply" class="p">2. Apply to physical machine</button>
   </div>
   <div class="btns"><label><input type="checkbox" id="auto"> Twin autopilot (re-optimises every 8 s and sends commands by itself)</label></div>
   <details><summary>How is "net value" calculated?</summary>
   Net value per hour = units produced x 1.0 - electricity (kW x 1.0) - wear cost (vibration squared makes the rotor wear faster, and a worn-out rotor costs 1500). Output is reduced if temperature goes above 80 C or vibration above 3 mm/s. The twin tests many speed and cooling combinations using its model and picks the one with the best net value that stays safe.</details>
  </div>
  <div>
   <table><thead><tr><th>Predicted by twin</th><th>Current setpoints</th><th>Proposed</th><th>Change</th></tr></thead><tbody id="wtab"></tbody></table>
  </div>
 </div>
</section>
</main>

<script>
const $=id=>document.getElementById(id);
const f=(x,d=1)=>(x==null||isNaN(x))?'-':Number(x).toFixed(d);
function tempColor(t){const h=210-Math.min(1,Math.max(0,(t-30)/65))*210;return `hsl(${h},70%,52%)`}
function machine(id,dashed){
 const stroke=dashed?'stroke="var(--twin)" stroke-width="2" stroke-dasharray="5 4"':'stroke="var(--ink)" stroke-width="2"';
 $(id).innerHTML=`<g class="shake" id="${id}sh" style="--a:0px">
 <rect x="14" y="108" width="150" height="10" rx="3" fill="var(--mut)" opacity=".5"/>
 <rect id="${id}b" class="body" x="20" y="38" width="130" height="68" rx="10" fill="#888" ${stroke}/>
 <rect x="32" y="48" width="8" height="48" fill="rgba(255,255,255,.35)"/><rect x="48" y="48" width="8" height="48" fill="rgba(255,255,255,.35)"/><rect x="64" y="48" width="8" height="48" fill="rgba(255,255,255,.35)"/>
 <rect x="150" y="66" width="34" height="12" fill="var(--mut)" ${dashed?stroke:''}/>
 <g class="fan" id="${id}f"><circle cx="205" cy="72" r="26" fill="none" ${stroke}/>
 <path d="M205 72 L205 48 M205 72 L228 80 M205 72 L182 80" ${stroke} stroke-linecap="round"/></g></g>`;
}
machine('svgP',false);machine('svgT',true);
function animate(id,rpm,vib,temp){
 $(id+'f').style.animationDuration=Math.max(.05,2250/Math.max(rpm,50))+'s';
 $(id+'sh').style.setProperty('--a',Math.min(5,Math.max(0,(vib-0.6)*1.4))+'px');
 $(id+'b').style.fill=tempColor(temp);
}
function chart(cv,meas,pred,lim,ymin,ymaxMin){
 const dpr=window.devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;cv.width=w*dpr;cv.height=h*dpr;
 const c=cv.getContext('2d');c.scale(dpr,dpr);c.clearRect(0,0,w,h);
 const css=getComputedStyle(document.documentElement);
 const all=meas.concat(pred).filter(v=>v!=null);
 const ymax=Math.max(ymaxMin,lim*1.05,...all)*1.02,L=34,B=16,T=6,R=6;
 const X=i=>L+(w-L-R)*i/Math.max(1,239),Y=v=>T+(h-T-B)*(1-(v-ymin)/(ymax-ymin));
 c.strokeStyle=css.getPropertyValue('--line');c.fillStyle=css.getPropertyValue('--mut');c.font='11px system-ui';c.lineWidth=1;
 for(let k=0;k<=4;k++){const v=ymin+(ymax-ymin)*k/4,y=Y(v);c.beginPath();c.moveTo(L,y);c.lineTo(w-R,y);c.stroke();c.fillText(v.toFixed(ymax>20?0:1),2,y+4)}
 c.fillText('older',L,h-3);c.fillText('now',w-R-22,h-3);
 const line=(d,col,dash,wd)=>{c.beginPath();c.setLineDash(dash);c.strokeStyle=col;c.lineWidth=wd;
  const off=240-d.length;d.forEach((v,i)=>{if(v==null)return;const x=X(i+off),y=Y(v);i?c.lineTo(x,y):c.moveTo(x,y)});c.stroke();c.setLineDash([])};
 line([lim,lim].length?Array(240).fill(lim):[],css.getPropertyValue('--crit'),[2,4],1.5);
 line(meas,css.getPropertyValue('--phys'),[],2);line(pred,css.getPropertyValue('--twin'),[6,4],2);
}
const rows=[['Temperature (C)','temp',1,-1],['Vibration (mm/s)','vib',2,-1],['Output (units/h)','output',0,1],['Power (kW)','power',2,-1],['Remaining rotor life (h)','rul_h',0,1],['Net value ($/h)','net',1,1]];
let cur=null,sliderInit=false,whatTimer=null;
let lastProp=null;
function renderTable(prop){
 lastProp=prop;
 $('wtab').innerHTML=rows.map(r=>{const a=cur?cur[r[1]]:null,b=prop?prop[r[1]]:null;let d='-',cl='';
  if(a!=null&&b!=null){const diff=b-a;d=(diff>=0?'+':'')+f(diff,r[2]);cl=Math.abs(diff)<1e-6?'':((diff*r[3]>0)?'good':'bad')}
  return `<tr><td>${r[0]}</td><td>${f(a,r[2])}</td><td>${f(b,r[2])}</td><td class="${cl}">${d}</td></tr>`}).join('')}
function askWhatIf(){
 const sp=$('sp').value,co=$('co').value;$('spv').textContent=sp+' rpm';$('cov').textContent=co+' %';
 clearTimeout(whatTimer);whatTimer=setTimeout(()=>fetch(`/api/whatif?speed=${sp}&cooling=${co}`).then(r=>r.json()).then(j=>renderTable(j.proposed)).catch(()=>{}),120)}
$('sp').oninput=askWhatIf;$('co').oninput=askWhatIf;
$('opt').onclick=()=>fetch('/api/optimize',{method:'POST',body:'{}'}).then(r=>r.json()).then(j=>{$('sp').value=j.speed;$('co').value=j.cooling;askWhatIf()});
$('apply').onclick=()=>fetch('/api/apply',{method:'POST',body:JSON.stringify({speed:+$('sp').value,cooling:+$('co').value})});
$('auto').onchange=e=>fetch('/api/autopilot',{method:'POST',body:JSON.stringify({on:e.target.checked})});
$('reset').onclick=()=>{fetch('/api/reset',{method:'POST',body:'{}'});sliderInit=false};
document.querySelectorAll('[data-fault]').forEach(b=>b.onclick=()=>fetch('/api/fault',{method:'POST',body:JSON.stringify({type:b.dataset.fault})}));
$('truth').onchange=e=>$('truthbox').style.display=e.target.checked?'block':'none';
function render(s){
 const p=s.plant,t=s.twin,L=s.limits;cur=t.now;
 $('conn').textContent='';
 $('p_speed').textContent=f(p.speed,0)+' rpm (set '+f(p.cmd_speed,0)+')';
 $('p_temp').textContent=f(p.temp)+' C';$('p_vib').textContent=f(p.vib,2)+' mm/s';
 $('p_pow').textContent=f(p.power)+' kW (cooling '+f(p.cooling,0)+'%)';$('p_out').textContent=f(p.output,0)+' units/h';
 $('p_units').textContent=f(p.units,1);$('p_val').textContent='$'+f(p.value,1);
 animate('svgP',p.speed,p.vib,p.temp);animate('svgT',p.speed,t.vib_pred,t.temp_pred);
 $('t_temp').textContent=f(t.temp_pred)+' C';$('t_res').textContent=(t.residual>=0?'+':'')+f(t.residual)+' C';
 $('t_imb').textContent=f(t.imb_est,2);$('t_eff').textContent=f(t.eff_est*100,0)+' %';
 $('t_health').textContent=f(t.health,0)+' %';const bar=$('t_bar');bar.style.width=t.health+'%';
 bar.style.background=t.health>60?'var(--ok)':(t.health>30?'var(--warn)':'var(--crit)');
 $('alerts').innerHTML=t.alerts.map(a=>`<div class="alert ${a[0]}">${a[1]}</div>`).join('');
 $('truthbox').innerHTML=`True imbalance: ${f(p.truth_imb,2)} (twin estimate ${f(t.imb_est,2)})<br>True cooler effectiveness: ${f(p.truth_eff*100,0)}% (twin estimate ${f(t.eff_est*100,0)}%)`;
 $('uplink').textContent=s.uplink?JSON.stringify(s.uplink):'waiting...';
 $('downlink').textContent=s.downlink?JSON.stringify(s.downlink):'no command sent yet';
 $('auto').checked=t.autopilot;
 if(!sliderInit){$('sp').value=s.command.speed_rpm;$('co').value=s.command.cooling_pct;sliderInit=true;askWhatIf()}
 const h=s.history;
 chart($('c1'),h.temp,h.tpred,L.t_warn,20,60);chart($('c2'),h.vib,h.vpred,L.v_warn,0,3.5);
 renderTable(lastProp)
}
function poll(){fetch('/api/state').then(r=>r.json()).then(render).catch(()=>{$('conn').textContent=' (server not reachable)'}).finally(()=>setTimeout(poll,1000))}
poll();
</script></body></html>
"""


# --------------------------------------------------------------------------
# 7. START-UP
# --------------------------------------------------------------------------
def main():
    global PORT, TICK
    ap = argparse.ArgumentParser(description="Digital twin teaching demo")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tick", type=float, default=1.0, help="seconds per simulated minute")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    TICK = args.tick

    server = None
    for port in range(args.port, args.port + 11):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)   # localhost only
            PORT = port
            break
        except OSError:
            continue
    if server is None:
        print("Could not find a free port. Try:  python digital_twin_demo.py --port 9000")
        return

    threading.Thread(target=physical_machine_loop, daemon=True).start()
    url = "http://127.0.0.1:%d" % PORT
    print("")
    print("  Digital Twin Demo is running.")
    print("  Open this address in your browser:  " + url)
    print("  Press Ctrl+C in this window to stop.")
    print("")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
