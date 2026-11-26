#!/usr/bin/env python3
"""Single-file live packet monitor, attack info tracker, and SQLite NIDS dashboard for Linux.

Captures real packets through Scapy across all protocols (TCP, UDP, ICMP, ICMPv6,
ARP, IGMP, and other IP/L2 packets), records packet metadata and attack
classifications to an SQLite database (and optional CSV), tracks attacked targets
and attackers in real time, and serves a live web dashboard.

This is an operational packet-monitoring and heuristic rule starter, not a
certified production IDS. Use only on networks you are authorized to monitor.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pwd
import queue
import signal
import sqlite3
import subprocess
import threading
import time
import urllib.parse
import webbrowser
from collections import defaultdict, deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

try:
    from scapy.all import ARP, ICMP, IP, IPv6, TCP, UDP, sniff
except ImportError:
    print("ERROR: Scapy is not installed in this Python environment.")
    print("Install it with: python -m pip install scapy")
    raise SystemExit(2)


def project_home() -> Path:
    sudo_user = os.environ.get("SUDO_USER")
    if sudo_user:
        try:
            return Path(pwd.getpwnam(sudo_user).pw_dir)
        except KeyError:
            pass
    return Path.home()


ROOT = project_home() / "ml-nids"
DEFAULT_CSV = ROOT / "results/live/packet_trace.csv"
DEFAULT_DB = ROOT / "results/live/packets.db"
DEFAULT_INTERFACE = "wlan0"

IP_PROTO_NAMES = {
    1: "ICMP",
    2: "IGMP",
    6: "TCP",
    17: "UDP",
    41: "IPv6-Encap",
    47: "GRE",
    50: "ESP",
    51: "AH",
    58: "ICMPv6",
    89: "OSPF",
    132: "SCTP",
}

ICMP_TYPE_NAMES = {
    0: "Echo Reply",
    3: "Dest Unreachable",
    4: "Source Quench",
    5: "Redirect",
    8: "Echo Request",
    9: "Router Adv",
    10: "Router Solicit",
    11: "Time Exceeded",
    12: "Param Problem",
    13: "Timestamp Req",
    14: "Timestamp Reply",
}

UDP_PORT_HINTS = {
    53: "DNS",
    67: "DHCP",
    68: "DHCP",
    123: "NTP",
    161: "SNMP",
    443: "QUIC/HTTPS",
    500: "IKE",
    1900: "SSDP",
    5353: "mDNS",
}

STATE_LOCK = threading.RLock()
STOP_EVENT = threading.Event()
CSV_QUEUE: queue.Queue = queue.Queue(maxsize=20000)
DB_PACKET_QUEUE: queue.Queue = queue.Queue(maxsize=50000)
DB_ATTACK_QUEUE: queue.Queue = queue.Queue(maxsize=5000)

PACKETS = deque(maxlen=500)
ALERTS = deque(maxlen=300)
RATE_BUCKETS = deque(maxlen=120)  # [second, packet_count, bytes, attack_count]
FLOW_CACHE: dict[tuple, dict[str, Any]] = {}

# Sliding-window rule tracking
SYN_EVENTS: dict[tuple[str, str], deque] = defaultdict(deque)
SYN_PORT_EVENTS: dict[tuple[str, str], deque] = defaultdict(deque)
NULL_EVENTS: dict[str, deque] = defaultdict(deque)
FIN_EVENTS: dict[str, deque] = defaultdict(deque)
RST_EVENTS: dict[str, deque] = defaultdict(deque)
UDP_EVENTS: dict[tuple[str, str], deque] = defaultdict(deque)
UDP_PORT_EVENTS: dict[tuple[str, str], deque] = defaultdict(deque)
DNS_EVENTS: dict[str, deque] = defaultdict(deque)
ICMP_ECHO_EVENTS: dict[tuple[str, str], deque] = defaultdict(deque)
ICMP_OTHER_EVENTS: dict[str, deque] = defaultdict(deque)
ARP_EVENTS: dict[str, deque] = defaultdict(deque)

# Well-known UDP service ports whose replies to ephemeral client ports (>= 1024)
# should not be misclassified as UDP port scans against the client.
UDP_SERVER_PORTS = {53, 67, 68, 123, 137, 138, 161, 443, 500, 1900, 4500, 5353}

ALERT_LAST: dict[tuple[str, str, str], float] = {}
ACTIVE_ATTACKS: dict[tuple[str, str, str], dict[str, Any]] = {}
ATTACKED_TARGETS: dict[tuple[str, str, str, str], dict[str, Any]] = {}
LAST_FLOW_PRUNE = 0.0

STATE: dict[str, Any] = {
    "interface": DEFAULT_INTERFACE,
    "capture_status": "Starting",
    "capture_error": "",
    "started_at": None,
    "captured_packets": 0,
    "captured_bytes": 0,
    "attack_packets": 0,
    "unique_flows": 0,
    "active_flows": 0,
    "dropped_log_rows": 0,
    "dropped_db_rows": 0,
    "db_saved_packets": 0,
    "db_saved_attacks": 0,
    "db_total_packets": 0,
    "db_total_attacks": 0,
    "protocol_counts": {"TCP": 0, "UDP": 0, "ICMP": 0, "ICMPv6": 0, "ARP": 0, "OTHER": 0},
    "last_packet_at": None,
    "last_packet_epoch": None,
    "csv_path": str(DEFAULT_CSV),
    "db_path": str(DEFAULT_DB),
    "filter": "(none)",
}

BASE_CSS = r'''
:root{color-scheme:dark;font-family:system-ui,-apple-system,sans-serif;background:#08111f;color:#e7eef9}
*{box-sizing:border-box}
body{margin:0;background:#08111f;color:#e7eef9}
header{padding:18px 4%;background:#0f1c32;border-bottom:1px solid #263a57;display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
h1{font-size:21px;margin:0;letter-spacing:-.2px}
.sub{color:#9db0ca;font-size:12px;margin-top:4px}
.header-right{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.state{border:1px solid #34644f;background:#102924;padding:7px 13px;border-radius:20px;color:#71e1b4;font-size:12px;font-weight:700}
.nav{background:#0c1628;border-bottom:1px solid #22344f;padding:0 4%;display:flex;gap:6px;overflow-x:auto}
.nav a{display:inline-flex;align-items:center;gap:8px;padding:12px 16px;color:#9eb3cf;text-decoration:none;font-size:13px;font-weight:600;border-bottom:2px solid transparent;white-space:nowrap;transition:color .15s,background .15s}
.nav a:hover{color:#fff;background:#13223b}
.nav a.active{color:#68b7ff;border-bottom-color:#68b7ff;background:#112038}
.nav-badge{padding:2px 7px;border-radius:12px;font-size:11px;font-weight:700;background:#1b3152;color:#8cc4ff}
.nav-badge.red{background:#4f1f2b;color:#ff9aa5}
main{max-width:1540px;margin:auto;padding:22px 24px 34px}
.grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:14px}
.grid-4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
.grid-6{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px}
.charts-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:8px}
.card{padding:16px 18px;border-radius:12px;border:1px solid #263a57;background:#111f34;min-width:0}
.label{font-size:12px;color:#9db0ca;font-weight:600}
.value{font-size:26px;font-weight:750;margin:8px 0 4px;overflow-wrap:anywhere}
.muted{color:#94a8c3;font-size:12px;line-height:1.5}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px}
.green{color:#5fe0b1}.red{color:#ff7f8c}.blue{color:#7cbaff}.yellow{color:#f4d27d}.purple{color:#c09bff}.cyan{color:#67e8f9}
.section-head{display:flex;align-items:center;justify-content:space-between;gap:14px;margin:26px 0 12px;flex-wrap:wrap}
.section-title{font-weight:700;font-size:16px}
.chart-wrap{position:relative;width:100%;height:240px}
canvas.chart{width:100%;height:100%;display:block;border-radius:8px}
.chart-header{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:10px}
.legend{display:flex;gap:14px;align-items:center;font-size:12px;color:#c9daef}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:middle}
.tooltip{position:absolute;pointer-events:none;background:#0a1426;border:1px solid #3c5680;border-radius:8px;padding:7px 10px;font-size:12px;color:#e7eef9;display:none;z-index:5;box-shadow:0 6px 18px rgba(0,0,0,.45);white-space:nowrap}
.stack-bar{height:14px;border-radius:8px;overflow:hidden;display:flex;background:#1a2942;margin:10px 0 14px;border:1px solid #293b56}
.stack-seg{height:100%;transition:width .25s ease}
.proto-rows{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px 22px}
.proto-row{display:flex;flex-direction:column;gap:5px}
.proto-row-top{display:flex;justify-content:space-between;font-size:12px}
.proto-track{height:8px;background:#192942;border-radius:6px;overflow:hidden}
.proto-fill{height:100%;border-radius:6px}
.wrap{overflow-x:auto;overflow-y:auto;border:1px solid #263a57;border-radius:12px;max-height:540px;background:#111f34}
table{border-collapse:collapse;width:100%;background:#111f34}
th,td{text-align:left;padding:10px 12px;border-bottom:1px solid #22334b;font-size:12px;vertical-align:top}
th{background:#172843;color:#9db0ca;position:sticky;top:0;z-index:2;white-space:nowrap}
td.nowrap{white-space:nowrap}
td.wrap-col{white-space:normal;min-width:180px;max-width:340px;word-break:break-word;line-height:1.45}
tr:last-child td{border-bottom:0}
tr.attack-row{background:#2d1620}
tr.attack-row:hover{background:#3a1b28}
tbody tr:hover{background:#162742}
.pill{display:inline-block;padding:3px 8px;border-radius:20px;font-size:11px;font-weight:600;background:#193d35;color:#7ce4bf;white-space:nowrap}
.pill.alert{background:#521f2b;color:#ff9aa5;border:1px solid #8a3548}
.pill.warn{background:#40341a;color:#f6db8e;border:1px solid #755e2c}
.pill.proto{background:#1b3152;color:#8cc4ff}
.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.btn{background:#162742;color:#cde0f7;border:1px solid #2d4366;border-radius:8px;padding:7px 12px;font-size:12px;cursor:pointer}
.btn:hover{background:#1d3356}
.btn.active{background:#24528a;border-color:#5fa3f5;color:#fff;font-weight:600}
.btn.danger.active{background:#6d2233;border-color:#ff7f8c;color:#fff}
.btn.paused{background:#5c4518;border-color:#f4d27d;color:#fff}
.search,.select{background:#0d1829;color:#e7eef9;border:1px solid #2d4366;border-radius:8px;padding:7px 10px;font-size:12px}
.search{min-width:210px}
.quick-links{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin-top:20px}
.quick-card{display:flex;justify-content:space-between;align-items:center;padding:16px 20px;border-radius:12px;border:1px solid #293f61;background:#112038;color:#e7eef9;text-decoration:none}
.quick-card:hover{border-color:#5fa3f5;background:#152845}
.notice{margin-top:20px;padding:14px;border:1px solid #715b30;background:#292415;color:#f2d99c;border-radius:10px;font-size:12px;line-height:1.6}
.footer{margin-top:16px;color:#8297b4;font-size:12px;line-height:1.6}
@media(max-width:1150px){.grid,.grid-6{grid-template-columns:repeat(3,minmax(0,1fr))}.charts-grid,.proto-rows{grid-template-columns:1fr}}
@media(max-width:740px){.grid,.grid-4,.grid-6,.quick-links{grid-template-columns:repeat(2,minmax(0,1fr))}main{padding:14px}}
'''

SHARED_JS = r'''
function el(id){return document.getElementById(id)}
function text(id,v){const n=el(id);if(n)n.textContent=v}
function fmt(n){return Number(n||0).toLocaleString()}
function size(n){n=Number(n||0);const u=['B','KB','MB','GB','TB'];let i=0;while(n>=1024&&i<u.length-1){n/=1024;i++}return n.toFixed(i?2:0)+' '+u[i]}
function timeAge(s){if(s==null)return 'No packets received yet';s=Number(s);if(s<3)return 'Last packet just now';if(s<60)return 'Last packet '+Math.round(s)+'s ago';return 'Last packet '+Math.floor(s/60)+'m ago'}
function cell(tr,v,cls){const td=document.createElement('td');td.textContent=(v===undefined||v===null||v==='')?'—':String(v);if(cls)td.className=cls;tr.appendChild(td);return td}
function pillCell(tr,label,cls){const td=document.createElement('td');td.className='nowrap';const sp=document.createElement('span');sp.className='pill '+(cls||'');sp.textContent=label;td.appendChild(sp);tr.appendChild(td);return td}
function updateHeader(d){
  const s=d.stats||{};
  text('captureState',(s.capture_status||'UNKNOWN').toUpperCase());
  text('navAttackCount',fmt((d.attacked_targets||[]).length));
  text('navPacketCount',fmt(s.db_total_packets));
  text('footer','Interface: '+d.interface+' · SQLite DB: '+d.db_path+' · CSV: '+d.csv_path+' · Filter: '+d.filter+' · Updated '+new Date().toLocaleTimeString()+(s.capture_error?' · Error: '+s.capture_error:''));
}
'''


def render_page(active: str, title: str, subtitle: str, body_html: str, page_script: str) -> str:
    nav_items = [
        ("/", "overview", "1. Overview &amp; Graphs", None),
        ("/attacks", "attacks", "2. Attacked Info &amp; Alerts", '<span class="nav-badge red" id="navAttackCount">0</span>'),
        ("/packets", "packets", "3. Packet Trace &amp; DB", '<span class="nav-badge" id="navPacketCount">0</span>'),
    ]
    nav_html = "".join(
        f'<a href="{href}" class="{"active" if key == active else ""}">{label}{badge or ""}</a>'
        for href, key, label, badge in nav_items
    )
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n"
        "<meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
        f"<title>{title} — Live NIDS Monitor</title>\n"
        f"<style>{BASE_CSS}</style>\n</head>\n<body>\n"
        "<header>\n"
        "  <div>\n"
        "    <h1>🛡 Live Network Packet &amp; Attack Monitor</h1>\n"
        f"    <div class=\"sub\">{subtitle}</div>\n"
        "  </div>\n"
        "  <div class=\"header-right\"><div id=\"captureState\" class=\"state\">CONNECTING</div></div>\n"
        "</header>\n"
        f"<nav class=\"nav\">{nav_html}</nav>\n"
        f"<main>\n{body_html}\n<div class=\"footer\" id=\"footer\">Loading…</div>\n</main>\n"
        f"<script>\n{SHARED_JS}\n{page_script}\n</script>\n</body>\n</html>"
    )


OVERVIEW_BODY = r'''
  <div class="grid">
    <div class="card"><div class="label">Session Packets</div><div class="value blue" id="sessionPackets">0</div><div class="muted" id="lastPacket">Waiting for packets</div></div>
    <div class="card"><div class="label">Live Packet Rate</div><div class="value" id="pps">0 /s</div><div class="muted" id="byteRate">0 B/s throughput</div></div>
    <div class="card"><div class="label">Attack Packets</div><div class="value red" id="attackPackets">0</div><div class="muted" id="dbAttacksMeta">Saved in DB: 0</div></div>
    <div class="card"><div class="label">Attacked Targets</div><div class="value yellow" id="attackedTargets">0</div><div class="muted" id="alertCountMeta">0 security alerts</div></div>
    <div class="card"><div class="label">Saved in SQLite DB</div><div class="value green" id="dbTotal">0</div><div class="muted" id="flowsMeta">0 active flows</div></div>
  </div>

  <div class="section-head" style="margin-top:22px">
    <span class="section-title">📡 Traffic by Protocol (All Types)</span>
    <span class="muted" id="protoTotalMeta">0 packets classified</span>
  </div>
  <div class="grid-6">
    <div class="card"><div class="label">TCP</div><div class="value blue" id="protoTCP">0</div><div class="muted" id="pctTCP">0.0%</div></div>
    <div class="card"><div class="label">UDP</div><div class="value cyan" id="protoUDP">0</div><div class="muted" id="pctUDP">0.0%</div></div>
    <div class="card"><div class="label">ICMP</div><div class="value purple" id="protoICMP">0</div><div class="muted" id="pctICMP">0.0%</div></div>
    <div class="card"><div class="label">ICMPv6</div><div class="value purple" id="protoICMPv6">0</div><div class="muted" id="pctICMPv6">0.0%</div></div>
    <div class="card"><div class="label">ARP</div><div class="value yellow" id="protoARP">0</div><div class="muted" id="pctARP">0.0%</div></div>
    <div class="card"><div class="label">Other (IGMP/GRE/L2)</div><div class="value" id="protoOTHER">0</div><div class="muted" id="pctOTHER">0.0%</div></div>
  </div>

  <div class="section-head" style="margin-top:22px">
    <span class="section-title">📊 Live Traffic &amp; Attack Rate — Last 60 Seconds</span>
    <span class="muted">Hover charts for exact per-second values</span>
  </div>
  <div class="charts-grid">
    <div class="card">
      <div class="chart-header">
        <div class="legend">
          <span><span class="dot" style="background:#58b4ff"></span>Total Packets / sec</span>
        </div>
        <div class="muted" id="totalChartStats">Current: 0/s · Avg: 0/s · Peak: 0/s</div>
      </div>
      <div class="chart-wrap">
        <canvas id="totalChart" class="chart"></canvas>
        <div id="totalTip" class="tooltip"></div>
      </div>
    </div>
    <div class="card">
      <div class="chart-header">
        <div class="legend">
          <span><span class="dot" style="background:#ff6378"></span>Attack Packets / sec</span>
        </div>
        <div class="muted" id="attackChartStats">Current: 0/s · Avg: 0/s · Peak: 0/s</div>
      </div>
      <div class="chart-wrap">
        <canvas id="attackChart" class="chart"></canvas>
        <div id="attackTip" class="tooltip"></div>
      </div>
    </div>
  </div>

  <div class="card" style="margin-top:16px">
    <div class="label" style="margin-bottom:8px">Protocol Share Breakdown</div>
    <div class="stack-bar" id="protoStack"></div>
    <div class="proto-rows" id="protoRows"><span class="muted">Waiting for traffic…</span></div>
  </div>

  <div class="section-head" style="margin-top:22px">
    <span class="section-title">🎯 Top Attacked IPs (Live — from current session)</span>
    <span class="muted" id="topAttackedMeta">No attacks detected</span>
  </div>
  <div class="wrap" id="topAttackedWrap">
    <table>
      <thead><tr>
        <th>Last Seen</th><th>Attacked IP (Target)</th><th>Attacker IP</th>
        <th>Attack Type</th><th>Protocol</th><th>Severity</th>
        <th>Attack Packets</th><th>Ports Hit</th>
      </tr></thead>
      <tbody id="topAttackedRows"><tr><td colspan="8" class="muted">No attacks detected yet — monitor is running</td></tr></tbody>
    </table>
  </div>

  <div class="quick-links">
    <a class="quick-card" href="/attacks">
      <div><div style="font-weight:700;font-size:15px">🎯 Full Attacked Info &amp; Alert History</div><div class="muted">All target IPs, ports hit, attackers, SQLite alert log</div></div>
      <span class="blue" style="font-weight:700">Open →</span>
    </a>
    <a class="quick-card" href="/packets">
      <div><div style="font-weight:700;font-size:15px">📦 Packet Trace &amp; Database</div><div class="muted">Filter TCP · UDP · ICMP · ICMPv6 · ARP · Attack-only</div></div>
      <span class="blue" style="font-weight:700">Open →</span>
    </a>
  </div>
'''

OVERVIEW_JS = r'''
let rateSeries=[];
const hoverState={totalChart:-1, attackChart:-1};
const PROTO_COLORS={TCP:'#58b4ff',UDP:'#49d6e8',ICMP:'#b388ff',ICMPv6:'#d1a8ff',ARP:'#f4d27d',OTHER:'#88a2c4',IGMP:'#5fe0b1'};

function niceMax(v){
  if(v<=5) return 5;
  const p=Math.pow(10, Math.floor(Math.log10(v)));
  const m=v/p;
  if(m<=1.5) return 1.5*p;
  if(m<=2) return 2*p;
  if(m<=3) return 3*p;
  if(m<=5) return 5*p;
  return 10*p;
}

function drawSingleChart(canvasId, series, field, strokeColor, fillTop, fillBottom, statsId){
  const canvas=el(canvasId);
  if(!canvas||!series.length) return;
  const rect=canvas.getBoundingClientRect();
  const w=Math.max(280, Math.floor(rect.width));
  const h=Math.max(200, Math.floor(rect.height));
  const dpr=window.devicePixelRatio||1;
  if(canvas.width!==Math.floor(w*dpr)||canvas.height!==Math.floor(h*dpr)){
    canvas.width=Math.floor(w*dpr); canvas.height=Math.floor(h*dpr);
  }
  const ctx=canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);

  const padL=52, padR=20, padT=18, padB=36;
  const gw=w-padL-padR, gh=h-padT-padB;
  const vals=series.map(d=>Number(d[field]||0));
  const maxVal=niceMax(Math.max(1,...vals));
  const peak=Math.max(0,...vals);
  const avg=(vals.reduce((a,b)=>a+b,0)/vals.length).toFixed(1);
  const cur=vals[vals.length-1]||0;
  text(statsId,'Current: '+cur+'/s · Avg: '+avg+'/s · Peak: '+peak+'/s');

  /* Background */
  ctx.fillStyle='#0c1829';
  ctx.beginPath(); ctx.roundRect(padL-4, padT-4, gw+8, gh+8, 6); ctx.fill();

  ctx.font='bold 11px system-ui,-apple-system,sans-serif';
  ctx.textBaseline='middle';
  /* Grid lines + Y labels */
  const ticks=5;
  for(let i=0;i<=ticks;i++){
    const y=padT+gh*(i/ticks);
    const val=maxVal*(1-i/ticks);
    ctx.strokeStyle=i===ticks?'#3d5c88':'#1c2f4a';
    ctx.lineWidth=i===ticks?1.5:1;
    ctx.setLineDash(i===0?[]:[4,4]);
    ctx.beginPath(); ctx.moveTo(padL,y); ctx.lineTo(padL+gw,y); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle='#7a97ba';
    ctx.textAlign='right';
    ctx.fillText(val>=1000?(val/1000).toFixed(1)+'k':val>=10?Math.round(val):val.toFixed(1), padL-10, y);
  }

  const n=series.length;
  const xAt=i=>padL+(gw*(n>1?i/(n-1):0));
  const yAt=v=>padT+gh*(1-Math.min(1,Math.max(0,v/maxVal)));

  /* X-axis time labels */
  ctx.fillStyle='#7a97ba';
  ctx.textBaseline='top';
  ctx.font='10px system-ui,-apple-system,sans-serif';
  ctx.textAlign='center';
  const xTicks=[0, Math.floor((n-1)*0.25), Math.floor((n-1)*0.5), Math.floor((n-1)*0.75), n-1];
  for(const idx of xTicks){
    const ago=n-1-idx;
    const lbl=ago===0?'Now':('-'+ago+'s');
    const xp=Math.min(w-padR-18, Math.max(padL+18, xAt(idx)));
    ctx.fillText(lbl, xp, padT+gh+8);
    ctx.strokeStyle='#1c2f4a'; ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(xAt(idx),padT+gh); ctx.lineTo(xAt(idx),padT+gh+5); ctx.stroke();
  }

  const grad=ctx.createLinearGradient(0,padT,0,padT+gh);
  grad.addColorStop(0,fillTop);
  grad.addColorStop(1,fillBottom);
  ctx.beginPath();
  ctx.moveTo(xAt(0), padT+gh);
  for(let i=0;i<n;i++) ctx.lineTo(xAt(i), yAt(vals[i]));
  ctx.lineTo(xAt(n-1), padT+gh);
  ctx.closePath();
  ctx.fillStyle=grad;
  ctx.fill();

  const barW=Math.max(2, (gw/n)*0.55);
  ctx.fillStyle=fillTop;
  for(let i=0;i<n;i++){
    if(vals[i]>0){
      const y=yAt(vals[i]);
      ctx.fillRect(xAt(i)-barW/2, y, barW, padT+gh-y);
    }
  }

  ctx.beginPath();
  for(let i=0;i<n;i++){
    if(i===0) ctx.moveTo(xAt(i), yAt(vals[i]));
    else ctx.lineTo(xAt(i), yAt(vals[i]));
  }
  ctx.strokeStyle=strokeColor;
  ctx.lineWidth=2.2;
  ctx.stroke();

  const hIdx=hoverState[canvasId];
  if(hIdx>=0 && hIdx<n){
    const hx=xAt(hIdx);
    ctx.strokeStyle='rgba(210,230,255,0.5)';
    ctx.setLineDash([3,3]);
    ctx.beginPath(); ctx.moveTo(hx,padT); ctx.lineTo(hx,padT+gh); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle=strokeColor;
    ctx.beginPath(); ctx.arc(hx, yAt(vals[hIdx]), 4.5, 0, Math.PI*2); ctx.fill();
  }
}

function redrawAllCharts(){
  drawSingleChart('totalChart', rateSeries, 'pps', '#58b4ff', 'rgba(88,180,255,0.30)', 'rgba(88,180,255,0.03)', 'totalChartStats');
  drawSingleChart('attackChart', rateSeries, 'attack_pps', '#ff6378', 'rgba(255,99,120,0.34)', 'rgba(255,99,120,0.03)', 'attackChartStats');
}

function bindHover(canvasId, tipId, field, unitLabel){
  const canvas=el(canvasId), tip=el(tipId);
  if(!canvas||!tip) return;
  canvas.addEventListener('mousemove', e=>{
    if(!rateSeries.length) return;
    const r=canvas.getBoundingClientRect();
    const padL=48, padR=16, gw=Math.max(1, r.width-padL-padR);
    const rel=Math.min(1, Math.max(0, (e.clientX-r.left-padL)/gw));
    const idx=Math.round(rel*(rateSeries.length-1));
    hoverState[canvasId]=idx;
    const pt=rateSeries[idx];
    const ago=rateSeries.length-1-idx;
    tip.textContent=(ago===0?'Now':('-'+ago+'s'))+' ('+pt.label+'): '+pt[field]+' '+unitLabel;
    tip.style.display='block';
    tip.style.left=Math.min(r.width-190, Math.max(8, e.clientX-r.left+10))+'px';
    tip.style.top=Math.max(6, e.clientY-r.top-34)+'px';
    redrawAllCharts();
  });
  canvas.addEventListener('mouseleave', ()=>{
    hoverState[canvasId]=-1;
    tip.style.display='none';
    redrawAllCharts();
  });
}

bindHover('totalChart','totalTip','pps','pkt/s');
bindHover('attackChart','attackTip','attack_pps','attack pkt/s');
window.addEventListener('resize', redrawAllCharts);

function renderProtocols(counts){
  const stack=el('protoStack'), rows=el('protoRows');
  stack.replaceChildren(); rows.replaceChildren();
  const entries=Object.entries(counts||{}).filter(([,v])=>v>0).sort((a,b)=>b[1]-a[1]);
  const total=entries.reduce((a,[,v])=>a+v,0);
  text('protoTotalMeta', fmt(total)+' packets classified');

  const pmap=counts||{};
  const otherSum=Object.entries(pmap).reduce((a,[k,v])=>['TCP','UDP','ICMP','ICMPv6','ARP'].includes(k)?a:a+v,0);
  const cards=[['TCP',pmap.TCP||0],['UDP',pmap.UDP||0],['ICMP',pmap.ICMP||0],['ICMPv6',pmap.ICMPv6||0],['ARP',pmap.ARP||0],['OTHER',otherSum]];
  for(const [k,v] of cards){
    text('proto'+k, fmt(v));
    text('pct'+k, (total?(v/total*100).toFixed(1):'0.0')+'% of traffic');
  }
  if(!entries.length){
    const s=document.createElement('span'); s.className='muted'; s.textContent='No packets captured yet';
    rows.appendChild(s); return;
  }
  for(const [k,v] of entries){
    const pct=(v/total)*100;
    const c=PROTO_COLORS[k]||'#88a2c4';
    const seg=document.createElement('div');
    seg.className='stack-seg'; seg.style.width=Math.max(0.8,pct)+'%'; seg.style.background=c;
    seg.title=k+': '+fmt(v)+' ('+pct.toFixed(1)+'%)';
    stack.appendChild(seg);

    const row=document.createElement('div'); row.className='proto-row';
    const top=document.createElement('div'); top.className='proto-row-top';
    const name=document.createElement('span'); name.textContent=k; name.style.fontWeight='600';
    const val=document.createElement('span'); val.className='muted'; val.textContent=fmt(v)+' ('+pct.toFixed(1)+'%)';
    top.appendChild(name); top.appendChild(val);
    const track=document.createElement('div'); track.className='proto-track';
    const fill=document.createElement('div'); fill.className='proto-fill';
    fill.style.width=Math.max(1,pct)+'%'; fill.style.background=c;
    track.appendChild(fill); row.appendChild(top); row.appendChild(track);
    rows.appendChild(row);
  }
}

function renderTopAttacked(targets){
  const tbody=el('topAttackedRows');
  if(!tbody) return;
  tbody.replaceChildren();
  if(!targets||!targets.length){
    const tr=document.createElement('tr'), td=document.createElement('td');
    td.colSpan=8; td.textContent='No attacks detected yet — monitor is running'; td.className='muted';
    tr.appendChild(td); tbody.appendChild(tr);
    text('topAttackedMeta','No attacks detected');
    return;
  }
  text('topAttackedMeta',targets.length+' unique attacker→target pair'+(targets.length>1?'s':'')+' detected');
  for(const o of targets.slice(0,10)){
    const tr=document.createElement('tr'); tr.className='attack-row';
    cell(tr, o.last_seen, 'nowrap mono');
    cell(tr, o.attacked_ip, 'nowrap mono red');
    cell(tr, o.attacker_ip, 'nowrap mono yellow');
    pillCell(tr, o.attack_type, 'alert');
    pillCell(tr, o.protocol, 'proto');
    pillCell(tr, o.severity, o.severity==='HIGH'?'alert':'warn');
    cell(tr, fmt(o.packet_count), 'nowrap');
    cell(tr, o.attacked_ports||'—', 'wrap-col mono');
    tbody.appendChild(tr);
  }
}

async function refresh(){
  try{
    const r=await fetch('/api?include_packets=0',{cache:'no-store'});
    if(!r.ok) throw Error(r.status);
    const d=await r.json();
    const s=d.stats;
    updateHeader(d);
    text('sessionPackets', fmt(s.captured_packets));
    text('lastPacket', timeAge(s.last_packet_age)+' · '+size(s.captured_bytes));
    text('pps', Number(s.pps||0).toFixed(1)+' /s');
    text('byteRate', size(s.bytes_per_sec)+'/s throughput');
    text('attackPackets', fmt(s.attack_packets));
    text('dbAttacksMeta', 'Saved in DB: '+fmt(s.db_total_attacks));
    text('attackedTargets', fmt((d.attacked_targets||[]).length));
    text('alertCountMeta', fmt(d.alert_count)+' rule alert events');
    text('dbTotal', fmt(s.db_total_packets));
    text('flowsMeta', fmt(s.active_flows)+' active flows · '+fmt(s.unique_flows)+' unique');
    renderProtocols(s.protocol_counts||{});
    renderTopAttacked(d.attacked_targets||[]);
    rateSeries=d.rate_history||[];
    redrawAllCharts();
  }catch(e){
    text('captureState','DASHBOARD ERROR');
    console.error(e);
  }
}
refresh();
setInterval(refresh,1000);
'''

ATTACKS_BODY = r'''
  <div class="grid-4">
    <div class="card"><div class="label">Session Attack Packets</div><div class="value red" id="attackPackets">0</div><div class="muted">Flagged in current capture</div></div>
    <div class="card"><div class="label">DB Attack Events</div><div class="value red" id="dbAttackPackets">0</div><div class="muted">Persisted in packets.db</div></div>
    <div class="card"><div class="label">Attacked Targets</div><div class="value yellow" id="attackedTargets">0</div><div class="muted">Unique victim IPs in session</div></div>
    <div class="card"><div class="label">Security Alert Events</div><div class="value blue" id="alertCount">0</div><div class="muted" id="dbAlertMeta">Saved in SQLite attacks table</div></div>
  </div>

  <div class="section-head" style="margin-top:22px">
    <span class="section-title">📈 Attack Protocol Breakdown</span>
    <span class="muted" id="atkProtoMeta">No attacks recorded yet</span>
  </div>
  <div class="card">
    <div style="display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:14px;margin-bottom:14px">
      <div><div class="label">TCP Attacks</div><div class="value red" id="atkTCP">0</div></div>
      <div><div class="label">UDP Attacks</div><div class="value cyan" id="atkUDP">0</div></div>
      <div><div class="label">ICMP Attacks</div><div class="value purple" id="atkICMP">0</div></div>
      <div><div class="label">ICMPv6 Attacks</div><div class="value purple" id="atkICMPv6">0</div></div>
      <div><div class="label">ARP Attacks</div><div class="value yellow" id="atkARP">0</div></div>
    </div>
    <div class="label" style="margin-bottom:6px">Attack Distribution by Protocol</div>
    <div class="stack-bar" id="atkProtoStack"><span style="font-size:11px;color:#9db0ca;padding:2px 8px">No attacks yet</span></div>
  </div>

  <div class="section-head" style="margin-top:22px">
    <span class="section-title">🎯 Attacked Information (Targets, Attackers &amp; Ports Hit)</span>
    <div class="toolbar">
      <button class="btn active" onclick="setProto('ALL',this)">All</button>
      <button class="btn" onclick="setProto('TCP',this)">TCP</button>
      <button class="btn" onclick="setProto('UDP',this)">UDP</button>
      <button class="btn" onclick="setProto('ICMP',this)">ICMP</button>
      <button class="btn" onclick="setProto('ICMPv6',this)">ICMPv6</button>
      <button class="btn" onclick="setProto('ARP',this)">ARP</button>
      <input class="search" id="atkSearch" type="text" placeholder="Filter target IP, attacker, rule..." oninput="renderFiltered()">
    </div>
  </div>
  <div class="wrap">
    <table>
      <thead><tr>
        <th>Last Seen</th><th>Attacked IP (Target)</th><th>Attacked Ports</th>
        <th>Attacker IP</th><th>Attack Type</th><th>Protocol</th>
        <th>Severity</th><th>Attack Packets</th><th>Bytes</th><th>Details</th>
      </tr></thead>
      <tbody id="attackedRows"><tr><td colspan="10">No attacked targets detected yet</td></tr></tbody>
    </table>
  </div>

  <div class="section-head" style="margin-top:22px">
    <span class="section-title">🚨 Security Alert History (SQLite attacks table)</span>
    <span class="muted">Includes current session &amp; previous saved alerts from packets.db</span>
  </div>
  <div class="wrap">
    <table>
      <thead><tr>
        <th>Time</th><th>Severity</th><th>Attack Type</th><th>Protocol</th>
        <th>Attacker (Src)</th><th>Attacked (Dst)</th><th>Port</th><th>Packets</th><th>Details</th>
      </tr></thead>
      <tbody id="alertRows"><tr><td colspan="9">No alerts saved in database yet</td></tr></tbody>
    </table>
  </div>

  <div class="notice" style="margin-top:20px">
    <strong>🧪 Test Attack Simulation (run in another terminal):</strong><br>
    <span style="color:#a0cfff">ICMP Flood:</span>&nbsp;&nbsp;<code style="background:#1a2942;padding:2px 7px;border-radius:4px;font-size:12px">sudo ping -f -c 200 &lt;TARGET_IP&gt;</code><br>
    <span style="color:#a0cfff">TCP SYN Scan:</span>&nbsp;<code style="background:#1a2942;padding:2px 7px;border-radius:4px;font-size:12px">sudo nmap -sS --min-rate 500 -p 1-1000 &lt;TARGET_IP&gt;</code><br>
    <span style="color:#a0cfff">UDP Scan:</span>&nbsp;&nbsp;&nbsp;&nbsp;<code style="background:#1a2942;padding:2px 7px;border-radius:4px;font-size:12px">sudo nmap -sU --min-rate 300 -p 1-200 &lt;TARGET_IP&gt;</code><br>
    Replace &lt;TARGET_IP&gt; with the IP you want to test against. Results appear live above within seconds.
  </div>
'''

ATTACKS_JS = r'''
let protoFilter='ALL';
let latestTargets=[];
let latestAlerts=[];
const ATK_PROTO_COLORS={TCP:'#ff6378',UDP:'#49d6e8',ICMP:'#b388ff',ICMPv6:'#d1a8ff',ARP:'#f4d27d'};

function setProto(p, btn){
  protoFilter=p;
  document.querySelectorAll('.toolbar .btn').forEach(b=>b.classList.remove('active'));
  if(btn) btn.classList.add('active');
  renderFiltered();
}

function matchesFilter(item, fields){
  if(protoFilter!=='ALL' && String(item.protocol||'').toUpperCase()!==protoFilter.toUpperCase()) return false;
  const q=el('atkSearch').value.trim().toLowerCase();
  if(!q) return true;
  return fields.some(f=>String(item[f]||'').toLowerCase().includes(q));
}

function renderAtkProto(targets){
  const counts={TCP:0,UDP:0,ICMP:0,ICMPv6:0,ARP:0};
  for(const t of targets){
    const p=String(t.protocol||'').toUpperCase();
    if(p in counts) counts[p]+=t.packet_count||1;
  }
  for(const [k,v] of Object.entries(counts)){
    text('atk'+k, fmt(v));
  }
  const total=Object.values(counts).reduce((a,b)=>a+b,0);
  const stack=el('atkProtoStack');
  stack.replaceChildren();
  if(!total){
    const sp=document.createElement('span');
    sp.style.cssText='font-size:11px;color:#9db0ca;padding:2px 8px';
    sp.textContent='No attacks yet'; stack.appendChild(sp);
    text('atkProtoMeta','No attacks recorded yet');
    return;
  }
  text('atkProtoMeta',fmt(total)+' attack packets across '+Object.values(counts).filter(v=>v>0).length+' protocol(s)');
  for(const [k,v] of Object.entries(counts)){
    if(!v) continue;
    const pct=v/total*100;
    const seg=document.createElement('div');
    seg.className='stack-seg'; seg.style.width=Math.max(0.8,pct)+'%';
    seg.style.background=ATK_PROTO_COLORS[k]||'#88a2c4';
    seg.title=k+': '+fmt(v)+' pkts ('+pct.toFixed(1)+'%)';
    stack.appendChild(seg);
  }
}

function renderFiltered(){
  const tBody=el('attackedRows');
  tBody.replaceChildren();
  const targets=latestTargets.filter(o=>matchesFilter(o,['attacked_ip','attacker_ip','attack_type','attacked_ports','details']));
  if(!targets.length){
    const tr=document.createElement('tr'), td=document.createElement('td');
    td.colSpan=10; td.textContent='No matching attacked targets';
    tr.appendChild(td); tBody.appendChild(tr);
  } else {
    for(const o of targets){
      const tr=document.createElement('tr'); tr.className='attack-row';
      cell(tr, o.last_seen, 'nowrap mono');
      cell(tr, o.attacked_ip, 'nowrap mono red');
      cell(tr, o.attacked_ports, 'wrap-col mono');
      cell(tr, o.attacker_ip, 'nowrap mono yellow');
      pillCell(tr, o.attack_type, 'alert');
      pillCell(tr, o.protocol, 'proto');
      pillCell(tr, o.severity, o.severity==='HIGH'?'alert':'warn');
      cell(tr, fmt(o.packet_count), 'nowrap');
      cell(tr, size(o.bytes_total), 'nowrap');
      cell(tr, o.details, 'wrap-col');
      tBody.appendChild(tr);
    }
  }

  const aBody=el('alertRows');
  aBody.replaceChildren();
  const alerts=latestAlerts.filter(o=>matchesFilter(o,['src','dst','rule','dport','message']));
  if(!alerts.length){
    const tr=document.createElement('tr'), td=document.createElement('td');
    td.colSpan=9; td.textContent='No matching alerts in database';
    tr.appendChild(td); aBody.appendChild(tr);
  } else {
    for(const o of alerts){
      const tr=document.createElement('tr');
      cell(tr, o.time, 'nowrap mono');
      pillCell(tr, o.severity, o.severity==='HIGH'?'alert':'warn');
      cell(tr, o.rule, 'nowrap red');
      pillCell(tr, o.protocol||'—', 'proto');
      cell(tr, o.src, 'nowrap mono yellow');
      cell(tr, o.dst, 'nowrap mono red');
      cell(tr, o.dport, 'nowrap mono');
      cell(tr, fmt(o.packet_count||1), 'nowrap');
      cell(tr, o.message, 'wrap-col');
      aBody.appendChild(tr);
    }
  }
}

async function refresh(){
  try{
    const r=await fetch('/api/attacks?limit=200',{cache:'no-store'});
    if(!r.ok) throw Error(r.status);
    const d=await r.json();
    const s=d.stats||{};
    updateHeader(d);
    text('attackPackets', fmt(s.attack_packets));
    text('dbAttackPackets', fmt(s.db_total_attacks));
    latestTargets=d.attacked_targets||[];
    latestAlerts=d.attacks||[];
    text('attackedTargets', fmt(latestTargets.length));
    text('alertCount', fmt(latestAlerts.length));
    renderAtkProto(latestTargets);
    renderFiltered();
  }catch(e){
    text('captureState','DASHBOARD ERROR');
    console.error(e);
  }
}
refresh();
setInterval(refresh,1500);
'''

PACKETS_BODY = r'''
  <div class="grid-4">
    <div class="card"><div class="label">Total Saved in SQLite DB</div><div class="value green" id="dbTotal">0</div><div class="muted" id="dbPathMeta">packets.db</div></div>
    <div class="card"><div class="label">Session Captured</div><div class="value blue" id="sessionPackets">0</div><div class="muted" id="lastPacket">Waiting for packets</div></div>
    <div class="card"><div class="label">Attack Packets in DB</div><div class="value red" id="dbAttackPackets">0</div><div class="muted" id="sessionAttackMeta">0 in current session</div></div>
    <div class="card"><div class="label">Logger Health</div><div class="value yellow" id="drops">0</div><div class="muted" id="dropsMeta">CSV drops: 0 · DB drops: 0</div></div>
  </div>

  <div class="card" style="margin-top:16px">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:10px">
      <div class="label">Protocol Distribution (all packets in DB)</div>
      <span class="muted" id="pktProtoMeta">—</span>
    </div>
    <div class="stack-bar" id="pktProtoStack"><span style="font-size:11px;color:#9db0ca;padding:2px 8px">Waiting…</span></div>
    <div style="display:flex;gap:18px;flex-wrap:wrap;margin-top:10px;font-size:12px" id="pktProtoLegend"></div>
  </div>

  <div class="section-head" style="margin-top:16px">
    <span class="section-title">📦 Captured Packet Trace (All Types Saved in Database)</span>
    <div class="toolbar">
      <button class="btn active" data-filter="ALL" onclick="setFilter('ALL', this)">All</button>
      <button class="btn danger" data-filter="ATTACK" onclick="setFilter('ATTACK', this)">Attacked Only</button>
      <button class="btn" data-filter="TCP" onclick="setFilter('TCP', this)">TCP</button>
      <button class="btn" data-filter="UDP" onclick="setFilter('UDP', this)">UDP</button>
      <button class="btn" data-filter="ICMP" onclick="setFilter('ICMP', this)">ICMP</button>
      <button class="btn" data-filter="ICMPv6" onclick="setFilter('ICMPv6', this)">ICMPv6</button>
      <button class="btn" data-filter="ARP" onclick="setFilter('ARP', this)">ARP</button>
      <button class="btn" data-filter="OTHER" onclick="setFilter('OTHER', this)">Other</button>
      <input class="search" id="searchBox" type="text" placeholder="Filter IP / port / attack / info..." oninput="refresh()">
      <select class="select" id="limitSel" onchange="refresh()">
        <option value="50">50 rows</option>
        <option value="100" selected>100 rows</option>
        <option value="250">250 rows</option>
        <option value="500">500 rows</option>
      </select>
      <button class="btn" id="pauseBtn" onclick="togglePause()">Pause Live</button>
    </div>
  </div>
  <div class="wrap">
    <table>
      <thead><tr>
        <th>Time</th><th>Source IP</th><th>Src Port</th><th>Destination IP</th><th>Dst Port</th>
        <th>Protocol</th><th>Flags</th><th>Info</th><th>Bytes</th><th>Status / Attack</th>
      </tr></thead>
      <tbody id="packetRows"><tr><td colspan="10">Waiting for packets…</td></tr></tbody>
    </table>
  </div>
'''

PACKETS_JS = r'''
let currentFilter='ALL';
let paused=false;
const PKT_PROTO_COLORS={TCP:'#58b4ff',UDP:'#49d6e8',ICMP:'#b388ff',ICMPv6:'#d1a8ff',ARP:'#f4d27d',OTHER:'#88a2c4'};

function setFilter(f, btn){
  currentFilter=f;
  document.querySelectorAll('.toolbar [data-filter]').forEach(b=>b.classList.remove('active'));
  if(btn) btn.classList.add('active');
  refresh(true);
}

function togglePause(){
  paused=!paused;
  const btn=el('pauseBtn');
  btn.textContent=paused?'Resume Live':'Pause Live';
  btn.classList.toggle('paused', paused);
  if(!paused) refresh(true);
}

function renderProtoBar(counts){
  const stack=el('pktProtoStack'), legend=el('pktProtoLegend');
  if(!stack||!legend) return;
  const pmap=counts||{};
  const otherSum=Object.entries(pmap).reduce((a,[k,v])=>['TCP','UDP','ICMP','ICMPv6','ARP'].includes(k)?a:a+v,0);
  const entries=[['TCP',pmap.TCP||0],['UDP',pmap.UDP||0],['ICMP',pmap.ICMP||0],['ICMPv6',pmap.ICMPv6||0],['ARP',pmap.ARP||0],['OTHER',otherSum]].filter(([,v])=>v>0);
  const total=entries.reduce((a,[,v])=>a+v,0);
  if(!total){
    stack.replaceChildren();
    const sp=document.createElement('span'); sp.style.cssText='font-size:11px;color:#9db0ca;padding:2px 8px'; sp.textContent='Waiting…';
    stack.appendChild(sp); legend.replaceChildren();
    text('pktProtoMeta','—'); return;
  }
  text('pktProtoMeta',fmt(total)+' total packets');
  stack.replaceChildren(); legend.replaceChildren();
  for(const [k,v] of entries){
    const pct=v/total*100;
    const c=PKT_PROTO_COLORS[k]||'#88a2c4';
    const seg=document.createElement('div');
    seg.className='stack-seg'; seg.style.width=Math.max(0.5,pct)+'%'; seg.style.background=c;
    seg.title=k+': '+fmt(v)+' ('+pct.toFixed(1)+'%)';
    stack.appendChild(seg);
    const sp=document.createElement('span');
    sp.innerHTML='<span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:'+c+';margin-right:5px;vertical-align:middle"></span>'+
      '<span style="color:#c9daef">'+k+'</span> <span style="color:#7a97ba">'+fmt(v)+' ('+pct.toFixed(1)+'%)</span>';
    legend.appendChild(sp);
  }
}

function renderPackets(items){
  const body=el('packetRows');
  body.replaceChildren();
  if(!items||!items.length){
    const tr=document.createElement('tr'), td=document.createElement('td');
    td.colSpan=10; td.textContent='No matching packets';
    tr.appendChild(td); body.appendChild(tr); return;
  }
  for(const o of items){
    const tr=document.createElement('tr');
    if(o.is_attack) tr.className='attack-row';
    cell(tr, o.time, 'nowrap mono');
    cell(tr, o.src, 'nowrap mono');
    cell(tr, o.sport, 'nowrap mono');
    cell(tr, o.dst, 'nowrap mono');
    cell(tr, o.dport, 'nowrap mono');
    pillCell(tr, o.protocol, 'proto');
    cell(tr, o.flags, 'nowrap mono');
    cell(tr, o.info, 'wrap-col');
    cell(tr, o.bytes, 'nowrap');
    if(o.is_attack){
      pillCell(tr, o.attack_type||'ATTACK', 'alert');
    } else {
      pillCell(tr, 'NORMAL', '');
    }
    body.appendChild(tr);
  }
}

async function refresh(force){
  if(paused && !force) return;
  try{
    const q=el('searchBox').value.trim();
    const limit=el('limitSel').value||'100';
    const params=new URLSearchParams({limit});
    if(currentFilter==='ATTACK') params.set('attack_only','1');
    else if(currentFilter!=='ALL') params.set('protocol',currentFilter);
    if(q) params.set('q', q);

    const r=await fetch('/api/packets?'+params.toString(),{cache:'no-store'});
    if(!r.ok) throw Error(r.status);
    const d=await r.json();
    const s=d.stats||{};
    updateHeader(d);
    text('dbTotal', fmt(s.db_total_packets));
    text('dbPathMeta', d.db_path);
    text('sessionPackets', fmt(s.captured_packets));
    text('lastPacket', timeAge(s.last_packet_age)+' · '+size(s.captured_bytes));
    text('dbAttackPackets', fmt(s.db_total_attacks));
    text('sessionAttackMeta', fmt(s.attack_packets)+' in current session');
    const drops=(s.dropped_log_rows||0)+(s.dropped_db_rows||0);
    text('drops', fmt(drops));
    text('dropsMeta', 'CSV drops: '+fmt(s.dropped_log_rows)+' · DB drops: '+fmt(s.dropped_db_rows));
    renderProtoBar(s.protocol_counts||{});
    renderPackets(d.packets);
  }catch(e){
    text('captureState','DASHBOARD ERROR');
    console.error(e);
  }
}
refresh(true);
setInterval(()=>refresh(false),1000);
'''


def local_time(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time()).astimezone().isoformat(timespec="milliseconds")


def prune(q: deque, now: float, window: float) -> None:
    while q and now - q[0][0] > window:
        q.popleft()


def chown_to_sudo_user(path: Path) -> None:
    sudo_user = os.environ.get("SUDO_USER")
    if not sudo_user or os.geteuid() != 0:
        return
    try:
        pw = pwd.getpwnam(sudo_user)
        os.chown(path, pw.pw_uid, pw.pw_gid)
    except (KeyError, OSError):
        pass


def init_db(db_path: Path) -> tuple[int, int]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path, timeout=30.0) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS packets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                epoch REAL NOT NULL,
                src_ip TEXT,
                src_port INTEGER,
                dst_ip TEXT,
                dst_port INTEGER,
                protocol TEXT NOT NULL,
                flags TEXT,
                bytes INTEGER NOT NULL,
                info TEXT,
                is_attack INTEGER NOT NULL DEFAULT 0,
                attack_type TEXT,
                severity TEXT,
                attack_info TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attacks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                epoch REAL NOT NULL,
                severity TEXT NOT NULL,
                attack_type TEXT NOT NULL,
                protocol TEXT NOT NULL,
                attacker_ip TEXT NOT NULL,
                attacked_ip TEXT NOT NULL,
                attacked_port TEXT,
                packet_count INTEGER NOT NULL DEFAULT 1,
                bytes_total INTEGER NOT NULL DEFAULT 0,
                details TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_packets_epoch ON packets(epoch DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_packets_protocol ON packets(protocol)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_packets_attack ON packets(is_attack)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_packets_dst ON packets(dst_ip)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attacks_epoch ON attacks(epoch DESC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attacks_attacked ON attacks(attacked_ip)")
        conn.commit()
        total_packets = int(conn.execute("SELECT COUNT(*) FROM packets").fetchone()[0])
        total_attacks = int(conn.execute("SELECT COUNT(*) FROM packets WHERE is_attack = 1").fetchone()[0])
    chown_to_sudo_user(db_path)
    return total_packets, total_attacks


def _record_attacked_target_locked(rec: dict[str, Any], rule: str, severity: str, message: str, now: float) -> None:
    target_ip = rec["dst"] or "(unknown)"
    attacker_ip = rec["src"] or "(unknown)"
    proto = rec["protocol"]
    tkey = (target_ip, attacker_ip, rule, proto)
    entry = ATTACKED_TARGETS.get(tkey)
    dport = rec["dport"]
    if entry is None:
        entry = {
            "attacked_ip": target_ip,
            "attacker_ip": attacker_ip,
            "attack_type": rule,
            "protocol": proto,
            "severity": severity,
            "ports": set(),
            "packet_count": 0,
            "bytes_total": 0,
            "first_seen": rec["time"],
            "last_seen": rec["time"],
            "last_epoch": now,
            "details": message,
        }
        ATTACKED_TARGETS[tkey] = entry
    if dport not in (None, ""):
        if len(entry["ports"]) < 100:
            entry["ports"].add(int(dport))
    entry["packet_count"] += 1
    entry["bytes_total"] += int(rec["bytes"])
    entry["last_seen"] = rec["time"]
    entry["last_epoch"] = now
    if severity == "HIGH":
        entry["severity"] = "HIGH"
    entry["details"] = message


def raise_alert_locked(
    rule: str,
    severity: str,
    rec: dict[str, Any],
    message: str,
    now: float,
    packet_count: int = 1,
) -> None:
    src = rec["src"] or "(unknown)"
    dst = rec["dst"] or "(unknown)"
    proto = rec["protocol"]
    dport = str(rec["dport"]) if rec["dport"] not in (None, "") else ""

    ACTIVE_ATTACKS[(src, dst, proto)] = {
        "rule": rule,
        "severity": severity,
        "message": message,
        "expires": now + 15.0,
    }

    key = (rule, src, dst)
    if now - ALERT_LAST.get(key, 0) < 15.0:
        return
    ALERT_LAST[key] = now
    alert = {
        "time": local_time(now),
        "epoch": now,
        "severity": severity,
        "rule": rule,
        "protocol": proto,
        "src": src,
        "dst": dst,
        "dport": dport,
        "message": message,
    }
    ALERTS.append(alert)

    try:
        DB_ATTACK_QUEUE.put_nowait((
            alert["time"],
            now,
            severity,
            rule,
            proto,
            src,
            dst,
            dport,
            packet_count,
            int(rec["bytes"]),
            message,
        ))
    except queue.Full:
        STATE["dropped_db_rows"] += 1


def detect_rules_locked(rec: dict[str, Any], now: float) -> None:
    src = rec["src"] or ""
    dst = rec["dst"] or ""
    proto = rec["protocol"]
    dport = rec["dport"]
    flags = rec["flags"] or ""

    triggered: tuple[str, str, str, int] | None = None

    if proto == "TCP":
        flag_set = set(flags)
        # Anomalous scan flags
        if flags == "" or flags == "0":
            q = NULL_EVENTS[src]
            q.append((now, dst, dport))
            prune(q, now, 10)
            if len(q) >= 3:
                triggered = (
                    "TCP_NULL_SCAN",
                    "HIGH",
                    f"{len(q)} TCP NULL-flag packets toward {dst}:{dport or '*'} within 10s",
                    len(q),
                )
        elif {"F", "P", "U"}.issubset(flag_set):
            triggered = (
                "TCP_XMAS_SCAN",
                "HIGH",
                f"TCP XMAS scan flags ({flags}) toward {dst}:{dport or '*'}",
                1,
            )
        elif flag_set == {"F"}:
            q = FIN_EVENTS[src]
            q.append((now, dst, dport))
            prune(q, now, 10)
            if len(q) >= 10:
                triggered = (
                    "TCP_FIN_SCAN",
                    "MEDIUM",
                    f"{len(q)} TCP FIN-only packets within 10s",
                    len(q),
                )
        elif "R" in flag_set:
            q = RST_EVENTS[src]
            q.append((now, dst, dport))
            prune(q, now, 10)
            if len(q) >= 50:
                triggered = (
                    "TCP_RST_BURST",
                    "MEDIUM",
                    f"{len(q)} TCP RST packets within 10s",
                    len(q),
                )

        # SYN port scan & SYN flood (scoped per attacker -> target)
        if "S" in flag_set and "A" not in flag_set:
            tkey = (src, dst)
            synq = SYN_EVENTS[tkey]
            synq.append((now, dport))
            prune(synq, now, 10)
            portq = SYN_PORT_EVENTS[tkey]
            portq.append((now, dport))
            prune(portq, now, 10)
            unique_ports = len({item[1] for item in portq if item[1] is not None})
            if unique_ports >= 15:
                triggered = (
                    "TCP_PORT_SCAN",
                    "HIGH",
                    f"{unique_ports} distinct TCP destination ports received SYNs on {dst} within 10s",
                    len(synq),
                )
            elif len(synq) >= 60:
                triggered = (
                    "TCP_SYN_FLOOD",
                    "HIGH",
                    f"{len(synq)} initial TCP SYN packets toward {dst} within 10s",
                    len(synq),
                )

    elif proto == "UDP":
        sport = rec["sport"]
        is_server_reply = (
            sport in UDP_SERVER_PORTS
            and dport is not None
            and dport >= 1024
        )
        tkey = (src, dst)
        if not is_server_reply:
            uq = UDP_EVENTS[tkey]
            uq.append((now, dport))
            prune(uq, now, 10)
            upq = UDP_PORT_EVENTS[tkey]
            upq.append((now, dport))
            prune(upq, now, 10)
            unique_udp_ports = len({item[1] for item in upq if item[1] is not None})

            if dport == 53:
                dq = DNS_EVENTS[src]
                dq.append((now, dst))
                prune(dq, now, 10)
                if len(dq) >= 200:
                    triggered = (
                        "DNS_QUERY_BURST",
                        "MEDIUM",
                        f"{len(dq)} UDP/53 DNS request packets toward {dst} within 10s",
                        len(dq),
                    )

            if triggered is None:
                if unique_udp_ports >= 20:
                    triggered = (
                        "UDP_PORT_SCAN",
                        "HIGH",
                        f"{unique_udp_ports} distinct UDP destination ports probed on {dst} within 10s",
                        len(uq),
                    )
                elif len(uq) >= 200:
                    sev = "HIGH" if len(uq) >= 500 else "MEDIUM"
                    triggered = (
                        "UDP_FLOOD",
                        sev,
                        f"{len(uq)} UDP packets toward {dst}:{dport or '*'} within 10s",
                        len(uq),
                    )

    elif proto in {"ICMP", "ICMPv6"}:
        # Echo requests (ICMP type 8, ICMPv6 type 128) catch ping floods reliably at 30/10s;
        # normal Neighbor Discovery / Port Unreachable traffic needs a much higher threshold.
        is_echo_req = (proto == "ICMP" and flags.startswith("T8/")) or (
            proto == "ICMPv6" and flags.startswith("T128/")
        )
        if is_echo_req:
            eq = ICMP_ECHO_EVENTS[(src, dst)]
            eq.append((now, dst))
            prune(eq, now, 10)
            if len(eq) >= 30:
                sev = "HIGH" if len(eq) >= 100 else "MEDIUM"
                triggered = (
                    "ICMP_FLOOD",
                    sev,
                    f"{len(eq)} {proto} Echo Request packets toward {dst} within 10s",
                    len(eq),
                )
        else:
            oq = ICMP_OTHER_EVENTS[src]
            oq.append((now, dst))
            prune(oq, now, 10)
            if len(oq) >= 150:
                triggered = (
                    "ICMP_BURST",
                    "MEDIUM",
                    f"{len(oq)} {proto} packets from {src} within 10s",
                    len(oq),
                )

    elif proto == "ARP":
        aq = ARP_EVENTS[src]
        aq.append((now, dst))
        prune(aq, now, 10)
        if len(aq) >= 50:
            triggered = (
                "ARP_BURST",
                "MEDIUM",
                f"{len(aq)} ARP packets from {src} within 10s",
                len(aq),
            )

    if triggered is not None:
        rule, severity, message, pkt_cnt = triggered
        raise_alert_locked(rule, severity, rec, message, now, packet_count=pkt_cnt)
        rec["is_attack"] = 1
        rec["attack_type"] = rule
        rec["severity"] = severity
        rec["attack_info"] = f"Target {dst or '?'}:{dport if dport is not None else '*'} | {message}"
        STATE["attack_packets"] += 1
        _record_attacked_target_locked(rec, rule, severity, message, now)
        return

    # If part of an active ongoing attack window from the same attacker -> target & protocol, tag packet too
    active = ACTIVE_ATTACKS.get((src, dst, proto))
    if active is not None:
        if now <= active["expires"]:
            rec["is_attack"] = 1
            rec["attack_type"] = active["rule"]
            rec["severity"] = active["severity"]
            rec["attack_info"] = f"Target {dst or '?'}:{dport if dport is not None else '*'} | {active['message']}"
            STATE["attack_packets"] += 1
            _record_attacked_target_locked(rec, active["rule"], active["severity"], active["message"], now)
        else:
            del ACTIVE_ATTACKS[(src, dst, proto)]


def classify_packet(pkt) -> dict[str, Any]:
    ts = float(getattr(pkt, "time", time.time()))
    src = ""
    dst = ""
    proto = "OTHER"
    sport: int | None = None
    dport: int | None = None
    flags = ""
    info = ""

    if IP in pkt:
        ip = pkt[IP]
        src, dst = ip.src, ip.dst
        proto = IP_PROTO_NAMES.get(int(ip.proto), f"IP-{ip.proto}")
    elif IPv6 in pkt:
        ip = pkt[IPv6]
        src, dst = ip.src, ip.dst
        proto = IP_PROTO_NAMES.get(int(ip.nh), f"IPv6-{ip.nh}")
    elif ARP in pkt:
        arp = pkt[ARP]
        src, dst = str(arp.psrc), str(arp.pdst)
        proto = "ARP"
        op_name = {1: "who-has", 2: "is-at"}.get(int(arp.op), f"op={arp.op}")
        info = f"ARP {op_name} {dst}"

    if TCP in pkt:
        tcp = pkt[TCP]
        sport, dport = int(tcp.sport), int(tcp.dport)
        flags = str(tcp.flags)
        proto = "TCP"
        info = f"TCP {sport}->{dport} [{flags or 'NULL'}]"
    elif UDP in pkt:
        udp = pkt[UDP]
        sport, dport = int(udp.sport), int(udp.dport)
        proto = "UDP"
        hint = UDP_PORT_HINTS.get(dport) or UDP_PORT_HINTS.get(sport)
        info = f"{hint} {sport}->{dport}" if hint else f"UDP {sport}->{dport}"
    elif ICMP in pkt:
        icmp = pkt[ICMP]
        proto = "ICMP"
        itype = int(icmp.type)
        icode = int(icmp.code)
        flags = f"T{itype}/C{icode}"
        tname = ICMP_TYPE_NAMES.get(itype, f"Type {itype}")
        info = f"{tname} (type={itype}, code={icode})"
    elif proto == "ICMPv6" and IPv6 in pkt:
        payload = pkt[IPv6].payload
        itype = getattr(payload, "type", None)
        icode = getattr(payload, "code", None)
        if itype is not None:
            flags = f"T{itype}/C{icode if icode is not None else 0}"
            info = f"ICMPv6 type={itype}, code={icode if icode is not None else 0}"
        else:
            info = "ICMPv6"
    elif proto == "OTHER" and hasattr(pkt, "src") and hasattr(pkt, "dst"):
        src = str(getattr(pkt, "src", ""))
        dst = str(getattr(pkt, "dst", ""))
        info = pkt.summary() if hasattr(pkt, "summary") else "Non-IP frame"
    elif not info:
        info = proto

    length = int(len(pkt))
    return {
        "time": local_time(ts),
        "epoch": ts,
        "src": src,
        "dst": dst,
        "sport": sport,
        "dport": dport,
        "protocol": proto,
        "flags": flags,
        "bytes": length,
        "info": info,
        "is_attack": 0,
        "attack_type": "",
        "severity": "",
        "attack_info": "",
    }


def on_packet(pkt) -> None:
    global LAST_FLOW_PRUNE
    try:
        rec = classify_packet(pkt)
        now = time.time()
        second = int(now)

        with STATE_LOCK:
            STATE["captured_packets"] += 1
            STATE["captured_bytes"] += rec["bytes"]
            STATE["protocol_counts"][rec["protocol"]] = STATE["protocol_counts"].get(rec["protocol"], 0) + 1
            STATE["last_packet_at"] = rec["time"]
            STATE["last_packet_epoch"] = now

            detect_rules_locked(rec, now)
            PACKETS.append(rec)

            if not RATE_BUCKETS or RATE_BUCKETS[-1][0] != second:
                RATE_BUCKETS.append([second, 0, 0, 0])
            RATE_BUCKETS[-1][1] += 1
            RATE_BUCKETS[-1][2] += rec["bytes"]
            if rec["is_attack"]:
                RATE_BUCKETS[-1][3] += 1

            key = (rec["src"], rec["sport"], rec["dst"], rec["dport"], rec["protocol"])
            flow = FLOW_CACHE.get(key)
            if flow is None:
                FLOW_CACHE[key] = {"last": now, "packets": 1, "bytes": rec["bytes"]}
                STATE["unique_flows"] += 1
            else:
                flow["last"] = now
                flow["packets"] += 1
                flow["bytes"] += rec["bytes"]

            if now - LAST_FLOW_PRUNE >= 10:
                for fkey, fval in list(FLOW_CACHE.items()):
                    if now - fval["last"] > 300:
                        del FLOW_CACHE[fkey]
                for akey, aval in list(ACTIVE_ATTACKS.items()):
                    if now > aval["expires"]:
                        del ACTIVE_ATTACKS[akey]
                LAST_FLOW_PRUNE = now

            if len(FLOW_CACHE) > 50000:
                oldest = sorted(FLOW_CACHE.items(), key=lambda kv: kv[1]["last"])[:1000]
                for fkey, _ in oldest:
                    FLOW_CACHE.pop(fkey, None)
            STATE["active_flows"] = len(FLOW_CACHE)

        db_row = (
            rec["time"],
            rec["epoch"],
            rec["src"],
            rec["sport"],
            rec["dst"],
            rec["dport"],
            rec["protocol"],
            rec["flags"],
            rec["bytes"],
            rec["info"],
            rec["is_attack"],
            rec["attack_type"],
            rec["severity"],
            rec["attack_info"],
        )
        try:
            DB_PACKET_QUEUE.put_nowait(db_row)
        except queue.Full:
            with STATE_LOCK:
                STATE["dropped_db_rows"] += 1

        if CSV_QUEUE is not None:
            row_for_csv = {
                "time": rec["time"],
                "src": rec["src"],
                "sport": "" if rec["sport"] is None else rec["sport"],
                "dst": rec["dst"],
                "dport": "" if rec["dport"] is None else rec["dport"],
                "protocol": rec["protocol"],
                "flags": rec["flags"],
                "bytes": rec["bytes"],
                "info": rec["info"],
                "is_attack": rec["is_attack"],
                "attack_type": rec["attack_type"],
                "severity": rec["severity"],
                "attack_info": rec["attack_info"],
            }
            try:
                CSV_QUEUE.put_nowait(row_for_csv)
            except queue.Full:
                with STATE_LOCK:
                    STATE["dropped_log_rows"] += 1
    except Exception as exc:
        with STATE_LOCK:
            STATE["capture_error"] = f"Packet handler: {type(exc).__name__}: {exc}"


def db_writer(db_path: Path) -> None:
    try:
        conn = sqlite3.connect(db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        pkt_batch: list[tuple] = []
        atk_batch: list[tuple] = []
        last_commit = time.time()

        def flush_batches() -> None:
            nonlocal pkt_batch, atk_batch, last_commit
            if not pkt_batch and not atk_batch:
                return
            if pkt_batch:
                conn.executemany(
                    """
                    INSERT INTO packets (
                        timestamp, epoch, src_ip, src_port, dst_ip, dst_port,
                        protocol, flags, bytes, info, is_attack, attack_type,
                        severity, attack_info
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    pkt_batch,
                )
            if atk_batch:
                conn.executemany(
                    """
                    INSERT INTO attacks (
                        timestamp, epoch, severity, attack_type, protocol,
                        attacker_ip, attacked_ip, attacked_port, packet_count,
                        bytes_total, details
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    atk_batch,
                )
            conn.commit()
            n_pkt = len(pkt_batch)
            n_atk_pkt = sum(1 for row in pkt_batch if row[10] == 1)
            n_atk_evt = len(atk_batch)
            with STATE_LOCK:
                STATE["db_saved_packets"] += n_pkt
                STATE["db_saved_attacks"] += n_atk_evt
                STATE["db_total_packets"] += n_pkt
                STATE["db_total_attacks"] += n_atk_pkt
            pkt_batch.clear()
            atk_batch.clear()
            last_commit = time.time()

        while not STOP_EVENT.is_set() or not DB_PACKET_QUEUE.empty() or not DB_ATTACK_QUEUE.empty():
            got_item = False
            try:
                pkt_batch.append(DB_PACKET_QUEUE.get(timeout=0.2))
                DB_PACKET_QUEUE.task_done()
                got_item = True
            except queue.Empty:
                pass

            while len(pkt_batch) < 200:
                try:
                    pkt_batch.append(DB_PACKET_QUEUE.get_nowait())
                    DB_PACKET_QUEUE.task_done()
                    got_item = True
                except queue.Empty:
                    break

            while len(atk_batch) < 100:
                try:
                    atk_batch.append(DB_ATTACK_QUEUE.get_nowait())
                    DB_ATTACK_QUEUE.task_done()
                    got_item = True
                except queue.Empty:
                    break

            if len(pkt_batch) >= 50 or atk_batch or (not got_item and (pkt_batch or atk_batch)) or (time.time() - last_commit >= 1.0):
                flush_batches()

        flush_batches()
        conn.close()
    except Exception as exc:
        with STATE_LOCK:
            STATE["capture_error"] = f"DB writer: {type(exc).__name__}: {exc}"


def csv_writer(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "time", "src", "sport", "dst", "dport", "protocol",
        "flags", "bytes", "info", "is_attack", "attack_type", "severity", "attack_info",
    ]
    new_file = not csv_path.exists() or csv_path.stat().st_size == 0
    try:
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                writer.writeheader()
                f.flush()
            pending = 0
            last_flush = time.time()
            while not STOP_EVENT.is_set() or not CSV_QUEUE.empty():
                try:
                    item = CSV_QUEUE.get(timeout=0.25)
                except queue.Empty:
                    item = None
                if item is not None:
                    writer.writerow(item)
                    pending += 1
                    CSV_QUEUE.task_done()
                if pending >= 50 or time.time() - last_flush >= 1:
                    f.flush()
                    pending = 0
                    last_flush = time.time()
            f.flush()
    except Exception as exc:
        with STATE_LOCK:
            STATE["capture_error"] = f"CSV writer: {type(exc).__name__}: {exc}"


def capture_worker(interface: str, bpf: str | None) -> None:
    try:
        with STATE_LOCK:
            STATE["capture_status"] = "Live capture"
        while not STOP_EVENT.is_set():
            try:
                kwargs: dict[str, Any] = {"iface": interface, "prn": on_packet, "store": False, "timeout": 1}
                if bpf:
                    kwargs["filter"] = bpf
                sniff(**kwargs)
            except Exception as exc:
                with STATE_LOCK:
                    STATE["capture_status"] = "Capture error"
                    STATE["capture_error"] = f"{type(exc).__name__}: {exc}"
                return
        with STATE_LOCK:
            STATE["capture_status"] = "Stopped"
    except Exception as exc:
        with STATE_LOCK:
            STATE["capture_status"] = "Capture error"
            STATE["capture_error"] = f"{type(exc).__name__}: {exc}"


def query_packets(db_path: Path, protocol: str = "ALL", attack_only: bool = False, search: str = "", limit: int = 100) -> list[dict[str, Any]]:
    limit = max(1, min(limit, 500))
    proto_norm = protocol.strip().upper()
    search_norm = search.strip().lower()

    # Check live memory buffer first for instant sub-second updates, or fall back to SQLite for filtered queries
    with STATE_LOCK:
        mem_packets = list(PACKETS)

    def matches(p: dict[str, Any]) -> bool:
        if attack_only and not p.get("is_attack"):
            return False
        p_proto = str(p.get("protocol", "")).upper()
        if proto_norm and proto_norm != "ALL":
            if proto_norm == "OTHER":
                if p_proto in {"TCP", "UDP", "ICMP", "ICMPV6", "ARP"}:
                    return False
            elif proto_norm == "ICMPV6":
                if p_proto != "ICMPV6":
                    return False
            elif p_proto != proto_norm:
                return False
        if search_norm:
            hay = " ".join(
                str(p.get(k) or "")
                for k in ("src", "dst", "sport", "dport", "protocol", "flags", "info", "attack_type", "attack_info")
            ).lower()
            if search_norm not in hay:
                return False
        return True

    filtered_mem = [dict(p) for p in reversed(mem_packets) if matches(p)]
    oldest_mem_epoch = mem_packets[0]["epoch"] if mem_packets else None
    for p in filtered_mem:
        p.pop("epoch", None)
    if len(filtered_mem) >= limit or not db_path.exists():
        return filtered_mem[:limit]

    # Query SQLite for older/filtered rows beyond the in-memory deque window
    clauses: list[str] = []
    params: list[Any] = []
    if oldest_mem_epoch is not None:
        clauses.append("epoch < ?")
        params.append(oldest_mem_epoch)
    if attack_only:
        clauses.append("is_attack = 1")
    if proto_norm and proto_norm != "ALL":
        if proto_norm == "OTHER":
            clauses.append("UPPER(protocol) NOT IN ('TCP', 'UDP', 'ICMP', 'ICMPV6', 'ARP')")
        else:
            clauses.append("UPPER(protocol) = ?")
            params.append(proto_norm)
    if search_norm:
        like = f"%{search_norm}%"
        clauses.append(
            "(LOWER(COALESCE(src_ip,'')) LIKE ? OR LOWER(COALESCE(dst_ip,'')) LIKE ? "
            "OR CAST(COALESCE(src_port,'') AS TEXT) LIKE ? OR CAST(COALESCE(dst_port,'') AS TEXT) LIKE ? "
            "OR LOWER(COALESCE(attack_type,'')) LIKE ? OR LOWER(COALESCE(info,'')) LIKE ?)"
        )
        params.extend([like, like, like, like, like, like])

    remaining = limit - len(filtered_mem)
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = (
        "SELECT timestamp, src_ip, src_port, dst_ip, dst_port, protocol, flags, bytes, info, "
        "is_attack, attack_type, severity, attack_info "
        f"FROM packets {where_sql} ORDER BY id DESC LIMIT ?"
    )
    params.append(remaining)
    db_rows: list[dict[str, Any]] = []
    try:
        with sqlite3.connect(db_path, timeout=5.0) as conn:
            for r in conn.execute(sql, params):
                db_rows.append({
                    "time": r[0],
                    "src": r[1],
                    "sport": r[2],
                    "dst": r[3],
                    "dport": r[4],
                    "protocol": r[5],
                    "flags": r[6],
                    "bytes": r[7],
                    "info": r[8],
                    "is_attack": r[9],
                    "attack_type": r[10],
                    "severity": r[11],
                    "attack_info": r[12],
                })
    except sqlite3.Error:
        return filtered_mem[:limit]
    return (filtered_mem + db_rows)[:limit]


def query_attacks(db_path: Path, limit: int = 100) -> list[dict[str, Any]]:
    limit = max(1, min(limit, 500))
    if not db_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with sqlite3.connect(db_path, timeout=5.0) as conn:
            for r in conn.execute(
                """
                SELECT timestamp, severity, attack_type, protocol, attacker_ip,
                       attacked_ip, attacked_port, packet_count, bytes_total, details
                FROM attacks ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ):
                rows.append({
                    "time": r[0],
                    "severity": r[1],
                    "rule": r[2],
                    "protocol": r[3],
                    "src": r[4],
                    "dst": r[5],
                    "dport": r[6],
                    "packet_count": r[7],
                    "bytes_total": r[8],
                    "message": r[9],
                })
    except sqlite3.Error:
        return []
    return rows


def format_ports(ports: set[int]) -> str:
    if not ports:
        return "—"
    ordered = sorted(ports)
    if len(ordered) <= 8:
        return ", ".join(str(p) for p in ordered)
    head = ", ".join(str(p) for p in ordered[:8])
    return f"{head} (+{len(ordered) - 8} more)"


def dashboard_snapshot(
    protocol: str = "ALL",
    attack_only: bool = False,
    search: str = "",
    limit: int = 100,
    include_packets: bool = True,
) -> dict[str, Any]:
    now = time.time()
    with STATE_LOCK:
        data = dict(STATE)
        current_second = int(now)
        recent = [b for b in RATE_BUCKETS if b[0] >= current_second - 4]
        pps = sum(b[1] for b in recent) / 5.0
        bps = sum(b[2] for b in recent) / 5.0
        attack_pps = sum(b[3] for b in recent) / 5.0
        last_age = now - data["last_packet_epoch"] if data["last_packet_epoch"] is not None else None
        bucket_map = {b[0]: (b[1], b[3]) for b in RATE_BUCKETS}
        rate_history = []
        for sec in range(current_second - 59, current_second + 1):
            tot_s, atk_s = bucket_map.get(sec, (0, 0))
            rate_history.append({
                "label": datetime.fromtimestamp(sec).strftime("%H:%M:%S"),
                "pps": tot_s,
                "attack_pps": atk_s,
            })
        alerts = [dict(a) for a in reversed(list(ALERTS)[-100:])]
        proto_counts = dict(data["protocol_counts"])
        db_path = Path(data["db_path"])
        attacked_targets = [
            {
                "attacked_ip": item["attacked_ip"],
                "attacker_ip": item["attacker_ip"],
                "attack_type": item["attack_type"],
                "protocol": item["protocol"],
                "severity": item["severity"],
                "attacked_ports": format_ports(item["ports"]),
                "packet_count": item["packet_count"],
                "bytes_total": item["bytes_total"],
                "first_seen": item["first_seen"],
                "last_seen": item["last_seen"],
                "details": item["details"],
            }
            for item in sorted(
                ATTACKED_TARGETS.values(),
                key=lambda x: x["last_epoch"],
                reverse=True,
            )[:100]
        ]

    packets = query_packets(db_path, protocol=protocol, attack_only=attack_only, search=search, limit=limit) if include_packets else []
    data["pps"] = pps
    data["attack_pps"] = attack_pps
    data["bytes_per_sec"] = bps
    data["last_packet_age"] = last_age
    data["protocol_counts"] = proto_counts
    for a in alerts:
        a.pop("epoch", None)

    return {
        "stats": data,
        "rate_history": rate_history,
        "packets": packets,
        "alerts": alerts,
        "attacked_targets": attacked_targets,
        "alert_count": len(ALERTS),
        "interface": STATE["interface"],
        "csv_path": STATE["csv_path"],
        "db_path": STATE["db_path"],
        "filter": STATE["filter"],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        protocol = qs.get("protocol", ["ALL"])[0]
        attack_only = qs.get("attack_only", ["0"])[0] in {"1", "true", "yes"}
        include_packets = qs.get("include_packets", ["1"])[0] not in {"0", "false", "no"}
        search = qs.get("q", [""])[0]
        try:
            limit = int(qs.get("limit", ["100"])[0])
        except ValueError:
            limit = 100

        if parsed.path == "/api":
            self._send_json(
                dashboard_snapshot(
                    protocol=protocol,
                    attack_only=attack_only,
                    search=search,
                    limit=limit,
                    include_packets=include_packets,
                )
            )
        elif parsed.path == "/api/packets":
            snap = dashboard_snapshot(
                protocol=protocol,
                attack_only=attack_only,
                search=search,
                limit=limit,
                include_packets=True,
            )
            self._send_json(snap)
        elif parsed.path == "/api/attacks":
            snap = dashboard_snapshot(include_packets=False)
            db_path = Path(STATE["db_path"])
            db_attacks = query_attacks(db_path, limit=limit)
            # Merge any very recent in-memory alerts not yet flushed to SQLite
            seen = {(a["time"], a["rule"], a["src"], a["dst"]) for a in db_attacks}
            merged = list(db_attacks)
            for a in snap["alerts"]:
                k = (a["time"], a["rule"], a["src"], a["dst"])
                if k not in seen:
                    merged.insert(0, a)
            snap["attacks"] = merged[:limit]
            self._send_json(snap)
        elif parsed.path in {"/", "/index.html", "/overview"}:
            self._send_html(
                render_page(
                    "overview",
                    "Overview & Graphs",
                    "Page 1 of 3 · Live Traffic Rates, All-Protocol Breakdown &amp; System Summary",
                    OVERVIEW_BODY,
                    OVERVIEW_JS,
                )
            )
        elif parsed.path == "/attacks":
            self._send_html(
                render_page(
                    "attacks",
                    "Attacked Info & Alerts",
                    "Page 2 of 3 · Attacked Targets, Ports Hit, Attackers &amp; SQLite Alert History",
                    ATTACKS_BODY,
                    ATTACKS_JS,
                )
            )
        elif parsed.path == "/packets":
            self._send_html(
                render_page(
                    "packets",
                    "Packet Trace & DB",
                    "Page 3 of 3 · All Captured Packet Types (TCP · UDP · ICMP · ICMPv6 · ARP · Other) in SQLite DB",
                    PACKETS_BODY,
                    PACKETS_JS,
                )
            )
        else:
            self.send_error(404)


def main() -> int:
    parser = argparse.ArgumentParser(description="Single-file live all-protocol packet monitor, attack info tracker, and SQLite logger")
    parser.add_argument("-i", "--interface", default=DEFAULT_INTERFACE, help="Network interface (default: wlan0)")
    parser.add_argument("--host", default="127.0.0.1", help="Dashboard bind address; keep 127.0.0.1 unless you understand exposure risks")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database output path")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Packet metadata CSV output path")
    parser.add_argument("--bpf", default=None, help='Optional capture filter, e.g. "tcp or udp or icmp"')
    parser.add_argument("--fresh", action="store_true", help="Clear existing SQLite DB and CSV log before starting")
    args = parser.parse_args()

    if os.name != "posix":
        print("ERROR: This script is intended for Linux/Unix packet capture.")
        return 2
    if os.geteuid() != 0:
        print("ERROR: Live packet capture usually requires root privileges on Linux.")
        print("Run with sudo, using your venv's Python executable.")
        return 2

    try:
        from scapy.all import get_if_list
        interfaces = get_if_list()
        if args.interface not in interfaces:
            print(f"ERROR: Interface '{args.interface}' not found.")
            print("Available interfaces:", ", ".join(interfaces))
            return 2
    except Exception as exc:
        print(f"ERROR checking interfaces: {exc}")
        return 2

    args.db = args.db.expanduser().resolve()
    args.csv = args.csv.expanduser().resolve()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        for p in (args.db, Path(f"{args.db}-wal"), Path(f"{args.db}-shm"), args.csv):
            if p.exists():
                p.unlink()
    db_total_packets, db_total_attacks = init_db(args.db)

    with STATE_LOCK:
        STATE["interface"] = args.interface
        STATE["started_at"] = local_time()
        STATE["csv_path"] = str(args.csv)
        STATE["db_path"] = str(args.db)
        STATE["db_total_packets"] = db_total_packets
        STATE["db_total_attacks"] = db_total_attacks
        STATE["filter"] = args.bpf or "(none)"

    db_thread = threading.Thread(target=db_writer, args=(args.db,), daemon=True, name="packet-db-writer")
    db_thread.start()
    writer = threading.Thread(target=csv_writer, args=(args.csv,), daemon=True, name="packet-csv-writer")
    writer.start()
    capture = threading.Thread(target=capture_worker, args=(args.interface, args.bpf), daemon=True, name="packet-capture")
    capture.start()

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        STOP_EVENT.set()
        print(f"ERROR starting dashboard on {args.host}:{args.port}: {exc}")
        return 2

    print("=" * 65)
    print("LIVE PACKET & ATTACK MONITOR STARTED")
    print(f"Interface     : {args.interface}")
    print(f"Dashboard     : http://{args.host}:{args.port}")
    print(f"SQLite DB     : {args.db} (existing packets: {db_total_packets})")
    print(f"Packet CSV    : {args.csv}")
    print(f"BPF filter    : {args.bpf or '(none)'}")
    print("Protocols     : ALL (TCP, UDP, ICMP, ICMPv6, ARP, IGMP, Other)")
    print("Keep this terminal open. Ctrl+C stops capture and dashboard.")
    print("=" * 65)
    if args.host == "127.0.0.1" and not os.environ.get("NIDS_NO_BROWSER"):
        if os.environ.get("SUDO_USER"):
            try:
                subprocess.Popen(
                    ["su", "-", os.environ["SUDO_USER"], "-c", f"xdg-open http://127.0.0.1:{args.port}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
        else:
            threading.Timer(1, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()

    def stop_handler(_sig, _frame):
        STOP_EVENT.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        STOP_EVENT.set()
        server.server_close()
        capture.join(timeout=2)
        db_thread.join(timeout=4)
        writer.join(timeout=3)
        print("Stopped. SQLite DB:", args.db)
        print("Packet metadata CSV:", args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
