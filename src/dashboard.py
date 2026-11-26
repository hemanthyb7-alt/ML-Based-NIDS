from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import deque
from datetime import datetime
import csv
import json
import time
import threading
import webbrowser

ROOT = Path.home() / "ml-nids"
FLOW_FILE = ROOT / "results/live/live_flows.csv"
PRED_FILE = ROOT / "results/live/live_candidate_predictions.csv"
HOST = "127.0.0.1"
PORT = 8765

PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NIDS Live Dashboard</title>
<style>
:root {
  color-scheme: dark;
  font-family: system-ui, sans-serif;
  background: #0a1020;
  color: #e5edf8;
}
* { box-sizing: border-box; }
body { margin: 0; background: #0a1020; }
header {
  padding: 22px 5%;
  background: #101b31;
  border-bottom: 1px solid #263650;
  display: flex; justify-content: space-between;
  align-items: center; gap: 16px; flex-wrap: wrap;
}
h1 { margin: 0; font-size: 24px; }
.sub { color: #99acc5; font-size: 13px; margin-top: 5px; }
.status {
  border: 1px solid #2d806c; border-radius: 20px;
  color: #73e4bd; padding: 7px 13px; font-size: 12px;
}
main { max-width: 1400px; padding: 24px; margin: auto; }
.metrics {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 15px;
}
.card {
  background: #111c30; border: 1px solid #263650;
  border-radius: 13px; padding: 19px;
}
.metric-label { color: #9eb0c8; font-size: 13px; }
.metric-value { font-size: 32px; font-weight: 700; margin-top: 10px; }
.muted { color: #9eb0c8; font-size: 12px; margin-top: 5px; }
.section-title {
  font-size: 17px; margin: 26px 0 13px;
  display: flex; justify-content: space-between; gap: 12px;
}
.bar { height: 7px; background: #293850; border-radius: 8px; margin-top: 12px; }
.bar span { display: block; height: 100%; background: #48d6ae; border-radius: 8px; }
.table-wrap { overflow-x: auto; border: 1px solid #263650; border-radius: 12px; }
table { border-collapse: collapse; width: 100%; min-width: 850px; background: #111c30; }
th, td {
  text-align: left; padding: 12px 14px; border-bottom: 1px solid #263650;
  font-size: 12px; white-space: nowrap;
}
th { color: #9eb0c8; background: #16243b; font-weight: 600; }
tr:last-child td { border-bottom: 0; }
.bad { color: #ff7e89; font-weight: 700; }
.good { color: #74e4b9; font-weight: 700; }
.note {
  margin-top: 20px; background: #292313; color: #f0d8a0;
  border: 1px solid #66552c; border-radius: 10px;
  padding: 14px; font-size: 12px; line-height: 1.7;
}
.footer { color: #8194ad; text-align: center; padding: 22px; font-size: 12px; }
@media(max-width:850px) {
  .metrics { grid-template-columns: repeat(2, minmax(0,1fr)); }
  main { padding: 14px; }
}
@media(max-width:450px) {
  .metrics { grid-template-columns: 1fr 1fr; gap: 8px; }
  .metric-value { font-size: 25px; }
  .card { padding: 12px; }
}
</style>
</head>
<body>
<header>
  <div>
    <h1>🛡 NIDS Live Dashboard</h1>
    <div class="sub">Machine-learning network intrusion monitor · CICFlowMeter · Python</div>
  </div>
  <div class="status" id="connection">CONNECTING…</div>
</header>
<main>
  <div class="metrics">
    <div class="card">
      <div class="metric-label">Captured flows</div>
      <div class="metric-value" id="flows">—</div>
      <div class="muted" id="captureAge">Reading capture file…</div>
    </div>
    <div class="card">
      <div class="metric-label">Predicted flows</div>
      <div class="metric-value" id="predictions">—</div>
      <div class="muted" id="predictionAge">Reading prediction file…</div>
    </div>
    <div class="card">
      <div class="metric-label">Flagged as attacks</div>
      <div class="metric-value bad" id="attacks">—</div>
      <div class="muted" id="attackRate">Awaiting predictions</div>
    </div>
    <div class="card">
      <div class="metric-label">Average attack probability</div>
      <div class="metric-value" id="average">—</div>
      <div class="bar"><span id="probBar" style="width:0%"></span></div>
    </div>
  </div>

  <div class="section-title">
    <strong>Latest flow predictions</strong>
    <span class="muted">Refreshes every 5 seconds</span>
  </div>
  <div class="table-wrap">
    <table>
      <thead><tr>
        <th>Time</th><th>Source IP</th><th>Src Port</th>
        <th>Destination IP</th><th>Dst Port</th><th>Protocol</th>
        <th>Prediction</th><th>Attack score</th>
      </tr></thead>
      <tbody id="rows">
        <tr><td colspan="8">Waiting for prediction data…</td></tr>
      </tbody>
    </table>
  </div>
  <div class="note">
    <strong>Research prototype warning:</strong>
    Model predictions are experimental. Feature calculations have not been
    fully validated against training data, and live detection accuracy has
    not been established. A BENIGN prediction does not guarantee that a
    flow is safe.
  </div>
  <div class="footer">Local dashboard · <span id="updated">Waiting for update</span></div>
</main>
<script>
function setText(id, value) {
  document.getElementById(id).textContent = value;
}
function ageText(age) {
  if (age === null || age === undefined) return "File not available";
  if (age < 60) return "Updated " + Math.round(age) + "s ago";
  if (age < 3600) return "Updated " + Math.floor(age / 60) + "m ago";
  return "Updated " + Math.floor(age / 3600) + "h ago";
}
function scoreText(value) {
  const n = Number(value);
  return Number.isFinite(n) ? (n * 100).toFixed(2) + "%" : "—";
}
function addCell(row, value, className) {
  const cell = document.createElement("td");
  cell.textContent = value === null || value === undefined || value === ""
    ? "—" : String(value);
  if (className) cell.className = className;
  row.appendChild(cell);
}
function renderRows(records) {
  const target = document.getElementById("rows");
  target.replaceChildren();

  if (!records || !records.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 8;
    cell.textContent = "No predictions yet. Start capture and prediction in the other terminals.";
    row.appendChild(cell);
    target.appendChild(row);
    return;
  }

  [...records].reverse().forEach(item => {
    const row = document.createElement("tr");
    const pred = String(item["Prediction"] || "").toUpperCase();
    addCell(row, item["timestamp"]);
    addCell(row, item["src_ip"]);
    addCell(row, item["src_port"]);
    addCell(row, item["dst_ip"]);
    addCell(row, item["dst_port"]);
    addCell(row, item["protocol"]);
    addCell(row, pred, pred === "ATTACK" ? "bad" : "good");
    addCell(row, scoreText(item["Attack probability"]));
    target.appendChild(row);
  });
}
async function refresh() {
  try {
    const response = await fetch("/api", {cache: "no-store"});
    if (!response.ok) throw new Error("HTTP " + response.status);
    const d = await response.json();

    setText("connection", "● DASHBOARD CONNECTED");
    setText("flows", d.flow_count);
    setText("predictions", d.prediction_count);
    setText("attacks", d.attack_count);
    setText("captureAge", "Capture file · " + ageText(d.capture_age));
    setText("predictionAge", "Prediction file · " + ageText(d.prediction_age));
    setText("attackRate", d.prediction_count
      ? ((d.attack_count / d.prediction_count) * 100).toFixed(2) + "% of predicted flows flagged"
      : "Awaiting predictions");
    setText("average", d.average_probability === null
      ? "—" : (d.average_probability * 100).toFixed(2) + "%");
    document.getElementById("probBar").style.width =
      Math.max(0, Math.min(100, (d.average_probability || 0) * 100)) + "%";
    setText("updated", "Last dashboard refresh: " + new Date().toLocaleTimeString());
    renderRows(d.recent);
  } catch (error) {
    setText("connection", "● RECONNECTING");
    console.error(error);
  }
}
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


def file_age(path):
    try:
        return max(0, time.time() - path.stat().st_mtime)
    except OSError:
        return None


def row_count(path):
    if not path.exists():
        return 0
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def prediction_data():
    count = attacks = 0
    probability_sum = 0.0
    probability_count = 0
    recent = deque(maxlen=25)

    if PRED_FILE.exists():
        try:
            with PRED_FILE.open(
                "r", encoding="utf-8-sig", errors="replace", newline=""
            ) as f:
                for row in csv.DictReader(f):
                    if not row:
                        continue
                    count += 1
                    recent.append(row)

                    if str(row.get("Prediction", "")).strip().upper() == "ATTACK":
                        attacks += 1

                    try:
                        p = float(row.get("Attack probability", ""))
                        if 0 <= p <= 1:
                            probability_sum += p
                            probability_count += 1
                    except (ValueError, TypeError):
                        pass
        except OSError:
            pass

    avg = probability_sum / probability_count if probability_count else None
    return count, attacks, avg, list(recent)


def snapshot():
    count, attacks, avg, recent = prediction_data()
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "flow_count": row_count(FLOW_FILE),
        "prediction_count": count,
        "attack_count": attacks,
        "average_probability": avg,
        "capture_age": file_age(FLOW_FILE),
        "prediction_age": file_age(PRED_FILE),
        "recent": recent,
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api":
            payload = json.dumps(snapshot()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/" or self.path.startswith("/?"):
            payload = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        return


if __name__ == "__main__":
    url = f"http://{HOST}:{PORT}"
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"NIDS dashboard running at {url}")
    print("Keep this terminal open. Press Ctrl+C to stop the dashboard.")
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
        server.server_close()
