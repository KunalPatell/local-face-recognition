"""Plain Flask attendance dashboard built from data/log.csv recognition events."""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template_string, request

try:
    from config import LOG_CSV_PATH
except ImportError:
    LOG_CSV_PATH = "data/log.csv"


LOG_PATH = Path(LOG_CSV_PATH)
WORK_DAY_HOURS = 8.0
WORK_WEEK_HOURS = 40.0
WORK_MONTH_HOURS = 160.0
BREAK_THRESHOLD_HOURS = 5.0
BREAK_DURATION_HOURS = 1.0

app = Flask(__name__)


def parse_time(value: str) -> datetime | None:
    value = (value or "").strip()
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def parse_date(value: str | None, fallback: date) -> date:
    if not value:
        return fallback
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return fallback


def fmt_time(dt: datetime | None) -> str:
    if dt is None:
        return "-"
    return dt.strftime("%I:%M %p").lstrip("0")


def fmt_day(dt: datetime | date) -> str:
    return dt.strftime("%a, %d %b %Y")


def load_log(path: Path = LOG_PATH) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []

    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ts = parse_time(row.get("time", ""))
            name = (row.get("name") or "").strip()
            if ts is None or not name:
                continue
            rows.append({"time": ts, "name": name, "date": ts.date()})
    return sorted(rows, key=lambda row: row["time"])


def daily_records(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[date, list[datetime]] = defaultdict(list)
    for event in events:
        grouped[event["date"]].append(event["time"])

    records: list[dict[str, Any]] = []
    for day, stamps in grouped.items():
        stamps = sorted(stamps)
        punch_in = stamps[0]
        punch_out = stamps[-1]
        session_hours = max(0.0, (punch_out - punch_in).total_seconds() / 3600.0)
        break_hours = BREAK_DURATION_HOURS if session_hours >= BREAK_THRESHOLD_HOURS else 0.0
        production_hours = min(WORK_DAY_HOURS, max(0.0, session_hours - break_hours))
        overtime_hours = max(0.0, session_hours - break_hours - WORK_DAY_HOURS)
        records.append(
            {
                "date": day,
                "punch_in_dt": punch_in,
                "punch_out_dt": punch_out,
                "session_hours": session_hours,
                "break_hours": break_hours,
                "production_hours": production_hours,
                "overtime_hours": overtime_hours,
                "events": len(stamps),
            }
        )
    return sorted(records, key=lambda row: row["date"], reverse=True)


def metric_rows(today_hours: float, week_hours: float, month_hours: float, overtime: float) -> list[dict[str, Any]]:
    return [
        {"name": "Today", "value": today_hours, "total": WORK_DAY_HOURS, "color": "#4F46E5"},
        {"name": "This week", "value": week_hours, "total": WORK_WEEK_HOURS, "color": "#0EA5E9"},
        {"name": "This month", "value": month_hours, "total": WORK_MONTH_HOURS, "color": "#14B8A6"},
        {"name": "Remaining", "value": max(0.0, WORK_MONTH_HOURS - month_hours), "total": WORK_MONTH_HOURS, "color": "#94A3B8"},
        {"name": "Overtime", "value": overtime, "total": 10.0, "color": "#F59E0B"},
    ]


def build_payload(person: str | None = None, ref_date_raw: str | None = None) -> dict[str, Any]:
    events = load_log()
    names = sorted({row["name"] for row in events})
    today = date.today()
    latest_event_date = max((row["date"] for row in events), default=today)
    max_date = max(latest_event_date, today)
    selected = person if person in names else (names[0] if names else "")
    ref_date = parse_date(ref_date_raw, today)

    person_events = [row for row in events if row["name"] == selected]
    person_daily = daily_records(person_events)
    today_events = [row for row in person_events if row["date"] == ref_date]
    today_record = next((row for row in person_daily if row["date"] == ref_date), None)

    today_hours = today_record["production_hours"] if today_record else 0.0
    today_break = today_record["break_hours"] if today_record else 0.0
    today_overtime = today_record["overtime_hours"] if today_record else 0.0
    week_start = ref_date - timedelta(days=ref_date.weekday())
    month_start = date(ref_date.year, ref_date.month, 1)
    week_hours = sum(row["production_hours"] for row in person_daily if week_start <= row["date"] <= ref_date)
    month_hours = sum(row["production_hours"] for row in person_daily if month_start <= row["date"] <= ref_date)
    overtime_total = sum(row["overtime_hours"] for row in person_daily)

    activities = []
    today_events = sorted(today_events, key=lambda row: row["time"])
    for index, event in enumerate(today_events):
        if index == 0:
            kind = "Punch in"
            tone = "in"
        elif index == len(today_events) - 1:
            kind = "Punch out"
            tone = "out"
        else:
            kind = "Sighting"
            tone = "sight"
        activities.append({"kind": kind, "time": fmt_time(event["time"]), "tone": tone})

    table = []
    for index, row in enumerate(person_daily[:15], 1):
        row_date = row["date"]
        table.append(
            {
                "index": f"{index:02d}",
                "date": row_date.strftime("%d %b"),
                "day": row_date.strftime("%A"),
                "punch_in": fmt_time(row["punch_in_dt"]),
                "punch_out": fmt_time(row["punch_out_dt"]),
                "production": round(row["production_hours"], 2),
                "break": round(row["break_hours"], 2),
                "overtime": round(row["overtime_hours"], 2),
            }
        )

    chart = []
    for row in sorted(person_daily, key=lambda item: item["date"])[-14:]:
        chart.append(
            {
                "day": row["date"].strftime("%d"),
                "production": round(row["production_hours"], 2),
                "overtime": round(row["overtime_hours"], 2),
            }
        )

    avg_session = sum(row["session_hours"] for row in person_daily) / len(person_daily) if person_daily else 0.0
    avg_pin_seconds = (
        sum(row["punch_in_dt"].hour * 3600 + row["punch_in_dt"].minute * 60 for row in person_daily) / len(person_daily)
        if person_daily
        else None
    )
    avg_pin = "--:--"
    if avg_pin_seconds is not None:
        hours = int(avg_pin_seconds // 3600)
        minutes = int((avg_pin_seconds % 3600) // 60)
        avg_pin = datetime(2000, 1, 1, hours, minutes).strftime("%I:%M %p").lstrip("0")

    first_in = today_events[0]["time"] if today_events else None
    return {
        "names": names,
        "selected": selected,
        "referenceDate": ref_date.isoformat(),
        "maxDate": max_date.isoformat(),
        "updatedAt": datetime.now().strftime("%I:%M:%S %p").lstrip("0"),
        "summary": {
            "todayHours": round(today_hours, 2),
            "todayBreak": round(today_break, 2),
            "todayOvertime": round(today_overtime, 2),
            "firstIn": f"{fmt_day(first_in)} - {fmt_time(first_in)}" if first_in else "No punch-in yet today",
            "eventCount": len(today_events),
            "avgPunchIn": avg_pin,
            "avgSession": round(avg_session, 2),
            "daysLogged": len(person_daily),
            "overtimeTotal": round(overtime_total, 2),
        },
        "metrics": [
            {
                **row,
                "value": round(row["value"], 2),
                "total": round(row["total"], 2),
                "percent": round(0 if row["total"] <= 0 else min(100, row["value"] / row["total"] * 100)),
            }
            for row in metric_rows(today_hours, week_hours, month_hours, overtime_total)
        ],
        "activities": activities,
        "table": table,
        "chart": chart,
    }


@app.get("/api/attendance")
def attendance_api():
    return jsonify(build_payload(request.args.get("person"), request.args.get("date")))


@app.get("/")
def index() -> str:
    payload = build_payload()
    return render_template_string(PAGE, initial=payload)


PAGE = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Attendance Dashboard</title>
<style>
:root {
  --bg: #F4F5F7; --card: #FFFFFF; --muted: #FAFAFB; --line: #E5E7EB;
  --ink: #0B1220; --ink-2: #1F2937; --ink-3: #4B5563; --ink-4: #6B7280;
  --accent: #4F46E5; --week: #0EA5E9; --month: #14B8A6; --over: #F59E0B;
  --success: #15803D; --danger: #B91C1C;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink); font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
.shell { display: grid; grid-template-columns: 300px minmax(0, 1fr); min-height: 100vh; }
.side { background: linear-gradient(180deg, #F8FAFC 0%, #FFFFFF 48%, #F3F7FB 100%); border-right: 1px solid #D9E1EC; box-shadow: 10px 0 30px rgba(15,23,42,.06); padding: 18px 20px; }
.brand { display: flex; align-items: center; gap: 12px; padding: 14px; border: 1px solid #DDE6F2; border-radius: 12px; background: linear-gradient(135deg, #FFFFFF 0%, #F2F6FF 100%); box-shadow: 0 12px 28px rgba(15,23,42,.07); margin-bottom: 22px; }
.mark { width: 38px; height: 38px; display: grid; place-items: center; border-radius: 10px; background: linear-gradient(135deg, #0B1220, #22304A); color: #fff; font-weight: 800; box-shadow: 0 8px 18px rgba(11,18,32,.22); }
.brand b { display: block; font-size: 14px; }
.brand span { display: block; margin-top: 2px; font-size: 11px; color: var(--ink-4); font-weight: 600; }
.label { margin: 0 0 9px; color: #64748B; font-size: 10px; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; }
.field { margin-bottom: 16px; }
.field label { display: block; margin-bottom: 7px; color: #475569; font-size: 11px; font-weight: 800; letter-spacing: .05em; text-transform: uppercase; }
select, input[type="date"] { width: 100%; min-height: 42px; border: 1px solid #D7E0EB; border-radius: 10px; background: #fff; color: var(--ink); padding: 0 12px; font: inherit; box-shadow: 0 1px 0 rgba(15,23,42,.04); }
select:focus, input:focus { outline: 0; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(79,70,229,.12); }
.refresh { width: 100%; margin-top: 8px; border: 1px solid #020617; border-radius: 10px; padding: 11px 14px; background: linear-gradient(135deg, #0B1220, #1E293B); color: #fff; font-weight: 800; cursor: pointer; box-shadow: 0 10px 22px rgba(15,23,42,.18); }
.refresh:hover { transform: translateY(-1px); background: linear-gradient(135deg, #1E293B, #334155); }
.side-line { border: 0; border-top: 1px solid #DDE5EF; margin: 22px 0; }
.live { display: flex; align-items: center; gap: 8px; padding: 11px 12px; background: linear-gradient(135deg, #ECFDF5, #D7FBE4); border: 1px solid #B9EAC9; border-radius: 10px; box-shadow: 0 8px 18px rgba(21,128,61,.08); color: #047857; font-size: 12px; font-weight: 800; }
.pulse { width: 7px; height: 7px; border-radius: 999px; background: var(--success); box-shadow: 0 0 0 3px rgba(21,128,61,.2); animation: pulse 2s infinite; }
@keyframes pulse { 50% { box-shadow: 0 0 0 7px rgba(21,128,61,.04); } }
.main { padding: 26px 28px 38px; overflow: hidden; }
.top { display: flex; justify-content: space-between; gap: 20px; align-items: start; margin-bottom: 18px; }
h1 { margin: 0 0 4px; font-size: 26px; letter-spacing: 0; }
.sub, .meta { color: var(--ink-4); font-size: 13px; }
.grid { display: grid; grid-template-columns: 1.05fr 1.1fr .95fr; gap: 18px; align-items: start; }
.bottom { display: grid; grid-template-columns: 1.4fr 1fr; gap: 18px; margin-top: 18px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; box-shadow: 0 1px 0 rgba(16,24,40,.04); overflow: hidden; }
.head { display: flex; align-items: center; justify-content: space-between; padding: 16px 22px 12px; border-bottom: 1px solid #EEF0F3; }
.head h2 { margin: 0; font-size: 14px; }
.body { padding: 22px; }
.stamp { padding: 13px 15px; border: 1px solid var(--line); border-radius: 10px; background: var(--muted); }
.stamp small, .mini small, .tile small { display: block; color: var(--ink-4); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; font-weight: 700; }
.stamp b { display: block; margin-top: 3px; font-size: 14px; }
.ring-wrap { display: grid; place-items: center; padding: 16px 0 10px; }
.ring { --pct: 0%; width: 190px; height: 190px; border-radius: 999px; display: grid; place-items: center; background: conic-gradient(var(--accent) var(--pct), #ECEEF2 0); position: relative; }
.ring:after { content: ""; position: absolute; inset: 28px; background: var(--bg); border-radius: inherit; }
.ring-text { position: relative; z-index: 1; text-align: center; }
.ring-text b { display: block; font-size: 25px; }
.ring-text span { color: var(--ink-4); font-size: 12px; }
.mini-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; padding: 0 22px 18px; }
.mini { border: 1px solid var(--line); border-radius: 10px; padding: 13px 15px; }
.mini b, .tile b { display: block; margin-top: 7px; font-size: 18px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
.stat { margin-bottom: 17px; }
.stat-line { display: flex; align-items: baseline; justify-content: space-between; font-size: 13px; font-weight: 800; }
.stat-name { display: flex; align-items: center; gap: 8px; }
.sw { width: 8px; height: 8px; border-radius: 2px; }
.nums { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
.nums em { color: var(--ink-4); font-style: normal; font-weight: 500; }
.bar { height: 8px; margin-top: 8px; border-radius: 999px; background: #ECEEF2; overflow: hidden; }
.fill { height: 100%; border-radius: 999px; }
.pct { text-align: right; margin-top: 4px; color: #9AA1AB; font-size: 11px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
.timeline { position: relative; padding-left: 4px; }
.timeline:before { content: ""; position: absolute; left: 8px; top: 6px; bottom: 6px; width: 2px; background: #EEF0F3; }
.tl { position: relative; padding: 0 0 14px 28px; }
.tl:last-child { padding-bottom: 0; }
.dot { position: absolute; left: 1px; top: 3px; width: 15px; height: 15px; border-radius: 999px; background: #fff; border: 2.5px solid var(--week); }
.dot.in { border-color: var(--success); }
.dot.out { border-color: var(--danger); }
.tl b { display: block; font-size: 13px; }
.tl span { color: var(--ink-4); font-size: 12px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px; background: var(--line); }
.tile { background: #fff; padding: 13px 15px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th { text-align: left; padding: 11px 14px; color: var(--ink-4); background: var(--muted); border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); font-size: 11px; letter-spacing: .06em; text-transform: uppercase; }
td { padding: 13px 14px; border-bottom: 1px solid #EEF0F3; }
.mono { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }
.day-sub { color: var(--ink-4); font-size: 11px; }
.chart { height: 270px; padding: 18px 18px 22px; display: flex; align-items: stretch; gap: 12px; border-top: 1px solid #EEF0F3; }
.barcol { flex: 1; display: grid; grid-template-rows: minmax(0, 1fr) 18px; min-width: 18px; height: 100%; text-align: center; color: var(--ink-4); font-size: 11px; }
.barstack { align-self: stretch; display: flex; flex-direction: column-reverse; justify-content: flex-start; width: 100%; height: 100%; border-radius: 5px 5px 0 0; overflow: hidden; background: repeating-linear-gradient(to top, #EEF0F3 0, #EEF0F3 1px, transparent 1px, transparent 25%); border: 1px solid #EEF0F3; border-bottom: 0; }
.prod, .ot { flex: 0 0 auto; min-height: 0; }
.prod { background: var(--accent); }
.ot { background: var(--over); }
.empty { color: var(--ink-4); font-size: 13px; padding: 8px 0; }
@media (max-width: 980px) {
  .shell { grid-template-columns: 1fr; }
  .side { position: static; }
  .grid, .bottom { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .main { padding: 18px 14px; }
  .tiles { grid-template-columns: repeat(2, 1fr); }
  table { min-width: 760px; }
  .table-wrap { overflow-x: auto; }
}
</style>
</head>
<body>
<div class="shell">
  <aside class="side">
    <div class="brand"><div class="mark">A</div><div><b>Attune</b><span>Workforce HQ</span></div></div>
    <p class="label">Filters</p>
    <div class="field"><label for="person">Person</label><select id="person"></select></div>
    <div class="field"><label for="refDate">Reference date</label><input id="refDate" type="date"></div>
    <button class="refresh" id="refresh">Refresh data</button>
    <hr class="side-line">
    <div class="live"><span class="pulse"></span><span>Live face recognition active</span></div>
  </aside>
  <main class="main">
    <div class="top">
      <div><h1>Attendance</h1><div class="sub">Live recognition for <b id="selectedName"></b></div></div>
      <div class="meta">Updated <span id="updatedAt"></span></div>
    </div>
    <section class="grid">
      <div>
        <div class="card">
          <div class="head"><h2>Timesheet</h2></div>
          <div class="body"><div class="stamp"><small>Punch in</small><b id="firstIn"></b></div></div>
        </div>
        <div class="ring-wrap"><div class="ring" id="ring"><div class="ring-text"><b id="todayHours">0.00</b><span>/ 8 hrs<br>Production today</span></div></div></div>
        <div class="card">
          <div class="mini-grid">
            <div class="mini"><small>Break</small><b><span id="todayBreak">0.00</span> hrs</b></div>
            <div class="mini"><small>Overtime</small><b><span id="todayOvertime">0.00</span> hrs</b></div>
          </div>
        </div>
      </div>
      <div class="card">
        <div class="head"><h2>Statistics</h2></div>
        <div class="body" id="metrics"></div>
      </div>
      <div class="card">
        <div class="head"><h2>Today's activity</h2><span class="meta" id="eventCount"></span></div>
        <div class="body" id="activity"></div>
      </div>
    </section>
    <section class="bottom">
      <div class="card">
        <div class="head"><h2>Attendance log</h2><span class="meta" id="logCount"></span></div>
        <div class="tiles">
          <div class="tile"><small>Avg. punch in</small><b id="avgPunchIn"></b></div>
          <div class="tile"><small>Avg. session</small><b><span id="avgSession"></span> hrs</b></div>
          <div class="tile"><small>Days logged</small><b id="daysLogged"></b></div>
          <div class="tile"><small>Overtime banked</small><b><span id="overtimeTotal"></span> hrs</b></div>
        </div>
        <div class="table-wrap"><table><thead><tr><th>#</th><th>Date</th><th>Punch in</th><th>Punch out</th><th>Production</th><th>Break</th><th>Overtime</th></tr></thead><tbody id="rows"></tbody></table></div>
      </div>
      <div class="card">
        <div class="head"><h2>Daily records</h2><span class="meta"><span style="color:#4F46E5">■</span> Production&nbsp;&nbsp;<span style="color:#F59E0B">■</span> Overtime</span></div>
        <div class="chart" id="chart"></div>
      </div>
    </section>
  </main>
</div>
<script>
const initial = {{ initial|tojson }};
const $ = (id) => document.getElementById(id);

function num(value) {
  return Number(value || 0).toFixed(2);
}

function setOptions(names, selected) {
  const current = $("person").value || selected;
  $("person").innerHTML = names.map((name) => `<option value="${name}">${name}</option>`).join("");
  $("person").value = names.includes(current) ? current : selected;
}

function render(data) {
  setOptions(data.names, data.selected);
  $("refDate").value = data.referenceDate;
  $("refDate").max = data.maxDate;
  $("selectedName").textContent = data.selected || "nobody";
  $("updatedAt").textContent = data.updatedAt;
  $("firstIn").textContent = data.summary.firstIn;
  $("todayHours").textContent = num(data.summary.todayHours);
  $("todayBreak").textContent = num(data.summary.todayBreak);
  $("todayOvertime").textContent = num(data.summary.todayOvertime);
  $("ring").style.setProperty("--pct", `${Math.min(100, data.summary.todayHours / 8 * 100)}%`);
  $("eventCount").textContent = `${data.summary.eventCount} events`;
  $("avgPunchIn").textContent = data.summary.avgPunchIn;
  $("avgSession").textContent = num(data.summary.avgSession);
  $("daysLogged").textContent = data.summary.daysLogged;
  $("overtimeTotal").textContent = num(data.summary.overtimeTotal);
  $("logCount").textContent = `Showing ${data.table.length} of ${data.summary.daysLogged} days`;

  $("metrics").innerHTML = data.metrics.map((m) => `
    <div class="stat">
      <div class="stat-line">
        <span class="stat-name"><span class="sw" style="background:${m.color}"></span>${m.name}</span>
        <span class="nums">${num(m.value)}<em> / ${Number(m.total).toFixed(0)} hrs</em></span>
      </div>
      <div class="bar"><div class="fill" style="width:${m.percent}%;background:${m.color}"></div></div>
      <div class="pct">${m.percent}%</div>
    </div>
  `).join("");

  $("activity").innerHTML = data.activities.length ? `<div class="timeline">${data.activities.map((a) => `
    <div class="tl"><span class="dot ${a.tone}"></span><b>${a.kind}</b><span>${a.time}</span></div>
  `).join("")}</div>` : `<div class="empty">No activity today.</div>`;

  $("rows").innerHTML = data.table.length ? data.table.map((r) => `
    <tr>
      <td class="mono">${r.index}</td>
      <td><b>${r.date}</b><div class="day-sub">${r.day}</div></td>
      <td class="mono">${r.punch_in}</td>
      <td class="mono">${r.punch_out}</td>
      <td class="mono">${num(r.production)} hrs</td>
      <td class="mono">${num(r.break)} hrs</td>
      <td class="mono">${r.overtime > 0 ? "+" + num(r.overtime) + " hrs" : "-"}</td>
    </tr>
  `).join("") : `<tr><td colspan="7" class="empty">No attendance rows.</td></tr>`;

  const maxHours = Math.max(8, ...data.chart.map((d) => d.production + d.overtime));
  const barHeight = (value) => value > 0 ? Math.max(2, value / maxHours * 100) : 0;
  $("chart").innerHTML = data.chart.length ? data.chart.map((d) => {
    const prodHeight = barHeight(d.production);
    const otHeight = barHeight(d.overtime);
    const title = `Day ${d.day}: ${num(d.production)} production hrs, ${num(d.overtime)} overtime hrs`;
    return `<div class="barcol" title="${title}"><div class="barstack"><div class="prod" style="height:${prodHeight}%"></div><div class="ot" style="height:${otHeight}%"></div></div><span>${d.day}</span></div>`;
  }).join("") : `<div class="empty">No chart data.</div>`;
}

async function loadData() {
  const params = new URLSearchParams({ person: $("person").value || initial.selected || "", date: $("refDate").value || initial.referenceDate });
  const response = await fetch(`/api/attendance?${params.toString()}`, { cache: "no-store" });
  render(await response.json());
}

$("person").addEventListener("change", loadData);
$("refDate").addEventListener("change", loadData);
$("refresh").addEventListener("click", loadData);
render(initial);
setInterval(loadData, 10000);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3001, debug=False)
