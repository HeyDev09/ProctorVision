// ProctorVision front end: captures the webcam in the browser, sends frames to the
// FastAPI backend with fetch(), and shows the reviewer dashboard.

const API = "/api";
const FRAME_INTERVAL_MS = 500;            // ~2 frames per second
const LABELS = { phone: "Mobile phone", multiple_persons: "Multiple persons", absent: "Candidate absent" };

const $ = (id) => document.getElementById(id);

function esc(value) {
  const div = document.createElement("div");
  div.textContent = value ?? "";
  return div.innerHTML;
}

async function api(path, options = {}) {
  const res = await fetch(API + path, options);
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : res.statusText);
  return data;
}

function fmtTime(sec) {
  const s = Math.round(sec);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function scoreColor(score) {
  if (score >= 80) return "var(--green)";
  if (score >= 50) return "var(--amber)";
  return "var(--red)";
}

// ---------------- tabs ----------------

document.querySelectorAll(".tab").forEach((tab) =>
  tab.addEventListener("click", () => showView(tab.dataset.view))
);

function showView(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === name));
  $("candidate").classList.toggle("hidden", name !== "candidate");
  $("reviewer").classList.toggle("hidden", name !== "reviewer");
  if (name === "reviewer") loadSessions();
}

// ---------------- candidate: live session ----------------

let stream = null;
let sessionId = null;
let running = false;
const captureCanvas = document.createElement("canvas");

$("start-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.submitter;
  btn.disabled = true;
  $("setup-msg").textContent = "";
  try {
    // Ask the browser for the webcam (works on http://127.0.0.1 because it's a secure context).
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  } catch (err) {
    $("setup-msg").textContent = "Could not open the webcam: " + err.message;
    btn.disabled = false;
    return;
  }
  try {
    const session = await api("/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ candidate_name: $("candidate-name").value }),
    });
    sessionId = session.id;
  } catch (err) {
    stopCamera();
    $("setup-msg").textContent = "Could not start session: " + err.message;
    btn.disabled = false;
    return;
  }

  $("video").srcObject = stream;
  $("setup").classList.add("hidden");
  $("live").classList.remove("hidden");
  $("session-info").textContent = `Session ${sessionId} · ${$("candidate-name").value}`;
  $("live-events").innerHTML = '<li class="muted">None so far</li>';
  btn.disabled = false;
  running = true;
  await new Promise((r) => ($("video").onloadedmetadata = r));
  captureLoop();
});

// Send one frame, wait for the answer, then schedule the next one.
// (Waiting first means frames never pile up if the server is slow.)
async function captureLoop() {
  const video = $("video");
  while (running) {
    const started = performance.now();
    captureCanvas.width = video.videoWidth;
    captureCanvas.height = video.videoHeight;
    captureCanvas.getContext("2d").drawImage(video, 0, 0);
    const blob = await new Promise((r) => captureCanvas.toBlob(r, "image/jpeg", 0.7));

    const form = new FormData();
    form.append("frame", blob, "frame.jpg");
    try {
      const status = await api(`/sessions/${sessionId}/frames`, { method: "POST", body: form });
      if (!running) break;
      showStatus(status, performance.now() - started);
    } catch (err) {
      console.error(err);
    }
    const wait = FRAME_INTERVAL_MS - (performance.now() - started);
    if (wait > 0) await new Promise((r) => setTimeout(r, wait));
  }
}

let frameCount = 0;

function showStatus(s, latencyMs) {
  frameCount += 1;
  $("live-persons").textContent = s.persons;
  $("live-phones").textContent = s.phones;
  $("live-frames").textContent = frameCount;
  $("live-latency").textContent = `${Math.round(latencyMs)} ms`;
  $("live-score").textContent = s.integrity_score;
  $("live-score").style.color = scoreColor(s.integrity_score);

  const banner = $("banner");
  if (s.active_violations.length) {
    banner.textContent = "⚠ " + s.active_violations.map((v) => LABELS[v]).join(" · ");
    banner.className = "banner bad";
  } else {
    banner.textContent = "OK";
    banner.className = "banner ok";
  }

  for (const ev of s.new_events) {
    const list = $("live-events");
    if (list.querySelector(".muted")) list.innerHTML = "";
    list.insertAdjacentHTML("afterbegin",
      `<li><span class="pill ${ev.type}">${esc(LABELS[ev.type])}</span> at ${fmtTime(ev.start)}</li>`);
  }
  drawBoxes(s.detections);
}

function drawBoxes(detections) {
  const video = $("video");
  const canvas = $("overlay");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 3;
  ctx.font = "bold 15px Segoe UI, sans-serif";
  for (const d of detections) {
    const [x1, y1, x2, y2] = d.box;
    const color = d.label === "phone" ? "#e53935" : "#22c55e";
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillText(`${d.label} ${(d.confidence * 100).toFixed(0)}%`, x1 + 4, Math.max(16, y1 - 6));
  }
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
}

$("end-btn").addEventListener("click", async () => {
  running = false;
  stopCamera();
  const id = sessionId;
  try {
    await api(`/sessions/${id}/end`, { method: "POST" });
  } catch (err) {
    console.error(err);
  }
  sessionId = null;
  frameCount = 0;
  $("live").classList.add("hidden");
  $("setup").classList.remove("hidden");
  showView("reviewer");
  showReport(id);
});

// ---------------- reviewer ----------------

async function loadSessions() {
  const list = await api("/sessions");
  const body = $("sessions-body");
  if (list.length === 0) {
    body.innerHTML = '<tr><td colspan="7" class="muted">No sessions yet</td></tr>';
    return;
  }
  body.innerHTML = list
    .map(
      (s) => `<tr>
        <td><b>${esc(s.candidate_name)}</b></td>
        <td>${new Date(s.started_at).toLocaleString()}</td>
        <td>${fmtTime(s.duration)}</td>
        <td><span class="pill ${esc(s.status)}">${esc(s.status)}</span></td>
        <td>${s.violations}</td>
        <td class="score" style="color:${scoreColor(s.integrity_score)}">${s.integrity_score}</td>
        <td><button class="link" data-id="${esc(s.id)}">View report</button></td>
      </tr>`
    )
    .join("");
  body.querySelectorAll("button[data-id]").forEach((b) => b.addEventListener("click", () => showReport(b.dataset.id)));
}

$("refresh-sessions").addEventListener("click", loadSessions);

async function showReport(id) {
  const r = await api(`/sessions/${id}`);
  const total = Math.max(r.duration, 1);
  const bars = r.events
    .map((e) => {
      const left = (e.start / total) * 100;
      const width = Math.max(((e.end ?? r.duration) - e.start) / total * 100, 0.5);
      return `<span class="${e.type}" style="left:${left}%;width:${width}%" title="${esc(e.label)} ${fmtTime(e.start)}"></span>`;
    })
    .join("");

  const rows = r.events.length
    ? r.events
        .map(
          (e) => `<tr>
        <td><span class="pill ${e.type}">${esc(LABELS[e.type])}</span></td>
        <td>${fmtTime(e.start)}</td>
        <td>${e.end == null ? "ongoing" : fmtTime(e.end)}</td>
        <td>${e.duration.toFixed(1)} s</td>
        <td>${e.snapshot ? `<a href="${API}/sessions/${r.id}/events/${e.id}/snapshot" target="_blank">
              <img class="thumb" src="${API}/sessions/${r.id}/events/${e.id}/snapshot" alt="evidence"></a>` : "—"}</td>
      </tr>`
        )
        .join("")
    : '<tr><td colspan="5" class="muted">No violations — clean session.</td></tr>';

  const sum = r.violation_summary;
  $("report").innerHTML = `
    <div class="report-head">
      <div>
        <h2>${esc(r.candidate_name)}</h2>
        <p class="muted">Session ${esc(r.id)} · ${new Date(r.started_at).toLocaleString()} · ${fmtTime(r.duration)} · ${r.frames_analyzed} frames analysed</p>
      </div>
      <div style="text-align:right">
        <div class="muted">Integrity score</div>
        <div class="big-score" style="color:${scoreColor(r.integrity_score)}">${r.integrity_score}</div>
      </div>
    </div>
    <div class="summary">
      <div><span class="muted">Mobile phone</span><b>${sum.phone.count}×</b><span class="muted">${sum.phone.total_seconds} s</span></div>
      <div><span class="muted">Multiple persons</span><b>${sum.multiple_persons.count}×</b><span class="muted">${sum.multiple_persons.total_seconds} s</span></div>
      <div><span class="muted">Candidate absent</span><b>${sum.absent.count}×</b><span class="muted">${sum.absent.total_seconds} s</span></div>
    </div>
    <h3>Timeline</h3>
    <div class="timeline">${bars}</div>
    <div class="axis"><span>0:00</span><span>${fmtTime(r.duration)}</span></div>
    <div class="legend">
      <span><i style="background:var(--red)"></i>Phone</span>
      <span><i style="background:var(--amber)"></i>Multiple persons</span>
      <span><i style="background:#7d88a6"></i>Absent</span>
    </div>
    <h3>Violations</h3>
    <div class="table-wrap"><table>
      <thead><tr><th>Type</th><th>Start</th><th>End</th><th>Duration</th><th>Evidence</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
    <div class="row"><button class="btn danger small" id="delete-session">Delete session</button></div>`;
  $("report").classList.remove("hidden");
  $("delete-session").addEventListener("click", async () => {
    if (!confirm("Delete this session and its snapshots?")) return;
    await api(`/sessions/${r.id}`, { method: "DELETE" });
    $("report").classList.add("hidden");
    loadSessions();
  });
  loadSessions();
}
