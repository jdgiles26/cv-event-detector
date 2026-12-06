/* Operator console.
 *
 * Plain ES modules, no build step and no third-party code: the console has to
 * load on an air-gapped VM. Live updates arrive over Server-Sent Events, which
 * replaced the previous five-second polling loop; polling remains only as a
 * fallback for when the SSE connection cannot be established.
 */

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const state = {
  streams: [],
  events: [],
  total: 0,
  offset: 0,
  limit: 24,
  pipelines: [],
  filters: {},
  feed: null,
  pollTimer: null,
  apiKey: null,
};

/* ----------------------------------------------------------------- helpers */

function escapeHtml(value) {
  return String(value ?? "").replace(
    /[&<>"']/g,
    (char) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char],
  );
}

function headers(extra = {}) {
  const result = { ...extra };
  if (state.apiKey) result["X-API-Key"] = state.apiKey;
  return result;
}

// EventSource, <img>, <video>, a download link and window.open() all issue
// their own requests and none of them can carry a header, so on a secured
// server the key has to travel in the query string instead. The server accepts
// it there for GET routes only, and only while CVED_API_KEY_ALLOW_QUERY is on
// (see cved/api/state.py) -- an operator who would rather keep keys out of
// browser history and access logs turns that off, at the cost of the live
// preview and inline playback in this console.
function mediaUrl(path) {
  if (!path || !state.apiKey) return path;
  return `${path}${path.includes("?") ? "&" : "?"}api_key=${encodeURIComponent(state.apiKey)}`;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: headers(
      options.body ? { "Content-Type": "application/json", ...options.headers } : options.headers,
    ),
  });

  if (response.status === 401) {
    const key = window.prompt("This server requires an API key:");
    if (key) {
      state.apiKey = key;
      try {
        window.localStorage.setItem("cved.apiKey", key);
      } catch {
        /* private browsing */
      }
      // The feed and every <img> already on the page were opened without a
      // key; they need the new one, and only a reconnect can give it to them.
      if (state.feed) connectFeed();
      return api(path, options);
    }
  }

  const text = await response.text();
  let body = null;
  if (text) {
    try {
      body = JSON.parse(text);
    } catch {
      body = { detail: text };
    }
  }

  if (!response.ok) {
    const detail = body?.detail ?? body?.message ?? `HTTP ${response.status}`;
    const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    error.status = response.status;
    throw error;
  }
  return body;
}

function toast(message, kind = "") {
  const node = document.createElement("div");
  node.className = `toast ${kind ? `is-${kind}` : ""}`;
  node.textContent = message;
  $("#toasts").append(node);
  window.setTimeout(() => node.remove(), 6000);
}

function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** index).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

function formatDuration(seconds) {
  const total = Math.max(0, Math.round(Number(seconds) || 0));
  if (total < 60) return `${total}s`;
  const minutes = Math.floor(total / 60);
  if (minutes < 60) return `${minutes}m ${String(total % 60).padStart(2, "0")}s`;
  return `${Math.floor(minutes / 60)}h ${String(minutes % 60).padStart(2, "0")}m`;
}

function formatTime(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? String(iso) : date.toLocaleString();
}

function clockTime(date = new Date()) {
  return date.toLocaleTimeString([], { hour12: false });
}

/* -------------------------------------------------------------- status bar */

function setPill(id, text, kind) {
  const pill = $(id);
  if (!pill) return;
  const label = pill.querySelector("[data-label]");
  if (label) label.textContent = text;
  else pill.textContent = text;
  pill.className = `pill ${kind ? `pill-${kind}` : "pill-muted"}`;
}

async function refreshHealth() {
  try {
    const health = await api("/health");
    const detector = health.detector || {};
    setPill(
      "#pill-detector",
      detector.loaded ? `${detector.name || "detector"} · ${(detector.providers || [])[0] || "cpu"}` : "detector failed",
      detector.loaded ? "ok" : "bad",
    );

    const review = health.review || {};
    if (!review.enabled) setPill("#pill-review", "review off", "");
    else {
      const breaker = review.breaker?.state || "closed";
      setPill(
        "#pill-review",
        `review ${breaker === "closed" ? "ready" : breaker}`,
        breaker === "closed" ? "ok" : "warn",
      );
    }

    const streams = health.streams || {};
    setPill(
      "#pill-streams",
      `${streams.active || 0} active · ${streams.total || 0} total`,
      streams.active ? "ok" : "",
    );
    $("#tab-count-events").textContent = health.events?.events ?? 0;
  } catch (error) {
    setPill("#pill-detector", "unreachable", "bad");
  }
}

/* ----------------------------------------------------------------- streams */

function renderStreams() {
  const host = $("#stream-list");
  if (!state.streams.length) {
    host.innerHTML = '<p class="empty">No streams yet.</p>';
    return;
  }

  host.innerHTML = state.streams
    .map((stream) => {
      const running = stream.processing_state === "running" || stream.processing_state === "starting";
      const kind =
        stream.processing_state === "error"
          ? "bad"
          : running
            ? "ok"
            : stream.processing_state === "completed"
              ? ""
              : "warn";
      const preview = running
        ? `<img class="stream-preview" alt="Live preview of ${escapeHtml(stream.stream_name)}"
             src="${escapeHtml(
               mediaUrl(`/api/streams/${encodeURIComponent(stream.stream_id)}/preview.mjpg`),
             )}" />`
        : `<img class="stream-preview" alt="Last frame from ${escapeHtml(stream.stream_name)}"
             src="${escapeHtml(
               mediaUrl(`/api/streams/${encodeURIComponent(stream.stream_id)}/snapshot.jpg`),
             )}"
             onerror="this.style.visibility='hidden'" />`;

      const classes = (stream.trigger_classes || []).map((name) => `<span class="chip">${escapeHtml(name)}</span>`).join("");
      const unresolved = (stream.unresolved_prompt_terms || []).length
        ? `<p class="hint">Not in the detector's vocabulary: ${escapeHtml(
            stream.unresolved_prompt_terms.join(", "),
          )}</p>`
        : "";

      return `
        <article class="stream" data-stream="${escapeHtml(stream.stream_id)}">
          <div>${preview}</div>
          <div>
            <div class="stream-head">
              <span class="stream-name">${escapeHtml(stream.stream_name)}</span>
              <span class="pill pill-${kind}">${escapeHtml(stream.processing_state)}</span>
            </div>
            <div class="stream-url">${escapeHtml(stream.stream_url)}</div>
            <div class="stream-stats">
              <div class="stat"><span class="stat-value">${stream.frames_processed ?? 0}</span><span class="stat-label">frames</span></div>
              <div class="stat"><span class="stat-value">${(stream.observed_fps ?? 0).toFixed(1)}</span><span class="stat-label">fps</span></div>
              <div class="stat"><span class="stat-value">${stream.last_detection_count ?? 0}</span><span class="stat-label">objects now</span></div>
              <div class="stat"><span class="stat-value">${stream.events_written ?? 0}</span><span class="stat-label">events</span></div>
              <div class="stat"><span class="stat-value">${formatBytes(stream.buffered_bytes)}</span><span class="stat-label">buffered</span></div>
              <div class="stat"><span class="stat-value">${escapeHtml(stream.engine_state ?? "idle")}</span><span class="stat-label">engine</span></div>
            </div>
            <div class="event-meta">${classes}</div>
            ${unresolved}
            ${stream.error ? `<p class="hint" style="color:var(--danger)">${escapeHtml(stream.error)}</p>` : ""}
            <div class="stream-actions" style="margin-top:10px">
              <button type="button" class="btn btn-ghost btn-sm" data-action="snapshot">Snapshot</button>
              <button type="button" class="btn btn-danger btn-sm" data-action="stop">Stop</button>
            </div>
          </div>
        </article>`;
    })
    .join("");
}

async function refreshStreams() {
  try {
    const body = await api("/api/streams");
    state.streams = body.streams || [];
    renderStreams();
    const picker = $("#q-stream");
    const current = picker.value;
    picker.innerHTML =
      '<option value="">All</option>' +
      state.streams
        .map(
          (stream) =>
            `<option value="${escapeHtml(stream.stream_id)}">${escapeHtml(stream.stream_name)}</option>`,
        )
        .join("");
    picker.value = current;
  } catch (error) {
    toast(`Could not list streams: ${error.message}`, "error");
  }
}

async function refreshPipelines() {
  try {
    const body = await api("/api/pipelines");
    state.pipelines = body.pipelines || [];
    $("#f-pipeline").innerHTML = state.pipelines
      .map(
        (pipeline) =>
          `<option value="${escapeHtml(pipeline.id)}">${escapeHtml(pipeline.name)}</option>`,
      )
      .join("");
  } catch (error) {
    toast(`Could not list pipelines: ${error.message}`, "error");
  }
}

function parseRois(raw) {
  const text = (raw || "").trim();
  if (!text) return null;
  if (text.startsWith("[")) {
    try {
      return JSON.parse(text);
    } catch {
      throw new Error("Region of interest is not valid JSON");
    }
  }
  const numbers = text
    .split(/[,\s]+/)
    .filter(Boolean)
    .map(Number);
  if (numbers.some(Number.isNaN) || numbers.length < 4 || numbers.length % 2 !== 0) {
    throw new Error("Region of interest needs an even list of at least 4 numbers");
  }
  return [numbers];
}

async function submitStream(event) {
  event.preventDefault();
  const message = $("#form-message");
  const button = $("#btn-submit");
  message.textContent = "";
  message.className = "form-message";

  let rois;
  try {
    rois = parseRois($("#f-rois").value);
  } catch (error) {
    message.textContent = error.message;
    message.classList.add("is-error");
    return;
  }

  const threshold = $("#f-threshold").value;
  const payload = {
    stream_url: $("#f-url").value.trim(),
    pipeline_id: $("#f-pipeline").value,
    stream_name: $("#f-name").value.trim() || null,
    loop_source: $("#f-loop").checked,
    cv_params: {
      gdinoprompt: $("#f-prompt").value.trim() || null,
      gdinothreshold: threshold ? Number(threshold) : null,
      gdino_rois: rois,
      overlay: $("#f-overlay").checked,
    },
  };

  button.disabled = true;
  try {
    const body = await api("/api/addstream", { method: "POST", body: JSON.stringify(payload) });
    message.textContent = `Started ${body.stream_id.slice(0, 8)}…`;
    message.classList.add("is-ok");
    $("#f-url").value = "";
    await refreshStreams();
  } catch (error) {
    message.textContent = error.message;
    message.classList.add("is-error");
  } finally {
    button.disabled = false;
  }
}

async function stopStream(streamId) {
  try {
    const body = await api("/api/stream", {
      method: "DELETE",
      body: JSON.stringify({ stream_id: streamId }),
    });
    toast(body.message || "Stream stopped", body.status === "success" ? "ok" : "error");
    await refreshStreams();
  } catch (error) {
    toast(`Could not stop the stream: ${error.message}`, "error");
  }
}

/* ------------------------------------------------------------------ events */

function reviewBadge(review) {
  const status = review?.status || "disabled";
  const labels = {
    confirmed: "Confirmed",
    rejected: "False positive",
    pending: "Awaiting review",
    inconclusive: "Inconclusive",
    unavailable: "Reviewer offline",
    error: "Review failed",
    disabled: "Unreviewed",
  };
  return `<span class="event-badge ${escapeHtml(status)}">${escapeHtml(labels[status] || status)}</span>`;
}

function renderEvents() {
  const host = $("#event-grid");
  if (!state.events.length) {
    host.innerHTML = '<p class="empty">No events match these filters.</p>';
    $("#pager").hidden = true;
    return;
  }

  host.innerHTML = state.events
    .map((event) => {
      const playable = event.clip_url && event.video?.browser_playable !== false;
      const media = playable
        ? `<video src="${escapeHtml(
            mediaUrl(event.clip_url),
          )}" preload="metadata" muted playsinline controls></video>`
        : event.keyframe_urls?.length
          ? `<img src="${escapeHtml(
              mediaUrl(event.keyframe_urls[0]),
            )}" alt="Keyframe" loading="lazy" />`
          : '<div class="no-media">No clip on disk</div>';

      const counts = Object.entries(event.class_counts || {})
        .map(([name, count]) => `<span class="chip">${count}× ${escapeHtml(name)}</span>`)
        .join("");
      const summary = event.review?.verdict?.summary;

      return `
        <article class="event" data-event="${escapeHtml(event.event_id)}">
          <div class="event-media">${media}${reviewBadge(event.review)}</div>
          <div class="event-body">
            <div class="event-title">
              <strong>${escapeHtml(event.stream_name)}</strong>
              <span class="event-when">${escapeHtml(formatTime(event.created_at))}</span>
            </div>
            <div class="event-meta">
              <span class="chip">${event.duration_seconds?.toFixed(1) ?? "?"}s</span>
              <span class="chip">peak ${event.peak_objects ?? 0}</span>
              ${counts}
            </div>
            ${summary ? `<p class="event-summary">${escapeHtml(summary)}</p>` : ""}
            <div class="event-actions">
              <button type="button" class="btn btn-ghost btn-sm" data-action="details">Details</button>
              <button type="button" class="btn btn-ghost btn-sm" data-action="review">Review</button>
              <button type="button" class="btn btn-danger btn-sm" data-action="delete">Delete</button>
            </div>
          </div>
        </article>`;
    })
    .join("");

  const from = state.offset + 1;
  const to = Math.min(state.offset + state.events.length, state.total);
  $("#pager-label").textContent = `${from}–${to} of ${state.total}`;
  $("#btn-prev").disabled = state.offset === 0;
  $("#btn-next").disabled = to >= state.total;
  $("#pager").hidden = state.total <= state.limit;
}

function currentFilters() {
  const filters = {
    stream_id: $("#q-stream").value,
    class_name: $("#q-class").value.trim(),
    review_status: $("#q-status").value,
    min_objects: $("#q-min").value,
    order: $("#q-order").value,
  };
  return Object.fromEntries(Object.entries(filters).filter(([, value]) => value));
}

async function refreshEvents() {
  const params = new URLSearchParams({
    ...state.filters,
    limit: String(state.limit),
    offset: String(state.offset),
  });
  try {
    const body = await api(`/api/events?${params}`);
    state.events = body.events || [];
    state.total = body.total || 0;
    renderEvents();
    $("#tab-count-events").textContent = state.total;
    $("#events-summary").textContent = `${state.total} event${state.total === 1 ? "" : "s"} stored`;
  } catch (error) {
    toast(`Could not load events: ${error.message}`, "error");
  }
}

async function showEvent(eventId) {
  try {
    const { event } = await api(`/api/events/${encodeURIComponent(eventId)}`);
    const verdict = event.review?.verdict;
    const keyframes = (event.keyframe_urls || [])
      .map(
        (url, index) =>
          `<img src="${escapeHtml(mediaUrl(url))}" alt="Keyframe ${
            index + 1
          }" loading="lazy" />`,
      )
      .join("");

    const tracks = (event.tracks || [])
      .map(
        (track) =>
          `<div><dt>#${escapeHtml(track.track_id)} ${escapeHtml(track.class_name)}</dt>` +
          `<dd>${(track.dwell_seconds ?? 0).toFixed(1)}s dwell · ${Math.round(
            track.displacement_px ?? 0,
          )}px</dd></div>`,
      )
      .join("");

    $("#dialog-title").textContent = `${event.stream_name} · ${formatTime(event.created_at)}`;
    $("#dialog-body").innerHTML = `
      ${
        event.clip_url
          ? `<video src="${escapeHtml(
              mediaUrl(event.clip_url),
            )}" controls autoplay muted playsinline></video>`
          : '<p class="empty">The clip is no longer on disk.</p>'
      }
      <dl class="kv">
        <dt>Event</dt><dd>${escapeHtml(event.event_id)}</dd>
        <dt>Duration</dt><dd>${event.duration_seconds?.toFixed(2)}s over ${event.frame_count} frames</dd>
        <dt>Peak objects</dt><dd>${event.peak_objects}</dd>
        <dt>Tally</dt><dd>${escapeHtml(
          Object.entries(event.class_counts || {})
            .map(([name, count]) => `${count}× ${name}`)
            .join(", ") || "none",
        )}</dd>
        <dt>Trigger</dt><dd>${escapeHtml(event.trigger_prompt || "—")}</dd>
        <dt>Closed because</dt><dd>${escapeHtml(event.close_reason || "—")}</dd>
        <dt>Video</dt><dd>${event.video?.width}×${event.video?.height} ${escapeHtml(
          event.video?.codec || "?",
        )} · ${formatBytes(event.video?.size_bytes)}</dd>
      </dl>
      ${
        verdict
          ? `<div class="verdict">
               <p><strong>${verdict.event_confirmed ? "Confirmed" : "Not confirmed"}</strong>
                  · severity ${escapeHtml(verdict.severity || "—")}
                  · confidence ${(verdict.confidence ?? 0).toFixed(2)}
                  ${event.review.model ? `· ${escapeHtml(event.review.model)}` : ""}
                  ${event.review.latency_ms ? `· ${event.review.latency_ms}ms` : ""}</p>
               ${verdict.summary ? `<p>${escapeHtml(verdict.summary)}</p>` : ""}
               ${verdict.rationale ? `<p class="hint">${escapeHtml(verdict.rationale)}</p>` : ""}
               ${
                 verdict.false_positive_reason
                   ? `<p class="hint">False positive: ${escapeHtml(verdict.false_positive_reason)}</p>`
                   : ""
               }
             </div>`
          : `<p class="empty">No model review recorded (status: ${escapeHtml(
              event.review?.status || "disabled",
            )}).</p>`
      }
      ${keyframes ? `<div><h2>Review keyframes</h2><div class="keyframes">${keyframes}</div></div>` : ""}
      ${tracks ? `<div><h2>Tracks</h2><dl class="kv kv-dense">${tracks}</dl></div>` : ""}
      <div class="event-actions">
        <button type="button" class="btn btn-ghost btn-sm" data-dialog-action="review">Re-review</button>
        ${
          event.clip_url
            ? `<a class="btn btn-ghost btn-sm" href="${escapeHtml(
                mediaUrl(event.clip_url),
              )}" download>Download clip</a>
               <a class="btn btn-ghost btn-sm" href="${escapeHtml(
                 mediaUrl(`/api/events/${encodeURIComponent(event.event_id)}/metadata`),
               )}" target="_blank" rel="noreferrer">Metadata</a>`
            : ""
        }
      </div>`;

    const dialog = $("#event-dialog");
    dialog.dataset.event = event.event_id;
    if (!dialog.open) dialog.showModal();
  } catch (error) {
    toast(`Could not open the event: ${error.message}`, "error");
  }
}

async function reviewEvent(eventId, { force = true } = {}) {
  toast("Asking the local model…");
  try {
    const body = await api(`/api/events/${encodeURIComponent(eventId)}/review`, {
      method: "POST",
      body: JSON.stringify({ force }),
    });
    toast(`Review: ${body.status}${body.error ? ` — ${body.error}` : ""}`, body.error ? "error" : "ok");
    await refreshEvents();
    if ($("#event-dialog").open) await showEvent(eventId);
  } catch (error) {
    toast(`Review failed: ${error.message}`, "error");
  }
}

async function deleteEvent(eventId) {
  if (!window.confirm("Delete this event and its clip?")) return;
  try {
    await api(`/api/events/${encodeURIComponent(eventId)}`, { method: "DELETE" });
    toast("Event deleted", "ok");
    await refreshEvents();
  } catch (error) {
    toast(`Could not delete: ${error.message}`, "error");
  }
}

/* ------------------------------------------------------------------ system */

function renderKv(host, entries) {
  $(host).innerHTML = entries
    .map(([key, value]) => `<dt>${escapeHtml(key)}</dt><dd>${escapeHtml(value)}</dd>`)
    .join("");
}

async function refreshSystem() {
  try {
    const [system, stats] = await Promise.all([
      api("/api/system"),
      api("/api/events/statistics"),
    ]);

    renderKv("#kv-runtime", [
      ["Version", system.version],
      ["Python", system.runtime.python],
      ["Platform", system.runtime.platform],
      ["Machine", system.runtime.machine],
      ["Detector", system.detector.name || system.detector.configured],
      ["Providers", (system.detector.providers || []).join(", ") || "—"],
      ["Input size", (system.detector.input_size || []).join("×") || "—"],
      ["Tracing", system.settings.otel_enabled ? "enabled" : "off"],
      ["Auth", system.settings.auth_required ? "API key required" : "open"],
      ["SSE subscribers", system.bus.subscribers],
    ]);

    const data = stats.statistics || {};
    renderKv("#kv-stats", [
      ["Events", data.events ?? 0],
      ["Clip storage", formatBytes(data.clip_bytes)],
      ["Average duration", `${(data.avg_duration_seconds ?? 0).toFixed(1)}s`],
      ["Latest", formatTime(data.latest_event_at)],
      ...Object.entries(data.by_review_status || {}).map(([key, value]) => [`Review: ${key}`, value]),
      ...Object.entries(data.by_stream || {}).map(([key, value]) => [`Camera: ${key}`, value]),
    ]);

    const llm = system.llm || {};
    renderKv("#kv-llm", [
      ["Enabled", llm.enabled ? "yes" : "no"],
      ["Endpoint", llm.base_url || "—"],
      ["Model", llm.model || "—"],
      ["Reachable", llm.reachable === undefined ? "—" : llm.reachable ? "yes" : "no"],
      ["Model pulled", llm.model_available === undefined ? "—" : llm.model_available ? "yes" : "no"],
      ["Models offered", (llm.models || []).join(", ") || "—"],
    ]);

    $("#kv-settings").innerHTML = Object.entries(system.settings)
      .map(
        ([key, value]) =>
          `<div><dt>${escapeHtml(key)}</dt><dd>${escapeHtml(
            typeof value === "boolean" ? (value ? "true" : "false") : value,
          )}</dd></div>`,
      )
      .join("");
  } catch (error) {
    toast(`Could not load system information: ${error.message}`, "error");
  }
}

/* -------------------------------------------------------------- live feed */

function logActivity(text) {
  const list = $("#activity-log");
  list.querySelector(".empty")?.remove();
  const item = document.createElement("li");
  item.innerHTML = `<time>${clockTime()}</time><span>${escapeHtml(text)}</span>`;
  list.prepend(item);
  while (list.children.length > 60) list.lastElementChild.remove();
}

function describe(payload) {
  switch (payload.type) {
    case "event.created": {
      const event = payload.event || {};
      return `Event on ${event.stream_name}: ${event.peak_objects} object(s) over ${(
        event.duration_seconds ?? 0
      ).toFixed(1)}s`;
    }
    case "event.reviewed":
      return `Review ${payload.review?.status} for ${String(payload.event_id).slice(0, 8)}…`;
    case "stream.started":
      return `Stream started: ${payload.stream?.stream_name}`;
    case "stream.finished":
      return `Stream finished: ${payload.stream?.stream_name} (${payload.stream?.events_written} events)`;
    case "stream.error":
      return `Stream error: ${payload.stream?.stream_name} — ${payload.stream?.error}`;
    case "stream.progress":
      return null;
    default:
      return payload.type ? `${payload.type}` : null;
  }
}

function connectFeed() {
  if (state.feed) state.feed.close();
  const feed = new EventSource(mediaUrl("/api/events/stream"));
  state.feed = feed;

  feed.onopen = () => {
    setPill("#pill-feed", "live", "ok");
    if (state.pollTimer) {
      window.clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  };

  feed.onerror = () => {
    setPill("#pill-feed", "reconnecting", "warn");
    // EventSource reconnects on its own; poll meanwhile so the console stays
    // useful behind a proxy that strips streaming responses.
    if (!state.pollTimer) {
      state.pollTimer = window.setInterval(() => {
        refreshStreams();
        refreshHealth();
      }, 5000);
    }
  };

  const handle = (payload) => {
    const text = describe(payload);
    if (text) logActivity(text);

    if (payload.type === "event.created" || payload.type === "event.reviewed") {
      refreshEvents();
      refreshHealth();
    }
    if (String(payload.type || "").startsWith("stream.")) {
      refreshStreams();
      refreshHealth();
    }
  };

  for (const type of [
    "event.created",
    "event.reviewed",
    "stream.started",
    "stream.progress",
    "stream.finished",
    "stream.error",
    "message",
  ]) {
    feed.addEventListener(type, (message) => {
      try {
        handle(JSON.parse(message.data));
      } catch {
        /* heartbeat or malformed frame */
      }
    });
  }
}

/* ------------------------------------------------------------------- wiring */

function selectTab(button) {
  $$(".tab").forEach((tab) => {
    const active = tab === button;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  $$(".panel").forEach((panel) => panel.classList.toggle("is-active", panel.id === button.dataset.panel));

  if (button.dataset.panel === "panel-events") refreshEvents();
  if (button.dataset.panel === "panel-system") refreshSystem();
}

function applyStoredTheme() {
  let theme = null;
  try {
    theme = window.localStorage.getItem("cved.theme");
    state.apiKey = window.localStorage.getItem("cved.apiKey");
  } catch {
    /* private browsing */
  }
  if (theme) document.documentElement.dataset.theme = theme;
}

function wire() {
  $("#form-stream").addEventListener("submit", submitStream);

  $("#stream-list").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-action]");
    if (!button) return;
    const streamId = button.closest("[data-stream]").dataset.stream;
    if (button.dataset.action === "stop") stopStream(streamId);
    if (button.dataset.action === "snapshot") {
      window.open(
        mediaUrl(`/api/streams/${encodeURIComponent(streamId)}/snapshot.jpg`),
        "_blank",
      );
    }
  });

  $("#event-grid").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-action]");
    if (!button) return;
    const eventId = button.closest("[data-event]").dataset.event;
    if (button.dataset.action === "details") showEvent(eventId);
    if (button.dataset.action === "review") reviewEvent(eventId);
    if (button.dataset.action === "delete") deleteEvent(eventId);
  });

  $("#dialog-body").addEventListener("click", (event) => {
    const button = event.target.closest("[data-dialog-action]");
    if (button?.dataset.dialogAction === "review") {
      reviewEvent($("#event-dialog").dataset.event);
    }
  });

  $("#btn-close-dialog").addEventListener("click", () => $("#event-dialog").close());
  $("#event-dialog").addEventListener("close", () => {
    $("#dialog-body").innerHTML = "";
  });

  $$(".tab").forEach((tab) => tab.addEventListener("click", () => selectTab(tab)));

  $("#btn-apply").addEventListener("click", () => {
    state.filters = currentFilters();
    state.offset = 0;
    refreshEvents();
  });

  $("#btn-clear").addEventListener("click", () => {
    $("#q-stream").value = "";
    $("#q-class").value = "";
    $("#q-status").value = "";
    $("#q-min").value = "";
    $("#q-order").value = "desc";
    state.filters = {};
    state.offset = 0;
    refreshEvents();
  });

  $("#btn-prev").addEventListener("click", () => {
    state.offset = Math.max(0, state.offset - state.limit);
    refreshEvents();
  });

  $("#btn-next").addEventListener("click", () => {
    state.offset += state.limit;
    refreshEvents();
  });

  $("#btn-prune").addEventListener("click", async () => {
    try {
      const body = await api("/api/streams/prune", { method: "POST" });
      toast(`Forgot ${body.removed} finished stream(s)`, "ok");
      await refreshStreams();
    } catch (error) {
      toast(error.message, "error");
    }
  });

  $("#btn-refresh").addEventListener("click", () => {
    refreshHealth();
    refreshStreams();
    refreshEvents();
    refreshSystem();
  });

  $("#btn-theme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try {
      window.localStorage.setItem("cved.theme", next);
    } catch {
      /* private browsing */
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "r" && (event.metaKey || event.ctrlKey) === false && event.target === document.body) {
      refreshStreams();
      refreshEvents();
    }
  });
}

async function main() {
  applyStoredTheme();
  wire();
  await refreshPipelines();
  await Promise.all([refreshHealth(), refreshStreams(), refreshEvents()]);
  connectFeed();
  window.setInterval(refreshHealth, 15000);
}

main();
