/* Robo Phi Annotation Studio: plain JavaScript, no build step. */
"use strict";

// ------------------------------------------------------------------ helpers
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtT = (s) => { if (s == null || !isFinite(s)) return "–"; const d = Math.round(s * 10); const m = Math.floor(d / 600); return `${m}:${((d - m * 600) / 10).toFixed(1).padStart(4, "0")}`; };
const fmtDur = (s) => { if (s == null) return "–"; s = Math.round(s); if (s < 60) return `${s} s`; const m = Math.floor(s / 60), r = s % 60; return r ? `${m} min ${r} s` : `${m} min`; };
const pct = (v, d = 0) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
const usd = (v) => (v == null ? "–" : `$${v < 1 ? v.toFixed(3) : v.toFixed(2)}`);
const ago = (ts) => { if (!ts) return ""; const s = Date.now() / 1000 - ts; if (s < 60) return "just now"; if (s < 3600) return `${Math.round(s / 60)} min ago`; if (s < 86400) return `${Math.round(s / 3600)} h ago`; return new Date(ts * 1000).toLocaleDateString(); };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const store = { get: (k) => { try { return localStorage.getItem(k); } catch (_) { return null; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch (_) {} } };
const svg = (body) => `<svg class="i" viewBox="0 0 24 24" aria-hidden="true">${body}</svg>`;
const ICON = {
  play: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l10.5-6.5z" fill="currentColor" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/></svg>',
  pause: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="5.5" width="3.4" height="13" rx="1" fill="currentColor" stroke="none"/><rect x="13.6" y="5.5" width="3.4" height="13" rx="1" fill="currentColor" stroke="none"/></svg>',
  back: svg('<path d="M14.5 6.5L9 12l5.5 5.5"/>'), fwd: svg('<path d="M9.5 6.5L15 12l-5.5 5.5"/>'), chevL: svg('<path d="M15 5l-7 7 7 7"/>'), chevR: svg('<path d="M9 5l7 7-7 7"/>'),
  plus: svg('<path d="M12 5v14M5 12h14"/>'), x: svg('<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>'), check: svg('<path d="M5 12.5l4.5 4.5L19 7.5"/>'),
  down: svg('<path d="M12 4v11M7.5 10.5L12 15l4.5-4.5M5 19.5h14"/>'), up: svg('<path d="M12 19V8M7.5 12.5L12 8l4.5 4.5M5 4.5h14"/>'),
  film: svg('<rect x="3.5" y="5" width="17" height="14" rx="2.5"/><path d="M8 5v14M16 5v14M3.5 9.5H8M3.5 14.5H8M16 9.5h4.5M16 14.5h4.5"/>'),
  search: svg('<circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4.2-4.2"/>'), clock: svg('<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>'),
  clips: svg('<rect x="3.5" y="6" width="17" height="12.5" rx="2.5"/><path d="M6.5 3.5h11M10 10v5l4-2.5z"/>'),
  jobs: svg('<path d="M3.5 12h3.5l2.5-6 5 12 2.5-6h3.5"/>'),
  dataset: svg('<ellipse cx="12" cy="6" rx="7.5" ry="2.8"/><path d="M4.5 6v6c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8V6M4.5 12v6c0 1.5 3.4 2.8 7.5 2.8s7.5-1.3 7.5-2.8v-6"/>'),
  overview: svg('<rect x="3.5" y="3.5" width="7" height="7" rx="2"/><rect x="13.5" y="3.5" width="7" height="7" rx="2"/><rect x="3.5" y="13.5" width="7" height="7" rx="2"/><rect x="13.5" y="13.5" width="7" height="7" rx="2"/>'),
  actions: svg('<path d="M4 6.5h10M4 12h16M4 17.5h7"/><circle cx="17.5" cy="6.5" r="2"/><circle cx="14.5" cy="17.5" r="2"/>'),
  hands: svg('<path d="M8 13V5.5a1.5 1.5 0 013 0V11M11 10.5V4a1.5 1.5 0 013 0v6.5M14 10V5.5a1.5 1.5 0 013 0V14a6 6 0 01-6 6h-.5a6 6 0 01-4.6-2.2L3.6 15a1.6 1.6 0 012.4-2.1L8 15"/>'),
  scene: svg('<rect x="3" y="5" width="18" height="14" rx="3"/><path d="M3 16l5-5 4 4 3-3 6 6"/><circle cx="16" cy="9" r="1.5"/>'),
  slam: svg('<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z M12 12l8-4.5 M12 12v9 M12 12L4 7.5"/>'),
  quality: svg('<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M2.5 12h2M19.5 12h2M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>'),
  review: svg('<path d="M5.5 21V4M5.5 4h12l-2.5 4.5L17.5 13h-12"/>'),
  objects: svg('<rect x="4" y="4" width="16" height="16" rx="3" stroke-dasharray="3 2.5"/><rect x="8.5" y="8.5" width="7" height="7" rx="1.5"/>'),
  gaze: svg('<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>'),
  audio: svg('<path d="M4 10v4M8 7v10M12 4v16M16 8v8M20 11v2"/>'),
  intent: svg('<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r=".8" fill="currentColor"/>'),
};
// One colour per annotation type. Colour is reserved for data, so these are the only hues in the chrome.
const TYPES = {
  overview: { c: "", name: "Overview", about: "Every annotation type for this clip at a glance, and how it was made." },
  actions: { c: "", name: "Actions & steps", short: "Actions", about: "Timed steps with an instruction and what each hand does, cut at measured hand events and checked against them." },
  hands: { c: "", name: "Hands & pose", short: "Hands", about: "21 keypoints per hand on every frame, with finger opening, hand speed and left/right consistency." },
  scene: { c: "", name: "Scene", short: "Scene", about: "Setting, workstation, task and the objects in use, with privacy flags: one description per clip." },
  slam: { c: "", name: "3D map", short: "3D map", about: "Where the camera went and a sparse 3D point map of the scene, with the wearer's hands masked out." },
  quality: { c: "", name: "Footage quality", short: "Quality", about: "Dark, blurred, frozen or blocked footage, found before any model is called." },
  review: { c: "", name: "Review queue", short: "Review", about: "Steps a person should check, each with the reasons the measurements disagreed with the label." },
  objects: { c: "", name: "Objects", short: "Objects" },
  gaze: { c: "", name: "Gaze & attention", short: "Gaze" },
  audio: { c: "", name: "Audio & speech", short: "Audio" },
  intent: { c: "", name: "Intent & failure", short: "Intent" },
};
const BUILT = ["actions", "hands", "scene", "slam", "quality"];
const KIND = { grasp: "closes", release: "opens", hand_enter: "enters view", hand_exit: "leaves view", motion_start: "starts moving", motion_stop: "comes to rest" };
const EDGES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
// Colours by job (dataviz method): annotation types are identities and take validated categorical
// hues in display order (actions, hands, scene, 3D map, quality: worst neighbouring pair CVD dE 13,
// normal-vision dE 20.9, both themes); accepted / review / failed are states and use the fixed status
// set; planned types are not computed, so they carry no data colour. Each theme has its own steps.
const PALETTE = {
  light: { overview: "#0B0B0B", actions: "#E87BA4", hands: "#2A78D6", scene: "#1BAF7A", slam: "#6250D6", quality: "#E34948",
    left: "#2A78D6", right: "#EB6834", l1: "#0B0B0B", l2: "#52514E", l3: "#898781", l4: "#B6B4AD",
    grid: "rgba(11,11,11,.07)", lane: 0.07, plannedLine: "rgba(11,11,11,.16)" },
  dark: { overview: "#F0EFEC", actions: "#D55181", hands: "#3987E5", scene: "#199E70", slam: "#9085E9", quality: "#E66767",
    left: "#3987E5", right: "#D95926", l1: "#F0EFEC", l2: "#C3C2B7", l3: "#898781", l4: "#5E5D59",
    grid: "rgba(255,255,255,.07)", lane: 0.09, plannedLine: "rgba(255,255,255,.16)" },
};
const STATUS = { ok: "#0CA30C", warn: "#FAB219", bad: "#D03B3B", none: "#898781" };
const COL = { ...STATUS, grey: STATUS.none, map: "#9085E9", map2: "#6C60C9", ink: "#0B0B0B" }; // the 3D map always sits on black
let THEME = "light";
function applyTheme() {
  const pick = store.get("theme");
  THEME = pick === "light" || pick === "dark" ? pick : matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  if (pick === "light" || pick === "dark") document.documentElement.dataset.theme = pick; else delete document.documentElement.dataset.theme;
  const pal = PALETTE[THEME];
  Object.assign(COL, { left: pal.left, right: pal.right, quality: pal.quality, l1: pal.l1, l2: pal.l2, l3: pal.l3, l4: pal.l4, grid: pal.grid, plannedLine: pal.plannedLine, lane: pal.lane });
  for (const [k, T] of Object.entries(TYPES)) T.c = pal[k] || (k === "review" ? STATUS.warn : pal.l3);
  document.querySelectorAll("#theme button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.t === (pick === "light" || pick === "dark" ? pick : "auto")));
}
const inFill = (fill) => (String(fill).toLowerCase() === STATUS.warn.toLowerCase() ? "#0B0B0B" : "#FFFFFF"); // a label inside a status fill
const FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI Variable Text', 'Segoe UI', system-ui, sans-serif";
const MONO = "ui-monospace, 'SF Mono', 'Cascadia Mono', Consolas, monospace";

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {}, ...opts });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(msg);
  }
  return res.headers.get("content-type")?.includes("json") ? res.json() : res.text();
}
// Toasts enter from the bottom and leave the same way; their timer waits while the tab is hidden.
function toast(msg, kind = "") {
  const t = document.createElement("div");
  t.className = `toast ${kind} enter`;
  t.innerHTML = '<span class="dot"></span><span></span>';
  t.lastChild.textContent = msg;
  $("#toasts").append(t);
  requestAnimationFrame(() => requestAnimationFrame(() => t.classList.remove("enter")));
  const leave = () => { if (document.hidden) return setTimeout(leave, 1000); t.classList.add("leave"); setTimeout(() => t.remove(), 220); };
  setTimeout(leave, kind === "err" ? 7000 : 3800);
}
function setupCanvas(cv, cssH) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || cv.parentElement.clientWidth;
  if (cssH) cv.style.height = cssH + "px";
  const hgt = cssH || cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(hgt * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(hgt * dpr); }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h: hgt };
}
function nearestIndex(arr, t) {
  let lo = 0, hi = arr.length - 1;
  if (hi < 0) return -1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] < t) lo = mid + 1; else hi = mid; }
  return lo > 0 && Math.abs(arr[lo - 1] - t) < Math.abs(arr[lo] - t) ? lo - 1 : lo;
}
function roundRect(ctx, x, y, w, h, r) { r = Math.min(r, w / 2, h / 2); ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath(); }
function fitText(ctx, s, max) { if (ctx.measureText(s).width <= max) return s; while (s.length && ctx.measureText(s + "…").width > max) s = s.slice(0, -1); return s + "…"; }
const confColor = (c) => (c >= 0.6 ? COL.ok : c >= 0.3 ? COL.warn : COL.bad);
const confHtml = (c) => `<span class="conf"><span class="track"><span class="fill" style="width:${Math.round(c * 100)}%;background:${confColor(c)}"></span></span>${c.toFixed(2)}</span>`;
const statusTag = (seg) => seg.instruction ? (seg.needs_review ? '<span class="tag warn">Review</span>' : '<span class="tag ok">Accepted</span>') : '<span class="tag mute">Unlabelled</span>';
const JOB_WORD = { queued: "Queued", running: "Running", done: "Done", failed: "Failed", cancelled: "Cancelled" };
const JOB_TAG = { queued: "mute", running: "info", done: "ok", failed: "bad", cancelled: "mute" };
const jobFrac = (j) => (j.status === "done" ? 1 : j.progress?.total ? Math.min(1, j.progress.done / j.progress.total) : null);
function ring(size, sw, frac) {
  const r = (size - sw) / 2, C = 2 * Math.PI * r, f = frac == null ? 0.25 : clamp(frac, 0, 1);
  return `<span class="ring ${frac == null ? "spinning" : ""}" style="width:${size}px;height:${size}px;display:block"><svg width="${size}" height="${size}" aria-hidden="true" ${frac == null ? 'style="animation:spin 1s linear infinite"' : ""}>
    <circle class="trk" cx="${size / 2}" cy="${size / 2}" r="${r}" stroke-width="${sw}"/><circle class="val" cx="${size / 2}" cy="${size / 2}" r="${r}" stroke-width="${sw}" stroke-dasharray="${C}" stroke-dashoffset="${C * (1 - f)}"/></svg></span>`;
}
const shot = (url) => (url ? `background-image:url('${url}')` : "");
const clipThumb = (c) => (c.video ? `/api/clips/${encodeURIComponent(c.id)}/thumb` : "");
const emptyState = (title, body, extra = "") => `<div class="empty"><h3>${title}</h3><div>${body}</div>${extra}</div>`;

// A segmented control whose thumb slides to the chosen segment (transform only, interruptible).
const segHtml = (id, opts, val, cls = "") => `<div class="seg ${cls}" id="${id}" role="group"><span class="thumb"></span>${opts.map(([v, l]) => `<button type="button" data-v="${v}" aria-pressed="${String(v) === String(val)}">${l}</button>`).join("")}</div>`;
function segWire(el, onChange) {
  const th = $(".thumb", el);
  const place = (instant) => {
    const b = $('[aria-pressed="true"]', el); if (!b) return;
    if (instant) th.style.transition = "none";
    th.style.width = `${b.offsetWidth}px`; th.style.transform = `translateX(${b.offsetLeft}px)`;
    if (instant) { void th.offsetWidth; th.style.transition = ""; }
  };
  place(true);
  el.querySelectorAll("button").forEach((b) => (b.onclick = () => { el.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b)); place(false); onChange(b.dataset.v); }));
  return place;
}

// ------------------------------------------------------------------ state
const S = { status: null, clips: [], jobs: [], sources: [], clip: null, tab: "overview", route: "", rendered: undefined, seenJobs: {}, clipFilter: "all", clipQuery: "" };

// ------------------------------------------------------------------ chrome: sidebar, activity, toolbar
function renderSidebar() {
  const page = S.route.split("/")[0];
  const sect = page === "new" ? (S.rendered || "").split("/")[0] : page;
  const nav = { clip: "clips", job: "jobs" }[sect] ?? sect;
  const active = S.jobs.filter((j) => ["queued", "running"].includes(j.status)).length;
  const curClip = S.route.startsWith("clip/") ? decodeURIComponent(S.route.split("/")[1]) : (S.rendered || "").startsWith("clip/") && page === "new" ? decodeURIComponent(S.rendered.split("/")[1]) : null;
  const clips = [...S.clips].sort((a, b) => b.updated - a.updated);
  const sig = JSON.stringify([nav, curClip, active, clips.map((c) => [c.id, c.updated, c.steps])]);
  if (renderSidebar.sig === sig) return;
  renderSidebar.sig = sig;
  $("#nav").innerHTML = [["", "Overview", ICON.overview], ["clips", "Clips", ICON.clips], ["jobs", "Jobs", ICON.jobs], ["dataset", "Dataset", ICON.dataset]].map(([k, l, ic]) =>
    `<a class="nav-item" href="#/${k}" ${nav === k ? 'aria-current="page"' : ""} title="${l}">${ic}<span>${l}</span>${k === "clips" ? `<b class="count">${S.clips.length}</b>` : k === "jobs" && active ? `<b class="count">${active}</b>` : ""}</a>`).join("");
  $("#clipCount").textContent = S.clips.length || "";
  $("#sideClips").innerHTML = clips.map((c) => `<a class="side-clip" href="#/clip/${encodeURIComponent(c.id)}" ${c.id === curClip ? 'aria-current="page"' : ""}>
    <span class="th" style="${shot(clipThumb(c))}"></span><span style="min-width:0"><div class="n">${esc(c.id)}</div><div class="m">${fmtDur(c.duration_s)} · ${c.steps} steps</div></span></a>`).join("");
}
function renderActivity() {
  const el = $("#activity");
  const active = S.jobs.filter((j) => ["queued", "running"].includes(j.status));
  const j = active.find((x) => x.status === "running") || active[0];
  if (!j) {
    const last = [...S.jobs].sort((a, b) => (b.finished || 0) - (a.finished || 0))[0];
    const sig = `idle|${last?.id}|${last?.status}`;
    if (el.dataset.sig === sig) return;
    el.dataset.sig = sig; el.href = "#/jobs";
    el.innerHTML = `<div class="top"><span>Activity</span><span>Idle</span></div><div class="t">No jobs running</div><div class="s">${last ? `${esc(last.title)} · ${JOB_WORD[last.status].toLowerCase()} ${ago(last.finished)}` : "Start a run to annotate a video"}</div>`;
    return;
  }
  const f = j.status === "queued" ? 0 : jobFrac(j);
  const sig = `job|${j.id}|${j.status}|${f == null}`;
  if (el.dataset.sig !== sig) {
    el.dataset.sig = sig; el.href = `#/job/${j.id}`;
    el.innerHTML = `<div class="top"><span id="actWhat"></span><span class="mono" id="actPc"></span></div><div class="t">${esc(j.title)}</div><div class="bar ${f == null ? "indet" : ""}"><i id="actBar"></i></div><div class="s" id="actStage"></div>`;
  }
  $("#actWhat").textContent = `${j.status === "running" ? "Running" : "Queued"}${active.length > 1 ? ` · ${active.length - 1} waiting` : ""}`;
  $("#actPc").textContent = f == null ? "" : `${Math.round(f * 100)}%`;
  if (f != null) $("#actBar").style.transform = `scaleX(${f})`;
  $("#actStage").textContent = j.progress?.stage || (j.status === "queued" ? "Waiting for earlier jobs" : "Starting…");
}
function setToolbar({ title, sub = "", back = null, actions = "" }) {
  $("#toolbar").innerHTML = `${back ? `<a class="tb-back" href="${back[0]}">${ICON.chevL}${esc(back[1])}</a>` : ""}<div class="tb-title"><h1>${esc(title)}</h1>${sub ? `<p>${esc(sub)}</p>` : ""}</div><div class="tb-actions" id="tbActions">${actions}</div>`;
}
addEventListener("scroll", () => $("#toolbar").classList.toggle("scrolled", scrollY > 2), { passive: true });

// ------------------------------------------------------------------ polling
async function refreshClips() { S.clips = await api("/api/clips"); }
async function pollJobs() {
  try {
    const jobs = await api("/api/jobs");
    const finished = [];
    for (const j of jobs) {
      const before = S.seenJobs[j.id];
      if (before && ["queued", "running"].includes(before) && ["done", "failed", "cancelled"].includes(j.status)) finished.push(j);
      S.seenJobs[j.id] = j.status;
    }
    S.jobs = jobs;
    renderSidebar(); renderActivity();
    if (S.rendered?.startsWith("job/")) updateJobView();
    if (S.rendered === "jobs") drawJobLists();
    for (const j of finished) {
      if (j.status === "done") toast(`${j.title} finished`, "ok");
      else if (j.status === "failed") toast(`${j.title}: ${j.error || "failed"}`, "err");
      await refreshClips(); renderSidebar();
      if (S.clip && S.clip.id === j.clip && S.rendered?.startsWith("clip/")) openClip(j.clip, S.tab, true);
      else if (S.rendered === "" || S.rendered === "clips") render(S.rendered, true);
    }
  } catch (_) { /* the server may be restarting */ }
  setTimeout(pollJobs, S.jobs.some((j) => ["queued", "running"].includes(j.status)) ? 1500 : 5000);
}

// ------------------------------------------------------------------ router
function route() {
  const hash = location.hash.replace(/^#\/?/, "");
  S.route = hash;
  if (hash === "new") {
    if (S.rendered === undefined) render("");
    P.video?.pause();
    renderSidebar();
    return openSheet();
  }
  closeSheet();
  if (hash === S.rendered) { renderSidebar(); return; } // back from the sheet: the page underneath is already there
  render(hash);
}
function render(hash, soft = false) {
  S.rendered = hash;
  if (!soft) { stopPlayer(); window.scrollTo({ top: 0, behavior: "instant" }); }
  $(".tip")?.remove();
  renderSidebar();
  const [page, a, b] = hash.split("/").map(decodeURIComponent);
  if (page === "clips") return viewClips(soft);
  if (page === "jobs") return viewJobs();
  if (page === "dataset") return viewDataset();
  if (page === "job" && a) return viewJob(a);
  if (page === "clip" && a) return openClip(a, b || "overview");
  return viewOverview(soft);
}

// ------------------------------------------------------------------ shared pieces
function clipCard(c, n = 0) {
  const tot = Math.max(1, c.steps);
  return `<a class="clip-card" href="#/clip/${encodeURIComponent(c.id)}" style="--n:${n}">
    <div class="shot" style="${shot(clipThumb(c))}">${c.video ? "" : '<span class="none">Video not on this machine</span>'}
      <div class="flags">${c.job ? "<span>Running</span>" : ""}${c.slam != null ? `<span style="color:${TYPES.slam.c}">3D</span>` : ""}${c.review ? `<span style="color:${COL.warn}">${c.review} review</span>` : ""}</div>
      <span class="dur">${fmtT(c.duration_s).replace(/\.\d$/, "")}</span></div>
    <div class="nm">${esc(c.id)}</div><div class="tk">${esc(c.task || "No task described")}</div>
    <div class="mt"><span class="tnum">${c.steps} steps</span><span class="acc" title="${c.accepted} accepted, ${c.review} for review"><i style="width:${(100 * c.accepted) / tot}%;background:${COL.ok}"></i><i style="width:${(100 * c.review) / tot}%;background:${COL.warn}"></i></span><span class="tnum">${c.steps ? pct(c.accepted / c.steps) : "–"}</span></div>
  </a>`;
}

// ------------------------------------------------------------------ overview
function viewOverview(soft) {
  const c = S.clips;
  const steps = c.reduce((a, x) => a + x.steps, 0), acc = c.reduce((a, x) => a + x.accepted, 0);
  const mins = c.reduce((a, x) => a + (x.duration_s || 0), 0) / 60;
  const last = c.find((x) => x.id === store.get("lastClip") && x.video);
  const lead = last || [...c].filter((x) => x.video).sort((a, b) => b.accepted - a.accepted)[0];
  const avg = (k) => (c.length ? c.reduce((a, x) => a + (x.hands?.[k] || 0), 0) / c.length : null);
  const metric = {
    actions: [`${steps} steps`, `${acc} accepted without review`], hands: [`${pct(avg("left"))} · ${pct(avg("right"))}`, "left · right hand tracked, on average"],
    scene: [`${c.filter((x) => x.task).length} of ${c.length}`, "clips described"], slam: [`${c.filter((x) => x.slam != null).length} of ${c.length}`, "clips mapped in 3D"],
    quality: [`${c.length} of ${c.length}`, "clips checked before any model call"],
  };
  setToolbar({ title: "Overview", sub: `${c.length} clip${c.length === 1 ? "" : "s"} · ${mins.toFixed(1)} min of video` });
  $("#view").innerHTML = `<div class="page ${soft ? "" : "stagger"}">
    ${lead ? `<section class="continue" style="--n:0;--img:url('${clipThumb(lead)}')">
      <a class="shot" href="#/clip/${encodeURIComponent(lead.id)}" style="${shot(clipThumb(lead))}" aria-label="Open ${esc(lead.id)}"><span class="play-big">${ICON.play}</span></a>
      <div class="info"><div class="eyebrow">${last ? "Continue where you left off" : "Most complete clip"}</div><h2>${esc(lead.id)}</h2>
        <div class="task">${esc(lead.task || "No task described")}</div>
        <div class="mini-stats"><div><b>${lead.steps}</b><span>steps</span></div><div><b>${lead.steps ? pct(lead.accepted / lead.steps) : "–"}</b><span>accepted</span></div><div><b>${fmtDur(lead.duration_s)}</b><span>of video</span></div></div>
        <div class="btns"><a class="btn btn-primary" href="#/clip/${encodeURIComponent(lead.id)}">Open clip</a><a class="btn" href="#/new">${ICON.plus}New run</a></div></div></section>`
      : `<section class="continue" style="--n:0"><div class="info" style="grid-column:1/-1">${emptyState("No clips yet", "Annotate your first video and it appears here.", '<a class="btn btn-primary" href="#/new">New run</a>')}</div></section>`}
    <div class="sec-h" style="--n:1"><h2>Annotation types</h2><span class="sub">5 built · 4 planned · each keeps its colour everywhere</span></div>
    <div class="tiles" style="--n:2">${(S.status?.layers || []).map((l) => {
      const T = TYPES[l.id], built = l.status === "built", m = metric[l.id];
      return built ? `<button class="tile" style="--c:${T.c}" data-go="${l.id}" ${lead ? "" : "disabled"} title="Open ${esc(T.name)} on ${esc(lead?.id || "a clip")}"><span class="glyph">${ICON[l.id]}</span>
          <span class="nm">${esc(T.name)}</span><span class="mv">${m[0]}</span><span class="ds">${m[1]}</span></button>`
        : `<div class="tile planned" style="--c:${T.c}"><span class="glyph hollow">${ICON[l.id]}</span><span class="nm">${esc(T.name)}<span class="tag mute">Planned</span></span><span class="mv" style="grid-row:span 2">${esc(l.about || "")}</span></div>`;
    }).join("")}</div>
    <div class="sec-h" style="--n:3"><h2>Library</h2></div>
    <div class="widgets" style="--n:4">
      <div class="widget"><span class="k">Clips</span><span class="v">${c.length}</span><span class="n">${mins.toFixed(1)} min of video</span></div>
      <div class="widget"><span class="k">Steps</span><span class="v">${steps}</span><span class="n">${acc} accepted</span></div>
      <div class="widget" style="--c:${COL.ok}"><span class="k">Accepted</span><span class="v" style="color:${COL.ok}">${steps ? pct(acc / steps) : "–"}</span><span class="n">the rest go to review</span></div>
      <div class="widget"><span class="k">Model cost</span><span class="v">${usd(c.reduce((a, x) => a + (x.usd || 0), 0))}</span><span class="n">all clips, Gemini</span></div>
      <div class="widget"><span class="k">Gemini keys</span><span class="v">${S.status?.gemini_keys ?? "–"}</span><span class="n">${S.status?.gemini_keys > 1 ? "primary, then fallback" : S.status?.gemini_keys ? "no fallback" : "labelling skipped"}</span></div>
    </div>
    ${c.length ? `<div class="sec-h" style="--n:5"><h2>Recent clips</h2><a class="more" href="#/clips">Show all${ICON.chevR}</a></div>
      <div class="shelf" style="--n:6">${[...c].sort((a, b) => b.updated - a.updated).map((x) => clipCard(x)).join("")}</div>` : ""}
  </div>`;
  $("#view").querySelectorAll("[data-go]").forEach((t) => (t.onclick = () => lead && (location.hash = `#/clip/${encodeURIComponent(lead.id)}/${t.dataset.go}`)));
}

// ------------------------------------------------------------------ clips
function viewClips(soft) {
  setToolbar({ title: "Clips", sub: `${S.clips.length} annotated`, actions: `<label class="search">${ICON.search}<span class="sr-only">Search clips</span><input class="field" id="clipQ" placeholder="Search" value="${esc(S.clipQuery)}"></label>
    ${segHtml("clipF", [["all", "All"], ["review", "Needs review"], ["slam", "3D map"]], S.clipFilter)}` });
  $("#view").innerHTML = `<div class="page"><div id="clipGrid"></div></div>`;
  let first = !soft;
  const draw = () => {
    const q = S.clipQuery.trim().toLowerCase();
    const list = S.clips.filter((c) => (S.clipFilter === "all" || (S.clipFilter === "review" ? c.review > 0 : c.slam != null)) && (!q || `${c.id} ${c.task} ${c.environment}`.toLowerCase().includes(q)));
    $("#clipGrid").innerHTML = list.length ? `<div class="clip-grid ${first ? "stagger" : ""}">${list.map((c, n) => clipCard(c, Math.min(n, 12))).join("")}</div>`
      : S.clips.length ? emptyState("No matches", "Try another filter or search.") : emptyState("No clips yet", "Annotate a video and it appears here.", '<a class="btn btn-primary" href="#/new">New run</a>');
    first = false;
  };
  segWire($("#clipF"), (v) => { S.clipFilter = v; draw(); });
  $("#clipQ").oninput = (e) => { S.clipQuery = e.target.value; draw(); };
  draw();
}

// ------------------------------------------------------------------ jobs
function viewJobs() {
  setToolbar({ title: "Jobs", sub: "One at a time, oldest first: each run uses the whole machine" });
  $("#view").innerHTML = `<div class="page" id="jobLists"></div>`;
  drawJobLists();
}
function jobRow(j) {
  const f = jobFrac(j);
  const glyph = j.status === "running" ? ring(28, 3, f) : `<span class="status-glyph ${j.status}">${j.status === "done" ? ICON.check : j.status === "queued" ? ICON.clock : ICON.x}</span>`;
  const sub = j.status === "running" ? `${j.progress?.stage || "Starting…"}${f != null ? ` · ${Math.round(f * 100)}%` : ""}` : j.status === "failed" ? j.error : j.status === "queued" ? "Waiting for earlier jobs" : j.elapsed_s ? `Took ${fmtDur(j.elapsed_s)}` : "";
  return `<a class="row" style="--inset:54px" href="#/job/${j.id}">${glyph}<span style="min-width:0"><div class="t">${esc(j.title)}</div><div class="s">${esc(sub || "")}</div></span>
    <span class="end"><span class="tag ${JOB_TAG[j.status]}">${JOB_WORD[j.status]}</span><span>${ago(j.finished || j.started || j.created)}</span>${ICON.chevR}</span></a>`;
}
function drawJobLists() {
  const el = $("#jobLists"); if (!el) return;
  const jobs = [...S.jobs].sort((a, b) => b.created - a.created);
  const live = jobs.filter((j) => ["queued", "running"].includes(j.status)), past = jobs.filter((j) => !live.includes(j));
  el.innerHTML = jobs.length ? `${live.length ? `<div class="sec-h"><h2>In progress</h2></div><div class="list">${live.map(jobRow).join("")}</div>` : ""}
    <div class="sec-h"><h2>History</h2><span class="sub">${past.length} job${past.length === 1 ? "" : "s"}</span></div><div class="list">${past.map(jobRow).join("") || '<div class="row"><span></span><span class="s">Nothing finished yet.</span></div>'}</div>`
    : emptyState("Nothing has run yet", "Start a run and it appears here with live progress.", '<a class="btn btn-primary" href="#/new">New run</a>');
}
function viewJob(id) {
  S.jobId = id;
  setToolbar({ title: "Job", back: ["#/jobs", "Jobs"] });
  $("#view").innerHTML = `<div class="page"><div class="job-head">
      <div class="list job-main">
        <div class="job-now"><div><div class="st" id="jStage">Loading…</div><div class="sb" id="jSub"></div></div><div class="pc" id="jPc"></div></div>
        <div class="stages" id="jStages"></div>
        <div><div class="lbl-h" style="margin-bottom:8px"><span>Output</span></div><div class="log" id="jLog"></div></div>
      </div>
      <div class="list"><dl class="kv" id="jFacts"></dl></div>
    </div></div>`;
  updateJobView();
}
async function updateJobView() {
  if (!S.rendered?.startsWith("job/")) return;
  let j;
  try { j = await api(`/api/jobs/${S.jobId}`); } catch (e) { $("#view").innerHTML = `<div class="page">${emptyState("Job not found", esc(e.message), '<a class="btn" href="#/jobs">All jobs</a>')}</div>`; return; }
  if (!$("#jStages")) return;
  const p = j.progress || {};
  const frac = j.status === "done" ? 1 : p.total ? Math.min(1, p.done / p.total) : null;
  const tbSig = `${j.status}|${S.clips.some((c) => c.id === j.clip)}`;
  if ($("#toolbar").dataset.sig !== tbSig) { // the toolbar buttons stay put while progress updates
    $("#toolbar").dataset.sig = tbSig;
    setToolbar({ title: j.title, sub: `${{ annotate: "Annotate", slam: "3D map", render: "Annotated video" }[j.kind]} · ${j.clip}`, back: ["#/jobs", "Jobs"],
      actions: `${["queued", "running"].includes(j.status) ? '<button class="btn btn-danger" id="jobCancel">Cancel</button>' : ""}
        ${j.status === "done" || S.clips.some((c) => c.id === j.clip) ? `<a class="btn btn-primary" href="#/clip/${encodeURIComponent(j.clip)}${j.kind === "slam" ? "/slam" : ""}">Open ${esc(j.clip)}</a>` : ""}` });
    const c = $("#jobCancel");
    if (c) c.onclick = async () => { c.disabled = true; try { await api(`/api/jobs/${j.id}/cancel`, { method: "POST" }); toast("Cancelling…"); updateJobView(); } catch (e) { toast(e.message, "err"); } };
  }
  $("#jStage").textContent = j.status === "done" ? "Finished" : j.status === "failed" ? (j.error || "Stopped") : j.status === "cancelled" ? "Cancelled" : p.stage || (j.status === "queued" ? "Waiting for earlier jobs to finish" : "Starting…");
  $("#jSub").textContent = `${JOB_WORD[j.status]}${j.elapsed_s ? ` · ${fmtDur(j.elapsed_s)}${j.status === "running" ? " so far" : ""}` : ""}${p.total && j.status === "running" ? ` · ${p.done.toLocaleString()} of ${p.total.toLocaleString()}` : ""}`;
  $("#jPc").innerHTML = j.status === "running" && frac != null ? `${Math.round(frac * 100)}<small>%</small>` : j.status === "done" ? `<span style="color:${COL.ok}">${ICON.check.replace('class="i"', 'class="i" style="width:40px;height:40px"')}</span>` : "";
  const stages = j.stages || [];
  const cur = stages.indexOf(p.stage);
  const box = $("#jStages");
  if (box.dataset.sig !== stages.join("|")) {
    box.dataset.sig = stages.join("|");
    box.innerHTML = stages.map((s) => `<div class="stage"><div class="bar"><i style="transform:scaleX(0)"></i></div><div class="lb">${esc(s === "Cutting steps" ? "Cutting steps (labelling off)" : s)}</div></div>`).join("");
  }
  [...box.children].forEach((el, i) => {
    const done = j.status === "done" || (cur >= 0 && i < cur), now = i === cur && j.status === "running";
    el.className = `stage ${done ? "done" : now ? "now" : ""}`;
    const bar = el.firstElementChild;
    bar.classList.toggle("indet", now && frac == null);
    bar.firstElementChild.style.transform = `scaleX(${done ? 1 : now && frac != null ? frac : now ? 1 : 0})`;
  });
  const log = $("#jLog");
  const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
  log.textContent = (j.log || []).join("\n") || (j.status === "queued" ? "Waiting for earlier jobs to finish…" : "Starting…");
  if (atEnd) log.scrollTop = log.scrollHeight;
  $("#jFacts").innerHTML = `<dt>Clip</dt><dd>${esc(j.clip)}</dd><dt>Kind</dt><dd>${esc({ annotate: "Annotate", slam: "3D map", render: "Annotated video" }[j.kind])}</dd>
    <dt>Started</dt><dd class="tnum">${j.started ? new Date(j.started * 1000).toLocaleTimeString() : "–"}</dd><dt>Finished</dt><dd class="tnum">${j.finished ? new Date(j.finished * 1000).toLocaleTimeString() : "–"}</dd>
    ${j.returncode != null ? `<dt>Exit code</dt><dd class="mono">${j.returncode}</dd>` : ""}`;
}

// ------------------------------------------------------------------ dataset
const FILE_ABOUT = { "actions.csv": "One row per step", "actions.parquet": "One row per step", "frames.csv": "One row per frame: step, per-hand action, measurements, camera pose",
  "frames.parquet": "One row per frame: step, per-hand action, measurements, camera pose", "hands.parquet": "Hand keypoints on every frame", "scene.parquet": "One row per clip",
  "unusable.csv": "Unusable footage spans", "unusable.parquet": "Unusable footage spans", "review_queue.jsonl": "Steps a person should check, with the reasons", "summary.json": "Totals, review rate and cost" };
async function viewDataset() {
  setToolbar({ title: "Dataset", sub: "output/annotations · tables across every annotated clip", actions: '<button class="btn btn-primary" id="rebuild">Rebuild tables</button>' });
  $("#view").innerHTML = `<div class="page" id="ds"><div class="skeleton" style="height:96px"></div></div>`;
  const draw = (d) => {
    const s = d.summary;
    const ext = (n) => n.split(".").pop();
    const col = { csv: COL.ok, parquet: TYPES.slam.c, json: TYPES.actions.c, jsonl: TYPES.actions.c };
    $("#ds").innerHTML = `${s ? `<div class="sec-h"><h2>Totals</h2><span class="sub">across ${s.clips} clip${s.clips === 1 ? "" : "s"}</span></div><div class="widgets">
        <div class="widget"><span class="k">Video</span><span class="v">${(s.video_hours * 60).toFixed(1)}<small> min</small></span></div>
        <div class="widget"><span class="k">Steps</span><span class="v">${s.segments}</span></div>
        <div class="widget"><span class="k">Auto-accepted</span><span class="v" style="color:${COL.ok}">${pct(s.auto_accept_rate)}</span></div>
        <div class="widget"><span class="k">For review</span><span class="v" style="color:${COL.warn}">${s.needs_review}</span></div>
        <div class="widget"><span class="k">Model cost</span><span class="v">${usd(s.usd)}</span><span class="n">${s.usd_per_video_hour != null ? usd(s.usd_per_video_hour) + " per video hour" : ""}</span></div></div>`
      : `<div class="list">${emptyState("No tables yet", "Rebuild them from the annotated clips.")}</div>`}
      <div class="sec-h"><h2>Files</h2><span class="sub">${d.files.length}</span></div>
      <div class="list">${d.files.map((f) => `<div class="row" style="--inset:70px"><span class="ext" style="--c:${col[ext(f.name)] || COL.l3}">${esc(ext(f.name))}</span>
        <span style="min-width:0"><div class="t mono" style="font-size:12.5px">${esc(f.name)}</div><div class="s">${esc(FILE_ABOUT[f.name] || "")}</div></span>
        <span class="end"><span class="tnum">${f.size_kb >= 1000 ? (f.size_kb / 1000).toFixed(1) + " MB" : f.size_kb + " KB"}</span><a class="btn btn-sm" href="/api/dataset/files/${encodeURIComponent(f.name)}" download>${ICON.down}Download</a></span></div>`).join("")
        || '<div class="row"><span></span><span class="s">Rebuild the tables to create them.</span></div>'}</div>`;
  };
  try { draw(await api("/api/dataset")); } catch (e) { toast(e.message, "err"); }
  $("#rebuild").onclick = async (e) => {
    const b = e.currentTarget;
    b.disabled = true; b.innerHTML = '<span class="spin"></span>Rebuilding…';
    try { await api("/api/dataset/export", { method: "POST" }); draw(await api("/api/dataset")); toast("Tables rebuilt", "ok"); } catch (err) { toast(err.message, "err"); }
    b.disabled = false; b.textContent = "Rebuild tables";
  };
}

// ------------------------------------------------------------------ new run: a modal sheet over the current page
let sheetPrevFocus = null;
function openSheet() {
  if ($("#sheet") && !$("#sheet").classList.contains("closing")) return;
  $("#sheetRoot").innerHTML = "";
  sheetPrevFocus = document.activeElement;
  const keys = S.status?.gemini_keys || 0;
  const st = { source: null, provider: keys ? "gemini" : "none", slam: false, seconds: 60, task: "" };
  const planned = (S.status?.layers || []).filter((l) => l.status === "planned");
  $("#sheetRoot").innerHTML = `<div class="scrim" id="scrim"></div>
    <div class="sheet" id="sheet" role="dialog" aria-modal="true" aria-labelledby="sheetTitle">
      <div class="sheet-h"><div><h2 id="sheetTitle">New run</h2><p>Choose footage and the annotation types to compute.</p></div><button class="btn btn-plain btn-icon" id="shClose" aria-label="Close">${ICON.x}</button></div>
      <div class="sheet-b">
        <div class="sheet-l">
          <div class="lbl-h"><span>Footage</span><button class="btn btn-plain btn-sm" id="reloadSrc">Refresh</button></div>
          <label class="drop" id="drop"><input type="file" id="file" accept="video/*" class="sr-only"><span class="glyph">${ICON.up}</span><span><b>Add a video</b><span>Drop a file here, or click to choose one · MP4, MOV, MKV, AVI, WebM</span></span></label>
          <div class="sources" id="srcList">${'<div class="skeleton" style="height:118px"></div>'.repeat(4)}</div>
        </div>
        <div class="sheet-r">
          <div class="lbl-h"><span>Annotation types</span></div>
          <div class="list">
            <div class="row opt"><span class="glyph" style="--c:${TYPES.hands.c}">${ICON.hands}</span><span><div class="t">Hands, events &amp; quality</div><div class="d">Every frame. Everything else builds on these.</div></span><span class="tag mute">Always</span></div>
            <label class="row opt"><span class="glyph" style="--c:${TYPES.actions.c}">${ICON.actions}</span><span><div class="t">Steps &amp; scene</div><div class="d">${keys ? "Labelled by Gemini, checked against the measurements" : "No Gemini key: steps are cut at measured releases"}</div></span>
              <span class="switch"><input type="checkbox" id="optProv" ${st.provider === "gemini" ? "checked" : ""} ${keys ? "" : "disabled"}><span></span></span></label>
            <label class="row opt"><span class="glyph" style="--c:${TYPES.slam.c}">${ICON.slam}</span><span><div class="t">3D map</div><div class="d">Camera path and point map; adds a few minutes</div></span>
              <span class="switch"><input type="checkbox" id="optSlam"><span></span></span></label>
            <div class="row opt"><span class="glyph hollow" style="--c:${COL.l3}">${ICON.objects}</span><span><div class="t" style="color:var(--l3)">${esc(planned.map((l) => TYPES[l.id]?.short || l.name).join(", "))}</div><div class="d">On the roadmap; not computed yet</div></span><span class="tag mute">Planned</span></div>
          </div>
          <div class="lbl-h"><span>How much of the video</span></div>
          ${segHtml("optLen", [[30, "30 s"], [60, "1 min"], [180, "3 min"], [0, "All"]], st.seconds)}
          <div class="lbl-h"><span>Task</span><span>optional</span></div>
          <input class="field" id="optTask" maxlength="200" placeholder="e.g. sew sleeves onto shirts">
          <div class="lbl-h"><span>This run produces</span></div>
          <div class="produces" id="produces"></div>
          <p class="l3" style="font-size:11.5px">Rough guide for this laptop: hand tracking takes 3–4× the footage length.</p>
        </div>
      </div>
      <div class="sheet-f"><span class="est" id="est">Choose a video</span><button class="btn" id="shCancel">Cancel</button><button class="btn btn-primary" id="start" disabled>Start run</button></div>
    </div>`;
  const sheet = $("#sheet"), scrim = $("#scrim");
  requestAnimationFrame(() => requestAnimationFrame(() => { sheet.classList.add("open"); scrim.classList.add("open"); }));
  const close = () => { location.hash = `#/${S.rendered || ""}`; };
  $("#shClose").onclick = close; $("#shCancel").onclick = close; scrim.onclick = close;
  sheet.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { e.preventDefault(); close(); }
    if (e.key === "Tab") { // keep focus inside the sheet
      const f = [...sheet.querySelectorAll("button:not(:disabled), input:not(:disabled), a[href], label.source")].filter((x) => x.offsetParent);
      if (!f.length) return;
      if (e.shiftKey && document.activeElement === f[0]) { e.preventDefault(); f.at(-1).focus(); }
      else if (!e.shiftKey && document.activeElement === f.at(-1)) { e.preventDefault(); f[0].focus(); }
    }
  });
  setTimeout(() => $("#shClose")?.focus({ preventScroll: true }), 30);

  const list = $("#srcList");
  const drawSources = () => {
    list.innerHTML = S.sources.length ? S.sources.map((s) => `<label class="source ${st.source === s.source ? "selected" : ""}">
        <input type="radio" name="src" value="${esc(s.source)}" ${st.source === s.source ? "checked" : ""}>
        <span class="shot" style="${shot(`/api/sources/${encodeURIComponent(s.id)}/thumb`)}"><span class="chk">${ICON.check}</span>${s.annotated ? '<span class="badge">Annotated</span>' : ""}</span>
        <span class="n">${esc(s.id)}</span><span class="m">${s.origin === "upload" ? "Uploaded" : "Sample"} · ${s.size_mb} MB</span></label>`).join("")
      : `<div style="grid-column:1/-1" class="l3">No videos yet. Add one above, or put videos in the samples or uploads folder.</div>`;
    list.querySelectorAll("input[name=src]").forEach((r) => r.addEventListener("change", () => {
      st.source = r.value;
      list.querySelectorAll(".source").forEach((x) => x.classList.toggle("selected", x.contains(r)));
      sync();
    }));
  };
  const sync = () => {
    const s = S.sources.find((x) => x.source === st.source);
    const len = s ? (st.seconds ? Math.min(st.seconds, s.duration_s || st.seconds) : s.duration_s || 60) : 0;
    const lo = Math.max(1, Math.round((3 * len) / 60)), hi = Math.max(lo + 1, Math.round((4 * len) / 60));
    const rows = [["Hands & pose", TYPES.hands.c, true], ["Footage quality", TYPES.quality.c, true], ["Actions & steps", TYPES.actions.c, st.provider === "gemini"],
      ["Scene", TYPES.scene.c, st.provider === "gemini"], ["3D map", TYPES.slam.c, st.slam]];
    $("#produces").innerHTML = rows.map(([n, c, on]) => `<div class="${on ? "" : "off"}"><span class="dot" style="--c:${c}"></span>${n}</div>`).join("");
    $("#est").innerHTML = s ? `${s.annotated ? "Up to" : "About"} <b>${s.annotated ? hi : `${lo}–${hi}`} min</b> · ${esc(s.id)}, ${fmtDur(len)}${s.annotated ? " · cached tracking is reused" : ""}` : "Choose a video";
    $("#start").disabled = !s;
  };
  const load = async () => { S.sources = await api("/api/sources"); drawSources(); sync(); };
  load().catch((e) => toast(e.message, "err"));
  sync();
  $("#reloadSrc").onclick = () => load();
  $("#optProv").onchange = (e) => { st.provider = e.target.checked ? "gemini" : "none"; sync(); };
  $("#optSlam").onchange = (e) => { st.slam = e.target.checked; sync(); };
  requestAnimationFrame(() => segWire($("#optLen"), (v) => { st.seconds = +v; sync(); }));
  $("#optTask").oninput = (e) => (st.task = e.target.value);
  const drop = $("#drop"), dropHtml = drop.innerHTML;
  const send = async (f) => {
    if (!f) return;
    drop.innerHTML = `<span class="glyph"><span class="spin"></span></span><span><b>Uploading ${esc(f.name)}</b><span>${(f.size / 1e6).toFixed(1)} MB</span></span>`;
    const fd = new FormData(); fd.append("file", f);
    try { const s = await api("/api/upload", { method: "POST", body: fd }); toast(`Uploaded as ${s.id}`, "ok"); st.source = s.source; await load(); }
    catch (e) { toast(e.message, "err"); }
    drop.innerHTML = dropHtml; $("#file").onchange = (e) => send(e.target.files[0]);
  };
  $("#file").onchange = (e) => send(e.target.files[0]);
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => send(e.dataTransfer.files[0]));
  $("#start").onclick = async () => {
    $("#start").disabled = true;
    try {
      const j = await api("/api/jobs", { method: "POST", body: JSON.stringify({ kind: "annotate", source: st.source, provider: st.provider, slam: st.slam, max_seconds: st.seconds, task: st.task }) });
      S.seenJobs[j.id] = j.status; S.jobs.unshift(j); renderActivity();
      location.hash = `#/job/${j.id}`;
    } catch (e) { toast(e.message, "err"); $("#start").disabled = false; }
  };
}
function closeSheet() {
  const sheet = $("#sheet"), scrim = $("#scrim");
  if (!sheet || sheet.classList.contains("closing")) return;
  sheet.classList.add("closing"); sheet.classList.remove("open"); scrim?.classList.remove("open");
  setTimeout(() => { if (sheet.classList.contains("closing")) $("#sheetRoot").innerHTML = ""; }, 240);
  if (sheetPrevFocus && document.contains(sheetPrevFocus)) sheetPrevFocus.focus({ preventScroll: true });
}

// ------------------------------------------------------------------ clip editor
const P = { video: null, raf: 0, layers: { hands: true, events: true, caption: true, minimap: true }, t: 0, sel: -1, filter: "all", scrub: null, curRow: -2 };
function stopPlayer() { cancelAnimationFrame(P.raf); P.raf = 0; if (P.video) P.video.pause(); P.video = null; document.onkeydown = null; cancelAnimationFrame(M.raf); }

async function openClip(id, tab, soft = false) {
  S.tab = tab || "overview";
  store.set("lastClip", id);
  if (!soft) {
    setToolbar({ title: id, back: ["#/clips", "Clips"] });
    $("#view").innerHTML = `<div class="editor"><div class="stack"><div class="skeleton" style="aspect-ratio:16/9"></div><div class="skeleton" style="height:180px"></div></div><div class="skeleton" style="height:520px"></div></div>`;
  }
  let d;
  try { d = await api(`/api/clips/${encodeURIComponent(id)}`); } catch (e) { $("#view").innerHTML = `<div class="page">${emptyState("Clip not found", esc(e.message), '<a class="btn" href="#/clips">All clips</a>')}</div>`; return; }
  const [tracks, signals, slam] = await Promise.all([
    api(`/api/clips/${encodeURIComponent(id)}/tracks`).catch(() => null),
    api(`/api/clips/${encodeURIComponent(id)}/signals`).catch(() => null),
    d.has_slam ? api(`/api/clips/${encodeURIComponent(id)}/slam`).catch(() => null) : null,
  ]);
  if (!S.rendered?.startsWith(`clip/${id}`)) return; // the user moved on while this loaded
  if (!soft) stopPlayer();
  Object.assign(d, { tracks, signals, slam });
  S.clip = d;
  renderClip(d);
}

function renderClip(d) {
  const segs = d.segments, busy = !!d.job, files = d.files;
  setToolbar({ title: d.id, back: ["#/clips", "Clips"], sub: `${d.scene.task ? d.scene.task + " · " : ""}${fmtDur(d.meta.duration_s)} · ${d.meta.width}×${d.meta.height} · ${d.meta.fps.toFixed(0)} fps${busy ? ` · ${d.job.title}: ${d.job.status}` : ""}`,
    actions: `<button class="btn" id="actSlam" ${busy ? "disabled" : ""}>${ICON.slam}${d.has_slam ? "Re-map" : "Map scene"}</button>
      <button class="btn" id="actRender" ${busy || !d.video ? "disabled" : ""}>${ICON.film}${files["annotated.mp4"] ? "Re-render" : "Render video"}</button>
      <div class="menu-wrap"><button class="btn btn-primary" id="actDl" aria-haspopup="menu" aria-expanded="false">${ICON.down}Export</button>
        <div class="menu" id="dlMenu" role="menu" data-state="closed">${Object.entries({ "annotation.json": "All annotations · JSON", "trajectory.txt": "Camera path · TUM", "map.ply": "Point map · PLY", "annotated.mp4": "Annotated video · MP4" })
          .map(([f, l]) => files[f] ? `<a role="menuitem" href="/api/clips/${encodeURIComponent(d.id)}/files/${f}" download>${esc(l)}</a>` : `<span aria-disabled="true">${esc(l)}<em>not made yet</em></span>`).join("")}</div></div>` });
  const planned = (S.status?.layers || []).filter((l) => l.status === "planned").map((l) => l.id);
  const tabs = ["overview", "actions", "hands", "scene", "slam", "quality", "review"];
  $("#view").innerHTML = `<div class="editor">
    <div class="stack">
      <div class="viewer-wrap"><div class="ambient" id="ambient" aria-hidden="true"><i></i><i></i><i></i></div><div class="viewer" id="player">${d.video ? `<video id="vid" preload="auto" playsinline src="/api/clips/${encodeURIComponent(d.id)}/video"></video><canvas class="overlay" id="ov"></canvas>` : `<div class="novideo"><div><b>The source video is not on this machine.</b><br>The annotations are still here; put the video back in samples/ or uploads/ to watch it.</div></div>`}</div></div>
      <div class="transport">
        <button class="play" id="pp" aria-label="Play" ${d.video ? "" : "disabled"}>${ICON.play}</button>
        <button class="btn btn-plain btn-icon btn-sm" id="fb" aria-label="Back one frame" title="Back one frame ( , )">${ICON.back}</button>
        <button class="btn btn-plain btn-icon btn-sm" id="ff" aria-label="Forward one frame" title="Forward one frame ( . )">${ICON.fwd}</button>
        <span class="tc" id="time"></span>
        ${segHtml("rate", [[0.5, "½×"], [1, "1×"], [2, "2×"], [4, "4×"]], 1, "sm")}
        <div class="layers" role="group" aria-label="Layers drawn on the video">
          ${[["hands", "Hands", TYPES.hands.c], ["events", "Events", COL.l1], ["caption", "Step", TYPES.actions.c], ["minimap", "3D inset", TYPES.slam.c]].map(([k, l, c]) => `<button class="layer-t" style="--c:${c}" data-layer="${k}" aria-pressed="${P.layers[k]}" ${k === "minimap" && !d.slam ? "disabled title='Map the scene first'" : ""}><span class="dot"></span>${l}</button>`).join("")}
        </div>
      </div>
      <div class="list timeline"><div class="tl-grid"><div class="tl-heads" id="tlHeads"></div><canvas class="tl-canvas" id="tl" aria-label="Timeline: drag to scrub"></canvas></div></div>
    </div>
    <aside class="inspector" aria-label="Annotation types">
      <div class="insp-tabs" role="tablist" id="itabs"><span class="insp-thumb"></span>
        ${tabs.map((t) => itabBtn(t, false)).join("")}<span class="itab-sep"></span>${planned.map((t) => itabBtn(t, true)).join("")}</div>
      <div class="insp-head" id="inspHead"></div><p class="insp-about" id="inspAbout"></p>
      <div class="insp-body" id="tabBody"></div>
    </aside></div>`;
  $("#actSlam").onclick = () => startClipJob("slam", d.id);
  $("#actRender").onclick = () => startClipJob("render", d.id);
  const dl = $("#actDl"), menu = $("#dlMenu");
  const setMenu = (open) => { menu.dataset.state = open ? "open" : "closed"; dl.setAttribute("aria-expanded", open); };
  dl.onclick = (e) => { e.stopPropagation(); setMenu(menu.dataset.state !== "open"); };
  document.addEventListener("click", (e) => { if (!menu.contains(e.target)) setMenu(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setMenu(false); });
  $("#itabs").querySelectorAll(".itab").forEach((b) => (b.onclick = () => selectTab(d, b.dataset.tab)));
  $("#view").querySelectorAll(".layer-t").forEach((b) => (b.onclick = () => { const k = b.dataset.layer; P.layers[k] = !P.layers[k]; b.setAttribute("aria-pressed", P.layers[k]); drawOverlay(d); }));
  segWire($("#rate"), (v) => { if (P.video) P.video.playbackRate = +v; });
  buildTimelineHeads(d);
  setupPlayer(d);
  selectTab(d, S.tab, true);
}
const itabBtn = (t, planned) => `<button class="itab ${planned ? "planned" : ""}" role="tab" data-tab="${t}" aria-selected="${S.tab === t}" style="--c:${TYPES[t].c}" title="${esc(TYPES[t].name)}${planned ? " (planned)" : ""}" aria-label="${esc(TYPES[t].name)}${planned ? ", planned" : ""}">${ICON[t]}</button>`;
function selectTab(d, tab, instant = false) {
  if (!TYPES[tab]) tab = "overview";
  S.tab = tab;
  const hash = `clip/${encodeURIComponent(d.id)}/${tab}`;
  history.replaceState(null, "", `#/${hash}`);
  S.route = S.rendered = hash;
  const tabsEl = $("#itabs");
  tabsEl.querySelectorAll(".itab").forEach((x) => x.setAttribute("aria-selected", x.dataset.tab === tab));
  placeInspThumb(instant);
  document.querySelectorAll(".tl-head").forEach((h) => h.classList.toggle("sel", h.dataset.type === tab));
  const T = TYPES[tab], planned = !["overview", "review", ...BUILT].includes(tab);
  const have = { actions: d.segments.length > 0, hands: !!d.tracks, scene: !!d.scene.task, slam: !!d.slam, quality: true }[tab];
  $("#inspHead").innerHTML = `<span class="glyph ${planned ? "hollow" : ""}" style="--c:${T.c}">${ICON[tab]}</span><h2>${esc(T.name)}</h2>${planned ? '<span class="tag mute">Planned</span>' : BUILT.includes(tab) ? (have ? '<span class="tag ok">Ready</span>' : '<span class="tag warn">Not computed</span>') : ""}`;
  $("#inspAbout").textContent = T.about || (S.status?.layers || []).find((l) => l.id === tab)?.about || "";
  const body = $("#tabBody");
  body.classList.remove("swap"); if (!instant) { void body.offsetWidth; body.classList.add("swap"); }
  body.scrollTop = 0;
  P.curRow = -2; P.nowK = undefined;
  renderTab(d);
}

function placeInspThumb(instant) {
  const tabsEl = $("#itabs"); if (!tabsEl) return;
  const b = $(`.itab[data-tab="${S.tab}"]`, tabsEl), th = $(".insp-thumb", tabsEl);
  if (instant) th.style.transition = "none";
  th.style.width = `${b.offsetWidth}px`; th.style.transform = `translateX(${b.offsetLeft}px)`;
  th.style.setProperty("--tc", TYPES[S.tab].c); // the selection takes the colour of the type it selects
  if (instant) { void th.offsetWidth; th.style.transition = ""; }
}

// Ambient light: the glow behind the video takes the colours of the frame on screen (left, middle, right),
// sampled at most a few times a second and eased between, like light spilling from a screen.
const AMB = { cv: null, last: 0 };
function updateAmbient(force = false) {
  const vid = P.video, el = $("#ambient");
  if (!vid || !el || vid.readyState < 2) return;
  const now = performance.now();
  if (!force && now - AMB.last < 350) return;
  AMB.last = now;
  if (!AMB.cv) { AMB.cv = document.createElement("canvas"); AMB.cv.width = 3; AMB.cv.height = 1; }
  const ctx = AMB.cv.getContext("2d", { willReadFrequently: true });
  try { ctx.drawImage(vid, 0, 0, 3, 1); } catch (_) { return; }
  const px = ctx.getImageData(0, 0, 3, 1).data;
  [...el.children].forEach((b, i) => { b.style.backgroundColor = `rgb(${px[i * 4]},${px[i * 4 + 1]},${px[i * 4 + 2]})`; });
}

async function startClipJob(kind, clip) {
  try {
    const j = await api("/api/jobs", { method: "POST", body: JSON.stringify({ kind, clip }) });
    S.seenJobs[j.id] = j.status; S.jobs.unshift(j); renderActivity();
    toast(`${j.title} started`);
    location.hash = `#/job/${j.id}`;
  } catch (e) { toast(e.message, "err"); }
}

// ------------------------------------------------------------------ the two clocks
// Every annotation is timed on the pipeline's clock: frame index / fps. The browser plays the file on
// its own clock: each frame's presentation time, which drifts from that wherever the phone dropped
// frames or the recording paused (up to half a minute on some samples). These two functions convert,
// so the overlay always describes the frame on screen and a seek lands on the frame that was asked for.
function makeClock(d) {
  const pts = d.frame_pts, fps = d.meta.fps;
  if (!pts || !pts.length) return { toPipe: (m) => m, toMedia: (t) => t };
  const n = pts.length, iv = 1 / fps, slack = 0.004; // the table is rounded to the millisecond
  const frameAt = (m) => { // the last frame whose presentation time has been reached
    if (m < pts[0] + slack) return 0;
    let lo = 0, hi = n - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (pts[mid] <= m + slack) lo = mid; else hi = mid - 1; }
    return lo;
  };
  return {
    toPipe: (m) => frameAt(m) / fps + 1e-6, // snap to the frame on screen, never ahead of it
    toMedia: (t) => { const k = clamp(Math.round(t * fps), 0, n - 1); return pts[k] + Math.min(slack, iv / 4); },
    frameAt,
  };
}
const mediaTime = (t) => (P.clock ? P.clock.toMedia(t) : t);

// ------------------------------------------------------------------ player and overlay
function setupPlayer(d) {
  const vid = $("#vid");
  P.video = vid; P.fps = d.meta.fps; P.clock = makeClock(d);
  const pp = $("#pp");
  // While playing, draw once per frame the browser actually presents, with that frame's own time.
  // requestAnimationFrame + currentTime can run a frame or more ahead of what is on screen.
  const onFrame = (_, meta) => { // a callback that lands after a pause or seek is stale: those events redraw themselves
    if (!vid || P.video !== vid || vid.paused || vid.seeking) return;
    onTime(d, meta.mediaTime);
    P.vfc = vid.requestVideoFrameCallback(onFrame);
  };
  const tick = () => { onTime(d); P.raf = vid && !vid.paused ? requestAnimationFrame(tick) : 0; };
  const hasVfc = !!vid && "requestVideoFrameCallback" in HTMLVideoElement.prototype;
  if (vid) {
    vid.addEventListener("play", () => {
      pp.innerHTML = ICON.pause; pp.setAttribute("aria-label", "Pause");
      if (hasVfc) P.vfc = vid.requestVideoFrameCallback(onFrame); else { cancelAnimationFrame(P.raf); P.raf = requestAnimationFrame(tick); }
    });
    vid.addEventListener("pause", () => { pp.innerHTML = ICON.play; pp.setAttribute("aria-label", "Play"); onTime(d); });
    vid.addEventListener("seeked", () => onTime(d));
    vid.addEventListener("loadeddata", () => updateAmbient(true));
    vid.addEventListener("loadedmetadata", () => { if (P.t) vid.currentTime = mediaTime(P.t); onTime(d); });
    vid.addEventListener("error", () => { $("#player").insertAdjacentHTML("beforeend", '<div class="novideo" style="position:absolute;inset:0;background:#000"><div><b>This browser cannot play this video\'s format.</b><br>Render the annotated video or open the file in a desktop player.</div></div>'); });
    pp.onclick = () => (vid.paused ? vid.play() : vid.pause());
    $("#fb").onclick = () => stepFrames(-1);
    $("#ff").onclick = () => stepFrames(1);
  }
  // Keyboard actions are frequent, so they never animate.
  document.onkeydown = (e) => {
    if (!vid || $("#sheet") || ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (e.key === " " && document.activeElement?.tagName !== "BUTTON") { e.preventDefault(); vid.paused ? vid.play() : vid.pause(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); step(e.shiftKey ? -5 : -1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); step(e.shiftKey ? 5 : 1); }
    else if (e.key === ",") stepFrames(-1);
    else if (e.key === ".") stepFrames(1);
  };
  // Scrubbing: the playhead follows the pointer 1:1 from the moment it goes down, even outside the canvas.
  const tl = $("#tl");
  const scrubTo = (e) => { const r = tl.getBoundingClientRect(); P.t = clamp((e.clientX - r.left) / r.width, 0, 1) * d.meta.duration_s; if (P.video) P.video.currentTime = mediaTime(P.t); onTime(d); };
  tl.onpointerdown = (e) => { try { tl.setPointerCapture(e.pointerId); } catch (_) {} $(".tip")?.remove(); P.scrub = { wasPlaying: !!P.video && !P.video.paused }; P.video?.pause(); scrubTo(e); };
  tl.onpointermove = (e) => (P.scrub ? scrubTo(e) : tlHover(e, d));
  tl.onpointerup = tl.onpointercancel = () => { if (!P.scrub) return; const again = P.scrub.wasPlaying; P.scrub = null; if (again) P.video.play(); };
  tl.onpointerleave = () => $(".tip")?.remove();
  window.onresize = () => { drawTimeline(d); drawOverlay(d); if (S.tab === "slam") drawMap3d(d); if (["hands", "quality"].includes(S.tab)) drawCharts(d); placeInspThumb(true); };
  onTime(d);
}
function step(dt) { if (P.video) { P.video.pause(); seek(clamp(P.t + dt, 0, S.clip.meta.duration_s)); } }
function stepFrames(n) { if (P.video) { P.video.pause(); seek(clamp(Math.round(P.t * P.fps) + n, 0, S.clip.meta.n_frames - 1) / P.fps); } }
function seek(t) { P.t = t; if (P.video) P.video.currentTime = Math.max(0, mediaTime(t)); else onTime(S.clip); }
function onTime(d, presented) {
  if (P.video && !P.scrub) P.t = P.clock.toPipe(presented ?? P.video.currentTime);
  const tEl = $("#time"); if (tEl) tEl.innerHTML = `${fmtT(P.t)}<span> / ${fmtT(d.meta.duration_s)} · F ${Math.round(P.t * d.meta.fps)}</span>`;
  drawOverlay(d); drawTimeline(d); updateNow(d); markCurrentStep(d); updateAmbient(!P.video || P.video.paused);
  if (S.tab === "hands" || S.tab === "quality") drawCharts(d);
  if (S.tab === "slam" && M.cv) drawMap3d(d);
}
const segAt = (d, t) => d.segments.findIndex((s) => t >= s.start_s && t < s.end_s);

function drawOverlay(d) {
  const vid = P.video, cv = $("#ov");
  if (!vid || !cv) return;
  const { ctx, w, h } = setupCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const vw = vid.videoWidth || d.meta.width, vh = vid.videoHeight || d.meta.height;
  const sc = Math.min(w / vw, h / vh), ox = (w - vw * sc) / 2, oy = (h - vh * sc) / 2, W = vw * sc, H = vh * sc;
  const t = P.t;
  if (P.layers.hands && d.tracks) {
    const i = nearestIndex(d.tracks.t, t);
    for (const side of ["left", "right"]) {
      const k = i >= 0 ? d.tracks[side][i] : null;
      if (!k || Math.abs(d.tracks.t[i] - t) > 0.12) continue;
      const pts = []; for (let j = 0; j < 21; j++) pts.push([ox + k[2 * j] * W, oy + k[2 * j + 1] * H]);
      const interp = d.tracks[`${side}_interp`][i];
      ctx.lineWidth = 2.5; ctx.strokeStyle = COL[side]; ctx.lineCap = "round";
      ctx.beginPath(); for (const [a, b] of EDGES) { ctx.moveTo(...pts[a]); ctx.lineTo(...pts[b]); } ctx.stroke();
      ctx.fillStyle = "#fff"; for (const p of pts) { ctx.beginPath(); ctx.arc(p[0], p[1], 2.3, 0, 7); ctx.fill(); }
      ctx.beginPath(); ctx.arc(pts[0][0], pts[0][1], 11, 0, 7);
      if (interp) { ctx.lineWidth = 2.5; ctx.strokeStyle = COL[side]; ctx.stroke(); } else { ctx.fillStyle = COL[side]; ctx.fill(); }
      ctx.fillStyle = interp ? COL[side] : "#fff"; ctx.font = `600 12px ${FONT}`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(side[0].toUpperCase(), pts[0][0], pts[0][1] + 0.5);
    }
  }
  if (P.layers.events) {
    const recent = d.candidates.filter((c) => t - c.t_s >= 0 && t - c.t_s < 0.5).slice(-2);
    ctx.font = `500 13px ${FONT}`; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    recent.forEach((c, n) => {
      const txt = `${c.id} · ${c.hand || ""} hand ${KIND[c.kind]}`.replace("  ", " ");
      const tw = ctx.measureText(txt).width + 34, x = ox + W - tw - 14, y = oy + 14 + n * 36;
      ctx.globalAlpha = clamp(1 - (t - c.t_s) / 0.6, 0, 1);
      ctx.fillStyle = "rgba(9,11,16,.78)"; roundRect(ctx, x, y, tw, 28, 8); ctx.fill();
      ctx.fillStyle = c.hand ? COL[c.hand] : COL.l2; ctx.beginPath(); ctx.arc(x + 13, y + 14, 4, 0, 7); ctx.fill();
      ctx.fillStyle = "#fff"; ctx.fillText(txt, x + 23, y + 14.5);
      ctx.globalAlpha = 1;
    });
  }
  if (P.layers.caption) {
    const k = segAt(d, t);
    if (k >= 0) {
      const s = d.segments[k];
      const g = ctx.createLinearGradient(0, oy + H - 90, 0, oy + H);
      g.addColorStop(0, "rgba(0,0,0,0)"); g.addColorStop(1, "rgba(0,0,0,.8)");
      ctx.fillStyle = g; ctx.fillRect(ox, oy + H - 90, W, 90);
      const chip = !s.instruction ? "Unlabelled" : s.needs_review ? "Review" : "Accepted";
      ctx.font = `600 11px ${FONT}`; const cw = ctx.measureText(chip).width + 16;
      ctx.fillStyle = !s.instruction ? COL.grey : s.needs_review ? COL.warn : COL.ok; roundRect(ctx, ox + 16, oy + H - 37, cw, 21, 6); ctx.fill();
      ctx.fillStyle = inFill(!s.instruction ? COL.grey : s.needs_review ? COL.warn : COL.ok); ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.fillText(chip, ox + 24, oy + H - 26);
      ctx.font = `600 16px ${FONT}`; ctx.fillStyle = "#fff";
      ctx.fillText(fitText(ctx, `${k + 1}. ${s.instruction || s.label_note || "Not labelled."}`, W - cw - 52), ox + 28 + cw, oy + H - 26);
    }
  }
  if (P.layers.minimap && d.slam) drawMinimap(ctx, d.slam, t, ox + 14, oy + 14, 132);
}
function drawMinimap(ctx, sl, t, x0, y0, size) {
  const i = nearestIndex(sl.t, t);
  const seg = i >= 0 && sl.status[i] ? sl.segment[i] : -1;
  ctx.fillStyle = "rgba(9,11,16,.74)"; roundRect(ctx, x0, y0, size, size, 10); ctx.fill();
  ctx.font = `500 11px ${FONT}`; ctx.fillStyle = COL.l2; ctx.textAlign = "left"; ctx.textBaseline = "top";
  ctx.fillText(seg < 0 ? "3D map · lost" : `Map ${seg} · top view`, x0 + 9, y0 + 8);
  if (seg < 0) return;
  const path = [], pts = [];
  sl.t.forEach((tt, k) => { if (sl.segment[k] === seg && sl.status[k] && sl.position[k][0] != null) path.push([sl.position[k][0], sl.position[k][2], tt]); });
  sl.points.forEach((p, k) => { if (sl.point_segment[k] === seg) pts.push([p[0], p[2]]); });
  const all = path.concat(pts.length > 20 ? pts : []);
  const xs = all.map((p) => p[0]).sort((a, b) => a - b), zs = all.map((p) => p[1]).sort((a, b) => a - b);
  const q = (a, f) => a[Math.floor(f * (a.length - 1))];
  const lx = q(xs, 0.05), hx = q(xs, 0.95), lz = q(zs, 0.05), hz = q(zs, 0.95);
  const s = (size - 34) / Math.max(hx - lx, hz - lz, 1e-6), cx = (lx + hx) / 2, cz = (lz + hz) / 2;
  const P2 = (p) => [x0 + size / 2 + (p[0] - cx) * s, y0 + size / 2 + 10 - (p[1] - cz) * s];
  ctx.fillStyle = "rgba(235,235,245,.4)";
  for (const p of pts) { const [u, v] = P2(p); if (u > x0 + 2 && u < x0 + size - 2 && v > y0 + 22 && v < y0 + size - 2) ctx.fillRect(u, v, 1.2, 1.2); }
  ctx.strokeStyle = COL.map; ctx.lineWidth = 1.8; ctx.beginPath();
  path.filter((p) => p[2] <= t).forEach((p, k) => { const [u, v] = P2(p); k ? ctx.lineTo(u, v) : ctx.moveTo(u, v); }); ctx.stroke();
  const [u, v] = P2([sl.position[i][0], sl.position[i][2]]);
  const fw = sl.forward[i], n = Math.hypot(fw[0], fw[2]) || 1;
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(u, v); ctx.lineTo(u + (fw[0] / n) * 12, v - (fw[2] / n) * 12); ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(u, v, 3, 0, 7); ctx.fill();
}

// ------------------------------------------------------------------ timeline: one lane per annotation type, planned ones dashed
const LANES = [["steps", "Steps", "actions", 24], ["left", "Left hand", "hands", 10], ["right", "Right hand", "hands", 10], ["events", "Hand events", "hands", 14],
  ["quality", "Quality", "quality", 10], ["slam", "3D map", "slam", 10], ["objects", "Objects", "objects", 8, true], ["gaze", "Gaze", "gaze", 8, true], ["audio", "Audio", "audio", 8, true], ["intent", "Intent", "intent", 8, true]];
const RULER = 24, GAP = 10;
const hexA = (hex, a) => `rgba(${parseInt(hex.slice(1, 3), 16)},${parseInt(hex.slice(3, 5), 16)},${parseInt(hex.slice(5, 7), 16)},${a})`;
function tlLayout() { let y = RULER + 4; return LANES.map(([key, label, type, h, planned]) => { const r = { key, label, type, h, planned, y, tint: hexA(planned ? PALETTE[THEME].l3 : TYPES[type].c, planned ? 0 : COL.lane) }; y += h + GAP; return r; }); }
const tlHeight = () => { const L = tlLayout(), last = L.at(-1); return last.y + last.h + 6; };
function buildTimelineHeads() {
  const el = $("#tlHeads");
  el.style.height = `${tlHeight()}px`;
  el.innerHTML = tlLayout().map((l) => {
    const c = l.key === "left" ? COL.left : l.key === "right" ? COL.right : TYPES[l.type].c;
    return `<button class="tl-head ${l.planned ? "planned" : ""}" data-type="${l.type}" style="top:${l.y - GAP / 2}px;height:${l.h + GAP}px;--c:${c}" title="${esc(TYPES[l.type].name)}${l.planned ? " (planned)" : ""}"><span class="dot"></span>${esc(l.label)}</button>`;
  }).join("");
  el.querySelectorAll(".tl-head").forEach((b) => (b.onclick = () => selectTab(S.clip, b.dataset.type)));
}
function drawTimeline(d) {
  const cv = $("#tl"); if (!cv) return;
  const H = tlHeight();
  const { ctx, w } = setupCanvas(cv, H);
  ctx.clearRect(0, 0, w, H);
  const dur = d.meta.duration_s, X = (t) => (t / dur) * w;
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300], tick = steps.find((s) => (s / dur) * w >= 64) || 600;
  ctx.font = `500 10px ${MONO}`; ctx.textBaseline = "middle"; ctx.textAlign = "left";
  for (let t = 0; t <= dur + 1e-6; t += tick) {
    const x = Math.round(X(t)) + 0.5;
    ctx.fillStyle = COL.grid; ctx.fillRect(x, RULER, 1, H - RULER);
    ctx.fillStyle = COL.l4; ctx.fillRect(x, RULER - 6, 1, 6);
    if (x < w - 30) { ctx.fillStyle = COL.l3; ctx.fillText(fmtT(t).replace(/\.0$/, ""), x + 4, RULER - 12); }
  }
  const L = Object.fromEntries(tlLayout().map((l) => [l.key, l]));
  for (const l of Object.values(L)) {
    if (l.planned) { ctx.strokeStyle = COL.plannedLine; ctx.setLineDash([3, 4]); roundRect(ctx, 0.5, l.y + 0.5, w - 1, l.h - 1, 4); ctx.stroke(); ctx.setLineDash([]); }
    else { ctx.fillStyle = l.tint; roundRect(ctx, 0, l.y, w, l.h, Math.min(5, l.h / 2)); ctx.fill(); }
  }
  const s0 = L.steps;
  d.segments.forEach((s, k) => {
    ctx.fillStyle = !s.instruction ? COL.grey : s.needs_review ? COL.warn : COL.ok;
    const x0 = X(s.start_s), x1 = Math.max(x0 + 2, X(s.end_s) - 1.5);
    roundRect(ctx, x0, s0.y, x1 - x0, s0.h, 5); ctx.fill();
    if (k === P.sel) { ctx.strokeStyle = COL.l1; ctx.lineWidth = 1.5; ctx.stroke(); }
    if (x1 - x0 > 18) { ctx.fillStyle = inFill(ctx.fillStyle); ctx.font = `600 10.5px ${FONT}`; ctx.textAlign = "center"; ctx.fillText(k + 1, (x0 + x1) / 2, s0.y + s0.h / 2 + 0.5); }
  });
  if (d.signals) for (const side of ["left", "right"]) {
    const l = L[side], vis = d.signals[`${side}_visible`], ts = d.signals.t;
    ctx.fillStyle = COL[side];
    let a = -1;
    for (let i = 0; i <= vis.length; i++) {
      if (i < vis.length && vis[i]) { if (a < 0) a = i; }
      else if (a >= 0) { const x0 = X(ts[a]), x1 = X(i < ts.length ? ts[i] : dur); ctx.fillRect(x0, l.y + 1, Math.max(1, x1 - x0), l.h - 2); a = -1; }
    }
  }
  const ev = L.events;
  for (const c of d.candidates) { ctx.fillStyle = c.hand ? COL[c.hand] : COL.l3; const big = c.kind === "grasp" || c.kind === "release"; ctx.fillRect(X(c.t_s) - 0.5, ev.y + (big ? 1 : 4), 1.5, big ? ev.h - 2 : ev.h - 8); }
  const qu = L.quality;
  ctx.fillStyle = COL.quality; for (const u of d.unusable) { roundRect(ctx, X(u.start_s), qu.y, Math.max(3, X(u.end_s) - X(u.start_s)), qu.h, 3); ctx.fill(); }
  const sm = L.slam;
  if (d.slam) {
    const sl = d.slam; let a = -1;
    for (let i = 0; i <= sl.t.length; i++) {
      const same = i < sl.t.length && sl.status[i] && a >= 0 && sl.segment[i] === sl.segment[a];
      if (a >= 0 && !same) { ctx.fillStyle = sl.segment[a] % 2 ? COL.map2 : COL.map; ctx.fillRect(X(sl.t[a]), sm.y + 1, Math.max(1, X(sl.t[Math.min(i, sl.t.length - 1)]) - X(sl.t[a]) - 1), sm.h - 2); a = -1; }
      if (i < sl.t.length && sl.status[i] && a < 0) a = i;
    }
  } else { ctx.fillStyle = COL.l4; ctx.font = `500 10.5px ${FONT}`; ctx.textAlign = "left"; ctx.fillText("not mapped yet", 8, sm.y + sm.h / 2 + 0.5); }
  const cx = Math.round(X(P.t)) + 0.5;
  ctx.fillStyle = COL.l1; ctx.fillRect(cx - 0.75, RULER - 2, 1.5, H - RULER + 2); // the playhead is ink, like the text
  roundRect(ctx, cx - 5, RULER - 15, 10, 13, 3); ctx.fill();
}
function tlHover(e, d) {
  const cv = $("#tl"), r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  $(".tip")?.remove();
  const t = clamp(x / r.width, 0, 1) * d.meta.duration_s;
  const lane = tlLayout().find((l) => y >= l.y - GAP / 2 && y <= l.y + l.h + GAP / 2);
  let text = fmtT(t);
  const key = lane?.key;
  if (key === "steps") { const k = segAt(d, t); if (k >= 0) { const s = d.segments[k]; text = `Step ${k + 1} · ${s.instruction || "unlabelled"} · ${s.needs_review ? "review" : "accepted"} (${s.confidence.toFixed(2)})`; } else text += " · no step"; }
  else if (key === "events") { const c = d.candidates.reduce((b, c) => (Math.abs(c.t_s - t) < Math.abs((b?.t_s ?? 1e9) - t) ? c : b), null); if (c && (Math.abs(c.t_s - t) * r.width) / d.meta.duration_s < 6) text = `${c.id} · ${fmtT(c.t_s)} · ${c.hand || ""} hand ${KIND[c.kind]}`; }
  else if (key === "quality") { const u = d.unusable.find((u) => t >= u.start_s && t < u.end_s); text += u ? ` · unusable: ${u.reason}` : " · usable"; }
  else if (key === "slam" && d.slam) { const i = nearestIndex(d.slam.t, t); text += d.slam.status[i] ? ` · located in map ${d.slam.segment[i]}` : " · not located"; }
  else if ((key === "left" || key === "right") && d.signals) { const i = nearestIndex(d.signals.t, t); text += ` · ${key} hand ${d.signals[`${key}_visible`][i] ? "tracked" : "not tracked"}`; }
  else if (lane?.planned) text = `${TYPES[lane.type].name}: planned, not computed yet`;
  const tip = document.createElement("div"); tip.className = "tip"; tip.textContent = text;
  tip.style.left = `${Math.min(e.clientX + 12, innerWidth - 350)}px`; tip.style.top = `${e.clientY + 16}px`;
  document.body.append(tip);
}

// ------------------------------------------------------------------ inspector bodies, one per annotation type
function renderTab(d) {
  const b = $("#tabBody"); if (!b) return;
  M.cv = null; cancelAnimationFrame(M.raf);
  const t = S.tab;
  if (t === "overview") return tabOverview(d, b);
  if (t === "actions") return tabActions(d, b);
  if (t === "hands") return tabHands(d, b);
  if (t === "scene") return tabScene(d, b);
  if (t === "slam") return tabSlam(d, b);
  if (t === "quality") return tabQuality(d, b);
  if (t === "review") return tabReview(d, b);
  b.innerHTML = `<div class="planned-note"><span class="glyph hollow" style="--c:${TYPES[t].c}">${ICON[t]}</span><h3>Not computed yet</h3>
    <p>When it is, ${esc(TYPES[t].name.toLowerCase())} gets its own lane on the timeline (dashed below for now), its own layer on the video and its own tables.</p></div>`;
}
function tabOverview(d, b) {
  const s = d.stats, segs = d.segments;
  const acc = segs.filter((x) => !x.needs_review).length;
  const cost = d.cost.filter((c) => c.calls || c.cached_calls);
  const have = { actions: segs.length > 0, hands: !!d.tracks, scene: !!d.scene.task, slam: !!d.slam, quality: true };
  const note = { actions: `${segs.length} steps, ${acc} accepted`, hands: `${pct(s.hand_visible_frac?.left)} left · ${pct(s.hand_visible_frac?.right)} right`, scene: d.scene.environment || "not described",
    slam: d.slam ? `${pct(d.slam.stats.tracked_frac)} of frames located` : "not mapped yet", quality: d.unusable.length ? `${d.unusable.length} unusable span${d.unusable.length > 1 ? "s" : ""}` : "all usable" };
  b.innerHTML = `<div class="metrics">
      <div><b>${segs.length}</b><span>steps</span></div><div><b style="color:${COL.ok}">${segs.length ? pct(acc / segs.length) : "–"}</b><span>accepted without review</span></div>
      <div><b>${pct(s.hand_visible_frac?.left)} · ${pct(s.hand_visible_frac?.right)}</b><span>hands tracked, left · right</span></div><div><b>${usd(s.usd)}</b><span>model cost</span></div></div>
    <div class="box"><div class="box-h"><span>Annotation types</span></div><div style="padding:4px 0">
      ${(S.status?.layers || []).map((l) => {
        const T = TYPES[l.id], planned = l.status === "planned";
        const tag = planned ? '<span class="tag mute">Planned</span>' : have[l.id] ? '<span class="tag ok">Ready</span>' : '<span class="tag warn">Not computed</span>';
        return `<button class="row" style="--inset:46px;min-height:40px;padding:7px 12px" data-go="${l.id}"><span class="glyph ${planned ? "hollow" : ""}" style="--c:${T.c};width:24px;height:24px">${ICON[l.id]}</span>
          <span style="min-width:0"><div class="t">${esc(T.name)}</div><div class="s">${esc(planned ? "on the roadmap" : note[l.id])}</div></span>${tag}</button>`;
      }).join("")}</div></div>
    <div class="box"><div class="box-h"><span>How this clip was made</span></div><dl class="kv" style="grid-template-columns:100px 1fr;font-size:12px">
      <dt>Pipeline</dt><dd>version ${esc(d.pipeline_version)}</dd><dt>Hand tracker</dt><dd>${esc(d.hand_backend)}</dd>
      <dt>Events</dt><dd>${s.events ?? "–"} measured, ${s.candidates ?? "–"} kept</dd><dt>Boundaries</dt><dd>${s.boundaries_frame_exact ?? 0} of ${s.boundaries_measured ?? 0} exact to the frame</dd>
      <dt>2nd opinions</dt><dd>${s.escalated ?? 0} relabelled, ${s.dropped_by_strong_model ?? 0} dropped</dd>
      <dt>Model calls</dt><dd>${cost.length ? cost.map((c) => `${esc(c.stage)}: ${c.calls} live, ${c.cached_calls} cached`).join("<br>") : "none (labelling off)"}</dd>
      ${(s.notes || []).length ? `<dt>Notes</dt><dd class="l3">${s.notes.map((n) => esc(plainNote(n))).join("<br>")}</dd>` : ""}</dl></div>`;
  b.querySelectorAll("[data-go]").forEach((x) => (x.onclick = () => selectTab(d, x.dataset.go)));
}
function tabActions(d, b) {
  const segs = d.segments;
  const n = { all: segs.length, accepted: segs.filter((s) => !s.needs_review).length, review: segs.filter((s) => s.needs_review).length };
  b.innerHTML = `<div class="box now" id="nowPanel"></div>
    <div class="filters">${segHtml("stepF", [["all", `All ${n.all}`], ["accepted", `Accepted ${n.accepted}`], ["review", `Review ${n.review}`]], P.filter, "sm")}</div>
    <div class="steps" id="stepRows"></div>`;
  const draw = () => {
    const rows = segs.map((s, k) => ({ s, k })).filter(({ s }) => P.filter === "all" || (P.filter === "accepted" ? !s.needs_review : s.needs_review));
    $("#stepRows").innerHTML = rows.length ? rows.map(({ s, k }) => {
      const h = Object.fromEntries((s.hand_actions || []).map((x) => [x.side, x]));
      return `<button class="step ${k === P.sel ? "open" : ""}" data-k="${k}"><span class="no">${k + 1}</span><span class="tx">${esc(s.instruction || s.label_note || "Not labelled")}</span>
        <span class="st"><span class="dot" style="--c:${!s.instruction ? COL.grey : s.needs_review ? COL.warn : COL.ok}"></span></span>
        <span class="tm">${fmtT(s.start_s)} – ${fmtT(s.end_s)} · ${s.confidence.toFixed(2)}</span>
        ${k === P.sel ? `<span class="step-more"><span class="hands2">${["left", "right"].map((side) => `<span class="hand" style="--c:${COL[side]}"><div class="w">${side}</div><div class="v">${esc(h[side]?.verb || "–")}</div><div class="o">${esc(h[side]?.object || "")}</div></span>`).join("")}</span>
          <span class="checks">${s.checks.map((c) => `<span class="check ${c.status}"><span class="dot"></span><span><span class="cap">${esc(c.name.replace(/_/g, " "))}</span>${c.detail ? `<div class="d">${esc(c.detail)}</div>` : ""}</span></span>`).join("")}</span>
          <span class="l3" style="font-size:11px">Frames ${s.start_frame}–${s.end_frame} · ${esc(s.boundary_source)} boundaries · ${esc(s.labeler_model || "no model")}${s.escalated ? " · second opinion" : ""}</span></span>` : ""}</button>`;
    }).join("") : `<div class="l3" style="padding:16px 10px">No steps here.</div>`;
    $("#stepRows").querySelectorAll(".step").forEach((r) => (r.onclick = () => { const k = +r.dataset.k; P.sel = P.sel === k ? -1 : k; seek(segs[k].start_s + 0.01); draw(); P.curRow = -2; markCurrentStep(d); drawTimeline(d); }));
  };
  segWire($("#stepF"), (v) => { P.filter = v; draw(); P.curRow = -2; markCurrentStep(d); });
  draw();
  P.nowK = undefined; updateNow(d); markCurrentStep(d);
}
function markCurrentStep(d) {
  const box = $("#stepRows"); if (!box) return;
  const k = segAt(d, P.t);
  if (k === P.curRow) return;
  P.curRow = k;
  box.querySelectorAll(".step.current").forEach((r) => r.classList.remove("current"));
  const row = $(`.step[data-k="${k}"]`, box); if (!row) return;
  row.classList.add("current");
  const body = $("#tabBody"); // follow playback inside the inspector only, never by scrolling the page
  if (P.video && !P.video.paused && body.scrollHeight > body.clientHeight) {
    const top = row.offsetTop - body.offsetTop, bot = top + row.offsetHeight;
    if (top < body.scrollTop || bot > body.scrollTop + body.clientHeight) body.scrollTo({ top: top - 80, behavior: reduced() ? "auto" : "smooth" });
  }
}
function updateNow(d) {
  const el = $("#nowPanel"); if (!el) return;
  const k = segAt(d, P.t);
  if (k === P.nowK && el.childElementCount) return;
  P.nowK = k;
  if (k < 0) {
    const next = d.segments.find((s) => s.start_s > P.t);
    el.innerHTML = `<div class="lbl"><span>Now</span></div><div class="ins none">No step at this moment</div>${next ? `<button class="btn btn-sm" id="toNext" style="justify-self:start">Next step at ${fmtT(next.start_s)}</button>` : ""}`;
    if (next) $("#toNext").onclick = () => seek(next.start_s + 0.01);
    return;
  }
  const s = d.segments[k];
  const hands = Object.fromEntries((s.hand_actions || []).map((h) => [h.side, h]));
  const checks = [...s.checks].sort((a, b) => ({ fail: 0, warn: 1, pass: 2 }[a.status] - { fail: 0, warn: 1, pass: 2 }[b.status]));
  el.innerHTML = `<div class="lbl"><span>Now · step ${k + 1} of ${d.segments.length}</span>${statusTag(s)}</div>
    <div class="ins ${s.instruction ? "" : "none"}">${esc(s.instruction || s.label_note || "Not labelled")}</div>
    <div class="hands2">${["left", "right"].map((side) => `<div class="hand" style="--c:${COL[side]}"><div class="w">${side}</div><div class="v">${esc(hands[side]?.verb || "–")}</div><div class="o">${esc(hands[side]?.object || "")}</div></div>`).join("")}</div>
    <div class="lbl"><span>Confidence</span>${confHtml(s.confidence)}</div>
    <div class="checks">${checks.filter((c) => c.status !== "pass").map((c) => `<div class="check ${c.status}"><span class="dot"></span><span><span class="cap">${esc(c.name.replace(/_/g, " "))}</span>${c.detail ? `<div class="d">${esc(c.detail)}</div>` : ""}</span></div>`).join("")
      || `<div class="check pass"><span class="dot"></span><span>All ${checks.length} checks passed</span></div>`}</div>`;
}
function tabHands(d, b) {
  const s = d.stats;
  b.innerHTML = `<div class="metrics">
      <div><b style="color:${COL.left}">${pct(s.hand_visible_frac?.left)}</b><span>left hand tracked</span></div><div><b style="color:${COL.right}">${pct(s.hand_visible_frac?.right)}</b><span>right hand tracked</span></div>
      <div><b>${pct(s.left_is_left_of_right_frac)}</b><span>left/right consistent</span></div><div><b>${pct(s.hand_interpolated_frac?.left, 1)} · ${pct(s.hand_interpolated_frac?.right, 1)}</b><span>filled in between sightings</span></div></div>
    ${d.signals ? `<div class="box"><div class="box-h"><span>Finger opening</span><span class="legend"><span style="--c:${COL.left}"><i></i>Left</span><span style="--c:${COL.right}"><i></i>Right</span></span></div>
        <div class="chart"><canvas id="chA"></canvas></div><p class="l3" style="font-size:11.5px;padding:0 12px 12px">0.7 is about a fist, 1.8 a spread hand. A fast drop is a grasp; a fast rise is a release.</p></div>
      <div class="box"><div class="box-h"><span>Hand speed, head movement removed</span><span class="legend"><span style="--c:${COL.left}"><i></i>L</span><span style="--c:${COL.right}"><i></i>R</span><span style="--c:${COL.l3}"><i></i>Camera</span></span></div><div class="chart"><canvas id="chS"></canvas></div></div>`
      : `<div class="l3">The clip's perception file is missing.</div>`}
    <p class="l3" style="font-size:11.5px">21 keypoints per hand on every frame · ${esc(d.hand_backend)}. Click a chart to jump there.</p>`;
  drawCharts(d);
}
function tabScene(d, b) {
  const sc = d.scene;
  b.innerHTML = sc.task || sc.description ? `<div class="box"><p class="quote">${esc(sc.description || sc.task)}</p>
      <dl class="kv" style="grid-template-columns:96px 1fr;padding-top:0;font-size:12px"><dt>Environment</dt><dd>${esc(sc.environment || "–")}</dd><dt>Workstation</dt><dd>${esc(sc.venue || "–")}</dd><dt>Task</dt><dd>${esc(sc.task || "–")}</dd></dl></div>
    <div class="box"><div class="box-h"><span>Objects in use</span><span>${(sc.objects || []).length}</span></div><div class="chips">${(sc.objects || []).map((o) => `<span class="chip">${esc(o)}</span>`).join("") || '<span class="l3">None listed</span>'}</div></div>
    <div class="box"><div class="box-h"><span>Privacy flags</span></div><div class="chips">${(sc.pii_flags || []).map((o) => `<span class="chip warn">${esc(o.replace(/_/g, " "))}</span>`).join("") || '<span class="l3">Nothing flagged</span>'}</div></div>`
    : `<div class="planned-note"><span class="glyph" style="--c:${TYPES.scene.c}">${ICON.scene}</span><h3>No scene description</h3><p>The scene is described by Gemini, and this clip was run with labelling off.</p><a class="btn" href="#/new">New run</a></div>`;
}
function tabQuality(d, b) {
  b.innerHTML = `<div class="box"><div class="box-h"><span>Unusable footage</span><span>never sent to a model</span></div><div style="padding:4px 0">
      ${d.unusable.length ? d.unusable.map((u, i) => `<button class="row" style="min-height:36px;padding:6px 12px" data-i="${i}"><span class="dot" style="--c:${COL.quality}"></span><span class="t cap">${esc(u.reason.replace(/_/g, " "))}</span>
        <span class="end mono">${fmtT(u.start_s)} – ${fmtT(u.end_s)}</span></button>`).join("") : '<div class="l3" style="padding:8px 12px 10px">All footage is usable.</div>'}</div></div>
    ${d.signals ? `<div class="box"><div class="box-h"><span>Brightness and sharpness</span><span class="legend"><span style="--c:${COL.quality}"><i></i>Brightness</span><span style="--c:${COL.l2}"><i></i>Sharpness</span></span></div><div class="chart"><canvas id="chQ"></canvas></div></div>` : ""}
    <div class="box"><div class="box-h"><span>What the gate checks</span></div><dl class="kv" style="grid-template-columns:80px 1fr;font-size:12px">
      <dt>Dark</dt><dd>brightness below 22 of 255</dd><dt>Blurred</dt><dd>sharpness (Laplacian variance) below 12</dd><dt>Frozen</dt><dd>almost no change between frames</dd><dt>Blocked</dt><dd>very little contrast, a covered lens</dd><dt>Not worn</dt><dd>no hands and a still camera for 20 s</dd></dl></div>`;
  b.querySelectorAll("[data-i]").forEach((r) => (r.onclick = () => seek(d.unusable[+r.dataset.i].start_s)));
  drawCharts(d);
}
function tabReview(d, b) {
  const items = d.segments.map((s, k) => ({ s, k })).filter(({ s }) => s.needs_review);
  b.innerHTML = items.length ? `<div class="box" style="padding:4px 0">${items.map(({ s, k }) => `<button class="row" style="--inset:46px;align-items:start" data-k="${k}">
      <span class="mono l3" style="width:22px;padding-top:1px">${k + 1}</span>
      <span style="min-width:0"><div class="t" style="white-space:normal">${esc(s.instruction || s.label_note || "Not labelled")}</div><div class="s">${fmtT(s.start_s)} – ${fmtT(s.end_s)} · confidence ${s.confidence.toFixed(2)}</div>
        <div class="checks" style="margin-top:6px">${s.checks.filter((c) => c.status !== "pass").map((c) => `<div class="check ${c.status}"><span class="dot"></span><span><span class="cap">${esc(c.name.replace(/_/g, " "))}</span>${c.detail ? `<div class="d">${esc(c.detail)}</div>` : ""}</span></div>`).join("") || '<div class="check warn"><span class="dot"></span><span>Low overall confidence</span></div>'}</div></span>
      <span class="end" style="padding-top:1px">${ICON.play}</span></button>`).join("")}</div>`
    : `<div class="planned-note"><span class="glyph" style="--c:${COL.ok}">${ICON.check}</span><h3>Nothing to review</h3><p>Every step passed its checks.</p></div>`;
  b.querySelectorAll("[data-k]").forEach((x) => (x.onclick = () => { const k = +x.dataset.k; P.sel = k; seek(d.segments[k].start_s + 0.01); P.video?.play(); }));
}

// ------------------------------------------------------------------ charts
function drawCharts(d) {
  if (!d.signals) return;
  const g = d.signals;
  if ($("#chA")) lineChart($("#chA"), g.t, [{ v: g.left_aperture, c: COL.left }, { v: g.right_aperture, c: COL.right }], d, { lo: 0, hi: 2.4, ticks: [0.7, 1.8] });
  if ($("#chS")) lineChart($("#chS"), g.t, [{ v: g.camera_speed, c: COL.l3, w: 1 }, { v: g.left_speed, c: COL.left }, { v: g.right_speed, c: COL.right }], d, { lo: 0, hi: 2.5 });
  if ($("#chQ")) lineChart($("#chQ"), g.t, [{ v: g.sharpness, c: COL.l2, w: 1.2, scale: Math.max(60, ...g.sharpness.filter((x) => x != null).slice(0, 4000)) }, { v: g.brightness, c: COL.quality, scale: 255 }], d, { lo: 0, hi: 1 });
}
function lineChart(cv, t, series, d, o) {
  const { ctx, w, h } = setupCanvas(cv, 120);
  ctx.clearRect(0, 0, w, h);
  const L = 26, R = 4, T = 6, B = 16, dur = d.meta.duration_s;
  const X = (x) => L + (x / dur) * (w - L - R), Y = (y) => T + (1 - (y - o.lo) / (o.hi - o.lo)) * (h - T - B);
  ctx.font = `500 9.5px ${MONO}`; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const y of [o.lo, (o.lo + o.hi) / 2, o.hi]) { ctx.fillStyle = COL.grid; ctx.fillRect(L, Math.round(Y(y)), w - L - R, 1); ctx.fillStyle = COL.l4; ctx.fillText(+y.toFixed(1), L - 5, Y(y)); }
  for (const y of o.ticks || []) { ctx.setLineDash([3, 3]); ctx.strokeStyle = COL.plannedLine; ctx.beginPath(); ctx.moveTo(L, Y(y)); ctx.lineTo(w - R, Y(y)); ctx.stroke(); ctx.setLineDash([]); }
  ctx.fillStyle = hexA(COL.quality, 0.12); for (const u of d.unusable) ctx.fillRect(X(u.start_s), T, X(u.end_s) - X(u.start_s), h - T - B);
  for (const s of series) {
    ctx.strokeStyle = s.c; ctx.lineWidth = s.w || 1.4; ctx.lineJoin = "round"; ctx.beginPath(); let pen = false;
    for (let i = 0; i < t.length; i++) {
      let v = s.v[i]; if (v == null) { pen = false; continue; }
      if (s.scale) v = v / s.scale;
      v = clamp(v, o.lo, o.hi);
      pen ? ctx.lineTo(X(t[i]), Y(v)) : ctx.moveTo(X(t[i]), Y(v)); pen = true;
    }
    ctx.stroke();
  }
  ctx.fillStyle = COL.l1; ctx.fillRect(Math.round(X(P.t)) - 0.5, T, 1.5, h - T - B);
  ctx.fillStyle = COL.l4; ctx.textAlign = "left"; ctx.fillText("0:00", L, h - 6); ctx.textAlign = "right"; ctx.fillText(fmtT(dur), w - R, h - 6);
  cv.onclick = (e) => { const r = cv.getBoundingClientRect(); const x = e.clientX - r.left; if (x > L) seek(((x - L) / (r.width - L - R)) * dur); };
}

// ------------------------------------------------------------------ 3D map: direct manipulation with momentum
const M = { cv: null, yaw: -0.6, pitch: 0.55, zoom: 1, seg: null, raf: 0, vy: 0, vp: 0 };
const PITCH = 1.4;
const rubber = (over, dim = 1.2, c = 0.55) => (over * dim * c) / (dim + c * Math.abs(over)); // resist past the limit instead of stopping dead
function tabSlam(d, b) {
  if (!d.slam) {
    b.innerHTML = `<div class="planned-note"><span class="glyph" style="--c:${TYPES.slam.c}">${ICON.slam}</span><h3>No 3D map yet</h3><p>Mapping recovers the camera's path and a sparse point map of the scene, with the hands masked out. It takes a few minutes.</p>
      <button class="btn btn-primary" id="mapNow" ${d.job ? "disabled" : ""}>Map the scene</button></div>`;
    $("#mapNow").onclick = () => startClipJob("slam", d.id);
    return;
  }
  const st = d.slam.stats, sl = d.slam;
  const sizes = {}; sl.segment.forEach((g, i) => { if (g >= 0 && sl.status[i]) sizes[g] = (sizes[g] || 0) + 1; });
  const segIds = Object.keys(sizes).map(Number).sort((a, b) => sizes[b] - sizes[a]);
  if (M.seg == null || !(M.seg in sizes)) M.seg = segIds[0];
  const scale = st.scale || {};
  b.innerHTML = `<div class="metrics">
      <div><b style="color:${COL.map}">${pct(st.tracked_frac)}</b><span>frames located</span></div><div><b>${st.segments}</b><span>separate maps · largest ${pct(st.largest_segment_frac)}</span></div>
      <div><b>${st.map_points.toLocaleString()}</b><span>map points · ${st.keyframes} keyframes</span></div><div><b>${st.reprojection_median_px ?? "–"} px</b><span>median reprojection</span></div></div>
    <div class="filters"><select id="segSel" class="field" aria-label="Map">${segIds.map((g) => `<option value="${g}" ${g === M.seg ? "selected" : ""}>Map ${g} · ${sizes[g]} frames${scale[g] ? " · metres" : ""}</option>`).join("")}</select>
      <button class="btn btn-sm" id="mapNowSeg">Map at playhead</button></div>
    <div class="map3d"><canvas id="m3"></canvas><div class="hud">Drag to turn · flick to spin · scroll to zoom</div><div class="hud-r" id="m3info"></div></div>
    <p class="l3" style="font-size:11.5px">One camera cannot measure distance, so each map has its own units unless the wearer's hand size gave a consistent metric scale (${Object.keys(scale).length} map${Object.keys(scale).length === 1 ? "" : "s"} here). Fast head turns or plain surfaces start a new map.</p>`;
  $("#segSel").onchange = (e) => { M.seg = +e.target.value; drawMap3d(d); };
  $("#mapNowSeg").onclick = () => { const i = nearestIndex(sl.t, P.t); if (sl.status[i]) { M.seg = sl.segment[i]; $("#segSel").value = M.seg; drawMap3d(d); } else toast("The camera is not located at this moment"); };
  const cv = (M.cv = $("#m3"));
  let drag = null;
  cv.onpointerdown = (e) => { // grab it mid-spin: start from where it is now, not where it was heading
    cancelAnimationFrame(M.raf);
    try { cv.setPointerCapture(e.pointerId); } catch (_) {} cv.classList.add("dragging");
    drag = { x: e.clientX, y: e.clientY, yaw: M.yaw, pitch: M.pitch, hist: [[e.clientX, e.clientY, performance.now()]] };
  };
  cv.onpointermove = (e) => {
    if (!drag) return;
    M.yaw = drag.yaw + (e.clientX - drag.x) * 0.008;
    const p = drag.pitch + (e.clientY - drag.y) * 0.008;
    M.pitch = Math.abs(p) > PITCH ? Math.sign(p) * (PITCH + rubber(Math.abs(p) - PITCH)) : p;
    drag.hist.push([e.clientX, e.clientY, performance.now()]); if (drag.hist.length > 6) drag.hist.shift();
    drawMap3d(d);
  };
  cv.onpointerup = cv.onpointercancel = () => {
    if (!drag) return;
    cv.classList.remove("dragging");
    const h = drag.hist, a = h[0], z = h.at(-1), dt = Math.max(1, z[2] - a[2]);
    const fresh = performance.now() - z[2] < 80; // a pause before letting go means no flick
    M.vy = fresh ? ((z[0] - a[0]) / dt) * 0.008 : 0; M.vp = fresh ? ((z[1] - a[1]) / dt) * 0.008 : 0;
    drag = null;
    if (reduced()) { M.vy = M.vp = 0; M.pitch = clamp(M.pitch, -PITCH, PITCH); drawMap3d(d); return; }
    let last = performance.now();
    const coast = (now) => { // momentum that decays like a scroll, and a soft return when tilted past the limit
      const dt = Math.min(32, now - last); last = now;
      M.yaw += M.vy * dt; M.pitch += M.vp * dt;
      const k = Math.pow(0.996, dt); M.vy *= k; M.vp *= k;
      if (Math.abs(M.pitch) > PITCH) { M.vp *= 0.6; M.pitch += (Math.sign(M.pitch) * PITCH - M.pitch) * (1 - Math.pow(0.985, dt)); }
      drawMap3d(d);
      if (Math.abs(M.vy) > 2e-5 || Math.abs(M.vp) > 2e-5 || Math.abs(M.pitch) > PITCH + 1e-3) M.raf = requestAnimationFrame(coast);
    };
    M.raf = requestAnimationFrame(coast);
  };
  cv.onwheel = (e) => { e.preventDefault(); M.zoom = clamp(M.zoom * (e.deltaY < 0 ? 1.1 : 0.91), 0.3, 6); drawMap3d(d); };
  drawMap3d(d);
}
function drawMap3d(d) {
  if (!M.cv || !d.slam) return;
  const sl = d.slam, { ctx, w, h } = setupCanvas(M.cv, M.cv.clientHeight || 300);
  ctx.clearRect(0, 0, w, h);
  const pts = [], cols = [], path = [];
  sl.points.forEach((p, k) => { if (sl.point_segment[k] === M.seg) { pts.push(p); cols.push(sl.colors[k]); } });
  sl.t.forEach((t, k) => { if (sl.segment[k] === M.seg && sl.status[k] && sl.position[k][0] != null) path.push([...sl.position[k], t, k]); });
  if (!path.length) return;
  const all = pts.length > 20 ? pts : path;
  const med = [0, 1, 2].map((a) => { const v = all.map((p) => p[a]).sort((x, y) => x - y); return v[Math.floor(v.length / 2)]; });
  const spread = Math.max(...[0, 1, 2].map((a) => { const v = all.map((p) => p[a]).sort((x, y) => x - y); return v[Math.floor(0.9 * (v.length - 1))] - v[Math.floor(0.1 * (v.length - 1))]; }), 1e-6);
  const cy = Math.cos(M.yaw), sy = Math.sin(M.yaw), cp = Math.cos(M.pitch), sp = Math.sin(M.pitch);
  const f = (Math.min(w, h) * 0.42 * M.zoom) / spread;
  const proj = (p) => { // world (x right, y down, z forward) -> screen, orbiting the map's middle
    const x = p[0] - med[0], y = p[1] - med[1], z = p[2] - med[2];
    const x1 = cy * x + sy * z, z1 = -sy * x + cy * z;
    const y2 = cp * y - sp * z1, z2 = sp * y + cp * z1;
    return [w / 2 + x1 * f, h / 2 + y2 * f, z2];
  };
  const P3 = pts.map(proj).map((q, k) => [...q, k]).sort((a, b) => b[2] - a[2]);
  for (const [u, v, , k] of P3) { if (u < 0 || v < 0 || u > w || v > h) continue; const c = cols[k]; ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`; ctx.fillRect(u - 1, v - 1, 2, 2); }
  ctx.strokeStyle = COL.map; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.beginPath();
  path.forEach((p, k) => { const [u, v] = proj(p); k ? ctx.lineTo(u, v) : ctx.moveTo(u, v); }); ctx.stroke();
  const i = nearestIndex(sl.t, P.t);
  if (sl.status[i] && sl.segment[i] === M.seg) {
    const c = proj(sl.position[i]), fw = sl.forward[i];
    const tip = proj([sl.position[i][0] + fw[0] * spread * 0.08, sl.position[i][1] + fw[1] * spread * 0.08, sl.position[i][2] + fw[2] * spread * 0.08]);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(tip[0], tip[1]); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(c[0], c[1], 4.5, 0, 7); ctx.fill();
  }
  const info = $("#m3info"); if (info) info.textContent = `${pts.length.toLocaleString()} pts · ${path.length} poses`;
}

// ------------------------------------------------------------------ boot
function setTheme(choice) { // "auto" follows the system
  store.set("theme", choice === "auto" ? "" : choice);
  applyTheme();
  renderSidebar.sig = null; renderSidebar();
  if (S.rendered !== undefined) render(S.rendered, true);
}
async function boot() {
  applyTheme();
  document.querySelectorAll("#theme button").forEach((b) => (b.onclick = () => setTheme(b.dataset.t)));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (!store.get("theme")) setTheme("auto"); });
  try {
    S.status = await api("/api/status");
    const k = S.status.gemini_keys;
    $("#keyStatus").innerHTML = `<span class="dot" style="--c:${k ? COL.ok : COL.warn}"></span><span>${k ? `Gemini · ${k} key${k > 1 ? "s" : ""}` : "Gemini · no key, labelling off"}</span>`;
    $("#keyStatus").title = "Gemini API keys found in .env or the environment";
    await refreshClips();
    S.jobs = await api("/api/jobs");
    S.jobs.forEach((j) => (S.seenJobs[j.id] = j.status));
  } catch (e) { toast(`Cannot reach the studio server: ${e.message}`, "err"); }
  renderActivity();
  addEventListener("hashchange", route);
  route();
  pollJobs();
}
boot();

// The run's notes, in plain words where a note is about Gemini's request budget.
function plainNote(n) {
  const m = n.match(/^(\d+) optional model calls .*request budget of (\d+) reached/);
  if (m) return `${m[1]} second-opinion request${m[1] === "1" ? " was" : "s were"} not sent to Gemini: this run's budget of ${m[2]} live requests was used up, so those flagged steps kept their first label. Raise vlm.max_requests or run the clip again.`;
  return n.replace(/^chunk \d+ \(([\d.]+)-([\d.]+)s\): no VLM configured.*/, "$1–$2 s: Gemini labelling was off for this run, so steps were cut at measured releases and left unlabelled.");
}
