/* Robo Phi Studio: the stereo pipeline's pages (Trinet Stereo takes). Separate from the single-camera
   pages in app.js; uses its helpers ($, esc, api, toast, setToolbar, segHtml, segWire, PALETTE, STATUS...).
   Routes: #/stereo (takes), #/stereo/take/<id>, #/stereo/params */
"use strict";

window.Stereo = (() => {
  const icon = '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><circle cx="7.5" cy="12" r="4"/><circle cx="16.5" cy="12" r="4"/><path d="M11.5 12h1"/></svg>';
  const T = { status: null, takes: [], take: null, sig: null, view: "L", timer: 0, raf: 0, sel: null, page: "" };
  const STAGE_WORD = { idle: "Idle", waiting: "Waiting", running: "Running", done: "Done", failed: "Failed", skipped: "Skipped" };
  const STAGE_TAG = { idle: "mute", waiting: "mute", running: "info", done: "ok", failed: "bad", skipped: "mute" };
  const VERDICT_TAG = { OK: "ok", CHECK: "warn", RECALIBRATE: "bad", INCONCLUSIVE: "mute" };
  const HEALTH_TAG = { ok: "ok", warn: "warn", bad: "bad" };
  const DECISION = { idle: ["Idle", "mute"], label: ["Labelled", "ok"], escalate: ["Escalated", "warn"], no_vlm: ["No model", "mute"] };
  const EVENT_WORD = { grasp: "grasp", release: "release", hand_enter: "hand enters", hand_exit: "hand leaves", motion_start: "starts moving",
    motion_stop: "comes to rest", contact_start: "contact", contact_end: "contact ends", impact: "IMU jolt", head_turn: "head turn" };
  const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[0,9],[9,10],[10,11],[11,12],[0,13],[13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20]];
  const enc = encodeURIComponent;
  const pal = () => PALETTE[THEME] || PALETTE.light;

  function stop() { clearTimeout(T.timer); T.timer = 0; cancelAnimationFrame(T.raf); T.raf = 0; if (T.video) T.video.pause(); if (T.videoR) T.videoR.pause(); T.video = T.videoR = null; }
  const onStereo = () => (S.rendered || "").startsWith("stereo");

  async function render(a, b, soft) {
    if (!soft) stop();
    T.page = a || "";
    if (a === "take" && b) return viewTake(b, soft);
    if (a === "params") return viewParams();
    if (a === "gold" && b) return viewGold(b, soft);
    return viewTakes(soft);
  }

  // ---------------------------------------------------------------- takes list
  function stageDots(state) {
    return `<span class="st-dots" aria-hidden="true">${(T.status?.stages || []).map((s) => `<i class="${state?.[s.id]?.status || "idle"}"></i>`).join("")}</span>`;
  }
  function takeRow(t) {
    const run = t.job ? `<span class="tag info">${t.job.status === "queued" ? "Queued" : "Running"}</span>` : "";
    const st = t.status === "ready" ? "" : `<span class="tag ${t.status === "copying" ? "info" : "warn"}">${t.status === "copying" ? "Copying" : "Missing files"}</span>`;
    return `<a class="row st-take" href="#/stereo/take/${enc(t.take_id)}">
      <span class="glyph" style="--c:var(--l2)">${icon}</span>
      <span style="min-width:0"><div class="t">${esc(t.info?.task || t.take_id)}</div>
        <div class="s">${esc(t.take_id)} · ${t.size_gb} GB${t.duration_s ? ` · ${fmtDur(t.duration_s)}` : ""}${t.steps ? ` · ${t.steps} steps${t.needs_review ? `, ${t.needs_review} to review` : ""}` : ""}</div></span>
      <span class="end">${st}${run}${t.health ? `<span class="tag ${HEALTH_TAG[t.health]}" title="Recording health">${t.health === "ok" ? "Healthy" : t.health === "warn" ? "Check health" : "Health problem"}</span>` : ""}
        ${t.calibration?.verdict ? `<span class="tag ${VERDICT_TAG[t.calibration.verdict] || "mute"}" title="Calibration check (${esc(t.calibration.source)})">Calib ${esc(t.calibration.verdict)}</span>` : ""}
        ${stageDots(t.state)}${ICON.chevR}</span></a>`;
  }
  async function viewTakes(soft) {
    setToolbar({ title: "Stereo", sub: "Trinet Stereo takes: two eyes, IMU and frame timing",
      actions: `<a class="btn btn-plain btn-sm" href="#/stereo/params">Parameters</a><button class="btn btn-plain btn-sm" id="stAdd">Add folder</button><button class="btn btn-sm" id="stScan">Scan now</button>` });
    if (!soft) $("#view").innerHTML = `<div class="page"><div class="skeleton" style="height:120px"></div></div>`;
    let acc = null;
    try { [T.status, T.takes, acc] = await Promise.all([api("/api/stereo/status"), api("/api/stereo/takes"), api("/api/stereo/accuracy").catch(() => null)]); }
    catch (e) { $("#view").innerHTML = `<div class="page">${emptyState("Stereo pipeline unavailable", esc(e.message))}</div>`; return; }
    if (!onStereo() || T.page) return;
    const ready = T.takes.filter((t) => t.status === "ready").length;
    $("#view").innerHTML = `<div class="page">
      <div class="sec-h"><h2>Takes</h2><span class="sub">${T.takes.length} found · ${ready} ready · watching ${T.status.inbox.map((p) => esc(p.split(/[\\/]/).slice(-1)[0])).join(", ")}${T.status.extra.length ? ` + ${T.status.extra.length} added` : ""}</span></div>
      ${T.takes.length ? `<div class="list">${T.takes.map(takeRow).join("")}</div>` :
        emptyState("No takes yet", "Copy a Trinet Stereo take (takeNNNN_L.mp4, _R.mp4, both .vts and the .imu) into the inbox folder, or add a folder.")}
      ${accHtml(acc)}
      <div class="sec-h"><h2>How this pipeline runs</h2><span class="sub">separate from single-camera runs, and can run at the same time</span></div>
      <div class="st-flow">${T.status.stages.map((s, i) => `<span>${esc(s.label)}</span>${i < T.status.stages.length - 1 ? '<i aria-hidden="true">→</i>' : ""}`).join("")}</div>
    </div>`;
    $("#stScan").onclick = async () => { await api("/api/stereo/takes/scan", { method: "POST" }); viewTakes(true); };
    $("#stAdd").onclick = async () => {
      const folder = prompt("Folder holding a Trinet Stereo take (full path on this machine):");
      if (!folder) return;
      try { const r = await api("/api/stereo/takes/add", { method: "POST", body: JSON.stringify({ folder }) }); toast(`Added ${r.length} take${r.length === 1 ? "" : "s"}`, "ok"); viewTakes(true); }
      catch (e) { toast(e.message, "err"); }
    };
    clearTimeout(T.timer);
    T.timer = setTimeout(() => { if (onStereo() && !T.page) viewTakes(true); }, T.takes.some((t) => t.job || t.status === "copying") ? 2000 : 6000);
  }

  // ---------------------------------------------------------------- take page
  function stageSummary(id, s) {
    const m = s.summary || {};
    if (s.status === "failed") return esc(s.error || "failed");
    if (s.status === "running") return esc(s.step || "working");
    if (s.status === "skipped") return esc(m.why || "skipped");
    if (s.status === "waiting") return "Will run again";
    if (s.status !== "done") return "Waiting";
    if (id === "ingest") return `${m.files} files · ${m.size_gb} GB`;
    if (id === "sync") return `${(m.pairs || 0).toLocaleString()} pairs · ${m.chunks} chunks`;
    if (id === "calib") return `${esc(m.verdict)} · ${m.refined ? m.refined.after?.median_px : m.before?.median_px ?? "–"} px`;
    if (id === "depth") return `${pct(m.valid)} pixels with depth · ${m.median_m ? m.median_m.toFixed(2) + " m" : "–"}`;
    if (id === "hands") { const l = m.left || {}, r = m.right || {}; return `3D: L ${pct(l.stereo)} · R ${pct(r.stereo)}`; }
    if (id === "gate") return `${m.events} events · ${m.active_chunks}/${m.chunks} active`;
    if (id === "router") return `${m.steps} steps · ${m.escalate || 0} escalated · ${m.idle || 0} idle${m.usd ? ` · ${usd(m.usd)}` : ""}`;
    if (id === "export") return `${(m.written || []).length} files`;
    return "";
  }
  function monitorHtml(st) {
    return `<div class="st-monitor" role="list">${(T.status?.stages || []).map((g, i) => {
      const s = st.stages?.[g.id] || { status: "idle" };
      const pr = s.progress || [0, 0];
      const f = s.status === "running" && pr[1] ? clamp(pr[0] / pr[1], 0, 1) : null;
      return `${i ? '<i class="arrow" aria-hidden="true">→</i>' : ""}<button class="st-stage ${s.status} ${T.sel === g.id ? "sel" : ""}" data-stage="${g.id}" role="listitem">
        <span class="nm">${esc(g.label)}</span><span class="tag ${STAGE_TAG[s.status] || "mute"}">${STAGE_WORD[s.status] || s.status}${f != null ? ` ${Math.round(f * 100)}%` : ""}</span>
        ${s.status === "running" ? `<span class="bar ${f == null ? "indet" : ""}"><i style="transform:scaleX(${f ?? 0.3})"></i></span>` : ""}
        <span class="sm">${stageSummary(g.id, s)}</span>${s.seconds ? `<span class="sm tnum">${fmtDur(s.seconds)}</span>` : ""}</button>`;
    }).join("")}</div>`;
  }
  function kv(obj, skip = []) {
    const rows = Object.entries(obj || {}).filter(([k, v]) => !skip.includes(k) && v != null && typeof v !== "object");
    return rows.length ? `<dl class="kv">${rows.map(([k, v]) => `<dt>${esc(k.replace(/_/g, " "))}</dt><dd>${esc(typeof v === "number" ? +v.toFixed(3) : v)}</dd>`).join("")}</dl>` : "";
  }
  function stageDetail(d) {
    const id = T.sel;
    if (!id) return "";
    const s = d.pipeline.stages?.[id] || {};
    let body = "";
    if (id === "router" && d.router_log.length) {
      body = `<div class="list flat">${d.router_log.map((c) => { const [w, tag] = DECISION[c.decision] || [c.decision, "mute"];
        return `<button class="row" data-seek="${c.start_s}"><span class="tag ${tag}">${w}</span><span style="min-width:0"><div class="t">${fmtT(c.start_s)}–${fmtT(c.end_s)}${c.steps ? ` · ${c.steps} steps` : ""}</div><div class="s">${esc(c.reason)}</div></span><span class="end">${pct(c.hands_seen)} hands · ${pct(c.stereo_share)} 3D</span></button>`; }).join("")}</div>`;
    } else if (id === "calib" && d.calibration_full?.check) {
      const c = d.calibration_full.check;
      body = `${kv({ source: c.source, hardware: `${c.hardware} ${c.hardware_version}`, verdict: c.verdict, "vertical offset before (px)": c.before?.median_px,
        "after refining (px)": c.refined?.after?.median_px, "pitch change (deg)": c.refined?.pitch_deg, "roll change (deg)": c.refined?.roll_deg,
        matches: c.before?.matches, "baseline (mm)": c.baseline_mm, "focal (px)": c.focal_px, "camera-IMU shift (us)": c.timeshift_us })}
        <ul class="st-notes">${(c.notes || []).map((n) => `<li>${esc(n)}</li>`).join("")}</ul>`;
    } else if (id === "sync" && d.health_full) {
      body = `<div class="list flat">${d.health_full.checks.map((c) => `<div class="row"><span class="tag ${HEALTH_TAG[c.status]}">${c.status === "ok" ? "OK" : c.status === "warn" ? "Check" : "Problem"}</span><span style="min-width:0"><div class="t">${esc(c.name)}</div><div class="s" style="white-space:normal">${esc(c.detail)}</div></span><span></span></div>`).join("")}</div>`;
    } else if (id === "hands" && d.perception?.hands) {
      body = `<div class="st-cols">${Object.entries(d.perception.hands).map(([side, h]) => `<div><div class="st-sub">${side === "left" ? "Left" : "Right"} hand</div>${kv({
        "seen (either eye)": pct(h.seen), "left eye": pct(h.left_eye), "right eye": pct(h.right_eye), "in 3D (both eyes)": pct(h.stereo), "one eye + depth": pct(h.mono),
        "rejected (bones)": pct(h.rejected), "row error (px)": h.row_err_px, "wrist to middle tip (mm)": h.hand_length_mm, "bone spread": h.bone_spread })}</div>`).join("")}</div>`;
    } else {
      body = kv(s.summary) || `<p class="st-muted">${esc(s.error || "Nothing to show yet.")}</p>`;
    }
    if (s.error) body = `<p class="st-err">${esc(s.error)}</p>` + body;
    return `<div class="box st-detail"><div class="st-sub">${esc(s.label || id)}</div>${body}</div>`;
  }
  function healthCard(d) {
    const h = d.health_full;
    if (!h) return "";
    return `<div class="box"><div class="st-sub">Recording <span class="tag ${HEALTH_TAG[h.status]}">${h.status === "ok" ? "Healthy" : h.status === "warn" ? "Check" : "Problem"}</span></div>
      ${h.checks.filter((c) => c.status !== "ok").map((c) => `<p class="st-line"><b>${esc(c.name)}</b> ${esc(c.detail)}</p>`).join("") || '<p class="st-muted">Every check passed.</p>'}</div>`;
  }
  function handsCard(d) {
    const ha = d.hand_actions || {};
    const items = ["left", "right"].flatMap((side) => (ha[side] || []).filter((x) => x.source !== "fill").map((x) => ({ ...x, side })))
      .sort((a, b) => a.start_s - b.start_s);
    if (!items.length) return "";
    const review = items.filter((x) => x.needs_review).length;
    return `<div class="box"><div class="st-sub">Hand actions <span class="sub">${items.length}${review ? ` · ${review} to review` : ""}</span></div><div class="list flat st-hlist">${items.map((x) =>
      `<button class="row" data-seek="${x.start_s}"><span class="tag ${x.side === "left" ? "st-l" : "st-r"}">${x.side === "left" ? "L" : "R"}</span><span style="min-width:0"><div class="t">${esc(x.action || x.verb)}</div>
        <div class="s"><span class="tnum">${fmtT(x.start_s)}</span> · ${fmtDur(x.end_s - x.start_s)} · ${esc(x.verb)}${x.object ? ` · ${esc(x.object)}` : ""}${x.start_snap === "frame" && x.end_snap === "frame" ? " · frame-exact" : ""}${x.escalated ? " · second opinion" : ""}</div></span>
        <span class="end">${x.needs_review ? `<span class="tag warn" title="${esc(x.checks.filter((c) => c.status !== "pass").map((c) => c.detail).join("; "))}">Review</span>` : ""}</span></button>`).join("")}</div></div>`;
  }
  function stepsCard(d) {
    const segs = d.annotation?.segments || [];
    if (!segs.length) return "";
    return `<div class="box"><div class="st-sub">Steps <span class="sub">${segs.length}</span></div><div class="list flat">${segs.map((s) =>
      `<button class="row" data-seek="${s.start_s}"><span class="tnum st-muted">${fmtT(s.start_s)}</span><span style="min-width:0"><div class="t">${esc(s.instruction || "Unlabelled step")}</div>
        <div class="s">${fmtDur(s.end_s - s.start_s)} · ${s.start_snap === "frame" && s.end_snap === "frame" ? "frame-exact" : "edges measured at the analysis rate"}${s.escalated ? " · second opinion" : ""}</div></span>
        <span class="end">${s.needs_review ? '<span class="tag warn">Review</span>' : '<span class="tag ok">OK</span>'}</span></button>`).join("")}</div></div>`;
  }
  if (!window.__stRerun) {
    window.__stRerun = true;
    document.addEventListener("click", async (e) => {
      const b = e.target.closest("[data-rerun]");
      if (!b) return;
      try { await api(`/api/stereo/takes/${enc(b.dataset.rerun)}/rerun`, { method: "POST" }); toast("Opening the Rerun viewer", "ok"); }
      catch (err) { toast(err.message, "err"); }
    });
  }
  function exportsCard(d) {
    if (!d.exports.length) return "";
    const rrd = d.exports.some((f) => f.endsWith(".rrd"));
    return `<div class="box"><div class="st-sub">Exports${rrd ? `<button class="btn btn-sm" style="float:right" data-rerun="${esc(d.take_id)}" title="Scrub both hands in 3D, depth, video, signals and labels on one timeline">Open in Rerun</button>` : ""}</div><div class="list flat">${d.exports.map((f) =>
      `<a class="row" href="/api/stereo/takes/${enc(d.take_id)}/exports/${f.split("/").map(enc).join("/")}" download><span class="glyph hollow">${ICON.down}</span><span class="t">${esc(f)}</span><span></span></a>`).join("")}</div></div>`;
  }
  function runMenu(d) {
    return `<select class="field st-from" id="stFrom" aria-label="Run from stage" title="Re-run from this stage on (earlier stages are reused)">
      <option value="">Run (reuse finished stages)</option>${T.status.stages.slice(1).map((s) => `<option value="${s.id}">Re-run from ${esc(s.label)}</option>`).join("")}</select>`;
  }
  async function viewTake(tid, soft) {
    if (!T.status) T.status = await api("/api/stereo/status");
    let d;
    try { d = await api(`/api/stereo/takes/${enc(tid)}`); }
    catch (e) { $("#view").innerHTML = `<div class="page">${emptyState("Take not found", esc(e.message))}</div>`; return; }
    if (!onStereo() || T.page !== "take") return;
    T.take = d;
    const running = !!d.job;
    const sig = JSON.stringify([tid, d.pipeline?.stages, running, T.sel, d.exports.length, d.steps]);
    setToolbar({ title: d.info?.task || d.take_id, sub: `${d.take_id} · ${d.size_gb} GB${d.duration_s ? ` · ${fmtDur(d.duration_s)} take` : ""}`, back: ["#/stereo", "Stereo"],
      actions: `<a class="btn btn-plain btn-sm" href="#/stereo/gold/${enc(tid)}" title="Check and correct the machine's steps, hand actions and 3D hands">Gold labels</a>` + (running ? `<span class="tag info">${d.job.status === "queued" ? "Queued" : "Running"}</span><button class="btn btn-sm btn-danger" id="stCancel">Cancel</button>`
        : `${runMenu(d)}<button class="btn btn-primary btn-sm" id="stRun" ${d.status !== "ready" ? "disabled" : ""}>Run</button>`) });
    wireRun(d);
    if (soft && T.sig === sig) { schedule(tid, running); return; }
    const hadPlayer = soft && $("#stPlayer");
    T.sig = sig;
    const body = `
      <div class="sec-h"><h2>Pipeline</h2><span class="sub">${running ? esc(d.job.progress?.stage || "starting") : d.pipeline?.error ? "stopped with an error" : "click a stage for details"}</span></div>
      ${monitorHtml(d.pipeline || {})}
      <div id="stDetail">${stageDetail(d)}</div>`;
    if (hadPlayer) {
      $("#stTop").innerHTML = body;
      $("#stSide").innerHTML = healthCard(d) + handsCard(d) + stepsCard(d) + exportsCard(d);
    } else {
      $("#view").innerHTML = `<div class="page st-page"><div id="stTop">${body}</div>
        <div class="sec-h"><h2>Take</h2><span class="sub">${d.proxy ? "proxy video, faces blurred" : "the video appears once the 3D pose stage has run"}</span>
          <span class="more">${segHtml("stView", [["L", "Left"], ["R", "Right"], ["sbs", "Both"], ["depth", "Depth"]], T.view, "sm")}</span></div>
        <div class="st-grid"><div><div class="st-player" id="stPlayer"></div><canvas class="st-tl" id="stTl"></canvas></div><div class="st-side" id="stSide">${healthCard(d) + handsCard(d) + stepsCard(d) + exportsCard(d)}</div></div></div>`;
      segWire($("#stView"), (v) => { T.view = v; showFrame(); });
      setupPlayer(d);
    }
    wirePage(d);
    schedule(tid, running);
  }
  function schedule(tid, running) {
    clearTimeout(T.timer);
    T.timer = setTimeout(() => { if (onStereo() && T.page === "take" && T.take?.take_id === tid) viewTake(tid, true); }, running ? 1500 : 8000);
  }
  function wireRun(d) {
    const run = $("#stRun");
    if (run) run.onclick = async () => {
      const from = $("#stFrom")?.value || null;
      try { await api(`/api/stereo/takes/${enc(d.take_id)}/run`, { method: "POST", body: JSON.stringify({ from_stage: from }) }); toast("Stereo run started", "ok"); viewTake(d.take_id, true); }
      catch (e) { toast(e.message, "err"); }
    };
    const c = $("#stCancel");
    if (c) c.onclick = async () => { await api(`/api/stereo/jobs/${d.job.id}/cancel`, { method: "POST" }); toast("Cancelled"); viewTake(d.take_id, true); };
  }
  function wirePage(d) {
    document.querySelectorAll(".st-stage").forEach((b) => (b.onclick = () => { T.sel = T.sel === b.dataset.stage ? null : b.dataset.stage; T.sig = null; viewTake(d.take_id, true); }));
    document.querySelectorAll("[data-seek]").forEach((b) => (b.onclick = () => seek(+b.dataset.seek)));
  }

  // ---------------------------------------------------------------- player + timeline
  const PL = { t: 0, sig: null, t0: 0, t1: 1 };
  async function setupPlayer(d) {
    const box = $("#stPlayer");
    PL.t0 = d.chunks?.start_s ?? 0; PL.t1 = d.chunks?.end_s ?? 1; PL.t = PL.t0; PL.sig = null; PL.start = d.proxy_start_s ?? PL.t0;
    if (!d.proxy) { box.innerHTML = `<div class="st-novideo">No video yet</div>`; drawTimeline(); return; }
    const src = (eye) => `/api/stereo/takes/${enc(d.take_id)}/video?eye=${eye}`;
    box.innerHTML = `<div class="st-eyes"><video id="stVid" preload="auto" playsinline muted src="${src("L")}"></video><video id="stVidR" preload="auto" playsinline muted src="${src("R")}"></video></div>
      <img id="stImg" alt="" hidden><canvas id="stOv"></canvas><div class="st-cap" id="stCap" aria-live="off"></div>
      <div class="st-ctl"><button class="btn btn-icon btn-sm" id="stPlay" title="Play / pause (Space)">${ICON.play}</button><span class="tnum" id="stTime">${fmtT(PL.t)}</span></div>`;
    T.video = $("#stVid"); T.videoR = $("#stVidR");
    T.video.onplay = () => { $("#stPlay").innerHTML = ICON.pause; T.videoR.currentTime = T.video.currentTime; T.videoR.play().catch(() => {}); };
    T.video.onpause = () => { $("#stPlay").innerHTML = ICON.play; T.videoR.pause(); T.videoR.currentTime = T.video.currentTime; };
    $("#stPlay").onclick = () => { if (T.view === "depth") return; T.video.paused ? T.video.play() : T.video.pause(); };
    showFrame();
    try { PL.sig = await api(`/api/stereo/takes/${enc(d.take_id)}/signals`); } catch (_) { PL.sig = null; }
    const loop = () => {
      if (!T.video) return;
      if (!T.video.paused) { PL.t = PL.start + T.video.currentTime; if (Math.abs(T.videoR.currentTime - T.video.currentTime) > 0.15) T.videoR.currentTime = T.video.currentTime; }
      drawOverlay(); drawTimeline(); caption(); T.raf = requestAnimationFrame(loop);
    };
    loop();
    $("#stTl").onclick = (e) => { const r = e.currentTarget.getBoundingClientRect(); seek(PL.t0 + ((e.clientX - r.left - 92) / (r.width - 100)) * (PL.t1 - PL.t0)); };
    document.onkeydown = (e) => { if (e.target.closest("input,select,textarea")) return; if (e.key === " ") { e.preventDefault(); $("#stPlay")?.click(); } };
  }
  function seek(t) {
    PL.t = clamp(t, PL.t0, PL.t1);
    if (T.video) { T.video.pause(); T.video.currentTime = Math.max(0, PL.t - PL.start); T.videoR.currentTime = T.video.currentTime; }
    showFrame();
  }
  function showFrame() {
    const img = $("#stImg"), vl = $("#stVid"), vr = $("#stVidR"), eyes = $(".st-eyes");
    if (!img || !vl) return;
    const depth = T.view === "depth";
    img.hidden = !depth;
    eyes.hidden = depth;
    eyes.dataset.view = T.view;
    if (depth) { T.video?.pause(); img.src = `/api/stereo/takes/${enc(T.take.take_id)}/frame?t=${PL.t.toFixed(3)}&view=depth&width=960`; }
    const tm = $("#stTime"); if (tm) tm.textContent = fmtT(PL.t);
  }
  function drawHand(ctx, kp, mode, side, ox, oy, vw, vh, s) {
    ctx.strokeStyle = ctx.fillStyle = pal()[side];
    ctx.lineWidth = 2; ctx.setLineDash(mode === 1 ? [] : [4, 3]);
    ctx.beginPath();
    for (const [a, b] of BONES) { ctx.moveTo(ox + kp[a][0] * vw * s, oy + kp[a][1] * vh * s); ctx.lineTo(ox + kp[b][0] * vw * s, oy + kp[b][1] * vh * s); }
    ctx.stroke(); ctx.setLineDash([]);
    for (const p of kp) { ctx.beginPath(); ctx.arc(ox + p[0] * vw * s, oy + p[1] * vh * s, 2.2, 0, 7); ctx.fill(); }
    ctx.font = "600 11px system-ui, sans-serif";
    ctx.fillText(`${side === "left" ? "L" : "R"}${mode === 1 ? " 3D" : mode === 2 ? " 1 eye" : ""}`, ox + kp[0][0] * vw * s + 6, oy + kp[0][1] * vh * s + 14);
  }
  function drawOverlay() {
    const cv = $("#stOv"), sig = PL.sig;
    if (!cv) return;
    const { ctx, w, h } = setupCanvas(cv);
    ctx.clearRect(0, 0, w, h);
    const tm = $("#stTime"); if (tm) tm.textContent = fmtT(PL.t);
    if (!sig || T.view === "depth" || !sig.t.length) return;
    const i = nearestIndex(sig.t, PL.t);
    if (Math.abs(sig.t[i] - PL.t) > 0.35) return;
    const vw = T.video.videoWidth || 16, vh = T.video.videoHeight || 9;
    const panes = T.view === "sbs" ? [["L", 0, w / 2], ["R", w / 2, w / 2]] : [[T.view, 0, w]];
    for (const [eye, x0, pw] of panes) {
      const s = Math.min(pw / vw, h / vh), ox = x0 + (pw - vw * s) / 2, oy = (h - vh * s) / 2;
      for (const side of ["left", "right"]) {
        const kp = sig[`kp${eye}_${side}`]?.[i];
        if (kp) drawHand(ctx, kp, sig[`mode_${side}`][i], side, ox, oy, vw, vh, s);
      }
    }
  }
  const TL_LANES = ["Steps", "Left hand", "Right hand", "Events", "Router", "Hand speed", "IMU jolt", "Hands in 3D"];
  const TL_H = 26 * TL_LANES.length;
  function bar(ctx, x0, x1, y, hgt, fill, text, ink, review) {
    const w = Math.max(2, x1 - x0 - 1);
    ctx.fillStyle = fill; roundRect(ctx, x0, y, w, hgt, 3); ctx.fill();
    if (review) { ctx.strokeStyle = STATUS.warn; ctx.lineWidth = 1.5; roundRect(ctx, x0 + 0.75, y + 0.75, w - 1.5, hgt - 1.5, 3); ctx.stroke(); }
    if (text && w > 34) { ctx.fillStyle = ink; ctx.fillText(fitText(ctx, text, w - 8), x0 + 4, y + hgt / 2 + 0.5); }
  }
  function drawTimeline() {
    const cv = $("#stTl");
    if (!cv) return;
    const { ctx, w, h } = setupCanvas(cv, TL_H);
    const P = pal(), d = T.take, sig = PL.sig;
    ctx.clearRect(0, 0, w, h);
    const L = 92, R = w - 8, span = Math.max(1e-6, PL.t1 - PL.t0);
    const X = (t) => L + ((t - PL.t0) / span) * (R - L);
    const lh = h / TL_LANES.length;
    ctx.font = "500 11px system-ui, sans-serif"; ctx.textBaseline = "middle";
    TL_LANES.forEach((n, k) => { ctx.fillStyle = P.l3; ctx.fillText(n, 6, k * lh + lh / 2); ctx.fillStyle = P.grid; ctx.fillRect(L, (k + 1) * lh - 0.5, R - L, 1); });
    ctx.font = "500 10.5px system-ui, sans-serif";
    for (const s of d?.annotation?.segments || []) bar(ctx, X(s.start_s), X(s.end_s), 3, lh - 6, P.actions, s.instruction, "#fff", s.needs_review);
    const ha = d?.hand_actions || {};
    ["left", "right"].forEach((side, k) => {
      for (const x of ha[side] || []) {
        if (x.verb === "absent") continue;                       // out of view: an empty stretch of the lane
        const idle = x.verb === "idle";
        bar(ctx, X(x.start_s), X(x.end_s), (k + 1) * lh + 3, lh - 6, idle ? P.grid : x.source === "measured" ? P.l4 : P[side],
            idle ? "idle" : x.action, idle ? P.l3 : "#fff", x.needs_review);
      }
    });
    for (const e of d?.events || []) {
      ctx.fillStyle = e.hand === "left" ? P.left : e.hand === "right" ? P.right : P.l2;
      const imu = e.kind === "impact" || e.kind === "head_turn";
      ctx.fillRect(X(e.t_s) - 0.75, 3 * lh + 4 + (imu ? (lh - 8) / 2 : 0), 1.5, imu ? (lh - 8) / 2 : lh - 8);
    }
    for (const c of d?.router_log || []) {
      ctx.globalAlpha = c.decision === "idle" ? 1 : 0.55;
      bar(ctx, X(c.start_s), X(c.end_s) - 1, 4 * lh + 4, lh - 8, c.decision === "idle" ? P.grid : c.decision === "escalate" ? STATUS.warn : c.decision === "label" ? STATUS.ok : P.l4, "", "", false);
      ctx.globalAlpha = 1;
    }
    if (sig) {
      const line = (ts, vs, k, max, color, thr) => {
        if (!vs) return;
        const y0 = (k + 1) * lh - 3, sc = (lh - 6) / max;
        if (thr) { ctx.fillStyle = P.grid; ctx.fillRect(L, y0 - thr * sc, R - L, 1); }
        ctx.strokeStyle = color; ctx.lineWidth = 1.2; ctx.beginPath(); let pen = false;
        for (let i = 0; i < vs.length; i++) { const v = vs[i]; if (v == null) { pen = false; continue; } const x = X(ts[i]), y = y0 - Math.min(max, v) * sc; pen ? ctx.lineTo(x, y) : ctx.moveTo(x, y); pen = true; }
        ctx.stroke();
      };
      const p = T.status?.params || {};
      line(sig.t, sig.speed_left, 5, 1000, P.left, p.hand_speed_drop_mm_s);
      line(sig.t, sig.speed_right, 5, 1000, P.right);
      if (sig.imu_t) line(sig.imu_t, sig.imu_dyn, 6, 25, P.l2, p.imu_spike_ms2);
      sig.t.forEach((t, i) => {
        const both = sig.mode_left[i] === 1 || sig.mode_right[i] === 1, one = sig.mode_left[i] === 2 || sig.mode_right[i] === 2;
        if (!both && !one) return;
        ctx.fillStyle = both ? P.hands : P.l4; ctx.fillRect(X(t), 7 * lh + 5, Math.max(1, (R - L) / sig.t.length), lh - 10);
      });
    }
    const x = X(PL.t); ctx.fillStyle = P.l1; ctx.fillRect(x - 0.75, 0, 1.5, h);
  }
  const at = (items, t) => (items || []).find((x) => x.start_s <= t && t < x.end_s);
  function caption() {
    const el = $("#stCap"), d = T.take;
    if (!el || !d) return;
    const t = PL.t, ha = d.hand_actions || {};
    const step = at(d.annotation?.segments, t);
    const hand = (side) => { const x = at(ha[side], t); return x ? (x.verb === "absent" ? "out of view" : x.action || x.verb) : "–"; };
    const rows = [["Task", ha.task || d.annotation?.scene?.task || d.info?.task || "–"], ["Step", step?.instruction || "–"], ["Left", hand("left")], ["Right", hand("right")]];
    const html = rows.map(([k, v]) => `<div><b class="${k === "Left" ? "l" : k === "Right" ? "r" : ""}">${k}</b><span>${esc(v)}</span></div>`).join("");
    if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; }
  }

  // ---------------------------------------------------------------- parameters
  const FIELDS = [
    ["target_fps", "Target FPS", "select", [1, 2, 5, 10, 15, 30]], ["chunk_s", "Chunk duration", "select", [[10, "10 s"], [20, "20 s"], [30, "30 s"], [60, "60 s"]]],
    ["video_codec", "Video codec (proxy)", "select", [["h264", "H.264"], ["mp4v", "MPEG-4"]]], ["container", "Container format", "select", [["mcap+labelstudio", "MCAP + Label Studio"], ["mcap", "MCAP"], ["labelstudio", "Label Studio"]]],
    ["exposure_offset_us", "Exposure offset (us)", "calib", "timeshift_us"], ["baseline_mm", "Baseline (mm)", "calib", "baseline_mm"],
    ["focal_px", "Focal length (px)", "calib", "focal_px"], ["depth_engine", "Depth engine", "model"],
    ["pose_model", "Pose model", "model"], ["object_detector", "Object detector", "model"],
    ["hand_min_conf", "Hand detector threshold", "select", [[0.3, "0.3 (other eye confirms)"], [0.4, "0.4"], [0.5, "0.5"]]],
    ["recover_hands", "Recover missed hands", "select", [["true", "On (search where stereo says)"], ["false", "Off"]]],
    ["segmentation", "Held-object boxes", "model"], ["masks_per_min", "Object boxes per minute", "number", 1],
    ["depth_check", "Touch-edge depth check", "model"], ["depth_checks_per_min", "Depth checks per minute", "number", 1],
    ["judge", "Judge doubtful hand labels", "select", [["true", "On (one call per chunk)"], ["false", "Off"]]],
    ["rerun_export", "Rerun recording", "select", [["true", "On"], ["false", "Off"]]], ["proximity_mm", "Proximity trigger (mm)", "number", 1],
    ["hand_speed_drop_mm_s", "Hand velocity drop (mm/s)", "number", 5], ["imu_spike_ms2", "IMU spike (m/s²)", "number", 0.5],
    ["vlm_fps", "VLM sample FPS", "select", [0.5, 1, 2, 4]], ["vlm_provider", "Labelling model", "select", [["gemini", "Gemini"], ["anthropic", "Claude"], ["none", "None (cut at events)"]]],
    ["max_seconds", "Length to process", "select", [[60, "1 min"], [180, "3 min"], [600, "10 min"], [0, "Whole take"]]], ["start_s", "Start at (s)", "number", 10],
  ];
  function fieldHtml([k, label, kind, opt], p, calib) {
    const v = p[k];
    let ctl;
    if (kind === "select") ctl = `<select class="field" data-k="${k}">${opt.map((o) => { const [val, l] = Array.isArray(o) ? o : [o, String(o)]; return `<option value="${val}" ${String(val) === String(v) ? "selected" : ""}>${esc(l)}</option>`; }).join("")}</select>`;
    else if (kind === "model") ctl = `<select class="field" data-k="${k}">${(T.status.models[k] || []).map((o) => `<option value="${o.value}" ${o.value === v ? "selected" : ""} ${o.ok ? "" : "disabled"}>${esc(o.label)}${o.ok ? "" : " (needs download)"}</option>`).join("")}</select>`;
    else if (kind === "calib") {
      const from = calib?.[opt];
      ctl = `<div class="st-lock"><input class="field" type="number" step="any" data-k="${k}" value="${v ?? ""}" placeholder="${from != null ? `${from} from calibration` : "from calibration"}" ${v == null ? "disabled" : ""}>
        <label class="st-ovr" title="Use your own value instead of the calibration's"><input type="checkbox" data-ovr="${k}" ${v != null ? "checked" : ""}> Override</label></div>`;
    } else ctl = `<input class="field" type="number" step="${opt}" data-k="${k}" value="${v ?? ""}">`;
    return `<label class="st-f"><span>${esc(label)}</span>${ctl}</label>`;
  }
  async function viewParams() {
    setToolbar({ title: "Pipeline parameters", sub: "Used by the next stereo run from the studio", back: ["#/stereo", "Stereo"] });
    T.status = await api("/api/stereo/status");
    if (!onStereo() || T.page !== "params") return;
    const takes = await api("/api/stereo/takes");
    let calib = null;
    const withCal = takes.find((t) => t.calibration);
    if (withCal) { try { calib = (await api(`/api/stereo/takes/${enc(withCal.take_id)}`)).calibration_full?.check; } catch (_) {} }
    const p = T.status.params;
    $("#view").innerHTML = `<div class="page"><div class="box st-params">
      <div class="st-sub">Pipeline parameters ${calib ? `<span class="sub">locked values come from ${esc(withCal.take_id)}'s ${esc(calib.source)} calibration</span>` : ""}</div>
      <div class="st-form">${FIELDS.map((f) => fieldHtml(f, p, calib)).join("")}</div>
      <div class="st-presets"><label class="st-f"><span>Preset name</span><input class="field" id="stPName" maxlength="40"></label>
        <button class="btn btn-sm" id="stPSave">Save preset</button>
        <label class="st-f"><span>Presets</span><select class="field" id="stPList"><option value="">—</option>${T.status.presets.map((n) => `<option>${esc(n)}</option>`).join("")}</select></label>
        <button class="btn btn-sm btn-plain" id="stPDel">Delete</button></div>
      <div class="st-actions"><button class="btn btn-primary" id="stSync">Save to backend</button><button class="btn btn-plain" id="stReset">Back to config defaults</button>
        <span class="st-muted" id="stSaved"></span></div></div></div>`;
    document.querySelectorAll("[data-ovr]").forEach((c) => (c.onchange = () => { const f = $(`[data-k="${c.dataset.ovr}"]`); f.disabled = !c.checked; if (!c.checked) f.value = ""; }));
    const read = () => {
      const out = {};
      document.querySelectorAll(".st-form [data-k]").forEach((f) => {
        const k = f.dataset.k, def = T.status.defaults[k];
        if (f.disabled) { out[k] = null; return; }
        if (f.value === "") { out[k] = def; return; }
        out[k] = typeof def === "number" || f.type === "number" || ["target_fps", "chunk_s", "vlm_fps", "max_seconds"].includes(k) ? Number(f.value) : f.value;
      });
      return out;
    };
    $("#stSync").onclick = async () => {
      try { T.status.params = await api("/api/stereo/params", { method: "PUT", body: JSON.stringify(read()) }); $("#stSaved").textContent = "Saved. The next run uses these."; toast("Parameters saved", "ok"); }
      catch (e) { toast(e.message, "err"); }
    };
    $("#stReset").onclick = async () => { await api("/api/stereo/params", { method: "PUT", body: JSON.stringify(T.status.config_params) }); viewParams(); };
    $("#stPSave").onclick = async () => {
      const name = $("#stPName").value.trim(); if (!name) return toast("Name the preset first", "err");
      try { await api("/api/stereo/presets", { method: "POST", body: JSON.stringify({ name, params: read() }) }); toast(`Saved preset ${name}`, "ok"); viewParams(); }
      catch (e) { toast(e.message, "err"); }
    };
    $("#stPList").onchange = async (e) => {
      if (!e.target.value) return;
      const pr = await api(`/api/stereo/presets/${enc(e.target.value)}`);
      T.status.params = pr; $("#stPName").value = e.target.value;
      document.querySelectorAll(".st-form [data-k]").forEach((f) => { const v = pr[f.dataset.k]; const o = $(`[data-ovr="${f.dataset.k}"]`); if (o) { o.checked = v != null; f.disabled = v == null; } f.value = v ?? ""; });
      $("#stSaved").textContent = "Preset loaded. Save to backend to use it.";
    };
    $("#stPDel").onclick = async () => {
      const n = $("#stPList").value; if (!n) return;
      if (!confirm(`Delete preset ${n}?`)) return;
      await api(`/api/stereo/presets/${enc(n)}`, { method: "DELETE" }); viewParams();
    };
  }

  // ---------------------------------------------------------------- gold labels
  const GD = { tid: null, d: null, gs: null, sec: "steps", rv: null, hr: null, dirty: false, filter: "both", fr: null, cur: 0, ans: null,
               act: { side: "right", k: 0 }, curve: null, drag: null, imgs: {}, hover: null };
  const VERBS = ["reach", "grasp", "pinch", "lift", "hold", "move", "place", "insert", "push", "pull", "rotate", "open", "close", "press", "pour",
    "wipe", "cut", "use_tool", "release", "idle", "absent", "other"];
  const POINT_SHORT = ["W", "T", "I", "M", "R", "L"];
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const playhead = () => Math.round(PL.t * 1000) / 1000;

  function accHtml(a) {
    if (!a || !a.takes) return "";
    const w = (k, v, n = "") => `<div class="widget"><span class="k">${k}</span><span class="v">${v ?? "–"}</span>${n ? `<span class="n">${n}</span>` : ""}</div>`;
    const st = a.steps?.segment, ha = a.hand_actions, h3 = a.hands3d;
    return `<div class="sec-h"><h2>Accuracy</h2><span class="sub">machine output against gold on ${a.takes} take${a.takes === 1 ? "" : "s"} · ${esc(a.note)}</span></div>
      <div class="widgets">
        ${st ? w("Steps matched", pct(st.f1), `F1 at tIoU 0.75 · ${st.tp} of ${st.gold}`) : ""}
        ${ha ? w("Hand actions matched", pct(ha.f1), `F1 at tIoU 0.5 · ${ha.matched} of ${ha.gold}`) + w("Hand verb right", pct(ha.verb_accuracy), `object right ${pct(ha.object_accuracy)}`)
          + w("Hand edges", ha.edge_error_ms.median == null ? "–" : `${ha.edge_error_ms.median} ms`, `median error · ${pct(ha.edge_error_ms.within_1_frame)} within one frame`)
          + w("Same verb, frame by frame", pct(ha.frame_verb_agreement)) : ""}
        ${h3 ? w("Hands found", pct(h3.found), `${h3.missed} missed · ${h3.false_hands} false · ${h3.swapped} swapped`)
          + w("3D point error", h3.point_error_mm == null ? "–" : `${h3.point_error_mm} mm`, `both eyes ${h3.point_error_mm_stereo ?? "–"} · one eye ${h3.point_error_mm_one_eye ?? "–"} mm`)
          + w("Within 20 mm", pct(h3.within_20mm), `within 10 mm ${pct(h3.within_10mm)} · depth error ${h3.depth_error_mm ?? "–"} mm`)
          + w("From scratch", h3.point_error_mm_from_scratch == null ? "–" : `${h3.point_error_mm_from_scratch} mm`, `${h3.scratch_frames} frames labelled without the machine's points`) : ""}
      </div>`;
  }

  function goldStatus(gs) {
    const one = (g, what) => !g ? `<span class="tag mute">Not run yet</span>` : g.gold ? `<span class="tag ok">${g.gold.n} gold ${what}</span>`
      : g.undecided ? `<span class="tag warn">${g.undecided} to decide</span>` : `<span class="tag info">Ready to mark as gold</span>`;
    return { steps: one(gs.steps, "steps"), hands: one(gs.hand_actions, "actions"),
             d3: gs.hands3d ? `<span class="tag ${gs.hands3d.checked >= gs.hands3d.total ? "ok" : "mute"}">${gs.hands3d.checked} of ${gs.hands3d.total} frames</span>` : `<span class="tag mute">Not run yet</span>` };
  }

  async function viewGold(tid, soft) {
    if (!T.status) T.status = await api("/api/stereo/status");
    let d, gs;
    try { [d, gs] = await Promise.all([api(`/api/stereo/takes/${enc(tid)}`), api(`/api/stereo/takes/${enc(tid)}/gold`)]); }
    catch (e) { $("#view").innerHTML = `<div class="page">${emptyState("Take not found", esc(e.message))}</div>`; return; }
    if (!onStereo() || T.page !== "gold") return;
    T.take = d; GD.tid = tid; GD.d = d; GD.gs = gs; GD.dirty = false;
    GD.sec = store.get("stGoldSec") || "steps";
    GD.rv = clone(gs.steps?.review || { version: 0, steps: {}, added: {}, tasks: {} });
    GD.hr = clone(gs.hand_actions?.review || { version: 0, items: {}, added: {} });
    const s = goldStatus(gs);
    setToolbar({ title: "Gold labels", sub: `${d.info?.task || d.take_id} · ${d.take_id}`, back: [`#/stereo/take/${enc(tid)}`, "Take"],
      actions: segHtml("gdSec", [["steps", "Steps"], ["hands", "Hand actions"], ["d3", "3D hands"]], GD.sec, "sm") });
    $("#view").innerHTML = `<div class="page st-page">
      <div class="gd-status"><span>Steps ${s.steps}</span><span>Hand actions ${s.hands}</span><span>3D hands ${s.d3}</span>
        <span class="st-muted">Gold is what a person says is right. The machine's own output is what gets scored.</span></div>
      <div id="gdBody"></div></div>`;
    segWire($("#gdSec"), (v) => { if (GD.dirty && !confirm("You have unsaved changes here. Switch without saving?")) return segWire($("#gdSec"), () => {}); GD.dirty = false; GD.sec = v; store.set("stGoldSec", v); goldSection(); });
    goldSection();
  }
  function goldSection() {
    stop();
    document.onkeydown = null;
    if (GD.sec === "d3") return gold3d();
    const d = GD.d;
    $("#gdBody").innerHTML = `<div class="st-grid gd-grid"><div><div class="st-player" id="stPlayer"></div><canvas class="st-tl" id="stTl"></canvas>
        <p class="st-muted gd-tip">Play or click the timeline to find an edge, then use ⇤ and ⇥ on an item to set its start or end to the playhead.</p></div>
      <div class="box gd-editor" id="gdEd"></div></div>`;
    T.view = "L";
    setupPlayer(d);
    GD.sec === "steps" ? drawSteps() : drawHands();
  }
  addEventListener("keydown", (e) => {   // Ctrl+S saves the review on the gold page
    if (T.page === "gold" && GD.sec !== "d3" && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); $("#gdSave")?.click(); }
  });
  function mark() { GD.dirty = true; const b = $("#gdSave"); if (b) { b.disabled = false; b.textContent = "Save"; } const f = $("#gdFreeze"); if (f) f.disabled = true; }

  // steps ----------------------------------------------------------
  function stepItems() {
    const segs = (GD.d.annotation?.segments || []).map((s) => ({ id: s.segment_id, start_s: s.start_s, end_s: s.end_s, text: s.instruction, machine: true, review: s.needs_review }));
    const added = Object.entries(GD.rv.added || {}).map(([id, a]) => ({ id, start_s: a.start_s, end_s: a.end_s, text: a.instruction, machine: false }));
    return [...segs, ...added].map((x) => { const e = GD.rv.steps?.[x.id] || {}; return { ...x, e, a: e.start_s ?? x.start_s, b: e.end_s ?? x.end_s, txt: e.instruction ?? x.text }; })
      .sort((p, q) => p.a - q.a);
  }
  function drawSteps() {
    const items = stepItems(), g = GD.gs.steps;
    const left = items.filter((x) => x.machine && !["accepted", "rejected"].includes(x.e.decision)).length;
    $("#gdEd").innerHTML = `<div class="gd-head"><div class="st-sub">Steps <span class="sub">${items.length - left} of ${items.length} decided${g?.gold ? ` · gold from version ${g.gold.review_version}` : ""}</span></div>
        <div class="gd-btns"><button class="btn btn-sm btn-plain" id="gdAdd" title="Add a step the machine missed, starting at the playhead">${ICON.plus} Add at playhead</button>
        <button class="btn btn-sm" id="gdSave" ${GD.dirty ? "" : "disabled"}>${GD.dirty ? "Save" : "Saved"}</button>
        <button class="btn btn-sm btn-primary" id="gdFreeze" ${GD.dirty || left ? "disabled" : ""} title="${left ? `${left} still to accept or reject` : "Make this review the take's gold steps"}">Mark as gold</button></div></div>
      <div class="list flat gd-list">${items.map((x) => {
        const dec = x.e.decision || (x.machine ? "" : "accepted");
        return `<div class="row gd-row ${dec}" data-id="${esc(x.id)}">
          <button class="btn btn-plain btn-sm tnum gd-t" data-seek="${x.a}" title="Go to the start">${fmtT(x.a)}–${fmtT(x.b)}</button>
          <input class="field gd-txt" value="${esc(x.txt || "")}" placeholder="Instruction, e.g. 'place the cylinder on the hot plate'" aria-label="Instruction">
          <span class="gd-acts"><button class="btn btn-icon btn-sm" data-edge="a" title="Start at the playhead">⇤</button><button class="btn btn-icon btn-sm" data-edge="b" title="End at the playhead">⇥</button>
          ${x.machine ? `<button class="btn btn-icon btn-sm gd-ok ${dec === "accepted" ? "on" : ""}" data-dec="accepted" title="Accept">${ICON.check}</button><button class="btn btn-icon btn-sm gd-no ${dec === "rejected" ? "on" : ""}" data-dec="rejected" title="Reject: this step did not happen">${ICON.x}</button>`
            : `<button class="btn btn-icon btn-sm gd-no" data-del="1" title="Remove this added step">${ICON.x}</button>`}</span></div>`; }).join("")}</div>`;
    wireEditor((id) => { const x = items.find((y) => y.id === id); return { x, set: (k, v) => {
      if (x.machine) { GD.rv.steps[id] = { ...(GD.rv.steps[id] || {}), [k]: v }; } else { GD.rv.added[id][k === "instruction" ? "instruction" : k] = v; }
    } }; }, "instruction");
    $("#gdAdd").onclick = () => {
      const t = playhead(), nxt = items.map((x) => x.a).filter((a) => a > t + 0.05).sort((p, q) => p - q)[0];
      const id = `h${1 + Math.max(0, ...Object.keys(GD.rv.added || {}).map((k) => +k.slice(1) || 0))}`;
      GD.rv.added = { ...(GD.rv.added || {}), [id]: { start_s: t, end_s: Math.min(t + 2, nxt ?? t + 2, PL.t1), instruction: "" } };
      mark(); drawSteps(); $(`[data-id="${id}"] .gd-txt`)?.focus();
    };
    $("#gdSave").onclick = async () => {
      try { GD.gs = await api(`/api/stereo/takes/${enc(GD.tid)}/review`, { method: "POST", body: JSON.stringify({ base_version: GD.gs.steps.review.version, steps: GD.rv.steps, tasks: GD.rv.tasks || {}, added: GD.rv.added || {} }) });
        GD.rv = clone(GD.gs.steps.review); GD.dirty = false; toast("Review saved", "ok"); drawSteps(); }
      catch (e) { toast(e.message, "err"); }
    };
    $("#gdFreeze").onclick = async () => {
      try { GD.gs = await api(`/api/stereo/takes/${enc(GD.tid)}/gold/steps`, { method: "POST" }); toast(`${GD.gs.steps.gold.n} gold steps`, "ok"); viewGold(GD.tid, true); }
      catch (e) { toast(e.message, "err"); }
    };
  }

  // hand actions -----------------------------------------------------
  function handItems() {
    const ha = GD.d.hand_actions || {};
    const model = ["left", "right"].flatMap((s) => (ha[s] || []).filter((x) => x.source === "vlm" || x.source === "measured"))
      .map((x) => ({ id: x.id, hand: x.hand, start_s: x.start_s, end_s: x.end_s, action: x.action, verb: x.verb, object: x.object, machine: true, review: x.needs_review, checks: x.checks }));
    const added = Object.entries(GD.hr.added || {}).map(([id, a]) => ({ id, ...a, machine: false }));
    return [...model, ...added].map((x) => { const e = GD.hr.items?.[x.id] || {}; return { ...x, e, a: e.start_s ?? x.start_s, b: e.end_s ?? x.end_s,
      txt: e.action ?? x.action, vb: e.verb ?? x.verb, ob: e.object ?? x.object }; })
      .filter((x) => GD.filter === "both" || x.hand === GD.filter).sort((p, q) => p.a - q.a);
  }
  function drawHands() {
    const all = handItems(), g = GD.gs.hand_actions;
    const left = all.filter((x) => x.machine && !["accepted", "rejected"].includes(x.e.decision)).length;
    $("#gdEd").innerHTML = `<div class="gd-head"><div class="st-sub">Hand actions <span class="sub">${GD.gs.hand_actions?.undecided ?? 0} to decide in all${g?.gold ? ` · gold from version ${g.gold.review_version}` : ""}</span></div>
        <div class="gd-btns">${segHtml("gdFilt", [["both", "Both"], ["left", "Left"], ["right", "Right"]], GD.filter, "sm")}
        <button class="btn btn-sm btn-plain" id="gdAddL" title="Add a left-hand action the machine missed, at the playhead">${ICON.plus} Left</button>
        <button class="btn btn-sm btn-plain" id="gdAddR" title="Add a right-hand action the machine missed, at the playhead">${ICON.plus} Right</button>
        <button class="btn btn-sm" id="gdSave" ${GD.dirty ? "" : "disabled"}>${GD.dirty ? "Save" : "Saved"}</button>
        <button class="btn btn-sm btn-primary" id="gdFreeze" ${GD.dirty || GD.gs.hand_actions?.undecided ? "disabled" : ""}>Mark as gold</button></div></div>
      <p class="st-muted gd-note">"Out of view" and "idle" stretches are filled in by measurement and need no decision. ${left ? `${left} shown here still to decide.` : ""}</p>
      <div class="list flat gd-list">${all.map((x) => {
        const dec = x.e.decision || (x.machine ? "" : "accepted");
        const why = (x.checks || []).filter((c) => c.status !== "pass").map((c) => c.detail).join("; ");
        return `<div class="row gd-row gd-hrow ${dec}" data-id="${esc(x.id)}">
          <span class="tag ${x.hand === "left" ? "st-l" : "st-r"}">${x.hand === "left" ? "L" : "R"}</span>
          <button class="btn btn-plain btn-sm tnum gd-t" data-seek="${x.a}" title="Go to the start">${fmtT(x.a)}–${fmtT(x.b)}</button>
          <input class="field gd-txt" value="${esc(x.txt || "")}" placeholder="What the hand is doing: 'picking up a cylinder from the tray'" aria-label="Action">
          <select class="field gd-verb" aria-label="Verb">${VERBS.map((v) => `<option ${v === x.vb ? "selected" : ""}>${v}</option>`).join("")}</select>
          <input class="field gd-obj" value="${esc(x.ob || "")}" placeholder="object" aria-label="Object">
          <span class="gd-acts">${x.review ? `<span class="tag warn" title="${esc(why)}">!</span>` : ""}<button class="btn btn-icon btn-sm" data-edge="a" title="Start at the playhead">⇤</button><button class="btn btn-icon btn-sm" data-edge="b" title="End at the playhead">⇥</button>
          ${x.machine ? `<button class="btn btn-icon btn-sm gd-ok ${dec === "accepted" ? "on" : ""}" data-dec="accepted" title="Accept">${ICON.check}</button><button class="btn btn-icon btn-sm gd-no ${dec === "rejected" ? "on" : ""}" data-dec="rejected" title="Reject: the hand was not doing this">${ICON.x}</button>`
            : `<button class="btn btn-icon btn-sm gd-no" data-del="1" title="Remove this added action">${ICON.x}</button>`}</span></div>`; }).join("")}</div>`;
    segWire($("#gdFilt"), (v) => { GD.filter = v; drawHands(); });
    const find = (id) => { const x = handItems().find((y) => y.id === id) || all.find((y) => y.id === id); return { x, set: (k, v) => {
      if (x.machine) GD.hr.items[id] = { ...(GD.hr.items[id] || {}), [k]: v }; else GD.hr.added[id][k] = v;
    } }; };
    wireEditor(find, "action");
    document.querySelectorAll(".gd-verb").forEach((el) => (el.onchange = () => { find(el.closest(".gd-row").dataset.id).set("verb", el.value); mark(); }));
    document.querySelectorAll(".gd-obj").forEach((el) => (el.oninput = () => { find(el.closest(".gd-row").dataset.id).set("object", el.value); mark(); }));
    const add = (hand) => {
      const t = playhead(), id = `a${1 + Math.max(0, ...Object.keys(GD.hr.added || {}).map((k) => +k.slice(1) || 0))}`;
      GD.hr.added = { ...(GD.hr.added || {}), [id]: { hand, start_s: t, end_s: Math.min(t + 2, PL.t1), action: "", verb: "other", object: "" } };
      mark(); drawHands(); $(`[data-id="${id}"] .gd-txt`)?.focus();
    };
    $("#gdAddL").onclick = () => add("left"); $("#gdAddR").onclick = () => add("right");
    $("#gdSave").onclick = async () => {
      try { GD.gs = await api(`/api/stereo/takes/${enc(GD.tid)}/hand_review`, { method: "POST", body: JSON.stringify({ base_version: GD.gs.hand_actions.review.version, items: GD.hr.items, added: GD.hr.added || {} }) });
        GD.hr = clone(GD.gs.hand_actions.review); GD.dirty = false; toast("Review saved", "ok"); drawHands(); }
      catch (e) { toast(e.message, "err"); }
    };
    $("#gdFreeze").onclick = async () => {
      try { GD.gs = await api(`/api/stereo/takes/${enc(GD.tid)}/gold/hand_actions`, { method: "POST" }); toast(`${GD.gs.hand_actions.gold.n} gold hand actions`, "ok"); viewGold(GD.tid, true); }
      catch (e) { toast(e.message, "err"); }
    };
  }
  function wireEditor(find, textKey) {
    document.querySelectorAll(".gd-row").forEach((row) => {
      const id = row.dataset.id;
      row.querySelector(".gd-txt").oninput = (e) => { find(id).set(textKey, e.target.value); mark(); };
      row.querySelectorAll("[data-dec]").forEach((b) => (b.onclick = () => { const { x, set } = find(id); set("decision", x.e.decision === b.dataset.dec ? undefined : b.dataset.dec); mark(); GD.sec === "steps" ? drawSteps() : drawHands(); }));
      row.querySelectorAll("[data-edge]").forEach((b) => (b.onclick = () => {
        const { x, set } = find(id), t = playhead();
        const a = b.dataset.edge === "a" ? t : x.a, z = b.dataset.edge === "b" ? t : x.b;
        if (z - a < 0.05) return toast("The end has to come after the start", "err");
        set("start_s", a); set("end_s", z); mark(); GD.sec === "steps" ? drawSteps() : drawHands();
      }));
      row.querySelector("[data-del]")?.addEventListener("click", () => {
        if (GD.sec === "steps") delete GD.rv.added[id]; else delete GD.hr.added[id];
        mark(); GD.sec === "steps" ? drawSteps() : drawHands();
      });
    });
    document.querySelectorAll("#gdEd [data-seek]").forEach((b) => (b.onclick = () => seek(+b.dataset.seek)));
  }

  // 3D hands ----------------------------------------------------------
  async function gold3d() {
    $("#gdBody").innerHTML = `<div class="box"><div class="st-sub">Reading the check frames from the video <span class="spin"></span></div>
      <p class="st-muted">The first time, both eyes are read from the original files in one pass (about a minute). After that it is instant.</p></div>`;
    try { GD.fr = await api(`/api/stereo/takes/${enc(GD.tid)}/gold/frames`); }
    catch (e) { $("#gdBody").innerHTML = `<div class="box">${esc(e.message)}</div>`; return; }
    if (GD.sec !== "d3" || T.page !== "gold") return;
    GD.cur = Math.max(0, GD.fr.frames.findIndex((f) => !f.answer));
    if (GD.cur < 0) GD.cur = 0;
    $("#gdBody").innerHTML = `<div class="gd3">
      <div class="gd3-top"><div class="hc-strip gd3-strip" id="gdStrip"></div>
        <label class="st-ovr" title="Off: start each frame empty, so the gold is not biased towards the machine"><input type="checkbox" id="gdFromM"> Start from the machine's points</label></div>
      <div class="gd3-eyes"><div><div class="st-sub">Left eye</div><canvas id="gdCL" class="gd3-c"></canvas></div><div><div class="st-sub">Right eye</div><canvas id="gdCR" class="gd3-c"></canvas></div></div>
      <div class="gd3-side" id="gdSide"></div></div>`;
    $("#gdFromM").checked = store.get("stGoldScratch") !== "1";
    $("#gdFromM").onchange = (e) => { store.set("stGoldScratch", e.target.checked ? "0" : "1"); loadFrame(GD.cur, true); };
    for (const eye of ["L", "R"]) wireCanvas(eye);
    document.onkeydown = (e) => {
      if (e.target.closest("input,select,textarea")) return;
      if (e.key === "Enter") { e.preventDefault(); saveFrame(true); }
      else if (e.key === "ArrowRight") { e.preventDefault(); go(GD.cur + 1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); go(GD.cur - 1); }
      else if (e.key.toLowerCase() === "l") toggleHand("left");
      else if (e.key.toLowerCase() === "r") toggleHand("right");
      else if (/^[1-6]$/.test(e.key)) { GD.act.k = +e.key - 1; GD.curve = null; fetchCurve(); draw3d(); }
    };
    loadFrame(GD.cur);
  }
  function emptyHand() { return { visible: false, points: null }; }
  function loadFrame(i, reset = false) {
    const f = GD.fr.frames[i];
    GD.cur = i; GD.dirty = false; GD.curve = null;
    const fromM = $("#gdFromM")?.checked;
    if (f.answer && !reset) {
      GD.ans = { left: { visible: f.answer.left.visible, points: clone(f.answer.left.points) }, right: { visible: f.answer.right.visible, points: clone(f.answer.right.points) } };
    } else {
      GD.ans = { left: emptyHand(), right: emptyHand() };
      for (const s of ["left", "right"]) {
        const m = f.machine[s];
        if (m.mode !== "none" && fromM) GD.ans[s] = { visible: true, points: [0, 1, 2, 3, 4, 5].map((k) => ({ L: m.L ? m.L[k] : null, R: m.R ? m.R[k] : null })) };
      }
    }
    GD.fromMachine = !!fromM && !f.answer;
    if (f.answer) GD.fromMachine = f.answer.from_machine;
    GD.act = { side: GD.ans.right.visible || !GD.ans.left.visible ? "right" : "left", k: 0 };
    for (const eye of ["L", "R"]) {
      const img = new Image();
      img.onload = () => { GD.imgs[eye] = img; draw3d(); };
      img.src = `/api/stereo/takes/${enc(GD.tid)}/gold/frames/${f.i}/${eye}`;
    }
    strip3d(); side3d(); fetchCurve();
  }
  function strip3d() {
    $("#gdStrip").innerHTML = GD.fr.frames.map((f, i) => `<button class="hc-dot ${f.answer ? "done" : ""} ${i === GD.cur ? "cur" : ""}" data-i="${i}" title="Frame ${i + 1} · ${fmtT(f.t_s)}">${i + 1}</button>`).join("");
    document.querySelectorAll("#gdStrip .hc-dot").forEach((b) => (b.onclick = () => go(+b.dataset.i)));
  }
  function side3d() {
    const f = GD.fr.frames[GD.cur], X = f.answer || {};
    const hand = (s) => {
      const a = GD.ans[s], pts = a.points || [];
      return `<div class="gd3-hand ${GD.act.side === s ? "act" : ""}"><div class="gd3-hh"><span class="tag ${s === "left" ? "st-l" : "st-r"}">${s === "left" ? "Left" : "Right"} hand</span>
        <label class="st-ovr"><input type="checkbox" data-vis="${s}" ${a.visible ? "checked" : ""}> In view (${s[0].toUpperCase()})</label>
        <span class="st-muted">machine: ${esc(f.machine[s].mode)}</span></div>
        ${a.visible ? `<div class="gd3-pts">${GD.fr.points.map((n, k) => { const p = pts[k] || {}; const x3 = X[s]?.X?.[k];
          return `<button class="gd3-pt ${GD.act.side === s && GD.act.k === k ? "cur" : ""}" data-s="${s}" data-k="${k}"><b>${k + 1}</b> ${esc(n)}
            <span class="${p.L ? "ok" : "mute"}">L</span><span class="${p.R ? "ok" : "mute"}">R</span>${x3 ? `<span class="tnum ${x3.row_px > 4 ? "gd3-bad" : "st-muted"}" title="${x3.row_px > 4 ? "The two clicks are not on the same spot: they should be on the same row once the lenses are corrected" : "Distance from the camera, and how far apart the two clicks are vertically after lens correction"}">${(x3.X[2] * 1000).toFixed(0)} mm · row ${x3.row_px} px</span>` : ""}</button>`; }).join("")}</div>` : ""}</div>`;
    };
    $("#gdSide").innerHTML = `${hand("left")}${hand("right")}
      <div class="gd-btns"><button class="btn btn-sm btn-plain" id="gdPrev">${ICON.chevL}</button><button class="btn btn-sm btn-primary" id="gdSave3">Save and next</button><button class="btn btn-sm btn-plain" id="gdNext">${ICON.chevR}</button></div>
      <p class="st-muted gd-note">Pick a point (1–6), click it in the left eye, then click the same spot in the right eye: it can only lie on the guide line, so clicks snap to it.
        Drag to adjust. Double-click a point to mark it hidden in that eye. L / R toggle a hand; Enter saves and moves on; arrows move between frames.
        Depth and row error show after saving.</p>`;
    document.querySelectorAll("[data-vis]").forEach((c) => (c.onchange = () => toggleHand(c.dataset.vis, c.checked)));
    document.querySelectorAll(".gd3-pt").forEach((b) => (b.onclick = () => { GD.act = { side: b.dataset.s, k: +b.dataset.k }; GD.curve = null; fetchCurve(); side3d(); draw3d(); }));
    $("#gdSave3").onclick = () => saveFrame(true); $("#gdPrev").onclick = () => go(GD.cur - 1); $("#gdNext").onclick = () => go(GD.cur + 1);
  }
  function toggleHand(s, on) {
    const a = GD.ans[s];
    a.visible = on ?? !a.visible;
    if (a.visible && !a.points) a.points = [0, 1, 2, 3, 4, 5].map(() => ({ L: null, R: null }));
    GD.act = { side: s, k: 0 }; GD.dirty = true; side3d(); draw3d();
  }
  async function go(i) {
    if (i < 0 || i >= GD.fr.frames.length) return;
    if (GD.dirty && !(await saveFrame(false))) return;
    loadFrame(i);
  }
  async function saveFrame(next) {
    const f = GD.fr.frames[GD.cur];
    for (const s of ["left", "right"]) if (GD.ans[s].visible && GD.ans[s].points.some((p) => !p.L && !p.R)) { toast(`Every point of the ${s} hand needs a click in at least one eye (double-click marks a point hidden)`, "err"); return false; }
    try {
      const body = { left: GD.ans.left.visible ? GD.ans.left : { visible: false }, right: GD.ans.right.visible ? GD.ans.right : { visible: false }, from_machine: GD.fromMachine };
      f.answer = await api(`/api/stereo/takes/${enc(GD.tid)}/gold/frames/${f.i}`, { method: "POST", body: JSON.stringify(body) });
      GD.dirty = false;
      if (next && GD.cur + 1 < GD.fr.frames.length) loadFrame(GD.cur + 1); else { strip3d(); side3d(); }
      if (next && GD.cur + 1 >= GD.fr.frames.length) toast("All check frames saved", "ok");
      return true;
    } catch (e) { toast(e.message, "err"); return false; }
  }
  async function fetchCurve() {
    const p = GD.ans[GD.act.side]?.points?.[GD.act.k];
    if (!p || !p.L) { GD.curve = null; return; }
    try { const r = await api(`/api/stereo/takes/${enc(GD.tid)}/gold/epipolar?eye=L&x=${p.L[0]}&y=${p.L[1]}`); GD.curve = r.curve; draw3d(); } catch (_) {}
  }
  function cvGeom(eye) {
    const cv = $(eye === "L" ? "#gdCL" : "#gdCR"), img = GD.imgs[eye];
    const w = cv.clientWidth, h = Math.round(w * 9 / 16);
    return { cv, img, w, h };
  }
  function snapToCurve(x, y, w, h) {
    if (!GD.curve || GD.curve.length < 2) return [x, y];
    let best = null;
    for (let i = 1; i < GD.curve.length; i++) {
      const [ax, ay] = GD.curve[i - 1], [bx, by] = GD.curve[i];
      const dx = (bx - ax) * w, dy = (by - ay) * h, len = dx * dx + dy * dy || 1;
      const u = clamp(((x - ax) * w * dx + (y - ay) * h * dy) / len, 0, 1);
      const px = ax + u * (bx - ax), py = ay + u * (by - ay), dist = Math.hypot((px - x) * w, (py - y) * h);
      if (!best || dist < best[2]) best = [px, py, dist];
    }
    return best[2] < 30 ? [best[0], best[1]] : [x, y];
  }
  function wireCanvas(eye) {
    const { cv } = cvGeom(eye);
    const pos = (e) => { const r = cv.getBoundingClientRect(); return [clamp((e.clientX - r.left) / r.width, 0, 1), clamp((e.clientY - r.top) / r.height, 0, 1)]; };
    const near = (x, y) => {
      const { w, h } = cvGeom(eye);
      let best = null;
      for (const s of ["left", "right"]) (GD.ans[s].points || []).forEach((p, k) => { const q = p?.[eye]; if (q && GD.ans[s].visible) { const dd = Math.hypot((q[0] - x) * w, (q[1] - y) * h); if (dd < 10 && (!best || dd < best[2])) best = [s, k, dd]; } });
      return best;
    };
    cv.onpointerdown = (e) => {
      const [x, y] = pos(e), hit = near(x, y);
      const a = GD.ans[GD.act.side];
      if (hit) { GD.act = { side: hit[0], k: hit[1] }; GD.drag = eye; cv.setPointerCapture(e.pointerId); side3d(); }
      else if (a.visible) {
        const { w, h } = cvGeom(eye);
        a.points[GD.act.k][eye] = eye === "R" ? snapToCurve(x, y, w, h) : [x, y];
        GD.dirty = true;
        if (eye === "L") fetchCurve();
        else if (a.points[GD.act.k].L && GD.act.k < 5) { GD.act.k += 1; GD.curve = null; fetchCurve(); }
        side3d();
      }
      draw3d();
    };
    cv.onpointermove = (e) => {
      GD.hover = { eye, p: pos(e) };
      if (GD.drag === eye) {
        const [x, y] = pos(e), { w, h } = cvGeom(eye);
        GD.ans[GD.act.side].points[GD.act.k][eye] = eye === "R" ? snapToCurve(x, y, w, h) : [x, y];
        GD.dirty = true;
      }
      draw3d();
    };
    cv.onpointerup = () => { if (GD.drag === "L") fetchCurve(); GD.drag = null; side3d(); };
    cv.onpointerleave = () => { GD.hover = null; draw3d(); };
    cv.ondblclick = (e) => { const [x, y] = pos(e), hit = near(x, y); if (hit) { GD.ans[hit[0]].points[hit[1]][eye] = null; GD.dirty = true; side3d(); draw3d(); } };
  }
  function draw3d() {
    for (const eye of ["L", "R"]) {
      const { cv, img, h } = cvGeom(eye);
      if (!cv) return;
      const { ctx, w } = setupCanvas(cv, h);
      ctx.fillStyle = "#000"; ctx.fillRect(0, 0, w, h);
      if (img) ctx.drawImage(img, 0, 0, w, h);
      if (eye === "R" && GD.curve) {
        const path = () => { ctx.beginPath(); GD.curve.forEach(([x, y], i) => (i ? ctx.lineTo(x * w, y * h) : ctx.moveTo(x * w, y * h))); };
        ctx.strokeStyle = "rgba(0,0,0,.6)"; ctx.lineWidth = 4; path(); ctx.stroke();          // dark outline so the guide reads on any image
        ctx.strokeStyle = "#fff"; ctx.setLineDash([6, 4]); ctx.lineWidth = 1.6; path(); ctx.stroke(); ctx.setLineDash([]);
      }
      for (const s of ["left", "right"]) {
        const a = GD.ans[s];
        if (!a.visible) continue;
        a.points.forEach((p, k) => {
          const q = p?.[eye]; if (!q) return;
          const cur = GD.act.side === s && GD.act.k === k;
          ctx.fillStyle = pal()[s]; ctx.strokeStyle = "#fff"; ctx.lineWidth = cur ? 2.5 : 1.2;
          ctx.beginPath(); ctx.arc(q[0] * w, q[1] * h, cur ? 6 : 4.5, 0, 7); ctx.fill(); ctx.stroke();
          ctx.fillStyle = "#fff"; ctx.font = "600 10px system-ui, sans-serif"; ctx.fillText(POINT_SHORT[k], q[0] * w + 7, q[1] * h - 6);
        });
      }
      if (GD.hover?.eye === eye && img) {   // loupe: 3x around the pointer, in the corner away from it
        const [x, y] = GD.hover.p, size = 130, z = 3, sx = x * img.width, sy = y * img.height, src = size / z * img.width / w;
        const ox = x < 0.5 ? w - size - 8 : 8, oy = 8;
        ctx.save(); ctx.beginPath(); roundRect(ctx, ox, oy, size, size, 8); ctx.clip();
        ctx.drawImage(img, sx - src / 2, sy - src / 2, src, src, ox, oy, size, size);
        ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.lineWidth = 1; ctx.beginPath();
        ctx.moveTo(ox + size / 2, oy + size / 2 - 8); ctx.lineTo(ox + size / 2, oy + size / 2 + 8); ctx.moveTo(ox + size / 2 - 8, oy + size / 2); ctx.lineTo(ox + size / 2 + 8, oy + size / 2); ctx.stroke();
        ctx.restore();
      }
    }
  }

  return { render, icon, stop };
})();
