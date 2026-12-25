// fingersim ブラウザ UI。サーバが唯一の正（状態はすべてサーバから届くシーンとフレームで決まる）。
// このページは「コマンドを送る」「届いたフレームを描く」だけを行う薄いクライアント。

import { Plots } from "./plots.js";
import { SagittalView } from "./view.js";

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  for (const c of children) node.append(c);
  return node;
};

const JOINTS = ["mcp", "pip", "dip"];
const JOINT_LABEL = { mcp: "MP", pip: "PIP", dip: "DIP" };
const GROUPS = [
  ["joint", "関節の受動特性"],
  ["ligament", "靱帯・掌側板"],
  ["aponeurosis", "指背腱膜"],
  ["muscle", "筋・腱"],
];
const PRESET_LABEL = { bare: "なし（ぶらぶら）", passive_joints: "関節の受動組織", extensor_mechanism: "伸展機構", full: "すべて" };
const MUSCLE_LABEL = { edc: "総指伸筋 EDC", intrinsic: "骨間筋・虫様筋", fdp: "深指屈筋 FDP", fds: "浅指屈筋 FDS" };

const S = {
  meta: null, scene: null, frame: null, ws: null, connected: false,
  nextId: 1, pending: new Map(), throttles: new Map(), tissueRows: new Map(), muscleRows: new Map(),
  jointRows: new Map(), busy: new Set(), holdTimers: new Map(), lastDom: 0, lastPlot: 0, lastStatus: 0, retry: 0,
  notice: null, loopError: false, muscleKey: "", logIndex: new Map(),
};

const view = new SagittalView($("view"), $("tip"));
const plots = new Plots($("plot-time"), $("plot-phase"));

// ============================================================ 通信
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/v1/stream`);
  S.ws = ws;
  ws.onopen = () => { S.connected = true; S.retry = 0; setConn(); };
  ws.onclose = () => {
    S.connected = false; setConn();
    for (const [, p] of S.pending) p.reject(new Error("接続が切れました"));
    S.pending.clear();
    S.retry = Math.min(S.retry + 1, 6);
    setTimeout(connect, 300 * 2 ** S.retry);
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.t === "frame") onFrame(msg.frame);
    else if (msg.t === "scene") onScene(msg.scene);
    else if (msg.t === "events") {
      // 1 件の表示に失敗しても、同じメッセージの残りのイベントは表示する
      msg.events.forEach((ev) => { try { logEvent(ev); } catch (err) { console.warn("event not shown", ev, err); } });
    }
    else if (msg.t === "ack") {
      const p = S.pending.get(msg.id);
      if (!p) return;
      S.pending.delete(msg.id);
      if (msg.ok) p.resolve(msg.result); else p.reject(new Error(msg.error));
    } else if (msg.t === "hello") {
      S.notice = msg.protocol !== 1
        ? `サーバのプロトコル版 (${msg.protocol}) がこの画面と一致しません。ページを再読み込みしてください。` : null;
      if (S.notice) showBanner(S.notice, "warn");
    }
  };
}

function send(command) {
  return new Promise((resolve, reject) => {
    if (!S.connected) { reject(new Error("サーバに接続していません")); return; }
    const id = S.nextId++;
    S.pending.set(id, { resolve, reject });
    S.ws.send(JSON.stringify({ t: "cmd", id, command }));
  }).catch((err) => {
    logLine(`コマンドが拒否されました: ${err.message}`, "bad");
    throw err;
  });
}
const fire = (command) => send(command).catch(() => {});

// スライダ操作: 最新値だけを一定間隔で送る（ドラッグ中に溜めない）
function throttled(key, command, interval = 50) {
  let t = S.throttles.get(key);
  if (!t) { t = { timer: null, next: null, last: 0 }; S.throttles.set(key, t); }
  t.next = command;
  if (t.timer) return;
  const wait = Math.max(0, interval - (performance.now() - t.last));
  t.timer = setTimeout(() => {
    t.timer = null; t.last = performance.now();
    const cmd = t.next; t.next = null;
    if (cmd) fire(cmd);
  }, wait);
}

// 操作中の入力欄はサーバ値で上書きしない
function hold(node) {
  const key = node.id || node.dataset.key;
  const on = () => { clearTimeout(S.holdTimers.get(key)); S.busy.add(key); };
  const off = () => {
    clearTimeout(S.holdTimers.get(key));
    S.holdTimers.set(key, setTimeout(() => S.busy.delete(key), 400));
  };
  node.addEventListener("pointerdown", on);
  node.addEventListener("pointerup", off);
  node.addEventListener("pointercancel", off);
  node.addEventListener("keydown", on);
  node.addEventListener("keyup", off);
  node.addEventListener("blur", off);
}
const isBusy = (node) => S.busy.has(node.id || node.dataset.key);

// ============================================================ 画面の組み立て
function buildStatic() {
  const sel = $("scenario-select");
  sel.append(el("option", { value: "", textContent: "（選択して読み込む）" }));
  for (const s of S.meta.scenarios) sel.append(el("option", { value: s.id, textContent: s.name, title: s.description }));
  sel.addEventListener("change", async () => {
    if (!sel.value) return;
    const res = await fetch(`/api/v1/scenarios/${encodeURIComponent(sel.value)}`);
    if (res.ok) { plots.clear(); fire({ type: "load_scenario", scenario: await res.json() }); }
    sel.value = "";
  });

  const presets = $("presets");
  for (const [id, ids] of Object.entries(S.meta.tissue_presets)) {
    const b = el("button", { className: "small", textContent: PRESET_LABEL[id] || id });
    b.addEventListener("click", () => fire({ type: "set_tissues", tissues: ids }));
    presets.append(b);
  }

  const box = $("tissues");
  for (const [group, title] of GROUPS) {
    const items = S.meta.catalog.filter((t) => t.group === group);
    if (!items.length) continue;
    box.append(el("div", { className: "group-title", textContent: title }));
    for (const t of items) box.append(tissueRow(t));
  }

  const jbox = $("joints");
  for (const j of JOINTS) jbox.append(jointRow(j));

  $("btn-pause").addEventListener("click", togglePause);
  $("btn-step").addEventListener("click", () => fire({ type: "step", n: stepsFor(0.01) }));
  $("btn-reset").addEventListener("click", () => { plots.clear(); fire({ type: "reset" }); });
  $("speed-select").addEventListener("change", (e) => fire({ type: "set_speed", speed: Number(e.target.value) }));
  const setOption = (patch) => send({ type: "set_options", ...patch }).catch(showOptions);  // 拒否されたら元の表示に戻す
  $("opt-gravity").addEventListener("change", (e) => setOption({ gravity: e.target.value.split(",").map(Number) }));
  $("opt-integrator").addEventListener("change", (e) => setOption({ integrator: e.target.value }));
  $("opt-dt").addEventListener("change", (e) => setOption({ timestep: Number(e.target.value) }));
  $("opt-sites").addEventListener("change", (e) => { view.showSites = e.target.checked; });
  $("btn-record").addEventListener("click", () => {
    fire({ type: S.frame?.session?.recording ? "stop_recording" : "start_recording" }).then(refreshStatus);
  });
  $("file-scenario").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    const res = await fetch("/api/v1/scenario", { method: "POST", body: await file.text(), headers: { "Content-Type": "text/plain" } });
    if (res.ok) plots.clear();
    else logLine(`シナリオを読み込めません: ${(await res.json().catch(() => ({}))).detail || res.status}`, "bad");
  });
  document.addEventListener("keydown", (e) => {
    if (e.code === "Space" && !["INPUT", "SELECT", "BUTTON", "TEXTAREA", "SUMMARY", "A"].includes(e.target.tagName)) {
      e.preventDefault();  // ページのスクロールは常に止める
      if (!e.repeat) togglePause();
    }
  });
  view.labels = new Map(S.meta.catalog.map((t) => [t.id, t.label_ja]));
}

// 「-0.0」と表示しないための toFixed
// 数でない値（計算できなかった値は null で届く）は「—」にする
function fix(x, digits) {
  if (!Number.isFinite(x)) return "—";
  const s = x.toFixed(digits);
  return Number(s) === 0 ? s.replace("-", "") : s;
}

function togglePause() { fire({ type: S.frame?.session?.paused ? "resume" : "pause" }); }
function stepsFor(seconds) { return Math.max(1, Math.round(seconds / (S.frame?.diag?.timestep || 2e-4))); }

function tissueRow(t) {
  const check = el("input", { type: "checkbox", id: `tissue-${t.id}` });
  check.addEventListener("change", () => send({ type: check.checked ? "attach" : "detach", tissue: t.id })
    .catch(() => { check.checked = !!S.scene?.tissues.includes(t.id); }));  // 拒否されたらチェックを戻す
  const swatch = el("span", { className: "swatch" });
  swatch.style.background = `rgb(${t.color.slice(0, 3).map((v) => Math.round(v * 255)).join(",")})`;
  const name = el("label", { className: "name", htmlFor: check.id, textContent: t.label_ja });
  const fill = el("i");
  const value = el("b", { textContent: "" });
  const bar = el("div", { className: "tension", title: "張力 [N]" }, fill, value);
  if (t.group === "joint") bar.style.visibility = "hidden";
  const tuneBtn = el("button", { className: "small", textContent: "⚙" });
  tuneBtn.setAttribute("aria-label", `${t.label_ja} の調整（自然長・剛性）`);
  tuneBtn.setAttribute("aria-expanded", "false");
  const row = el("div", { className: "tissue off", title: `${t.label_en}\n${t.description_ja}` }, check, swatch, name, bar, tuneBtn);
  const wrap = el("div", {}, row);

  const tune = el("div", { className: "tune hidden" }, el("p", { textContent: t.description_ja }));
  const inputs = {};
  if (t.tunable.includes("slack_mm")) {
    const r = el("input", { type: "range", min: -3, max: 8, step: 0.25, value: 0 });
    r.dataset.key = `slack-${t.id}`;
    r.setAttribute("aria-label", `${t.label_ja} の延長 [mm]`);
    const o = el("output", { textContent: "0.00 mm" });
    r.addEventListener("input", () => {
      o.textContent = `${Number(r.value).toFixed(2)} mm`;
      throttled(`slack-${t.id}`, { type: "set_tissue_setting", tissue: t.id, slack_mm: Number(r.value) }, 90);
    });
    hold(r);
    tune.append(el("span", { textContent: "延長（たるみ）", title: "自然長の上乗せ。正で延長（弛緩・損傷）、負で短縮（拘縮）" }), r, o);
    inputs.slack = [r, o];
  }
  if (t.tunable.includes("stiffness_scale")) {
    const r = el("input", { type: "range", min: -1, max: 1, step: 0.05, value: 0 });
    r.dataset.key = `stiff-${t.id}`;
    r.setAttribute("aria-label", `${t.label_ja} の剛性倍率（対数）`);
    const o = el("output", { textContent: "×1.00" });
    r.addEventListener("input", () => {
      const k = 10 ** Number(r.value);
      o.textContent = `×${k.toFixed(2)}`;
      throttled(`stiff-${t.id}`, { type: "set_tissue_setting", tissue: t.id, stiffness_scale: k }, 90);
    });
    hold(r);
    tune.append(el("span", { textContent: t.group === "joint" ? "強さ" : "剛性" }), r, o);
    inputs.stiff = [r, o];
  }
  if (!t.tunable.length) tuneBtn.style.visibility = "hidden";
  tuneBtn.addEventListener("click", () => {
    const open = tune.classList.toggle("hidden") === false;
    tuneBtn.classList.toggle("on", open);
    tuneBtn.setAttribute("aria-expanded", String(open));
  });
  wrap.append(tune);
  S.tissueRows.set(t.id, { row, check, fill, value, bar, inputs, def: t });
  return wrap;
}

function jointRow(j) {
  const lock = el("input", { type: "checkbox", id: `lock-${j}` });
  const lockLabel = el("label", { htmlFor: lock.id, textContent: " 保持" });
  lockLabel.prepend(lock);
  lock.setAttribute("aria-label", `${JOINT_LABEL[j]} を保持`);
  const slider = el("input", { type: "range", id: `lockdeg-${j}`, min: -30, max: 120, step: 1, value: 0, disabled: true });
  slider.setAttribute("aria-label", `${JOINT_LABEL[j]} の保持角度 [°]`);
  const out = el("output", { textContent: "–" });
  lock.addEventListener("change", () => fire(lock.checked ? { type: "lock_joint", joint: j } : { type: "unlock_joint", joint: j }));
  slider.addEventListener("input", () => {
    const deg = Number(slider.value) + S.jointRows.get(j).base;
    out.textContent = `${fix(deg, 0)}°`;
    throttled(`lock-${j}`, { type: "lock_joint", joint: j, deg, rate_deg_s: 180 }, 60);
  });
  hold(slider);
  const kickExt = el("button", { className: "small", textContent: "◀ 伸展へ" });
  const kickFlex = el("button", { className: "small", textContent: "屈曲へ ▶" });
  kickExt.setAttribute("aria-label", `${JOINT_LABEL[j]} を伸展方向にはじく`);
  kickFlex.setAttribute("aria-label", `${JOINT_LABEL[j]} を屈曲方向にはじく`);
  kickExt.addEventListener("click", () => fire({ type: "kick", joint: j, deg_s: -400 }));
  kickFlex.addEventListener("click", () => fire({ type: "kick", joint: j, deg_s: 400 }));
  const torque = el("span", { textContent: "" });
  const kick = el("div", { className: "kick" }, el("span", { textContent: "はじく:" }), kickExt, kickFlex, torque);
  const row = el("div", { className: "joint-row" }, el("b", { textContent: JOINT_LABEL[j] }), lockLabel, slider, out, kick);
  S.jointRows.set(j, { lock, slider, out, torque, kickExt, kickFlex, base: 0 });
  return row;
}

function buildMuscles(scene) {
  const key = scene.muscles.map((m) => `${m.name}:${m.fmax}`).join(",");
  if (key === S.muscleKey && (S.muscleRows.size || !scene.muscles.length)) return;  // 操作中のスライダを壊さない
  S.muscleKey = key;
  const box = $("muscles");
  box.replaceChildren();
  S.muscleRows.clear();
  if (!scene.muscles.length) {
    box.append(el("p", { className: "muted", textContent: "筋（EDC・内在筋・FDP・FDS）を張り付けるとスライダが現れます。" }));
    return;
  }
  for (const m of scene.muscles) {
    const slider = el("input", { type: "range", id: `muscle-${m.name}`, min: 0, max: m.fmax, step: 0.1, value: 0 });
    const out = el("output", { textContent: "0.0 N" });
    slider.addEventListener("input", () => {
      out.textContent = `${Number(slider.value).toFixed(1)} N`;
      throttled(`muscle-${m.name}`, { type: "set_muscle_force", muscle: m.name, force: Number(slider.value) }, 40);
    });
    hold(slider);
    const label = el("label", { htmlFor: slider.id, textContent: MUSCLE_LABEL[m.name] || m.name, title: `能動張力 0〜${m.fmax} N` });
    box.append(el("div", { className: "slider-row" }, label, slider, out));
    S.muscleRows.set(m.name, { slider, out });
  }
}

// ============================================================ サーバからの更新
function onScene(scene) {
  S.scene = scene;
  view.setScene(scene);
  const attached = new Set(scene.tissues);
  const settings = scene.scenario.tissue_settings || {};
  for (const [id, r] of S.tissueRows) {
    r.check.checked = attached.has(id);
    r.row.classList.toggle("off", !attached.has(id));
    const st = settings[id] || { slack_mm: 0, stiffness_scale: 1 };
    if (r.inputs.slack && !isBusy(r.inputs.slack[0])) {
      setRange(r.inputs.slack[0], st.slack_mm, -3, 8);
      r.inputs.slack[1].textContent = `${st.slack_mm.toFixed(2)} mm`;
    }
    if (r.inputs.stiff && !isBusy(r.inputs.stiff[0])) {
      setRange(r.inputs.stiff[0], Math.log10(st.stiffness_scale), -1, 1);
      r.inputs.stiff[1].textContent = `×${st.stiffness_scale.toFixed(2)}`;
    }
  }
  buildMuscles(scene);
  showOptions();
  refreshStatus();
}

// スライダに値を入れる。既定の範囲 [lo, hi] に収まらない値（シナリオで指定されたもの）なら範囲のほうを広げる
function setRange(slider, value, lo, hi) {
  slider.min = Math.min(lo, value);
  slider.max = Math.max(hi, value);
  slider.value = value;
}

function showOptions() {
  const opt = S.scene?.scenario.options;
  if (!opt) return;
  setSelect($("opt-gravity"), opt.gravity.join(","));
  setSelect($("opt-integrator"), opt.integrator);
  setSelect($("opt-dt"), String(opt.timestep));
}

function setSelect(sel, value) {
  const match = [...sel.options].find((o) => o.value === value || Number(o.value) === Number(value));
  if (match) sel.value = match.value;
  else { sel.append(el("option", { value, textContent: `${value}（シナリオ指定）` })); sel.value = value; }
}

function onFrame(frame) {
  S.frame = frame;
  view.frame = frame;
  if (S.scene && frame.epoch === S.scene.epoch) plots.push(frame);
}

function updateDom(frame) {
  $("st-time").textContent = frame.time.toFixed(3);
  const ses = frame.session;
  const rtf = ses.paused ? 0 : ses.realtime_factor;
  $("st-rtf").textContent = ses.paused ? "停止中" : rtf.toFixed(2);
  $("st-rtf-pill").className = `pill ${ses.paused ? "" : rtf < 0.9 * ses.speed ? "warn" : "ok"}`;
  $("btn-pause").textContent = ses.paused ? "▶ 再開" : "⏸ 一時停止";
  $("btn-pause").classList.toggle("primary", ses.paused);
  if (document.activeElement !== $("speed-select")) setSelect($("speed-select"), String(ses.speed));
  $("btn-record").textContent = ses.recording ? "■ 記録を停止" : "● 時系列の記録を開始";
  $("btn-record").classList.toggle("on", ses.recording);

  const rows = JOINTS.map((j) => {
    const v = frame.joints[j];
    return `<tr><td>${JOINT_LABEL[j]}</td><td>${fix(v.deg, 1)}°</td><td>${fix(v.deg_s, 0)}°/s</td></tr>`;
  }).join("");
  $("angles").innerHTML = `<table><tr><td></td><td>角度</td><td>角速度</td></tr>${rows}</table>`;

  for (const [id, r] of S.tissueRows) {
    const st = frame.strings[id];
    if (!st) { r.fill.style.width = "0"; r.value.textContent = ""; r.bar.classList.remove("slack"); continue; }
    const taut = st.tension > 1e-3;
    r.fill.style.width = `${Math.min(100, (st.tension / 10) * 100)}%`;
    // 張力が数でない（計算できなかった値は null で届く）ときは、数字の代わりに「—」を出す
    r.value.textContent = !taut ? "たるみ" : Number.isFinite(st.tension) ? `${st.tension.toFixed(2)} N` : "—";
    r.bar.classList.toggle("slack", !taut);
  }
  for (const [name, r] of S.muscleRows) {
    const f = frame.strings[name]?.target;
    if (f === undefined || isBusy(r.slider)) continue;
    r.slider.value = f; r.out.textContent = `${f.toFixed(1)} N`;
  }
  for (const j of JOINTS) {
    const r = S.jointRows.get(j), v = frame.joints[j];
    r.lock.checked = v.locked;
    r.slider.disabled = !v.locked;
    r.kickExt.disabled = r.kickFlex.disabled = v.locked;
    if (!isBusy(r.slider)) {
      // 保持中は指令値（lock_deg はそこへ向かう途中の値）。何周も回った関節では、360° の整数倍を除いた
      // 近くの角度をスライダに出し、差分を base に持つ（1 目盛り動かして数千度も巻き戻さないため）。
      const shown = v.locked ? (v.lock_goal_deg ?? v.lock_deg) : v.deg;
      const near = shown - 360 * Math.round(shown / 360);
      const inRange = Math.max(-30, Math.min(120, near));
      r.base = Math.round(shown - inRange);
      r.slider.value = shown - r.base;
      r.out.textContent = v.locked ? `${fix(shown, 0)}°` : "–";
    }
    r.torque.textContent = v.locked ? `保持トルク ${fix(v.lock_torque * 1000, 1)} mN·m` : "";
  }
  if (ses.recording && performance.now() - S.lastStatus > 1000) refreshStatus();
  updateDiag(frame);
  if (frame.diag.halted) {
    showBanner(`計算が発散したため停止しました（${frame.diag.halted}）。直前の状態を表示しています。刻み幅を小さくするか剛性を下げて「リセット」してください。`, "bad");
  } else if (frame.diag.chattering.length) {
    showBanner(`張力が高速に振動しています（${frame.diag.chattering.join(", ")}）。「計算の設定」で刻み幅を小さくしてください。`, "warn");
  } else if (S.notice) showBanner(S.notice, "warn");
  else hideBanner();
}

function updateDiag(frame) {
  const d = frame.diag, e = frame.energy, ses = frame.session, sc = S.scene;
  const items = [];
  const add = (k, v, cls = "", title = "") => items.push([k, v, cls, title]);
  const ms = (x) => `${Number((x * 1000).toPrecision(4))} ms`;
  const refined = sc?.timestep_requested && sc.timestep_requested > d.timestep * 1.0001;
  // 自動（auto）は、関節が速く回っている間と、数値誤差でエネルギーが湧いた後、1 ステップをさらに分けて積分する
  const split = d.substeps > 1 ? `、いま 1/${d.substeps} に細分${d.refine > 1 ? `（うち 1/${d.refine} は固定）` : ""}` : "";
  add("積分器", `${d.integrator}（刻み ${ms(d.timestep)}${refined ? `、指定 ${ms(sc.timestep_requested)} を自動で細分化` : ""}${split}）`,
    d.refine > 1 ? "warn" : "", sc?.integrator_reason || "");
  const lim = d.rate_limit;
  add("最速モード × 刻み", lim ? `${d.rate_dt.toFixed(2)} / 目安 ${lim}` : "陰解法: 限界なし",
    d.stable === false ? "bad" : lim && d.rate_dt > 0.92 * lim ? "warn" : "ok",
    "いま張っている索と減衰が作る最も速いモードの固有値 |λ| × 刻み幅。陽解法ではこの値が目安を超えると発散するか、"
    + "索が張る / たるむを繰り返して張力がずれる。「自動」は最悪の場合（全ての索が張り、結節点がレール端に当たった状態）でも"
    + "余裕が残るように刻みを決めている");
  const mJ = (x) => `${fix(x * 1e3, Math.abs(x) < 1e-4 ? 4 : 2)} mJ`;
  // 保持角を動かしている間とその直後（RK4 のみ）は、保持の仕事を収支から逆算するので、この検査は働かない
  const paused = e.check_paused ? "〔保持角の操作中: 検査は休止〕" : "";
  add("湧いたエネルギー", `${mJ(e.created)}（相対 ${e.created_rel.toExponential(1)}）${paused}`,
    e.created_rel > 0.05 ? "bad" : e.created_rel > 5e-3 ? "warn" : "ok",
    "散逸の累積が減った分の最大値。受動的な系では 0 のはずで、有意に正なら経路の飛びや積分の不安定でエネルギーが湧いている。"
    + "RK4 では、保持角を動かしている間とその直後 0.02 秒は、この値と残差は増えない（保持の仕事を収支から逆算するため、検査が休む）");
  add("散逸したエネルギー", mJ(e.dissipated), "",
    "筋・外力・関節保持がした仕事のうち、力学的エネルギーとして残らなかった量（物理的な減衰 + 数値減衰）");
  if (d.integrator === "RK4") {
    add("エネルギー収支の残差", `${e.residual.toExponential(2)} J（相対 ${e.residual_rel.toExponential(1)}）${paused}`,
      Math.abs(e.residual_rel) > 1e-4 ? "warn" : "ok",
      "力学的エネルギーの変化から筋・減衰・拘束・外力の仕事を引いた残り。RK4 ではほぼ 0 になるべき量");
  }
  add("腱経路の不連続", `${d.path_jumps} 回`, d.path_jumps ? "bad" : "ok", "腱長が跳んだ回数。0 でなければモデルかエンジンの異常");
  if (d.unresolved_steps) add("粗すぎたステップ", `${d.unresolved_steps} 回`, "warn", "1 ステップの関節回転が大きすぎて、腱経路の連続性を確認できなかったステップ数");
  add("張力チャタリング", `${d.chatter_events} 回`, d.chatter_events ? "warn" : "ok", "索の張る/たるむが高速に切り替わり続けた回数");
  add("計算速度", `${Math.round(ses.step_rate).toLocaleString()} ステップ/s（負荷 ${(ses.load * 100).toFixed(0)}%）`, ses.load > 0.9 && !ses.paused ? "warn" : "");
  if (d.ramping.length) add("張り付け中", d.ramping.join(", "), "", "新しい組織の剛性を 0 から滑らかに立ち上げている");
  if (sc) {
    add("モデル", `${sc.tissues.length} 組織 / ${(d.model_hash || sc.model_hash).slice(0, 10)}…`, "", "モデルのハッシュ（同じなら同じモデル）");
    if (sc.warnings.length) add("警告", sc.warnings.join(" / "), "warn");
  }
  if (S.meta) add("エンジン", `MuJoCo ${S.meta.versions.mujoco} / fingersim ${S.meta.versions.fingersim}`);
  const dl = $("diag");
  dl.replaceChildren();
  for (const [k, v, cls, title] of items) dl.append(el("dt", { textContent: k, title }), el("dd", { textContent: v, className: cls, title }));
}

async function refreshStatus() {
  S.lastStatus = performance.now();
  try {
    const st = await (await fetch("/api/v1/status")).json();
    $("run-info").textContent = st.run_dir
      ? `実行記録: ${st.run_dir}（コマンドとチェックポイントは常時記録。時系列 ${st.trajectory_rows} 行）`
      : "実行記録は無効です（--no-record）。";
  } catch { /* 接続断は別途表示 */ }
}

// ============================================================ 表示の補助
function setConn() {
  const c = $("conn");
  c.textContent = S.connected ? "接続中" : "未接続（再接続を試行中）";
  c.className = `pill ${S.connected ? "ok" : "bad"}`;
}
function showBanner(text, kind) {
  const b = $("banner");
  if (b.dataset.text === text) return;
  b.dataset.text = text; b.textContent = text;
  b.className = `banner ${kind === "warn" ? "warn" : ""}`;
}
function hideBanner() { const b = $("banner"); b.dataset.text = ""; b.className = "banner hidden"; }

const tissueName = (id) => S.meta?.catalog.find((t) => t.id === id)?.label_ja || id;
function logEvent(ev) {
  const names = (ids) => ids.map(tissueName).join("、");
  let text = null, cls = "";
  switch (ev.type) {
    case "built": text = `モデルを構築（${ev.tissues.length} 組織、${ev.integrator}）`; break;
    case "reset": text = "リセット"; break;
    case "rebuilt": {
      const parts = [];
      if (ev.added.length) parts.push(`張り付け: ${names(ev.added)}`);
      if (ev.removed.length) parts.push(`取り外し: ${names(ev.removed)}`);
      if (parts.length) text = parts.join(" / ");
      else if (ev.cause === "lock_joint") text = "関節の保持を変更";
      else if (ev.cause === "unlock_joint") text = "関節の保持を解除";
      else if (ev.cause === "set_tissue_setting") text = "組織の自然長・剛性を変更";
      else text = `計算の設定を変更（${ev.integrator}、刻み ${Number((ev.timestep * 1000).toPrecision(4))} ms）`;
      break;
    }
    case "halted": text = `発散を検出して停止: ${ev.reason}`; cls = "bad"; break;
    case "node_overrun": {
      const where = ev.drum ? "ドラムの内側に入った" : "隣の経由点を通り抜けた";
      text = `結節点 ${ev.node} が端止めを ${Number(ev.overrun_mm).toFixed(1)} mm 越えて${where}。`
           + "端止めの索が負荷に負けていて、ここから先はモデルの適用範囲外（減衰・筋力・端止めの硬さを確認）";
      cls = "bad";
      break;
    }
    case "path_jump":
      text = `腱経路の不連続: ${ev.tendon}（${ev.size_mm.toFixed(3)} mm）`;
      // 原因が分かる場合: 端止めの索が負荷に負けて、結節点がドラムの円筒の内側に入った（モデルの適用範囲外）
      if (ev.node) {
        const where = ev.drum ? "ドラムの内側に入った" : "隣の経由点を通り抜けた";
        text += `。結節点 ${ev.node} が端止めを ${Number(ev.overrun_mm).toFixed(1)} mm 越えて${where}（モデルの適用範囲外）`;
      }
      cls = "bad";
      break;
    case "tension_chatter": text = `張力チャタリング: ${ev.tendon}`; cls = "warn"; break;
    case "node_stop": {
      // 係留索の名前 rein_<結節点>_<lo|hi> を読める形に直す（lo = 近位端、hi = 遠位端）
      const m = /^rein_(.+)_(lo|hi)$/.exec(String(ev.string));
      text = m ? `結節点 ${m[1]} がレールの${m[2] === "lo" ? "近位" : "遠位"}端に到達（端止めの索が張った）`
               : `結節点がレール端に到達: ${ev.string}`;
      cls = "warn";
      break;
    }
    case "overstretched":
      // phase: "pose" = 初期姿勢の時点で、"run" = 実行中に（保持角で関節を回して巻き取った、何周も回った関節に張り付けた、など）
      text = ev.phase === "run"
        ? `索の張力が桁違いに大きくなっています（${ev.string}: ${ev.max_tension_N.toFixed(0)} N）。保持角で関節を回して索を巻き取ったか、何周も回った関節に組織を張り付けた可能性があります（保持を解くか、保持角を戻してください）`
        : `この姿勢では索が大きく引き伸ばされています（${ev.string}: ${ev.max_tension_N.toFixed(0)} N）。組織が付いたままでは取り得ない姿勢です`;
      cls = "warn"; break;
    case "energy_created":
      text = `数値誤差でエネルギーが湧いています（収支の ${(ev.relative * 100).toFixed(1)}%、積分器 ${ev.integrator}）。1 次精度の積分器や粗い刻みで、減衰の無い状態に強い力を掛けると起きます。計算の設定で積分器を「自動」に戻すか、刻み幅を小さくしてください`;
      cls = "warn"; break;
    case "step_refined":
      text = `数値誤差でエネルギーが湧いたため、以後の刻みを 1/${ev.factor}（${Number((ev.timestep * 1000).toPrecision(3))} ms）に細かくしました`
           + `（湧いた量は収支の ${(ev.relative * 100).toFixed(2)}%）。リセットか計算の設定変更で元に戻ります`;
      cls = "warn"; break;
    case "unresolved_step":
      text = `関節の動きが速すぎます（1 ステップで ${ev.deg_per_step.toFixed(0)}°）。この間は腱経路の連続性を確認できません。刻み幅を小さくしてください`;
      cls = "warn"; break;
    case "lock_reached": text = `${JOINT_LABEL[ev.joint]} が保持角 ${fix(ev.deg, 0)}° に到達`; break;
    case "command_failed": text = `内部エラー: ${ev.error}`; cls = "bad"; break;
    case "crashed": text = `シミュレーションが異常終了: ${ev.detail}`; cls = "bad"; break;
    case "events_dropped": text = `イベント ${ev.count} 件を省略`; cls = "warn"; break;
    default: return; // control / ramp_done などは表示しない
  }
  logLine(text, cls, ev.time);
}
// 同じ内容が最近の数行にあれば、行を増やさず回数を数えて先頭へ動かす。スライダのドラッグ（設定変更が 1 秒に
// 十数回）や、レール端で跳ね続ける結節点（毎秒数十件）で、停止や不連続の記録が流れ去らないようにするため。
const LOG_RECENT = 8, LOG_MAX = 80;
function logLine(text, cls = "", time = S.frame?.time) {
  const list = $("events");
  const stamp = Number.isFinite(time) ? `${time.toFixed(2)}s` : "";
  const seen = S.logIndex.get(text);
  if (seen && seen.li.parentNode === list && [...list.children].indexOf(seen.li) < LOG_RECENT) {
    seen.n += 1;
    seen.li.replaceChildren(el("time", { textContent: stamp }), `${text}（×${seen.n}）`);
    list.prepend(seen.li);
    return;
  }
  const li = el("li", { className: cls });
  li.append(el("time", { textContent: stamp }), text);
  list.prepend(li);
  S.logIndex.set(text, { li, n: 1 });
  while (list.children.length > LOG_MAX) list.lastChild.remove();
  if (S.logIndex.size > 4 * LOG_MAX) {
    for (const [k, v] of S.logIndex) if (v.li.parentNode !== list) S.logIndex.delete(k);
  }
}

function loop(now) {
  requestAnimationFrame(loop);  // 先に次の回を予約する（下で例外が出ても描画ループを止めない）
  try {
    view.draw();
    if (S.frame && now - S.lastDom > 80) { S.lastDom = now; updateDom(S.frame); }
    if (now - S.lastPlot > 50) { S.lastPlot = now; plots.draw(); }
  } catch (err) {
    if (!S.loopError) { S.loopError = true; logLine(`表示エラー: ${err.message}`, "bad"); }
  }
}

async function main() {
  setConn();
  S.meta = await (await fetch("/api/v1/meta")).json();
  buildStatic();
  connect();
  requestAnimationFrame(loop);
}
main().catch((err) => showBanner(`初期化に失敗しました: ${err.message}`, "bad"));
