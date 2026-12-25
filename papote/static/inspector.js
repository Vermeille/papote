/* Papote Model Inspector — Interactive Frontend (Zero External Dependencies) */

const APP = {
  status: null,
  catalog: null,
  tokens: [],
  selectedTokIdx: null,
  colorMode: "prob",
  generating: false,
  abortCtrl: null,
  traceData: null,
  gateView: "combined",
  selectedHead: { layer: 0, head: 0 },
  attnDir: "out",
  hideBos: false,
  attnViz: "matrix",
  multiHeadArcs: false,
  arcHover: null,
  galleryRoleFilter: "All",
  galleryLayerFilter: "All",
  pairsData: null,
  pairsAxisFilter: null,
  activeOpenSuite: "psychology_depth",
  openResults: {},
  vibeResults: null,
  liveEval: null,
  gatesLoaded: false,
};

const $ = (id) => document.getElementById(id);

function isMobileViewport() {
  return window.innerWidth <= 820;
}

function isPhoneViewport() {
  return window.innerWidth <= 768;
}

function isTouchInput(ev) {
  return (ev && ev.pointerType === "touch") || window.matchMedia("(hover: none)").matches || isPhoneViewport();
}

function setTopbarDrawer(open) {
  const bar = $("topbar");
  const btn = $("btn-mobile-ckpt");
  if (!bar || !btn) return;
  bar.classList.toggle("drawer-open", !!open);
  btn.setAttribute("aria-expanded", open ? "true" : "false");
}

function openTokenSheet() {
  if (!isMobileViewport()) return;
  $("token-drawer")?.classList.add("sheet-open");
  $("drawer-backdrop")?.classList.add("open");
}

function closeTokenSheet() {
  $("token-drawer")?.classList.remove("sheet-open");
  $("drawer-backdrop")?.classList.remove("open");
}

function updateSamplerSummary() {
  const el = $("sampler-summary-pills");
  if (!el) return;
  const t = parseFloat($("sl-temp").value).toFixed(2);
  const p = parseFloat($("sl-topp").value).toFixed(2);
  const k = $("sl-topk").value;
  const m = $("sl-maxtok").value;
  el.textContent = `T=${t} · p=${p} · k=${k} · ${m}t`;
}

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtTok(s) {
  return String(s ?? "")
    .replace(/\n/g, "↵")
    .replace(/\t/g, "⇥")
    .replace(/^ /, "·");
}

function toast(msg, isErr = false) {
  const el = $("toast-bar");
  el.textContent = msg;
  el.style.color = isErr ? "var(--bad)" : "var(--accent)";
  clearTimeout(APP._toastTimer);
  if (msg) {
    APP._toastTimer = setTimeout(() => { el.textContent = ""; }, 5000);
  }
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

// =========================================================================
// THEME & NAVIGATION
// =========================================================================

function initTheme() {
  const saved = localStorage.getItem("papote_theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  $("btn-theme").textContent = saved === "dark" ? "☀" : "☾";
  $("btn-theme").onclick = () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("papote_theme", next);
    $("btn-theme").textContent = next === "dark" ? "☀" : "☾";
    renderTokenStream();
  };
}

function switchTab(tabName) {
  closeTokenSheet();
  setTopbarDrawer(false);
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  const activeTab = document.querySelector(`.tab[data-tab="${tabName}"]`);
  if (activeTab && isPhoneViewport()) {
    activeTab.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
  }
  if (tabName === "anatomy" && !APP.gatesLoaded && APP.status?.model?.loaded) {
    loadGatesAnatomy();
  }
  if (tabName === "attn" && !APP.traceData && APP.status?.model?.loaded) {
    runTrace();
  }
}

function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT") return;
    const map = { "1": "gen", "2": "attn", "3": "dla", "4": "probes", "5": "anatomy" };
    if (map[e.key]) switchTab(map[e.key]);
  });
}

// =========================================================================
// STATUS & CHECKPOINT SWITCHING
// =========================================================================

function renderModelPills(m) {
  const el = $("model-pills");
  const mobLbl = $("mobile-model-lbl");
  if (!m || !m.loaded) {
    el.innerHTML = `<span class="pill pill-warn">No checkpoint loaded</span>`;
    if (mobLbl) mobLbl.textContent = "Load Model";
    return;
  }
  if (mobLbl) mobLbl.textContent = `${m.model_spec} · ${m.params_total_m}M`;
  const feats = [
    m.gate_mode === "elementwise" ? "Qwen" : null,
    m.post_gate === "feat64" ? "PostGate" : null,
    m.k_norm ? "KNorm" : null,
    m.dense_residual ? "Dense" : null,
  ].filter(Boolean).join("+") || "Plain";
  const vram = m.vram ? ` · ${Math.round(m.vram.allocated_mb)}/${Math.round(m.vram.total_mb)} MB` : "";
  el.innerHTML = `
    <span class="pill pill-accent">${esc(m.model_spec)}</span>
    <span class="pill">${m.params_total_m}M <span class="muted">(${m.params_backbone_m}M bb)</span></span>
    <span class="pill">D=${m.hidden_size} L=${m.num_layers} H=${m.num_heads}</span>
    <span class="pill">${esc(feats)}</span>
    <span class="pill">${esc(m.device.toUpperCase())}${esc(vram)}</span>
  `;
}

function renderSavedList(files) {
  $("saved-count").textContent = String(files.length);
  $("saved-list").innerHTML = files
    .map((f) => `<li><a href="generated/${encodeURIComponent(f)}" target="_blank">${esc(f)}</a></li>`)
    .join("");
}

async function refreshStatus() {
  const st = await apiJson("/api/status");
  APP.status = st;
  renderModelPills(st.model);
  renderSavedList(st.saved_files || []);

  const sel = $("ckpt-select");
  const cur = st.model?.ckpt_path || "";
  sel.innerHTML = "";
  if (!st.checkpoints.length) {
    sel.innerHTML = `<option value="">(no local checkpoints found)</option>`;
  } else {
    for (const c of st.checkpoints) {
      const opt = document.createElement("option");
      opt.value = c.path;
      opt.textContent = `${c.name} (${c.size_mb} MB)${c.is_bf16 ? " · bf16" : ""}`;
      if (c.path === cur) opt.selected = true;
      sel.appendChild(opt);
    }
  }
  renderReferenceLeaderboard(st.references || [], APP.liveEval);
}

async function loadCheckpointUI() {
  const custom = $("ckpt-custom").value.trim();
  const path = custom || $("ckpt-select").value;
  if (!path) return toast("Select or enter a checkpoint path.", true);
  const device = $("device-select").value;
  const btn = $("btn-load-ckpt");
  btn.disabled = true;
  toast(`Loading ${path}...`);
  try {
    const res = await apiJson("/api/load", {
      method: "POST",
      body: JSON.stringify({ path, device }),
    });
    APP.gatesLoaded = false;
    APP.traceData = null;
    APP.pairsData = null;
    APP.liveEval = null;
    renderModelPills(res.model);
    toast(`Loaded ${res.model.ckpt_name} on ${res.model.device}`);
    setTopbarDrawer(false);
    await refreshStatus();
    if (document.querySelector(".tab.active")?.dataset.tab === "anatomy") {
      loadGatesAnatomy();
    }
  } catch (e) {
    toast(`Load failed: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

// =========================================================================
// TAB 1: GENERATE & TOKEN X-RAY
// =========================================================================

function tokenBgColor(tok) {
  if (APP.colorMode === "plain") return "transparent";
  const dark = document.documentElement.getAttribute("data-theme") !== "light";
  const a = dark ? 0.30 : 0.28;
  if (APP.colorMode === "prob") {
    if (tok.prob === null || tok.prob === undefined) return "transparent";
    const p = Math.max(0, Math.min(1, tok.prob));
    const hue = Math.round(p * 145); // 0=red -> 45=amber -> 145=emerald
    return `hsla(${hue}, 80%, ${dark ? 45 : 52}%, ${a})`;
  }
  if (APP.colorMode === "entropy") {
    if (tok.entropy_bits === null || tok.entropy_bits === undefined) return "transparent";
    const t = Math.max(0, Math.min(1, tok.entropy_bits / 8.0));
    const hue = Math.round((1 - t) * 165); // teal (low H) -> coral (high H)
    return `hsla(${hue}, 82%, ${dark ? 46 : 52}%, ${a})`;
  }
  if (APP.colorMode === "bpb") {
    if (tok.bpb === null || tok.bpb === undefined) return "transparent";
    const t = Math.max(0, Math.min(1, tok.bpb / 3.0));
    const hue = Math.round((1 - t) * 155);
    return `hsla(${hue}, 82%, ${dark ? 46 : 52}%, ${a})`;
  }
  return "transparent";
}

function renderColorLegend() {
  const el = $("color-legend");
  if (APP.colorMode === "plain") {
    el.innerHTML = `<span>Plain text mode · click any token to inspect top-10 distribution</span>`;
    return;
  }
  const labels = {
    prob: ["Low prob (0%)", "High prob (100%)", "linear-gradient(90deg, hsla(0,80%,48%,.7), hsla(45,80%,48%,.7), hsla(145,80%,48%,.7))"],
    entropy: ["Confident (0 bits)", "Uncertain (8+ bits)", "linear-gradient(90deg, hsla(165,80%,48%,.7), hsla(60,80%,48%,.7), hsla(0,80%,48%,.7))"],
    bpb: ["Easy (0 BPB)", "Surprising (3+ BPB)", "linear-gradient(90deg, hsla(155,80%,48%,.7), hsla(55,80%,48%,.7), hsla(0,80%,48%,.7))"],
  };
  const [lo, hi, grad] = labels[APP.colorMode];
  el.innerHTML = `<span>${lo}</span><span class="legend-grad" style="background:${grad}"></span><span>${hi}</span><span class="muted">· Dashed underline = prompt tokens</span>`;
}

function makeTokenSpan(tok, idx) {
  const sp = document.createElement("span");
  sp.className = "tok" + (tok.is_prompt ? " is-prompt" : "") + (APP.selectedTokIdx === idx ? " selected" : "");
  sp.dataset.idx = String(idx);
  sp.textContent = tok.text;
  sp.style.background = tokenBgColor(tok);
  const pStr = tok.prob != null ? `p=${(tok.prob * 100).toFixed(1)}%` : "start";
  const hStr = tok.entropy_bits != null ? ` H=${tok.entropy_bits}b` : "";
  const bStr = tok.bpb != null ? ` bpb=${tok.bpb}` : "";
  sp.title = `[#${idx}] ${JSON.stringify(tok.text)} (id=${tok.id}) · ${pStr}${hStr}${bStr}`;
  sp.onclick = () => selectToken(idx);
  return sp;
}

function renderTokenStream() {
  const box = $("token-stream");
  if (!APP.tokens.length) {
    box.innerHTML = `<div class="empty-hint">Click <strong>Generate</strong> (or press <code>Ctrl+Enter</code>) to stream tokens with live probability, entropy &amp; UTF-8 BPB telemetry.</div>`;
    renderColorLegend();
    return;
  }
  box.innerHTML = "";
  const frag = document.createDocumentFragment();
  APP.tokens.forEach((tok, idx) => frag.appendChild(makeTokenSpan(tok, idx)));
  box.appendChild(frag);
  renderColorLegend();
}

function prefixTextBefore(idx) {
  return APP.tokens.slice(0, idx).map((t) => t.text).join("");
}

function fullStreamText() {
  return APP.tokens.map((t) => t.text).join("");
}

function selectToken(idx, opts = {}) {
  const { openSheet = true } = opts;
  APP.selectedTokIdx = idx;
  document.querySelectorAll("#token-stream .tok.selected").forEach((el) => el.classList.remove("selected"));
  const active = document.querySelector(`#token-stream .tok[data-idx="${idx}"]`);
  if (active) active.classList.add("selected");

  const tok = APP.tokens[idx];
  if (!tok) return;
  $("ti-badge").textContent = `pos #${idx} · id ${tok.id}`;
  const pPct = tok.prob != null ? `${(tok.prob * 100).toFixed(2)}%` : "—";
  const bars = (tok.topk || [])
    .map((c) => {
      const pct = (c.prob * 100).toFixed(1);
      const isChosen = c.id === tok.id ? " is-chosen" : "";
      return `
        <div class="bar-row clickable${isChosen}" data-alt="${esc(c.text)}" title="Click to force ${esc(c.text)} and branch generation here">
          <span class="bar-lbl">${esc(fmtTok(c.text))}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, c.prob * 100)}%"></div></div>
          <span class="bar-val">${pct}%</span>
        </div>`;
    })
    .join("");

  $("token-inspector-body").innerHTML = `
    <div class="ti-chosen">
      <div class="ti-chosen-tok">${esc(fmtTok(tok.text))}</div>
      <div class="ti-metrics">
        <div><span>Prob</span>${pPct}</div>
        <div><span>Rank</span>${tok.rank != null ? "#" + tok.rank : "—"}</div>
        <div><span>Entropy H</span>${tok.entropy_bits != null ? tok.entropy_bits + " bits" : "—"}</div>
        <div><span>UTF-8 BPB</span>${tok.bpb != null ? tok.bpb : "—"}</div>
      </div>
    </div>
    <div class="btn-row">
      <button id="btn-ti-attn" class="btn btn-sm btn-secondary">Attention @ pos →</button>
      <button id="btn-ti-dla" class="btn btn-sm btn-secondary">DLA on token →</button>
    </div>
    <div class="sub-label">Top-10 candidates <small>(tap any to branch!)</small>:</div>
    <div class="bar-list" id="ti-alt-bars">${bars || '<span class="muted">No distribution for first token.</span>'}</div>
  `;

  $("btn-ti-attn").onclick = () => {
    closeTokenSheet();
    const txt = fullStreamText();
    $("attn-prompt").value = txt;
    const hasSoh = $("chk-soh").checked;
    $("attn-soh").checked = hasSoh;
    switchTab("attn");
    runTrace(Math.max(0, idx + (hasSoh ? 0 : -1)));
  };
  $("btn-ti-dla").onclick = () => {
    closeTokenSheet();
    const pref = prefixTextBefore(idx);
    if (!pref) return toast("Select a token after position 0 for DLA.", true);
    $("dla-prompt").value = pref;
    $("dla-good").value = tok.text;
    const alt = (tok.topk || []).find((c) => c.id !== tok.id);
    $("dla-bad").value = alt ? alt.text : "";
    switchTab("dla");
    runDla();
  };
  document.querySelectorAll("#ti-alt-bars .bar-row.clickable").forEach((row) => {
    row.onclick = () => {
      closeTokenSheet();
      const altText = row.dataset.alt;
      const branched = prefixTextBefore(idx) + altText;
      $("gen-prompt").value = branched;
      toast(`Branched with ${JSON.stringify(altText)} — continuing generation...`);
      runGenerate();
    };
  });
  if (openSheet) openTokenSheet();
}

async function runGenerate() {
  if (APP.generating) return;
  const prompt = $("gen-prompt").value;
  if (!prompt.length) return toast("Enter a prompt first.", true);

  APP.generating = true;
  APP.tokens = [];
  APP.selectedTokIdx = null;
  APP.abortCtrl = new AbortController();
  $("btn-gen").disabled = true;
  $("btn-stop").disabled = false;
  $("token-stream").innerHTML = "";
  ["st-toks", "st-tps", "st-bpb", "st-ent", "st-rep4", "st-dist3", "st-nw4", "st-seed"].forEach((id) => {
    $(id).textContent = "—";
  });

  const payload = {
    prompt,
    temperature: parseFloat($("sl-temp").value),
    top_p: parseFloat($("sl-topp").value),
    top_k: parseInt($("sl-topk").value, 10),
    repeat_penalty: parseFloat($("sl-rep").value),
    cfg: parseFloat($("sl-cfg").value),
    max_new_tokens: parseInt($("sl-maxtok").value, 10),
    seed: $("inp-seed").value.trim() ? parseInt($("inp-seed").value, 10) : null,
    prepend_soh: $("chk-soh").checked,
    save: $("chk-save").checked,
  };

  const t0 = performance.now();
  let genCount = 0;

  try {
    const resp = await fetch("/api/generate/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: APP.abortCtrl.signal,
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
      throw new Error(err.error || `HTTP ${resp.status}`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    const box = $("token-stream");

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";

      for (const chunk of parts) {
        if (!chunk.startsWith("data: ")) continue;
        const ev = JSON.parse(chunk.slice(6));
        if (ev.type === "error") throw new Error(ev.error);
        if (ev.type === "prompt") {
          $("st-seed").textContent = String(ev.seed);
          ev.tokens.forEach((tok) => {
            const idx = APP.tokens.length;
            APP.tokens.push(tok);
            box.appendChild(makeTokenSpan(tok, idx));
          });
          renderColorLegend();
        } else if (ev.type === "token") {
          const idx = APP.tokens.length;
          APP.tokens.push(ev.token);
          box.appendChild(makeTokenSpan(ev.token, idx));
          genCount += 1;
          const dt = Math.max(0.05, (performance.now() - t0) / 1000);
          $("st-toks").textContent = String(genCount);
          $("st-tps").textContent = `${(genCount / dt).toFixed(1)}/s`;
          box.scrollTop = box.scrollHeight;
        } else if (ev.type === "done") {
          const st = ev.stats || {};
          $("st-toks").textContent = String(st.n_tokens ?? genCount);
          $("st-bpb").textContent = st.mean_bpb != null ? st.mean_bpb.toFixed(4) : "—";
          $("st-ent").textContent = st.mean_entropy_bits != null ? st.mean_entropy_bits.toFixed(2) : "—";
          $("st-rep4").textContent = st.rep4_pct != null ? `${st.rep4_pct}%` : "—";
          $("st-dist3").textContent = st.dist3 != null ? String(st.dist3) : "—";
          $("st-nw4").textContent = st.nw4_pct != null ? `${st.nw4_pct}%` : "—";
          if (ev.saved_file) {
            toast(`Saved generated/${ev.saved_file}`);
            refreshStatus();
          }
          if (APP.tokens.length) selectToken(APP.tokens.length - 1, { openSheet: false });
        }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") toast(`Generation error: ${e.message}`, true);
  } finally {
    APP.generating = false;
    $("btn-gen").disabled = false;
    $("btn-stop").disabled = true;
  }
}

async function stopGenerate() {
  if (APP.abortCtrl) APP.abortCtrl.abort();
  await fetch("/api/generate/stop", { method: "POST" }).catch(() => {});
  toast("Stopped generation.");
}

// =========================================================================
// TAB 2: ATTENTION, GATES & LOGIT LENS
// =========================================================================

async function runTrace(queryPos = null) {
  const text = $("attn-prompt").value;
  if (!text.trim()) return toast("Enter prompt text to trace.", true);
  $("btn-trace").disabled = true;
  toast("Tracing prompt...");
  try {
    const data = await apiJson("/api/trace", {
      method: "POST",
      body: JSON.stringify({
        text,
        query_pos: queryPos,
        prepend_soh: $("attn-soh").checked,
      }),
    });
    APP.traceData = data;
    if (APP.selectedHead.layer >= data.num_layers) APP.selectedHead.layer = data.num_layers - 1;
    if (APP.selectedHead.head >= data.num_heads) APP.selectedHead.head = 0;
    renderTrace(data);
    toast(`Traced ${data.seq_len} tokens (query pos #${data.query_pos})`);
  } catch (e) {
    toast(`Trace failed: ${e.message}`, true);
  } finally {
    $("btn-trace").disabled = false;
  }
}

function renderTrace(d) {
  $("attn-pos-lbl").textContent = `pos #${d.query_pos} (${JSON.stringify(d.tokens[d.query_pos]?.text || "")})`;
  const dark = document.documentElement.getAttribute("data-theme") !== "light";

  // 1. Token ribbon
  const rib = $("attn-token-ribbon");
  rib.innerHTML = "";
  d.tokens.forEach((tok) => {
    const el = document.createElement("span");
    el.className = "rtok" + (tok.pos === d.query_pos ? " active" : "");
    el.textContent = fmtTok(tok.text);
    if (tok.bpb != null) {
      const t = Math.max(0, Math.min(1, tok.bpb / 3.0));
      const hue = Math.round((1 - t) * 155);
      el.style.background = `hsla(${hue}, 78%, ${dark ? 42 : 52}%, 0.25)`;
    }
    el.title = `pos #${tok.pos} · id=${tok.id}${tok.bpb != null ? ` · bpb=${tok.bpb}` : ""}`;
    el.onclick = () => runTrace(tok.pos);
    rib.appendChild(el);
  });

  // 2. Layer x Head Matrix
  renderGateHeatmap(d);

  // 3. Selected head text heat + stats + top links
  renderSelectedHeadAttn(d);

  // 4. Full Head Attention Explorer (Matrix / Arcs / Gallery)
  renderHeadAttentionViz(d);

  // 4. Exact Logit Lens table
  const act = d.actual_next;
  $("lens-next-lbl").textContent = act ? `Actual next: ${JSON.stringify(act.text)}` : "End of prompt";
  const maxNorm = Math.max(0.01, ...d.sublayer_norms.map((r) => r.norm));
  const tbody = $("lens-table").querySelector("tbody");
  tbody.innerHTML = d.logit_lens
    .map((row, idx) => {
      const nrm = d.sublayer_norms[idx]?.norm ?? 0;
      const pctN = Math.min(100, (nrm / maxNorm) * 100);
      const pAct = row.p_actual_next != null ? `${(row.p_actual_next * 100).toFixed(1)}%` : "—";
      const pills = row.top
        .map((t) => `<span class="lens-pill"><b>${esc(fmtTok(t.text))}</b> ${(t.prob * 100).toFixed(0)}%</span>`)
        .join("");
      return `
        <tr>
          <td><strong>${esc(row.sublayer)}</strong></td>
          <td>${row.alpha >= 0 ? "+" : ""}${row.alpha.toFixed(2)}</td>
          <td>
            <div style="display:flex;align-items:center;gap:6px">
              <div class="bar-track" style="width:52px"><div class="bar-fill" style="width:${pctN}%"></div></div>
              <span>${nrm.toFixed(2)}</span>
            </div>
          </td>
          <td>${row.entropy_bits.toFixed(2)}</td>
          <td>${pAct}</td>
          <td><div class="lens-pills">${pills}</div></td>
        </tr>`;
    })
    .join("");

  // 5. Final Top-12 next-token bar chart
  $("attn-next-topk").innerHTML = (d.next_topk || [])
    .map(
      (c) => `
      <div class="bar-row">
        <span class="bar-lbl">${esc(fmtTok(c.text))}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, c.prob * 100)}%"></div></div>
        <span class="bar-val">${(c.prob * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");
}

const HEAD_COLORS = [
  "#2dd4bf", "#60a5fa", "#a78bfa", "#f472b6", "#fbbf24", "#34d399",
  "#fb7185", "#38bdf8", "#c084fc", "#facc15", "#4ade80", "#f97316",
  "#22d3ee", "#818cf8", "#e879f9", "#a3e635",
];

function roleBadgeClass(role) {
  if (role === "Long-range" || role === "Focused") return "pill-accent";
  if (role === "BOS sink") return "pill-warn";
  if (role === "Prev-tok" || role === "Local") return "pill-good";
  return "pill-muted";
}

function gateCellMetric(d, l, h) {
  const sg = d.qwen_gates ? d.qwen_gates[l][h] : null;
  const sp = d.post_gates ? d.post_gates[l][h] : null;
  const st = d.head_stats?.[l]?.[h];
  const nrm = d.head_out_norms?.[l]?.[h] ?? 0;
  if (APP.gateView === "qwen") return { val: sg ?? 1.0, norm: sg ?? 1.0, lbl: (sg ?? 1.0).toFixed(2), rgb: "45, 212, 191" };
  if (APP.gateView === "post") return { val: sp ?? 1.0, norm: sp ?? 1.0, lbl: (sp ?? 1.0).toFixed(2), rgb: "45, 212, 191" };
  if (APP.gateView === "long") {
    const v = st ? st.long_pct : 0;
    return { val: v, norm: Math.min(1, v / 65), lbl: `${Math.round(v)}%`, rgb: "167, 139, 250" };
  }
  if (APP.gateView === "norm") {
    const maxN = Math.max(0.1, ...(d.head_out_norms || [[1]]).flat());
    return { val: nrm, norm: Math.min(1, nrm / maxN), lbl: nrm.toFixed(1), rgb: "96, 165, 250" };
  }
  if (APP.gateView === "sharp") {
    const ent = st ? st.entropy_bits : 3.0;
    const sh = 1.0 / (1.0 + ent);
    return { val: sh, norm: Math.min(1, sh * 1.6), lbl: `${ent.toFixed(1)}b`, rgb: "52, 211, 153" };
  }
  const comb = (sg ?? 1.0) * (sp ?? 1.0);
  return { val: comb, norm: comb, lbl: comb.toFixed(2), rgb: "45, 212, 191" };
}

function renderGateHeatmap(d) {
  const L = d.num_layers;
  const H = d.num_heads;
  const cw = 42;
  const ch = 28;
  const padL = 34;
  const padT = 24;
  const W = padL + H * cw + 10;
  const Ht = padT + L * ch + 10;

  let svg = `<svg viewBox="0 0 ${W} ${Ht}" style="width:100%;min-width:${Math.min(W, 340)}px;max-width:${W}px;height:auto;font-family:var(--mono)">`;
  for (let h = 0; h < H; h++) {
    svg += `<text x="${padL + h * cw + cw / 2}" y="15" text-anchor="middle" fill="var(--muted)" font-size="10">H${h}</text>`;
  }
  for (let l = 0; l < L; l++) {
    svg += `<text x="${padL - 6}" y="${padT + l * ch + ch / 2 + 4}" text-anchor="end" fill="var(--muted)" font-size="10">L${l}</text>`;
    for (let h = 0; h < H; h++) {
      const m = gateCellMetric(d, l, h);
      const st = d.head_stats?.[l]?.[h];
      const topL = st?.top_links?.[0];
      const linkTxt = topL
        ? ` · top: ${fmtTok(d.tokens[topL.q]?.text)}→${fmtTok(d.tokens[topL.k]?.text)} (${Math.round(topL.w * 100)}%)`
        : "";
      const tip = `L${l}.H${h} [${st?.role || ""}] · long=${st?.long_pct ?? 0}% prev=${st?.prev_pct ?? 0}% sink=${st?.sink_pct ?? 0}% H=${st?.entropy_bits ?? 0}b${linkTxt}`;
      const sel = APP.selectedHead.layer === l && APP.selectedHead.head === h;
      const fill = `rgba(${m.rgb}, ${(0.08 + m.norm * 0.80).toFixed(2)})`;
      const stroke = sel ? "var(--warn)" : "var(--border)";
      const sw = sel ? 2.2 : 1;
      svg += `<g class="gcell" data-l="${l}" data-h="${h}" style="cursor:pointer">
        <title>${esc(tip)}</title>
        <rect x="${padL + h * cw + 1}" y="${padT + l * ch + 1}" width="${cw - 2}" height="${ch - 2}" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>
        <text x="${padL + h * cw + cw / 2}" y="${padT + l * ch + ch / 2 + 3.5}" text-anchor="middle" fill="var(--ink)" font-size="9.5">${esc(m.lbl)}</text>
      </g>`;
    }
  }
  svg += `</svg>`;
  const wrap = $("gate-heatmap-wrap");
  wrap.innerHTML = svg;
  wrap.querySelectorAll(".gcell").forEach((g) => {
    g.onclick = () => {
      APP.selectedHead = { layer: parseInt(g.dataset.l, 10), head: parseInt(g.dataset.h, 10) };
      renderGateHeatmap(d);
      renderSelectedHeadAttn(d);
      renderHeadAttentionViz(d);
    };
  });
}

function getProcessedRow(d, l, h, rowPos) {
  const off = d.attn_matrix_offset || 0;
  const mat = d.attn_matrix?.[l]?.[h];
  let row;
  if (mat && rowPos >= off && rowPos - off < mat.length) {
    row = mat[rowPos - off].slice();
  } else if (rowPos === d.query_pos && d.attn_weights?.[l]?.[h]) {
    row = d.attn_weights[l][h].slice();
  } else {
    return [];
  }
  if (APP.hideBos && d.has_soh && off === 0 && row.length > 1) {
    row[0] = 0;
    const sum = row.reduce((a, b) => a + b, 0);
    if (sum > 1e-8) row = row.map((w) => w / sum);
  }
  return row;
}

function renderSelectedHeadAttn(d) {
  const { layer, head } = APP.selectedHead;
  const st = d.head_stats?.[layer]?.[head];
  const sg = d.qwen_gates ? d.qwen_gates[layer][head].toFixed(2) : "—";
  const sp = d.post_gates ? d.post_gates[layer][head].toFixed(2) : "—";
  const nrm = d.head_out_norms ? d.head_out_norms[layer][head].toFixed(2) : "—";

  $("attn-head-title").textContent = `Head L${layer}.H${head}`;
  const roleEl = $("attn-head-role");
  roleEl.textContent = st ? st.role : "—";
  roleEl.className = `pill ${roleBadgeClass(st?.role)}`;
  $("attn-head-meta").textContent = `σ(g)=${sg} · σ(p)=${sp} · ‖o‖=${nrm}`;

  $("attn-head-stats").innerHTML = st
    ? `
      <span class="pill">Long ${st.long_pct}%</span>
      <span class="pill">Local ${st.local_pct}%</span>
      <span class="pill">Prev ${st.prev_pct}%</span>
      <span class="pill">Self ${st.self_pct}%</span>
      <span class="pill">Sink ${st.sink_pct}%</span>
      <span class="pill">H=${st.entropy_bits}b · Δ=${st.mean_dist}</span>
    `
    : "";

  const off = d.attn_matrix_offset || 0;
  const heat = $("attn-text-heat");
  let pairs = [];

  if (APP.attnDir === "out") {
    const weights = getProcessedRow(d, layer, head, d.query_pos);
    const baseIdx = d.attn_matrix?.[layer]?.[head] ? off : 0;
    heat.innerHTML = weights
      .map((w, j) => {
        const ti = baseIdx + j;
        const tok = d.tokens[ti];
        const alpha = Math.min(0.88, w * 1.45);
        const bg = `rgba(45, 212, 191, ${alpha.toFixed(3)})`;
        const border = ti === d.query_pos ? "outline:1px solid var(--warn);" : "";
        return `<span class="htok" style="background:${bg};${border}" title="p${ti} ${esc(tok?.text)} · attn=${(w * 100).toFixed(1)}%">${esc(tok?.text)}</span>`;
      })
      .join("");
    pairs = weights.map((w, j) => ({ i: baseIdx + j, w, text: d.tokens[baseIdx + j]?.text ?? "" }));
  } else {
    // Incoming attention: which later tokens r >= query_pos attend TO query_pos?
    const mat = d.attn_matrix?.[layer]?.[head] || [];
    const colRel = d.query_pos - off;
    const incoming = new Array(d.seq_len).fill(0);
    if (colRel >= 0) {
      for (let r = colRel; r < mat.length; r++) {
        const row = getProcessedRow(d, layer, head, off + r);
        incoming[off + r] = row[colRel] ?? 0;
      }
    }
    const maxIn = Math.max(0.05, ...incoming);
    heat.innerHTML = d.tokens
      .map((tok, ti) => {
        const w = incoming[ti];
        const alpha = ti < d.query_pos ? 0 : Math.min(0.88, (w / maxIn) * 0.85);
        const bg = ti < d.query_pos ? "transparent" : `rgba(167, 139, 250, ${alpha.toFixed(3)})`;
        const dim = ti < d.query_pos ? "opacity:0.42;" : "";
        const border = ti === d.query_pos ? "outline:1.5px solid var(--warn);" : "";
        return `<span class="htok" style="background:${bg};${dim}${border}" title="p${ti} ${esc(tok.text)} → p${d.query_pos}: ${(w * 100).toFixed(1)}%">${esc(tok.text)}</span>`;
      })
      .join("");
    pairs = incoming
      .map((w, ti) => ({ i: ti, w, text: d.tokens[ti]?.text ?? "" }))
      .filter((x) => x.i >= d.query_pos);
  }

  const ranked = pairs.sort((a, b) => b.w - a.w).slice(0, 7);
  const barCol = APP.attnDir === "out" ? "var(--accent)" : "var(--violet)";
  $("attn-top-bars").innerHTML = ranked
    .map(
      (r) => `
      <div class="bar-row clickable" data-pos="${r.i}" title="Click to jump query position to p${r.i}">
        <span class="bar-lbl">p${r.i} ${esc(fmtTok(r.text))}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, r.w * 100)}%;background:${barCol}"></div></div>
        <span class="bar-val">${(r.w * 100).toFixed(1)}%</span>
      </div>`
    )
    .join("");
  $("attn-top-bars").querySelectorAll(".bar-row.clickable").forEach((el) => {
    el.onclick = () => runTrace(parseInt(el.dataset.pos, 10));
  });

  // Strongest non-BOS links across the whole prompt for this head
  const links = st?.top_links || [];
  const lBox = $("attn-top-links");
  if (links.length) {
    lBox.innerHTML =
      `<span class="hint" style="align-self:center">Strongest links in prompt:</span>` +
      links
        .map(
          (lk) =>
            `<button class="link-chip" data-q="${lk.q}" title="Jump query pos to p${lk.q}">p${lk.q} ${esc(fmtTok(d.tokens[lk.q]?.text))} → p${lk.k} <b>${esc(fmtTok(d.tokens[lk.k]?.text))}</b> (${Math.round(lk.w * 100)}%)</button>`
        )
        .join("");
    lBox.querySelectorAll(".link-chip").forEach((b) => {
      b.onclick = () => runTrace(parseInt(b.dataset.q, 10));
    });
  } else {
    lBox.innerHTML = "";
  }
}

function renderHeadAttentionViz(d) {
  $("attn-gallery-filters").classList.toggle("hidden", APP.attnViz !== "gallery");
  $("lbl-multi-head").classList.toggle("hidden", APP.attnViz !== "arcs");
  $("attn-arcs-legend").classList.toggle("hidden", APP.attnViz !== "arcs" || !APP.multiHeadArcs);

  if (APP.attnViz === "matrix") return renderAttnMatrixSVG(d);
  if (APP.attnViz === "arcs") return renderAttnArcsSVG(d);
  return renderAllHeadsGallery(d);
}

function renderAttnMatrixSVG(d) {
  const { layer, head } = APP.selectedHead;
  const off = d.attn_matrix_offset || 0;
  const mat = d.attn_matrix?.[layer]?.[head];
  const stage = $("attn-viz-stage");
  if (!mat || !mat.length) {
    stage.innerHTML = `<div class="empty-hint">No attention matrix captured.</div>`;
    return;
  }

  const T = mat.length;
  const cell = T <= 28 ? 22 : T <= 48 ? 16 : T <= 80 ? 12 : 9;
  const fontSz = cell >= 16 ? 9.5 : 8;
  const padL = 96;
  const padT = 78;
  const W = padL + T * cell + 20;
  const H = padT + T * cell + 16;

  const minW = Math.min(W, Math.max(360, T * Math.max(cell, 13) + padL));
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;min-width:${minW}px;max-width:${Math.max(W, 640)}px;height:auto;font-family:var(--mono)">`;
  // Column labels (Keys)
  for (let c = 0; c < T; c++) {
    const tok = d.tokens[off + c];
    const cx = padL + c * cell + cell / 2;
    const lbl = fmtTok(tok?.text || "").slice(0, 10);
    svg += `<text x="${cx}" y="${padT - 6}" text-anchor="start" transform="rotate(-52 ${cx} ${padT - 6})" fill="var(--muted)" font-size="${fontSz}">${esc(lbl)}</text>`;
  }

  // Rows (Queries) & lower-triangular cells
  for (let r = 0; r < T; r++) {
    const qPos = off + r;
    const ry = padT + r * cell;
    const isQ = qPos === d.query_pos;
    const tok = d.tokens[qPos];
    const lbl = `${qPos} ${fmtTok(tok?.text || "").slice(0, 10)}`;
    svg += `<text x="${padL - 6}" y="${ry + cell / 2 + 3}" text-anchor="end" fill="${isQ ? "var(--warn)" : "var(--muted)"}" font-weight="${isQ ? 700 : 400}" font-size="${fontSz}" style="cursor:pointer" class="mat-row-lbl" data-q="${qPos}">${esc(lbl)}</text>`;

    const row = getProcessedRow(d, layer, head, qPos);
    for (let c = 0; c <= r; c++) {
      const w = row[c] ?? 0;
      const alpha = Math.min(0.95, 0.05 + Math.pow(w, 0.65) * 0.90);
      const col = `rgba(45, 212, 191, ${alpha.toFixed(3)})`;
      svg += `<rect class="mcell" data-q="${qPos}" data-k="${off + c}" data-w="${w.toFixed(4)}" x="${padL + c * cell + 0.5}" y="${ry + 0.5}" width="${Math.max(1, cell - 1)}" height="${Math.max(1, cell - 1)}" rx="${cell >= 14 ? 2 : 0}" fill="${col}" style="cursor:pointer"/>`;
    }
    if (isQ) {
      svg += `<rect x="${padL}" y="${ry}" width="${(r + 1) * cell}" height="${cell}" fill="none" stroke="var(--warn)" stroke-width="1.5" pointer-events="none"/>`;
    }
  }
  svg += `</svg>`;
  stage.innerHTML = svg;

  const readout = $("attn-hover-readout");
  let lastTappedKey = null;
  const showCellReadout = (rc, withTraceBtn = false) => {
    const q = parseInt(rc.dataset.q, 10);
    const k = parseInt(rc.dataset.k, 10);
    const w = parseFloat(rc.dataset.w) * 100;
    const msg = `L${layer}.H${head} · p${q}(${fmtTok(d.tokens[q]?.text)}) → p${k}(${fmtTok(d.tokens[k]?.text)}) : ${w.toFixed(1)}%`;
    if (withTraceBtn) {
      readout.innerHTML = `${esc(msg)} <button type="button" class="link-chip" id="btn-mat-trace-q">Set query p${q}</button>`;
      $("btn-mat-trace-q").onclick = () => runTrace(q);
    } else {
      readout.textContent = msg;
    }
  };
  readout.textContent = isPhoneViewport()
    ? `L${layer}.H${head} (${T}×${T}) · tap cell to inspect weight · tap row label to trace`
    : `L${layer}.H${head} (${T}×${T}) · hover cell for weight · click cell or row to set query pos`;
  stage.querySelectorAll(".mcell").forEach((rc) => {
    rc.onmouseenter = () => showCellReadout(rc, false);
    rc.addEventListener("click", (ev) => {
      const q = parseInt(rc.dataset.q, 10);
      const cellKey = `${rc.dataset.q}:${rc.dataset.k}`;
      if (isTouchInput(ev)) {
        stage.querySelectorAll(".mcell.active").forEach((el) => el.classList.remove("active"));
        rc.classList.add("active");
        if (lastTappedKey === cellKey) {
          runTrace(q);
        } else {
          lastTappedKey = cellKey;
          showCellReadout(rc, true);
        }
      } else {
        runTrace(q);
      }
    });
  });
  stage.querySelectorAll(".mat-row-lbl").forEach((lb) => {
    lb.onclick = () => runTrace(parseInt(lb.dataset.q, 10));
  });
}

function renderAttnArcsSVG(d) {
  const { layer, head } = APP.selectedHead;
  const off = d.attn_matrix_offset || 0;
  const mat0 = d.attn_matrix?.[layer]?.[head];
  const stage = $("attn-viz-stage");
  if (!mat0 || !mat0.length) {
    stage.innerHTML = `<div class="empty-hint">No attention data available.</div>`;
    return;
  }

  // Cap visible rows to 48 (tail window) for crystal-clear legible arcs
  const T = mat0.length;
  const startR = Math.max(0, T - 48);
  const visN = T - startR;
  const narrow = window.innerWidth <= 640;
  const rowH = narrow ? 24 : 22;
  const padY = 26;
  const leftX = narrow ? 124 : 165;
  const rightX = narrow ? 416 : 635;
  const W = narrow ? 540 : 820;
  const H = padY * 2 + visN * rowH;

  const headsToDraw = APP.multiHeadArcs ? Array.from({ length: d.num_heads }, (_, i) => i) : [head];
  if (APP.multiHeadArcs) {
    $("attn-arcs-legend").innerHTML = headsToDraw
      .map(
        (hi) =>
          `<button class="chip" data-h="${hi}" style="border-color:${HEAD_COLORS[hi % HEAD_COLORS.length]};color:${HEAD_COLORS[hi % HEAD_COLORS.length]}">L${layer}.H${hi}</button>`
      )
      .join("");
    $("attn-arcs-legend").querySelectorAll(".chip").forEach((b) => {
      b.onclick = () => {
        APP.selectedHead = { layer, head: parseInt(b.dataset.h, 10) };
        APP.multiHeadArcs = false;
        $("chk-multi-head").checked = false;
        renderGateHeatmap(d);
        renderSelectedHeadAttn(d);
        renderHeadAttentionViz(d);
      };
    });
  }

  let linesSvg = "";
  const thresh = APP.multiHeadArcs ? 0.14 : 0.05;
  for (const hi of headsToDraw) {
    const col = APP.multiHeadArcs ? HEAD_COLORS[hi % HEAD_COLORS.length] : "var(--accent)";
    for (let r = startR; r < T; r++) {
      const qPos = off + r;
      const row = getProcessedRow(d, layer, hi, qPos);
      const y1 = padY + (r - startR) * rowH;
      for (let c = startR; c <= r; c++) {
        const w = row[c] ?? 0;
        if (w < thresh) continue;
        const y2 = padY + (c - startR) * rowH;
        const kPos = off + c;
        const baseOp = Math.min(0.92, w * (APP.multiHeadArcs ? 0.95 : 1.15));
        const sw = (0.7 + w * 3.4).toFixed(2);
        const mx = (leftX + rightX) / 2;
        linesSvg += `<path class="arc-line" data-q="${qPos}" data-k="${kPos}" data-w="${w.toFixed(3)}" data-h="${hi}" data-baseop="${baseOp.toFixed(3)}" d="M ${leftX + 8} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${rightX - 8} ${y2}" fill="none" stroke="${col}" stroke-width="${sw}" opacity="${baseOp.toFixed(3)}"/>`;
      }
    }
  }

  let labelsSvg = "";
  labelsSvg += `<text x="${leftX}" y="14" text-anchor="end" fill="var(--muted)" font-size="10.5" font-weight="700">QUERY (attending from)</text>`;
  labelsSvg += `<text x="${rightX}" y="14" text-anchor="start" fill="var(--muted)" font-size="10.5" font-weight="700">KEY (attending to)</text>`;
  for (let r = startR; r < T; r++) {
    const pos = off + r;
    const y = padY + (r - startR) * rowH + 4;
    const isQ = pos === d.query_pos;
    const txt = `p${pos} ${fmtTok(d.tokens[pos]?.text || "").slice(0, narrow ? 10 : 14)}`;
    labelsSvg += `<text class="arc-tok arc-q" data-pos="${pos}" x="${leftX}" y="${y}" text-anchor="end" fill="${isQ ? "var(--warn)" : "var(--ink)"}" font-weight="${isQ ? 700 : 400}">${esc(txt)}</text>`;
    labelsSvg += `<text class="arc-tok arc-k" data-pos="${pos}" x="${rightX}" y="${y}" text-anchor="start" fill="var(--ink)">${esc(txt)}</text>`;
  }

  stage.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;min-width:${narrow ? 360 : 540}px;max-width:${W}px;height:auto">${linesSvg}${labelsSvg}</svg>`;

  const readout = $("attn-hover-readout");
  const defaultReadout = APP.multiHeadArcs
    ? `All ${d.num_heads} heads in L${layer} · ${isPhoneViewport() ? "tap" : "hover"} any token on left or right to isolate`
    : `L${layer}.H${head} · ${isPhoneViewport() ? "tap" : "hover"} any Query (left) or Key (right) token to isolate arcs`;
  readout.textContent = defaultReadout;
  let pinned = null;

  const applyHover = (side, pos, showAction = false) => {
    const lines = stage.querySelectorAll(".arc-line");
    if (pos == null) {
      lines.forEach((p) => { p.style.opacity = p.dataset.baseop; });
      readout.textContent = defaultReadout;
      return;
    }
    const matched = [];
    lines.forEach((p) => {
      const hit = side === "q" ? parseInt(p.dataset.q, 10) === pos : parseInt(p.dataset.k, 10) === pos;
      p.style.opacity = hit ? Math.max(0.25, parseFloat(p.dataset.baseop)) : 0.03;
      if (hit) matched.push({ q: parseInt(p.dataset.q, 10), k: parseInt(p.dataset.k, 10), w: parseFloat(p.dataset.w), h: parseInt(p.dataset.h, 10) });
    });
    matched.sort((a, b) => b.w - a.w);
    const topStr = matched.slice(0, 4).map((m) => {
      const other = side === "q" ? `→p${m.k}(${fmtTok(d.tokens[m.k]?.text)})` : `←p${m.q}(${fmtTok(d.tokens[m.q]?.text)})`;
      return `${APP.multiHeadArcs ? "H" + m.h + ":" : ""}${other} ${Math.round(m.w * 100)}%`;
    }).join("  ");
    const txtMsg = `p${pos}(${fmtTok(d.tokens[pos]?.text)}) ${topStr || "(no edges above threshold)"}`;
    if (showAction) {
      const traceBtn = side === "q" ? ` <button type="button" class="link-chip" id="btn-arc-trace">Set query p${pos}</button>` : "";
      readout.innerHTML = `${esc(txtMsg)}${traceBtn} <button type="button" class="link-chip" id="btn-arc-clear">Reset</button>`;
      if (side === "q") $("btn-arc-trace").onclick = () => runTrace(pos);
      $("btn-arc-clear").onclick = () => { pinned = null; applyHover(null, null); };
    } else {
      readout.textContent = txtMsg;
    }
  };

  stage.querySelectorAll(".arc-q").forEach((el) => {
    const pos = parseInt(el.dataset.pos, 10);
    el.onmouseenter = () => { if (!pinned) applyHover("q", pos, false); };
    el.onmouseleave = () => { if (!pinned) applyHover(null, null, false); };
    el.addEventListener("click", (ev) => {
      if (isTouchInput(ev)) {
        if (pinned && pinned.side === "q" && pinned.pos === pos) {
          pinned = null;
          applyHover(null, null);
        } else {
          pinned = { side: "q", pos };
          applyHover("q", pos, true);
        }
      } else {
        runTrace(pos);
      }
    });
  });
  stage.querySelectorAll(".arc-k").forEach((el) => {
    const pos = parseInt(el.dataset.pos, 10);
    el.onmouseenter = () => { if (!pinned) applyHover("k", pos, false); };
    el.onmouseleave = () => { if (!pinned) applyHover(null, null, false); };
    el.addEventListener("click", () => {
      if (pinned && pinned.side === "k" && pinned.pos === pos) {
        pinned = null;
        applyHover(null, null);
      } else {
        pinned = { side: "k", pos };
        applyHover("k", pos, true);
      }
    });
  });
}

function renderAllHeadsGallery(d) {
  const L = d.num_layers;
  const H = d.num_heads;
  const roles = ["All", "Long-range", "Prev-tok", "Local", "Self", "BOS sink", "Focused", "Mixed"];
  const counts = { All: L * H };
  for (let l = 0; l < L; l++) {
    for (let h = 0; h < H; h++) {
      const r = d.head_stats?.[l]?.[h]?.role || "Mixed";
      counts[r] = (counts[r] || 0) + 1;
    }
  }

  const fBox = $("attn-gallery-filters");
  const roleChips = roles
    .filter((r) => r === "All" || counts[r])
    .map((r) => `<button class="chip${APP.galleryRoleFilter === r ? " active" : ""}" data-grole="${esc(r)}">${esc(r)} (${counts[r] || 0})</button>`)
    .join("");
  const layerChips = ["All", ...Array.from({ length: L }, (_, i) => `L${i}`)]
    .map((lv) => `<button class="chip${APP.galleryLayerFilter === lv ? " active" : ""}" data-glayer="${esc(lv)}">${esc(lv)}</button>`)
    .join("");
  fBox.innerHTML = `<span class="hint" style="align-self:center">Role:</span>${roleChips}<span class="hint" style="align-self:center;margin-left:8px">Layer:</span>${layerChips}`;
  fBox.querySelectorAll("[data-grole]").forEach((b) => {
    b.onclick = () => { APP.galleryRoleFilter = b.dataset.grole; renderAllHeadsGallery(d); };
  });
  fBox.querySelectorAll("[data-glayer]").forEach((b) => {
    b.onclick = () => { APP.galleryLayerFilter = b.dataset.glayer; renderAllHeadsGallery(d); };
  });

  const stage = $("attn-viz-stage");
  const cards = [];
  for (let l = 0; l < L; l++) {
    if (APP.galleryLayerFilter !== "All" && APP.galleryLayerFilter !== `L${l}`) continue;
    for (let h = 0; h < H; h++) {
      const st = d.head_stats?.[l]?.[h];
      if (APP.galleryRoleFilter !== "All" && st?.role !== APP.galleryRoleFilter) continue;
      cards.push({ l, h, st });
    }
  }

  $("attn-hover-readout").textContent = `Showing ${cards.length} / ${L * H} heads · click any card to inspect full Q×K matrix`;
  stage.innerHTML = `<div class="gallery-grid">${cards
    .map(({ l, h, st }) => {
      const sel = APP.selectedHead.layer === l && APP.selectedHead.head === h ? " selected" : "";
      const lk = st?.top_links?.[0];
      const foot = lk ? `${fmtTok(d.tokens[lk.q]?.text)}→${fmtTok(d.tokens[lk.k]?.text)} ${Math.round(lk.w * 100)}%` : `sink ${st?.sink_pct ?? 0}%`;
      return `
        <div class="gallery-card${sel}" data-l="${l}" data-h="${h}">
          <div class="gallery-card-head">
            <strong>L${l}.H${h}</strong>
            <span class="pill ${roleBadgeClass(st?.role)}" style="font-size:9.5px;padding:1px 5px">${esc(st?.role || "")}</span>
          </div>
          <canvas class="gallery-canvas" id="gcan-${l}-${h}"></canvas>
          <div class="gallery-foot" title="${esc(foot)}">${esc(foot)}</div>
        </div>`;
    })
    .join("")}</div>`;

  // Paint crisp pixelated causal attention thumbnails on canvas (< 3 ms for all 96 heads!)
  const off = d.attn_matrix_offset || 0;
  for (const { l, h } of cards) {
    const cv = $(`gcan-${l}-${h}`);
    const mat = d.attn_matrix?.[l]?.[h];
    if (!cv || !mat || !mat.length) continue;
    const T = mat.length;
    cv.width = T;
    cv.height = T;
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(T, T);
    for (let r = 0; r < T; r++) {
      const row = getProcessedRow(d, l, h, off + r);
      for (let c = 0; c <= r; c++) {
        const w = row[c] ?? 0;
        const a = Math.min(255, Math.round((0.06 + Math.pow(w, 0.55) * 0.94) * 255));
        const idx = (r * T + c) * 4;
        img.data[idx] = 45;
        img.data[idx + 1] = 212;
        img.data[idx + 2] = 191;
        img.data[idx + 3] = a;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  stage.querySelectorAll(".gallery-card").forEach((el) => {
    el.onclick = () => {
      APP.selectedHead = { layer: parseInt(el.dataset.l, 10), head: parseInt(el.dataset.h, 10) };
      APP.attnViz = "matrix";
      document.querySelectorAll("#attn-viz-group .seg").forEach((x) => x.classList.toggle("active", x.dataset.aviz === "matrix"));
      renderGateHeatmap(d);
      renderSelectedHeadAttn(d);
      renderHeadAttentionViz(d);
    };
  });
}

// =========================================================================
// TAB 3: DIRECT LOGIT ATTRIBUTION (DLA)
// =========================================================================

async function runDla() {
  const prompt = $("dla-prompt").value.trim();
  const target_good = $("dla-good").value;
  const target_bad = $("dla-bad").value || null;
  if (!prompt || !target_good) return toast("Provide prompt and target_good.", true);

  $("btn-run-dla").disabled = true;
  toast("Computing exact Direct Logit Attribution...");
  try {
    const res = await apiJson("/api/mech/dla", {
      method: "POST",
      body: JSON.stringify({
        prompt,
        target_good,
        target_bad,
        prepend_soh: $("dla-soh").checked,
      }),
    });
    renderDla(res);
    toast(`Exact DLA complete (recon_err = ${res.recon_err.toExponential(1)})`);
  } catch (e) {
    toast(`DLA error: ${e.message}`, true);
  } finally {
    $("btn-run-dla").disabled = false;
  }
}

function renderDla(r) {
  $("dla-results").classList.remove("hidden");
  $("dla-metric-lbl").textContent = r.metric;
  const pBadHtml = r.p_bad_pct != null ? `<div class="kpi"><span>P(bad)</span><strong>${r.p_bad_pct}%</strong></div>` : "";
  const mColor = r.total_logit_metric >= 0 ? "var(--good)" : "var(--bad)";
  $("dla-kpis").innerHTML = `
    <div class="kpi"><span>P(good)</span><strong>${r.p_good_pct}%</strong></div>
    ${pBadHtml}
    <div class="kpi"><span>Total Δ Logit</span><strong style="color:${mColor}">${r.total_logit_metric >= 0 ? "+" : ""}${r.total_logit_metric.toFixed(3)}</strong></div>
    <div class="kpi"><span>SUM SA</span><strong>${r.sum_sa_dla >= 0 ? "+" : ""}${r.sum_sa_dla.toFixed(3)}</strong></div>
    <div class="kpi"><span>SUM MLP</span><strong>${r.sum_mlp_dla >= 0 ? "+" : ""}${r.sum_mlp_dla.toFixed(3)}</strong></div>
    <div class="kpi"><span>Bias</span><strong>${r.bias_contrib >= 0 ? "+" : ""}${r.bias_contrib.toFixed(3)}</strong></div>
    <div class="kpi"><span>Recon Err</span><strong style="color:var(--good)">${r.recon_err.toExponential(1)}</strong></div>
  `;

  // Diverging SVG Waterfall
  const rows = r.sublayers;
  const maxAbs = Math.max(0.25, ...rows.map((s) => Math.abs(s.dla)));
  const W = 920;
  const H = 260;
  const padL = 50;
  const padR = 20;
  const padT = 28;
  const padB = 56;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const midY = padT + plotH / 2;
  const bw = Math.max(12, Math.floor(plotW / rows.length) - 6);
  const step = plotW / rows.length;

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;min-width:600px;height:auto;font-family:var(--mono)">`;
  svg += `<line x1="${padL}" y1="${midY}" x2="${W - padR}" y2="${midY}" stroke="var(--border-hi)" stroke-width="1"/>`;
  svg += `<text x="${padL - 6}" y="${padT + 8}" text-anchor="end" fill="var(--good)" font-size="10">+${maxAbs.toFixed(2)}</text>`;
  svg += `<text x="${padL - 6}" y="${midY + 4}" text-anchor="end" fill="var(--muted)" font-size="10">0</text>`;
  svg += `<text x="${padL - 6}" y="${H - padB}" text-anchor="end" fill="var(--bad)" font-size="10">-${maxAbs.toFixed(2)}</text>`;

  rows.forEach((s, i) => {
    const cx = padL + i * step + step / 2;
    const hVal = (Math.abs(s.dla) / maxAbs) * (plotH / 2 - 14);
    const y = s.dla >= 0 ? midY - hVal : midY;
    const fill = s.dla >= 0 ? "var(--good)" : "var(--bad)";
    svg += `<rect x="${cx - bw / 2}" y="${y}" width="${bw}" height="${Math.max(1.5, hVal)}" rx="3" fill="${fill}" opacity="0.88">
      <title>${esc(s.sublayer)}: ${s.dla >= 0 ? "+" : ""}${s.dla.toFixed(3)} (α=${s.alpha})</title>
    </rect>`;
    const valY = s.dla >= 0 ? y - 5 : y + hVal + 12;
    if (Math.abs(s.dla) > maxAbs * 0.08) {
      svg += `<text x="${cx}" y="${valY}" text-anchor="middle" fill="${fill}" font-size="9.5">${s.dla >= 0 ? "+" : ""}${s.dla.toFixed(2)}</text>`;
    }
    svg += `<text x="${cx}" y="${H - padB + 14}" text-anchor="end" transform="rotate(-42 ${cx} ${H - padB + 14})" fill="var(--muted)" font-size="10">${esc(s.sublayer)}</text>`;
  });
  svg += `</svg>`;
  $("dla-waterfall").innerHTML = svg;

  // Booster / Inhibitor head cards
  const renderHeads = (list, isGood) =>
    list
      .map((h) => {
        const col = isGood ? "var(--good)" : "var(--bad)";
        const gates = `${h.sg != null ? `sg=${h.sg.toFixed(2)}` : ""}${h.sp != null ? ` sp=${h.sp.toFixed(2)}` : ""}`;
        const tags = (h.top_attn || [])
          .map(([pi, t, w]) => `<span class="head-attn-tag">p${pi} <b>${esc(fmtTok(t))}</b> ${(w * 100).toFixed(0)}%</span>`)
          .join("");
        return `
          <div class="head-card" data-head="${esc(h.head)}" style="cursor:pointer" title="Click to inspect ${esc(h.head)} attention pattern">
            <div class="head-card-top">
              <strong>${esc(h.head)}</strong>
              <span class="muted">${gates}</span>
              <strong style="color:${col}">${h.dla >= 0 ? "+" : ""}${h.dla.toFixed(3)}</strong>
            </div>
            <div class="head-attn-tags">${tags}</div>
          </div>`;
      })
      .join("");
  $("dla-boosters").innerHTML = renderHeads(r.top_boosters || [], true);
  $("dla-inhibitors").innerHTML = renderHeads(r.top_inhibitors || [], false);
  document.querySelectorAll("#dla-boosters .head-card, #dla-inhibitors .head-card").forEach((card) => {
    card.onclick = () => {
      const m = /^L(\d+)\.H(\d+)$/.exec(card.dataset.head || "");
      if (!m) return;
      APP.selectedHead = { layer: parseInt(m[1], 10), head: parseInt(m[2], 10) };
      $("attn-prompt").value = $("dla-prompt").value;
      $("attn-soh").checked = $("dla-soh").checked;
      switchTab("attn");
      runTrace();
    };
  });

  // Table
  $("dla-table").querySelector("tbody").innerHTML = rows
    .map(
      (s) => `
      <tr>
        <td><strong>${esc(s.sublayer)}</strong></td>
        <td>${s.alpha >= 0 ? "+" : ""}${s.alpha.toFixed(2)}</td>
        <td style="color:${s.dla >= 0 ? "var(--good)" : "var(--bad)"}">${s.dla >= 0 ? "+" : ""}${s.dla.toFixed(3)}</td>
        <td>${s.p_good_pct.toFixed(1)}%</td>
        <td>${s.p_bad_pct != null ? s.p_bad_pct.toFixed(1) + "%" : "—"}</td>
        <td><div class="lens-pills">${s.top3.map(([t, p]) => `<span class="lens-pill"><b>${esc(fmtTok(t))}</b> ${p}%</span>`).join("")}</div></td>
      </tr>`
    )
    .join("");
}

// =========================================================================
// TAB 4: SOUL PROBES v2 & VIBE LAB
// =========================================================================

function initProbeSubtabs() {
  document.querySelectorAll("#probe-subtabs .seg").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#probe-subtabs .seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      const sub = b.dataset.psub;
      document.querySelectorAll(".psub-panel").forEach((p) => p.classList.toggle("active", p.id === `psub-${sub}`));
    };
  });
}

function renderPairsRefChart(refs, livePairs = null) {
  const items = [];
  if (livePairs) {
    items.push({
      name: `ACTIVE (${APP.status?.model?.ckpt_name || "model"})`,
      all: livePairs.overall_acc_pct,
      soul: livePairs.soul_acc_pct,
      live: true,
    });
  }
  for (const r of refs || []) {
    items.push({ name: r.name, all: r.pairs_all_pct, soul: r.pairs_soul_pct, live: false });
  }
  const narrow = window.innerWidth <= 560;
  const rowH = 30;
  const W = narrow ? 430 : 540;
  const H = 26 + items.length * rowH;
  const lblW = narrow ? 158 : 215;
  const barW = W - lblW - 52;

  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;min-width:${narrow ? 340 : 420}px;height:auto;font-family:var(--mono)">`;
  svg += `<text x="${lblW}" y="14" fill="var(--accent)" font-size="10">■ ALL (40)</text>`;
  svg += `<text x="${lblW + 85}" y="14" fill="var(--violet)" font-size="10">■ SOUL (24)</text>`;
  items.forEach((it, i) => {
    const y = 24 + i * rowH;
    const fillLbl = it.live ? "var(--accent)" : "var(--ink)";
    svg += `<text x="${lblW - 8}" y="${y + 16}" text-anchor="end" fill="${fillLbl}" font-weight="${it.live ? 700 : 400}" font-size="10.5">${esc(it.name.slice(0, narrow ? 22 : 30))}</text>`;
    const wA = (it.all / 100) * barW;
    const wS = (it.soul / 100) * barW;
    svg += `<rect x="${lblW}" y="${y + 2}" width="${wA}" height="9" rx="3" fill="${it.live ? "var(--good)" : "var(--accent)"}" opacity="0.9"/>`;
    svg += `<text x="${lblW + wA + 5}" y="${y + 10}" fill="var(--muted)" font-size="9.5">${it.all.toFixed(1)}%</text>`;
    svg += `<rect x="${lblW}" y="${y + 13}" width="${wS}" height="9" rx="3" fill="var(--violet)" opacity="0.85"/>`;
    svg += `<text x="${lblW + wS + 5}" y="${y + 21}" fill="var(--muted)" font-size="9.5">${it.soul.toFixed(1)}%</text>`;
  });
  svg += `</svg>`;
  $("pairs-ref-chart").innerHTML = svg;
}

function renderPairsTable() {
  const cat = APP.catalog?.minimal_pairs || [];
  const tbody = $("pairs-table").querySelector("tbody");
  const filter = APP.pairsAxisFilter;
  $("pairs-filter-lbl").textContent = filter ? `Showing: ${filter}` : `Showing: All ${cat.length}`;

  // Build quick lookup from pairsData if run
  const resMap = {};
  if (APP.pairsData?.details) {
    for (const [ax, arr] of Object.entries(APP.pairsData.details)) {
      arr.forEach((r) => { resMap[`${ax}::${r.label}`] = r; });
    }
  }

  tbody.innerHTML = cat
    .filter((p) => !filter || p.axis === filter)
    .map((p) => {
      const r = resMap[`${p.axis}::${p.label}`];
      const badge = r
        ? r.ok
          ? `<span class="pill pill-good">PASS</span>`
          : `<span class="pill pill-bad">FAIL</span>`
        : `<span class="pill pill-muted">—</span>`;
      const bestG = r ? r.best_good[0] : p.goods[0];
      const bestB = r ? r.best_bad[0] : p.bads[0];
      const cmp = r
        ? `<span style="color:var(--good)">${esc(bestG)}</span> (${r.best_good[1]}) vs <span style="color:var(--bad)">${esc(bestB)}</span> (${r.best_bad[1]})`
        : `${esc(p.goods.join("/"))} vs ${esc(p.bads.join("/"))}`;
      const mStr = r
        ? `<strong style="color:${r.ok ? "var(--good)" : "var(--bad)"}">${r.margin >= 0 ? "+" : ""}${r.margin.toFixed(2)}</strong>`
        : "—";
      return `
        <tr>
          <td>${badge}</td>
          <td class="muted">${esc(p.axis)}</td>
          <td title="${esc(p.prompt)}"><strong>${esc(p.label)}</strong><div class="muted" style="font-family:var(--sans);font-size:11px;max-width:340px;white-space:normal">${esc(p.prompt.slice(0, 95))}${p.prompt.length > 95 ? "…" : ""}</div></td>
          <td>${cmp}</td>
          <td>${mStr}</td>
          <td><button class="btn btn-sm btn-secondary btn-pair-dla" data-idx="${p.idx}" data-good="${esc(bestG)}" data-bad="${esc(bestB)}">Dissect in DLA →</button></td>
        </tr>`;
    })
    .join("");

  tbody.querySelectorAll(".btn-pair-dla").forEach((btn) => {
    btn.onclick = () => {
      const p = cat[parseInt(btn.dataset.idx, 10)];
      $("dla-prompt").value = p.prompt;
      $("dla-good").value = btn.dataset.good;
      $("dla-bad").value = btn.dataset.bad;
      switchTab("dla");
      runDla();
    };
  });
}

async function runAllPairs() {
  const btn = $("btn-run-pairs");
  btn.disabled = true;
  toast("Running all 40 Soul Probes v2 minimal pairs...");
  try {
    const res = await apiJson("/api/probes/pairs", {
      method: "POST",
      body: JSON.stringify({ force: true }),
    });
    APP.pairsData = res;
    $("pairs-kpis").classList.remove("hidden");
    $("pairs-kpis").innerHTML = `
      <div class="kpi"><span>ALL (40)</span><strong style="color:var(--accent)">${res.n_ok}/${res.n_tot} (${res.overall_acc_pct}%)</strong></div>
      <div class="kpi"><span>SOUL (24)</span><strong style="color:var(--violet)">${res.soul_n_ok}/${res.soul_n_tot} (${res.soul_acc_pct}%)</strong></div>
      <div class="kpi"><span>Mean Margin Δ</span><strong>${res.mean_margin >= 0 ? "+" : ""}${res.mean_margin.toFixed(3)}</strong></div>
      <div class="kpi"><span>Soul Margin Δ</span><strong>${res.soul_mean_margin >= 0 ? "+" : ""}${res.soul_mean_margin.toFixed(3)}</strong></div>
      <div class="kpi"><span>Time</span><strong>${res.elapsed_s}s</strong></div>
    `;
    renderPairsRefChart(res.references || APP.catalog?.references, res);

    const axBox = $("pairs-axes");
    axBox.innerHTML = Object.entries(res.by_axis)
      .map(
        ([ax, v]) => `
        <div class="axis-card${APP.pairsAxisFilter === ax ? " active" : ""}" data-ax="${esc(ax)}">
          <div class="ax-name">${esc(ax)}</div>
          <div class="ax-score">${v.n_ok}/${v.n_tot} <span style="font-size:13px;color:var(--muted)">(${v.acc_pct}%)</span></div>
          <div class="ax-sub">mean Δ = ${v.mean_margin >= 0 ? "+" : ""}${v.mean_margin.toFixed(2)}</div>
        </div>`
      )
      .join("");
    axBox.querySelectorAll(".axis-card").forEach((c) => {
      c.onclick = () => {
        APP.pairsAxisFilter = APP.pairsAxisFilter === c.dataset.ax ? null : c.dataset.ax;
        axBox.querySelectorAll(".axis-card").forEach((x) => x.classList.toggle("active", x.dataset.ax === APP.pairsAxisFilter));
        renderPairsTable();
      };
    });
    renderPairsTable();
    toast(`Minimal pairs complete: ${res.n_ok}/${res.n_tot} (${res.overall_acc_pct}%) in ${res.elapsed_s}s`);
  } catch (e) {
    toast(`Minimal pairs failed: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

function renderOpenSuite() {
  const suites = APP.catalog?.open_suites || {};
  const chips = $("open-suite-chips");
  chips.innerHTML = Object.entries(suites)
    .map(
      ([k, arr]) =>
        `<button class="chip${APP.activeOpenSuite === k ? " active" : ""}" data-suite="${esc(k)}">${esc(k)} (${arr.length})</button>`
    )
    .join("");
  chips.querySelectorAll(".chip").forEach((b) => {
    b.onclick = () => {
      APP.activeOpenSuite = b.dataset.suite;
      renderOpenSuite();
    };
  });

  const items = suites[APP.activeOpenSuite] || [];
  const resForSuite = APP.openResults[APP.activeOpenSuite] || {};
  const cards = $("open-probe-cards");
  cards.innerHTML = items
    .map((it) => {
      const r = resForSuite[it.idx];
      const badges = r
        ? `<span class="pill">rep4 ${r.rep4_pct}%</span><span class="pill">d3 ${r.dist3}</span><span class="pill">nw4 ${r.nw4_pct}%</span>`
        : "";
      const contHtml = r ? `<span class="p-cont">${esc(r.continuation)}</span>` : `<span class="muted"> (not run yet)</span>`;
      const xrayBtn = r ? `<button class="btn btn-sm btn-ghost btn-open-xray" data-idx="${it.idx}">X-Ray →</button>` : "";
      return `
        <div class="probe-card">
          <div class="probe-card-head">
            <span class="probe-card-title">#${it.idx + 1} · ${esc(it.label)}</span>
            <div class="btn-row-inline">
              ${badges}
              ${xrayBtn}
              <button class="btn btn-sm btn-secondary btn-run-one-open" data-idx="${it.idx}">Run</button>
            </div>
          </div>
          <div class="probe-text"><span class="p-prompt">${esc(it.prompt)}</span>${contHtml}</div>
        </div>`;
    })
    .join("");

  cards.querySelectorAll(".btn-run-one-open").forEach((b) => {
    b.onclick = () => runOpenProbes(APP.activeOpenSuite, parseInt(b.dataset.idx, 10));
  });
  cards.querySelectorAll(".btn-open-xray").forEach((b) => {
    b.onclick = () => {
      const r = resForSuite[parseInt(b.dataset.idx, 10)];
      if (!r) return;
      $("attn-prompt").value = r.prompt + r.continuation;
      switchTab("attn");
      runTrace();
    };
  });
}

async function runOpenProbes(suite, idx = null) {
  toast(idx == null ? `Running suite ${suite}...` : `Running probe #${idx + 1}...`);
  try {
    const res = await apiJson("/api/probes/open", {
      method: "POST",
      body: JSON.stringify({ suite, idx }),
    });
    if (!APP.openResults[suite]) APP.openResults[suite] = {};
    for (const item of res.items) APP.openResults[suite][item.idx] = item;
    renderOpenSuite();
    toast(`Ran ${res.items.length} probe(s) in ${res.elapsed_s}s`);
  } catch (e) {
    toast(`Open probe error: ${e.message}`, true);
  }
}

function renderVibeCards() {
  const prompts = APP.catalog?.vibe_prompts || [];
  const res = APP.vibeResults;
  if (res?.summary) {
    $("vibe-summary").classList.remove("hidden");
    $("vibe-summary").innerHTML = `
      <div class="kpi"><span>Mean rep4%</span><strong>${res.summary.mean_rep4_pct}%</strong></div>
      <div class="kpi"><span>Mean dist3</span><strong>${res.summary.mean_dist3}</strong></div>
      <div class="kpi"><span>Mean nw4%</span><strong>${res.summary.mean_nw4_pct}%</strong></div>
      <div class="kpi"><span>Greedy rep4%</span><strong>${res.summary.greedy_mean_rep4_pct}%</strong></div>
    `;
  }
  const byIdx = {};
  (res?.scenes || []).forEach((s) => { byIdx[s.idx] = s; });

  const html = prompts
    .map((p) => {
      const r = byIdx[p.idx];
      const badges = r
        ? `<span class="pill">rep4 ${r.rep4_pct}%</span><span class="pill">d3 ${r.dist3}</span><span class="pill">nw4 ${r.nw4_pct}%</span>`
        : "";
      const cont = r ? `<span class="p-cont">${esc(r.continuation)}</span>` : `<span class="muted"> (click Run)</span>`;
      const xray = r ? `<button class="btn btn-sm btn-ghost btn-vibe-xray" data-idx="${p.idx}">X-Ray →</button>` : "";
      return `
        <div class="probe-card">
          <div class="probe-card-head">
            <span class="probe-card-title">${esc(p.tag)}</span>
            <div class="btn-row-inline">
              ${badges}
              ${xray}
              <button class="btn btn-sm btn-secondary btn-run-one-vibe" data-idx="${p.idx}">Run</button>
            </div>
          </div>
          <div class="probe-text"><span class="p-prompt">${esc(p.prompt)}</span>${cont}</div>
        </div>`;
    })
    .join("");

  const greedyHtml = (res?.greedy || [])
    .map(
      (g) => `
      <div class="probe-card">
        <div class="probe-card-head">
          <span class="probe-card-title">${esc(g.tag)} · <span style="color:var(--warn)">GREEDY T=0.0</span></span>
          <div class="btn-row-inline"><span class="pill">rep4 ${g.rep4_pct}%</span><span class="pill">d3 ${g.dist3}</span></div>
        </div>
        <div class="probe-text"><span class="p-prompt">${esc(g.prompt)}</span><span class="p-cont">${esc(g.continuation)}</span></div>
      </div>`
    )
    .join("");

  const box = $("vibe-cards");
  box.innerHTML = html + greedyHtml;
  box.querySelectorAll(".btn-run-one-vibe").forEach((b) => {
    b.onclick = () => runVibe([parseInt(b.dataset.idx, 10)], false);
  });
  box.querySelectorAll(".btn-vibe-xray").forEach((b) => {
    b.onclick = () => {
      const r = byIdx[parseInt(b.dataset.idx, 10)];
      if (!r) return;
      $("attn-prompt").value = r.prompt + r.continuation;
      switchTab("attn");
      runTrace();
    };
  });
}

async function runVibe(indices = null, includeGreedy = true) {
  toast(indices ? "Generating vibe scene..." : "Running 8 vibe scenes + 2 greedy checks...");
  try {
    const res = await apiJson("/api/probes/vibe", {
      method: "POST",
      body: JSON.stringify({ indices, include_greedy: includeGreedy }),
    });
    if (indices && APP.vibeResults) {
      const map = new Map(APP.vibeResults.scenes.map((s) => [s.idx, s]));
      res.scenes.forEach((s) => map.set(s.idx, s));
      APP.vibeResults.scenes = Array.from(map.values());
    } else {
      APP.vibeResults = res;
    }
    renderVibeCards();
    toast(`Vibe check done in ${res.elapsed_s}s`);
  } catch (e) {
    toast(`Vibe error: ${e.message}`, true);
  }
}

// =========================================================================
// TAB 5: MODEL ANATOMY & EVAL
// =========================================================================

function renderReferenceLeaderboard(refs, liveEval = null) {
  const tbody = $("ref-leaderboard").querySelector("tbody");
  let rowsHtml = "";
  if (liveEval) {
    const is2048 = liveEval.split === "ev2048";
    const name = `ACTIVE (${APP.status?.model?.ckpt_name || "model"})`;
    const pM = APP.status?.model?.params_total_m ? `${APP.status.model.params_total_m.toFixed(0)}M` : "—";
    const pAll = APP.pairsData ? `${APP.pairsData.n_ok}/${APP.pairsData.n_tot}` : "—";
    const pSoul = APP.pairsData ? `${APP.pairsData.soul_n_ok}/${APP.pairsData.soul_n_tot}` : "—";
    rowsHtml += `
      <tr class="row-highlight">
        <td>${esc(name)}</td>
        <td>${pM}</td>
        <td>${!is2048 ? liveEval.clean3.bpb.toFixed(5) : "—"}</td>
        <td>${is2048 ? liveEval.clean3.bpb.toFixed(5) : "—"}</td>
        <td>${is2048 ? liveEval.unique2.bpb.toFixed(5) : "—"}</td>
        <td>${liveEval.clean3.gap_m >= 0 ? "+" : ""}${liveEval.clean3.gap_m.toFixed(1)}m</td>
        <td>${pAll}</td>
        <td>${pSoul}</td>
        <td>—</td>
        <td>—</td>
      </tr>`;
  }
  rowsHtml += (refs || [])
    .map(
      (r) => `
      <tr>
        <td>${esc(r.name)}</td>
        <td>${r.params_tot_m.toFixed(0)}M</td>
        <td>${r.ev512_clean3.toFixed(5)}</td>
        <td>${r.ev2048_clean3.toFixed(5)}</td>
        <td>${r.ev2048_unique2.toFixed(5)}</td>
        <td>${r.ev2048_gap_m >= 0 ? "+" : ""}${r.ev2048_gap_m.toFixed(1)}m</td>
        <td>${esc(r.pairs_all || "—")}</td>
        <td>${esc(r.pairs_soul || "—")}</td>
        <td>${r.vibe_rep4_pct != null ? r.vibe_rep4_pct.toFixed(1) + "%" : "—"}</td>
        <td>${r.nw4_pct != null ? r.nw4_pct.toFixed(2) + "%" : "—"}</td>
      </tr>`
    )
    .join("");
  tbody.innerHTML = rowsHtml;
}

async function runLiveEval(split) {
  toast(`Evaluating ${split} (exact UTF-8 BPB + calibration)...`);
  $("btn-eval-512").disabled = true;
  $("btn-eval-2048").disabled = true;
  try {
    const res = await apiJson("/api/eval", {
      method: "POST",
      body: JSON.stringify({ split }),
    });
    APP.liveEval = res;
    $("eval-live-kpis").classList.remove("hidden");
    const ps = Object.entries(res.per_src)
      .map(([k, v]) => `<div class="kpi"><span>${esc(k)}</span><strong>${v.bpb.toFixed(4)}</strong></div>`)
      .join("");
    $("eval-live-kpis").innerHTML = `
      <div class="kpi"><span>${split.toUpperCase()} clean3</span><strong style="color:var(--accent)">${res.clean3.bpb.toFixed(5)}</strong></div>
      <div class="kpi"><span>unique2</span><strong>${res.unique2.bpb.toFixed(5)}</strong></div>
      <div class="kpi"><span>all4</span><strong>${res.all4.bpb.toFixed(5)}</strong></div>
      <div class="kpi"><span>Calib Gap</span><strong>${res.clean3.gap_m >= 0 ? "+" : ""}${res.clean3.gap_m.toFixed(1)}m (T*=${res.best_T_clean3})</strong></div>
      ${ps}
      <div class="kpi"><span>Time</span><strong>${res.elapsed_s}s</strong></div>
    `;
    renderReferenceLeaderboard(res.references, res);
    toast(`${split} done: clean3=${res.clean3.bpb.toFixed(5)} (${res.elapsed_s}s)`);
  } catch (e) {
    toast(`Eval failed: ${e.message}`, true);
  } finally {
    $("btn-eval-512").disabled = false;
    $("btn-eval-2048").disabled = false;
  }
}

async function loadGatesAnatomy() {
  try {
    const data = await apiJson("/api/mech/gates");
    APP.gatesLoaded = true;
    const tbody = $("gates-table").querySelector("tbody");
    tbody.innerHTML = data.gates.layers
      .map((r) => {
        const q = r.qwen_gate;
        const p = r.post_gate;
        const c = r.canon_past_energy_pct;
        return `
          <tr>
            <td><strong>L${r.layer}</strong></td>
            <td>${q ? q.eff_rank.toFixed(1) : "—"}</td>
            <td>${q ? q.rank80 : "—"}</td>
            <td>${q && q.diag_block_pct != null ? q.diag_block_pct.toFixed(1) + "%" : "—"}</td>
            <td>${q ? `${Math.round(q.r2_wq_pct)}/${Math.round(q.r2_wk_pct)}/${Math.round(q.r2_wv_pct)}/${Math.round(q.r2_wo_pct)}%` : "—"}</td>
            <td>${p ? p.head_eff_rank.toFixed(1) : "—"}</td>
            <td>${p && p.bias_open_pct != null ? p.bias_open_pct.toFixed(1) + "%" : "—"}</td>
            <td>${c.sa.toFixed(1)}% / ${c.mlp.toFixed(1)}%</td>
          </tr>`;
      })
      .join("");

    // Render dense_alphas lower-triangular heatmap
    const dm = data.dense_matrix;
    const box = $("dense-heatmap");
    if (!dm) {
      box.innerHTML = `<div class="empty-hint">This checkpoint does not use <code>dense_residual</code>.</div>`;
      return;
    }
    const nRows = dm.rows.length;
    const nCols = dm.src_labels.length;
    const cell = 24;
    const padL = 56;
    const padT = 50;
    const W = padL + nCols * cell + 12;
    const H = padT + nRows * cell + 12;
    const maxV = Math.max(0.5, ...dm.rows.flat().map((v) => Math.abs(v)));

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;font-family:var(--mono)">`;
    dm.src_labels.forEach((lbl, c) => {
      const cx = padL + c * cell + cell / 2;
      svg += `<text x="${cx}" y="${padT - 6}" text-anchor="start" transform="rotate(-48 ${cx} ${padT - 6})" fill="var(--muted)" font-size="9">${esc(lbl)}</text>`;
    });
    dm.rows.forEach((row, r) => {
      const ry = padT + r * cell;
      svg += `<text x="${padL - 5}" y="${ry + cell / 2 + 3}" text-anchor="end" fill="${r === nRows - 1 ? "var(--accent)" : "var(--muted)"}" font-size="9">${esc(dm.dst_labels[r])}</text>`;
      row.forEach((v, c) => {
        const mag = Math.min(1, Math.abs(v) / maxV);
        const col = v >= 0 ? `rgba(45, 212, 191, ${(0.08 + mag * 0.85).toFixed(2)})` : `rgba(248, 113, 113, ${(0.12 + mag * 0.85).toFixed(2)})`;
        svg += `<rect x="${padL + c * cell + 1}" y="${ry + 1}" width="${cell - 2}" height="${cell - 2}" rx="3" fill="${col}">
          <title>${esc(dm.src_labels[c])} ${esc(dm.dst_labels[r])}: ${v >= 0 ? "+" : ""}${v.toFixed(3)}</title>
        </rect>`;
        if (cell >= 22) {
          svg += `<text x="${padL + c * cell + cell / 2}" y="${ry + cell / 2 + 3}" text-anchor="middle" fill="var(--ink)" font-size="7.5">${v.toFixed(1)}</text>`;
        }
      });
    });
    svg += `</svg>`;
    box.innerHTML = svg;
  } catch (e) {
    toast(`Anatomy load error: ${e.message}`, true);
  }
}

async function runNormsDiag() {
  const btn = $("btn-run-norms");
  btn.disabled = true;
  toast("Computing residual norms & positional BPB on ev512...");
  try {
    const r = await apiJson("/api/mech/norms", { method: "POST", body: JSON.stringify({ max_chunks: 16 }) });
    const c = r.correlations;
    const posRows = r.positional_bpb
      .map((p) => `<tr><td>${esc(p.positions)}</td><td><strong>${p.bpb.toFixed(4)}</strong></td><td>${p.ent_bpb.toFixed(4)}</td><td>${p.gap_m >= 0 ? "+" : ""}${p.gap_m.toFixed(1)}m</td></tr>`)
      .join("");
    const lRows = r.layers
      .map((l) => `<tr><td>L${l.layer}</td><td>${l.sa_rms.toFixed(3)}</td><td>${l.mlp_rms.toFixed(3)}</td><td>${l.sa_to_mlp.toFixed(2)}</td><td>${l.cos_sa_mlp >= 0 ? "+" : ""}${l.cos_sa_mlp.toFixed(2)}</td></tr>`)
      .join("");
    $("norms-body").innerHTML = `
      <div class="kpi-strip">
        <div class="kpi"><span>‖h_final‖</span><strong>${r.mean_h_norm}</strong></div>
        <div class="kpi"><span>r(‖h‖, H)</span><strong>${c.r_h_entropy >= 0 ? "+" : ""}${c.r_h_entropy}</strong></div>
        <div class="kpi"><span>r(‖h‖, top1)</span><strong>${c.r_h_top1_p >= 0 ? "+" : ""}${c.r_h_top1_p}</strong></div>
        <div class="kpi"><span>r(‖h‖, CE)</span><strong>${c.r_h_ce >= 0 ? "+" : ""}${c.r_h_ce}</strong></div>
      </div>
      <div class="sub-label">Positional BPB &amp; Calibration Gap:</div>
      <table class="data-table"><thead><tr><th>Positions</th><th>BPB</th><th>Ent BPB</th><th>Gap</th></tr></thead><tbody>${posRows}</tbody></table>
      <div class="sub-label">Per-Layer Update RMS:</div>
      <table class="data-table"><thead><tr><th>L</th><th>SA RMS</th><th>MLP RMS</th><th>SA/MLP</th><th>cos(SA,MLP)</th></tr></thead><tbody>${lRows}</tbody></table>
    `;
    toast("Residual norms & positional BPB ready.");
  } catch (e) {
    toast(`Norms error: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

async function runRopeDiag() {
  const btn = $("btn-run-rope");
  btn.disabled = true;
  toast("Running RoPE phantom-gradient X-ray...");
  try {
    const r = await apiJson("/api/mech/rope", { method: "POST", body: JSON.stringify({ max_chunks: 8 }) });
    if (r.error) throw new Error(r.error);
    const lRows = r.layers
      .map((l) => `<tr><td>L${l.layer}</td><td>${l.rot_pct.toFixed(1)}%</td><td>${l.rad_pct.toFixed(1)}%</td><td>${l.dlogw_split_r >= 0 ? "+" : ""}${l.dlogw_split_r.toFixed(3)}</td><td>${l.relbias_split_r >= 0 ? "+" : ""}${l.relbias_split_r.toFixed(3)}</td></tr>`)
      .join("");
    const oRows = r.octaves
      .map((o) => `<tr><td>f[${o.bands}]</td><td>${o.wavelength_tok[0]}..${o.wavelength_tok[1]}</td><td>${o.qk_norm2.toFixed(3)}</td><td>${o.mean_dlogw >= 0 ? "+" : ""}${o.mean_dlogw.toFixed(5)}</td></tr>`)
      .join("");
    const rbPills = Object.entries(r.rel_distance_bias || {})
      .map(([k, v]) => `<span class="pill">${k}: ${v >= 0 ? "+" : ""}${v.toFixed(4)}</span>`)
      .join(" ");
    $("rope-body").innerHTML = `
      <div class="sub-label">Per-Layer Tangent (Rot%) vs Radial (Rad%) Energy (RoPE base=${Math.round(r.rope_base)}):</div>
      <table class="data-table"><thead><tr><th>L</th><th>Rot%</th><th>Rad%</th><th>dlogw r_sh</th><th>RelB r_sh</th></tr></thead><tbody>${lRows}</tbody></table>
      <div class="sub-label">Frequency Octaves (fast → slow):</div>
      <table class="data-table"><thead><tr><th>Bands</th><th>Wavelen (tok)</th><th>‖qk‖²</th><th>mean dlogw</th></tr></thead><tbody>${oRows}</tbody></table>
      <div class="sub-label">Relative-Distance Residual Bias Gradient:</div>
      <div class="pill-strip">${rbPills}</div>
    `;
    toast("RoPE phantom X-ray ready.");
  } catch (e) {
    toast(`RoPE X-ray error: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

// =========================================================================
// BOOTSTRAP
// =========================================================================

async function init() {
  initTheme();
  initTabs();
  initProbeSubtabs();

  // Bind sliders
  const sliders = [
    ["sl-temp", "val-temp", (v) => parseFloat(v).toFixed(2)],
    ["sl-topp", "val-topp", (v) => parseFloat(v).toFixed(2)],
    ["sl-topk", "val-topk", (v) => v],
    ["sl-rep", "val-rep", (v) => parseFloat(v).toFixed(2)],
    ["sl-cfg", "val-cfg", (v) => parseFloat(v).toFixed(1)],
    ["sl-maxtok", "val-maxtok", (v) => v],
  ];
  sliders.forEach(([sId, vId, fn]) => {
    $(sId).addEventListener("input", () => {
      $(vId).textContent = fn($(sId).value);
      updateSamplerSummary();
    });
  });
  updateSamplerSummary();

  // Mobile drawers & compact initial fold on phones
  $("btn-mobile-ckpt")?.addEventListener("click", () => {
    const isOpen = $("topbar")?.classList.contains("drawer-open");
    setTopbarDrawer(!isOpen);
  });
  $("btn-close-drawer")?.addEventListener("click", closeTokenSheet);
  $("drawer-backdrop")?.addEventListener("click", closeTokenSheet);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeTokenSheet();
      setTopbarDrawer(false);
    }
  });
  if (isPhoneViewport()) {
    $("sampler-details")?.removeAttribute("open");
    $("saved-box")?.removeAttribute("open");
  }
  let lastNarrow = window.innerWidth <= 640;
  window.addEventListener("resize", () => {
    if (!isMobileViewport()) closeTokenSheet();
    if (!isPhoneViewport()) {
      setTopbarDrawer(false);
      $("sampler-details")?.setAttribute("open", "");
    }
    const nowNarrow = window.innerWidth <= 640;
    if (nowNarrow !== lastNarrow) {
      lastNarrow = nowNarrow;
      if (APP.traceData) renderHeadAttentionViz(APP.traceData);
      if (APP.catalog) renderPairsRefChart(APP.catalog.references, APP.pairsData);
    }
  });

  // Color modes
  document.querySelectorAll("#color-mode-group .seg").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#color-mode-group .seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      APP.colorMode = b.dataset.cmode;
      renderTokenStream();
    };
  });

  // Gate / head metric view selector
  document.querySelectorAll("#gate-view-group .seg").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#gate-view-group .seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      APP.gateView = b.dataset.gview;
      if (APP.traceData) renderGateHeatmap(APP.traceData);
    };
  });

  // Attention outgoing / incoming direction + Hide BOS sink + Full Explorer viz mode
  document.querySelectorAll("#attn-dir-group .seg").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#attn-dir-group .seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      APP.attnDir = b.dataset.adir;
      if (APP.traceData) renderSelectedHeadAttn(APP.traceData);
    };
  });
  $("chk-hide-bos").addEventListener("change", () => {
    APP.hideBos = $("chk-hide-bos").checked;
    if (APP.traceData) {
      renderSelectedHeadAttn(APP.traceData);
      renderHeadAttentionViz(APP.traceData);
    }
  });
  document.querySelectorAll("#attn-viz-group .seg").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll("#attn-viz-group .seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      APP.attnViz = b.dataset.aviz;
      if (APP.traceData) renderHeadAttentionViz(APP.traceData);
    };
  });
  $("chk-multi-head").addEventListener("change", () => {
    APP.multiHeadArcs = $("chk-multi-head").checked;
    if (APP.traceData) renderHeadAttentionViz(APP.traceData);
  });

  // Buttons
  $("btn-load-ckpt").onclick = loadCheckpointUI;
  $("btn-gen").onclick = runGenerate;
  $("btn-stop").onclick = stopGenerate;
  $("btn-continue").onclick = () => {
    if (APP.tokens.length) $("gen-prompt").value = fullStreamText();
  };
  $("btn-clear").onclick = () => {
    APP.tokens = [];
    APP.selectedTokIdx = null;
    renderTokenStream();
  };
  $("gen-prompt").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runGenerate();
    }
  });
  $("btn-gen-to-attn").onclick = () => {
    const txt = APP.tokens.length ? fullStreamText() : $("gen-prompt").value;
    $("attn-prompt").value = txt;
    switchTab("attn");
    runTrace();
  };
  $("btn-gen-to-dla").onclick = () => {
    const txt = APP.tokens.length ? fullStreamText() : $("gen-prompt").value;
    $("dla-prompt").value = txt;
    switchTab("dla");
  };

  $("btn-trace").onclick = () => runTrace();
  $("btn-run-dla").onclick = runDla;
  $("btn-run-pairs").onclick = runAllPairs;
  $("btn-pairs-show-all").onclick = () => {
    APP.pairsAxisFilter = null;
    document.querySelectorAll(".axis-card").forEach((x) => x.classList.remove("active"));
    renderPairsTable();
  };
  $("btn-run-suite").onclick = () => runOpenProbes(APP.activeOpenSuite, null);
  $("btn-run-vibe-all").onclick = () => runVibe(null, true);
  $("btn-eval-512").onclick = () => runLiveEval("ev512");
  $("btn-eval-2048").onclick = () => runLiveEval("ev2048");
  $("btn-reload-gates").onclick = loadGatesAnatomy;
  $("btn-run-norms").onclick = runNormsDiag;
  $("btn-run-rope").onclick = runRopeDiag;

  // Load status & probe catalog
  try {
    const [_, catalog] = await Promise.all([refreshStatus(), apiJson("/api/probes/catalog")]);
    APP.catalog = catalog;

    // Prompt presets
    $("prompt-presets").innerHTML = (catalog.prompt_presets || [])
      .map((p, i) => `<button class="chip" data-pi="${i}">${esc(p.label)}</button>`)
      .join("");
    $("prompt-presets").querySelectorAll(".chip").forEach((b) => {
      b.onclick = () => { $("gen-prompt").value = catalog.prompt_presets[parseInt(b.dataset.pi, 10)].prompt; };
    });

    // DLA presets
    $("dla-presets").innerHTML = (catalog.dla_presets || [])
      .map((p, i) => `<button class="chip" data-di="${i}">${esc(p.label)}</button>`)
      .join("");
    $("dla-presets").querySelectorAll(".chip").forEach((b) => {
      b.onclick = () => {
        const pr = catalog.dla_presets[parseInt(b.dataset.di, 10)];
        $("dla-prompt").value = pr.prompt;
        $("dla-good").value = pr.target_good;
        $("dla-bad").value = pr.target_bad;
        runDla();
      };
    });

    renderPairsRefChart(catalog.references, null);
    renderPairsTable();
    renderOpenSuite();
    renderVibeCards();
    renderColorLegend();
  } catch (e) {
    toast(`Init error: ${e.message}`, true);
  }
}

document.addEventListener("DOMContentLoaded", init);
