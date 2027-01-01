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
  charData: null,
  charAxisFilter: null,
  activeOpenSuite: "psychology_depth",
  openResults: {},
  vibeResults: null,
  dialogueResults: null,
  liveEval: null,
  gatesLoaded: false,
  runtimeSyncedAt: 0,
  uploadXhr: null,
  pendingDeleteName: null,
  renamingName: null,
  pendingAssetKey: null,
  // Main Chat & Raw Completion interface state
  playMode: "chat",
  playThinking: false,
  playModeUserSet: false,
  playThinkUserSet: false,
  playGenerating: false,
  playAbortCtrl: null,
  rawLastPrefix: null,
  rawLastThought: "",
  rawLastWire: "",
  chatMessages: [],
  chatEditingIdx: null,
  chatLastWire: "",
  playLastCtx: null,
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
  const k = parseInt($("sl-topk").value, 10);
  const m = $("sl-maxtok").value;
  el.textContent = k > 0 ? `T=${t} · p=${p} · k=${k} · ${m}t` : `T=${t} · p=${p} · ${m}t`;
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
  closePlaySettingsDrawer();
  setTopbarDrawer(false);
  document.body.classList.toggle("is-chat-tab", tabName === "complete");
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
    if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "w" || e.key === "W") {
      if ($("weights-drawer")?.classList.contains("open")) closeWeightsDrawer();
      else openWeightsDrawer();
      return;
    }
    const map = { "1": "complete", "2": "gen", "3": "attn", "4": "dla", "5": "probes", "6": "anatomy" };
    if (map[e.key]) switchTab(map[e.key]);
  });
}

// =========================================================================
// STATUS & CHECKPOINT SWITCHING
// =========================================================================

function fmtDuration(sec) {
  if (sec == null || !isFinite(sec)) return "—";
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  if (m >= 60) {
    const h = Math.floor(m / 60);
    return `${h}h ${String(m % 60).padStart(2, "0")}m`;
  }
  return m > 0 ? `${m}m ${String(r).padStart(2, "0")}s` : `${r}s`;
}

function fmtDateShort(mtime) {
  if (!mtime) return "";
  try {
    return new Date(mtime * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  } catch {
    return "";
  }
}

function currentIdleCountdown(mem) {
  if (!mem || mem.state !== "loaded" || !mem.idle_timeout_s) return null;
  if (mem.active_ops > 0) return mem.idle_timeout_s;
  const elapsed = (Date.now() - (APP.runtimeSyncedAt || Date.now())) / 1000;
  const base = mem.seconds_until_unload != null ? mem.seconds_until_unload : mem.idle_timeout_s;
  return Math.max(0, Math.round(base - elapsed));
}

function setRuntimeStateClass(el, state) {
  if (!el) return;
  el.classList.remove("state-loaded", "state-sleeping", "state-waking", "state-empty");
  el.classList.add(`state-${state || "empty"}`);
}

function maybeNotifyWake() {
  const st = APP.status;
  if (st?.memory?.state === "sleeping") {
    setRuntimeStateClass($("brand-dot"), "waking");
    setRuntimeStateClass($("runtime-pill"), "waking");
    const name = st.model?.standby_ckpt_name || "model";
    toast(`Waking ${name} from sleep...`);
  }
}

function renderModelPills(m, mem = null) {
  const el = $("model-pills");
  const mobLbl = $("mobile-model-lbl");
  if (!m || !m.loaded) {
    if (m?.sleeping && m?.standby_ckpt_name) {
      el.innerHTML = `
        <span class="pill" style="border-color:var(--violet);color:var(--violet)">☾ Standby · ${esc(m.standby_ckpt_name)}</span>
        <span class="pill pill-muted">0 MB weights · auto-wakes</span>
      `;
      if (mobLbl) mobLbl.textContent = `☾ ${m.standby_ckpt_name.slice(0, 14)}`;
    } else {
      el.innerHTML = `<span class="pill pill-warn">No checkpoint loaded</span>`;
      if (mobLbl) mobLbl.textContent = "Load Model";
    }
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
  const dtTag = m.dtype === "bfloat16" ? " · bf16" : "";
  const capPills = [
    m.supports_chat ? `<span class="pill pill-good">ChatML</span>` : "",
    m.supports_think ? `<span class="pill pill-violet">✦ Think</span>` : "",
  ].join("");
  el.innerHTML = `
    <span class="pill pill-accent">${esc(m.model_spec)}</span>
    <span class="pill">${m.params_total_m}M <span class="muted">(${m.params_backbone_m}M bb)</span></span>
    <span class="pill">D=${m.hidden_size} L=${m.num_layers} H=${m.num_heads}</span>
    <span class="pill">${esc(feats)}</span>
    ${capPills}
    <span class="pill">${esc(m.device.toUpperCase())}${esc(dtTag)}${esc(vram)}</span>
  `;
}

function renderRuntimeIndicators() {
  const st = APP.status;
  if (!st) return;
  const mem = st.memory || {};
  const state = mem.state || (st.model?.loaded ? "loaded" : "empty");
  const rss = mem.rss_mb != null ? `${Math.round(mem.rss_mb)} MB` : "—";
  const left = currentIdleCountdown(mem);

  setRuntimeStateClass($("brand-dot"), state);
  setRuntimeStateClass($("runtime-pill"), state);

  const pillTxt = $("runtime-pill-text");
  if (pillTxt) {
    if (state === "loaded") {
      const cd = mem.active_ops > 0 ? " · busy" : left != null ? ` · ☾ ${fmtDuration(left)}` : "";
      pillTxt.textContent = `${rss}${cd}`;
    } else if (state === "sleeping") {
      pillTxt.textContent = `☾ Sleep · ${rss}`;
    } else if (state === "waking") {
      pillTxt.textContent = `Waking...`;
    } else {
      pillTxt.textContent = `${rss} · idle`;
    }
  }

  // Quick sleep icon button in topbar
  const canAdmin = !st.auth?.required || st.auth?.unlocked;
  $("btn-quick-sleep")?.classList.toggle("hidden", !(state === "loaded" && canAdmin));

  // Drawer memory & idle widgets
  const statePill = $("wm-state-pill");
  if (statePill) {
    const labels = {
      loaded: ["LOADED", "pill-good"],
      sleeping: ["SLEEPING", "pill-accent"],
      waking: ["WAKING...", "pill-warn"],
      empty: ["NO WEIGHTS", "pill-muted"],
    };
    const [lbl, cls] = labels[state] || labels.empty;
    statePill.textContent = lbl;
    statePill.className = `pill ${cls}`;
  }

  const denom = mem.limit_mb || mem.host_total_mb || 2048;
  const pct = Math.max(2, Math.min(100, ((mem.rss_mb || 0) / denom) * 100));
  const ramFill = $("wm-ram-fill");
  if (ramFill) {
    ramFill.style.width = `${pct.toFixed(1)}%`;
    ramFill.classList.toggle("warn", pct >= 80);
  }
  const ramSum = $("wm-ram-summary");
  if (ramSum) {
    ramSum.textContent = mem.limit_mb
      ? `${rss} / ${Math.round(mem.limit_mb)} MB limit`
      : `${rss} RSS`;
  }
  const ramMeta = $("wm-ram-meta");
  if (ramMeta) {
    const parts = [];
    if (mem.peak_rss_mb) parts.push(`Peak ${Math.round(mem.peak_rss_mb)} MB`);
    if (mem.host_avail_mb != null) parts.push(`Host avail ${(mem.host_avail_mb / 1024).toFixed(1)} GB`);
    if (st.model?.loaded) parts.push(`Active: ${st.model.ckpt_name} (${st.model.dtype})`);
    else if (st.model?.sleeping) parts.push(`Standby: ${st.model.standby_ckpt_name}`);
    ramMeta.innerHTML = parts.map((p) => `<span>${esc(p)}</span>`).join("");
  }

  const idleTxt = $("wm-idle-text");
  const idleFill = $("wm-idle-fill");
  const sleepBtn = $("btn-wm-sleep");
  if (sleepBtn) {
    sleepBtn.disabled = state !== "loaded" || !canAdmin;
    sleepBtn.title = !canAdmin ? "Unlock admin access to unload manually" : "Unload weights from RAM now";
  }
  if (idleTxt && idleFill) {
    if (state === "loaded") {
      if (!mem.idle_timeout_s) {
        idleTxt.textContent = "Auto-sleep disabled — weights stay resident in RAM.";
        idleFill.style.width = "100%";
      } else if (mem.active_ops > 0) {
        idleTxt.textContent = "Busy running inference — idle timer paused.";
        idleFill.style.width = "100%";
      } else {
        const frac = Math.max(0, Math.min(100, ((left ?? 0) / mem.idle_timeout_s) * 100));
        idleTxt.textContent = `Auto-unloads in ${fmtDuration(left)} (frees model RAM).`;
        idleFill.style.width = `${frac.toFixed(1)}%`;
      }
    } else if (state === "sleeping") {
      idleTxt.textContent = `Sleeping (${mem.last_unload_reason || "standby"}) — auto-wakes on next request.`;
      idleFill.style.width = "0%";
    } else {
      idleTxt.textContent = "No checkpoint loaded in RAM.";
      idleFill.style.width = "0%";
    }
  }

  // Highlight active idle timeout button
  document.querySelectorAll("#wm-idle-group .seg").forEach((btn) => {
    const val = parseInt(btn.dataset.idle, 10);
    btn.classList.toggle("active", val === (mem.idle_timeout_s ?? 600));
    btn.disabled = !canAdmin;
  });
}

function renderEvalAssetBanner(assets) {
  const banner = $("eval-assets-banner");
  const txt = $("eval-assets-notice-text");
  if (!banner || !txt || !assets) return;
  const has512 = !!assets.ev512?.present;
  const has2048 = !!assets.ev2048?.present;
  const missing = [];
  if (!has512) missing.push("eval512_balanced.pt");
  if (!has2048) missing.push("eval2048_balanced.pt");

  $("btn-eval-512").disabled = !has512;
  $("btn-eval-512").title = has512 ? "Evaluate on locked ev512 split" : "Upload eval512_balanced.pt in Weights & Assets Manager";
  $("btn-eval-2048").disabled = !has2048;
  $("btn-eval-2048").title = has2048 ? "Evaluate on locked EV2048 split" : "Upload eval2048_balanced.pt in Weights & Assets Manager";
  $("btn-run-norms").disabled = !has512;
  $("btn-run-rope").disabled = !has512;

  if (missing.length) {
    banner.classList.remove("hidden");
    txt.innerHTML = `Optional eval asset${missing.length > 1 ? "s" : ""} not installed: <code>${missing.map(esc).join("</code>, <code>")}</code>. Generation, Attention X-Ray, DLA &amp; Soul Probes all work without them.`;
  } else {
    banner.classList.add("hidden");
  }
}

function renderWeightsDrawer() {
  const st = APP.status;
  if (!st) return;
  const auth = st.auth || {};
  const canAdmin = !auth.required || auth.unlocked;
  const ckpts = st.checkpoints || [];
  const assets = st.assets || {};

  // Topbar count & lock icons
  $("weights-count-badge").textContent = String(ckpts.length);
  $("mobile-weights-count").textContent = String(ckpts.length);
  const lockIcon = $("weights-lock-icon");
  if (lockIcon) {
    if (auth.required) {
      lockIcon.classList.remove("hidden");
      lockIcon.textContent = auth.unlocked ? "🔓" : "🔒";
    } else {
      lockIcon.classList.add("hidden");
    }
  }

  // Empty-state onboarding banner
  $("empty-weights-banner")?.classList.toggle("hidden", ckpts.length > 0 || !!st.model?.loaded);

  // Hide custom path input in managed-only / locked mode
  const hideCustom = !!auth.managed_only || (!!auth.required && !auth.unlocked);
  $("ckpt-custom")?.classList.toggle("hidden", hideCustom);

  // Hide CUDA option when no GPU is present
  const devSel = $("device-select");
  if (devSel) {
    const cudaOpt = devSel.querySelector('option[value="cuda"]');
    if (cudaOpt) cudaOpt.hidden = !st.cuda_available;
    const autoOpt = devSel.querySelector('option[value="auto"]');
    if (autoOpt) {
      autoOpt.textContent = st.cuda_available
        ? "auto (cuda)"
        : `auto (${auth.default_dtype || "fp32"})`;
    }
  }

  // Auth bar
  const authSec = $("wm-auth-section");
  if (authSec) {
    authSec.classList.toggle("hidden", !auth.required);
    $("wm-auth-locked")?.classList.toggle("hidden", !auth.required || auth.unlocked);
    $("wm-auth-unlocked")?.classList.toggle("hidden", !auth.required || !auth.unlocked);
  }

  // Upload dropzone state & format hints
  const dz = $("wm-dropzone");
  if (dz) {
    dz.classList.toggle("disabled", !canAdmin);
    $("wm-max-upload-pill").textContent = `max ${auth.max_upload_mb || 2048} MB`;
    $("wm-format-hint").textContent = auth.allow_pickle ? ".safetensors · .pt · .pth" : ".safetensors · .pt (pickle off)";
    $("wm-file-input").accept = auth.allow_pickle ? ".safetensors,.pt,.pth" : ".safetensors,.pt";
  }

  // CLI helper command
  const cliEl = $("wm-cli-cmd");
  if (cliEl) {
    const origin = window.location.origin;
    const tokFlag = auth.required ? ` \\\n  --token "$PAPOTE_ADMIN_TOKEN"` : "";
    cliEl.textContent = `uv run python scripts/export_safetensors.py path/to/model.pt \\\n  --push ${origin}${tokFlag}`;
  }

  // Storage meta
  $("wm-ckpt-count").textContent = String(ckpts.length);
  const stor = st.storage || {};
  $("wm-storage-meta").textContent =
    stor.disk_free_gb != null
      ? `${stor.managed_weights_mb ?? 0} MB stored · ${stor.disk_free_gb} GB free`
      : `${stor.managed_weights_mb ?? 0} MB stored`;

  // Checkpoint cards
  const list = $("wm-ckpt-list");
  if (!ckpts.length) {
    list.innerHTML = `<div class="empty-hint">No checkpoints yet. Drop a <code>.safetensors</code> or <code>.pt</code> file above to get started.</div>`;
  } else {
    const activePath = st.model?.loaded ? st.model.ckpt_path : null;
    const standbyPath = !st.model?.loaded && st.model?.sleeping ? st.model.standby_ckpt_path : null;
    const defaultDev = st.cuda_available ? "auto" : "cpu-bf16";

    list.innerHTML = ckpts
      .map((c) => {
        const isActive = activePath === c.path;
        const isStandby = standbyPath === c.path;
        const fmtCls = c.format === "safetensors" ? "pill-good" : c.format === "pt" ? "pill-accent" : "pill-warn";
        const badges = [
          `<span class="pill ${fmtCls}">${esc((c.format || "pt").toUpperCase())}</span>`,
          c.is_bf16 ? `<span class="pill">bf16</span>` : "",
          c.has_bpe ? `<span class="pill pill-good">BPE ✓</span>` : "",
          isActive ? `<span class="pill pill-accent">ACTIVE</span>` : isStandby ? `<span class="pill" style="border-color:var(--violet);color:var(--violet)">STANDBY</span>` : "",
          !c.managed ? `<span class="pill pill-muted">local</span>` : "",
        ].filter(Boolean).join("");

        const metaBits = [
          c.model_spec || null,
          c.params_total_m ? `${c.params_total_m}M` : null,
          c.context_size ? `ctx ${c.context_size}` : null,
          `${c.size_mb} MB`,
          fmtDateShort(c.mtime),
        ].filter(Boolean).join(" · ");

        const isRenaming = APP.renamingName === c.name;
        const isConfirmDel = APP.pendingDeleteName === c.name;

        const nameRow = isRenaming
          ? `<div class="wm-rename-row">
               <input type="text" class="wm-rename-input" data-old="${esc(c.name)}" value="${esc(c.name)}" />
               <button class="btn btn-sm btn-primary btn-wm-rename-save" data-old="${esc(c.name)}" type="button">Save</button>
               <button class="btn btn-sm btn-ghost btn-wm-rename-cancel" type="button">Cancel</button>
             </div>`
          : `<div class="wm-item-top">
               <div class="wm-item-name">${esc(c.name)}</div>
               <div class="wm-item-badges">${badges}</div>
             </div>`;

        const leftActions = isActive
          ? `<button class="btn btn-sm btn-secondary" disabled type="button">Loaded ✓</button>
             ${canAdmin ? `<button class="btn btn-sm btn-ghost btn-wm-sleep-inline" type="button">Sleep</button>` : ""}`
          : `<button class="btn btn-sm btn-primary btn-wm-load" data-path="${esc(c.path)}" data-dev="${defaultDev}" type="button">${isStandby ? "Wake" : "Load"}${!st.cuda_available ? " (bf16)" : ""}</button>
             ${!st.cuda_available ? `<button class="btn btn-sm btn-ghost btn-wm-load" data-path="${esc(c.path)}" data-dev="cpu-fp32" type="button">fp32</button>` : ""}`;

        let rightActions = "";
        if (c.managed && canAdmin && !isRenaming) {
          if (isConfirmDel) {
            rightActions = `
              <button class="btn btn-sm btn-danger btn-wm-del-confirm" data-name="${esc(c.name)}" type="button">Confirm Delete</button>
              <button class="btn btn-sm btn-ghost btn-wm-del-cancel" type="button">Cancel</button>
            `;
          } else {
            rightActions = `
              <button class="btn btn-sm btn-ghost btn-wm-rename" data-name="${esc(c.name)}" type="button">Rename</button>
              <button class="btn btn-sm btn-danger btn-wm-del" data-name="${esc(c.name)}" type="button">Delete</button>
            `;
          }
        }

        return `
          <div class="wm-item${isActive ? " is-active" : isStandby ? " is-standby" : ""}">
            ${nameRow}
            <div class="wm-item-meta">${esc(metaBits)}</div>
            <div class="wm-item-actions">
              <div class="btn-row-inline">${leftActions}</div>
              <div class="btn-row-inline">${rightActions}</div>
            </div>
          </div>`;
      })
      .join("");

    // Bind checkpoint card actions
    list.querySelectorAll(".btn-wm-load").forEach((b) => {
      b.onclick = () => loadCheckpointPath(b.dataset.path, b.dataset.dev || "auto");
    });
    list.querySelectorAll(".btn-wm-sleep-inline").forEach((b) => {
      b.onclick = sleepModelNow;
    });
    list.querySelectorAll(".btn-wm-rename").forEach((b) => {
      b.onclick = () => {
        APP.renamingName = b.dataset.name;
        APP.pendingDeleteName = null;
        renderWeightsDrawer();
        const inp = list.querySelector(".wm-rename-input");
        if (inp) { inp.focus(); inp.select(); }
      };
    });
    list.querySelectorAll(".btn-wm-rename-cancel").forEach((b) => {
      b.onclick = () => { APP.renamingName = null; renderWeightsDrawer(); };
    });
    list.querySelectorAll(".btn-wm-rename-save").forEach((b) => {
      b.onclick = async () => {
        const inp = list.querySelector(".wm-rename-input");
        const newName = inp?.value.trim();
        if (!newName || newName === b.dataset.old) {
          APP.renamingName = null;
          renderWeightsDrawer();
          return;
        }
        try {
          await apiJson("/api/weights/rename", {
            method: "POST",
            body: JSON.stringify({ old_name: b.dataset.old, new_name: newName }),
          });
          APP.renamingName = null;
          toast(`Renamed to ${newName}`);
          await refreshStatus();
        } catch (e) {
          toast(`Rename failed: ${e.message}`, true);
        }
      };
    });
    list.querySelectorAll(".btn-wm-del").forEach((b) => {
      b.onclick = () => {
        APP.pendingDeleteName = b.dataset.name;
        APP.renamingName = null;
        renderWeightsDrawer();
        clearTimeout(APP._delConfirmTimer);
        APP._delConfirmTimer = setTimeout(() => {
          if (APP.pendingDeleteName === b.dataset.name) {
            APP.pendingDeleteName = null;
            renderWeightsDrawer();
          }
        }, 6000);
      };
    });
    list.querySelectorAll(".btn-wm-del-cancel").forEach((b) => {
      b.onclick = () => { APP.pendingDeleteName = null; renderWeightsDrawer(); };
    });
    list.querySelectorAll(".btn-wm-del-confirm").forEach((b) => {
      b.onclick = () => deleteCheckpoint(b.dataset.name);
    });
  }

  // Optional benchmark & tokenizer assets
  const assetOrder = ["bpe", "lexicon", "ev512", "ev2048"];
  $("wm-assets-list").innerHTML = assetOrder
    .map((k) => {
      const a = assets[k];
      if (!a) return "";
      const statusBadge = a.present
        ? `<span class="pill pill-good">${a.size_mb} MB</span>`
        : `<span class="pill pill-muted">Optional</span>`;
      const actions = canAdmin
        ? `<button class="btn btn-sm btn-secondary btn-wm-asset-up" data-key="${esc(k)}" type="button">${a.present ? "Replace" : "Upload"}</button>` +
          (a.present && a.managed
            ? `<button class="btn btn-sm btn-ghost btn-wm-asset-del" data-key="${esc(k)}" type="button" title="Remove managed asset">✕</button>`
            : "")
        : "";
      return `
        <div class="wm-asset-row">
          <div class="wm-asset-info">
            <div class="wm-asset-title">
              <span class="wm-asset-dot${a.present ? " present" : ""}"></span>
              <span>${esc(a.label)}</span>
              ${statusBadge}
            </div>
            <div class="wm-asset-sub"><code>${esc(a.filename)}</code> · ${esc(a.purpose)}</div>
          </div>
          <div class="wm-asset-actions">${actions}</div>
        </div>`;
    })
    .join("");

  $("wm-assets-list").querySelectorAll(".btn-wm-asset-up").forEach((b) => {
    b.onclick = () => {
      APP.pendingAssetKey = b.dataset.key;
      const inp = $("wm-asset-file-input");
      inp.value = "";
      inp.accept = b.dataset.key === "ev512" || b.dataset.key === "ev2048" ? ".pt" : ".json";
      inp.click();
    };
  });
  $("wm-assets-list").querySelectorAll(".btn-wm-asset-del").forEach((b) => {
    b.onclick = () => deleteAsset(b.dataset.key);
  });

  renderRuntimeIndicators();
  renderEvalAssetBanner(assets);
}

function openWeightsDrawer(opts = {}) {
  closeTokenSheet();
  setTopbarDrawer(false);
  $("weights-backdrop")?.classList.add("open");
  $("weights-drawer")?.classList.add("open");
  $("weights-drawer")?.setAttribute("aria-hidden", "false");
  refreshStatus(true).then(() => {
    if (opts.scrollToAssets) {
      $("wm-assets-section")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }).catch(() => {});
}

function closeWeightsDrawer() {
  $("weights-backdrop")?.classList.remove("open");
  $("weights-drawer")?.classList.remove("open");
  $("weights-drawer")?.setAttribute("aria-hidden", "true");
  APP.pendingDeleteName = null;
  APP.renamingName = null;
}

async function sleepModelNow() {
  try {
    const res = await apiJson("/api/unload", { method: "POST" });
    if (res.unloaded) {
      toast(`Model sleeping · freed ${res.freed_mb} MB (RSS ${res.rss_before_mb} → ${res.rss_after_mb} MB)`);
    } else if (res.busy) {
      toast("Model is currently busy running inference.", true);
    } else {
      toast("Model is already unloaded.");
    }
    await refreshStatus(true);
  } catch (e) {
    toast(`Unload failed: ${e.message}`, true);
  }
}

async function setIdleTimeout(seconds) {
  try {
    const res = await apiJson("/api/settings/idle", {
      method: "POST",
      body: JSON.stringify({ idle_timeout_s: seconds }),
    });
    toast(res.idle_timeout_s > 0 ? `Auto-sleep set to ${fmtDuration(res.idle_timeout_s)}` : "Auto-sleep disabled");
    await refreshStatus(true);
  } catch (e) {
    toast(`Failed to update idle timer: ${e.message}`, true);
  }
}

async function deleteCheckpoint(name) {
  try {
    await apiJson(`/api/weights/${encodeURIComponent(name)}`, { method: "DELETE" });
    APP.pendingDeleteName = null;
    toast(`Deleted ${name}`);
    await refreshStatus();
  } catch (e) {
    toast(`Delete failed: ${e.message}`, true);
  }
}

async function deleteAsset(key) {
  try {
    const res = await apiJson(`/api/assets/${encodeURIComponent(key)}`, { method: "DELETE" });
    toast(`Removed ${res.deleted}`);
    await refreshStatus();
  } catch (e) {
    toast(`Remove failed: ${e.message}`, true);
  }
}

function uploadWeightFile(file) {
  return new Promise((resolve, reject) => {
    if (APP.uploadXhr) return reject(new Error("Another upload is already in progress."));
    const autoload = $("chk-wm-autoload")?.checked ? "1" : "0";
    const url = `/api/weights/upload?filename=${encodeURIComponent(file.name)}&overwrite=1&autoload=${autoload}`;

    const card = $("wm-upload-progress");
    const fill = $("wm-prog-fill");
    const stats = $("wm-prog-stats");
    $("wm-prog-name").textContent = file.name;
    fill.style.width = "0%";
    stats.textContent = `Starting upload (${(file.size / (1024 ** 2)).toFixed(1)} MB)...`;
    card.classList.remove("hidden");

    const xhr = new XMLHttpRequest();
    APP.uploadXhr = xhr;
    const t0 = performance.now();

    xhr.open("POST", url, true);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");

    xhr.upload.onprogress = (ev) => {
      if (!ev.lengthComputable) return;
      const pct = Math.min(100, (ev.loaded / ev.total) * 100);
      fill.style.width = `${pct.toFixed(1)}%`;
      const dt = Math.max(0.1, (performance.now() - t0) / 1000);
      const mbDone = ev.loaded / (1024 ** 2);
      const mbTot = ev.total / (1024 ** 2);
      const speed = mbDone / dt;
      if (pct >= 99.9) {
        stats.textContent = `${mbTot.toFixed(1)} MB uploaded · validating tensors & architecture...`;
      } else {
        const eta = speed > 0.05 ? Math.max(1, Math.round((mbTot - mbDone) / speed)) : 0;
        stats.textContent = `${mbDone.toFixed(1)} / ${mbTot.toFixed(1)} MB (${pct.toFixed(0)}%) · ${speed.toFixed(1)} MB/s${eta ? ` · ~${eta}s left` : ""}`;
      }
    };

    xhr.onload = () => {
      APP.uploadXhr = null;
      card.classList.add("hidden");
      let data = {};
      try { data = JSON.parse(xhr.responseText || "{}"); } catch {}
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data);
      } else {
        reject(new Error(data.error || `Upload failed (HTTP ${xhr.status})`));
      }
    };
    xhr.onerror = () => {
      APP.uploadXhr = null;
      card.classList.add("hidden");
      reject(new Error("Network error during upload."));
    };
    xhr.onabort = () => {
      APP.uploadXhr = null;
      card.classList.add("hidden");
      reject(new Error("Upload cancelled."));
    };

    xhr.send(file);
  });
}

async function handleWeightFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  const auth = APP.status?.auth || {};
  if (auth.required && !auth.unlocked) {
    toast("Unlock admin access above before uploading checkpoints.", true);
    $("wm-auth-input")?.focus();
    return;
  }
  for (const file of files) {
    try {
      const res = await uploadWeightFile(file);
      const spec = res.validation?.model_spec ? ` (${res.validation.model_spec})` : "";
      toast(`Uploaded ${res.name}${spec} · ${res.size_mb} MB`);
      await refreshStatus();
    } catch (e) {
      toast(e.message, true);
      break;
    }
  }
}

async function uploadAssetFile(key, file) {
  const url = `/api/assets/upload?key=${encodeURIComponent(key)}`;
  toast(`Uploading ${file.name} (${(file.size / (1024 ** 2)).toFixed(2)} MB)...`);
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    toast(`Installed ${data.filename} (${data.size_mb} MB)`);
    await refreshStatus();
  } catch (e) {
    toast(`Asset upload failed: ${e.message}`, true);
  }
}

function renderSavedList(files) {
  $("saved-count").textContent = String(files.length);
  $("saved-list").innerHTML = files
    .map((f) => `<li><a href="generated/${encodeURIComponent(f)}" target="_blank">${esc(f)}</a></li>`)
    .join("");
}

async function refreshStatus(silent = false) {
  try {
    const st = await apiJson("/api/status");
    APP.status = st;
    APP.runtimeSyncedAt = Date.now();
    renderModelPills(st.model, st.memory);
    syncPlayCapabilities(st.model);
    renderSavedList(st.saved_files || []);

    const sel = $("ckpt-select");
    const cur = st.model?.ckpt_path || st.model?.standby_ckpt_path || "";
    sel.innerHTML = "";
    if (!st.checkpoints.length) {
      sel.innerHTML = `<option value="">(no checkpoints — click Weights to upload)</option>`;
    } else {
      for (const c of st.checkpoints) {
        const opt = document.createElement("option");
        opt.value = c.path;
        const spec = c.model_spec ? `${c.model_spec} · ` : "";
        const fmt = c.format === "safetensors" ? "safetensors" : c.is_bf16 ? "bf16" : c.format;
        opt.textContent = `${c.name} (${spec}${c.size_mb} MB · ${fmt})`;
        if (c.path === cur) opt.selected = true;
        sel.appendChild(opt);
      }
    }
    renderWeightsDrawer();
    renderReferenceLeaderboard(st.references || [], APP.liveEval);
  } catch (e) {
    if (!silent) throw e;
  }
}

async function loadCheckpointPath(path, device = "auto") {
  if (!path) return toast("Select or upload a checkpoint first.", true);
  const btn = $("btn-load-ckpt");
  if (btn) btn.disabled = true;
  setRuntimeStateClass($("brand-dot"), "waking");
  setRuntimeStateClass($("runtime-pill"), "waking");
  toast(`Loading ${path.split("/").pop()}...`);
  try {
    const res = await apiJson("/api/load", {
      method: "POST",
      body: JSON.stringify({ path, device }),
    });
    APP.gatesLoaded = false;
    APP.traceData = null;
    APP.pairsData = null;
    APP.charData = null;
    APP.dialogueResults = null;
    APP.liveEval = null;
    APP.playModeUserSet = false;
    APP.playThinkUserSet = false;
    APP.playLastCtx = null;
    $("char-verdict-banner")?.classList.add("hidden");
    $("char-kpis")?.classList.add("hidden");
    $("dialogue-summary")?.classList.add("hidden");
    renderCharStages(null);
    renderCharAxes(null);
    renderCharTable();
    renderDialogueCards();
    renderModelPills(res.model, res.memory);
    syncPlayCapabilities(res.model);
    toast(`Loaded ${res.model.ckpt_name} (${res.model.dtype}) on ${res.model.device}`);
    setTopbarDrawer(false);
    await refreshStatus();
    if (document.querySelector(".tab.active")?.dataset.tab === "anatomy") {
      loadGatesAnatomy();
    }
  } catch (e) {
    toast(`Load failed: ${e.message}`, true);
    await refreshStatus(true);
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function loadCheckpointUI() {
  const customEl = $("ckpt-custom");
  const custom = customEl && !customEl.classList.contains("hidden") ? customEl.value.trim() : "";
  const path = custom || $("ckpt-select").value;
  const device = $("device-select").value;
  await loadCheckpointPath(path, device);
}

// =========================================================================
// TAB 1: REGULAR CHAT & RAW COMPLETION INTERFACE
// =========================================================================

const PLAY_SAMPLER_PRESETS = {
  balanced: { temp: 0.75, topp: 0.90, topk: 0, rep: 1.00 },
  creative: { temp: 0.95, topp: 0.95, topk: 0, rep: 1.00 },
  focused:  { temp: 0.45, topp: 0.85, topk: 0, rep: 1.00 },
  greedy:   { temp: 0.00, topp: 1.00, topk: 0, rep: 1.00 },
};

function openPlaySettingsDrawer() {
  closeWeightsDrawer();
  closeTokenSheet();
  setTopbarDrawer(false);
  $("play-settings-backdrop")?.classList.add("open");
  $("play-settings-drawer")?.classList.add("open");
  $("play-settings-drawer")?.setAttribute("aria-hidden", "false");
}

function closePlaySettingsDrawer() {
  $("play-settings-backdrop")?.classList.remove("open");
  $("play-settings-drawer")?.classList.remove("open");
  $("play-settings-drawer")?.setAttribute("aria-hidden", "true");
}

function updatePlaySamplerSummary() {
  const el = $("play-summary-pills");
  if (!el) return;
  const t = parseFloat($("pl-temp").value).toFixed(2);
  el.textContent = `T=${t}`;
}

function applyPlaySamplerPreset(name) {
  const pr = PLAY_SAMPLER_PRESETS[name];
  if (!pr) return;
  $("pl-temp").value = String(pr.temp);
  $("pl-val-temp").textContent = pr.temp.toFixed(2);
  $("pl-topp").value = String(pr.topp);
  $("pl-val-topp").textContent = pr.topp.toFixed(2);
  $("pl-topk").value = String(pr.topk);
  $("pl-val-topk").textContent = String(pr.topk);
  $("pl-rep").value = String(pr.rep);
  $("pl-val-rep").textContent = pr.rep.toFixed(2);
  document.querySelectorAll("#play-sampler-presets .chip").forEach((c) => {
    c.classList.toggle("active", c.dataset.spreset === name);
  });
  updatePlaySamplerSummary();
}

function updatePlayCtxPill(used = null, maxCtx = null) {
  const pill = $("play-ctx-pill");
  if (!pill) return;
  const ctx = maxCtx || APP.playLastCtx?.max || APP.status?.model?.context_size || null;
  if (used != null && ctx) {
    APP.playLastCtx = { used, max: ctx };
    pill.textContent = `${used} / ${ctx} ctx`;
    const frac = used / Math.max(1, ctx);
    pill.className = "chat-ctx-tag" + (frac >= 0.92 ? " is-bad" : frac >= 0.78 ? " is-warn" : "");
  } else if (ctx) {
    pill.textContent = `${ctx} ctx`;
    pill.className = "chat-ctx-tag";
  } else {
    pill.textContent = "";
    pill.className = "chat-ctx-tag";
  }
}

function updatePlayCapHint() {
  const el = $("play-cap-hint");
  if (!el) return;
  const m = APP.status?.model;
  if (!m || !m.loaded) {
    el.classList.add("hidden");
    return;
  }
  el.classList.remove("hidden");
  if (APP.playMode === "chat" && !m.supports_chat) {
    el.className = "chat-cap-tag is-warn";
    el.textContent = "Base LM · switch to Raw for prose";
  } else if (APP.playThinking && !m.supports_think) {
    el.className = "chat-cap-tag is-warn";
    el.textContent = "Not Think-tuned";
  } else if (m.supports_think) {
    el.className = "chat-cap-tag is-violet";
    el.textContent = `${m.model_spec} · ✦ Think`;
  } else if (m.supports_chat) {
    el.className = "chat-cap-tag is-good";
    el.textContent = `${m.model_spec} · ChatML`;
  } else {
    el.className = "chat-cap-tag";
    el.textContent = m.model_spec || "";
  }
}

function setPlayMode(mode, fromUser = true) {
  const m = mode === "raw" ? "raw" : "chat";
  if (fromUser) APP.playModeUserSet = true;
  APP.playMode = m;
  document.querySelectorAll("#play-mode-group .mode-pill, #play-mode-group-raw .mode-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.pmode === m);
  });
  $("play-raw-view")?.classList.toggle("active", m === "raw");
  $("play-chat-view")?.classList.toggle("active", m === "chat");
  $("pl-raw-opts")?.classList.toggle("hidden", m !== "raw");
  $("pl-chat-opts")?.classList.toggle("hidden", m !== "chat");
  $("pl-keep-thoughts-row")?.classList.toggle("hidden", m !== "chat");
  $("btn-chat-new")?.classList.toggle("hidden", m !== "chat");
  updatePlayCapHint();
  refreshWirePreview();
  if (m === "chat") renderChatThread();
}

function setPlayThinking(enabled, fromUser = true) {
  const on = !!enabled;
  if (fromUser) APP.playThinkUserSet = true;
  APP.playThinking = on;
  for (const id of ["btn-play-think", "btn-play-think-raw"]) {
    const btn = $(id);
    if (btn) {
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    }
  }
  $("pl-think-opts")?.classList.toggle("is-active", on);
  updatePlaySamplerSummary();
  updatePlayCapHint();
  refreshWirePreview();
  if (APP.playMode === "chat" && !APP.chatMessages.length) renderChatThread();
}

function syncPlayCapabilities(m) {
  if (m && m.loaded) {
    if (!APP.playThinkUserSet) {
      setPlayThinking(!!m.supports_think, false);
    }
    updatePlayCtxPill(APP.playLastCtx?.used ?? null, m.context_size);
  }
  updatePlayCapHint();
  if (APP.playMode === "chat" && !APP.chatMessages.length) renderChatThread();
}

function buildChatWireMessages(upToIndex = null) {
  const msgs = [];
  const sys = ($("play-sys-input")?.value || "").trim();
  if (sys) msgs.push({ role: "system", content: sys });
  const keepTh = !!$("pl-keep-thoughts")?.checked;
  const end = upToIndex == null ? APP.chatMessages.length : Math.min(APP.chatMessages.length, upToIndex + 1);
  for (let i = 0; i < end; i++) {
    const m = APP.chatMessages[i];
    if (m.role === "assistant") {
      if (keepTh && m.thought && m.thought.trim()) {
        msgs.push({ role: "thought", content: m.thought.trim() });
      }
      msgs.push({ role: "assistant", content: m.content || "" });
    } else {
      msgs.push({ role: m.role, content: m.content || "" });
    }
  }
  return msgs;
}

function formatChatWireText(upToIndex = null, addGenPrompt = false) {
  const msgs = buildChatWireMessages(upToIndex);
  const role = ($("pl-asst-role")?.value || "assistant").trim() || "assistant";
  let out = msgs.map((m) => `<|STX|>${m.role}\n${m.content}<|ETX|>\n`).join("");
  if (addGenPrompt) {
    out += `<|STX|>${APP.playThinking ? "thought" : role}\n`;
  }
  return out;
}

function buildCurrentWirePrompt() {
  if (APP.playMode === "chat") {
    if (APP.chatMessages.length) {
      const last = APP.chatMessages[APP.chatMessages.length - 1];
      return formatChatWireText(null, last.role === "user");
    }
    return formatChatWireText(null, false);
  }
  const editorVal = $("play-raw-editor")?.value || "";
  if (APP.rawLastWire && APP.rawLastThought && editorVal.length > 0) {
    return APP.rawLastWire;
  }
  const soh = $("pl-soh")?.checked ? "<|SOH|>" : "";
  return soh + editorVal;
}

function refreshWirePreview() {
  const box = $("play-wire-box");
  if (!box || box.classList.contains("hidden")) return;
  $("play-wire-pre").textContent = buildCurrentWirePrompt() || "(empty)";
}

function parseStopSequences(raw) {
  if (!raw || !raw.trim()) return [];
  return raw
    .split(",")
    .map((s) => s.replace(/\\n/g, "\n").replace(/\\t/g, "\t"))
    .filter((s) => s.length > 0);
}

function collectPlayPayloadBase() {
  const seedRaw = ($("pl-seed")?.value || "").trim();
  return {
    thinking: APP.playThinking,
    temperature: parseFloat($("pl-temp").value),
    top_p: parseFloat($("pl-topp").value),
    top_k: parseInt($("pl-topk").value, 10),
    repeat_penalty: parseFloat($("pl-rep").value),
    repeat_window: parseInt($("pl-repwin").value, 10),
    max_new_tokens: parseInt($("pl-maxtok").value, 10),
    max_thought_tokens: parseInt($("pl-maxthink").value, 10),
    seed: seedRaw ? parseInt(seedRaw, 10) : null,
    save: !!$("pl-save")?.checked,
  };
}

function setPlayBusy(busy) {
  APP.playGenerating = busy;
  $("btn-raw-complete").disabled = busy;
  $("btn-raw-complete").classList.toggle("hidden", busy);
  $("btn-raw-stop").classList.toggle("hidden", !busy);
  $("btn-raw-regen").disabled = busy || APP.rawLastPrefix === null;
  $("btn-raw-undo").disabled = busy || APP.rawLastPrefix === null;
  $("play-raw-editor")?.classList.toggle("is-streaming", busy && APP.playMode === "raw");

  $("btn-chat-send").disabled = busy;
  $("btn-chat-send").classList.toggle("hidden", busy);
  $("btn-chat-stop").classList.toggle("hidden", !busy);
  const hasUser = APP.chatMessages.some((m) => m.role === "user");
  $("btn-chat-regen")?.classList.toggle("hidden", !hasUser || busy);
}

async function stopPlayComplete() {
  if (APP.playAbortCtrl) APP.playAbortCtrl.abort();
  await fetch("/api/generate/stop", { method: "POST" }).catch(() => {});
  toast("Stopped generation.");
}

async function consumeCompleteSSE(payload, handlers) {
  APP.playAbortCtrl = new AbortController();
  maybeNotifyWake();
  const resp = await fetch("/api/complete/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: APP.playAbortCtrl.signal,
  });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
    throw new Error(err.error || `HTTP ${resp.status}`);
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "";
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
      if (handlers[ev.type]) handlers[ev.type](ev);
    }
  }
}

async function runRawComplete({ useLastPrefix = false } = {}) {
  if (APP.playGenerating) return;
  const editor = $("play-raw-editor");
  if (useLastPrefix && APP.rawLastPrefix !== null) {
    editor.value = APP.rawLastPrefix;
  }
  const prompt = editor.value;
  const prependSoh = !!$("pl-soh").checked;
  if (!prompt.length && !prependSoh) {
    return toast("Enter a prompt or enable Prepend <|SOH|>.", true);
  }

  APP.rawLastPrefix = prompt;
  APP.rawLastThought = "";
  APP.rawLastWire = "";
  setPlayBusy(true);

  const thWrap = $("play-raw-thought-wrap");
  const thDetails = $("play-raw-thought-details");
  const thLbl = $("play-raw-thought-lbl");
  const thMeta = $("play-raw-thought-meta");
  const thBody = $("play-raw-thought-body");
  if (APP.playThinking) {
    thWrap.classList.remove("hidden");
    thDetails.open = true;
    thDetails.classList.add("streaming-thought");
    thLbl.textContent = "Thinking…";
    thMeta.textContent = "";
    thBody.textContent = "";
    thBody.classList.add("is-streaming");
  } else {
    thWrap.classList.add("hidden");
    thDetails.classList.remove("streaming-thought");
    thBody.classList.remove("is-streaming");
  }

  const metaEl = $("play-raw-meta");
  metaEl.textContent = APP.playThinking ? "Thinking…" : "Completing…";

  const payload = {
    mode: "raw",
    prompt,
    ...collectPlayPayloadBase(),
    cfg: parseFloat($("pl-cfg").value),
    prepend_soh: prependSoh,
    stop_sequences: parseStopSequences($("pl-stops").value),
  };

  const t0 = performance.now();
  let thStart = t0;
  let txtCount = 0;
  let thCount = 0;

  try {
    await consumeCompleteSSE(payload, {
      start: (ev) => {
        updatePlayCtxPill(ev.prompt_tokens, ev.context_size);
        APP.rawLastWire = ev.wire_prompt || "";
        refreshWirePreview();
      },
      phase: (ev) => {
        if (ev.phase === "thought") {
          thStart = performance.now();
          thWrap.classList.remove("hidden");
          thDetails.open = true;
          thDetails.classList.add("streaming-thought");
          thLbl.textContent = "Thinking…";
          thBody.classList.add("is-streaming");
        } else if (ev.phase === "text") {
          metaEl.textContent = "Completing…";
        }
      },
      delta: (ev) => {
        const dt = Math.max(0.05, (performance.now() - t0) / 1000);
        if (ev.phase === "thought") {
          if (ev.text) {
            APP.rawLastThought += ev.text;
            thBody.textContent = APP.rawLastThought;
          }
          thCount = ev.n_tokens ?? thCount;
          thMeta.textContent = `${thCount} tok`;
        } else {
          if (ev.text) {
            editor.value += ev.text;
            editor.scrollTop = editor.scrollHeight;
          }
          txtCount = ev.n_tokens ?? txtCount;
          metaEl.textContent = `${txtCount} tok · ${((txtCount + thCount) / dt).toFixed(1)} tok/s`;
        }
      },
      phase_done: (ev) => {
        if (ev.phase === "thought") {
          const thSec = ((performance.now() - thStart) / 1000).toFixed(1);
          thDetails.classList.remove("streaming-thought");
          thBody.classList.remove("is-streaming");
          APP.rawLastThought = ev.text || APP.rawLastThought;
          thBody.textContent = APP.rawLastThought || "(empty thought)";
          thLbl.textContent = `Thought for ${thSec}s`;
          thMeta.textContent = `${ev.n_tokens ?? thCount} tok`;
          if ($("pl-autocollapse-thought")?.checked) {
            thDetails.open = false;
          }
        }
      },
      done: (ev) => {
        const dt = Math.max(0.05, (performance.now() - t0) / 1000);
        const st = ev.stats || {};
        const nTok = st.n_tokens ?? txtCount;
        const nTh = st.n_thought_tokens ?? thCount;
        const tps = ((nTok + nTh) / dt).toFixed(1);
        const parts = [`+${nTok} tok`];
        if (nTh > 0) parts.push(`✦${nTh} thought`);
        parts.push(`${tps} tok/s`);
        if (st.mean_bpb) parts.push(`BPB ${st.mean_bpb.toFixed(3)}`);
        metaEl.textContent = parts.join(" · ");
        if (ev.full_text != null) editor.value = ev.full_text;
        APP.rawLastWire = ev.wire_prompt || APP.rawLastWire;
        if (st.total_tokens != null) updatePlayCtxPill(st.total_tokens, st.context_size);
        refreshWirePreview();
        if (ev.saved_file) {
          toast(`Saved generated/${ev.saved_file}`);
          refreshStatus(true);
        }
      },
    });
  } catch (e) {
    if (e.name !== "AbortError") toast(`Completion error: ${e.message}`, true);
  } finally {
    thDetails.classList.remove("streaming-thought");
    thBody.classList.remove("is-streaming");
    setPlayBusy(false);
    refreshStatus(true);
  }
}

function updateSysIndicator() {
  const hasSys = !!($("play-sys-input")?.value || "").trim();
  $("sys-active-dot")?.classList.toggle("hidden", !hasSys);
  $("btn-toggle-sys")?.classList.toggle("active", hasSys || !$("play-sys-panel")?.classList.contains("hidden"));
  refreshWirePreview();
}

function renderChatThread() {
  const thread = $("play-chat-thread");
  const scroller = $("play-chat-scroll");
  if (!thread) return;
  const nearBottom = scroller ? scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 80 : true;

  if (!APP.chatMessages.length) {
    const starters = APP.catalog?.chat_starters || [];
    const chips = starters
      .map(
        (s, i) => `
        <button class="starter-btn" data-si="${i}" type="button">
          <strong>${esc(s.label)}</strong>
          <span>${esc(s.prompt)}</span>
        </button>`
      )
      .join("");
    const m = APP.status?.model;
    const subLine = m?.loaded
      ? `${esc(m.ckpt_name)} · ${m.params_total_m}M`
      : "Load or upload a checkpoint to start chatting.";
    thread.innerHTML = `
      <div class="chat-empty">
        <div class="chat-empty-mark" aria-hidden="true">${APP.playThinking ? "✦" : "●"}</div>
        <div class="chat-empty-title">Papote</div>
        <div class="chat-empty-sub">${subLine}</div>
        <div class="chat-starters">${chips}</div>
      </div>`;
    thread.querySelectorAll(".starter-btn").forEach((b) => {
      b.onclick = () => {
        const s = starters[parseInt(b.dataset.si, 10)];
        if (!s) return;
        const sysEl = $("play-sys-input");
        if (s.system && sysEl && !sysEl.value.trim()) {
          sysEl.value = s.system;
          updateSysIndicator();
        }
        sendChatMessage(s.prompt);
      };
    });
    $("btn-chat-regen")?.classList.add("hidden");
    return;
  }

  const roleRaw = ($("pl-asst-role")?.value || "assistant").trim() || "assistant";
  const asstDisplay = roleRaw === "assistant" ? "Papote" : roleRaw;

  thread.innerHTML = APP.chatMessages
    .map((msg, idx) => {
      const isUser = msg.role === "user";
      const isEditing = APP.chatEditingIdx === idx;

      if (isEditing) {
        const thEdit = !isUser
          ? `<label class="field"><span>Thought</span><textarea class="chat-edit-thought" rows="2">${esc(msg.thought || "")}</textarea></label>`
          : "";
        return `
          <div class="chat-turn ${isUser ? "role-user" : "role-assistant"}" data-midx="${idx}">
            <div class="chat-edit-card">
              ${thEdit}
              <textarea class="chat-edit-content" rows="3">${esc(msg.content || "")}</textarea>
              <div class="btn-row-inline">
                <button class="btn btn-sm btn-primary btn-chat-edit-save" data-midx="${idx}" type="button">Save</button>
                ${isUser ? `<button class="btn btn-sm btn-secondary btn-chat-edit-resend" data-midx="${idx}" type="button">Save &amp; Send</button>` : ""}
                <button class="btn btn-sm btn-ghost btn-chat-edit-cancel" type="button">Cancel</button>
              </div>
            </div>
          </div>`;
      }

      if (isUser) {
        return `
          <div class="chat-turn role-user" data-midx="${idx}">
            <div class="user-bubble">${esc(msg.content || "")}</div>
            <div class="turn-actions">
              <button class="turn-act-btn btn-msg-edit" data-midx="${idx}" type="button">Edit</button>
              <button class="turn-act-btn btn-msg-copy" data-midx="${idx}" type="button">Copy</button>
              <button class="turn-act-btn danger btn-msg-del" data-midx="${idx}" type="button">Delete</button>
            </div>
          </div>`;
      }

      // Assistant turn — clean ChatGPT / Claude prose + quiet collapsible thought
      let thoughtHtml = "";
      const showThought = !!(msg.thought || msg.streamingPhase === "thought");
      if (showThought) {
        const isStreamingTh = msg.streaming && msg.streamingPhase === "thought";
        const isOpen = msg.thoughtOpen !== undefined ? msg.thoughtOpen : isStreamingTh;
        const lbl = isStreamingTh
          ? "Thinking…"
          : msg.thoughtDurationS != null
            ? `Thought for ${msg.thoughtDurationS}s`
            : "Thought";
        const metaTxt = msg.thoughtTokens ? `${msg.thoughtTokens} tok` : "";
        thoughtHtml = `
          <div class="asst-thought-slot">
            <details class="thought-disclosure${isStreamingTh ? " streaming-thought" : ""}" data-th-idx="${idx}" ${isOpen ? "open" : ""}>
              <summary class="thought-disclosure-sum">
                <span class="think-spark" aria-hidden="true">✦</span>
                <span class="th-lbl">${esc(lbl)}</span>
                <span class="thought-meta-muted th-meta">${esc(metaTxt)}</span>
                <span class="thought-chev" aria-hidden="true">▾</span>
              </summary>
              <div class="thought-disclosure-body${isStreamingTh ? " is-streaming" : ""}">${esc(msg.thought || "")}</div>
            </details>
          </div>`;
      }

      const isStreamingTxt = msg.streaming && msg.streamingPhase === "text";
      const metaBits = [];
      if (msg.stats) {
        if (msg.stats.n_tokens != null) metaBits.push(`${msg.stats.n_tokens} tok`);
        if (msg.stats.tps) metaBits.push(`${msg.stats.tps} tok/s`);
      }

      const actionsHtml = !msg.streaming
        ? `
          <div class="turn-actions">
            <button class="turn-act-btn btn-msg-copy" data-midx="${idx}" type="button">Copy</button>
            <button class="turn-act-btn btn-msg-regen" data-midx="${idx}" type="button">Regenerate</button>
            <button class="turn-act-btn btn-msg-edit" data-midx="${idx}" type="button">Edit</button>
            <button class="turn-act-btn btn-msg-trace" data-midx="${idx}" type="button" title="Trace ChatML prompt up to this reply in Attention X-Ray">Trace</button>
            <button class="turn-act-btn danger btn-msg-del" data-midx="${idx}" type="button">Delete</button>
          </div>`
        : "";

      return `
        <div class="chat-turn role-assistant" data-midx="${idx}">
          <div class="asst-turn-inner">
            <div class="asst-header">
              <span class="asst-avatar" aria-hidden="true">${esc(asstDisplay[0].toUpperCase())}</span>
              <span class="asst-name">${esc(asstDisplay)}</span>
              ${metaBits.length ? `<span class="asst-meta">${esc(metaBits.join(" · "))}</span>` : ""}
            </div>
            ${thoughtHtml}
            <div class="asst-content${isStreamingTxt ? " is-streaming" : ""}">${esc(msg.content || "")}</div>
            ${actionsHtml}
          </div>
        </div>`;
    })
    .join("");

  // Bind collapse state & per-turn actions
  thread.querySelectorAll("details[data-th-idx]").forEach((det) => {
    det.addEventListener("toggle", () => {
      const i = parseInt(det.dataset.thIdx, 10);
      if (APP.chatMessages[i]) APP.chatMessages[i].thoughtOpen = det.open;
    });
  });
  thread.querySelectorAll(".btn-msg-regen").forEach((b) => {
    b.onclick = () => regenerateChatAt(parseInt(b.dataset.midx, 10));
  });
  thread.querySelectorAll(".btn-msg-edit").forEach((b) => {
    b.onclick = () => {
      APP.chatEditingIdx = parseInt(b.dataset.midx, 10);
      renderChatThread();
    };
  });
  thread.querySelectorAll(".btn-chat-edit-cancel").forEach((b) => {
    b.onclick = () => {
      APP.chatEditingIdx = null;
      renderChatThread();
    };
  });
  thread.querySelectorAll(".btn-chat-edit-save").forEach((b) => {
    b.onclick = () => {
      const i = parseInt(b.dataset.midx, 10);
      const card = thread.querySelector(`.chat-turn[data-midx="${i}"]`);
      const txt = card?.querySelector(".chat-edit-content")?.value ?? "";
      const thInp = card?.querySelector(".chat-edit-thought");
      if (APP.chatMessages[i]) {
        APP.chatMessages[i].content = txt;
        if (thInp) APP.chatMessages[i].thought = thInp.value;
      }
      APP.chatEditingIdx = null;
      renderChatThread();
      refreshWirePreview();
    };
  });
  thread.querySelectorAll(".btn-chat-edit-resend").forEach((b) => {
    b.onclick = () => {
      const i = parseInt(b.dataset.midx, 10);
      const card = thread.querySelector(`.chat-turn[data-midx="${i}"]`);
      const txt = (card?.querySelector(".chat-edit-content")?.value ?? "").trim();
      if (!txt) return toast("Message cannot be empty.", true);
      APP.chatMessages[i].content = txt;
      APP.chatMessages = APP.chatMessages.slice(0, i + 1);
      APP.chatEditingIdx = null;
      renderChatThread();
      runChatTurn();
    };
  });
  thread.querySelectorAll(".btn-msg-copy").forEach((b) => {
    b.onclick = async () => {
      const i = parseInt(b.dataset.midx, 10);
      const m = APP.chatMessages[i];
      if (!m) return;
      try {
        await navigator.clipboard.writeText(m.content || "");
        toast("Copied message.");
      } catch {
        toast("Copy failed.", true);
      }
    };
  });
  thread.querySelectorAll(".btn-msg-trace").forEach((b) => {
    b.onclick = () => {
      const i = parseInt(b.dataset.midx, 10);
      const wire = formatChatWireText(i, false);
      $("attn-prompt").value = wire;
      $("attn-soh").checked = false;
      switchTab("attn");
      runTrace();
    };
  });
  thread.querySelectorAll(".btn-msg-del").forEach((b) => {
    b.onclick = () => {
      const i = parseInt(b.dataset.midx, 10);
      APP.chatMessages.splice(i, 1);
      APP.chatEditingIdx = null;
      renderChatThread();
      refreshWirePreview();
      setPlayBusy(false);
    };
  });

  if (scroller && nearBottom) {
    scroller.scrollTop = scroller.scrollHeight;
  }
  const hasUser = APP.chatMessages.some((m) => m.role === "user");
  $("btn-chat-regen")?.classList.toggle("hidden", !hasUser || APP.playGenerating);
}

function sendChatMessage(overrideText = null) {
  if (APP.playGenerating) return;
  const inp = $("play-chat-input");
  const text = (overrideText != null ? overrideText : inp.value).trim();
  if (!text) return;
  if (overrideText == null) {
    inp.value = "";
    inp.style.height = "auto";
  }
  $("play-sys-panel")?.classList.add("hidden");
  updateSysIndicator();
  APP.chatEditingIdx = null;
  APP.chatMessages.push({ role: "user", content: text });
  renderChatThread();
  refreshWirePreview();
  runChatTurn();
}

function regenerateChatAt(idx) {
  if (APP.playGenerating) return;
  APP.chatMessages = APP.chatMessages.slice(0, idx);
  if (!APP.chatMessages.length) {
    renderChatThread();
    return;
  }
  renderChatThread();
  runChatTurn();
}

function regenerateLastChatTurn() {
  if (APP.playGenerating || !APP.chatMessages.length) return;
  const last = APP.chatMessages[APP.chatMessages.length - 1];
  if (last.role === "assistant") {
    APP.chatMessages.pop();
  }
  if (!APP.chatMessages.length) {
    renderChatThread();
    return;
  }
  renderChatThread();
  runChatTurn();
}

async function runChatTurn() {
  if (APP.playGenerating) return;
  const apiMessages = buildChatWireMessages();
  if (!apiMessages.length) return toast("Send a message first.", true);

  const asstMsg = {
    role: "assistant",
    content: "",
    thought: "",
    thoughtTokens: 0,
    thoughtDurationS: null,
    thoughtReason: null,
    thoughtOpen: true,
    stoppedReason: null,
    stoppedEtx: false,
    stats: null,
    streaming: true,
    streamingPhase: APP.playThinking ? "thought" : "text",
  };
  APP.chatMessages.push(asstMsg);
  const msgIdx = APP.chatMessages.length - 1;
  setPlayBusy(true);
  renderChatThread();

  const scroller = $("play-chat-scroll");
  if (scroller) scroller.scrollTop = scroller.scrollHeight;
  const metaEl = $("play-chat-meta");
  metaEl.textContent = APP.playThinking ? "Thinking…" : "Generating…";

  const payload = {
    mode: "chat",
    messages: apiMessages,
    assistant_role: ($("pl-asst-role")?.value || "assistant").trim() || "assistant",
    keep_thoughts: !!$("pl-keep-thoughts")?.checked,
    ...collectPlayPayloadBase(),
  };

  const t0 = performance.now();
  let thStart = t0;
  let thCount = 0;
  let txtCount = 0;

  const thread = $("play-chat-thread");
  const liveTurn = () => thread.querySelector(`.chat-turn[data-midx="${msgIdx}"]`);
  const scrollIfNearBottom = () => {
    if (scroller && scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 110) {
      scroller.scrollTop = scroller.scrollHeight;
    }
  };

  try {
    await consumeCompleteSSE(payload, {
      start: (ev) => {
        updatePlayCtxPill(ev.prompt_tokens, ev.context_size);
        APP.chatLastWire = ev.wire_prompt || "";
        refreshWirePreview();
      },
      phase: (ev) => {
        asstMsg.streamingPhase = ev.phase;
        if (ev.phase === "thought") {
          thStart = performance.now();
        } else if (ev.phase === "text") {
          metaEl.textContent = "Replying…";
          renderChatThread();
        }
      },
      delta: (ev) => {
        const dt = Math.max(0.05, (performance.now() - t0) / 1000);
        const card = liveTurn();
        if (ev.phase === "thought") {
          if (ev.text) asstMsg.thought += ev.text;
          thCount = ev.n_tokens ?? thCount;
          asstMsg.thoughtTokens = thCount;
          if (card) {
            const tb = card.querySelector(".thought-disclosure-body");
            const tm = card.querySelector(".th-meta");
            if (tb) tb.textContent = asstMsg.thought;
            if (tm) tm.textContent = `${thCount} tok`;
          }
          metaEl.textContent = `✦ Thinking · ${thCount} tok · ${(thCount / dt).toFixed(1)} tok/s`;
        } else {
          if (ev.text) asstMsg.content += ev.text;
          txtCount = ev.n_tokens ?? txtCount;
          if (card) {
            const cb = card.querySelector(".asst-content");
            if (cb) cb.textContent = asstMsg.content;
          }
          metaEl.textContent = `${txtCount} tok · ${((txtCount + thCount) / dt).toFixed(1)} tok/s`;
        }
        scrollIfNearBottom();
      },
      phase_done: (ev) => {
        if (ev.phase === "thought") {
          asstMsg.thought = ev.text ?? asstMsg.thought;
          asstMsg.thoughtTokens = ev.n_tokens ?? thCount;
          asstMsg.thoughtDurationS = ((performance.now() - thStart) / 1000).toFixed(1);
          asstMsg.thoughtReason = ev.stopped_reason || "done";
          if ($("pl-autocollapse-thought")?.checked) {
            asstMsg.thoughtOpen = false;
          }
        }
      },
      done: (ev) => {
        const dt = Math.max(0.05, (performance.now() - t0) / 1000);
        const st = ev.stats || {};
        const nTok = st.n_tokens ?? txtCount;
        const nTh = st.n_thought_tokens ?? thCount;
        const tps = ((nTok + nTh) / dt).toFixed(1);
        asstMsg.content = ev.text != null ? ev.text : asstMsg.content.trim();
        if (ev.thought != null) asstMsg.thought = ev.thought;
        asstMsg.stoppedReason = ev.stopped_reason || "done";
        asstMsg.stoppedEtx = !!ev.stopped_etx;
        asstMsg.stats = { ...st, tps };
        APP.chatLastWire = ev.wire_prompt || APP.chatLastWire;
        if (st.total_tokens != null) updatePlayCtxPill(st.total_tokens, st.context_size);
        metaEl.textContent = "Enter to send · Shift+Enter for new line";
        if (ev.saved_file) {
          toast(`Saved generated/${ev.saved_file}`);
          refreshStatus(true);
        }
      },
    });
  } catch (e) {
    if (e.name !== "AbortError") {
      toast(`Chat error: ${e.message}`, true);
      if (!asstMsg.content && !asstMsg.thought) {
        APP.chatMessages.pop();
      }
    }
    metaEl.textContent = "Enter to send · Shift+Enter for new line";
  } finally {
    asstMsg.streaming = false;
    asstMsg.streamingPhase = null;
    setPlayBusy(false);
    renderChatThread();
    refreshWirePreview();
    refreshStatus(true);
  }
}

function initPlayInterface() {
  // Mode & Thinking toggles (synced across both Chat composer & Raw dock)
  document.querySelectorAll("#play-mode-group .mode-pill, #play-mode-group-raw .mode-pill").forEach((b) => {
    b.onclick = () => setPlayMode(b.dataset.pmode, true);
  });
  for (const id of ["btn-play-think", "btn-play-think-raw"]) {
    $(id)?.addEventListener("click", () => setPlayThinking(!APP.playThinking, true));
  }

  // Slide-over Generation Settings drawer
  $("btn-open-play-settings")?.addEventListener("click", openPlaySettingsDrawer);
  $("btn-close-play-settings")?.addEventListener("click", closePlaySettingsDrawer);
  $("play-settings-backdrop")?.addEventListener("click", closePlaySettingsDrawer);

  // System prompt popover toggle
  $("btn-toggle-sys")?.addEventListener("click", () => {
    $("play-sys-panel")?.classList.toggle("hidden");
    updateSysIndicator();
    if (!$("play-sys-panel")?.classList.contains("hidden")) {
      $("play-sys-input")?.focus();
    }
  });
  $("btn-close-sys")?.addEventListener("click", () => {
    $("play-sys-panel")?.classList.add("hidden");
    updateSysIndicator();
  });
  $("play-sys-input")?.addEventListener("input", updateSysIndicator);

  // Sampler preset chips
  document.querySelectorAll("#play-sampler-presets .chip").forEach((b) => {
    b.onclick = () => applyPlaySamplerPreset(b.dataset.spreset);
  });

  // Sliders
  const playSliders = [
    ["pl-temp", "pl-val-temp", (v) => parseFloat(v).toFixed(2)],
    ["pl-topp", "pl-val-topp", (v) => parseFloat(v).toFixed(2)],
    ["pl-topk", "pl-val-topk", (v) => v],
    ["pl-rep", "pl-val-rep", (v) => parseFloat(v).toFixed(2)],
    ["pl-repwin", "pl-val-repwin", (v) => v],
    ["pl-maxtok", "pl-val-maxtok", (v) => v],
    ["pl-maxthink", "pl-val-maxthink", (v) => v],
    ["pl-cfg", "pl-val-cfg", (v) => parseFloat(v).toFixed(1)],
  ];
  playSliders.forEach(([sId, vId, fn]) => {
    $(sId)?.addEventListener("input", () => {
      $(vId).textContent = fn($(sId).value);
      document.querySelectorAll("#play-sampler-presets .chip").forEach((c) => c.classList.remove("active"));
      updatePlaySamplerSummary();
    });
  });
  updatePlaySamplerSummary();

  // Wire preview drawer
  $("btn-play-wire")?.addEventListener("click", () => {
    const box = $("play-wire-box");
    const open = box?.classList.toggle("hidden") === false;
    $("btn-play-wire")?.classList.toggle("active", open);
    refreshWirePreview();
  });
  $("btn-close-wire")?.addEventListener("click", () => {
    $("play-wire-box")?.classList.add("hidden");
    $("btn-play-wire")?.classList.remove("active");
  });
  $("btn-copy-wire")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("play-wire-pre").textContent || "");
      toast("Copied wire prompt.");
    } catch {
      toast("Copy failed.", true);
    }
  });

  // Cross-tab handoffs (Chat / Raw -> Token X-Ray / Attention)
  $("btn-play-to-xray")?.addEventListener("click", () => {
    if (APP.playMode === "chat") {
      const wire = formatChatWireText(null, APP.chatMessages.length > 0 && APP.chatMessages[APP.chatMessages.length - 1].role === "user");
      $("gen-prompt").value = wire;
      $("chk-soh").checked = false;
    } else {
      $("gen-prompt").value = $("play-raw-editor").value;
      $("chk-soh").checked = !!$("pl-soh").checked;
    }
    switchTab("gen");
    toast("Sent to Token X-Ray — press Generate to inspect per-token probabilities.");
  });
  $("btn-play-to-attn")?.addEventListener("click", () => {
    if (APP.playMode === "chat") {
      const wire = formatChatWireText(null, APP.chatMessages.length > 0 && APP.chatMessages[APP.chatMessages.length - 1].role === "user");
      if (!wire.trim()) return toast("Add a message or system prompt first.", true);
      $("attn-prompt").value = wire;
      $("attn-soh").checked = false;
    } else {
      const txt = $("play-raw-editor").value;
      if (!txt.trim()) return toast("Enter raw text first.", true);
      $("attn-prompt").value = txt;
      $("attn-soh").checked = !!$("pl-soh").checked;
    }
    switchTab("attn");
    runTrace();
  });

  // Raw Completion buttons & shortcuts
  $("btn-raw-complete")?.addEventListener("click", () => runRawComplete({ useLastPrefix: false }));
  $("btn-raw-stop")?.addEventListener("click", stopPlayComplete);
  $("btn-raw-regen")?.addEventListener("click", () => runRawComplete({ useLastPrefix: true }));
  $("btn-raw-undo")?.addEventListener("click", () => {
    if (APP.rawLastPrefix === null) return;
    $("play-raw-editor").value = APP.rawLastPrefix;
    APP.rawLastPrefix = null;
    APP.rawLastThought = "";
    APP.rawLastWire = "";
    $("play-raw-thought-wrap")?.classList.add("hidden");
    $("play-raw-meta").textContent = "Reverted last completion";
    setPlayBusy(false);
    refreshWirePreview();
  });
  $("btn-raw-copy")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("play-raw-editor").value);
      toast("Copied completion text.");
    } catch {
      toast("Copy failed.", true);
    }
  });
  $("btn-raw-clear")?.addEventListener("click", () => {
    $("play-raw-editor").value = "";
    APP.rawLastPrefix = null;
    APP.rawLastThought = "";
    APP.rawLastWire = "";
    $("play-raw-thought-wrap")?.classList.add("hidden");
    $("play-raw-meta").textContent = "Ctrl+Enter to complete";
    setPlayBusy(false);
    refreshWirePreview();
  });
  $("play-raw-editor")?.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runRawComplete({ useLastPrefix: false });
    }
  });
  $("play-raw-editor")?.addEventListener("input", () => {
    APP.rawLastWire = "";
    refreshWirePreview();
  });
  $("pl-soh")?.addEventListener("change", refreshWirePreview);
  $("pl-keep-thoughts")?.addEventListener("change", refreshWirePreview);
  $("pl-asst-role")?.addEventListener("input", () => {
    refreshWirePreview();
    if (APP.playMode === "chat" && APP.chatMessages.length) renderChatThread();
  });

  // Chat controls & composer
  $("btn-chat-send")?.addEventListener("click", () => sendChatMessage());
  $("btn-chat-stop")?.addEventListener("click", stopPlayComplete);
  $("btn-chat-regen")?.addEventListener("click", regenerateLastChatTurn);
  $("btn-chat-new")?.addEventListener("click", () => {
    if (APP.playGenerating) stopPlayComplete();
    APP.chatMessages = [];
    APP.chatEditingIdx = null;
    APP.chatLastWire = "";
    $("play-chat-meta").textContent = "Enter to send · Shift+Enter for new line";
    updatePlayCtxPill(null, APP.status?.model?.context_size);
    renderChatThread();
    refreshWirePreview();
    $("play-chat-input")?.focus();
  });
  const chatInp = $("play-chat-input");
  chatInp?.addEventListener("input", () => {
    chatInp.style.height = "auto";
    chatInp.style.height = `${Math.min(180, Math.max(28, chatInp.scrollHeight))}px`;
  });
  chatInp?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      sendChatMessage();
    } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      sendChatMessage();
    }
  });
}

// =========================================================================
// TAB 2: TOKEN X-RAY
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
  const wasSleeping = APP.status?.memory?.state === "sleeping";
  maybeNotifyWake();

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
    refreshStatus(true);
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
  maybeNotifyWake();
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
    refreshStatus(true);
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
  maybeNotifyWake();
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
    refreshStatus(true);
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
      $("btn-run-pairs")?.classList.toggle("hidden", sub !== "pairs");
      $("btn-run-char")?.classList.toggle("hidden", sub !== "char");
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
  maybeNotifyWake();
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
    refreshStatus(true);
  } catch (e) {
    toast(`Minimal pairs failed: ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

const CHAR_STAGE_META = [
  { key: "stage1_turn", title: "Stage 1 · Turn Mechanics", target: "Chat gate ≥70% (Δ≥+1.0)", bar: 70 },
  { key: "stage2_binding", title: "Stage 2 · 2-Char Binding & Attribution", target: "Chat gate ≥65% (Δ≥+0.8)", bar: 65 },
  { key: "stage3_perspective", title: "Stage 3 · Parity, Deixis & Epistemic", target: "Plot/CoT gate ≥70% (Δ≥+1.0)", bar: 70 },
];

function renderCharStages(res) {
  const box = $("char-stages");
  if (!box) return;
  if (!res?.by_stage) {
    box.innerHTML = `<div class="empty-hint">Click <strong>Run All 80 Chat &amp; Turn Pairs</strong> to score Stage 1 (Turn Mechanics), Stage 2 (2-Character Binding &amp; Attribution), and Stage 3 (Parity, Deixis &amp; Epistemic Split).</div>`;
    return;
  }
  box.innerHTML = CHAR_STAGE_META.map((st) => {
    const v = res.by_stage[st.key];
    if (!v) return "";
    const pct = Math.max(0, Math.min(100, v.strict_pair_pct));
    const fillCol = pct >= st.bar ? "var(--good)" : pct >= 40 ? "var(--warn)" : "var(--bad)";
    return `
      <div class="stage-card">
        <div class="stage-head">
          <span class="stage-title">${esc(st.title)}</span>
          <span class="stage-nums"><strong style="color:${fillCol}">${v.n_strict}/${v.n_pairs} (${v.strict_pair_pct.toFixed(1)}%)</strong> · Δ=${v.track_margin >= 0 ? "+" : ""}${v.track_margin.toFixed(2)}</span>
        </div>
        <div class="stage-bar-bg"><div class="stage-bar-fill" style="width:${pct}%;background:${fillCol}"></div></div>
        <div class="stage-meta">
          <span>Contrast (Δ&gt;0): ${v.contrast_pct.toFixed(0)}% · |skew|: ${v.mean_abs_skew.toFixed(2)}</span>
          <span>${esc(st.target)}</span>
        </div>
      </div>`;
  }).join("");
}

function renderCharAxes(res) {
  const axBox = $("char-axes");
  if (!axBox) return;
  const order = APP.catalog?.char_axes_order || Object.keys(res?.by_axis || {});
  if (!res?.by_axis) {
    axBox.innerHTML = order
      .map(
        (ax) => `
        <div class="axis-card${APP.charAxisFilter === ax ? " active" : ""}" data-cax="${esc(ax)}">
          <div class="ax-name">${esc(ax)}</div>
          <div class="ax-score muted">— / 10</div>
          <div class="ax-sub">not run yet</div>
        </div>`
      )
      .join("");
  } else {
    axBox.innerHTML = order
      .map((ax) => {
        const v = res.by_axis[ax];
        if (!v) return "";
        const col = v.strict_pair_pct >= 60 ? "var(--good)" : v.strict_pair_pct >= 30 ? "var(--warn)" : "var(--ink)";
        return `
          <div class="axis-card${APP.charAxisFilter === ax ? " active" : ""}" data-cax="${esc(ax)}">
            <div class="ax-name">${esc(ax)}</div>
            <div class="ax-score" style="color:${col}">${v.n_strict}/${v.n_pairs} <span style="font-size:13px;color:var(--muted)">(${v.strict_pair_pct}%)</span></div>
            <div class="ax-sub">Δ=${v.track_margin >= 0 ? "+" : ""}${v.track_margin.toFixed(2)} · ctr ${v.contrast_pct.toFixed(0)}% · |sk| ${v.mean_abs_skew.toFixed(2)}</div>
          </div>`;
      })
      .join("");
  }
  axBox.querySelectorAll(".axis-card").forEach((c) => {
    c.onclick = () => {
      APP.charAxisFilter = APP.charAxisFilter === c.dataset.cax ? null : c.dataset.cax;
      axBox.querySelectorAll(".axis-card").forEach((x) => x.classList.toggle("active", x.dataset.cax === APP.charAxisFilter));
      renderCharTable();
    };
  });
}

function renderCharTable() {
  const cat = APP.catalog?.char_pairs || [];
  const tbody = $("char-table")?.querySelector("tbody");
  if (!tbody) return;
  const filter = APP.charAxisFilter;
  $("char-filter-lbl").textContent = filter ? `Showing: ${filter}` : `Showing: All ${cat.length}`;

  const resMap = {};
  if (APP.charData?.details) {
    for (const [ax, arr] of Object.entries(APP.charData.details)) {
      arr.forEach((r) => { resMap[`${ax}::${r.label}`] = r; });
    }
  }

  tbody.innerHTML = cat
    .filter((p) => !filter || p.axis === filter)
    .map((p) => {
      const r = resMap[`${p.axis}::${p.label}`];
      const badge = r
        ? r.strict_ok
          ? `<span class="pill pill-good">PASS</span>`
          : r.contrast_ok
          ? `<span class="pill pill-warn">CTR+</span>`
          : `<span class="pill pill-bad">FAIL</span>`
        : `<span class="pill pill-muted">—</span>`;
      const mPair = r
        ? `<span style="color:${r.m_a > 0 ? "var(--good)" : "var(--bad)"}">${r.m_a >= 0 ? "+" : ""}${r.m_a.toFixed(2)}</span> / <span style="color:${r.m_b > 0 ? "var(--good)" : "var(--bad)"}">${r.m_b >= 0 ? "+" : ""}${r.m_b.toFixed(2)}</span>`
        : `${esc(p.cand_a.trim())} ↔ ${esc(p.cand_b.trim())}`;
      const dSkew = r
        ? `<strong style="color:${r.track_margin > 0 ? "var(--good)" : "var(--bad)"}">${r.track_margin >= 0 ? "+" : ""}${r.track_margin.toFixed(2)}</strong> <span class="muted">(${r.skew >= 0 ? "+" : ""}${r.skew.toFixed(2)})</span>`
        : "—";
      const gTag = p.same_gender ? "" : ` <span class="pill pill-muted">mixed</span>`;
      return `
        <tr>
          <td>${badge}</td>
          <td class="muted">${esc(p.axis)}</td>
          <td title="${esc(p.prompt_a)}"><strong>${esc(p.label)}</strong>${gTag}<div class="muted" style="font-family:var(--sans);font-size:11px;max-width:340px;white-space:normal">${esc(p.prompt_a.replace(/\n/g, " ↵ ").slice(0, 100))}${p.prompt_a.length > 100 ? "…" : ""}</div></td>
          <td>${mPair}</td>
          <td>${dSkew}</td>
          <td>
            <div class="btn-row-inline">
              <button class="btn btn-sm btn-secondary btn-char-dla" data-idx="${p.idx}" data-side="a">DLA A</button>
              <button class="btn btn-sm btn-ghost btn-char-dla" data-idx="${p.idx}" data-side="b">DLA B</button>
            </div>
          </td>
        </tr>`;
    })
    .join("");

  tbody.querySelectorAll(".btn-char-dla").forEach((btn) => {
    btn.onclick = () => {
      const p = cat[parseInt(btn.dataset.idx, 10)];
      const isA = btn.dataset.side === "a";
      $("dla-prompt").value = isA ? p.prompt_a : p.prompt_b;
      $("dla-good").value = isA ? p.cand_a : p.cand_b;
      $("dla-bad").value = isA ? p.cand_b : p.cand_a;
      switchTab("dla");
      runDla();
    };
  });
}

async function runAllCharPairs() {
  const btn = $("btn-run-char");
  btn.disabled = true;
  maybeNotifyWake();
  toast("Running all 80 counterbalanced 2×2 Chat & Turn-Tracking pairs (160 queries)...");
  try {
    const res = await apiJson("/api/probes/char", {
      method: "POST",
      body: JSON.stringify({ force: true }),
    });
    APP.charData = res;
    const v = res.readiness?.verdict || "PRE_TURN";
    const vCls = v === "PLOT_COT_READY" || v === "CHAT_READY" ? "pill-good" : v === "SYNTAX_ONLY" ? "pill-warn" : "pill-bad";
    const banner = $("char-verdict-banner");
    banner.classList.remove("hidden");
    banner.innerHTML = `
      <div class="btn-row-inline">
        <span class="muted" style="font-size:12px;font-weight:700">CHAT-READINESS GATE</span>
        <span class="pill ${vCls}" style="font-size:12.5px;padding:4px 10px">${esc(v)}</span>
      </div>
      <div class="verdict-reason">${esc(res.readiness?.reason || "")}</div>
    `;
    $("char-kpis").classList.remove("hidden");
    $("char-kpis").innerHTML = `
      <div class="kpi"><span>Strict 2×2 (${res.n_pairs})</span><strong style="color:var(--accent)">${res.n_strict}/${res.n_pairs} (${res.strict_pair_pct}%)</strong></div>
      <div class="kpi"><span>Strict 95% CI</span><strong>[${res.strict_ci95[0]}%, ${res.strict_ci95[1]}%]</strong></div>
      <div class="kpi"><span>Contrast (Δ&gt;0)</span><strong>${res.contrast_pct}%</strong></div>
      <div class="kpi"><span>Track Margin Δ</span><strong style="color:${res.track_margin > 0 ? "var(--good)" : "var(--bad)"}">${res.track_margin >= 0 ? "+" : ""}${res.track_margin.toFixed(3)}</strong></div>
      <div class="kpi"><span>Mean |Skew|</span><strong>${res.mean_abs_skew.toFixed(2)}</strong></div>
      <div class="kpi"><span>Same-Gender</span><strong>${res.same_gender_strict_pct}%</strong></div>
      <div class="kpi"><span>Time</span><strong>${res.elapsed_s}s</strong></div>
    `;
    renderCharStages(res);
    renderCharAxes(res);
    renderCharTable();
    toast(`Chat/Turn benchmark complete: ${res.n_strict}/${res.n_pairs} (${v}) in ${res.elapsed_s}s`);
    refreshStatus(true);
  } catch (e) {
    toast(`Chat/Turn pairs failed: ${e.message}`, true);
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

function renderDialogueCards() {
  const scenes = APP.catalog?.dialogue_scenes || [];
  const res = APP.dialogueResults;
  const sumEl = $("dialogue-summary");
  if (sumEl && res?.summary) {
    sumEl.classList.remove("hidden");
    const s = res.summary;
    const totVoc = s.vocative_self_total + s.vocative_other_total;
    sumEl.innerHTML = `
      <div class="kpi"><span>Mean Turns</span><strong>${s.mean_gen_turns}</strong></div>
      <div class="kpi"><span>Clean Alt%</span><strong style="color:${s.mean_clean_alt_pct >= 70 ? "var(--good)" : s.mean_clean_alt_pct >= 45 ? "var(--warn)" : "var(--bad)"}">${s.mean_clean_alt_pct}%</strong></div>
      <div class="kpi"><span>Cast Fidelity</span><strong>${s.mean_cast_fidelity_pct}%</strong></div>
      <div class="kpi"><span>Self-Address Voc.</span><strong style="color:${s.vocative_self_total > 0 ? "var(--bad)" : "var(--good)"}">${s.vocative_self_total}/${totVoc}</strong></div>
      <div class="kpi"><span>Mean rep4%</span><strong>${s.mean_rep4_pct}%</strong></div>
      <div class="kpi"><span>Mean nw4%</span><strong>${s.mean_nw4_pct}%</strong></div>
    `;
  }
  const byIdx = {};
  (res?.scenes || []).forEach((s) => { byIdx[s.idx] = s; });

  const box = $("dialogue-cards");
  if (!box) return;
  box.innerHTML = scenes
    .map((sc) => {
      const r = byIdx[sc.idx];
      const vocPill = r && r.vocative_self > 0
        ? `<span class="pill pill-bad">self-voc ${r.vocative_self}</span>`
        : "";
      const badges = r
        ? `<span class="pill">turns ${r.n_gen_turns}</span><span class="pill">alt ${r.clean_alt_pct}%</span><span class="pill">cast ${r.cast_fidelity_pct}%</span>${vocPill}<span class="pill">rep4 ${r.rep4_pct}%</span>`
        : `<span class="pill pill-muted">${esc(sc.char_a)} · ${esc(sc.char_b)}</span>`;
      const cont = r ? `<span class="p-cont">${esc(r.continuation)}</span>` : `<span class="muted"> (click Run)</span>`;
      const xray = r ? `<button class="btn btn-sm btn-ghost btn-dlg-xray" data-idx="${sc.idx}">X-Ray →</button>` : "";
      return `
        <div class="probe-card">
          <div class="probe-card-head">
            <span class="probe-card-title">${esc(sc.tag)} <span class="muted">(${esc(sc.char_a)} / ${esc(sc.char_b)})</span></span>
            <div class="btn-row-inline">
              ${badges}
              ${xray}
              <button class="btn btn-sm btn-secondary btn-run-one-dlg" data-idx="${sc.idx}">Run</button>
            </div>
          </div>
          <div class="probe-text"><span class="p-prompt">${esc(sc.prompt)}</span>${cont}</div>
        </div>`;
    })
    .join("");

  box.querySelectorAll(".btn-run-one-dlg").forEach((b) => {
    b.onclick = () => runDialogue([parseInt(b.dataset.idx, 10)]);
  });
  box.querySelectorAll(".btn-dlg-xray").forEach((b) => {
    b.onclick = () => {
      const r = byIdx[parseInt(b.dataset.idx, 10)];
      if (!r) return;
      $("attn-prompt").value = r.prompt + r.continuation;
      switchTab("attn");
      runTrace();
    };
  });
}

async function runDialogue(indices = null) {
  toast(indices ? "Generating multi-turn dialogue scene..." : "Running all 8 multi-turn dialogue scenes...");
  try {
    const res = await apiJson("/api/probes/dialogue", {
      method: "POST",
      body: JSON.stringify({ indices }),
    });
    if (indices && APP.dialogueResults) {
      const map = new Map(APP.dialogueResults.scenes.map((s) => [s.idx, s]));
      res.scenes.forEach((s) => map.set(s.idx, s));
      APP.dialogueResults.scenes = Array.from(map.values());
    } else {
      APP.dialogueResults = res;
    }
    renderDialogueCards();
    toast(`Dialogue rollout done in ${res.elapsed_s}s`);
  } catch (e) {
    toast(`Dialogue rollout error: ${e.message}`, true);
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
  maybeNotifyWake();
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
    refreshStatus(true);
  } catch (e) {
    toast(`Eval failed: ${e.message}`, true);
  } finally {
    renderEvalAssetBanner(APP.status?.assets);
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
  maybeNotifyWake();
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
    refreshStatus(true);
  } catch (e) {
    toast(`Norms error: ${e.message}`, true);
  } finally {
    renderEvalAssetBanner(APP.status?.assets);
  }
}

async function runRopeDiag() {
  const btn = $("btn-run-rope");
  btn.disabled = true;
  maybeNotifyWake();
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
    refreshStatus(true);
  } catch (e) {
    toast(`RoPE X-ray error: ${e.message}`, true);
  } finally {
    renderEvalAssetBanner(APP.status?.assets);
  }
}

// =========================================================================
// BOOTSTRAP
// =========================================================================

async function init() {
  initTheme();
  initTabs();
  initPlayInterface();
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
      closeWeightsDrawer();
      closePlaySettingsDrawer();
      setTopbarDrawer(false);
    }
  });

  // Weights, Assets & Runtime Manager bindings
  $("btn-open-weights")?.addEventListener("click", () => openWeightsDrawer());
  $("btn-mobile-weights")?.addEventListener("click", () => openWeightsDrawer());
  $("runtime-pill")?.addEventListener("click", () => openWeightsDrawer());
  $("btn-empty-open-weights")?.addEventListener("click", () => openWeightsDrawer());
  $("btn-open-assets-from-eval")?.addEventListener("click", () => openWeightsDrawer({ scrollToAssets: true }));
  $("btn-close-weights")?.addEventListener("click", closeWeightsDrawer);
  $("weights-backdrop")?.addEventListener("click", closeWeightsDrawer);
  $("btn-quick-sleep")?.addEventListener("click", sleepModelNow);
  $("btn-wm-sleep")?.addEventListener("click", sleepModelNow);

  document.querySelectorAll("#wm-idle-group .seg").forEach((b) => {
    b.onclick = () => setIdleTimeout(parseInt(b.dataset.idle, 10));
  });

  $("wm-auth-form")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const tok = $("wm-auth-input")?.value.trim();
    if (!tok) return;
    try {
      await apiJson("/api/auth/login", { method: "POST", body: JSON.stringify({ token: tok }) });
      $("wm-auth-input").value = "";
      toast("Admin access unlocked.");
      await refreshStatus();
    } catch (err) {
      toast(err.message, true);
    }
  });
  $("btn-wm-lock")?.addEventListener("click", async () => {
    await apiJson("/api/auth/logout", { method: "POST" }).catch(() => {});
    toast("Admin access locked.");
    await refreshStatus();
  });

  // Dropzone + file inputs
  const dz = $("wm-dropzone");
  const fileInp = $("wm-file-input");
  if (dz && fileInp) {
    const openPicker = () => {
      if (dz.classList.contains("disabled")) {
        toast("Unlock admin access above to upload checkpoints.", true);
        $("wm-auth-input")?.focus();
        return;
      }
      fileInp.value = "";
      fileInp.click();
    };
    dz.addEventListener("click", openPicker);
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openPicker(); }
    });
    dz.addEventListener("dragover", (e) => { e.preventDefault(); if (!dz.classList.contains("disabled")) dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      handleWeightFiles(e.dataTransfer?.files);
    });
    fileInp.addEventListener("change", () => handleWeightFiles(fileInp.files));
  }
  $("btn-wm-cancel-upload")?.addEventListener("click", () => {
    if (APP.uploadXhr) APP.uploadXhr.abort();
  });
  $("wm-asset-file-input")?.addEventListener("change", () => {
    const f = $("wm-asset-file-input").files?.[0];
    if (f && APP.pendingAssetKey) uploadAssetFile(APP.pendingAssetKey, f);
  });
  $("btn-copy-cli")?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("wm-cli-cmd").textContent);
      toast("Copied export & push command.");
    } catch {
      toast("Select & copy the command manually.", true);
    }
  });

  // Live 1s countdown ticker + 20s background status resync (catches idle auto-unload!)
  setInterval(() => {
    if (document.visibilityState === "visible") renderRuntimeIndicators();
  }, 1000);
  setInterval(() => {
    if (document.visibilityState === "visible" && !APP.generating && !APP.playGenerating && !APP.uploadXhr) {
      refreshStatus(true);
    }
  }, 20000);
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
  $("btn-run-char").onclick = runAllCharPairs;
  $("btn-pairs-show-all").onclick = () => {
    APP.pairsAxisFilter = null;
    document.querySelectorAll("#pairs-axes .axis-card").forEach((x) => x.classList.remove("active"));
    renderPairsTable();
  };
  $("btn-char-show-all").onclick = () => {
    APP.charAxisFilter = null;
    document.querySelectorAll("#char-axes .axis-card").forEach((x) => x.classList.remove("active"));
    renderCharTable();
  };
  $("btn-run-suite").onclick = () => runOpenProbes(APP.activeOpenSuite, null);
  $("btn-run-vibe-all").onclick = () => runVibe(null, true);
  $("btn-run-dialogue-all").onclick = () => runDialogue(null);
  $("btn-eval-512").onclick = () => runLiveEval("ev512");
  $("btn-eval-2048").onclick = () => runLiveEval("ev2048");
  $("btn-reload-gates").onclick = loadGatesAnatomy;
  $("btn-run-norms").onclick = runNormsDiag;
  $("btn-run-rope").onclick = runRopeDiag;

  // Load status & probe catalog
  try {
    const [_, catalog] = await Promise.all([refreshStatus(), apiJson("/api/probes/catalog")]);
    APP.catalog = catalog;

    // Prompt presets (Token X-Ray + Main Raw Completion)
    const presetHtml = (catalog.prompt_presets || [])
      .map((p, i) => `<button class="chip" data-pi="${i}" type="button">${esc(p.label)}</button>`)
      .join("");
    $("prompt-presets").innerHTML = presetHtml;
    $("prompt-presets").querySelectorAll(".chip").forEach((b) => {
      b.onclick = () => { $("gen-prompt").value = catalog.prompt_presets[parseInt(b.dataset.pi, 10)].prompt; };
    });
    const rawPresetsEl = $("play-raw-presets");
    if (rawPresetsEl) {
      rawPresetsEl.innerHTML = presetHtml;
      rawPresetsEl.querySelectorAll(".chip").forEach((b) => {
        b.onclick = () => {
          $("play-raw-editor").value = catalog.prompt_presets[parseInt(b.dataset.pi, 10)].prompt;
          APP.rawLastPrefix = null;
          APP.rawLastThought = "";
          APP.rawLastWire = "";
          $("play-raw-thought-wrap")?.classList.add("hidden");
          setPlayBusy(false);
          refreshWirePreview();
        };
      });
    }

    // Chat system presets & starters
    const sysPresetsEl = $("play-sys-presets");
    if (sysPresetsEl) {
      sysPresetsEl.innerHTML = (catalog.chat_system_presets || [])
        .map((p, i) => `<button class="chip" data-spi="${i}" type="button">${esc(p.label)}</button>`)
        .join("");
      sysPresetsEl.querySelectorAll(".chip").forEach((b) => {
        b.onclick = () => {
          const pr = catalog.chat_system_presets[parseInt(b.dataset.spi, 10)];
          $("play-sys-input").value = pr.system || "";
          updateSysIndicator();
        };
      });
    }
    renderChatThread();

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
    renderCharStages(null);
    renderCharAxes(null);
    renderCharTable();
    renderOpenSuite();
    renderVibeCards();
    renderDialogueCards();
    renderColorLegend();
  } catch (e) {
    toast(`Init error: ${e.message}`, true);
  }
}

document.addEventListener("DOMContentLoaded", init);
