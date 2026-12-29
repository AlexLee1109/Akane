const workerStates = {
  ready: "Loaded", unloaded: "Unloaded", loading: "Loading",
  aborting: "Stopping load", unloading: "Unloading", unload_failed: "Unload failed",
  unavailable: "Unavailable",
};

const inferenceRoutes = new Map([
  ["direct", "Direct L1 reply"],
  ["structured_reply", "Structured L1 reply"],
  ["delegated", "Delegated to L2"],
  ["selected_finding", "Selected L2 finding"],
]);

function inferenceDetailsText(details) {
  const label = inferenceRoutes.get(details?.route);
  return label ? [label, details.l1_model].filter(Boolean).join(" · ") : "";
}

function backgroundWorkerText(worker) {
  if (!worker) return "";
  if (worker.backend === "remote") return "L2 · Remote worker";
  return [`L2 ${worker.configured_model || "local worker"}`, workerStates[worker.residency]].filter(Boolean).join(" · ");
}

function foregroundAvailabilityText(worker) {
  if (worker?.backend !== "local") return "";
  switch (worker.foreground) {
    case "releasing":
    case "background":
      return "Conversation paused during local analysis.";
    case "restoring":
      return "Restoring conversation…";
    case "release_failed":
    case "restore_failed":
      return "Conversation unavailable. Your draft is still editable.";
    default:
      return "";
  }
}

function taskExecutionText(execution) {
  if (execution?.dispatched === false) return "Worker not dispatched";
  if (execution?.dispatched !== true) return "";
  if (execution.backend === "remote") return "Remote dispatch · Native sampling unconfirmed";
  if (execution.backend !== "local") return "Worker dispatched · Sampling unconfirmed";
  if (execution.inference_started === true) return "Local native sampling observed";
  if (execution.inference_started === false) return "Local dispatch · No sampling observed";
  return "Local dispatch · Sampling unconfirmed";
}

function runtimeStatusText(health) {
  if (!health?.inference?.l1 || !health?.inference?.l2) return "Live runtime status could not be checked.";
  const { l1, l2, background } = health.inference;
  const concurrency = {
    disabled: "Disabled",
    experimental_requested: "Experimental mode requested",
    waiting_for_admission: "Waiting for resource admission",
    both_resident: "Both models resident",
    simultaneous_generation: "Simultaneous generation active",
    protected_fallback: "Protected sequential fallback",
    refused: "Concurrent inference refused",
    resource_interruption: "Resource pressure interrupted concurrent inference",
    unsupported_backend: "Unsupported backend",
  };
  const flags = health.configuration;
  const work = {
    available: "Available", admission_required: "Requires memory admission",
    admission_pending: "Admission or loading in progress",
    load_failed: "Last load blocked or failed", unavailable: "Unavailable",
  };
  const context = (owner) => owner.context_size ? ` · ${owner.context_size} tokens` : "";
  const l2Status = l2.backend === "remote"
    ? (l2.ready ? "Remote worker ready" : "Remote worker unavailable")
    : `${l2.model || "L2"} · ${workerStates[l2.lifecycle_state] || "Unavailable"}${context(l2)}`;
  return [
    `L1 ${l1.model || "Model"} · ${l1.ready ? "Ready" : "Unavailable"}${context(l1)}`,
    `L2 ${l2Status}`,
    concurrency[l2.concurrency_state] && [
      "Concurrent GPU Inference", l2.concurrent_requested && "Experimental ON",
      concurrency[l2.concurrency_state], l2.concurrency_reason,
    ].filter(Boolean).join(" · "),
    `Background work · ${work[background] || "Unavailable"}`,
    l2.history_method && ["History", l2.history_method,
      l2.history_fallback?.replaceAll("_", " ")].filter(Boolean).join(" · "),
    l2.lifecycle_state === "unloaded" && l2.last_unload_reason === "idle" && "Qwen unloaded after idle timeout",
    flags && `Active delegation ${flags.automatic ? "on" : "off"} · Async ${flags.asynchronous ? "on" : "off"} · Lazy L2 ${flags.lazy ? "on" : "off"}`,
    l1.lifecycle_state === "restoring" && "Recovering Gemma",
    l2.lifecycle_state === "loading" && "Loading Qwen",
    l2.last_load_failure,
  ].filter(Boolean).join("\n");
}

function runtimeModelRows(health, effective) {
  const labels = {
    loading: "Loading", unloading: "Unloading", unloaded: "On demand",
    paused: "Paused", parked: "Paused", background: "Paused",
    restoring: "Restoring", releasing: "Pausing", aborting: "Stopping load",
    unavailable: "Not ready", load_failed: "Load failed", restore_failed: "Restore failed",
    release_failed: "Pause failed", unload_failed: "Unload failed", remote: "Not ready",
  };
  return ["l1", "l2"].map(role => {
    const owner = health?.inference?.[role];
    const path = effective?.[role + "_model_path"];
    const remote = owner?.backend === "remote" ||
      (!owner?.backend && role === "l2" && effective?.l2_backend === "remote");
    const raw = owner?.model || owner?.configured_model || path;
    let name = remote ? "Remote worker" : "Model not reported";
    if (!remote && typeof raw === "string" && raw.trim() && raw !== "None") {
      const filename = raw.trim().split(/[\\/]/).at(-1).replace(/\.gguf$/i, "");
      if (/gemma[ _.-]*4/i.test(filename)) name = "Gemma 4";
      else if (/qwen[ _.-]*3[._-]?5/i.test(filename)) name = "Qwen 3.5";
      else if (filename) name = filename;
    }
    const state = !owner
      ? (name === "Model not reported" ? "Status unavailable" : "Configured · live status unknown")
      : owner.ready === true ? "Ready"
        : owner.last_load_failure ? "Load blocked or failed"
          : labels[owner.lifecycle_state] || (owner.ready === false ? "Not ready" : "Status unknown");
    return {name, state};
  });
}

function diagnosticSummary(health, view) {
  const { l1, l2 } = health?.inference || {};
  const latest = view?.diagnostics?.at(-1);
  const failure = view?.diagnostics?.findLast(row => row.failure && row.failure !== "user_cancelled");
  const owner = model => ({
    state: model?.lifecycle_state, context: model?.context_size, ready: model?.ready,
    embedding: model?.embedding, outputs: model?.outputs, validation: model?.profile_reason,
  });
  // No configuration spreads. Do not copy paths, URLs, error strings, prompts or identifiers.
  return {
    gemma: owner(l1), qwen: owner(l2), saved: view?.saved_concurrent ?? view?.values?.NEXT_L2_CONCURRENT,
    configured: view?.values?.NEXT_L2_CONCURRENT, overridden: view?.overrides?.includes("NEXT_L2_CONCURRENT"),
    active: l2?.concurrent_requested, restart: view?.restart_required,
    state: l2?.concurrency_state, lease: l2?.last_lease_mode, policy: l2?.execution_policy,
    lastFailure: failure?.failure, persistent: view?.diagnostics_persistent,
    lastTask: latest && {
      status: latest.status, failure: latest.failure, stop: latest.termination,
      queueSeconds: latest.queue_seconds, loadSeconds: latest.load_seconds,
      reasoningSeconds: latest.reasoning_seconds, findingSeconds: latest.finding_seconds,
      executionSeconds: latest.execution_seconds, reasoning: latest.reasoning_tokens,
      finding: latest.finding_tokens, samples: latest.sampled_tokens, pressure: latest.pressure,
      poolBytes: latest.available_vm_bytes, swapMiB: latest.swap_mib, pageoutsMiB: latest.pageout_mib,
    },
  };
}

function mountRuntimeSettings({ request, health, changed, showDetails, afterForget }) {
  const get = id => document.getElementById(id);
  const panel = get("runtimeSettings");
  if (!panel) return;
  const open = get("runtimeSettingsOpen"), close = get("runtimeSettingsClose");
  const form = get("runtimeSettingsForm"), notice = get("runtimeSettingsNotice"), status = get("runtimeSettingsStatus");
  const runtime = get("settingsRuntime"), appearance = get("settingsAppearance");
  const tabs = [...panel.querySelectorAll("[data-settings-tab]")];
  const confirmBox = get("settingsForgetConfirm"), feedback = get("settingsForgetStatus");
  const fields = [...form.querySelectorAll("[name]")];
  let view, busy = false, resetting = false, terminal = false;
  const ttsToggle = get("settingsTtsEnabled"), ttsStatus = get("settingsTtsStatus");
  let ttsSaving = false;
  const renderTts = () => {
    ttsToggle.checked = view?.tts_enabled === true;
    ttsToggle.disabled = busy || resetting || terminal || ttsSaving || typeof view?.tts_enabled !== "boolean";
  };
  const selectTab = name => {
    runtime.hidden = name !== "general";
    if (appearance) appearance.hidden = name !== "appearance";
    for (const tab of tabs) tab.setAttribute("aria-pressed", String(tab.dataset.settingsTab === name));
    confirmBox.hidden = true;
    changed();
  };
  let timer, refreshing = false;
  const hide = () => {
    if (resetting) return;
    confirmBox.hidden = true;
    clearInterval(timer);
    panel.hidden = true;
    open.setAttribute("aria-expanded", "false");
    open.focus();
    changed();
  };
  const readField = field => field.type === "checkbox" ? field.checked : field.type === "number" ? field.valueAsNumber : field.value.trim();
  const updateFields = () => {
    if (!view) return;
    const mode = form.elements.NEXT_RUNTIME.value;
    const remote = form.elements.NEXT_L2_REMOTE_URL.value.trim();
    for (const group of form.querySelectorAll("[data-runtime]")) {
      group.hidden = group.dataset.runtime !== mode;
      group.disabled = group.hidden;
    }
    for (const group of form.querySelectorAll("[data-local-l2]")) group.hidden = Boolean(remote);
    for (const field of fields) {
      const locked = view.overrides.includes(field.name);
      const unsupported = view.values[field.name] === undefined;
      const incompatible = field.name === "NEXT_L2_CONCURRENT" && (mode !== "independent" || remote);
      field.disabled = Boolean(unsupported || locked || incompatible || (remote && field.closest("[data-local-l2]")));
      field.title = incompatible ? "Requires independent local models" : unsupported ? "Requires a newer companion" : locked ? "Set by environment or local configuration" : "";
    }
  };
  const populate = result => {
    if (result.error) throw new Error(result.error);
    view = result;
    renderTts();
    for (const field of fields) {
      const value = view.values[field.name];
      if (field.type === "checkbox") field.checked = value === true;
      else field.value = value ?? "";
    }
    updateFields();
    showDetails(view.values.SHOW_INFERENCE_DETAILS === true);
    form.hidden = false;
    const overrides = view.overrides.some(name => name !== "MODEL_PATH" || view.configured.mode === "shared");
    notice.textContent = [
      view.restart_required && "Restart required · Quit and reopen the companion.",
      overrides && "Environment overrides lock some settings.",
      view.prompt?.active && view.prompt?.on_disk && view.prompt.active !== view.prompt.on_disk && "Restart to reload guides.",
    ].filter(Boolean).join("\n");
  };
  let liveHealth;
  const renderModels = () => {
    runtimeModelRows(liveHealth, view?.effective).forEach(({ name, state }, index) => {
      get(`settingsL${index + 1}Model`).textContent = name;
      get(`settingsL${index + 1}State`).textContent = state;
    });
  };
  const refresh = async (poll = false) => {
    if (refreshing || panel.hidden || runtime.hidden || resetting || terminal || (poll && busy)) return;
    refreshing = true;
    try {
      const [live, recent] = await Promise.allSettled([health(), poll && request()]);
      if (panel.hidden || resetting || terminal || (poll && busy)) return;
      liveHealth = live.value;
      if (view && recent.value?.diagnostics) {
        view.diagnostics = recent.value.diagnostics;
        view.diagnostics_persistent = recent.value.diagnostics_persistent;
      }
      renderModels();
      const last = view?.diagnostics?.findLast(row => row.failure && row.failure !== "user_cancelled");
      get("runtimeLastFailure").textContent = last ? `Last failure · ${last.detail}` : "";
      const l2 = liveHealth?.inference?.l2;
      get("gpuConcurrencyHelp").textContent = "Experimental · Requires restart"
        + (l2 ? (l2.concurrent_requested ? " · Active request ON" : " · Currently OFF") : "");
      status.textContent = [runtimeStatusText(liveHealth),
        view?.overrides?.includes("NEXT_L2_CONCURRENT") && typeof view.saved_concurrent === "boolean"
          && ("Saved concurrency " + (view.saved_concurrent ? "ON" : "OFF") + " · overridden"),
        view?.diagnostics_persistent === false && "History available in memory only.",
        !l2 && view?.protected_fallback && "Protected fallback · " + view.protected_fallback,
      ].filter(Boolean).join("\n");
    } finally { refreshing = false; }
  };
  get("runtimeCopy").addEventListener("click", async () => {
    const text = JSON.stringify(diagnosticSummary(liveHealth, view), null, 2);
    const fallback = get("runtimeCopyText");
    fallback.hidden = true;
    try {
      await navigator.clipboard.writeText(text);
      get("runtimeCopyStatus").textContent = "Copied";
    } catch {
      fallback.hidden = false;
      fallback.value = text;
      fallback.select();
      get("runtimeCopyStatus").textContent = "Select and copy the text below.";
    }
  });
  const update = async data => {
    if (busy || resetting || terminal || ttsSaving) return;
    const focused = document.activeElement;
    busy = true;
    renderTts();
    for (const button of form.querySelectorAll("button")) button.disabled = true;
    get("settingsForgetCommit").disabled = true;
    try {
      populate(await request(data));
      renderModels();
    } catch (error) { notice.textContent = error.message || "Could not update runtime preferences."; }
    finally {
      if (!panel.hidden) await refresh();
      busy = false;
      renderTts();
      for (const button of form.querySelectorAll("button")) button.disabled = false;
      get("settingsForgetCommit").disabled = false;
      if (!panel.hidden && document.activeElement === document.body && form.contains(focused)) {
        focused.focus({preventScroll:true});
      }
      changed();
    }
  };
  for (const tab of tabs) tab.addEventListener("click", () => {
    if (!resetting && !terminal) { selectTab(tab.dataset.settingsTab); if (tab.dataset.settingsTab === "general") void refresh(true); }
  });
  get("settingsForgetAll").addEventListener("click", () => { if (!resetting && !terminal) { confirmBox.hidden = false; get("settingsForgetCancel").focus(); changed(); } });
  get("settingsForgetCancel").addEventListener("click", () => { confirmBox.hidden = true; get("settingsForgetAll").focus(); changed(); });
  get("settingsForgetCommit").addEventListener("click", async () => {
    if (busy || resetting || terminal || ttsSaving || confirmBox.hidden) return;
    resetting = true;
    renderTts();
    for (const control of panel.querySelectorAll("button")) control.disabled = true;
    feedback.textContent = "Stopping active work and deleting local memory…";
    changed();
    try {
      const result = await request({ forget_all: true });
      if (result?.reset_started === false) {
        feedback.textContent = result.error || "Akane is busy. Try again when ready.";
        for (const control of panel.querySelectorAll("button")) control.disabled = false;
        return;
      }
      if (result?.memory_reset !== true) throw new Error(result?.error || "Memory reset was not confirmed.");
      if (result.restart_required !== false) throw new Error("Backend does not support live reset. Quit and reopen Akane.");
      terminal = true;
      feedback.textContent = "Memory deleted. Starting a fresh conversation…";
      changed();
      afterForget?.();
    } catch (error) {
      terminal = true;
      feedback.textContent = (error.message || "Reset failed or unconfirmed.") + " Quit Akane and inspect app/memory before restarting. Do not retry automatically.";
    } finally { resetting = false; renderTts(); close.disabled = false; changed(); }
  });
  open.setAttribute("aria-controls", panel.id);
  open.setAttribute("aria-expanded", "false");
  open.addEventListener("click", () => {
    if (resetting) return;
    if (!panel.hidden) { hide(); return; }
    panel.hidden = false;
    timer = setInterval(() => void refresh(true), 2000);
    open.setAttribute("aria-expanded", "true");
    if (!terminal) selectTab("general");
    close.focus(); changed();
    if (!terminal) void update();
  });
  close.addEventListener("click", hide);
  panel.addEventListener("keydown", event => { if (event.key === "Escape") { event.stopPropagation(); hide(); } });
  ttsToggle.addEventListener("change", async () => {
    if (busy || resetting || terminal || ttsSaving || !view) { renderTts(); return; }
    const desired = ttsToggle.checked;
    ttsSaving = true;
    ttsToggle.disabled = true;
    ttsStatus.textContent = "Saving…";
    try {
      const result = await request({ tts_enabled: desired });
      if (result?.error || result?.tts_enabled !== desired) throw new Error(result?.error || "Voice setting not confirmed.");
      view.tts_enabled = desired;
      ttsStatus.textContent = "Saved · Applies to the next reply.";
    } catch (error) {
      ttsStatus.textContent = error.message || "Could not save voice output.";
    } finally {
      ttsSaving = false;
      renderTts();
      changed();
    }
  });
  form.addEventListener("input", updateFields);
  form.addEventListener("submit", event => {
    event.preventDefault();
    if (!view) return;
    const changes = Object.fromEntries(fields.filter(field => !field.matches(":disabled")).map(field => [field.name, readField(field)]).filter(([key,value]) => value !== view.values[key]));
    if (Object.keys(changes).length) void update({ changes });
  });
  get("runtimeSettingsReset").addEventListener("click", () => { if (window.confirm("Reset saved runtime preferences to startup defaults?")) void update({ reset: true }); });
  void update();
}

if (typeof module !== "undefined") {
  module.exports = { diagnosticSummary, runtimeStatusText, inferenceDetailsText, backgroundWorkerText, taskExecutionText,
    foregroundAvailabilityText };
}
