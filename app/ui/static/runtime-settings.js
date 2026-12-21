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
  const { l1, l2, background, instance_id, prompt_revision } = health.inference;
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
    flags && `Active delegation ${flags.automatic ? "on" : "off"} · Async ${flags.asynchronous ? "on" : "off"} · Lazy L2 ${flags.lazy ? "on" : "off"}`,
    instance_id && `Companion ${instance_id.slice(0, 8)}`,
    prompt_revision && `Loaded guides ${prompt_revision.slice(0, 12)}`,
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
  const selectTab = name => {
    runtime.hidden = name !== "general";
    if (appearance) appearance.hidden = name !== "appearance";
    for (const tab of tabs) tab.setAttribute("aria-pressed", String(tab.dataset.settingsTab === name));
    confirmBox.hidden = true;
    changed();
  };
  const hide = () => {
    if (resetting) return;
    confirmBox.hidden = true;
    panel.hidden = true;
    open.setAttribute("aria-expanded", "false");
    open.focus();
    changed();
  };
  const modeLabel = mode => mode === "shared" ? "Shared Qwen" : "Independent";
  const readField = field => field.type === "checkbox" ? field.checked : field.type === "number" ? field.valueAsNumber : field.value.trim();
  const updateFields = () => {
    if (!view) return;
    const mode = form.elements.NEXT_RUNTIME.value;
    const remote = form.elements.NEXT_L2_REMOTE_URL.value.trim();
    for (const group of form.querySelectorAll("[data-runtime]")) {
      group.hidden = group.dataset.runtime !== mode;
      group.disabled = group.hidden;
    }
    form.querySelector("[data-local-l2]").hidden = Boolean(remote);
    for (const field of fields) {
      const locked = view.overrides.includes(field.name);
      const unsupported = view.values[field.name] === undefined;
      field.disabled = unsupported || locked || Boolean(remote && field.closest("[data-local-l2]"));
      field.title = unsupported ? "Requires a newer companion" : locked ? "Set by environment or local configuration" : "";
    }
  };
  const populate = result => {
    if (result.error) throw new Error(result.error);
    view = result;
    for (const field of fields) {
      const value = view.values[field.name];
      if (field.type === "checkbox") field.checked = value === true;
      else field.value = value ?? "";
    }
    updateFields();
    showDetails(view.values.SHOW_INFERENCE_DETAILS === true);
    form.hidden = false;
    const overrides = view.overrides.some(name => name !== "MODEL_PATH" || view.configured.mode === "shared");
    notice.textContent = `Configured ${modeLabel(view.configured.mode)} · Active ${modeLabel(view.effective.mode)}`
      + (view.protected_fallback ? "\nLast protected sequential fallback · " + view.protected_fallback : "")
      + (view.restart_required ? "\nRestart the companion to apply saved changes." : "")
      + (view.prompt?.active && view.prompt?.on_disk && view.prompt.active !== view.prompt.on_disk ? "\nPrompt files changed. Restart the companion to load them." : "")
      + (overrides ? "\nFields set by environment or local configuration are locked." : "");
  };
  let liveHealth;
  const renderModels = () => {
    runtimeModelRows(liveHealth, view?.effective).forEach(({ name, state }, index) => {
      get(`settingsL${index + 1}Model`).textContent = name;
      get(`settingsL${index + 1}State`).textContent = state;
    });
  };
  const refresh = async () => {
    try { liveHealth = await health(); }
    catch { liveHealth = undefined; }
    renderModels();
    status.textContent = runtimeStatusText(liveHealth);
  };
  const update = async data => {
    if (busy || resetting || terminal) return;
    busy = true;
    for (const button of form.querySelectorAll("button")) button.disabled = true;
    get("settingsForgetCommit").disabled = true;
    try {
      populate(await request(data));
      renderModels();
    } catch (error) { notice.textContent = error.message || "Could not update runtime preferences."; }
    finally {
      if (!panel.hidden) await refresh();
      busy = false;
      for (const button of form.querySelectorAll("button")) button.disabled = false;
      get("settingsForgetCommit").disabled = false;
      changed();
    }
  };
  for (const tab of tabs) tab.addEventListener("click", () => {
    if (!resetting && !terminal) { selectTab(tab.dataset.settingsTab); if (tab.dataset.settingsTab === "general") void update(); }
  });
  get("settingsForgetAll").addEventListener("click", () => { if (!resetting && !terminal) { confirmBox.hidden = false; get("settingsForgetCancel").focus(); changed(); } });
  get("settingsForgetCancel").addEventListener("click", () => { confirmBox.hidden = true; get("settingsForgetAll").focus(); changed(); });
  get("settingsForgetCommit").addEventListener("click", async () => {
    if (busy || resetting || terminal || confirmBox.hidden) return;
    resetting = true;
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
    } finally { resetting = false; close.disabled = false; changed(); }
  });
  open.setAttribute("aria-controls", panel.id);
  open.setAttribute("aria-expanded", "false");
  open.addEventListener("click", () => {
    if (resetting) return;
    if (!panel.hidden) { hide(); return; }
    panel.hidden = false;
    open.setAttribute("aria-expanded", "true");
    if (!terminal) selectTab("general");
    close.focus(); changed();
    if (!terminal) void update();
  });
  close.addEventListener("click", hide);
  panel.addEventListener("keydown", event => { if (event.key === "Escape") { event.stopPropagation(); hide(); } });
  form.addEventListener("input", updateFields);
  form.addEventListener("submit", event => {
    event.preventDefault();
    if (!view) return;
    const changes = Object.fromEntries(fields.filter(field => !field.matches(":disabled")).map(field => [field.name, readField(field)]).filter(([key,value]) => value !== view.values[key]));
    if (Object.keys(changes).length) void update({ changes });
  });
  get("runtimeSettingsReset").addEventListener("click", () => { if (window.confirm("Reset saved runtime preferences to startup defaults?")) void update({ reset: true }); });
  get("runtimeSettingsRefresh").addEventListener("click", () => void update());
  void update();
}

if (typeof module !== "undefined") {
  module.exports = { runtimeStatusText, inferenceDetailsText, backgroundWorkerText, taskExecutionText,
    foregroundAvailabilityText };
}
