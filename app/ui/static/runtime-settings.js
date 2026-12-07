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
  const { l1, l2, background, instance_id, prompt_revision } = health.inference;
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
    `Background work · ${work[background] || "Unavailable"}`,
    flags && `Active delegation ${flags.automatic ? "on" : "off"} · Async ${flags.asynchronous ? "on" : "off"} · Lazy L2 ${flags.lazy ? "on" : "off"}`,
    instance_id && `Companion ${instance_id.slice(0, 8)}`,
    prompt_revision && `Loaded guides ${prompt_revision.slice(0, 12)}`,
    l2.last_load_failure,
  ].filter(Boolean).join("\n");
}

function mountRuntimeSettings({ request, health, changed, showDetails }) {
  const panel = document.getElementById("runtimeSettings");
  if (!panel) return;
  const open = document.getElementById("runtimeSettingsOpen");
  const close = document.getElementById("runtimeSettingsClose");
  const form = document.getElementById("runtimeSettingsForm");
  const notice = document.getElementById("runtimeSettingsNotice");
  const status = document.getElementById("runtimeSettingsStatus");
  const fields = [...form.querySelectorAll("[name]")];
  let view;
  let busy = false;

  const modeLabel = (mode) => mode === "shared" ? "Shared Qwen" : "Independent";
  const readField = (field) => field.type === "checkbox" ? field.checked
    : field.type === "number" ? field.valueAsNumber : field.value.trim();
  const updateFields = () => {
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
      field.title = unsupported ? "Requires a newer companion"
        : locked ? "Set by environment or local configuration" : "";
    }
  };
  const populate = (result) => {
    if (result.error) throw new Error(result.error);
    view = result;
    for (const field of fields) {
      const value = view.values[field.name];
      if (field.type === "checkbox") field.checked = value;
      else field.value = value;
    }
    updateFields();
    showDetails(view.values.SHOW_INFERENCE_DETAILS === true);
    form.hidden = false;
    const overrides = view.overrides.some((name) => name !== "MODEL_PATH" || view.configured.mode === "shared");
    notice.textContent = `Configured ${modeLabel(view.configured.mode)} · Active ${modeLabel(view.effective.mode)}`
      + (view.restart_required ? "\nRestart the companion to apply saved changes." : "")
      + (view.prompt?.active && view.prompt?.on_disk && view.prompt.active !== view.prompt.on_disk
        ? "\nPrompt files changed. Restart the companion to load them." : "")
      + (overrides ? "\nFields set by environment or local configuration are locked." : "");
  };
  const refresh = async () => {
    try {
      status.textContent = runtimeStatusText(await health());
    } catch {
      status.textContent = "Runtime status is unavailable.";
    }
  };
  const update = async (data) => {
    if (busy) return;
    busy = true;
    for (const button of form.querySelectorAll("button")) button.disabled = true;
    try {
      populate(await request(data));
      if (!panel.hidden) await refresh();
    } catch (error) {
      notice.textContent = error.message || "Could not update runtime preferences.";
    } finally {
      busy = false;
      for (const button of form.querySelectorAll("button")) button.disabled = false;
      changed();
    }
  };
  const hide = () => {
    panel.hidden = true;
    open.setAttribute("aria-expanded", "false");
    open.focus();
    changed();
  };
  open.setAttribute("aria-controls", panel.id);
  open.setAttribute("aria-expanded", "false");
  open.addEventListener("click", () => {
    if (!panel.hidden) { hide(); return; }
    panel.hidden = false;
    open.setAttribute("aria-expanded", "true");
    close.focus();
    changed();
    void update();
  });
  close.addEventListener("click", hide);
  panel.addEventListener("keydown", (event) => {
    if (event.key === "Escape") { event.stopPropagation(); hide(); }
  });
  form.addEventListener("input", updateFields);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const changes = Object.fromEntries(fields
      .filter((field) => !field.matches(":disabled"))
      .map((field) => [field.name, readField(field)])
      .filter(([key, value]) => value !== view.values[key]));
    if (Object.keys(changes).length) void update({ changes });
  });
  document.getElementById("runtimeSettingsReset").addEventListener("click", () => {
    if (window.confirm("Reset saved runtime preferences to startup defaults?")) void update({ reset: true });
  });
  document.getElementById("runtimeSettingsRefresh").addEventListener("click", () => void update());
  void update();
}

if (typeof module !== "undefined") {
  module.exports = { runtimeStatusText, inferenceDetailsText, backgroundWorkerText, taskExecutionText,
    foregroundAvailabilityText };
}
