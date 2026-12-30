const SEARCH_PARAMS = new URLSearchParams(window.location.search);
const POPUP_ROLE = SEARCH_PARAMS.get("popup_role") || "full";
const SESSION_ID = SEARCH_PARAMS.get("session_id") || "popup";

const elements = {
  messages:
    document.getElementById("messages") ||
    document.getElementById("speechBody") ||
    document.getElementById("dialogueText"),
  dialoguePanel: document.getElementById("dialoguePanel"),
  dialogueText: document.getElementById("dialogueText"),
  dialogueInference: document.getElementById("dialogueInference"),
  dialogueOpen: document.getElementById("dialogueOpen"),
  responsePanel: document.getElementById("responsePanel"),
  responseContent: document.getElementById("responseContent"),
  responseInference: document.getElementById("responseInference"),
  responsePrevious: document.getElementById("responsePrevious"),
  responseNext: document.getElementById("responseNext"),
  responseClose: document.getElementById("responseClose"),
  responsePosition: document.getElementById("responsePosition"),
  composer:
    document.getElementById("composer") ||
    document.getElementById("composerWrapper"),
  input: document.getElementById("messageInput"),
  send: document.getElementById("sendButton"),
  notice: document.getElementById("notice"),
  backgroundTasks: document.getElementById("backgroundTasks"),
  runtimeSettings: document.getElementById("runtimeSettings"),
  minimizeButton: document.getElementById("minimizeButton"),
  closeButton: document.getElementById("closeButton"),
  messageActionButton: document.getElementById("messageActionButton"),
  emptyState: document.getElementById("emptyState"),
  memoryActionButton: document.getElementById("memoryActionButton"),
  memoryCloseBtn: document.getElementById("memoryCloseBtn"),
  memoryPanel: document.getElementById("memoryPanel"),
  memoryContent: document.getElementById("memoryContent"),
  avatarHitbox: document.getElementById("avatarHitbox"),
  actionDock: document.querySelector(".avatar-action-dock"),
  characterArt: document.getElementById("characterArt"),
};

let currentMessages = [];
let isSending = false;
let isQuitting = false;
// A Ready label requires a successful state response, not just a loaded UI.
let aetherConnection = "connecting";
let refreshStatusIntervalId = null;
const activeFetchControllers = new Set();
let preservePreview = false;
let lastRenderedMessagesKey = "";
let lastKnownStateVersion = -1;
let stateRequestSequence = 0;
let pendingCommitGenerationId = "";
let retryingCommit = false;
let activeTurn = null;
let showInferenceDetails = false;
// Hide the control turn written by older builds.
const LEGACY_AUTOMATIC_DELIVERY_TEXT = "[Akane automatic delivery] Present the completed finding for the original request in your own voice.";
const taskSessionQuery = `session_id=${encodeURIComponent(SESSION_ID)}`;
const backgroundTasks = new BackgroundTasks({
  async list() {
    if (usesLocalTaskBridge()) {
      const payload = await callTaskBridge("list_background_tasks", SESSION_ID);
      if (payload?.http_status === 404) return { tasks: [], runtime_epoch: backgroundTasks.scope?.epoch };
      return checkedTaskBridgePayload(payload);
    }
    return apiFetch(`/api/tasks?${taskSessionQuery}`, { cache: "no-store" }, {
      timeoutMs: 10000,
      async consume(response) {
        if (response.status === 404) return { tasks: [], runtime_epoch: backgroundTasks.scope?.epoch };
        if (!response.ok) throw new Error(`Could not check background work (HTTP ${response.status}).`);
        return response.json();
      },
    });
  },
  changed: renderBackgroundTasks,
  active: () => !document.hidden && !isQuitting,
});

let streamingAssistantText = "";
let subtitles = null;
let activeSubtitleId = null;
let subtitleSequence = 0;
let subtitleFadeTimer = null;
let expandedReplyId = null;
let subtitleLayoutFrame = null;
let subtitleScrollFrame = null;
let subtitleScrollExpected = null;
let renderedSubtitleId = null;
let visibleViewport = null;
let lastInteractiveRegionsKey = "";

// Opt in from the popup console; independent of native health diagnostics.
let activeTTFT = null;
window.__akaneTTFTSamples = [];

function beginTTFT() {
  activeTTFT = null;
  if (!window.__akaneTTFTEnabled) {
    return "";
  }
  activeTTFT = {
    request_id: window.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`,
    send_at: performance.now(),
    client_ttft_ms: null,
    status: "pending",
  };
  window.__akaneTTFTSamples.push(activeTTFT);
  if (window.__akaneTTFTSamples.length > 100) {
    window.__akaneTTFTSamples.shift();
  }
  return activeTTFT.request_id;
}

function recordTTFT(event, receivedAt) {
  const sample = activeTTFT;
  if (!sample || event.request_id !== sample.request_id) {
    return;
  }
  if (["done", "error", "cancelled"].includes(event.type)) {
    sample.status = event.type;
    sample.generation_id = event.generation_id;
    sample.server = event.ttft || null;
    sample.popup = event.popup_ttft || null;
  }
  if (event.type !== "delta" || !String(event.content || "").trim()) {
    return;
  }
  sample.first_js_delta_ms ??= receivedAt - sample.send_at;
  if (subtitles && subtitles.snapshot().responseId !== activeSubtitleId) {
    return;
  }
  const responseElement = POPUP_ROLE === "companion" ? elements.messages :
    elements.messages?.lastElementChild?.querySelector(".bubble-body");
  if (sample.first_dom_update_ms !== undefined || !responseElement?.textContent?.trim()) {
    return;
  }
  sample.first_dom_update_ms = performance.now() - receivedAt;
  const visible = () => document.visibilityState === "visible" &&
    responseElement.getClientRects().length > 0 &&
    getComputedStyle(responseElement).visibility === "visible";
  if (!visible()) {
    sample.render_unavailable = "document or response is hidden";
    return;
  }
  // Two frames bracket a render opportunity; this is not a pixel-paint sensor.
  window.requestAnimationFrame(() => {
    window.requestAnimationFrame(() => {
      if (activeTTFT !== sample || !visible()) {
        sample.render_unavailable = "response replaced or hidden before frame";
        return;
      }
      sample.client_ttft_ms = performance.now() - sample.send_at;
    });
  });
}

const messageTimestampCache = new Map();
const API_BASE =
  SEARCH_PARAMS.get("api_base")?.replace(/\/$/, "") || "";
const API_TOKEN = SEARCH_PARAMS.get("api_token") || "";
let apiRequestHeaders = API_TOKEN
  ? { Authorization: `Bearer ${API_TOKEN}` }
  : {};

function apiUrl(path) {
  return API_BASE ? `${API_BASE}${path}` : path;
}

function usesLocalTaskBridge() {
  if (POPUP_ROLE !== "companion" || !API_BASE) return false;
  try {
    const backend = new URL(API_BASE);
    return backend.protocol === "http:" && !backend.username && !backend.password
      && ["127.0.0.1", "localhost", "[::1]"].includes(backend.hostname);
  } catch {
    return false;
  }
}

async function callTaskBridge(method, ...args) {
  const bridge = window.pywebview?.api;
  if (!bridge?.[method]) throw new Error("Native task bridge unavailable. Restart Akane completely.");
  if (isQuitting) throw new DOMException("Popup is closing.", "AbortError");
  let timer;
  try {
    return await Promise.race([
      bridge[method](...args),
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error("Native background status request timed out.")), 10000);
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

function checkedTaskBridgePayload(payload) {
  if (!payload || typeof payload !== "object" || payload.error) {
    const status = payload?.http_status ? ` (HTTP ${payload.http_status})` : "";
    throw new Error(`${payload?.error || "Invalid native task response."}${status}`);
  }
  return payload;
}

async function initializeRequestHeaders() {
  if (isQuitting) {
    return;
  }
  if (
    POPUP_ROLE === "companion" &&
    !window.pywebview?.api?.request_headers
  ) {
    await Promise.race([
      new Promise((resolve) => {
        window.addEventListener(
          "pywebviewready",
          resolve,
          { once: true },
        );
      }),
      new Promise((resolve) => {
        window.setTimeout(resolve, 2000);
      }),
    ]);
  }

  if (isQuitting) {
    return;
  }
  try {
    const bridgeHeaders =
      (await window.pywebview?.api?.request_headers?.()) || {};
    apiRequestHeaders = { ...apiRequestHeaders, ...bridgeHeaders };
  } catch {}
}

function apiFetch(path, options = {}, { timeoutMs = 0, consume = (response) => response } = {}) {
  if (isQuitting) {
    return Promise.reject(
      new DOMException("Popup is closing.", "AbortError"),
    );
  }
  const controller = new AbortController();
  activeFetchControllers.add(controller);
  const timer = timeoutMs > 0 ? setTimeout(() => controller.abort(), timeoutMs) : null;
  return fetch(apiUrl(path), {
    ...options,
    signal: controller.signal,
    headers: {
      ...apiRequestHeaders,
      ...(options.headers || {}),
    },
  }).then(consume).finally(() => {
    if (timer !== null) clearTimeout(timer);
    activeFetchControllers.delete(controller);
  });
}

async function callWindowApi(methodName) {
  if (isQuitting && methodName !== "close_window") {
    return;
  }
  if (!window.pywebview?.api?.[methodName]) {
    return;
  }

  try {
    await window.pywebview.api[methodName]();
  } catch {
    if (!isQuitting) {
      showNotice("Window action failed.", "error");
    }
  }
}

function setComposerOpenState(open) {
  document.body.dataset.composerOpen = open ? "true" : "false";

  if (elements.composer) {
    elements.composer.hidden = !open;
  }

  scheduleDialogueLayout();
  syncInteractiveRegions();
}

function focusComposerInput() {
  if (!elements.input) {
    return;
  }

  elements.input.disabled = false;

  window.setTimeout(() => {
    elements.input?.focus();

    try {
      const length = elements.input?.value?.length ?? 0;
      elements.input?.setSelectionRange?.(length, length);
    } catch {
      // Ignore selection errors from embedded webviews.
    }
  }, 0);
}

window.__akaneComposerShown = () => {
  setComposerOpenState(true);
  focusComposerInput();
};

window.__akaneComposerHidden = () => {
  setComposerOpenState(false);
};

function formatMemoryForDisplay(memory) {
  const sections = [];

  const user = memory?.user || {};
  const preferences = memory?.preferences || [];
  const userSection = [];

  if (user.name) {
    userSection.push(
      `<div class="memory-item"><strong>Name:</strong> ${escapeHtml(
        user.name,
      )}</div>`,
    );
  }

  for (const [key, value] of Object.entries(user)) {
    if (key === "name") {
      continue;
    }

    userSection.push(
      `<div class="memory-item"><strong>${escapeHtml(
        key,
      )}:</strong> ${escapeHtml(String(value))}</div>`,
    );
  }

  if (preferences.length > 0) {
    preferences.slice(0, 8).forEach((preference) => {
      userSection.push(
        `<div class="memory-item">${escapeHtml(
          preference.content || "",
        )}</div>`,
      );
    });
  }

  if (userSection.length > 0) {
    sections.push(`
      <div class="memory-section">
        <div class="memory-section-title">User Preferences</div>
        ${userSection.join("")}
      </div>
    `);
  }

  const activities = memory?.activities || {};
  const activeActivities = Object.entries(activities).filter(
    ([, activity]) => activity.status === "active",
  );

  if (activeActivities.length > 0) {
    const activityItems = activeActivities
      .slice(0, 5)
      .map(([name, activity]) => {
        const details = (activity.details || [])
          .slice(0, 2)
          .join("; ");

        return `
          <div class="memory-item">
            <strong>${escapeHtml(name)}</strong>
            ${details ? `: ${escapeHtml(details)}` : ""}
          </div>
        `;
      })
      .join("");

    sections.push(`
      <div class="memory-section">
        <div class="memory-section-title">
          Recent Files or Projects
        </div>
        ${activityItems}
      </div>
    `);
  }

  const facts = memory?.facts || [];

  if (facts.length > 0) {
    const factItems = facts
      .slice(0, 6)
      .map(
        (fact) =>
          `<div class="memory-item">${escapeHtml(
            fact.content || "",
          )}</div>`,
      )
      .join("");

    sections.push(`
      <div class="memory-section">
        <div class="memory-section-title">Persistent Facts</div>
        ${factItems}
      </div>
    `);
  }

  const extraPreferences = preferences.slice(8);

  if (extraPreferences.length > 0) {
    const preferenceItems = extraPreferences
      .slice(0, 4)
      .map(
        (preference) =>
          `<div class="memory-item">${escapeHtml(
            preference.content || "",
          )}</div>`,
      )
      .join("");

    sections.push(`
      <div class="memory-section">
        <div class="memory-section-title">
          Additional Preferences
        </div>
        ${preferenceItems}
      </div>
    `);
  }

  return (
    sections.join("") ||
    '<div class="memory-empty">No memories stored yet.</div>'
  );
}

function clearBubbleHideTimer() {
  if (subtitleFadeTimer !== null) {
    window.clearTimeout(subtitleFadeTimer);
    subtitleFadeTimer = null;
  }
}

function layoutDialogue() {
  if (!elements.composer) return;
  const rect = elements.composer.getBoundingClientRect();
  const root = document.documentElement;
  const gap = parseFloat(getComputedStyle(root).getPropertyValue("--dialogue-gap"));
  const visibleLeft = Math.max(0, visibleViewport?.left ?? 0);
  const visibleRight = Math.min(window.innerWidth, visibleViewport?.right ?? window.innerWidth);

  const composerLeft = Math.max(0, visibleLeft, rect.left);
  const composerRight = Math.min(window.innerWidth, visibleRight, rect.right);
  // Keep memory controls anchored to the input, not the wider dialogue.
  const shellLeft = elements.composer.closest(".shell")?.getBoundingClientRect().left ?? 0;
  root.style.setProperty("--composer-panel-left", `${composerLeft - shellLeft}px`);
  root.style.setProperty("--composer-panel-width", `${Math.max(1, composerRight - composerLeft)}px`);

  let left = composerLeft;
  let width = Math.max(1, composerRight - composerLeft);
  // CSS Grid is the source of truth for the companion control row.
  // Even when the status is hidden, its grid track remains reserved.
  const row = POPUP_ROLE === "companion"
    ? document.getElementById("companionControls")?.getBoundingClientRect() : null;
  let anchor = rect.top;
  if (row?.width > 0) {
    const right = Math.max(visibleLeft, Math.min(visibleRight, row.right));
    left = Math.min(right, Math.max(visibleLeft, row.left));
    width = Math.max(1, right - left);
    anchor = row.top;
  } else {
    // Preserve the separate background-work indicator in the full popup.
    const tasks = elements.backgroundTasks?.getBoundingClientRect();
    if (tasks?.height && left < tasks.right && left + width > tasks.left) {
      anchor = Math.min(rect.top, tasks.top);
    }
  }
  const bottom = Math.min(anchor - gap, visibleViewport?.bottom ?? window.innerHeight, window.innerHeight);
  root.style.setProperty("--dialogue-left", `${left}px`);
  root.style.setProperty("--dialogue-width", `${width}px`);
  root.style.setProperty("--dialogue-bottom", `${window.innerHeight - bottom}px`);
  root.style.setProperty("--dialogue-max-height", `${Math.max(1, bottom - (visibleViewport?.top || 0) - 26)}px`);
  root.style.setProperty("--response-max-height", `${Math.max(1, bottom - (visibleViewport?.top || 0) - 12)}px`);
  scheduleSubtitleScroll();
  syncInteractiveRegions();
}

async function refreshVisibleViewport() {
  const bounds = await window.pywebview?.api?.viewport_bounds?.();
  if (bounds) visibleViewport = bounds;
  scheduleDialogueLayout();
}

window.__akaneViewportChanged = refreshVisibleViewport;

function scheduleDialogueLayout() {
  if (subtitleLayoutFrame !== null) return;
  subtitleLayoutFrame = window.requestAnimationFrame(() => {
    subtitleLayoutFrame = null;
    layoutDialogue();
  });
}

function stopSubtitleScroll() {
  if (subtitleScrollFrame !== null) window.cancelAnimationFrame(subtitleScrollFrame);
  subtitleScrollFrame = null;
}

function subtitleAtBottom() {
  const viewport = elements.dialogueOpen;
  return viewport.scrollHeight - viewport.clientHeight - viewport.scrollTop <= 6;
}

function scheduleSubtitleScroll() {
  const state = subtitles?.snapshot();
  if (!state?.visible || state.followPaused || elements.responsePanel && !elements.responsePanel.hidden) {
    stopSubtitleScroll();
    return;
  }
  if (subtitleScrollFrame !== null) return;
  let previousTime;
  const step = time => {
    subtitleScrollFrame = null;
    if (subtitles.snapshot().followPaused) return;
    const viewport = elements.dialogueOpen;
    const target = Math.max(0, viewport.scrollHeight - viewport.clientHeight);
    const distance = target - viewport.scrollTop;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const fraction = reduced ? 1 : 1 - Math.exp(-Math.min(50, time - (previousTime ?? time - 16)) / 65);
    const movement = Math.sign(distance) * Math.max(1, Math.abs(distance * fraction));
    subtitleScrollExpected = Math.abs(distance) <= 1 ? target : viewport.scrollTop + movement;
    viewport.scrollTop = subtitleScrollExpected;
    subtitleScrollExpected = viewport.scrollTop;
    previousTime = time;
    if (Math.abs(target - viewport.scrollTop) > 0.75) subtitleScrollFrame = window.requestAnimationFrame(step);
  };
  subtitleScrollFrame = window.requestAnimationFrame(step);
}

function availableReplies() {
  const live = subtitles?.snapshot().replies || [];
  const liveIds = new Set(live.map(reply => reply.turn?.id).filter(Boolean));
  const liveTexts = new Set(live.filter(reply => !reply.turn?.id).map(reply => reply.text));
  return [
    ...currentMessages.filter(message => message.role === "assistant" && message.content &&
      !liveIds.has(message.id) && !liveTexts.has(message.content)).map((message, index) => ({
        id: `history-${message.id || index}`, text: message.content, complete: true, turn: message,
      })),
    ...live.filter(reply => reply.text.trim()),
  ];
}

function renderInference(element, details) {
  const text = showInferenceDetails ? inferenceDetailsText(details) : "";
  element.hidden = !text;
  if (element.textContent !== text) element.textContent = text;
  element.title = text && details?.task_id ? `Task ${details.task_id}` : text;
}

function showDetails(enabled) {
  if (showInferenceDetails === enabled) return;
  showInferenceDetails = enabled;
  if (subtitles) renderSubtitle(subtitles.snapshot());
  else if (currentMessages.length) renderMessages(currentMessages);
  renderBackgroundTasks();
}

function renderCompleteResponse() {
  if (!elements.responsePanel || elements.responsePanel.hidden) return;
  const replies = availableReplies();
  let index = replies.findIndex(reply => reply.id === expandedReplyId);
  if (index < 0) index = replies.length - 1;
  const reply = replies[index];
  if (!reply) return;
  expandedReplyId = reply.id;
  if (elements.responseContent.textContent !== reply.text) {
    const scroll = elements.responseContent.scrollTop;
    const previous = elements.responseContent.textContent;
    const textNode = elements.responseContent.firstChild;
    // Appending to the existing text node preserves an active selection.
    if (textNode && reply.text.startsWith(previous)) textNode.appendData(reply.text.slice(previous.length));
    else elements.responseContent.textContent = reply.text;
    elements.responseContent.scrollTop = scroll;
  }
  renderInference(elements.responseInference, reply.turn?.inference);
  elements.responsePosition.textContent = `${index + 1} / ${replies.length}`;
  elements.responsePrevious.disabled = index <= 0;
  elements.responseNext.disabled = index >= replies.length - 1;
}

function renderSubtitle(snapshot) {
  if (!elements.dialoguePanel) return;
  const panel = elements.dialoguePanel;
  const expanded = !elements.responsePanel.hidden;
  clearBubbleHideTimer();
  if (snapshot.visible && !expanded) {
    const appearing = panel.hidden || panel.dataset.visible !== "true";
    panel.hidden = false;
    if (renderedSubtitleId !== snapshot.responseId) {
      renderedSubtitleId = snapshot.responseId;
      stopSubtitleScroll();
      elements.dialogueOpen.scrollTop = 0;
      subtitleScrollExpected = 0;
    }
    if (elements.dialogueText.textContent !== snapshot.text) {
      const previous = elements.dialogueText.textContent;
      const textNode = elements.dialogueText.firstChild;
      if (textNode && snapshot.text.startsWith(previous)) textNode.appendData(snapshot.text.slice(previous.length));
      else elements.dialogueText.textContent = snapshot.text;
      if (activeTTFT?.first_js_delta_ms !== undefined && snapshot.responseId === activeSubtitleId) {
        recordTTFT({ type: "delta", content: snapshot.text, request_id: activeTTFT.request_id }, performance.now());
      }
    }
    if (appearing) {
      // A layout flush establishes the start of the inexpensive opacity fade.
      panel.getBoundingClientRect();
    }
    renderInference(elements.dialogueInference, snapshot.turn?.inference);
    panel.dataset.visible = "true";
  } else {
    panel.dataset.visible = "false";
    if (expanded || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      panel.hidden = true;
    } else if (!panel.hidden) {
      subtitleFadeTimer = window.setTimeout(() => {
        panel.hidden = true;
        syncInteractiveRegions();
      }, 180);
    }
  }
  scheduleSubtitleScroll();
  renderCompleteResponse();
  syncInteractiveRegions();
}

function openCompleteResponse() {
  if (!availableReplies().length) return;
  expandedReplyId = subtitles?.snapshot().responseId || availableReplies().at(-1).id;
  elements.responsePanel.hidden = false;
  subtitles?.pause("expanded", true);
  // Hiding a hovered/focused caption does not reliably dispatch leave events.
  subtitles?.pause("hover", false);
  subtitles?.pause("focus", false);
  renderCompleteResponse();
  elements.responseContent.focus({ preventScroll: true });
  syncInteractiveRegions();
}

function closeCompleteResponse() {
  elements.responsePanel.hidden = true;
  subtitles?.pause("hover", false);
  subtitles?.pause("focus", false);
  subtitles?.pause("expanded", false);
  const target = subtitles?.snapshot().visible ? elements.dialogueOpen : elements.input;
  target?.focus({ preventScroll: true });
  syncInteractiveRegions();
}

function beginSubtitle() {
  if (!subtitles || activeSubtitleId !== null) return;
  activeSubtitleId = `reply-${++subtitleSequence}`;
  subtitles.begin(activeSubtitleId, { foreground: true });
}

function finishSubtitle(finalText, turn) {
  if (activeSubtitleId !== null) {
    subtitles?.finish(activeSubtitleId, finalText, turn);
    activeSubtitleId = null;
  }
}

// Kept for native integrations; complete replies use the same reading lifecycle.
function setBubbleText(text, turn) {
  const value = String(text || "");
  if (!value.trim() || !subtitles) return;
  const id = `reply-${++subtitleSequence}`;
  subtitles.begin(id);
  subtitles.append(id, value);
  subtitles.finish(id, undefined, turn);
}

function showBubbleNow() {
  beginSubtitle();
}

function initializeSubtitles() {
  if (!elements.dialoguePanel || !window.AkaneSubtitles) return;
  layoutDialogue();
  subtitles = new window.AkaneSubtitles({ onChange: renderSubtitle });
  window.__akaneSubtitles = subtitles;
  elements.avatarHitbox?.addEventListener("dblclick", openCompleteResponse);
  elements.messageActionButton?.addEventListener("contextmenu", event => {
    event.preventDefault();
    openCompleteResponse();
  });
  window.addEventListener("keydown", event => {
    if (event.altKey && event.key === "ArrowUp") {
      event.preventDefault();
      openCompleteResponse();
    }
  });
  elements.dialogueOpen.addEventListener("keydown", event => {
    if (event.key === "Enter") {
      event.preventDefault();
      openCompleteResponse();
    }
    if (event.key === "ArrowLeft") { event.preventDefault(); subtitles.previous(); }
    if (event.key === "ArrowRight") { event.preventDefault(); subtitles.next(); }
  });
  const viewport = elements.dialogueOpen;
  let previousScrollTop = viewport.scrollTop;
  const manualScroll = upward => {
    stopSubtitleScroll();
    subtitleScrollExpected = null;
    if (upward && viewport.scrollHeight > viewport.clientHeight + 1) subtitles.pause("manual", true);
  };
  viewport.addEventListener("wheel", event => manualScroll(event.deltaY < 0), { passive: true });
  viewport.addEventListener("touchstart", () => manualScroll(true), { passive: true });
  viewport.addEventListener("keydown", event => {
    if (["ArrowUp", "PageUp", "Home"].includes(event.key) || event.key === " " && event.shiftKey) manualScroll(true);
    if (["ArrowDown", "PageDown", "End", " "].includes(event.key)) manualScroll(false);
  });
  viewport.addEventListener("scroll", () => {
    const previous = previousScrollTop;
    previousScrollTop = viewport.scrollTop;
    if (subtitleScrollExpected !== null && Math.abs(viewport.scrollTop - subtitleScrollExpected) <= 1) return;
    if (subtitleAtBottom()) subtitles.pause("manual", false);
    else if (viewport.scrollTop < previous - 1) {
      manualScroll(true);
    }
  }, { passive: true });
  viewport.addEventListener("pointerdown", () => {
    stopSubtitleScroll();
    subtitles.pause("pointer", true);
  });
  window.addEventListener("pointerup", () => subtitles.pause("pointer", false));
  window.addEventListener("pointercancel", () => subtitles.pause("pointer", false));
  elements.responseClose.addEventListener("click", closeCompleteResponse);
  for (const [button, direction] of [[elements.responsePrevious, -1], [elements.responseNext, 1]]) {
    button.addEventListener("click", () => {
      const replies = availableReplies();
      const index = replies.findIndex(reply => reply.id === expandedReplyId);
      expandedReplyId = replies[index + direction]?.id || expandedReplyId;
      elements.responseContent.scrollTop = 0;
      renderCompleteResponse();
    });
  }
  for (const panel of [elements.dialoguePanel, elements.responsePanel]) {
    panel.addEventListener("pointerenter", () => { subtitles.pause("hover", true); syncInteractiveRegions(); });
    panel.addEventListener("pointerleave", () => { subtitles.pause("hover", false); syncInteractiveRegions(); });
    panel.addEventListener("focusin", () => { subtitles.pause("focus", true); syncInteractiveRegions(); });
    panel.addEventListener("focusout", event => {
      if (!panel.contains(event.relatedTarget)) subtitles.pause("focus", false);
      syncInteractiveRegions();
    });
    panel.addEventListener("keydown", event => {
      if (event.key === "Escape") {
        event.preventDefault();
        if (!elements.responsePanel.hidden) closeCompleteResponse();
        else subtitles.dismiss();
      }
    });
  }
  document.addEventListener("selectionchange", () => {
    const selection = window.getSelection();
    const selected = !selection?.isCollapsed && [elements.dialoguePanel, elements.responsePanel]
      .some(panel => panel.contains(selection?.anchorNode) || panel.contains(selection?.focusNode));
    subtitles.pause("selection", Boolean(selected));
  });
  document.addEventListener("visibilitychange", () => {
    subtitles.pause("hidden", document.visibilityState !== "visible");
  });
  if (window.ResizeObserver) {
    const observer = new ResizeObserver(scheduleDialogueLayout);
    observer.observe(elements.composer);
    if (elements.backgroundTasks) observer.observe(elements.backgroundTasks);
    observer.observe(document.querySelector(".shell"));
    observer.observe(elements.dialoguePanel);
    observer.observe(elements.responsePanel);
    observer.observe(elements.dialogueText);
  }
  document.fonts?.ready.then(layoutDialogue);
  void refreshVisibleViewport();
  renderSubtitle(subtitles.snapshot());
}

window.__akaneSetBubbleText = setBubbleText;

window.__akaneStreamEvent = (event) => {
  try {
    handleStreamEvent(event, activeTurn);
  } catch (error) {
    showNotice(
      error?.message ||
        "Could not receive Akane's reply.",
      "error",
    );
  }
};

function escapeHtml(text) {
  return String(text || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderInlineMarkdown(text) {
  const escaped = escapeHtml(text);

  return escaped.replace(
    /\*\*(.+?)\*\*/g,
    "<strong>$1</strong>",
  );
}

function renderMessageBody(text) {
  return renderInlineMarkdown(text).replace(
    /\n/g,
    "<br>",
  );
}

function scrollMessages() {
  if (!elements.messages) {
    return;
  }

  elements.messages.scrollTop =
    elements.messages.scrollHeight;
}

function showNotice(text, tone = "neutral") {
  if (!elements.notice) {
    return;
  }

  if (!text) {
    elements.notice.hidden = true;
    elements.notice.textContent = "";
    elements.notice.dataset.tone = "neutral";
    return;
  }

  elements.notice.hidden = false;
  elements.notice.dataset.tone = tone;
  elements.notice.textContent = text;

  window.clearTimeout(showNotice.timeoutId);

  showNotice.timeoutId = window.setTimeout(
    () => showNotice(""),
    3200,
  );
}

function timestampForMessage(message, index) {
  const key =
    `${index}:${message.role}:${message.content || ""}`;

  if (messageTimestampCache.has(key)) {
    return messageTimestampCache.get(key);
  }

  const now = new Date();

  const seeded = new Date(
    now.getTime() -
      Math.max(
        currentMessages.length - index,
        0,
      ) *
        60000,
  );

  const label = seeded.toLocaleTimeString([], {
    hour: "numeric",
    minute: "2-digit",
  });

  messageTimestampCache.set(key, label);

  return label;
}

function makeBubbleRow(message, index) {
  const row = document.createElement("div");

  row.className =
    `message-row ${
      message.role === "user"
        ? "message-row-user"
        : "message-row-assistant"
    }`;

  if (message.role !== "user") {
    const orb = document.createElement("div");
    orb.className = "assistant-orb";
    orb.setAttribute("aria-hidden", "true");

    const orbCore =
      document.createElement("span");

    orbCore.className = "assistant-orb-core";

    orb.append(orbCore);
    row.append(orb);
  }

  const article =
    document.createElement("article");

  article.className =
    `bubble ${
      message.role === "user"
        ? "bubble-user"
        : "bubble-assistant"
    }`;

  const body = document.createElement("div");
  body.className = "bubble-body";
  body.innerHTML = renderMessageBody(message.content || "");

  const meta = document.createElement("div");
  meta.className = "bubble-meta";
  meta.textContent = timestampForMessage(
    message,
    index,
  );

  if (message.role === "user") {
    const check =
      document.createElement("span");

    check.className = "bubble-check";
    check.textContent = "✓";

    meta.append(check);
  }

  article.append(body, meta);
  if (message.role === "assistant" && message.inference) {
    const details = document.createElement("div");
    details.className = "bubble-meta reply-inference";
    renderInference(details, message.inference);
    article.append(details);
  }
  row.append(article);

  return row;
}

function rememberMessages(messages) {
  currentMessages = Array.isArray(messages)
    ? messages
    : [];

  lastRenderedMessagesKey =
    JSON.stringify(currentMessages);
}

function renderMessages(messages) {
  messages = Array.isArray(messages) ? messages.filter(message =>
    message.role !== "user" || message.content !== LEGACY_AUTOMATIC_DELIVERY_TEXT) : messages;
  const previous = currentMessages.at(-1);
  const initialized = lastRenderedMessagesKey !== "";
  rememberMessages(messages);

  if (subtitles) {
    const latest = currentMessages.at(-1);
    if (initialized && !isSending && latest?.role === "assistant" && latest.content &&
        (latest.id ? latest.id !== previous?.id : previous?.content !== latest.content) &&
        !subtitles.snapshot().replies.some(reply => latest.id ? reply.turn?.id === latest.id : reply.text === latest.content)) {
      setBubbleText(latest.content, latest);
    }
    renderSubtitle(subtitles.snapshot());
    return;
  }

  if (!elements.messages) {
    return;
  }

  if (POPUP_ROLE === "companion") {
    const lastMessage =
      currentMessages[
        currentMessages.length - 1
      ];

    if (
      lastMessage?.role === "assistant" &&
      lastMessage.content
    ) {
      setBubbleText(lastMessage.content, lastMessage);
    }

    return;
  }

  elements.messages.innerHTML = "";

  if (!currentMessages.length) {
    if (elements.emptyState?.content) {
      elements.messages.append(
        elements.emptyState.content.cloneNode(
          true,
        ),
      );
    } else {
      const fallback =
        document.createElement("div");

      fallback.className = "empty-state";

      elements.messages.append(fallback);
    }

    return;
  }

  const fragment =
    document.createDocumentFragment();

  currentMessages.forEach(
    (message, index) => {
      fragment.append(
        makeBubbleRow(message, index),
      );
    },
  );

  elements.messages.append(fragment);
  scrollMessages();
}

function updateStreamingAssistant(
  assistantText,
  userMessage,
) {
  const lastMessage =
    currentMessages[
      currentMessages.length - 1
    ];

  if (lastMessage?.role === "assistant") {
    lastMessage.content = assistantText;
  } else {
    if (!currentMessages.length && userMessage) {
      currentMessages.push({
        role: "user",
        content: userMessage,
      });
    }

    currentMessages.push({
      role: "assistant",
      content: assistantText,
    });
  }

  if (subtitles) {
    renderCompleteResponse();
    return;
  }
  if (POPUP_ROLE === "companion") return;

  const row = elements.messages?.lastElementChild;
  const body = row?.classList.contains(
    "message-row-assistant",
  )
    ? row.querySelector(".bubble-body")
    : null;

  if (!body) {
    renderMessages(currentMessages);
    return;
  }

  body.innerHTML = renderMessageBody(
    assistantText,
  );
  scrollMessages();
}

function upsertStreamingMessages(
  userText,
  assistantText = "",
) {
  const next = [
    ...currentMessages,
    {
      role: "user",
      content: userText,
    },
    {
      role: "assistant",
      content: assistantText,
    },
  ];

  renderMessages(next);
}

function autosizeInput() {
  if (!elements.input) {
    return;
  }

  elements.input.style.height = "0px";

  elements.input.style.height =
    `${Math.min(
      elements.input.scrollHeight,
      120,
    )}px`;
}

function setSendingState(sending) {
  isSending = sending;

  if (elements.send) {
    elements.send.disabled = sending;
  }
  renderBackgroundTasks();
}

async function saveTaskReply(generationId) {
  if (!generationId || generationId !== pendingCommitGenerationId || isSending || retryingCommit) return;
  retryingCommit = true;
  ++stateRequestSequence;
  renderBackgroundTasks();
  try {
    const response = await apiFetch("/api/chat/retry-commit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSION_ID, generation_id: generationId }),
    });
    const payload = await response.json();
    if (isQuitting || generationId !== pendingCommitGenerationId) return;
    if (!response.ok || !Array.isArray(payload.turns)) {
      throw new Error(payload.error || "Could not save the reply.");
    }
    pendingCommitGenerationId = payload.pending_commit || "";
    lastKnownStateVersion = Number(payload.revision || 0);
    renderMessages(payload.turns);
    void backgroundTasks.refresh();
  } finally {
    retryingCommit = false;
    renderBackgroundTasks();
  }
}

function renderBackgroundTasks() {
  const panel = elements.backgroundTasks;
  if (!panel) return;
  const worker = backgroundTasks.indicator();
  let state = pendingCommitGenerationId ? { label: "Save pending", warning: true } : worker;
  let tone = state?.warning ? "warning" : "worker";
  if (POPUP_ROLE === "companion") {
    const live = backgroundTasks.live;
    const replying = isSending || Boolean(backgroundTasks.worker?.delivering_task) ||
      Boolean(backgroundTasks.worker?.foreground_busy);
    if (!state?.warning && aetherConnection === "offline" && !isSending) {
      state = { label: "Offline" };
      tone = "offline";
    } else if (!state?.warning && replying) {
      state = { label: live ? "L1 + L2" : "Replying", detail: live ? `L1 replying; L2 ${worker?.label || "working"}` : "L1 generating a response" };
      tone = "replying";
    } else if (!state?.warning && live) {
      state = { label: "L2 working", detail: [worker?.label, worker?.detail].filter(Boolean).join(" · ") };
      tone = "worker";
    } else if (!state && aetherConnection !== "ready") {
      state = { label: aetherConnection === "offline" ? "Offline" : "Connecting" };
      tone = aetherConnection === "offline" ? "offline" : "waiting";
    } else if (!state) {
      state = { label: "Ready" };
      tone = "ready";
    }
  } else {
    tone = state?.warning ? "warning" : "active";
  }
  const prior = panel.lastElementChild;
  if (prior && state?.warning && state.detail && prior.title === `${state.label}. ${state.detail}`) return;
  panel.hidden = !state;
  panel.replaceChildren();
  if (state) {
    panel.title = state.detail || state.label;
    panel.dataset.tone = tone;
    const dot = document.createElement("span");
    dot.className = "background-status-dot";
    dot.setAttribute("aria-hidden", "true");
    const status = document.createElement("span");
    status.className = "background-status-text";
    status.setAttribute("role", "status");
    if (state.detail) status.setAttribute("aria-label", `${state.label}. ${state.detail}`);
    status.textContent = state.label;
    if (state.warning && state.detail) {
      status.tabIndex = 0;
      status.title = `${state.label}. ${state.detail}`;
      document.getElementById("analysisTooltip").textContent = status.title;
    }
    panel.append(dot, status);
    if (pendingCommitGenerationId) {
      const save = document.createElement("button");
      save.type = "button";
      save.textContent = "Retry save";
      save.disabled = isSending || retryingCommit;
      save.addEventListener("click", () => void saveTaskReply(pendingCommitGenerationId).catch(error =>
        showNotice(error?.message || "Could not save the reply.", "error")));
      panel.append(save);
    }
  }
  syncInteractiveRegions();
}

async function fetchState() {
  const payload = await loadStatePayload();
  if (!payload) return;

  renderMessages(payload.messages);

  lastKnownStateVersion = Number(
    payload.version || 0,
  );

}

async function loadStatePayload(
  includeMessages = true,
) {
  const sequence = ++stateRequestSequence;
  let payload;
  if (POPUP_ROLE === "companion" && window.pywebview?.api?.chat_state) {
    payload = await window.pywebview.api.chat_state(SESSION_ID, includeMessages);
  } else {
    const response = await apiFetch(
      `/api/state?session_id=${encodeURIComponent(SESSION_ID)}&include_messages=${includeMessages ? "1" : "0"}`,
      { cache: "no-store" },
    );
    if (!response.ok) throw new Error("Could not load chat state.");
    payload = await response.json();
  }
  if (!payload || payload.error || (includeMessages && !Array.isArray(payload.messages))) {
    throw new Error(payload?.error || "Could not load chat state.");
  }
  if (sequence !== stateRequestSequence || isSending || retryingCommit) return null;
  const previousScope = backgroundTasks.scope;
  const epoch = payload.background_tasks?.runtime_epoch;
  backgroundTasks.configure(payload.session_id, epoch);
  const pending = payload.pending_commit || "";
  const statusChanged = aetherConnection !== "ready" || pending !== pendingCommitGenerationId;
  aetherConnection = "ready";
  pendingCommitGenerationId = pending;
  if (statusChanged) renderBackgroundTasks();
  if (backgroundTasks.scope && backgroundTasks.scope === previousScope
      && Number(payload.version || 0) !== lastKnownStateVersion) void backgroundTasks.refresh();
  return payload;
}

function postPopupChat(path, message, options = {}) {
  return apiFetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      session_id: SESSION_ID,
      source: "popup",
      ...options,
    }),
  });
}

function popupChatError(payload) {
  return new Error(payload.error || payload.detail || "Something went wrong.");
}

async function sendMessage(message, draft) {
  const traceId = message.startsWith("/") ? "" : beginTTFT();
  preservePreview = false;

  if (message.startsWith("/")) {
    return sendCommand(message);
  }

  const requestId = traceId || window.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`;
  window.akaneVoice?.stop();
  window.akaneMouth?.stop();
  window.akaneVoice?.unlock();
  const turn = { message, draft, requestId, generationId: "", cancelOnStart: false };
  activeTurn = turn;
  ++stateRequestSequence;
  setSendingState(true);

  streamingAssistantText = "";

  if (
    window.pywebview?.api
      ?.send_message_stream
  ) {
    try {
      const bridge = window.pywebview.api;
      if (SESSION_ID !== "popup") {
        await bridge.send_message_stream(message, requestId, Boolean(traceId), null, SESSION_ID);
      } else {
        await bridge.send_message_stream(message, requestId, Boolean(traceId));
      }
    } catch (error) {
      if (activeTurn !== turn) return;
      showNotice(
        error?.message ||
          "Could not start streaming.",
        "error",
      );

      finishActiveTurn(turn);
    }

    return;
  }

  try {
    const response = await postPopupChat("/api/chat/stream", message, {
      request_id: requestId,
      trace_ttft: Boolean(traceId),
    });

    if (!response.ok) {
      let payload;
      try {
        payload = await response.json();
      } catch {
        payload = {};
      }
      throw popupChatError(payload);
    }

    const reader =
      response.body?.getReader();

    if (!reader) {
      throw new Error(
        "Streaming is unavailable.",
      );
    }

    const decoder = new TextDecoder();
    let buffer = "";
    try {
      while (true) {
        const {
          value,
          done,
        } = await reader.read();

        buffer += decoder.decode(value, {
          stream: !done,
        });

        let newlineIndex =
          buffer.indexOf("\n");

        while (newlineIndex !== -1) {
          const line = buffer
            .slice(0, newlineIndex)
            .trim();

          buffer = buffer.slice(
            newlineIndex + 1,
          );

          if (line) {
            handleStreamEvent(JSON.parse(line), turn);
          }

          newlineIndex =
            buffer.indexOf("\n");
        }
        if (done) {
          break;
        }
      }

      const finalLine = buffer.trim();

      if (finalLine) {
        handleStreamEvent(JSON.parse(finalLine), turn);
      }
      if (activeTurn === turn) throw new Error("The reply connection closed before completion.");
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  } catch (error) {
    if (activeTurn === turn) throw error;
  } finally {
    finishActiveTurn(turn);
  }
}

async function sendCommand(message) {
  setSendingState(true);

  try {
    let payload;
    if (window.pywebview?.api?.send_command) {
      payload = await window.pywebview.api.send_command(message, SESSION_ID);
    } else {
      const response = await postPopupChat("/api/chat", message);
      payload = await response.json();
      if (!response.ok) throw popupChatError(payload);
    }

    if (Array.isArray(payload.messages)) {
      renderMessages(payload.messages);
    }

    if (payload.notice) {
      showNotice(payload.notice);
    }

    if (!payload.ephemeral) {
      preservePreview = false;
      await refreshStatus();
    } else {
      preservePreview = true;
    }

    return payload;
  } finally {
    setSendingState(false);
  }
}

function finishActiveTurn(turn) {
  if (activeTurn !== turn) return;
  activeTurn = null;
  if (!turn.completed) window.akaneVoice?.stop();
  if (turn.completed && window.akaneVoice?.afterPlayback) {
    window.akaneVoice.afterPlayback(() => window.akaneMouth?.stop());
  } else {
    window.akaneMouth?.stop();
  }
  finishSubtitle();
  setSendingState(false);
}

function handleStreamEvent(event, turn) {
  if (isQuitting || !turn || activeTurn !== turn || event.request_id !== turn.requestId) return;
  const generationId = event.generation_id || "";
  if (event.type === "start") {
    if (!generationId || turn.generationId) return;
    turn.generationId = generationId;
    if (elements.input && elements.input.value === turn.draft) {
      elements.input.value = "";
      autosizeInput();
    }
    if (turn.cancelOnStart) void cancelReply(turn);
  } else if (generationId !== turn.generationId || (!generationId && event.type !== "error")) {
    return;
  }
  if (event.type === "audio") {
    if (!turn.mouthMuted) window.akaneVoice?.play(event.pcm, event.rate);
    return;
  }
  if (event.type === "done") turn.completed = true;
  try {
    if (event.type === "delta" && !turn.mouthMuted) window.akaneMouth?.push(event.content);
    presentStreamEvent(event, turn.message);
  } finally {
    if (["done", "error", "cancelled"].includes(event.type)) finishActiveTurn(turn);
  }
}

function presentStreamEvent(event, userMessage) {
  const receivedAt = activeTTFT ? performance.now() : 0;
  if (event.type !== "delta") {
    recordTTFT(event, receivedAt);
  }
  if (event.type === "start") {
    streamingAssistantText = "";
    beginSubtitle();

    if (Array.isArray(event.messages)) {
      renderMessages([
        ...event.messages,
        {
          role: "assistant",
          content: "",
        },
      ]);
    } else {
      upsertStreamingMessages(userMessage);
    }

    return;
  }

  if (event.type === "delta") {
    const incoming = String(
      event.content || "",
    );

    if (!incoming) {
      return;
    }

    showBubbleNow();

    streamingAssistantText += incoming;
    subtitles?.append(activeSubtitleId, incoming);
    updateStreamingAssistant(
      streamingAssistantText,
      userMessage,
    );
    recordTTFT(event, receivedAt);

    return;
  }

  if (event.type === "done") {
    if (event.task) {
      backgroundTasks.receipt(event.task);
      void backgroundTasks.refresh();
    }

    // Store final history without replacing the subtitle being read.
    if (Array.isArray(event.messages)) {
      if (POPUP_ROLE === "companion") {
        rememberMessages(event.messages);
      } else {
        renderMessages(event.messages);
      }
    } else if (event.reply) {
      const finalizedAssistantText = String(
        event.reply,
      );

      const next = [...currentMessages];

      const lastMessage =
        next[next.length - 1];

      const assistant = { id: event.generation_id, role: "assistant",
        content: finalizedAssistantText, inference: event.inference };
      if (lastMessage?.role === "assistant") next[next.length - 1] = assistant;
      else next.push(assistant);

      if (POPUP_ROLE === "companion") {
        rememberMessages(next);
      } else {
        renderMessages(next);
      }
    }

    // Only the visible reply is queued; history and semantic sidecars never enter playback.
    const finalReply = event.reply || (Array.isArray(event.messages)
      ? event.messages.at(-1)?.role === "assistant" && event.messages.at(-1).content : "");
    finishSubtitle(finalReply || streamingAssistantText, event.generation_id && {
      id: event.generation_id, inference: event.inference,
    });

    return;
  }

  if (event.type === "error") {
    if (event.retry_commit && event.generation_id) {
      pendingCommitGenerationId = event.generation_id;
    }
    if (backgroundTasks.scope) void backgroundTasks.refresh();
    finishSubtitle();
    streamingAssistantText = "";

    showNotice(
      event.error ||
        event.detail ||
      "Streaming failed.",
      event.retry_input ? "neutral" : "error",
    );
    return;
  }

  if (event.type === "cancelled") {
    finishSubtitle();
    streamingAssistantText = "";
  }
}

async function refreshStatus() {
  if (isQuitting || isSending || retryingCommit) {
    return;
  }

  void refreshMemoryReview();
  try {
    const payload =
      await loadStatePayload(false);
    if (!payload) return;

    const nextVersion = Number(
      payload.version || 0,
    );

    if (
      !preservePreview &&
      nextVersion !== lastKnownStateVersion
    ) {
      const fullPayload =
        await loadStatePayload(true);
      if (!fullPayload) return;

      lastKnownStateVersion = Number(
        fullPayload.version ||
          nextVersion,
      );

      const nextMessages =
        Array.isArray(
          fullPayload.messages,
        )
          ? fullPayload.messages
          : [];

      const nextMessagesKey =
        JSON.stringify(nextMessages);

      if (
        nextMessagesKey !==
        lastRenderedMessagesKey
      ) {
        renderMessages(nextMessages);
      }

      return;
    }

    lastKnownStateVersion =
      nextVersion;

  } catch {
    if (aetherConnection !== "offline") {
      aetherConnection = "offline";
      renderBackgroundTasks();
    }
    return;
  }
}

async function handleComposerSubmit(event) {
  event.preventDefault();
  if (isQuitting) {
    return;
  }

  const draft = elements.input?.value || "";
  const message = draft.trim();

  if (!message || isSending || retryingCommit) {
    return;
  }

  if (message.startsWith("/")) {
    elements.input.value = "";
    autosizeInput();
  }

  try {
    await sendMessage(message, draft);
  } catch (error) {
    showNotice(
      error?.message ||
        "Could not send message.",
      "error",
    );
  } finally {
    focusComposerInput();
  }
}

elements.composer?.addEventListener(
  "submit",
  handleComposerSubmit,
);

async function cancelReply(turn) {
  if (!turn || turn !== activeTurn) return;
  turn.mouthMuted = true;
  window.akaneVoice?.stop();
  window.akaneMouth?.stop();
  if (!turn.generationId) {
    turn.cancelOnStart = true;
    return;
  }
  try {
    if (usesLocalTaskBridge() && window.pywebview?.api?.cancel_reply) {
      checkedTaskBridgePayload(await callTaskBridge(
        "cancel_reply", SESSION_ID, turn.requestId, turn.generationId,
      ));
      return;
    }
    const response = await apiFetch("/api/chat/cancel", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSION_ID, request_id: turn.requestId, generation_id: turn.generationId }),
    });
    if (!response.ok) throw new Error("Could not cancel the reply.");
  } catch (error) {
    if (activeTurn === turn) {
      // Escape owns local playback even if the server cannot cancel generation.
      showNotice(error.message, "error");
    }
  }
}

window.addEventListener("keydown", event => {
  if (event.key !== "Escape" || event.defaultPrevented) return;
  if (!activeTurn) {
    window.akaneVoice?.stop();
    window.akaneMouth?.stop();
    return;
  }
  event.preventDefault();
  void cancelReply(activeTurn);
});

elements.input?.addEventListener("input", autosizeInput);
for (const type of ["pointerdown", "mousedown", "focus"]) {
  elements.input?.addEventListener(type, () => {
    if (isSending) return;
    if (type !== "mousedown" && elements.send) elements.send.disabled = false;
    if (type !== "focus") focusComposerInput();
  });
}
elements.send?.addEventListener("click", event => {
  if (!elements.composer) void handleComposerSubmit(event);
});
elements.minimizeButton?.addEventListener("click", () => void callWindowApi("minimize_window"));

elements.closeButton?.addEventListener(
  "click",
  async () => {
    if (isQuitting) {
      return;
    }
    isQuitting = true;
    backgroundTasks.stop();
    elements.closeButton.disabled = true;
    elements.closeButton.setAttribute(
      "aria-disabled",
      "true",
    );
    clearBubbleHideTimer();
    subtitles?.destroy();
    stopSubtitleScroll();
    for (const controller of activeFetchControllers) {
      controller.abort();
    }
    activeFetchControllers.clear();
    if (refreshStatusIntervalId !== null) {
      window.clearInterval(
        refreshStatusIntervalId,
      );
      refreshStatusIntervalId = null;
    }
    window.akaneVoice?.stop();
    window.akaneMouth?.stop();
    window.speechSynthesis?.cancel?.();
    try {
      await window.pywebview?.api
        ?.close_window?.();
    } catch {
      // Native teardown can dispose the bridge before its promise settles.
    }
  },
);

elements.messageActionButton?.addEventListener("click", () => void callWindowApi("toggle_composer"));

elements.input?.addEventListener(
  "keydown",
  (event) => {
    if (
      event.key !== "Enter" ||
      event.shiftKey
    ) {
      return;
    }

    event.preventDefault();

    if (
      elements.composer
        ?.requestSubmit
    ) {
      elements.composer.requestSubmit();
    } else if (elements.composer) {
      elements.composer.dispatchEvent(
        new Event("submit", {
          cancelable: true,
          bubbles: true,
        }),
      );
    } else {
      void handleComposerSubmit(event);
    }
  },
);

let memoryPanelVisible = false;

function syncInteractiveRegions() {
  if (
    isQuitting ||
    POPUP_ROLE !== "companion" ||
    !window.pywebview?.api
      ?.update_interactive_regions
  ) {
    return;
  }

  const captionVisible = elements.dialoguePanel?.dataset.visible === "true";
  const dockVisible = elements.actionDock && getComputedStyle(elements.actionDock).pointerEvents !== "none";
  const interactiveElements = [
    captionVisible ? elements.dialoguePanel : null,
    captionVisible ? elements.dialogueToolbar : null,
    elements.responsePanel,
    elements.avatarHitbox,
    dockVisible ? elements.actionDock : null,
    elements.composer,
    elements.backgroundTasks,
    elements.memoryPanel,
    elements.runtimeSettings,
  ];
  const clippedRect = (element) => {
    if (!element || element.hidden || element.closest?.("[hidden]")) return null;
    const style = getComputedStyle(element);
    if (style.display === "none" || style.visibility === "hidden") return null;
    const rect = element.getBoundingClientRect();
    const left = Math.max(0, rect.left);
    const top = Math.max(0, rect.top);
    const right = Math.min(
      window.innerWidth,
      rect.right,
    );
    const bottom = Math.min(
      window.innerHeight,
      element === elements.dialogueToolbar
        ? Math.max(rect.bottom, elements.dialoguePanel.getBoundingClientRect().top)
        : rect.bottom,
    );

    if (right <= left || bottom <= top) {
      return null;
    }

    return {
      x: left,
      y: top,
      width: right - left,
      height: bottom - top,
    };
  };
  const interactiveRegions =
    interactiveElements
      .map((element) => clippedRect(element))
      .filter(Boolean);
  const key = JSON.stringify(interactiveRegions);
  if (key === lastInteractiveRegionsKey) return;
  lastInteractiveRegionsKey = key;
  // Streaming words usually leave these rectangles unchanged. Avoid crossing
  // the native bridge again until the actual interactive geometry changes.
  window.pywebview.api.update_interactive_regions(interactiveRegions, [])?.catch?.(() => {
    if (lastInteractiveRegionsKey === key) lastInteractiveRegionsKey = "";
  });
}

const memoryPath = `/api/memory?session_id=${encodeURIComponent(SESSION_ID)}`;
let memoryPanelVisit = 0;
let lastMemoryReviewCheck = -Infinity;
let memoryUpdatePending = false;

function showPendingMemoryCount(count) {
  if (!Number.isInteger(count) || !elements.memoryActionButton) return;
  const message = count === 1 ? "1 suggestion to review" : `${count} suggestions to review`;
  elements.memoryActionButton.toggleAttribute("data-pending", count > 0);
  elements.memoryActionButton.title = count ? message : "Review memories";
  document.getElementById("memoryReviewStatus").textContent = count ? message : "";
}

async function memoryRequest(method, path, data) {
  if (POPUP_ROLE === "companion" && window.pywebview?.api?.memory_request) {
    const result = await window.pywebview.api.memory_request(method, path, data ?? null);
    if (result.error) throw new Error(result.error);
    return result;
  }
  const response = await apiFetch(path, {
    method, cache: "no-store",
    ...(data ? { headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) } : {}),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Could not update memory.");
  return result;
}

async function refreshMemoryReview() {
  const checkedAt = performance.now();
  if (isQuitting || (POPUP_ROLE !== "companion" && document.hidden)
      || checkedAt - lastMemoryReviewCheck < 15000) return;
  lastMemoryReviewCheck = checkedAt;
  try {
    const result = await memoryRequest("GET", "/api/memory/proposals");
    if (lastMemoryReviewCheck === checkedAt) showPendingMemoryCount(result.pending);
  } catch {
    // The memory panel reports errors when opened.
  }
}

async function openMemoryPanel() {
  if (!elements.memoryPanel || !elements.memoryContent || memoryPanelVisible) return;

  const visit = ++memoryPanelVisit;
  memoryPanelVisible = true;
  elements.memoryPanel.hidden = false;
  elements.memoryActionButton?.setAttribute("aria-expanded", "true");
  elements.memoryCloseBtn?.focus();
  syncInteractiveRegions();
  elements.memoryContent.innerHTML = '<div class="memory-loading">Loading memory...</div>';
  try {
    const memory = await memoryRequest("GET", memoryPath);
    if (!memoryPanelVisible || visit !== memoryPanelVisit) return;
    if (Array.isArray(memory.source_turns)) {
      renderManagedMemory(memory);
    } else {
      elements.memoryContent.innerHTML = formatMemoryForDisplay(memory);
    }
  } catch {
    if (memoryPanelVisible && visit === memoryPanelVisit) elements.memoryContent.textContent = "Could not load memory.";
  }
}

function renderManagedMemory(memory, { searchTerm = "", memoryType = "", notice = "" } = {}) {
  const panel = elements.memoryContent;
  panel.replaceChildren();
  lastMemoryReviewCheck = performance.now();
  showPendingMemoryCount(memory.proposals?.length);
  const tag = (name, value) => {
    const node = document.createElement(name);
    if (value !== undefined) node.textContent = value;
    return node;
  };
  const field = (parent, label, node) => {
    const container = tag("label", label);
    node.setAttribute("aria-label", label);
    container.append(node);
    parent.append(container);
    return node;
  };
  const options = (rows) => {
    const select = tag("select");
    for (const [value, label] of rows) {
      const option = tag("option", label);
      option.value = value;
      select.append(option);
    }
    return select;
  };
  const feedback = tag("p", notice);
  feedback.className = "memory-feedback";
  feedback.setAttribute("role", "status");
  feedback.tabIndex = -1;
  feedback.hidden = !notice;
  panel.append(feedback);
  const search = tag("input");
  search.type = "search";
  search.placeholder = "Search approved memories";
  search.setAttribute("aria-label", "Search approved memories");
  search.value = searchTerm;
  const filter = options([["", "All types"], ["episode", "Episodic"], ["semantic", "Semantic"], ["legacy", "Approved quotes"]]);
  filter.setAttribute("aria-label", "Filter by memory type");
  filter.value = memoryType;
  const buttonIn = (parent, label, run) => {
    const button = tag("button", label);
    button.type = "button";
    button.addEventListener("click", run);
    parent.append(button);
    return button;
  };
  const action = (parent, label, notice, method, path, body) => buttonIn(parent, label, async event => {
    if (memoryUpdatePending) return;
    const button = event.currentTarget;
    const visit = memoryPanelVisit;
    memoryUpdatePending = true;
    button.disabled = true;
    try {
      const result = await memoryRequest(method, typeof path === "function" ? path() : path, body?.());
      if (Array.isArray(result.proposals)) {
        lastMemoryReviewCheck = performance.now();
        showPendingMemoryCount(result.proposals.length);
      }
      const view = visit === memoryPanelVisit ? { searchTerm: search.value, memoryType: filter.value } : {};
      if (memoryPanelVisible) {
        const refresh = ++memoryPanelVisit;
        try {
          const refreshed = await memoryRequest("GET", memoryPath);
          if (memoryPanelVisible && refresh === memoryPanelVisit) renderManagedMemory(refreshed, { ...view, notice });
        } catch {
          if (memoryPanelVisible && refresh === memoryPanelVisit) {
            panel.textContent = `${notice} Reopen Memory to refresh the list.`;
          }
        }
      }
    } catch (error) {
      feedback.hidden = false;
      feedback.textContent = error.message;
      feedback.focus();
    } finally {
      button.disabled = false;
      memoryUpdatePending = false;
    }
  });
  const title = (value) => {
    const heading = tag("h4", value);
    heading.className = "memory-section-title";
    return heading;
  };

  const detailFields = (parent, initial) => {
    const kind = field(parent, "Memory type", options([
      ["semantic", "Semantic · fact or preference"], ["episode", "Episodic · event or discussion"],
    ]));
    const framing = field(parent, "Framing", options([
      ["statement", "Statement"], ["discussion", "Discussion"], ["imagined", "Imagined"],
      ["planned", "Plan"], ["reported", "Reported event"], ["cancelled", "Cancelled plan"],
    ]));
    const defaultFraming = () => kind.value === "episode" ? "discussion" : "statement";
    kind.addEventListener("change", () => { framing.value = defaultFraming(); });
    const date = field(parent, "Event date, if known", tag("input"));
    date.type = "date";
    const topics = field(parent, "Search topics, comma separated", tag("input"));
    topics.maxLength = 245;
    const load = (details) => {
      kind.value = details?.kind || "semantic";
      framing.value = details?.framing || defaultFraming();
      date.value = details?.event_date || "";
      topics.value = details?.topics?.join(", ") || "";
    };
    load(initial);
    return { load, read: () => ({
      kind: kind.value, framing: framing.value, event_date: date.value || null,
      topics: topics.value.split(",").map(value => value.trim()).filter(Boolean),
    }) };
  };

  const disclosure = tag("details");
  disclosure.className = "memory-editor";
  const summary = tag("summary", "Save from this conversation");
  const editor = tag("div");
  editor.className = "memory-fields";
  disclosure.append(summary, editor);
  const sources = memory.source_turns.slice().reverse();
  const select = field(editor, "Source statement", options([
    ["", "Choose a statement"],
    ...sources.map(turn => [turn.id, turn.content.replace(/\s+/g, " ").slice(0, 96)]),
  ]));
  const quote = field(editor, "Exact quote", tag("textarea"));
  quote.rows = 3;
  const fields = detailFields(editor, null);
  const previous = tag("p");
  previous.className = "memory-feedback";
  const relationship = field(editor, "Update type", options([
    ["correction", "Correct an error"], ["change", "Record a change over time"],
  ]));
  let target = null;
  const proposal = () => {
    if (!select.value || !quote.value.trim()) throw new Error("Choose an exact quote from a source statement.");
    const details = fields.read();
    if (target) details.relationship = relationship.value;
    return { session_id: SESSION_ID, source_turn_id: select.value, text: quote.value, details, confirmed: true };
  };
  const save = action(editor, "Save and approve", "Memory saved.", "POST", "/api/memory", proposal);
  const stage = Array.isArray(memory.proposals)
    ? action(editor, "Add to review", "Review list refreshed.", "POST", "/api/memory/proposals", proposal)
    : null;
  const saveUpdate = action(editor, "Save update", "Memory updated.", "PATCH",
    () => `/api/memory/${encodeURIComponent(target.id)}`, proposal);
  const cancel = buttonIn(editor, "Cancel update", () => edit(null));
  editor.prepend(previous);
  const updateButtons = () => {
    for (const button of [save, stage, saveUpdate]) {
      if (button) button.disabled = !select.value;
    }
  };
  select.addEventListener("change", () => {
    quote.value = sources.find(turn => turn.id === select.value)?.content || "";
    updateButtons();
  });
  function edit(record) {
    target = record;
    summary.textContent = record ? "Update approved memory" : "Save from this conversation";
    previous.hidden = !record;
    previous.textContent = record ? record.text || record.content : "";
    select.value = quote.value = "";
    fields.load({ kind: record?.details?.kind });
    relationship.value = "correction";
    save.hidden = Boolean(record);
    if (stage) stage.hidden = Boolean(record);
    saveUpdate.hidden = cancel.hidden = relationship.parentElement.hidden = !record;
    updateButtons();
    if (record) {
      disclosure.open = true;
      select.focus();
    }
  }
  edit(null);
  if (!sources.length) editor.prepend(tag("p", "Say something in this conversation to choose a source."));

  const memoryCard = (record, pending) => {
    const item = tag("section");
    item.className = "memory-item";
    const details = record.details;
    const label = details ? [details.kind === "episode" ? "Episodic" : "Semantic", details.framing,
      details.event_date, details.relationship].filter(Boolean).join(" · ") : "Approved quote";
    item.append(tag("strong", label), tag("p", record.text || record.content));
    if (record.source) {
      const evidence = tag("details");
      evidence.className = "memory-source";
      evidence.append(tag("summary", record.source.session_id === memory.session_id ? "Source in this conversation" : "Source in an earlier conversation"),
        tag("div", `Recorded ${new Date(record.source.recorded_at).toLocaleString()}`),
        tag("div", `Conversation ${record.source.session_id}`), tag("div", `Turn ${record.source.turn_id}`));
      item.append(evidence);
    }
    if (details?.topics?.length) {
      const list = tag("small", details.topics.join(", "));
      list.className = "memory-source";
      item.append(list);
    }
    const id = encodeURIComponent(record.id);
    if (pending) {
      const origin = tag("small", record.origin === "maintenance" ? "Suggested from conversation" : "Selected for review");
      origin.className = "memory-source";
      const editDetails = tag("details");
      editDetails.className = "memory-editor";
      const editFields = tag("div");
      editFields.className = "memory-fields";
      editDetails.append(tag("summary", "Edit details"), editFields);
      const fields = detailFields(editFields, details);
      const defaults = JSON.stringify(fields.read());
      item.append(origin, editDetails);
      action(item, "Approve", "Memory approved.", "POST", `/api/memory/proposals/${id}/approve`, () => {
        const edited = fields.read();
        return { confirmed: true, ...(JSON.stringify(edited) !== defaults ? { details: edited } : {}) };
      });
      action(item, "Reject", "Suggestion dismissed.", "DELETE", `/api/memory/proposals/${id}`);
    } else {
      buttonIn(item, "Correct or update", () => edit(record)).disabled = !sources.length;
      action(item, "Remove", "Memory removed.", "DELETE", `/api/memory/${id}`);
    }
    return item;
  };

  if (memory.proposals?.length) {
    panel.append(title(`Pending review (${memory.proposals.length})`));
    for (const draft of memory.proposals) panel.append(memoryCard(draft, true));
  }

  panel.append(disclosure, title("Approved memories"));
  const browse = tag("div");
  panel.append(search, filter, browse);
  const refresh = () => {
    const needle = search.value.trim().toLowerCase();
    const rows = memory.facts.filter(record => {
      const detail = record.details;
      return (!filter.value || filter.value === (detail?.kind || "legacy"))
        && [record.content, detail?.framing, detail?.event_date, ...(detail?.topics || [])]
          .some(value => typeof value === "string" && value.toLowerCase().includes(needle));
    });
    browse.replaceChildren(...(rows.length ? rows.map(record => memoryCard(record, false)) :
      [tag("p", "No approved memories match.")]));
  };
  search.addEventListener("input", refresh);
  filter.addEventListener("change", refresh);
  refresh();
  if (memory.facts.length) action(panel, "Clear stored memories", "Stored memories cleared.", "DELETE", "/api/memory");
  if (notice) feedback.focus();
  syncInteractiveRegions();
}

function closeMemoryPanel() {
  if (
    !elements.memoryPanel ||
    !memoryPanelVisible
  ) {
    return;
  }

  memoryPanelVisible = false;
  const focusInside = elements.memoryPanel.contains(document.activeElement);
  elements.memoryPanel.hidden = true;
  elements.memoryActionButton?.setAttribute("aria-expanded", "false");
  if (focusInside) elements.memoryActionButton?.focus();
  syncInteractiveRegions();
}

function toggleMemoryPanel() {
  if (memoryPanelVisible) {
    closeMemoryPanel();
  } else {
    void openMemoryPanel();
  }
}

async function boot() {
  document.body.dataset.popupRole =
    POPUP_ROLE;

  document.documentElement.dataset.popupRole =
    POPUP_ROLE;

  initializeSubtitles();
  renderBackgroundTasks();
  autosizeInput();
  focusComposerInput();
  syncInteractiveRegions();
  elements.characterArt?.addEventListener(
    "load",
    syncInteractiveRegions,
  );

  const syncDockRegions = () => {
    window.requestAnimationFrame(
      syncInteractiveRegions,
    );
    window.setTimeout(
      syncInteractiveRegions,
      220,
    );
  };

  // In companion mode only the actual avatar hitbox or revealed dock
  // should wake the controls, not an overlapping dialogue or composer.
  document.addEventListener("pointermove", event => {
    const contains = (element) => {
      const rect = element?.getBoundingClientRect();
      return rect && event.clientX >= rect.left && event.clientX <= rect.right &&
        event.clientY >= rect.top && event.clientY <= rect.bottom;
    };
    const visible = POPUP_ROLE === "companion"
      ? Boolean(elements.avatarHitbox?.contains(event.target) ||
          elements.actionDock?.contains(event.target))
      : contains(elements.actionDock);
    const value = visible ? "true" : "false";
    if (elements.actionDock && elements.actionDock.dataset.visible !== value) {
      elements.actionDock.dataset.visible = value;
      syncInteractiveRegions();
    }
  });
  document.addEventListener("pointerleave", () => {
    if (elements.actionDock) elements.actionDock.dataset.visible = "false";
    syncInteractiveRegions();
  });

  for (const element of [
    elements.avatarHitbox,
    elements.actionDock,
  ]) {
    element?.addEventListener(
      "pointerenter",
      syncDockRegions,
    );
    element?.addEventListener(
      "pointerleave",
      syncDockRegions,
    );
    element?.addEventListener("focusin", syncDockRegions);
    element?.addEventListener("focusout", syncDockRegions);
  }

  elements.memoryActionButton
    ?.addEventListener(
      "click",
      (event) => {
        event.stopPropagation();
        toggleMemoryPanel();
      },
    );

  elements.memoryCloseBtn
    ?.addEventListener(
      "click",
      (event) => {
        event.stopPropagation();
        closeMemoryPanel();
      },
    );

  elements.memoryPanel?.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      event.stopPropagation();
      closeMemoryPanel();
    }
  });

  elements.memoryPanel
    ?.addEventListener(
      "click",
      (event) => {
        if (
          event.target ===
          elements.memoryPanel
        ) {
          closeMemoryPanel();
        }
      },
    );

  await initializeRequestHeaders();
  if (isQuitting) {
    return;
  }
  void refreshMemoryReview();
  mountRuntimeSettings({
    async request(data) {
      if (POPUP_ROLE === "companion" && window.pywebview?.api?.runtime_preferences) {
        return window.pywebview.api.runtime_preferences(data ?? null);
      }
      const options = { cache: "no-store", headers: { "X-Akane-Settings": "1" } };
      if (data) {
        options.method = "POST";
        options.headers["Content-Type"] = "application/json";
        options.body = JSON.stringify(data);
      }
      return (await apiFetch("/api/runtime-settings", options)).json();
    },
    async health() {
      if (POPUP_ROLE === "companion" && window.pywebview?.api?.runtime_health) {
        return callTaskBridge("runtime_health");
      }
      return apiFetch("/health", { cache: "no-store" }, {
        timeoutMs: 5000,
        consume: response => response.json(),
      });
    },
    afterForget() {
      // Reload only the WebView document: discard subtitle, task and request
      // state without quitting the application or restarting the Python backend.
      ++stateRequestSequence;
      isQuitting = true;
      backgroundTasks.stop();
      if (refreshStatusIntervalId !== null) window.clearInterval(refreshStatusIntervalId);
      for (const controller of activeFetchControllers) controller.abort();
      activeFetchControllers.clear();
      subtitles?.destroy();
      window.akaneVoice?.stop();
      window.akaneMouth?.stop();
      window.speechSynthesis?.cancel?.();
      window.location.reload();
    },
    changed: syncInteractiveRegions,
    showDetails,
  });

  try {
    await fetchState();
  } catch (error) {
    aetherConnection = "offline";
    renderBackgroundTasks();
    showNotice(
      error?.message ||
        "Could not load chat state.",
      "error",
    );

  }

  if (isQuitting) {
    return;
  }

  refreshStatusIntervalId = window.setInterval(
    refreshStatus,
    2500,
  );


}

window.addEventListener(
  "pywebviewready",
  () => { syncInteractiveRegions(); void refreshVisibleViewport(); },
);
window.addEventListener(
  "resize",
  () => { scheduleDialogueLayout(); void refreshVisibleViewport(); },
);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) backgroundTasks.stop();
  else if (backgroundTasks.scope) {
    void backgroundTasks.refresh();
  }
});

void boot();
