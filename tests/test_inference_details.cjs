const test = require("node:test");
const assert = require("node:assert/strict");
const AkaneSubtitles = require("../app/ui/static/subtitles.js");
const { inferenceDetailsText, backgroundWorkerText, taskExecutionText,
  foregroundAvailabilityText } = require("../app/ui/static/runtime-settings.js");

test("route labels come from allowlisted metadata and model basenames", () => {
  const labels = {
    direct: "Direct L1 reply",
    structured_reply: "Structured L1 reply",
    delegated: "Delegated to L2",
    selected_finding: "Selected L2 finding",
  };
  for (const [route, label] of Object.entries(labels)) {
    assert.equal(inferenceDetailsText({ route, l1_model: "gemma.gguf" }), `${label} · gemma.gguf`);
  }
  assert.equal(inferenceDetailsText(undefined), "");
  assert.equal(inferenceDetailsText({ route: "L2 started", l1_model: "quasi.gguf" }), "");
});

test("worker visibility distinguishes local residency, remote dispatch and sampled tokens", () => {
  const local = { backend: "local", configured_model: "qwen.gguf", residency: "unloaded" };
  const remote = { backend: "remote" };
  assert.equal(backgroundWorkerText(local), "L2 qwen.gguf · Unloaded");
  assert.equal(backgroundWorkerText(remote), "L2 · Remote worker");
  assert.equal(taskExecutionText({ dispatched: false }), "Worker not dispatched");
  assert.equal(taskExecutionText({ dispatched: true }), "Worker dispatched · Sampling unconfirmed");
  assert.equal(taskExecutionText({ backend: "local", dispatched: true, inference_started: null }), "Local dispatch · Sampling unconfirmed");
  assert.equal(taskExecutionText({ backend: "local", dispatched: true, inference_started: true }), "Local native sampling observed");
  assert.equal(taskExecutionText({ backend: "remote", dispatched: true }), "Remote dispatch · Native sampling unconfirmed");
  assert.equal(taskExecutionText({ dispatched: null }), "");
});

test("conversation status follows the actual foreground owner", () => {
  const local = { backend: "local" };
  assert.equal(foregroundAvailabilityText({ ...local, foreground: "background" }), "Conversation paused during local analysis.");
  assert.equal(foregroundAvailabilityText({ ...local, foreground: "restoring" }), "Restoring conversation…");
  assert.equal(foregroundAvailabilityText({ ...local, foreground: "ready" }), "");
  assert.equal(foregroundAvailabilityText({ backend: "remote", foreground: "background" }), "");
  assert.equal(foregroundAvailabilityText({ ...local, foreground: "restore_failed" }), "Conversation unavailable. Your draft is still editable.");
});

test("two identical replies can have different routes without changing the subtitle text", () => {
  const view = new AkaneSubtitles({ setTimeout: () => 0, clearTimeout: () => {} });
  const turn = (id, route) => ({ id, inference: { route, l1_model: "gemma.gguf" } });
  for (const [id, route] of [["first", "direct"], ["second", "structured_reply"]]) {
    view.begin(id);
    view.append(id, "Hello.");
    view.finish(id, "Hello.", turn(id, route));
  }
  assert.equal(view.snapshot().turn.inference.route, "direct");
  assert.equal(view.snapshot().text, "Hello.");
  view.next();
  assert.equal(view.snapshot().turn.inference.route, "structured_reply");
  assert.equal(view.snapshot().text, "Hello.");
  assert.equal(view.snapshot().fullText, "Hello.");
});


test("a new foreground answer appears on its first text while the old reply remains available", () => {
  const view = new AkaneSubtitles({ setTimeout: () => 0, clearTimeout: () => {} });
  view.append("first", "Earlier reply.");
  view.finish("first", "Earlier reply.");
  view.begin("second", { foreground: true });
  view.append("second", " ");
  assert.equal(view.snapshot().text, "Earlier reply.");
  view.append("second", "New");
  assert.equal(view.snapshot().text, "New");
  assert.equal(view.snapshot().streaming, true);
  view.finish("second", " New reply.");
  view.previous();
  assert.equal(view.snapshot().text, "Earlier reply.");
  view.setPinned(true);
  view.begin("third", { foreground: true });
  view.append("third", "Third reply.");
  view.finish("third", "Third reply.");
  assert.equal(view.snapshot().text, "Earlier reply.");
});
