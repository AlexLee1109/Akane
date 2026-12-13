const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const BackgroundTasks = require("../app/ui/static/background-tasks.js");

test("compact indicator follows backend evidence and leaves the draft alone", () => {
  const manager = new BackgroundTasks({ list: async () => ({}), changed: () => {}, active: () => false });
  manager.configure("popup", "epoch");
  const job = { task_id: "job", runtime_epoch: "epoch", status_version: 1 };
  const task = (status, version, stage, extra) => manager.remember({ ...job, status, status_version: version,
    execution: stage ? { progress: { stage } } : undefined, ...extra });
  assert.equal(manager.indicator(), null);
  task("queued", 1);
  assert.equal(manager.indicator().label, "Preparing");
  task("running", 2, "prefill_or_first_token");
  assert.equal(manager.indicator().label, "Preparing");
  task("running", 2, "reasoning");
  assert.equal(manager.indicator().label, "Thinking");
  task("running", 2, "final_generation");
  assert.equal(manager.indicator().label, "Writing");
  task("ready", 3);
  assert.equal(manager.indicator().label, "Waiting");
  manager.worker = { delivering_task: "job" };
  assert.equal(manager.indicator().label, "Replying");

  const ui = fs.readFileSync(path.join(__dirname, "../app/ui/static/app.js"), "utf8");
  // Use the real URL-derived role. The default full popup hides its idle indicator.
  const setup = ui.slice(0, ui.indexOf("const elements ="));
  const source = ui.slice(ui.indexOf("function renderBackgroundTasks()"), ui.indexOf("async function fetchState()"));
  const children = [];
  const panel = { dataset: {}, append: (...rows) => children.push(...rows), replaceChildren: () => { children.length = 0; } };
  const draft = { value: "An unsent draft" };
  const context = vm.createContext({ backgroundTasks: manager, elements: { backgroundTasks: panel, input: draft },
    pendingCommitGenerationId: "", document: { createElement: () => ({ setAttribute() {} }) }, syncInteractiveRegions() {} });
  Object.assign(context, { URLSearchParams, window: { location: { search: "" } } });
  vm.runInContext(setup + source, context);
  context.renderBackgroundTasks();
  assert.equal(children.length, 2, "the indicator has only a dot and a label");
  assert.equal(children[1].textContent, "Replying");
  assert.equal(draft.value, "An unsent draft");
  assert.ok(!ui.includes("scheduleAutomaticDelivery"));

  manager.worker = {};
  task("ready", 4, null, { delivery_error: "The finding is saved. Reopen Akane to retry delivery." });
  assert.equal(manager.indicator().label, "Delivery paused");
  task("consumed", 5);
  assert.equal(task("ready", 3), false, "an older status cannot revive a consumed task");
  assert.equal(manager.indicator(), null);
  context.renderBackgroundTasks();
  assert.equal(panel.hidden, true);
  assert.equal(draft.value, "An unsent draft");
});
