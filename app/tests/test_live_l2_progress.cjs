const assert = require("node:assert/strict");
const BackgroundTasks = require("../ui/static/background-tasks.js");
const tasks = new BackgroundTasks({ list: async () => ({}), changed: () => {}, active: () => false });
tasks.configure("popup", "epoch");
const receipt = { task_id: "task", runtime_epoch: "epoch", status: "running", status_version: 2,
  execution: { backend: "local", dispatched: true, inference_started: true,
    progress: { stage: "reasoning", sampled_tokens: 5 } } };
assert.equal(tasks.remember(receipt), true);
assert.equal(tasks.remember(receipt), false);
const later = { ...receipt, execution: { ...receipt.execution, progress: { stage: "reasoning", sampled_tokens: 19 } } };
assert.equal(tasks.remember(later), true);
assert.equal(tasks.tasks.get("task").execution.progress.sampled_tokens, 19);
console.log("Live task telemetry polling: PASS");
