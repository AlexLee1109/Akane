const test = require("node:test");
const assert = require("node:assert/strict");
const BackgroundTasks = require("../ui/static/background-tasks.js");

test("failed task poll stays visible and recovers authoritative state", async () => {
  let mode = "error";
  let changes = 0;
  const manager = new BackgroundTasks({
    async list() {
      if (mode === "error") throw new Error("Could not check background work (HTTP 409).");
      return { runtime_epoch: "epoch", worker: { backend: "local" }, tasks: [
        { task_id: "job", runtime_epoch: "epoch", status: mode, status_version: { running: 2, ready: 3, consumed: 4 }[mode] },
      ] };
    },
    changed() { changes++; }, active: () => true,
    setTimer() { return 1; }, clearTimer() {},
  });
  // Establish the same receipt/poll ordering as the popup.
  manager.scope = { session: "popup", epoch: "epoch" };
  manager.receipt({ task_id: "job", runtime_epoch: "epoch", status: "queued", status_version: 1 });
  await manager.refresh();
  assert.match(manager.pollError, /409/);
  assert.equal(manager.tasks.get("job").status, "queued");
  assert.equal(manager.loading, null);
  assert.equal(manager.pollAttempts, 1);
  assert.ok(changes >= 2);
  mode = "running";
  await manager.refresh();
  assert.equal(manager.pollError, null);
  assert.equal(manager.tasks.get("job").status, "running");
  assert.equal(manager.pollAttempts, 0);
  // Healthy polls do not exhaust the consecutive-failure budget.
  for (let i = 0; i < 85; i++) await manager.refresh();
  assert.equal(manager.pollAttempts, 0);
  assert.notEqual(manager.timer, null);
  mode = "ready";
  await manager.refresh();
  assert.equal(manager.tasks.get("job").status, "ready");
  assert.notEqual(manager.timer, null, "continue observing the backend until it delivers");
  mode = "consumed";
  await manager.refresh();
  assert.equal(manager.timer, null);
  assert.equal(manager.indicator(), null);
});
