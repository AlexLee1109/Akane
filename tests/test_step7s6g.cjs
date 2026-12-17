const test = require("node:test");
const assert = require("node:assert/strict");
const BackgroundTasks = require("../app/ui/static/background-tasks.js");

test("popup live activity follows the same task states as polling", () => {
  const tasks = new BackgroundTasks({ active: () => false, changed() {} });
  tasks.configure("popup", "one");
  const update = (status, version) => tasks.remember({
    task_id: "id", runtime_epoch: "one", status, status_version: version
  });
  for (const [version, status] of ["queued", "loading", "running", "cancelling"].entries()) {
    update(status, version + 1);
    assert.equal(tasks.live, true);
  }
  update("cancelled", 5);
  update("running", 3);
  assert.equal(tasks.live, false);
  tasks.configure("popup", "two");
  update("running", 6);
  assert.equal(tasks.live, false);
});
