const test = require("node:test");
const assert = require("node:assert/strict");
const { diagnosticSummary, runtimeStatusText } = require("../app/ui/static/runtime-settings.js");
const BackgroundTasks = require("../app/ui/static/background-tasks.js");

test("diagnostic copy contains telemetry without config or task content", () => {
  const secret = "content-must-not-leak";
  const view = { restart_required:true, values: { NEXT_L2_REMOTE_URL:secret, NEXT_L2_CONCURRENT:true },
    diagnostics:[{ task_id:secret, detail:secret, failure:"finding_exhausted", sampled_tokens:1279 }] };
  const health = { inference:{ l1:{model:secret,lifecycle_state:"restoring"},
    l2:{last_load_failure:secret, concurrent_requested:false, lifecycle_state:"loading"} } };
  const summary = diagnosticSummary(health,view);
  assert.equal(summary.lastTask.samples,1279);
  assert.equal(summary.lastFailure,"finding_exhausted");
  assert.equal(summary.saved,true);
  assert.equal(summary.active,false);
  assert.equal(summary.restart,true);
  assert.ok(!JSON.stringify(summary).includes(secret));
  assert.match(runtimeStatusText(health),/Recovering Gemma[\s\S]+Loading Qwen/);
});

test("analysis warning uses the actionable terminal cause", () => {
  const tasks = new BackgroundTasks({});
  tasks.tasks.set("x", {status:"failed",failure:"execution", terminal:{detail:"Request a shorter result."}});
  assert.equal(tasks.indicator().detail,"Request a shorter result.");
});
