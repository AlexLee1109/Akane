const test = require("node:test");
const assert = require("node:assert/strict");
const BackgroundTasks = require("../app/ui/static/background-tasks.js");
const { runtimeStatusText } = require("../app/ui/static/runtime-settings.js");

test("runtime status distinguishes residency, admission and remote readiness", () => {
  const l1 = { model: "gemma.gguf", ready: true, context_size: 4096 };
  const l2 = { model: "qwen.gguf", lifecycle_state: "unloaded", ready: false, context_size: 2048 };
  const configuration = { automatic: true, asynchronous: true, lazy: true };
  const display = (state, background) => runtimeStatusText({ configuration, inference: { l1, l2: state, background } });
  assert.match(display(l2, "admission_required"), /qwen.gguf · Unloaded · 2048 tokens/);
  assert.match(display(l2, "admission_required"), /Requires memory admission/);
  assert.match(display({ ...l2, lifecycle_state: "loading" }, "admission_pending"), /Admission or loading in progress/);
  assert.match(display({ ...l2, last_load_failure: "Insufficient VM pool." }, "load_failed"), /Insufficient VM pool/);
  assert.match(display({ backend: "remote", ready: false }, "unavailable"), /Remote worker unavailable/);
});

function fixture() {
  let visible = true;
  let calls = 0;
  let renders = 0;
  let answer = { runtime_epoch: "epoch-1", tasks: [] };
  const timers = new Map();
  const tasks = new BackgroundTasks({
    list: async () => { calls++; return await answer; },
    changed: () => { renders++; },
    active: () => visible,
    setTimer: (callback, delay) => {
      assert.equal(delay, 1000);
      const id = Symbol();
      timers.set(id, callback);
      return id;
    },
    clearTimer: (id) => timers.delete(id),
  });
  const settle = () => new Promise((resolve) => setImmediate(resolve));
  return {
    tasks, timers, settle, calls: () => calls, renders: () => renders,
    answer: (value) => { answer = value; },
    hide: () => { visible = false; tasks.stop(); },
    tick: async () => {
      const [id, callback] = timers.entries().next().value;
      timers.delete(id);
      callback();
      await settle();
    },
  };
}

const work = (status, status_version, runtime_epoch = "epoch-1") => ({
  task_id: "task", runtime_epoch, status, status_version, label: "Earlier request",
});

test("a cold-loading task keeps polling through durable readiness", async () => {
  const f = fixture();
  f.answer({ runtime_epoch: "epoch-1", tasks: [work("loading", 3)] });
  f.tasks.configure("session", "epoch-1");
  await f.settle();
  assert.equal(f.timers.size, 1);
  assert.equal(f.tasks.indicator().label, "Preparing");
  f.answer({ runtime_epoch: "epoch-1", tasks: [work("ready", 5)] });
  await f.tick();
  f.tasks.receipt(work("loading", 3));
  assert.equal(f.tasks.tasks.get("task").status, "ready");
  assert.equal(f.tasks.indicator().label, "Waiting");
  assert.equal(f.timers.size, 1);
});

test("queued receipt polls, ignores duplicate and stale status, and stops after delivery", async () => {
  const f = fixture();
  f.tasks.configure("session", "epoch-1");
  await f.settle();
  assert.equal(f.timers.size, 0);
  f.tasks.receipt(work("queued", 2));
  const rendered = f.renders();
  f.tasks.receipt(work("queued", 2));
  assert.equal(f.renders(), rendered);
  f.answer({ runtime_epoch: "epoch-1", tasks: [work("ready", 4)] });
  await f.tick();
  assert.equal(f.timers.size, 1);
  f.tasks.receipt(work("running", 3));
  assert.equal(f.tasks.tasks.get("task").status, "ready");
  f.answer({ runtime_epoch: "epoch-1", tasks: [work("consumed", 5)] });
  await f.tick();
  assert.equal(f.tasks.indicator(), null);
  assert.equal(f.timers.size, 0);
});

test("restart expires known tasks and a different session clears prior rows", async () => {
  const f = fixture();
  f.tasks.configure("one", "epoch-1");
  await f.settle();
  f.tasks.receipt(work("ready", 4));
  f.answer({ runtime_epoch: "epoch-2", tasks: [] });
  await f.tasks.refresh();
  await f.settle();
  assert.equal(f.tasks.tasks.get("task").status, "expired");
  assert.equal(f.tasks.indicator(), null);
  f.tasks.configure("two", "epoch-2");
  await f.settle();
  assert.equal(f.tasks.tasks.size, 0);
});

test("healthy polling persists during inference and stops when hidden or disabled", async () => {
  const f = fixture();
  f.answer({ runtime_epoch: "epoch-1", tasks: [work("running", 3)] });
  f.tasks.configure("session", "epoch-1");
  await f.settle();
  for (let index = 0; index < 121; index++) await f.tick();
  assert.equal(f.calls(), 122);
  assert.equal(f.timers.size, 1);
  f.hide();
  assert.equal(f.timers.size, 0);
  await f.tasks.refresh();
  assert.equal(f.calls(), 122);
  f.tasks.configure("session", undefined);
  assert.equal(f.tasks.tasks.size, 0);
});

test("local polling can reach a terminal execution timeout after the former 60-second cutoff", async () => {
  const f = fixture();
  const view = (task) => ({ runtime_epoch: "epoch-1", worker: { backend: "local" }, tasks: [task] });
  f.answer(view(work("running", 3)));
  f.tasks.configure("session", "epoch-1");
  await f.settle();
  for (let index = 0; index < 65; index++) await f.tick();
  assert.equal(f.timers.size, 1);
  f.answer(view({ ...work("failed", 4), failure: "execution_timeout" }));
  await f.tick();
  assert.equal(f.tasks.tasks.get("task").failure, "execution_timeout");
  assert.match(f.tasks.indicator().detail, /execution deadline/);
  assert.equal(f.timers.size, 0);
});

test("eviction expires a known ready task and an old session response is ignored", async () => {
  const f = fixture();
  f.tasks.configure("one", "epoch-1");
  await f.settle();
  f.tasks.receipt(work("ready", 4));
  await f.tasks.refresh();
  assert.equal(f.tasks.tasks.get("task").status, "expired");
  assert.equal(f.tasks.indicator(), null);

  let resolve;
  f.answer(new Promise((done) => { resolve = done; }));
  const pending = f.tasks.refresh();
  f.answer({ runtime_epoch: "epoch-1", tasks: [] });
  f.tasks.configure("other", "epoch-1");
  resolve({ runtime_epoch: "epoch-1", tasks: [work("failed", 6)] });
  await pending;
  await f.settle();
  assert.equal(f.tasks.tasks.size, 0);
});

test("a recovered ready task can use the same ID at a new epoch", async () => {
  const f = fixture();
  f.answer({ runtime_epoch: "epoch-1", tasks: [work("ready", 5)] });
  f.tasks.configure("session", "epoch-1");
  await f.settle();
  f.answer({ runtime_epoch: "epoch-2", tasks: [work("ready", 1, "epoch-2")] });
  await f.tasks.refresh();
  await f.settle();
  assert.equal(f.tasks.tasks.get("task").status, "ready");
  f.tasks.receipt(work("consumed", 6));
  assert.equal(f.tasks.tasks.get("task").runtime_epoch, "epoch-2");
  assert.equal(f.tasks.indicator().label, "Waiting");
});

test("worker updates are rendered without changing a task status version", async () => {
  const f = fixture();
  const task = { ...work("running", 3), execution: { dispatched: true, inference_started: null } };
  f.answer({ runtime_epoch: "epoch-1", worker: { backend: "local", residency: "loading" }, tasks: [task] });
  f.tasks.configure("session", "epoch-1");
  await f.settle();
  const rendered = f.renders();
  f.answer({ runtime_epoch: "epoch-1", worker: { backend: "local", residency: "ready" }, tasks: [task] });
  await f.tasks.refresh();
  assert.equal(f.renders(), rendered + 1);
  assert.equal(f.tasks.worker.residency, "ready");
  f.answer({ runtime_epoch: "epoch-1", worker: { backend: "local", residency: "ready", foreground: "restoring" }, tasks: [task] });
  await f.tasks.refresh();
  assert.equal(f.renders(), rendered + 2);
  assert.equal(f.tasks.worker.foreground, "restoring");
});

test("a session without work shows no task and can refresh shared worker state", async () => {
  const f = fixture();
  f.answer({ runtime_epoch: "epoch-1", worker: { backend: "local", foreground: "restoring" }, tasks: [] });
  f.tasks.configure("another-session", "epoch-1");
  await f.settle();
  assert.equal(f.tasks.tasks.size, 0);
  assert.equal(f.timers.size, 0);
  assert.equal(f.tasks.indicator(), null);
  f.answer({ runtime_epoch: "epoch-1", worker: { backend: "local", foreground: "ready" }, tasks: [] });
  await f.tasks.refresh();
  assert.equal(f.tasks.worker.foreground, "ready");
  assert.equal(f.timers.size, 0);
});
