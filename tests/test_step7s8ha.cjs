const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { runtimeStatusText } = require("../app/ui/static/runtime-settings.js");

test("local GPU opt-in explains restart and separates token activity from residency", () => {
  const html = readFileSync(require.resolve("../app/ui/static/index.html"), "utf8");
  assert.equal(html.match(/name="NEXT_L2_CONCURRENT"/g).length, 1);
  assert.match(html, /name="NEXT_L2_CONCURRENT" type="checkbox"[^>]*> Concurrent GPU Inference/);
  assert.match(html, /Allow Gemma and Qwen to generate simultaneously on the GPU when memory resources permit.*restart/);
  const status = state => runtimeStatusText({ inference: { l1: {}, l2: {
    concurrency_state: state, concurrent_requested: state !== "disabled",
    concurrency_reason: state === "refused" ? "Ownership uncertain" : null,
  } } });
  assert.match(status("disabled"), /Inference · Disabled/);
  assert.match(status("refused"), /Experimental ON.*refused.*Ownership uncertain/);
  assert.doesNotMatch(status("both_resident"), /generation active/);
  assert.match(status("simultaneous_generation"), /generation active/);
});
