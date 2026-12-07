// Exercise the actual popup DOM with deterministic HTTP responses and an existing Playwright install.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require(process.env.AKANE_PLAYWRIGHT_MODULE || "playwright");

const assets = path.resolve(__dirname, "../app/ui/static");
const origin = "http://127.0.0.1:9498";
const taskId = "11111111-1111-4111-8111-111111111111";
const turnId = "33333333-3333-4333-8333-333333333333";
const epoch = "22222222-2222-4222-8222-222222222222";
const request = "Compare the supplied plans.";
const answer = "B has three seats at $18.";

async function run() {
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1100, height: 820 } });
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    let experimental = false;
    let status = "queued";
    let progress;
    let delivering = false;
    let draftPosts = 0;
    let finishDraftAttempt;
    const draftAttempt = new Promise((resolve) => { finishDraftAttempt = resolve; });
    let finishClearedDraft;
    const clearedDraftAttempt = new Promise((resolve) => { finishClearedDraft = resolve; });
    let version = 2;
    let revision = 1;
    let listCalls = 0;
    let chatPosts = 0;
    let preferences = {};
    let edited = false;
    let proposals = [];
    let facts = [];
    let pendingCommit = "";
    let acceptRetry = false;
    let recoveredHistory = [{ id: taskId, role: "user", content: request },
      { id: taskId, role: "assistant", content: "I’ll compare them.", outcome: "completed" }];
    const retries = [];
    const cancellations = [];
    let deliverOldCancel;
    const oldCancel = new Promise((resolve) => { deliverOldCancel = resolve; });
    const recoverRequest = "Check the supplied quantities.";
    const parkedDraft = "I finally opened the window.";
    const clearedDraft = "I changed my mind.";
    const recoveredAck = "I’ll check those quantities.";
    const acknowledgmentId = "55555555-5555-4555-8555-555555555555";
    const olderId = "66666666-6666-4666-8666-666666666666";
    const newerId = "77777777-7777-4777-8777-777777777777";
    const sourceQuote = "We talked about a Minecraft observatory.";
    const updateQuote = "We planned copper gates for the Minecraft observatory.";
    const updateTurn = "44444444-4444-4444-8444-444444444444";
    const sourceEvidence = { session_id: epoch, turn_id: turnId, recorded_at: "2026-11-30T18:00:00Z" };
    const flags = { mode: "independent", automatic: true, asynchronous: true, lazy: true };
    const defaults = { NEXT_RUNTIME: "independent", MODEL_PATH: "qwen.gguf", NEXT_L1_MODEL_PATH: "gemma.gguf",
      NEXT_L1_CONTEXT_SIZE: 4096, NEXT_L2_MODEL_PATH: "qwen.gguf", NEXT_L2_CONTEXT_SIZE: 2048,
      NEXT_AUTO_DELEGATION: true, NEXT_ASYNC_DELEGATION: true, NEXT_L2_LAZY_LOAD: true, NEXT_L2_REMOTE_URL: "", SHOW_INFERENCE_DETAILS: true };
    const receipt = () => ({ task_id: taskId, originating_turn_id: taskId, runtime_epoch: epoch,
      status, status_version: version, label: "Compare supplied plans",
      execution: { backend: status === "queued" ? null : "local", progress,
        dispatched: status !== "queued", inference_started: status === "running" } });
    await page.route("**/*", async (route) => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      if (url.pathname === "/") return route.fulfill({ path: path.join(assets, "index.html") });
      if (["/app.js", "/background-tasks.js", "/subtitles.js", "/runtime-settings.js", "/styles.css"].includes(url.pathname)) {
        return route.fulfill({ path: path.join(assets, url.pathname.slice(1)) });
      }
      if (url.pathname === "/health") {
        return route.fulfill({ json: { configuration: flags, inference: {
          l1: { model: "gemma.gguf", ready: true, context_size: 4096 },
          l2: { model: "qwen.gguf", lifecycle_state: "unloaded", loaded: false, context_size: 2048 },
          background: "admission_required", instance_id: epoch, prompt_revision: "a".repeat(64),
        } } });
      }
      if (url.pathname === "/api/runtime-settings") {
        assert.equal(route.request().headers()["x-akane-settings"], "1");
        if (route.request().method() === "POST") {
          const body = route.request().postDataJSON();
          preferences = body.reset ? {} : { ...preferences, ...body.changes };
        }
        return route.fulfill({ json: {
          values: { ...defaults, ...preferences }, overrides: ["NEXT_L1_MODEL_PATH"],
          configured: { ...flags, mode: preferences.NEXT_RUNTIME || flags.mode }, effective: flags,
          restart_required: Boolean(preferences.NEXT_RUNTIME),
          prompt: { active: "a".repeat(64), on_disk: (edited ? "b" : "a").repeat(64) },
        } });
      }
      const session = url.searchParams.get("session_id") || "popup";
      if (url.pathname === "/api/memory") {
        assert.equal(session, "other");
        return route.fulfill({ json: { facts, proposals, session_id: epoch, source_turns: [
          { id: turnId, content: sourceQuote }, { id: updateTurn, content: updateQuote },
        ] } });
      }
      if (url.pathname === "/api/memory/proposals") {
        if (route.request().method() === "GET") return route.fulfill({ json: { pending: proposals.length } });
        const body = route.request().postDataJSON();
        assert.equal(body.session_id, "other");
        assert.equal(body.source_turn_id, turnId);
        assert.equal(body.text, sourceQuote);
        assert.equal(body.details.kind, "episode");
        assert.equal(body.details.framing, "discussion");
        proposals = [{ id: taskId, text: sourceQuote, details: body.details, source: sourceEvidence, origin: "editor" }];
        return route.fulfill({ json: { proposals } });
      }
      if (url.pathname === `/api/memory/proposals/${taskId}/approve`) {
        const reviewed = route.request().postDataJSON();
        assert.deepEqual(reviewed, { confirmed: true,
          details: { kind: "episode", framing: "discussion", event_date: null, topics: ["survival world"] } });
        facts = [{ ...proposals[0], content: sourceQuote, details: reviewed.details }];
        proposals = [];
        return route.fulfill({ json: { proposals } });
      }
      if (url.pathname === `/api/memory/${taskId}` && route.request().method() === "PATCH") {
        const body = route.request().postDataJSON();
        assert.equal(body.session_id, "other");
        assert.equal(body.source_turn_id, updateTurn);
        assert.equal(body.text, updateQuote);
        assert.equal(body.details.relationship, "change");
        assert.equal(body.confirmed, true);
        facts = [{ ...facts[0], content: updateQuote, text: updateQuote, details: body.details }];
        return route.fulfill({ json: { memories: facts } });
      }
      if (url.pathname === "/api/state") {
        return route.fulfill({ json: { version: revision, session_id: session,
          messages: session === "popup" ? recoveredHistory : [],
          ...(pendingCommit && session === "popup" ? { pending_commit: pendingCommit } : {}),
          ...(experimental ? { background_tasks: { runtime_epoch: epoch } } : {}) } });
      }
      if (url.pathname === "/api/tasks") {
        listCalls++;
        return route.fulfill({ json: { runtime_epoch: epoch, tasks: session === "popup" ? [receipt()] : [],
          worker: { backend: "local", configured_model: "qwen.gguf", residency: "unloaded",
            delivering_task: delivering && session === "popup" ? taskId : undefined } } });
      }
      if (url.pathname === "/api/chat/stream") {
        const data = route.request().postDataJSON();
        chatPosts++;
        assert.equal(data.session_id, "popup");
        assert.ok(data.request_id);
        const stream = (generation_id, rows) => route.fulfill({ contentType: "application/x-ndjson",
          body: rows.map((row) => JSON.stringify({ ...row, request_id: data.request_id, generation_id })).join("\n") + "\n" });
        if (data.message === parkedDraft) {
          draftPosts++;
          await draftAttempt;
          return stream("", [{ type: "error", retry_input: true, error: "Conversation is paused." }]);
        }
        if (data.message === clearedDraft) {
          await clearedDraftAttempt;
          return stream("", [{ type: "error", retry_input: true, error: "Conversation is still paused." }]);
        }
        if (data.message === recoverRequest) {
          pendingCommit = acknowledgmentId;
          return stream(acknowledgmentId, [{ type: "start" },
            { type: "error", retry_commit: true, error: "Acknowledgment commit is uncertain." }]);
        }
        throw new Error(`Unexpected foreground request ${data.request_id}`);
      }
      if (url.pathname === "/api/chat/retry-commit") {
        const body = route.request().postDataJSON();
        retries.push(body);
        assert.deepEqual(body, { session_id: "popup", generation_id: acknowledgmentId });
        if (!acceptRetry) return route.fulfill({ status: 409, json: { error: "Commit still uncertain." } });
        pendingCommit = "";
        recoveredHistory = [{ id: acknowledgmentId, role: "user", content: recoverRequest },
          { id: acknowledgmentId, role: "assistant", content: recoveredAck, outcome: "completed" }];
        return route.fulfill({ json: { revision: ++revision, turns: recoveredHistory } });
      }
      if (url.pathname === "/api/chat/cancel") {
        const body = route.request().postDataJSON();
        cancellations.push(body);
        if (body.generation_id === olderId) {
          await oldCancel;
          return route.fulfill({ status: 500, json: { error: "Old cancellation response." } });
        }
        return route.fulfill({ json: { cancelled: true } });
      }
      return route.fulfill({ status: 404 });
    });

    await page.goto(origin, { waitUntil: "networkidle" });
    assert.equal(listCalls, 0);
    assert.equal(await page.locator("#backgroundTasks").isVisible(), false);
    experimental = true;
    await page.reload({ waitUntil: "networkidle" });
    const panel = page.getByRole("region", { name: "Background work" });
    await panel.getByText("Preparing", { exact: true }).waitFor();
    const input = page.getByRole("textbox", { name: "Ask Akane" });
    status = "running";
    version++;
    progress = { stage: "reasoning" };
    await panel.getByText("Thinking", { exact: true }).waitFor();
    await input.fill(parkedDraft);
    await Promise.all([
      page.waitForRequest((request) => request.url().endsWith("/api/chat/stream")),
      page.getByRole("button", { name: "Send", exact: true }).click(),
    ]);
    assert.equal(await input.inputValue(), parkedDraft);
    assert.equal(await page.locator(".message-row-user").filter({ hasText: parkedDraft }).count(), 0);
    finishDraftAttempt();
    await page.getByText("Conversation is paused.", { exact: true }).waitFor();
    assert.equal(await input.inputValue(), parkedDraft);
    assert.equal(draftPosts, 1);
    assert.equal(await page.locator(".message-row-user").filter({ hasText: parkedDraft }).count(), 0);
    progress = { stage: "final_generation" };
    await panel.getByText("Writing", { exact: true }).waitFor();
    assert.equal(await input.inputValue(), parkedDraft);
    assert.equal(draftPosts, 1);
    await input.fill(clearedDraft);
    await Promise.all([
      page.waitForRequest((request) => request.url().endsWith("/api/chat/stream")),
      page.getByRole("button", { name: "Send", exact: true }).click(),
    ]);
    await input.fill("");
    finishClearedDraft();
    await page.getByText("Conversation is still paused.", { exact: true }).waitFor();
    assert.equal(await input.inputValue(), "");
    await input.fill(parkedDraft);
    status = "ready";
    version++;
    await panel.getByText("Waiting", { exact: true }).waitFor();
    const [panelBox, inputBox] = await Promise.all([panel.boundingBox(), input.boundingBox()]);
    assert.ok(panelBox.y + panelBox.height < inputBox.y);
    assert.equal(await panel.getByRole("button").count(), 0);
    delivering = true;
    await panel.getByText("Replying", { exact: true }).waitFor();
    delivering = false;
    status = "consumed";
    version++;
    revision++;
    recoveredHistory.push({ id: turnId, role: "assistant", content: answer, outcome: "completed" });
    await panel.waitFor({ state: "hidden" });
    const caption = page.locator("#dialogueText");
    await caption.getByText(answer, { exact: true }).waitFor();
    const transcript = await page.evaluate(() => currentMessages.map(({ role, content }) => [role, content]));
    assert.deepEqual(transcript, [["user", request], ["assistant", "I’ll compare them."], ["assistant", answer]]);
    assert.equal(chatPosts, 2);
    assert.equal(await input.inputValue(), parkedDraft);
    assert.equal(await input.isEnabled(), true);
    assert.equal(await caption.textContent(), answer);
    await page.keyboard.press("Alt+ArrowUp");
    const complete = page.getByRole("region", { name: "Complete responses" });
    await complete.waitFor();
    assert.equal(await complete.locator("#responseContent").textContent(), answer);
    await complete.getByRole("button", { name: "Close complete response" }).click();
    const settingsButton = page.getByRole("button", { name: "Runtime settings" });
    const openSettings = async () => {
      await settingsButton.focus();
      await page.keyboard.press("Enter");
    };
    await openSettings();
    const settings = page.getByRole("region", { name: "Runtime settings" });
    await settings.getByText(/Qwen|qwen/, { exact: false }).first().waitFor();
    await settings.getByText("Loaded guides aaaaaaaaaaaa", { exact: false }).waitFor();
    const showDetails = settings.getByLabel("Show inference details");
    assert.equal(await showDetails.isChecked(), true);
    await showDetails.uncheck();
    await settings.getByRole("button", { name: "Save", exact: true }).click();
    assert.equal(await caption.textContent(), answer);
    assert.deepEqual(preferences, { SHOW_INFERENCE_DETAILS: false });
    assert.equal(await settings.getByText(/Restart the companion/).count(), 0);
    await page.goto(origin + "/?session_id=other", { waitUntil: "networkidle" });
    assert.equal(await page.locator("#backgroundTasks").isVisible(), false);
    assert.deepEqual(await page.evaluate(() => currentMessages), []);
    await openSettings();
    assert.equal(await showDetails.isChecked(), false);
    edited = true;
    await settings.getByRole("button", { name: "Refresh status" }).click();
    await settings.getByText(/Prompt files changed/).waitFor();
    edited = false;
    await settings.getByText("Advanced model settings").click();
    assert.ok(await settings.locator("[name=NEXT_L1_MODEL_PATH]").isDisabled());
    await settings.getByLabel("Runtime", { exact: true }).selectOption("shared");
    assert.equal(await settings.locator("[name=NEXT_L2_MODEL_PATH]").isVisible(), false);
    await settings.getByRole("button", { name: "Save", exact: true }).click();
    await settings.getByText(/Restart the companion/).waitFor();
    assert.deepEqual(preferences, { SHOW_INFERENCE_DETAILS: false, NEXT_RUNTIME: "shared" });
    await settings.getByRole("button", { name: "Close runtime settings" }).click();
    await openSettings();
    await settings.getByText(/Configured Shared Qwen · Active Independent/).waitFor();
    page.once("dialog", (dialog) => dialog.accept());
    await settings.getByRole("button", { name: "Reset defaults" }).click();
    await settings.getByText("Configured Independent · Active Independent", { exact: false }).waitFor();
    assert.deepEqual(preferences, {});
    assert.equal(await showDetails.isChecked(), true);
    await settings.getByRole("button", { name: "Close runtime settings" }).click();
    const memoryButton = page.getByRole("button", { name: "Show memory" });
    await memoryButton.focus();
    await page.keyboard.press("Enter");
    const memory = page.getByRole("dialog", { name: "Memory" });
    await memory.getByText("Save from this conversation").click();
    assert.equal(await memory.getByRole("button", { name: "Add to review" }).isDisabled(), true);
    await memory.getByLabel("Source statement", { exact: true }).selectOption(turnId);
    await memory.getByLabel("Memory type", { exact: true }).selectOption("episode");
    await memory.getByRole("button", { name: "Add to review" }).click();
    await memory.getByText("Pending review (1)", { exact: true }).waitFor();
    assert.equal(await memoryButton.getAttribute("title"), "1 suggestion to review");
    await memory.getByText("Source in this conversation").click();
    await memory.getByText(/Recorded/).waitFor();
    await memory.getByText("Edit details", { exact: true }).click();
    const draft = memory.locator(".memory-item");
    await draft.getByLabel("Search topics, comma separated").fill("survival world");
    await memory.getByText("Edit details", { exact: true }).click();
    await memory.getByRole("button", { name: "Approve", exact: true }).click();
    await memory.getByText("Episodic · discussion", { exact: true }).waitFor();
    await memory.getByText("Pending review (1)", { exact: true }).waitFor({ state: "hidden" });
    assert.equal(await memoryButton.getAttribute("data-pending"), null);
    await memory.getByLabel("Search approved memories").fill("no match");
    await memory.getByText("No approved memories match.").waitFor();
    await memory.getByLabel("Search approved memories").fill("minecraft");
    await memory.locator(".memory-item").getByText(sourceQuote, { exact: true }).waitFor();
    await memory.getByRole("button", { name: "Correct or update", exact: true }).click();
    await memory.getByLabel("Source statement", { exact: true }).selectOption(updateTurn);
    await memory.getByLabel("Update type", { exact: true }).selectOption("change");
    await memory.getByRole("button", { name: "Save update", exact: true }).click();
    await memory.getByText("Memory updated.", { exact: true }).waitFor();
    assert.equal(await memory.getByLabel("Search approved memories").inputValue(), "minecraft");
    await memory.locator(".memory-item").getByText(updateQuote, { exact: true }).waitFor();
    await page.keyboard.press("Escape");
    await memory.waitFor({ state: "hidden" });

    await page.goto(origin, { waitUntil: "networkidle" });
    const send = page.getByRole("button", { name: "Send", exact: true });
    const retry = panel.getByRole("button", { name: "Retry save" });
    await input.fill(recoverRequest);
    await send.click();
    await retry.waitFor();
    await retry.evaluate(button => { button.click(); button.click(); });
    await page.getByText("Commit still uncertain.", { exact: true }).waitFor();
    assert.equal(retries.length, 1);
    assert.equal(await retry.isEnabled(), true);
    await page.reload({ waitUntil: "networkidle" });
    await retry.waitFor();
    acceptRetry = true;
    await retry.click();
    await retry.waitFor({ state: "hidden" });
    await caption.getByText(recoveredAck, { exact: true }).waitFor();
    assert.equal(retries.length, 2);

    // Exercise the desktop callback and browser state with a deliberately delayed cancel response.
    await page.evaluate(() => {
      window.fixtureRequests = [];
      window.pywebview = { api: { send_message_stream: (_message, id) => window.fixtureRequests.push(id) } };
    });
    const sendBridge = async (message, index) => {
      await input.fill(message);
      await send.click();
      await page.waitForFunction(index => Boolean(window.fixtureRequests[index]), index);
      return page.evaluate(index => window.fixtureRequests[index], index);
    };
    const emit = (request_id, generation_id, type, data = {}) => page.evaluate(
      event => window.__akaneStreamEvent(event), { request_id, generation_id, type, ...data });
    const oldRequest = await sendBridge("Old turn.", 0);
    await page.keyboard.press("Escape");
    assert.deepEqual(cancellations, []);
    const firstCancel = page.waitForRequest(request => request.url().endsWith("/api/chat/cancel"));
    await emit(oldRequest, olderId, "start");
    assert.deepEqual((await firstCancel).postDataJSON(),
      { session_id: "popup", request_id: oldRequest, generation_id: olderId });
    await emit(oldRequest, olderId, "cancelled");

    const newRequest = await sendBridge("New turn.", 1);
    await emit(newRequest, newerId, "start");
    await emit(newRequest, newerId, "delta", { content: "Current reply." });
    await emit(oldRequest, olderId, "start");
    await emit(oldRequest, olderId, "delta", { content: "Stale text." });
    await emit(oldRequest, olderId, "error", { retry_commit: true, error: "Stale recovery." });
    await emit(newRequest, olderId, "cancelled");
    const failedCancel = page.waitForResponse(response => response.url().endsWith("/api/chat/cancel") && response.status() === 500);
    deliverOldCancel();
    await (await failedCancel).finished();
    await page.evaluate(() => new Promise(requestAnimationFrame));
    assert.equal(await send.isDisabled(), true);
    assert.equal(await caption.textContent(), "Current reply.");
    assert.equal(await retry.count(), 0);
    assert.equal(await page.getByText("Could not cancel the reply.", { exact: true }).count(), 0);
    const secondCancel = page.waitForRequest(request => request.url().endsWith("/api/chat/cancel"));
    await page.keyboard.press("Escape");
    assert.deepEqual((await secondCancel).postDataJSON(),
      { session_id: "popup", request_id: newRequest, generation_id: newerId });
    await emit(newRequest, newerId, "cancelled");
    assert.equal(await send.isEnabled(), true);
    assert.deepEqual(errors, []);
    console.log("Popup DOM passed compact status, assistant-only finding delivery, draft preservation, settings, memory review, commit retry and generation-scoped cancellation.");
  } finally {
    await browser.close();
  }
}

run().catch((error) => { console.error(error); process.exitCode = 1; });
