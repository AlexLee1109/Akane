// Session-scoped task state. The popup supplies its authenticated transport.
const liveTaskStates = new Set(["queued", "loading", "running", "cancelling"]);

class BackgroundTasks {
  get live() {
    return [...this.tasks.values()].some(task => liveTaskStates.has(task.status));
  }

  constructor({ list, changed, active, setTimer = (callback, delay) => setTimeout(callback, delay),
    clearTimer = (timer) => clearTimeout(timer) }) {
    Object.assign(this, { list, changed, active, setTimer, clearTimer });
    this.scope = null;
    this.worker = null;
    this.tasks = new Map();
    this.timer = null;
    this.loading = null;
    this.pollAttempts = 0;
    this.pollError = null;
  }

  configure(session, epoch) {
    if ((!epoch && !this.scope) || (this.scope && session === this.scope.session && epoch === this.scope.epoch)) return;
    this.stop();
    const sameSession = session === this.scope?.session;
    this.scope = epoch ? { session, epoch } : null;
    this.worker = null;
    this.loading = null;
    if (!sameSession || !epoch) this.tasks.clear();
    else for (const [id, task] of this.tasks) this.tasks.set(id, { ...task, status: "expired" });
    this.pollAttempts = 0;
    this.pollError = null;
    this.changed();
    if (this.scope) void this.refresh();
  }

  stop() {
    if (this.timer !== null) this.clearTimer(this.timer);
    this.timer = null;
  }

  remember(task) {
    if (!this.scope || !task?.task_id || task.runtime_epoch !== this.scope.epoch) return false;
    const known = this.tasks.get(task.task_id);
    const prior = known?.runtime_epoch === task.runtime_epoch ? known : null;
    const status = task.status === "completed" ? "ready" : task.status;
    const version = Number(task.status_version || 1);
    if (prior && (prior.status === "expired" || version < prior.status_version)) return false;
    if (prior?.status === status && prior.status_version === version && prior.delivery_error === task.delivery_error && (!task.label || prior.label === task.label)
        && (!task.execution || prior.execution && task.execution.backend === prior.execution.backend
          && task.execution.dispatched === prior.execution.dispatched
          && task.execution.inference_started === prior.execution.inference_started
          && JSON.stringify(task.execution.progress) === JSON.stringify(prior.execution.progress))) return false;
    if (!prior && liveTaskStates.has(status)) this.pollAttempts = 0;
    this.tasks.set(task.task_id, { ...prior, ...task, status, status_version: version,
      delivery_error: status === "ready" ? task.delivery_error || prior?.delivery_error : undefined });
    while (this.tasks.size > 32) {
      const oldest = this.tasks.keys().next().value;
      this.tasks.delete(oldest);
    }
    return true;
  }

  receipt(task) {
    if (this.remember(task)) this.changed();
    this.schedule();
  }

  indicator() {
    if (this.pollError) return { label: "Status unavailable", warning: true,
      detail: `${this.pollError} Retrying while this window is visible.` };
    if (this.worker?.delivering_task) return { label: "Replying" };
    const tasks = [...this.tasks.values()];
    const job = tasks.find(task => task.status === "running" || task.status === "cancelling")
      || tasks.find(task => task.status === "loading" || task.status === "queued");
    if (job) {
      const stage = job.execution?.progress?.stage;
      const label = job.status === "cancelling" ? "Stopping" : stage === "reasoning" ? "Thinking"
        : ["final_generation", "generating"].includes(stage) ? "Writing" : "Preparing";
      return { label, detail: job.label };
    }
    if (tasks.some(task => task.status === "ready" && !task.delivery_error)) return { label: "Waiting" };
    const latest = tasks.at(-1);
    if (latest?.status === "ready" && latest.delivery_error) {
      return { label: "Delivery paused", warning: true, detail: latest.delivery_error };
    }
    if (latest?.status === "failed" || (latest?.status === "cancelled" && latest.failure === "l2_resources")) {
      const reasons = { l2_load: "Qwen could not load. Check the configured model and available memory before retrying.",
        l2_resources: "The memory guard stopped Qwen. Try the analysis again when more memory is available.",
        execution_timeout: "Qwen reached its execution deadline. Try a more focused task.",
        queue: "The task could not start. Try again when the background queue is clear." };
      return { label: "Analysis failed", warning: true,
        detail: latest.terminal?.detail || reasons[latest.failure] || "The worker produced no valid finding. Try the analysis again." };
    }
    return null;
  }

  schedule() {
    const pending = this.worker?.delivering_task || [...this.tasks.values()].some(task =>
      liveTaskStates.has(task.status)
      || (task.status === "ready" && !task.delivery_error));
    if (this.timer !== null || this.loading || !this.scope || !this.active() || (!pending && !this.pollError)) return;
    this.timer = this.setTimer(() => {
      this.timer = null;
      if (this.active()) void this.refresh();
    }, Math.min(10000, 1000 * 2 ** Math.min(this.pollAttempts, 4)));
  }

  async refresh() {
    if (!this.scope || !this.active() || this.loading) return;
    this.stop();
    const scope = this.scope;
    this.loading = scope;
    const before = new Map(this.tasks);
    try {
      const payload = await this.list();
      if (this.scope !== scope || !payload) return;
      if (payload.runtime_epoch !== scope.epoch) {
        this.configure(scope.session, payload.runtime_epoch);
        return;
      }
      const worker = payload.worker || null;
      let changed = this.pollError !== null || worker?.backend !== this.worker?.backend || worker?.residency !== this.worker?.residency
        || worker?.configured_model !== this.worker?.configured_model || worker?.foreground !== this.worker?.foreground
        || worker?.foreground_busy !== this.worker?.foreground_busy
        || worker?.delivering_task !== this.worker?.delivering_task;
      this.worker = worker;
      this.pollError = null;
      this.pollAttempts = 0;
      const received = new Set();
      for (const task of payload.tasks || []) {
        received.add(task.task_id);
        changed = this.remember(task) || changed;
      }
      for (const [id, prior] of before) {
        if (this.tasks.get(id) === prior && prior.status !== "expired" && !received.has(id)) {
          this.tasks.set(id, { ...prior, status: "expired" });
          changed = true;
        }
      }
      if (changed) this.changed();
    } catch (error) {
      if (this.scope === scope) {
        this.pollAttempts++;
        const message = error?.name === "AbortError"
          ? "Background status request timed out."
          : error?.message || "Could not check background work.";
        if (this.pollError !== message) {
          this.pollError = message;
          this.changed();
        }
      }
    } finally {
      if (this.loading === scope) {
        this.loading = null;
        this.schedule();
      }
    }
  }
}

if (typeof module !== "undefined") module.exports = BackgroundTasks;
