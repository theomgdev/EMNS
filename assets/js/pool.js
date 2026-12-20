// Runs each job in its own module worker, a few at a time.
const WORKER = new URL("./worker.js?v=c50db1f730", import.meta.url);
const LIMIT = Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1));
let active = 0;
const queue = [];

export function runJob(job, onProgress) {
  let worker = null, cancelled = false, rejectFn;
  const promise = new Promise((resolve, reject) => {
    rejectFn = reject;
    const start = () => {
      if (cancelled) { next(); return; }
      active++;
      worker = new Worker(WORKER, { type: "module" });
      const finish = () => { if (worker) { worker.terminate(); worker = null; active--; next(); } };
      worker.onmessage = (ev) => {
        const m = ev.data;
        if (m.kind === "progress") onProgress && onProgress(m);
        else if (m.kind === "done") { finish(); resolve(m); }
        else if (m.kind === "error") { finish(); reject(new Error(m.message)); }
      };
      worker.onerror = (e) => { finish(); reject(new Error(e.message || "worker failed")); };
      worker.postMessage(job);
    };
    queue.push(start); next();
  });
  return { promise, cancel() { cancelled = true; if (worker) { worker.terminate(); worker = null; active--; next(); } rejectFn(new Error("cancelled")); } };
}
function next() { while (active < LIMIT && queue.length) queue.shift()(); }

// A long-lived worker for the live hero animation.
export function liveWorker() { return new Worker(WORKER, { type: "module" }); }
