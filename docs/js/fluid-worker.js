// Zero-build ES2022 Module Web Worker running the 2D streamfunction-vorticity Navier-Stokes
// solver and Merge-Tree streamline topology extractor off the main UI thread.

import { CavityFluidSimulator } from "./fluid-core.js";

let sim = null;

function packCurrentFieldPayload(item, includeField = true) {
  return {
    time: item.time,
    topo: item.topo,
    energy: item.energy,
    enstrophy: item.enstrophy,
    segmentBreak: item.segmentBreak,
    psi: includeField ? Float32Array.from(sim.psi) : null,
    omega: includeField ? Float32Array.from(sim.omega) : null,
    px: Float32Array.from(sim.px),
    py: Float32Array.from(sim.py),
    pxPrev: Float32Array.from(sim.pxPrev),
    pyPrev: Float32Array.from(sim.pyPrev),
    cfl: sim.maxCfl(),
    cellRe: sim.cellReynolds,
    dt: sim.dt,
  };
}

self.addEventListener("message", (ev) => {
  const msg = ev.data || {};
  const { type, reqId } = msg;

  try {
    if (type === "initAndSpinup") {
      const {
        gridN = 65,
        reynolds = 8500,
        psiThreshold = 2e-5,
        persistenceTau = 2e-5,
        sampleDt = 0.02,
        perturb = true,
        warmSamples = 45,
      } = msg;
      sim = new CavityFluidSimulator(gridN, reynolds, {
        psiThreshold,
        persistenceTau,
        sampleDt,
      });
      if (msg.spinup !== false) {
        sim.quickSpinup(perturb);
      } else {
        sim.resetFlow();
        sim.recordSample(0);
      }
      const batch = [packCurrentFieldPayload(sim.history[0], true)];
      for (let i = 0; i < warmSamples; i++) {
        const item = sim.advanceOneSample(0, true);
        const keep = i === warmSamples - 1 || i % 2 === 0 || item.transitioned;
        batch.push(packCurrentFieldPayload(item, keep));
      }
      self.postMessage({
        type: "batchReady",
        reqId,
        reset: true,
        gridN: sim.n,
        reynolds: sim.reynolds,
        uLid: Float32Array.from(sim.uLid),
        batch,
      });
    } else if (type === "stepSamples") {
      if (!sim) return;
      const count = Math.max(1, Math.min(20, msg.count || 1));
      const batch = [];
      for (let i = 0; i < count; i++) {
        const item = sim.advanceOneSample(0, true);
        batch.push(packCurrentFieldPayload(item, i === count - 1 || item.transitioned));
      }
      self.postMessage({ type: "samples", reqId, batch });
    } else if (type === "fastForward") {
      if (!sim) return;
      const total = Math.max(10, Math.min(2500, msg.samples || 400));
      const chunk = 50;
      for (let done = 0; done < total; done += chunk) {
        const stepNow = Math.min(chunk, total - done);
        const batch = [];
        for (let i = 0; i < stepNow; i++) {
          const item = sim.advanceOneSample(0, i === stepNow - 1);
          const keep = done + i === total - 1 || item.transitioned || (done + i) % 6 === 0;
          batch.push(packCurrentFieldPayload(item, keep));
        }
        self.postMessage({
          type: "fastForwardChunk",
          reqId,
          done: done + stepNow,
          total,
          finished: done + stepNow >= total,
          batch,
        });
      }
    } else if (type === "setParams") {
      if (!sim) return;
      if (typeof msg.reynolds === "number") sim.reynolds = msg.reynolds;
      let reextract = false;
      if (typeof msg.psiThreshold === "number" && msg.psiThreshold !== sim.psiThreshold) {
        sim.psiThreshold = msg.psiThreshold;
        reextract = true;
      }
      if (typeof msg.persistenceTau === "number" && msg.persistenceTau !== sim.persistenceTau) {
        sim.persistenceTau = msg.persistenceTau;
        reextract = true;
      }
      if (reextract) {
        const obs = sim.observables();
        const topo = sim.extractTopology();
        self.postMessage({
          type: "reextracted",
          reqId,
          topo,
          energy: obs.energy,
          enstrophy: obs.enstrophy,
          cfl: sim.maxCfl(),
          cellRe: sim.cellReynolds,
        });
      }
    } else if (type === "impulse") {
      if (!sim) return;
      sim.injectImpulse(msg.x, msg.y, msg.strength, msg.radius, true);
      if (msg.paused) {
        const item = sim.recordSample(0, { segmentBreak: true, inPlaceUpdate: true });
        self.postMessage({
          type: "inPlaceUpdated",
          reqId,
          payload: packCurrentFieldPayload(item, true),
        });
      }
    } else if (type === "restoreField") {
      if (!sim) return;
      if (sim.restoreFieldBuffers(msg.psi, msg.omega)) {
        const item = sim.recordSample(0, { segmentBreak: true, inPlaceUpdate: true });
        self.postMessage({
          type: "inPlaceUpdated",
          reqId,
          payload: packCurrentFieldPayload(item, true),
        });
      }
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      reqId,
      message: err?.message || String(err),
    });
  }
});
