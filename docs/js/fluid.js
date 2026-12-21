// Browser Web Worker controller + High-DPI HTML5 Canvas renderers for 2D cavity streamlines,
// hierarchical Merge-Tree COT diagrams, Streamfunction Persistence Diagrams, and timelines.

import { CavityFluidSimulator, TrajectoryHistoryStore, DEFAULT_CENTERS } from "./fluid-core.js";
import {
  CORNER_NAMES_EN,
  CORNER_NAMES_JA,
  marchingSquaresSegments,
} from "./topology.js";
import { setupHiDPICanvas, nodeRankColor } from "./charts.js";

export { CavityFluidSimulator, TrajectoryHistoryStore, DEFAULT_CENTERS };

/**
 * Main-thread controller wrapping `fluid-worker.js` (with automatic main-thread fallback
 * if Web Workers are blocked, e.g. under `file://`). Maintains an exact main-thread mirror
 * of `psi`, `omega`, particles, and `TrajectoryHistoryStore` for zero-latency scrubbing.
 */
export class FluidSimController {
  constructor(gridN = 65, reynolds = 8500, { psiThreshold = 2e-5, persistenceTau = 1.5e-4, sampleDt = 0.02 } = {}) {
    this.n = gridN;
    this.h = 1.0 / (gridN - 1);
    this.reynolds = reynolds;
    this.psiThreshold = psiThreshold;
    this.persistenceTau = persistenceTau;
    this.sampleDt = sampleDt;
    this.store = new TrajectoryHistoryStore({ sampleDt });

    this.psi = new Float32Array(gridN * gridN);
    this.omega = new Float32Array(gridN * gridN);
    this.uLid = new Float32Array(gridN);
    this.numParticles = 420;
    this.px = new Float32Array(this.numParticles);
    this.py = new Float32Array(this.numParticles);
    this.pxPrev = new Float32Array(this.numParticles);
    this.pyPrev = new Float32Array(this.numParticles);
    this.cfl = 0;
    this.cellRe = reynolds * this.h;
    this.dt = sampleDt / 4;
    this.time = 0;

    this.busy = false;
    this.stepInFlight = false;
    this.fastForwardProgress = null;
    this.onUpdate = null;
    this.worker = null;
    this.fallbackSim = null;
    this._reqCounter = 0;
    this._pendingResolvers = new Map();

    this._initBackend();
  }

  _initBackend() {
    if (typeof Worker !== "undefined" && location.protocol !== "file:") {
      try {
        this.worker = new Worker(new URL("./fluid-worker.js", import.meta.url), {
          type: "module",
        });
        this.worker.addEventListener("message", (ev) => this._handleWorkerMessage(ev.data));
        this.worker.addEventListener("error", () => {
          this.worker = null;
          this._ensureFallback();
        });
        return;
      } catch {
        this.worker = null;
      }
    }
    this._ensureFallback();
  }

  _ensureFallback() {
    if (!this.fallbackSim) {
      this.fallbackSim = new CavityFluidSimulator(this.n, this.reynolds, {
        psiThreshold: this.psiThreshold,
        persistenceTau: this.persistenceTau,
        sampleDt: this.sampleDt,
      });
    }
  }

  get history() {
    return this.store.history;
  }

  get liveNodes() {
    return this.store.liveNodes;
  }

  get currentLiveNode() {
    return this.store.currentLiveNode;
  }

  get lastTransitionPerfMs() {
    return this.store.lastTransitionPerfMs;
  }

  _applyPayload(p, perfNow, inPlace = false) {
    if (p.psi) this.psi = p.psi;
    if (p.omega) this.omega = p.omega;
    if (p.px) {
      this.px = p.px;
      this.py = p.py;
      this.pxPrev = p.pxPrev;
      this.pyPrev = p.pyPrev;
    }
    if (typeof p.cfl === "number") this.cfl = p.cfl;
    if (typeof p.cellRe === "number") this.cellRe = p.cellRe;
    if (typeof p.dt === "number") this.dt = p.dt;
    this.time = p.time;
    this.store.ingestSample({
      time: p.time,
      topo: p.topo,
      energy: p.energy,
      enstrophy: p.enstrophy,
      psi: p.psi,
      omega: p.omega,
      segmentBreak: Boolean(p.segmentBreak),
      perfNowMs: perfNow,
      inPlaceUpdate: inPlace,
    });
  }

  _handleWorkerMessage(msg) {
    const now = performance.now();
    if (msg.type === "batchReady") {
      this.n = msg.gridN;
      this.h = 1.0 / (this.n - 1);
      this.uLid = msg.uLid;
      if (msg.reset) this.store.reset();
      for (const p of msg.batch) this._applyPayload(p, now, false);
      this.busy = false;
      this.stepInFlight = false;
    } else if (msg.type === "samples") {
      for (const p of msg.batch) this._applyPayload(p, now, false);
      this.stepInFlight = false;
    } else if (msg.type === "fastForwardChunk") {
      for (const p of msg.batch) this._applyPayload(p, now, false);
      this.fastForwardProgress = msg.finished ? null : { done: msg.done, total: msg.total };
      if (msg.finished) {
        this.busy = false;
        this.stepInFlight = false;
      }
    } else if (msg.type === "inPlaceUpdated") {
      this._applyPayload(msg.payload, now, true);
    } else if (msg.type === "reextracted") {
      this.cfl = msg.cfl;
      this.cellRe = msg.cellRe;
      if (this.history.length > 0) {
        const last = this.history[this.history.length - 1];
        this.store.ingestSample({
          time: last.time,
          topo: msg.topo,
          energy: msg.energy,
          enstrophy: msg.enstrophy,
          psi: this.psi,
          omega: this.omega,
          segmentBreak: true,
          perfNowMs: now,
          inPlaceUpdate: true,
        });
      }
    } else if (msg.type === "error") {
      this.busy = false;
      this.stepInFlight = false;
      this.fastForwardProgress = null;
    }

    if (msg.reqId && this._pendingResolvers.has(msg.reqId) && !this.busy) {
      const resolve = this._pendingResolvers.get(msg.reqId);
      this._pendingResolvers.delete(msg.reqId);
      resolve();
    }
    if (this.onUpdate) this.onUpdate();
  }

  initAndSpinup({
    gridN = this.n,
    reynolds = this.reynolds,
    spinup = true,
    perturb = true,
    warmSamples = 45,
  } = {}) {
    this.n = gridN;
    this.h = 1.0 / (gridN - 1);
    this.reynolds = reynolds;
    if (this.worker) {
      this.busy = true;
      const reqId = ++this._reqCounter;
      return new Promise((resolve) => {
        this._pendingResolvers.set(reqId, resolve);
        this.worker.postMessage({
          type: "initAndSpinup",
          reqId,
          gridN,
          reynolds,
          psiThreshold: this.psiThreshold,
          persistenceTau: this.persistenceTau,
          sampleDt: this.sampleDt,
          spinup,
          perturb,
          warmSamples,
        });
      });
    }
    this._ensureFallback();
    this.fallbackSim.psiThreshold = this.psiThreshold;
    this.fallbackSim.persistenceTau = this.persistenceTau;
    this.fallbackSim.initGrid(gridN, reynolds);
    if (spinup) this.fallbackSim.quickSpinup(perturb);
    else {
      this.fallbackSim.resetFlow();
      this.fallbackSim.recordSample(performance.now());
    }
    for (let i = 0; i < warmSamples; i++) this.fallbackSim.advanceOneSample(performance.now(), true);
    this._syncFromFallback();
    if (this.onUpdate) this.onUpdate();
    return Promise.resolve();
  }

  _syncFromFallback() {
    const s = this.fallbackSim;
    this.psi = Float32Array.from(s.psi);
    this.omega = Float32Array.from(s.omega);
    this.uLid = Float32Array.from(s.uLid);
    this.px = Float32Array.from(s.px);
    this.py = Float32Array.from(s.py);
    this.pxPrev = Float32Array.from(s.pxPrev);
    this.pyPrev = Float32Array.from(s.pyPrev);
    this.cfl = s.maxCfl();
    this.cellRe = s.cellReynolds;
    this.dt = s.dt;
    this.time = s.time;
    this.store = s.store;
  }

  requestStepSamples(count = 1) {
    if (this.busy || this.stepInFlight) return;
    if (this.worker) {
      this.stepInFlight = true;
      this.worker.postMessage({ type: "stepSamples", count });
      return;
    }
    this._ensureFallback();
    for (let i = 0; i < count; i++) this.fallbackSim.advanceOneSample(performance.now(), true);
    this._syncFromFallback();
    if (this.onUpdate) this.onUpdate();
  }

  fastForward(samples = 500) {
    if (this.busy) return Promise.resolve();
    if (this.worker) {
      this.busy = true;
      this.fastForwardProgress = { done: 0, total: samples };
      const reqId = ++this._reqCounter;
      return new Promise((resolve) => {
        this._pendingResolvers.set(reqId, resolve);
        this.worker.postMessage({ type: "fastForward", reqId, samples });
      });
    }
    this._ensureFallback();
    for (let i = 0; i < samples; i++) this.fallbackSim.advanceOneSample(performance.now(), i === samples - 1);
    this._syncFromFallback();
    if (this.onUpdate) this.onUpdate();
    return Promise.resolve();
  }

  setParams({ reynolds, psiThreshold, persistenceTau }) {
    if (typeof reynolds === "number") this.reynolds = reynolds;
    if (typeof psiThreshold === "number") this.psiThreshold = psiThreshold;
    if (typeof persistenceTau === "number") this.persistenceTau = persistenceTau;
    if (this.worker) {
      this.worker.postMessage({
        type: "setParams",
        reynolds: this.reynolds,
        psiThreshold: this.psiThreshold,
        persistenceTau: this.persistenceTau,
      });
      return;
    }
    if (this.fallbackSim) {
      this.fallbackSim.reynolds = this.reynolds;
      this.fallbackSim.psiThreshold = this.psiThreshold;
      this.fallbackSim.persistenceTau = this.persistenceTau;
      this.fallbackSim.recordSample(performance.now(), { segmentBreak: true, inPlaceUpdate: true });
      this._syncFromFallback();
      if (this.onUpdate) this.onUpdate();
    }
  }

  injectImpulse(x, y, strength, radius, paused = false) {
    if (this.worker) {
      this.worker.postMessage({ type: "impulse", x, y, strength, radius, paused });
      return;
    }
    if (this.fallbackSim) {
      this.fallbackSim.injectImpulse(x, y, strength, radius, true);
      if (paused) {
        this.fallbackSim.recordSample(performance.now(), { segmentBreak: true, inPlaceUpdate: true });
      }
      this._syncFromFallback();
      if (this.onUpdate) this.onUpdate();
    }
  }

  restoreToNodeState(nodeId) {
    if (nodeId < 0 || nodeId >= this.liveNodes.length) return false;
    const nd = this.liveNodes[nodeId];
    if (!nd || !nd.repPsi || !nd.repOmega) return false;
    if (this.worker) {
      this.worker.postMessage({
        type: "restoreField",
        psi: Float32Array.from(nd.repPsi),
        omega: Float32Array.from(nd.repOmega),
      });
      return true;
    }
    if (this.fallbackSim && this.fallbackSim.restoreFieldBuffers(nd.repPsi, nd.repOmega)) {
      this.fallbackSim.recordSample(performance.now(), { segmentBreak: true, inPlaceUpdate: true });
      this._syncFromFallback();
      if (this.onUpdate) this.onUpdate();
      return true;
    }
    return false;
  }

  getLiveGraphObject(maxIdx = this.history.length - 1) {
    return this.store.buildGraphUpTo(maxIdx);
  }

  findFieldForFrame(targetIdx) {
    return this.store.findFieldForFrame(targetIdx);
  }

  exportToTfdaCase() {
    const tmp = Object.create(CavityFluidSimulator.prototype);
    tmp.store = this.store;
    tmp.reynolds = this.reynolds;
    tmp.persistenceTau = this.persistenceTau;
    tmp.sampleDt = this.sampleDt;
    return tmp.exportToTfdaCase();
  }

  exportSimulatedTsvFiles() {
    const tmp = Object.create(CavityFluidSimulator.prototype);
    tmp.store = this.store;
    tmp.reynolds = this.reynolds;
    return tmp.exportSimulatedTsvFiles();
  }
}

// ---------------------------------------------------------------------------
// High-DPI Canvas Renderers
// ---------------------------------------------------------------------------

function rdbuColor(val, lim) {
  const t = Math.max(-1, Math.min(1, val / lim));
  if (t < 0) {
    const s = -t;
    return [
      Math.round(248 * (1 - s) + 23 * s),
      Math.round(250 * (1 - s) + 92 * s),
      Math.round(252 * (1 - s) + 168 * s),
    ];
  }
  const s = t;
  return [
    Math.round(248 * (1 - s) + 185 * s),
    Math.round(250 * (1 - s) + 48 * s),
    Math.round(252 * (1 - s) + 28 * s),
  ];
}

function speedColor(mag, maxMag) {
  const t = Math.max(0, Math.min(1, Math.sqrt(mag / Math.max(1e-9, maxMag))));
  return [
    Math.round(15 + 225 * Math.pow(t, 1.6)),
    Math.round(28 + 185 * t),
    Math.round(68 + 130 * (1 - 0.55 * t)),
  ];
}

function strokeIsoContour(ctx, field, n, level, x0, y0, boxSize) {
  const segs = marchingSquaresSegments(field, n, level);
  if (!segs.length) return;
  ctx.beginPath();
  for (let k = 0; k < segs.length; k += 4) {
    ctx.moveTo(x0 + segs[k] * boxSize, y0 + (1.0 - segs[k + 1]) * boxSize);
    ctx.lineTo(x0 + segs[k + 2] * boxSize, y0 + (1.0 - segs[k + 3]) * boxSize);
  }
  ctx.stroke();
}

let offscreenCanvas = null;
let cachedImageData = null;

function renderFieldToOffscreen(psi, omega, uLid, n, h, fieldMode) {
  if (!offscreenCanvas) offscreenCanvas = document.createElement("canvas");
  if (offscreenCanvas.width !== n || offscreenCanvas.height !== n) {
    offscreenCanvas.width = n;
    offscreenCanvas.height = n;
    cachedImageData = null;
  }
  const octx = offscreenCanvas.getContext("2d");
  if (!cachedImageData) cachedImageData = octx.createImageData(n, n);
  const data = cachedImageData.data;

  let psiMin = -0.05;
  let psiMax = 0.001;
  for (let idx = 0; idx < n * n; idx++) {
    if (psi[idx] < psiMin) psiMin = psi[idx];
    if (psi[idx] > psiMax) psiMax = psi[idx];
  }

  for (let j = 0; j < n; j++) {
    const imgRow = (n - 1 - j) * n;
    const simRow = j * n;
    for (let i = 0; i < n; i++) {
      let rgb;
      if (fieldMode === "vorticity") {
        rgb = rdbuColor(omega[simRow + i], 12.0);
      } else if (fieldMode === "psi") {
        const pv = psi[simRow + i];
        rgb = pv < 0 ? rdbuColor(pv, Math.abs(psiMin)) : rdbuColor(pv, Math.max(1e-4, psiMax));
      } else {
        // Exact no-slip wall velocities: 0 on stationary walls, uLid on moving top lid (fixes Codex F25)
        let u = 0.0;
        let v = 0.0;
        if (j === n - 1) {
          u = uLid ? uLid[i] : 1.0;
        } else if (j > 0 && i > 0 && i < n - 1) {
          const c = simRow + i;
          u = (psi[c + n] - psi[c - n]) / (2 * h);
          v = -(psi[c + 1] - psi[c - 1]) / (2 * h);
        }
        rgb = speedColor(Math.hypot(u, v), 1.0);
      }
      const pOff = (imgRow + i) * 4;
      data[pOff] = rgb[0];
      data[pOff + 1] = rgb[1];
      data[pOff + 2] = rgb[2];
      data[pOff + 3] = 255;
    }
  }
  octx.putImageData(cachedImageData, 0, 0);
  return { psiMin, psiMax };
}

export function drawFluidField(
  canvas,
  sim,
  topo,
  {
    fieldMode = "vorticity",
    showStreamlines = true,
    showParticles = true,
    showCritical = true,
    overridePsi = null,
    overrideOmega = null,
    activeBorderColor = null,
    fieldCaption = "",
    lang = "en",
  } = {}
) {
  const parentW = canvas.parentElement?.clientWidth || 420;
  if (parentW < 20) return null;
  const targetH = Math.min(465, Math.max(335, parentW));
  const { ctx, width, height } = setupHiDPICanvas(canvas, targetH);
  const padT = 26;
  const padB = 18;
  const padX = 16;
  const boxSize = Math.max(140, Math.min(width - 2 * padX, height - padT - padB));
  const x0 = Math.round((width - boxSize) / 2);
  const y0 = padT;

  const N = sim.n;
  const psi = overridePsi || sim.psi;
  const omega = overrideOmega || sim.omega;
  if (!psi || !omega || psi.length !== N * N) return { x0, y0, boxSize };

  const { psiMin, psiMax } = renderFieldToOffscreen(psi, omega, sim.uLid, N, sim.h, fieldMode);

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(offscreenCanvas, x0, y0, boxSize, boxSize);

  ctx.beginPath();
  ctx.rect(x0, y0, boxSize, boxSize);
  ctx.clip();

  if (showStreamlines) {
    ctx.strokeStyle =
      fieldMode === "speed" ? "rgba(241, 245, 249, 0.55)" : "rgba(15, 23, 42, 0.72)";
    ctx.lineWidth = 1.05;
    const nNeg = 9;
    for (let k = 1; k <= nNeg; k++) {
      const lvl = psiMin * 0.94 * Math.pow(k / nNeg, 1.35);
      if (lvl < -5e-5) strokeIsoContour(ctx, psi, N, lvl, x0, y0, boxSize);
    }

    const posFloor = Math.max(1e-5, sim.psiThreshold || 2e-5);
    if (psiMax > posFloor) {
      ctx.strokeStyle = fieldMode === "speed" ? "#fde047" : "#d97706";
      ctx.lineWidth = 1.45;
      const lo = Math.log10(posFloor);
      const hi = Math.log10(Math.max(posFloor * 1.8, psiMax * 0.92));
      const nPos = 5;
      for (let k = 0; k < nPos; k++) {
        const lvl = Math.pow(10, lo + ((hi - lo) * k) / Math.max(1, nPos - 1));
        strokeIsoContour(ctx, psi, N, lvl, x0, y0, boxSize);
      }
    }
  }

  if (showParticles && sim.px) {
    ctx.strokeStyle =
      fieldMode === "speed" ? "rgba(255, 255, 255, 0.75)" : "rgba(15, 23, 42, 0.55)";
    ctx.fillStyle =
      fieldMode === "speed" ? "rgba(255, 255, 255, 0.9)" : "rgba(15, 23, 42, 0.78)";
    ctx.lineWidth = 1.1;
    for (let p = 0; p < sim.numParticles; p++) {
      const sx = x0 + sim.px[p] * boxSize;
      const sy = y0 + (1.0 - sim.py[p]) * boxSize;
      const px0 = x0 + sim.pxPrev[p] * boxSize;
      const py0 = y0 + (1.0 - sim.pyPrev[p]) * boxSize;
      const dx = sx - px0;
      const dy = sy - py0;
      ctx.beginPath();
      ctx.moveTo(sx - dx * 2.5, sy - dy * 2.5);
      ctx.lineTo(sx, sy);
      ctx.stroke();
      ctx.fillRect(sx - 1, sy - 1, 2.2, 2.2);
    }
  }

  // Monitored corner regions: c0 = TL, c1 = BL, c2 = BR (arXiv:2502.00664 Eq. 7)
  if (showCritical && topo) {
    const names = lang === "ja" ? CORNER_NAMES_JA : CORNER_NAMES_EN;
    const cornerBoxes = [
      { label: names[0], x: x0 + boxSize * 0.01, y: y0 + boxSize * 0.06, w: boxSize * 0.28, h: boxSize * 0.32 },
      { label: names[1], x: x0 + boxSize * 0.01, y: y0 + boxSize * 0.68, w: boxSize * 0.31, h: boxSize * 0.31 },
      { label: names[2], x: x0 + boxSize * 0.68, y: y0 + boxSize * 0.68, w: boxSize * 0.31, h: boxSize * 0.31 },
    ];
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "rgba(15, 23, 42, 0.42)";
    ctx.lineWidth = 1.1;
    ctx.font = "700 10.2px Consolas, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    for (let c = 0; c < 3; c++) {
      const b = cornerBoxes[c];
      ctx.strokeRect(b.x, b.y, b.w, b.h);
      const pillY = c === 0 ? b.y + b.h - 18 : b.y + 3;
      ctx.fillStyle = "rgba(255, 255, 255, 0.88)";
      ctx.fillRect(b.x + 3, pillY, 78, 15);
      ctx.fillStyle = "#0f172a";
      ctx.fillText(`${b.label}=${topo.corners[c]}`, b.x + 6, pillY + 11);
    }
    ctx.restore();

    const px = x0 + topo.primary.x * boxSize;
    const py = y0 + (1.0 - topo.primary.y) * boxSize;
    ctx.beginPath();
    ctx.arc(px, py, 5.5, 0, 2 * Math.PI);
    ctx.fillStyle = "#0f172a";
    ctx.fill();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    for (const ec of topo.ellipticCenters || []) {
      const ex = x0 + ec.x * boxSize;
      const ey = y0 + (1.0 - ec.y) * boxSize;
      ctx.beginPath();
      ctx.arc(ex, ey, 5.0, 0, 2 * Math.PI);
      ctx.fillStyle = "#f59e0b";
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = "#0f172a";
      ctx.stroke();
    }

    for (const sp of topo.saddlePoints || []) {
      const sx = x0 + sp.x * boxSize;
      const sy = y0 + (1.0 - sp.y) * boxSize;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 3.4;
      ctx.beginPath();
      ctx.moveTo(sx - 5, sy - 5);
      ctx.lineTo(sx + 5, sy + 5);
      ctx.moveTo(sx + 5, sy - 5);
      ctx.lineTo(sx - 5, sy + 5);
      ctx.stroke();
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }
  }
  ctx.restore();

  ctx.strokeStyle = activeBorderColor || "#1e293b";
  ctx.lineWidth = activeBorderColor ? 2.6 : 1.8;
  ctx.strokeRect(x0, y0, boxSize, boxSize);

  ctx.strokeStyle = "#c2410c";
  ctx.lineWidth = 3.6;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x0 + boxSize, y0);
  ctx.stroke();

  ctx.fillStyle = "#c2410c";
  ctx.font = '700 11px "Segoe UI", sans-serif';
  ctx.textAlign = "center";
  ctx.fillText(
    fieldCaption ||
      (lang === "ja"
        ? "上蓋駆動 U(x) →   (クリック/ドラッグで渦インパルス注入)"
        : "Moving Top Lid U(x) →   (Click/drag inside cavity to inject vortex impulse)"),
    x0 + boxSize / 2,
    y0 - 8
  );

  return { x0, y0, boxSize };
}

/**
 * Render the actual extracted Merge-Tree hierarchy `topo.tree` (supporting arbitrary nested
 * saddle splits and multi-eddy corners rather than reconstructing only from capped codes).
 */
export function drawPlanarCotTree(canvas, topo, lang = "en") {
  if ((canvas.parentElement?.clientWidth || 0) < 20) return;
  const { ctx, width, height } = setupHiDPICanvas(canvas, 178);
  if (!topo) return;

  const names = lang === "ja" ? CORNER_NAMES_JA : CORNER_NAMES_EN;
  const rootX = width * 0.5;
  const rootY = 24;

  const rawBranches = topo.tree?.branches || [];
  const items = [{ kind: "core", label: "Core ψ<0", token: "c-", tree: null }];
  if (rawBranches.length > 0) {
    for (const br of rawBranches) {
      const c = br.corner ?? 0;
      items.push({ kind: "eddy", label: names[c] || `c+${c}`, corner: c, tree: br });
    }
  } else {
    for (let c = 0; c < 3; c++) {
      const code = topo.corners?.[c] || 0;
      if (code === 1) items.push({ kind: "eddy", label: names[c], corner: c, tree: { type: "leaf" } });
      else if (code === 2) {
        items.push({ kind: "eddy", label: names[c], corner: c, tree: { type: "leaf" } });
        items.push({ kind: "eddy", label: names[c], corner: c, tree: { type: "leaf" } });
      } else if (code === 3) {
        items.push({
          kind: "eddy",
          label: names[c],
          corner: c,
          tree: { type: "saddle", children: [{ type: "leaf" }, { type: "leaf" }] },
        });
      }
    }
  }

  const midY = 82;
  const spacing = width / (items.length + 1);

  const drawSubtree = (node, cx, cy, spanW, depth, cornerIdx) => {
    const isSaddle = node && node.type === "saddle" && node.children?.length >= 2;
    if (isSaddle && depth < 2) {
      const kids = node.children;
      const ny = cy + 44;
      for (let k = 0; k < kids.length; k++) {
        const frac = kids.length === 1 ? 0 : k / (kids.length - 1) - 0.5;
        const kx = cx + frac * spanW;
        ctx.strokeStyle = "#c2410c";
        ctx.lineWidth = 1.45;
        ctx.beginPath();
        ctx.moveTo(cx, cy + 10);
        ctx.lineTo(kx, ny - 9);
        ctx.stroke();
        drawSubtree(kids[k], kx, ny, spanW * 0.52, depth + 1, k === 0 ? cornerIdx : -1);
      }
    }
    const r = depth === 0 ? 11.5 : 8.5;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, 2 * Math.PI);
    ctx.fillStyle = isSaddle ? "#c2410c" : depth === 0 ? "#007c83" : "#f59e0b";
    ctx.fill();
    ctx.strokeStyle = depth === 0 ? "#ffffff" : "#0f172a";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    ctx.fillStyle = depth === 0 || isSaddle ? "#ffffff" : "#0f172a";
    ctx.font = `700 ${depth === 0 ? 8.8 : 8}px Consolas, monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const lbl = isSaddle ? "b++" : cornerIdx >= 0 ? `c+${cornerIdx}` : "L-";
    ctx.fillText(lbl, cx, cy + 0.5);
  };

  for (let idx = 0; idx < items.length; idx++) {
    const bx = spacing * (idx + 1);
    const it = items[idx];
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(rootX, rootY + 12);
    ctx.lineTo(bx, midY - 12);
    ctx.stroke();

    if (it.kind === "core") {
      ctx.beginPath();
      ctx.arc(bx, midY, 11.5, 0, 2 * Math.PI);
      ctx.fillStyle = "#173b56";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.3;
      ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = "700 8.8px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("c-", bx, midY + 0.5);
      ctx.fillStyle = "#334155";
      ctx.font = '600 9.5px "Segoe UI", sans-serif';
      ctx.fillText(it.label, bx, midY + 21);
    } else {
      const span = Math.min(46, spacing * 0.72);
      drawSubtree(it.tree, bx, midY, span, 0, it.corner);
      ctx.font = '600 9.5px "Segoe UI", sans-serif';
      const tw = ctx.measureText(it.label).width + 6;
      ctx.fillStyle = "rgba(251, 253, 255, 0.92)";
      ctx.fillRect(bx - tw / 2, midY - 30, tw, 13);
      ctx.fillStyle = "#334155";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(it.label, bx, midY - 23.5);
    }
  }

  ctx.beginPath();
  ctx.roundRect(rootX - 34, rootY - 11, 68, 22, 5);
  ctx.fillStyle = "#0f172a";
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 10.2px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("Root B+", rootX, rootY);

  ctx.fillStyle = "#0f4c5c";
  ctx.font = "700 10.2px Consolas, monospace";
  ctx.textAlign = "left";
  ctx.fillText(`COT: ${topo.cot}`, 10, height - 8);
}

/**
 * Render the instantaneous 0D Streamfunction Persistence Diagram (death vs. birth)
 * showing the diagonal b = d, the shaded persistence simplification band b - d < tau,
 * surviving corner eddies (teal circles), surviving b++ saddles (orange diamonds),
 * and pruned sub-threshold ripples (gray dots).
 */
export function drawPersistenceDiagram(canvas, topo, tau = 1.5e-4, lang = "en") {
  if ((canvas.parentElement?.clientWidth || 0) < 20) return;
  const { ctx, width, height } = setupHiDPICanvas(canvas, 178);
  const padL = 44;
  const padR = 14;
  const padT = 18;
  const padB = 26;
  const plotW = Math.max(40, width - padL - padR);
  const plotH = Math.max(40, height - padT - padB);

  const pairs = (topo?.persistencePairs || []).filter((p) => p.kind !== "primary_core");
  let maxVal = Math.max(tau * 3.5, 2e-3);
  for (const p of pairs) {
    if (p.birth > maxVal) maxVal = p.birth * 1.08;
  }

  const toX = (d) => padL + Math.max(0, Math.min(1, d / maxVal)) * plotW;
  const toY = (b) => padT + plotH - Math.max(0, Math.min(1, b / maxVal)) * plotH;

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(padL, padT, plotW, plotH);

  // Shaded sub-threshold persistence band: 0 <= b - d <= tau
  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, plotW, plotH);
  ctx.clip();

  ctx.fillStyle = "rgba(226, 232, 240, 0.72)";
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(0));
  ctx.lineTo(toX(maxVal), toY(maxVal));
  ctx.lineTo(toX(maxVal - tau), toY(maxVal));
  ctx.lineTo(toX(0), toY(tau));
  ctx.closePath();
  ctx.fill();

  // Diagonal b = d
  ctx.strokeStyle = "#94a3b8";
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(0));
  ctx.lineTo(toX(maxVal), toY(maxVal));
  ctx.stroke();

  // Persistence threshold line b = d + tau
  ctx.strokeStyle = "#c2410c";
  ctx.lineWidth = 1.25;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(tau));
  ctx.lineTo(toX(maxVal - tau), toY(maxVal));
  ctx.stroke();
  ctx.setLineDash([]);

  for (const p of pairs) {
    const px = toX(p.death);
    const py = toY(p.birth);
    if (!p.survived) {
      ctx.beginPath();
      ctx.arc(px, py, 3.0, 0, 2 * Math.PI);
      ctx.fillStyle = "rgba(100, 116, 139, 0.55)";
      ctx.fill();
    } else if (p.kind === "internal_saddle" || p.kind === "core_split") {
      // Orange diamond for surviving figure-eight saddle b++
      ctx.beginPath();
      ctx.moveTo(px, py - 5.2);
      ctx.lineTo(px + 5.2, py);
      ctx.lineTo(px, py + 5.2);
      ctx.lineTo(px - 5.2, py);
      ctx.closePath();
      ctx.fillStyle = "#ea580c";
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.1;
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.arc(px, py, 4.4, 0, 2 * Math.PI);
      ctx.fillStyle = "#007c83";
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.1;
      ctx.stroke();
    }
  }
  ctx.restore();

  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  ctx.fillStyle = "#334155";
  ctx.font = '700 10px "Segoe UI", sans-serif';
  ctx.textAlign = "left";
  ctx.fillText(
    lang === "ja"
      ? `流関数パーシステンス図 (τ=${tau.toExponential(1)})`
      : `ψ Persistence Diagram (τ=${tau.toExponential(1)})`,
    padL,
    12
  );

  ctx.fillStyle = "#64748b";
  ctx.font = "9.2px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.fillText(lang === "ja" ? "消滅鞍点 ψ_sad" : "Death / saddle ψ", padL + plotW / 2, height - 5);
  ctx.textAlign = "right";
  ctx.fillText(maxVal.toExponential(1), padL - 4, padT + 7);
  ctx.fillText("0", padL - 4, padT + plotH);

  ctx.save();
  ctx.translate(11, padT + plotH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText(lang === "ja" ? "誕生極値 ψ_ext" : "Birth ψ", 0, 0);
  ctx.restore();
}

let thumbOffscreen = null;
let thumbImageData = null;

export function drawStateThumbnail(canvas, nodeObj, gridN, caption = "") {
  if ((canvas.parentElement?.clientWidth || 0) < 20) return;
  const { ctx, width, height } = setupHiDPICanvas(canvas, 130);
  if (!nodeObj || !nodeObj.repPsi || !nodeObj.repOmega) {
    ctx.fillStyle = "#64748b";
    ctx.font = '11px "Segoe UI", sans-serif';
    ctx.textAlign = "center";
    ctx.fillText("No field snapshot", width / 2, height / 2);
    return;
  }
  const N = gridN;
  if (nodeObj.repPsi.length !== N * N) return;

  if (!thumbOffscreen) thumbOffscreen = document.createElement("canvas");
  if (thumbOffscreen.width !== N || thumbOffscreen.height !== N) {
    thumbOffscreen.width = N;
    thumbOffscreen.height = N;
    thumbImageData = null;
  }
  const octx = thumbOffscreen.getContext("2d");
  if (!thumbImageData) thumbImageData = octx.createImageData(N, N);
  const data = thumbImageData.data;
  const psi = nodeObj.repPsi;
  const omega = nodeObj.repOmega;

  let psiMin = -0.05;
  let psiMax = 0.001;
  for (let i = 0; i < N * N; i++) {
    if (psi[i] < psiMin) psiMin = psi[i];
    if (psi[i] > psiMax) psiMax = psi[i];
  }
  for (let j = 0; j < N; j++) {
    const imgRow = (N - 1 - j) * N;
    const simRow = j * N;
    for (let i = 0; i < N; i++) {
      const rgb = rdbuColor(omega[simRow + i], 12.0);
      const off = (imgRow + i) * 4;
      data[off] = rgb[0];
      data[off + 1] = rgb[1];
      data[off + 2] = rgb[2];
      data[off + 3] = 255;
    }
  }
  octx.putImageData(thumbImageData, 0, 0);

  const topPad = caption ? 15 : 4;
  const boxSize = Math.min(width - 8, height - topPad - 4);
  const x0 = Math.round((width - boxSize) / 2);
  const y0 = topPad;

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(thumbOffscreen, x0, y0, boxSize, boxSize);
  ctx.beginPath();
  ctx.rect(x0, y0, boxSize, boxSize);
  ctx.clip();

  ctx.strokeStyle = "rgba(15, 23, 42, 0.72)";
  ctx.lineWidth = 0.85;
  for (let k = 1; k <= 6; k++) {
    const lvl = psiMin * 0.92 * Math.pow(k / 6, 1.35);
    if (lvl < -5e-5) strokeIsoContour(ctx, psi, N, lvl, x0, y0, boxSize);
  }
  if (psiMax > 2e-5) {
    ctx.strokeStyle = "#d97706";
    ctx.lineWidth = 1.25;
    const lo = Math.log10(2e-5);
    const hi = Math.log10(Math.max(4e-5, psiMax * 0.9));
    for (let k = 0; k < 4; k++) {
      strokeIsoContour(ctx, psi, N, Math.pow(10, lo + ((hi - lo) * k) / 3), x0, y0, boxSize);
    }
  }

  const topo = nodeObj.repTopo;
  if (topo) {
    for (const ec of topo.ellipticCenters || []) {
      ctx.beginPath();
      ctx.arc(x0 + ec.x * boxSize, y0 + (1 - ec.y) * boxSize, 3.2, 0, 2 * Math.PI);
      ctx.fillStyle = "#f59e0b";
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 0.9;
      ctx.stroke();
    }
    for (const sp of topo.saddlePoints || []) {
      const sx = x0 + sp.x * boxSize;
      const sy = y0 + (1 - sp.y) * boxSize;
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(sx - 3.5, sy - 3.5);
      ctx.lineTo(sx + 3.5, sy + 3.5);
      ctx.moveTo(sx + 3.5, sy - 3.5);
      ctx.lineTo(sx - 3.5, sy + 3.5);
      ctx.stroke();
    }
  }
  ctx.restore();

  ctx.strokeStyle = nodeRankColor(nodeObj.id ?? 0);
  ctx.lineWidth = 2.4;
  ctx.strokeRect(x0, y0, boxSize, boxSize);

  if (caption) {
    ctx.fillStyle = "#173b56";
    ctx.font = "700 10px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.fillText(caption, width / 2, 11);
  }
}

export function drawIntegratedSimTimeline(
  canvas,
  history,
  viewIndex,
  lang = "en",
  highlightIndices = []
) {
  if ((canvas.parentElement?.clientWidth || 0) < 20) return null;
  const { ctx, width, height } = setupHiDPICanvas(canvas, 180);
  const padL = 68;
  const padR = 18;
  const padT = 12;
  const padB = 24;
  const plotW = Math.max(40, width - padL - padR);
  const plotH = height - padT - padB;

  if (!history || history.length < 2) {
    ctx.fillStyle = "#64748b";
    ctx.font = '12px "Segoe UI", sans-serif';
    ctx.fillText("Recording simulation trajectory...", padL, padT + 30);
    return null;
  }

  const n = history.length;
  const tMin = history[0].time;
  const tMax = Math.max(tMin + 1e-4, history[n - 1].time);
  const xOfIdx = (idx) => padL + (idx / Math.max(1, n - 1)) * plotW;

  const barY = padT;
  const barH = 22;
  let segStart = 0;
  for (let i = 1; i <= n; i++) {
    if (i === n || history[i].nodeId !== history[segStart].nodeId) {
      const x1 = xOfIdx(segStart);
      const x2 = xOfIdx(Math.min(n - 1, i));
      ctx.fillStyle = nodeRankColor(history[segStart].nodeId);
      ctx.fillRect(x1, barY, Math.max(1.5, x2 - x1 + 0.5), barH);
      segStart = i;
    }
  }
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, barY, plotW, barH);

  ctx.fillStyle = "#173b56";
  ctx.font = '700 10.5px "Segoe UI", sans-serif';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("COT S(t)", padL - 7, barY + barH / 2);

  const chTop = barY + barH + 10;
  const chH = Math.max(48, plotH - barH - 10);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(padL, chTop, plotW, chH);
  ctx.strokeStyle = "#dbe3ec";
  ctx.strokeRect(padL, chTop, plotW, chH);

  ctx.save();
  for (let i = 1; i < n; i++) {
    if (history[i].segmentBreak) {
      const x = xOfIdx(i);
      ctx.strokeStyle = "rgba(180, 83, 9, 0.7)";
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 2]);
      ctx.beginPath();
      ctx.moveTo(x, barY);
      ctx.lineTo(x, chTop + chH);
      ctx.stroke();
    } else if (history[i].nodeId !== history[i - 1].nodeId) {
      const x = xOfIdx(i);
      ctx.strokeStyle = "rgba(100, 116, 139, 0.32)";
      ctx.lineWidth = 0.9;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(x, barY + barH);
      ctx.lineTo(x, chTop + chH);
      ctx.stroke();
    }
  }
  if (highlightIndices.length > 0) {
    ctx.setLineDash([]);
    ctx.strokeStyle = "rgba(234, 88, 12, 0.85)";
    ctx.lineWidth = 1.8;
    for (const idx of highlightIndices) {
      if (idx >= 0 && idx < n) {
        const x = xOfIdx(idx);
        ctx.beginPath();
        ctx.moveTo(x, barY);
        ctx.lineTo(x, chTop + chH);
        ctx.stroke();
      }
    }
  }
  ctx.restore();

  const plotCurve = (getter, color, dashed = false) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = getter(history[i]);
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const span = hi - lo;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.45;
    if (dashed) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    const step = Math.max(1, Math.floor(n / plotW));
    for (let i = 0; i < n; i += step) {
      const x = xOfIdx(i);
      const norm = span > 1e-11 ? (getter(history[i]) - lo) / span : 0.5;
      const y = chTop + chH - 5 - norm * (chH - 10);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  };

  plotCurve((h) => h.energy, "#007c83", false);
  plotCurve((h) => h.enstrophy, "#c47a1c", true);
  plotCurve((h) => h.totalPersistence || 0, "#6b4c9a", false);

  ctx.fillStyle = "#334155";
  ctx.font = '600 9.5px "Segoe UI", sans-serif';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("E, Z, P(t)", padL - 7, chTop + chH / 2);

  ctx.fillStyle = "#475569";
  ctx.font = "10px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const nTicks = Math.min(7, Math.max(3, Math.floor(plotW / 115)));
  for (let k = 0; k <= nTicks; k++) {
    const idx = Math.round(((n - 1) * k) / nTicks);
    const x = xOfIdx(idx);
    ctx.fillText(history[idx].time.toFixed(1), x, padT + plotH + 5);
  }

  const cIdx = Math.max(0, Math.min(n - 1, viewIndex));
  const cx = xOfIdx(cIdx);
  ctx.strokeStyle = "#dc2626";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(cx, padT - 2);
  ctx.lineTo(cx, padT + plotH + 2);
  ctx.stroke();

  if (cIdx < n - 1) {
    ctx.fillStyle = "rgba(220, 38, 38, 0.92)";
    ctx.font = '700 10px "Segoe UI", sans-serif';
    ctx.textAlign = cx > padL + plotW - 110 ? "right" : "left";
    ctx.fillText(
      lang === "ja" ? "履歴巻戻し (流場+グラフ)" : "REPLAY (Field + Graph)",
      cx + (cx > padL + plotW - 110 ? -5 : 5),
      chTop + 6
    );
  }

  return { padL, plotW, n, tMin, tMax };
}
