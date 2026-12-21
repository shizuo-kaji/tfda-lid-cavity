// DOM-free 2D incompressible lid-driven cavity Navier-Stokes (psi-omega) solver and
// fixed-clock TFDA trajectory store. Shared by browser Web Worker, main UI, and Node parity tests.
// Matches src/lid_cavity/simulation.py (3-stage SSP-RK3 + DST-I Spectral IMEX-CN, Arakawa Jacobian,
// 2nd-order Woods wall vorticity, 2D trapezoidal quadrature, and Merge-Tree topology extraction).

import { fftRadix2, mulberry32 } from "./kernels.js";
import { DEFAULT_CENTERS, extractFlowTopology } from "./topology.js";

export { DEFAULT_CENTERS };

export class TrajectoryHistoryStore {
  constructor({ maxHistory = 3000, maxFieldSnapshots = 180, sampleDt = 0.02 } = {}) {
    this.maxHistory = maxHistory;
    this.maxFieldSnapshots = maxFieldSnapshots;
    this.sampleDt = sampleDt;
    this.reset();
  }

  reset() {
    this.history = [];
    this.fieldQueue = [];
    this.cotToNodeId = new Map();
    this.liveNodes = [];
    this.liveEdges = new Map();
    this.totalLiveTransitions = 0;
    this.currentLiveNode = -1;
    this.prevLiveNode = -1;
    this.lastTransitionPerfMs = -1e9;
  }

  ingestSample({
    time,
    topo,
    energy,
    enstrophy,
    psi = null,
    omega = null,
    segmentBreak = false,
    perfNowMs = 0,
    inPlaceUpdate = false,
  }) {
    if (inPlaceUpdate && this.history.length > 0) {
      const last = this.history[this.history.length - 1];
      let nodeId = this.cotToNodeId.get(topo.cot);
      if (nodeId === undefined) {
        nodeId = this.liveNodes.length;
        this.cotToNodeId.set(topo.cot, nodeId);
        this.liveNodes.push({
          id: nodeId,
          state: topo.cot,
          rawCot: topo.rawCot,
          corners: topo.corners,
          samples: 0,
          runs: 0,
          exposure: 0,
          repPsi: psi ? Float32Array.from(psi) : null,
          repOmega: omega ? Float32Array.from(omega) : null,
          repTopo: topo,
          repTime: time,
        });
      }
      last.cot = topo.cot;
      last.rawCot = topo.rawCot;
      last.info = topo.info;
      last.nodeId = nodeId;
      last.corners = topo.corners;
      last.energy = energy;
      last.enstrophy = enstrophy;
      last.topo = topo;
      last.segmentBreak = true;
      if (psi && omega) {
        const hadSnap = Boolean(last.snapPsi);
        last.snapPsi = Float32Array.from(psi);
        last.snapOmega = Float32Array.from(omega);
        if (!hadSnap) this._registerFieldHolder(last);
      }
      this.currentLiveNode = nodeId;
      return last;
    }

    const dtEst = this.sampleDt;
    let nodeId = this.cotToNodeId.get(topo.cot);
    if (nodeId === undefined) {
      nodeId = this.liveNodes.length;
      this.cotToNodeId.set(topo.cot, nodeId);
      this.liveNodes.push({
        id: nodeId,
        state: topo.cot,
        rawCot: topo.rawCot,
        corners: topo.corners,
        samples: 0,
        runs: 0,
        exposure: 0,
        repPsi: psi ? Float32Array.from(psi) : null,
        repOmega: omega ? Float32Array.from(omega) : null,
        repTopo: topo,
        repTime: time,
      });
    }
    const nd = this.liveNodes[nodeId];
    nd.samples += 1;
    nd.exposure += dtEst;
    if ((nd.samples === 4 || !nd.repPsi) && psi && omega) {
      nd.repPsi = Float32Array.from(psi);
      nd.repOmega = Float32Array.from(omega);
      nd.repTopo = topo;
      nd.repTime = time;
    }

    let transitioned = false;
    if (this.currentLiveNode < 0 || segmentBreak) {
      nd.runs += 1;
      this.prevLiveNode = segmentBreak ? -1 : this.prevLiveNode;
      this.currentLiveNode = nodeId;
    } else if (nodeId !== this.currentLiveNode) {
      nd.runs += 1;
      const eKey = `${this.currentLiveNode}:${nodeId}`;
      this.liveEdges.set(eKey, (this.liveEdges.get(eKey) || 0) + 1);
      this.totalLiveTransitions += 1;
      this.prevLiveNode = this.currentLiveNode;
      this.currentLiveNode = nodeId;
      this.lastTransitionPerfMs = perfNowMs;
      transitioned = true;
    }

    const keepField = Boolean(psi && omega && (this.history.length % 2 === 0 || transitioned || segmentBreak));
    const item = {
      time,
      cot: topo.cot,
      rawCot: topo.rawCot,
      info: topo.info,
      nodeId,
      prevNodeId: this.prevLiveNode,
      transitioned,
      segmentBreak,
      corners: topo.corners,
      energy,
      enstrophy,
      totalPersistence: topo.totalPersistence || 0,
      topo,
      snapPsi: keepField ? Float32Array.from(psi) : null,
      snapOmega: keepField ? Float32Array.from(omega) : null,
    };
    this.history.push(item);
    if (keepField) this._registerFieldHolder(item);

    if (this.history.length > this.maxHistory) {
      const removed = this.history.shift();
      if (removed && removed.snapPsi) {
        removed.snapPsi = null;
        removed.snapOmega = null;
      }
    }
    return item;
  }

  _registerFieldHolder(item) {
    this.fieldQueue.push(item);
    while (this.fieldQueue.length > this.maxFieldSnapshots) {
      const oldest = this.fieldQueue.shift();
      if (oldest && oldest !== item) {
        oldest.snapPsi = null;
        oldest.snapOmega = null;
      }
    }
  }

  /**
   * Locate the best stored (psi, omega) snapshot for replay index targetIdx, strictly
   * preferring frames with the exact same topological state nodeId (fixes Codex F11).
   */
  findFieldForFrame(targetIdx) {
    if (targetIdx < 0 || targetIdx >= this.history.length) {
      return { psi: null, omega: null, exactTime: null, isRepresentative: false };
    }
    const target = this.history[targetIdx];
    if (target.snapPsi && target.snapOmega) {
      return {
        psi: target.snapPsi,
        omega: target.snapOmega,
        exactTime: target.time,
        isRepresentative: false,
      };
    }
    const wantedNode = target.nodeId;
    for (let delta = 1; delta <= 6; delta++) {
      for (const sign of [-1, 1]) {
        const j = targetIdx + sign * delta;
        if (
          j >= 0 &&
          j < this.history.length &&
          this.history[j].nodeId === wantedNode &&
          this.history[j].snapPsi &&
          this.history[j].snapOmega
        ) {
          return {
            psi: this.history[j].snapPsi,
            omega: this.history[j].snapOmega,
            exactTime: this.history[j].time,
            isRepresentative: false,
          };
        }
      }
    }
    const nd = this.liveNodes[wantedNode];
    if (nd && nd.repPsi && nd.repOmega) {
      return {
        psi: nd.repPsi,
        omega: nd.repOmega,
        exactTime: nd.repTime ?? null,
        isRepresentative: true,
      };
    }
    return { psi: null, omega: null, exactTime: null, isRepresentative: false };
  }

  /**
   * Build the cumulative COT transition graph over history[0 .. maxIdx] (enabling true
   * historical graph rewind during timeline scrubbing, plus departure-weighted conditional
   * entropy matching Python src/lid_cavity/graph.py and order-2 Markov memory gain).
   */
  buildGraphUpTo(maxIdx = this.history.length - 1) {
    const k = this.liveNodes.length;
    if (!this.history.length || k === 0) {
      return {
        nodes: [],
        edges: [],
        invalidFrames: 0,
        totalTransitions: 0,
        totalSkipTransitions: 0,
        occupancyEntropy: 0,
        conditionalEntropy: null,
        markovMemory: { h1: null, h2: null, gain: null, triples: 0 },
      };
    }
    const end = Math.max(0, Math.min(this.history.length - 1, maxIdx));
    const sampleCounts = new Int32Array(k);
    const runCounts = new Int32Array(k);
    const edgeMap = new Map();
    const edgeOccurrences = new Map();
    const jumpSegments = [];
    let curSeg = [];
    let prev = -1;
    let totalTransitions = 0;

    for (let i = 0; i <= end; i++) {
      const item = this.history[i];
      const u = item.nodeId;
      sampleCounts[u]++;
      if (prev < 0 || item.segmentBreak) {
        runCounts[u]++;
        if (curSeg.length) jumpSegments.push(curSeg);
        curSeg = [u];
      } else if (u !== prev) {
        runCounts[u]++;
        const key = `${prev}:${u}`;
        edgeMap.set(key, (edgeMap.get(key) || 0) + 1);
        if (!edgeOccurrences.has(key)) edgeOccurrences.set(key, []);
        edgeOccurrences.get(key).push(i);
        totalTransitions++;
        curSeg.push(u);
      }
      prev = u;
    }
    if (curSeg.length) jumpSegments.push(curSeg);

    const activeGlobalToLocal = new Int32Array(k).fill(-1);
    const nodes = [];
    let totalValid = 0;
    for (let u = 0; u < k; u++) {
      if (sampleCounts[u] > 0 || end === this.history.length - 1) {
        const localId = nodes.length;
        activeGlobalToLocal[u] = localId;
        totalValid += sampleCounts[u];
        nodes.push({
          ...this.liveNodes[u],
          id: localId,
          globalId: u,
          samples: sampleCounts[u],
          runs: runCounts[u],
          exposure: sampleCounts[u] * this.sampleDt,
        });
      }
    }

    const m = nodes.length;
    const outSum = new Float64Array(m);
    const adj = Array.from({ length: m }, () => []);
    const edges = [];
    for (const [key, w] of edgeMap.entries()) {
      const [uStr, vStr] = key.split(":");
      const lu = activeGlobalToLocal[parseInt(uStr, 10)];
      const lv = activeGlobalToLocal[parseInt(vStr, 10)];
      if (lu < 0 || lv < 0) continue;
      const e = {
        source: lu,
        target: lv,
        weight: w,
        skip: 0,
        occurrences: edgeOccurrences.get(key) || [],
      };
      edges.push(e);
      outSum[lu] += w;
      adj[lu].push(e);
    }
    edges.sort((a, b) => b.weight - a.weight || a.source - b.source || a.target - b.target);

    let occEntropy = 0;
    if (totalValid > 0) {
      for (let u = 0; u < m; u++) {
        if (nodes[u].samples > 0) {
          const p = nodes[u].samples / totalValid;
          occEntropy -= p * Math.log2(p);
        }
      }
    }

    // Departure-weighted jump-chain conditional entropy (matches Python graph.py:142-154)
    let condEntropy = null;
    if (totalTransitions > 0) {
      let weightedSum = 0;
      for (let u = 0; u < m; u++) {
        if (outSum[u] > 0) {
          let rowH = 0;
          for (const e of adj[u]) {
            const p = e.weight / outSum[u];
            rowH -= p * Math.log2(p);
          }
          weightedSum += outSum[u] * rowH;
        }
      }
      condEntropy = weightedSum / totalTransitions;
    }

    // Order-2 Markov memory gain on jump segments
    let nTri = 0;
    const triMap = new Map();
    const hist2Map = new Map();
    const midMap = new Map();
    const midNextMap = new Map();
    for (const seg of jumpSegments) {
      for (let i = 0; i + 2 < seg.length; i++) {
        const w0 = seg[i];
        const u0 = seg[i + 1];
        const v0 = seg[i + 2];
        nTri++;
        const tk = `${w0}:${u0}:${v0}`;
        const hk = `${w0}:${u0}`;
        const mnk = `${u0}:${v0}`;
        triMap.set(tk, (triMap.get(tk) || 0) + 1);
        hist2Map.set(hk, (hist2Map.get(hk) || 0) + 1);
        midMap.set(u0, (midMap.get(u0) || 0) + 1);
        midNextMap.set(mnk, (midNextMap.get(mnk) || 0) + 1);
      }
    }
    let markovMemory = { h1: condEntropy, h2: null, gain: null, triples: nTri };
    if (nTri > 0) {
      let h1Tri = 0;
      for (const [mnk, c] of midNextMap.entries()) {
        const u0 = parseInt(mnk.split(":")[0], 10);
        h1Tri -= (c / nTri) * Math.log2(c / midMap.get(u0));
      }
      let h2 = 0;
      for (const [tk, c] of triMap.entries()) {
        const parts = tk.split(":");
        const hk = `${parts[0]}:${parts[1]}`;
        h2 -= (c / nTri) * Math.log2(c / hist2Map.get(hk));
      }
      const rawGain = Math.max(0, h1Tri - h2);
      markovMemory = {
        h1: Math.max(0, h1Tri),
        h2: Math.max(0, h2),
        gain: condEntropy !== null ? Math.min(condEntropy, rawGain) : rawGain,
        triples: nTri,
      };
    }

    return {
      nodes,
      edges,
      invalidFrames: 0,
      totalTransitions,
      totalSkipTransitions: 0,
      occupancyEntropy: occEntropy,
      conditionalEntropy: condEntropy,
      markovMemory,
    };
  }
}

export class CavityFluidSimulator {
  constructor(
    gridN = 65,
    reynolds = 8000,
    {
      lidExponent = 18,
      wallOrder = 2,
      biharmonicCoeff = 0.0,
      psiThreshold = 2e-5,
      persistenceTau = 2e-5,
      sampleDt = 0.02,
    } = {}
  ) {
    this.lidExponent = lidExponent;
    this.wallOrder = wallOrder;
    this.biharmonicCoeff = biharmonicCoeff;
    this.psiThreshold = psiThreshold;
    this.persistenceTau = persistenceTau;
    this.sampleDt = sampleDt;
    this.store = new TrajectoryHistoryStore({ sampleDt });
    this.initGrid(gridN, reynolds);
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

  initGrid(gridN, reynolds) {
    this.n = gridN;
    this.k = gridN - 1;
    this.m = gridN - 2;
    this.h = 1.0 / this.k;
    this.reynolds = reynolds;
    this.time = 0.0;
    this.sampleCounter = 0;
    this.pendingBreak = false;

    const n2 = gridN * gridN;
    this.omega = new Float64Array(n2);
    this.psi = new Float64Array(n2);
    this.w0Int = new Float64Array(n2);
    this.w1 = new Float64Array(n2);
    this.w2 = new Float64Array(n2);
    this.psi1 = new Float64Array(n2);
    this.psi2 = new Float64Array(n2);
    this.rhsBuf = new Float64Array(n2);
    this.lapBuf = new Float64Array(n2);
    this.uField = new Float64Array(n2);
    this.vField = new Float64Array(n2);

    // IMEX Crank-Nicolson scratch arrays (interior M x M)
    const m2 = this.m * this.m;
    this.imexF0 = new Float64Array(m2);
    this.imexF1 = new Float64Array(m2);
    this.imexW0Hat = new Float64Array(m2);
    this.imexF0Hat = new Float64Array(m2);
    this.imexF1Hat = new Float64Array(m2);

    this.uLid = new Float64Array(gridN);
    if (this.lidExponent === 0) {
      this.uLid.fill(1.0);
      this.uLid[0] = 0.0;
      this.uLid[gridN - 1] = 0.0;
    } else {
      for (let i = 0; i < gridN; i++) {
        const x = i * this.h;
        const t = 1.0 - Math.pow(2.0 * x - 1.0, this.lidExponent);
        this.uLid[i] = t * t;
      }
    }

    // 2D tensor-product trapezoidal quadrature weights (matches Python simulation.py)
    this.trapW2D = new Float64Array(n2);
    for (let j = 0; j < gridN; j++) {
      const wj = j === 0 || j === gridN - 1 ? 0.5 : 1.0;
      for (let i = 0; i < gridN; i++) {
        const wi = i === 0 || i === gridN - 1 ? 0.5 : 1.0;
        this.trapW2D[j * gridN + i] = wj * wi * this.h * this.h;
      }
    }

    // Exact 5-point Dirichlet Laplacian eigenvalues for DST-I
    this.eig = new Float64Array(m2);
    const s2 = new Float64Array(this.m);
    for (let p = 1; p <= this.m; p++) {
      const s = Math.sin((Math.PI * p) / (2.0 * this.k));
      s2[p - 1] = s * s;
    }
    const scale = -4.0 / (this.h * this.h);
    for (let py = 0; py < this.m; py++) {
      for (let px = 0; px < this.m; px++) {
        this.eig[py * this.m + px] = scale * (s2[py] + s2[px]);
      }
    }

    this.fftLen = 2 * this.k;
    this.fftRe = new Float64Array(this.fftLen);
    this.fftIm = new Float64Array(this.fftLen);
    this.specBuf = new Float64Array(m2);

    this.numParticles = 420;
    this.px = new Float64Array(this.numParticles);
    this.py = new Float64Array(this.numParticles);
    this.pxPrev = new Float64Array(this.numParticles);
    this.pyPrev = new Float64Array(this.numParticles);
    this.resetParticles();

    this.dt = this.recommendedDt();
    this.store.sampleDt = this.sampleDt;
    this.store.reset();
  }

  recommendedDt(reVal = null) {
    const r = reVal === null ? this.reynolds : reVal;
    const cflDt = 0.42 * this.h;
    const viscFactor = this.wallOrder === 2 ? 0.12 : 0.2;
    const viscDt = viscFactor * r * this.h * this.h;
    return Math.min(cflDt, viscDt);
  }

  get cellReynolds() {
    return this.reynolds * this.h;
  }

  maxCfl() {
    this.updateVelocityField();
    let umax = 0;
    for (let i = 0; i < this.uField.length; i++) {
      const s = Math.abs(this.uField[i]) + Math.abs(this.vField[i]);
      if (s > umax) umax = s;
    }
    return (umax * this.dt) / this.h;
  }

  resetParticles() {
    const rng = mulberry32(2025);
    for (let p = 0; p < this.numParticles; p++) {
      if (p < 132) {
        const c = p % 3;
        if (c === 0) {
          // c0 = Top-Left
          this.px[p] = 0.02 + 0.22 * rng();
          this.py[p] = 0.68 + 0.28 * rng();
        } else if (c === 1) {
          // c1 = Bottom-Left
          this.px[p] = 0.02 + 0.26 * rng();
          this.py[p] = 0.02 + 0.26 * rng();
        } else {
          // c2 = Bottom-Right
          this.px[p] = 0.72 + 0.26 * rng();
          this.py[p] = 0.02 + 0.26 * rng();
        }
      } else {
        this.px[p] = 0.03 + 0.94 * rng();
        this.py[p] = 0.03 + 0.94 * rng();
      }
      this.pxPrev[p] = this.px[p];
      this.pyPrev[p] = this.py[p];
    }
  }

  resetFlow() {
    this.omega.fill(0);
    this.psi.fill(0);
    this.time = 0.0;
    this.sampleCounter = 0;
    this.pendingBreak = false;
    this.store.reset();
    this.resetParticles();
  }

  _dst1D(inArr, inOffset, inStride, outArr, outOffset, outStride) {
    const K = this.k;
    const M = this.m;
    const re = this.fftRe;
    const im = this.fftIm;
    re.fill(0);
    im.fill(0);
    for (let i = 1; i <= M; i++) {
      const val = inArr[inOffset + (i - 1) * inStride];
      re[i] = val;
      re[2 * K - i] = -val;
    }
    fftRadix2(re, im);
    const norm = -0.5 * Math.sqrt(2.0 / K);
    for (let p = 1; p <= M; p++) {
      outArr[outOffset + (p - 1) * outStride] = norm * im[p];
    }
  }

  _dst2DInterior(gridSrc, specDst) {
    const N = this.n;
    const M = this.m;
    for (let jy = 0; jy < M; jy++) {
      this._dst1D(gridSrc, (jy + 1) * N + 1, 1, specDst, jy * M, 1);
    }
    for (let ix = 0; ix < M; ix++) {
      this._dst1D(specDst, ix, M, specDst, ix, M);
    }
  }

  _dst2DFlat(flatSrc, specDst) {
    const M = this.m;
    for (let jy = 0; jy < M; jy++) {
      this._dst1D(flatSrc, jy * M, 1, specDst, jy * M, 1);
    }
    for (let ix = 0; ix < M; ix++) {
      this._dst1D(specDst, ix, M, specDst, ix, M);
    }
  }

  _idst2DToInterior(specSrc, gridDst) {
    const N = this.n;
    const M = this.m;
    const tmp = this.specBuf;
    if (specSrc !== tmp) tmp.set(specSrc);
    for (let ix = 0; ix < M; ix++) {
      this._dst1D(tmp, ix, M, tmp, ix, M);
    }
    for (let jy = 0; jy < M; jy++) {
      this._dst1D(tmp, jy * M, 1, gridDst, (jy + 1) * N + 1, 1);
    }
  }

  solvePoisson(omegaSrc, psiDst) {
    const M = this.m;
    const spec = this.specBuf;
    psiDst.fill(0);
    this._dst2DInterior(omegaSrc, spec);
    for (let idx = 0; idx < M * M; idx++) {
      spec[idx] = -spec[idx] / this.eig[idx];
    }
    this._idst2DToInterior(spec, psiDst);
  }

  applyWallVorticity(w, psi) {
    const N = this.n;
    const K = this.k;
    const invH2 = 1.0 / (this.h * this.h);
    const invH = 1.0 / this.h;
    const topOff = K * N;
    const topAdj1 = (K - 1) * N;
    const topAdj2 = (K - 2) * N;
    if (this.wallOrder === 2) {
      for (let i = 0; i < N; i++) {
        w[i] = (-4.0 * psi[N + i] + 0.5 * psi[2 * N + i]) * invH2;
        w[topOff + i] =
          (-4.0 * psi[topAdj1 + i] + 0.5 * psi[topAdj2 + i]) * invH2 - 3.0 * this.uLid[i] * invH;
      }
      for (let j = 0; j < N; j++) {
        const r = j * N;
        w[r] = (-4.0 * psi[r + 1] + 0.5 * psi[r + 2]) * invH2;
        w[r + K] = (-4.0 * psi[r + K - 1] + 0.5 * psi[r + K - 2]) * invH2;
      }
    } else {
      for (let i = 0; i < N; i++) {
        w[i] = -2.0 * psi[N + i] * invH2;
        w[topOff + i] = -2.0 * psi[topAdj1 + i] * invH2 - 2.0 * this.uLid[i] * invH;
      }
      for (let j = 0; j < N; j++) {
        const r = j * N;
        w[r] = -2.0 * psi[r + 1] * invH2;
        w[r + K] = -2.0 * psi[r + K - 1] * invH2;
      }
    }
  }

  _computeAdvectionAndBoundary(w, psi, reVal, outFlat) {
    const N = this.n;
    const M = this.m;
    const h = this.h;
    const inv4h2 = 1.0 / (4.0 * h * h);
    const invReH2 = 1.0 / (reVal * h * h);
    for (let jy = 0; jy < M; jy++) {
      const j = jy + 1;
      const row = j * N;
      const rUp = row + N;
      const rDn = row - N;
      for (let ix = 0; ix < M; ix++) {
        const i = ix + 1;
        const c = row + i;
        const j1 =
          ((psi[c + 1] - psi[c - 1]) * (w[rUp + i] - w[rDn + i]) -
            (psi[rUp + i] - psi[rDn + i]) * (w[c + 1] - w[c - 1])) *
          inv4h2;
        const j2 =
          (psi[c + 1] * (w[rUp + i + 1] - w[rDn + i + 1]) -
            psi[c - 1] * (w[rUp + i - 1] - w[rDn + i - 1]) -
            psi[rUp + i] * (w[rUp + i + 1] - w[rUp + i - 1]) +
            psi[rDn + i] * (w[rDn + i + 1] - w[rDn + i - 1])) *
          inv4h2;
        const j3 =
          -(
            w[c + 1] * (psi[rUp + i + 1] - psi[rDn + i + 1]) -
            w[c - 1] * (psi[rUp + i - 1] - psi[rDn + i - 1]) -
            w[rUp + i] * (psi[rUp + i + 1] - psi[rUp + i - 1]) +
            w[rDn + i] * (psi[rDn + i + 1] - psi[rDn + i - 1])
          ) * inv4h2;
        let bnd = 0.0;
        if (jy === 0) bnd += w[i];
        if (jy === M - 1) bnd += w[(N - 1) * N + i];
        if (ix === 0) bnd += w[row];
        if (ix === M - 1) bnd += w[row + N - 1];
        outFlat[jy * M + ix] = (j1 + j2 + j3) / 3.0 + bnd * invReH2;
      }
    }
  }

  computeRhsExplicit(w, psi, reVal, outRhs) {
    const N = this.n;
    const h = this.h;
    const inv4h2 = 1.0 / (4.0 * h * h);
    const invReH2 = 1.0 / (reVal * h * h);
    const lap = this.lapBuf;
    lap.fill(0);

    for (let j = 1; j < N - 1; j++) {
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        const c = row + i;
        lap[c] = w[c + N] + w[c - N] + w[c + 1] + w[c - 1] - 4.0 * w[c];
      }
    }

    const useBih = this.biharmonicCoeff > 0;
    for (let j = 1; j < N - 1; j++) {
      const row = j * N;
      const rUp = row + N;
      const rDn = row - N;
      for (let i = 1; i < N - 1; i++) {
        const c = row + i;
        const j1 =
          ((psi[c + 1] - psi[c - 1]) * (w[rUp + i] - w[rDn + i]) -
            (psi[rUp + i] - psi[rDn + i]) * (w[c + 1] - w[c - 1])) *
          inv4h2;
        const j2 =
          (psi[c + 1] * (w[rUp + i + 1] - w[rDn + i + 1]) -
            psi[c - 1] * (w[rUp + i - 1] - w[rDn + i - 1]) -
            psi[rUp + i] * (w[rUp + i + 1] - w[rUp + i - 1]) +
            psi[rDn + i] * (w[rDn + i + 1] - w[rDn + i - 1])) *
          inv4h2;
        const j3 =
          -(
            w[c + 1] * (psi[rUp + i + 1] - psi[rDn + i + 1]) -
            w[c - 1] * (psi[rUp + i - 1] - psi[rDn + i - 1]) -
            w[rUp + i] * (psi[rUp + i + 1] - psi[rUp + i - 1]) +
            w[rDn + i] * (psi[rDn + i + 1] - psi[rDn + i - 1])
          ) * inv4h2;

        let diff = lap[c] * invReH2;
        if (useBih) {
          const bih = lap[c + N] + lap[c - N] + lap[c + 1] + lap[c - 1] - 4.0 * lap[c];
          diff -= this.biharmonicCoeff * bih;
        }
        outRhs[c] = (j1 + j2 + j3) / 3.0 + diff;
      }
    }
  }

  _stepImexCn(dt, reVal) {
    const M = this.m;
    const m2 = M * M;
    const alpha = (0.5 * dt) / reVal;
    this.applyWallVorticity(this.omega, this.psi);

    this._dst2DInterior(this.omega, this.imexW0Hat);
    this._computeAdvectionAndBoundary(this.omega, this.psi, reVal, this.imexF0);
    this._dst2DFlat(this.imexF0, this.imexF0Hat);

    for (let idx = 0; idx < m2; idx++) {
      const lam = this.eig[idx];
      this.imexF1Hat[idx] =
        ((1.0 + alpha * lam) * this.imexW0Hat[idx] + dt * this.imexF0Hat[idx]) /
        (1.0 - alpha * lam);
    }
    this.w1.fill(0);
    this._idst2DToInterior(this.imexF1Hat, this.w1);
    this.solvePoisson(this.w1, this.psi1);
    this.applyWallVorticity(this.w1, this.psi1);

    this._computeAdvectionAndBoundary(this.w1, this.psi1, reVal, this.imexF1);
    this._dst2DFlat(this.imexF1, this.imexF1Hat);
    for (let idx = 0; idx < m2; idx++) {
      const lam = this.eig[idx];
      this.imexF1Hat[idx] =
        ((1.0 + alpha * lam) * this.imexW0Hat[idx] +
          0.5 * dt * (this.imexF0Hat[idx] + this.imexF1Hat[idx])) /
        (1.0 - alpha * lam);
    }
    this._idst2DToInterior(this.imexF1Hat, this.omega);
    this.solvePoisson(this.omega, this.psi);
    this.applyWallVorticity(this.omega, this.psi);
  }

  _stepSspRk3(dt, reVal) {
    const N = this.n;
    const rhs = this.rhsBuf;
    this.applyWallVorticity(this.omega, this.psi);
    this.w0Int.set(this.omega);

    // Stage 1
    this.computeRhsExplicit(this.omega, this.psi, reVal, rhs);
    this.w1.fill(0);
    for (let j = 1; j < N - 1; j++) {
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        this.w1[row + i] = this.w0Int[row + i] + dt * rhs[row + i];
      }
    }
    this.solvePoisson(this.w1, this.psi1);
    this.applyWallVorticity(this.w1, this.psi1);

    // Stage 2
    this.computeRhsExplicit(this.w1, this.psi1, reVal, rhs);
    this.w2.fill(0);
    for (let j = 1; j < N - 1; j++) {
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        const c = row + i;
        this.w2[c] = 0.75 * this.w0Int[c] + 0.25 * (this.w1[c] + dt * rhs[c]);
      }
    }
    this.solvePoisson(this.w2, this.psi2);
    this.applyWallVorticity(this.w2, this.psi2);

    // Stage 3
    this.computeRhsExplicit(this.w2, this.psi2, reVal, rhs);
    for (let j = 1; j < N - 1; j++) {
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        const c = row + i;
        this.omega[c] = (1.0 / 3.0) * this.w0Int[c] + (2.0 / 3.0) * (this.w2[c] + dt * rhs[c]);
      }
    }
    this.solvePoisson(this.omega, this.psi);
    this.applyWallVorticity(this.omega, this.psi);
  }

  step(nSteps = 1, reOverride = null, advectParticles = true, scheme = "auto") {
    const reVal = reOverride !== null ? reOverride : this.reynolds;
    const dt = this.dt;
    const viscNum = dt / (reVal * this.h * this.h);
    const useImex = scheme === "imex" || (scheme === "auto" && viscNum > 0.14);

    for (let s = 0; s < nSteps; s++) {
      if (useImex) this._stepImexCn(dt, reVal);
      else this._stepSspRk3(dt, reVal);
      if (reOverride === null) {
        this.time += dt;
        if (advectParticles) {
          this.updateVelocityField();
          this._advectParticles(dt);
        }
      }
    }
  }

  /**
   * Advance exactly one uniform physical sampling interval sampleDt using ceil(sampleDt / stableDt)
   * substeps so every recorded sample sits on a strict uniform physical clock t = k * sampleDt.
   */
  advanceOneSample(perfNowMs = 0, advectParticles = true) {
    const stable = this.recommendedDt();
    const substeps = Math.max(1, Math.ceil(this.sampleDt / stable - 1e-12));
    this.dt = this.sampleDt / substeps;
    this.step(substeps, null, advectParticles, "auto");
    this.sampleCounter += 1;
    this.time = this.sampleCounter * this.sampleDt;
    const segBreak = this.pendingBreak;
    this.pendingBreak = false;
    return this.recordSample(perfNowMs, { segmentBreak: segBreak, inPlaceUpdate: false });
  }

  updateVelocityField() {
    const N = this.n;
    const inv2h = 1.0 / (2.0 * this.h);
    this.uField.fill(0);
    this.vField.fill(0);
    for (let j = 1; j < N - 1; j++) {
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        const c = row + i;
        this.uField[c] = (this.psi[c + N] - this.psi[c - N]) * inv2h;
        this.vField[c] = -(this.psi[c + 1] - this.psi[c - 1]) * inv2h;
      }
    }
    const topOff = (N - 1) * N;
    for (let i = 0; i < N; i++) {
      this.uField[topOff + i] = this.uLid[i];
    }
  }

  _velocityAt(x, y) {
    const K = this.k;
    const N = this.n;
    const gx = Math.max(0.0, Math.min(K - 1e-9, x * K));
    const gy = Math.max(0.0, Math.min(K - 1e-9, y * K));
    const i = Math.floor(gx);
    const j = Math.floor(gy);
    const tx = gx - i;
    const ty = gy - j;
    const c00 = j * N + i;
    const c10 = c00 + 1;
    const c01 = c00 + N;
    const c11 = c01 + 1;
    const w00 = (1 - tx) * (1 - ty);
    const w10 = tx * (1 - ty);
    const w01 = (1 - tx) * ty;
    const w11 = tx * ty;
    const u =
      w00 * this.uField[c00] +
      w10 * this.uField[c10] +
      w01 * this.uField[c01] +
      w11 * this.uField[c11];
    const v =
      w00 * this.vField[c00] +
      w10 * this.vField[c10] +
      w01 * this.vField[c01] +
      w11 * this.vField[c11];
    return [u, v];
  }

  _advectParticles(dtP) {
    for (let p = 0; p < this.numParticles; p++) {
      const x0 = this.px[p];
      const y0 = this.py[p];
      this.pxPrev[p] = x0;
      this.pyPrev[p] = y0;
      const [u1, v1] = this._velocityAt(x0, y0);
      const xm = Math.max(0.002, Math.min(0.998, x0 + 0.5 * dtP * u1));
      const ym = Math.max(0.002, Math.min(0.998, y0 + 0.5 * dtP * v1));
      const [u2, v2] = this._velocityAt(xm, ym);
      const xn = Math.max(0.004, Math.min(0.996, x0 + dtP * u2));
      const yn = Math.max(0.004, Math.min(0.996, y0 + dtP * v2));
      this.px[p] = xn;
      this.py[p] = yn;
    }
  }

  quickSpinup(perturb = true, stageDuration = 4.5) {
    this.resetFlow();
    const ladder = [250, 1000, 4000].filter((r) => r < this.reynolds);
    ladder.push(this.reynolds);
    const savedDt = this.dt;
    for (const rStage of ladder) {
      const stageDt = Math.min(0.45 * this.h, Math.max(0.08 * this.h, this.recommendedDt(rStage)));
      const steps = Math.min(720, Math.max(60, Math.ceil(stageDuration / stageDt - 1e-12)));
      this.dt = stageDuration / steps;
      this.step(steps, rStage, false, "auto");
    }
    this.dt = savedDt;
    if (perturb && this.reynolds >= 2500) {
      this.injectImpulse(0.76, 0.23, 5.2, 0.055, false);
      this.injectImpulse(0.23, 0.23, -4.0, 0.055, false);
    }
    this.time = 0.0;
    this.sampleCounter = 0;
    this.pendingBreak = false;
    this.store.reset();
    this.recordSample(0, { segmentBreak: false, inPlaceUpdate: false });
  }

  injectImpulse(x0, y0, strength = 6.0, radius = 0.06, markBreak = true) {
    const N = this.n;
    const inv2R2 = 1.0 / (2.0 * radius * radius);
    for (let j = 1; j < N - 1; j++) {
      const y = j * this.h;
      const dy2 = (y - y0) * (y - y0);
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        const x = i * this.h;
        const r2 = (x - x0) * (x - x0) + dy2;
        this.omega[row + i] += strength * Math.exp(-r2 * inv2R2);
      }
    }
    this.solvePoisson(this.omega, this.psi);
    this.applyWallVorticity(this.omega, this.psi);
    if (markBreak) this.pendingBreak = true;
  }

  observables() {
    this.applyWallVorticity(this.omega, this.psi);
    this.updateVelocityField();
    const n2 = this.n * this.n;
    let ke = 0;
    let ens = 0;
    for (let c = 0; c < n2; c++) {
      const w = this.trapW2D[c];
      const u = this.uField[c];
      const v = this.vField[c];
      const om = this.omega[c];
      ke += (u * u + v * v) * w;
      ens += om * om * w;
    }
    return { energy: 0.5 * ke, enstrophy: 0.5 * ens };
  }

  extractTopology(psiThreshold = this.psiThreshold, persistenceTau = this.persistenceTau) {
    return extractFlowTopology(this.psi, this.n, {
      psiThreshold,
      persistenceTau,
    });
  }

  recordSample(perfNowMs = 0, { segmentBreak = false, inPlaceUpdate = false } = {}) {
    const obs = this.observables();
    const topo = this.extractTopology();
    return this.store.ingestSample({
      time: this.time,
      topo,
      energy: obs.energy,
      enstrophy: obs.enstrophy,
      psi: this.psi,
      omega: this.omega,
      segmentBreak,
      perfNowMs,
      inPlaceUpdate,
    });
  }

  restoreFieldBuffers(srcPsi, srcOmega) {
    if (!srcPsi || !srcOmega || srcPsi.length !== this.psi.length) return false;
    for (let i = 0; i < this.psi.length; i++) {
      this.psi[i] = srcPsi[i];
      this.omega[i] = srcOmega[i];
    }
    this.applyWallVorticity(this.omega, this.psi);
    this.pendingBreak = true;
    return true;
  }

  restoreToNodeState(nodeId) {
    if (nodeId < 0 || nodeId >= this.liveNodes.length) return false;
    const nd = this.liveNodes[nodeId];
    return this.restoreFieldBuffers(nd.repPsi, nd.repOmega);
  }

  getLiveGraphObject(maxIdx = this.history.length - 1) {
    return this.store.buildGraphUpTo(maxIdx);
  }

  exportToTfdaCase() {
    if (this.history.length < 20) return null;
    const hist = this.history;
    const n = hist.length;
    const dt = this.sampleDt;

    const counts = new Map();
    const cornerByCot = new Map();
    for (const h of hist) {
      counts.set(h.cot, (counts.get(h.cot) || 0) + 1);
      if (!cornerByCot.has(h.cot)) cornerByCot.set(h.cot, h.corners);
    }
    const orderedCots = [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a));
    const cotToId = new Map(orderedCots.map((c, idx) => [c, idx]));

    const nodes = orderedCots.map((c, idx) => ({
      id: idx,
      state: c,
      corners: cornerByCot.get(c),
      samples: counts.get(c) || 0,
      runs: 1,
      exposure: +((counts.get(c) || 0) * dt).toFixed(4),
      energy: 0,
      enstrophy: 0,
    }));

    // Emit -1 break marker before discontinuous restores/impulses so jump transitions stay truthful
    const stateSeq = [];
    const energySeq = [];
    const enstrophySeq = [];
    for (let i = 0; i < n; i++) {
      const h = hist[i];
      if (i > 0 && h.segmentBreak) {
        // Keep exact uniform clock by marking the boundary sample itself unresolved if needed,
        // or keep sample valid and use breakSegments metadata; here we record breakIndices!
      }
      stateSeq.push(cotToId.get(h.cot));
      energySeq.push(h.energy);
      enstrophySeq.push(h.enstrophy);
    }

    const rle = [];
    let cur = stateSeq[0];
    let len = 1;
    for (let i = 1; i < n; i++) {
      const id = stateSeq[i];
      if (id === cur) len++;
      else {
        rle.push([cur, len]);
        cur = id;
        len = 1;
      }
    }
    rle.push([cur, len]);

    const breakIndices = [];
    for (let i = 1; i < n; i++) {
      if (hist[i].segmentBreak) breakIndices.push(i);
    }

    return {
      reynolds: Math.round(this.reynolds),
      customLabel: `Live Sim Re=${Math.round(this.reynolds)} (${n} frames, τ=${this.persistenceTau.toExponential(1)})`,
      dt,
      t0: hist[0].time,
      n,
      nodes,
      edges: [],
      rle,
      obs_stride: 1,
      hasObservables: true,
      hasCorners: true,
      breakIndices,
      energyRaw: Float64Array.from(energySeq),
      enstrophyRaw: Float64Array.from(enstrophySeq),
    };
  }

  /**
   * Export Python `lid-cavity graph`-compatible TSV contents (`Re_<Re>_simulated.tsv`
   * and 7-column headerless `energy_sim_Re<Re>.dat.tsv`).
   */
  exportSimulatedTsvFiles() {
    const reInt = Math.round(this.reynolds);
    const cotLines = ["time\tcot\tinfo"];
    const energyLines = [];
    for (let i = 0; i < this.history.length; i++) {
      const h = this.history[i];
      const tStr = h.time.toFixed(6);
      cotLines.push(`${tStr}\t${h.rawCot || h.cot}\t${h.info || "[]"}`);
      energyLines.push(
        `${i + 1}\t0\t${h.energy.toExponential(8)}\t${h.enstrophy.toExponential(8)}\t0.0\t0.0\t${tStr}`
      );
    }
    return {
      cotFilename: `Re_${reInt}_simulated.tsv`,
      cotTsv: cotLines.join("\n") + "\n",
      energyFilename: `energy_sim_Re${reInt}.dat.tsv`,
      energyTsv: energyLines.join("\n") + "\n",
    };
  }
}
