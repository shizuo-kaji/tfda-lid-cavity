// Real-time 2D incompressible lid-driven cavity Navier-Stokes (psi-omega) solver,
// marching-squares streamline contour extractor, critical-point / COT tree detector,
// and high-DPI canvas visualizer in pure ES2022 typed arrays.

import { fftRadix2, mulberry32, DEFAULT_CENTERS } from "./kernels.js";
import { setupHiDPICanvas, nodeRankColor } from "./charts.js";

export class CavityFluidSimulator {
  constructor(gridN = 65, reynolds = 8000) {
    this.initGrid(gridN, reynolds);
  }

  initGrid(gridN, reynolds) {
    // gridN must be 2^m + 1 (e.g., 65 -> K=64, 2K=128; 129 -> K=128, 2K=256)
    this.n = gridN;
    this.k = gridN - 1;
    this.m = gridN - 2; // interior count along 1D
    this.h = 1.0 / this.k;
    this.reynolds = reynolds;
    this.biharmonicCoeff = 0.0025;
    this.time = 0.0;

    const n2 = gridN * gridN;
    this.omega = new Float64Array(n2);
    this.psi = new Float64Array(n2);
    this.wTmp = new Float64Array(n2);
    this.psiTmp = new Float64Array(n2);
    this.k1 = new Float64Array(n2);
    this.k2 = new Float64Array(n2);
    this.lapBuf = new Float64Array(n2);

    this.uLid = new Float64Array(gridN);
    for (let i = 0; i < gridN; i++) {
      const x = i * this.h;
      const t = 1.0 - Math.pow(2.0 * x - 1.0, 18);
      this.uLid[i] = t * t;
    }

    // Precompute 2D Dirichlet Laplacian eigenvalues for exact DST-I Poisson solve
    this.eig = new Float64Array(this.m * this.m);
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

    // FFT scratch buffers of length 2*K (exact power of two)
    this.fftLen = 2 * this.k;
    this.fftRe = new Float64Array(this.fftLen);
    this.fftIm = new Float64Array(this.fftLen);
    this.specBuf = new Float64Array(this.m * this.m);

    // Lagrangian tracer particles
    this.numParticles = 420;
    this.px = new Float64Array(this.numParticles);
    this.py = new Float64Array(this.numParticles);
    this.pxPrev = new Float64Array(this.numParticles);
    this.pyPrev = new Float64Array(this.numParticles);
    this.resetParticles();

    // Rolling history for live time-series, field replay & export to TFDA tabs
    this.history = [];
    this.maxHistory = 2400;
    this.maxFieldSnapshots = 240;
    this._resetLiveGraph();
  }

  _resetLiveGraph() {
    this.cotToNodeId = new Map();
    this.liveNodes = [];
    this.liveEdges = new Map();
    this.totalLiveTransitions = 0;
    this.currentLiveNode = -1;
    this.prevLiveNode = -1;
    this.lastTransitionPerfMs = -1e9;
  }

  resetParticles() {
    const rng = mulberry32(2025);
    for (let p = 0; p < this.numParticles; p++) {
      if (p < 130) {
        // Seed extra particles in the 3 corner regions so corner eddies are vividly visible
        const c = p % 3;
        if (c === 0) {
          this.px[p] = 0.72 + 0.26 * rng();
          this.py[p] = 0.02 + 0.26 * rng();
        } else if (c === 1) {
          this.px[p] = 0.02 + 0.26 * rng();
          this.py[p] = 0.02 + 0.26 * rng();
        } else {
          this.px[p] = 0.02 + 0.22 * rng();
          this.py[p] = 0.68 + 0.28 * rng();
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
    this.history = [];
    this._resetLiveGraph();
    this.resetParticles();
  }

  // 1D DST-I via odd-extended radix-2 FFT of length 2*K.
  // Forward: hat[p-1] = sum_{i=1}^{K-1} f[i] sin(pi p i / K) = -0.5 * Im(FFT(g)[p])
  // Orthonormal scale factor: sqrt(2/K) on both forward and inverse!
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

  solvePoisson(omegaSrc, psiDst) {
    const N = this.n;
    const M = this.m;
    const spec = this.specBuf;
    psiDst.fill(0);

    // 1. Orthonormal DST-I along rows (x)
    for (let jy = 0; jy < M; jy++) {
      const rowOff = (jy + 1) * N + 1;
      this._dst1D(omegaSrc, rowOff, 1, spec, jy * M, 1);
    }
    // 2. Orthonormal DST-I along columns (y)
    for (let ix = 0; ix < M; ix++) {
      this._dst1D(spec, ix, M, spec, ix, M);
    }
    // 3. Divide by exact 5-point Laplacian eigenvalues (-omega_hat / eig)
    for (let idx = 0; idx < M * M; idx++) {
      spec[idx] = -spec[idx] / this.eig[idx];
    }
    // 4. Inverse orthonormal DST-I along columns (y) then rows (x)
    for (let ix = 0; ix < M; ix++) {
      this._dst1D(spec, ix, M, spec, ix, M);
    }
    for (let jy = 0; jy < M; jy++) {
      const rowOff = (jy + 1) * N + 1;
      this._dst1D(spec, jy * M, 1, psiDst, rowOff, 1);
    }
  }

  applyWallVorticity(w, psi) {
    const N = this.n;
    const K = this.k;
    const invH2 = 1.0 / (this.h * this.h);
    const invH = 1.0 / this.h;
    const topOff = K * N;
    const topAdj = (K - 1) * N;
    for (let i = 0; i < N; i++) {
      w[i] = -2.0 * psi[N + i] * invH2; // bottom y=0
      w[topOff + i] = -2.0 * psi[topAdj + i] * invH2 - 2.0 * this.uLid[i] * invH; // top moving lid y=1
    }
    for (let j = 0; j < N; j++) {
      const r = j * N;
      w[r] = -2.0 * psi[r + 1] * invH2; // left x=0
      w[r + K] = -2.0 * psi[r + K - 1] * invH2; // right x=1
    }
  }

  computeRhs(w, psi, reVal, outRhs) {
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

    const useBih = reVal > 2500.0 && this.biharmonicCoeff > 0;
    const c4Scale = useBih ? this.biharmonicCoeff : 0.0;

    for (let j = 1; j < N - 1; j++) {
      const row = j * N;
      const rUp = row + N;
      const rDn = row - N;
      for (let i = 1; i < N - 1; i++) {
        const c = row + i;
        // Arakawa 9-point energy & enstrophy conserving Jacobian J(psi, w)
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
          diff -= c4Scale * bih;
        }
        outRhs[c] = (j1 + j2 + j3) / 3.0 + diff;
      }
    }
  }

  step(substeps = 6, reOverride = null, advectParticles = true) {
    const N = this.n;
    const reVal = reOverride !== null ? reOverride : this.reynolds;
    const dt = Math.min(0.36 * this.h, 0.2 * reVal * this.h * this.h);

    for (let s = 0; s < substeps; s++) {
      this.applyWallVorticity(this.omega, this.psi);
      this.computeRhs(this.omega, this.psi, reVal, this.k1);
      for (let j = 1; j < N - 1; j++) {
        const row = j * N;
        for (let i = 1; i < N - 1; i++) {
          this.wTmp[row + i] = this.omega[row + i] + dt * this.k1[row + i];
        }
      }
      this.solvePoisson(this.wTmp, this.psiTmp);
      this.applyWallVorticity(this.wTmp, this.psiTmp);
      this.computeRhs(this.wTmp, this.psiTmp, reVal, this.k2);
      for (let j = 1; j < N - 1; j++) {
        const row = j * N;
        for (let i = 1; i < N - 1; i++) {
          this.omega[row + i] += 0.5 * dt * (this.k1[row + i] + this.k2[row + i]);
        }
      }
      this.solvePoisson(this.omega, this.psi);
      if (reOverride === null) {
        this.time += dt;
        if (advectParticles) this._advectParticles(dt * 1.4);
      }
    }
    this.applyWallVorticity(this.omega, this.psi);
  }

  _velocityAt(x, y) {
    const K = this.k;
    const N = this.n;
    const h = this.h;
    const gx = Math.max(0.5, Math.min(K - 0.501, x * K));
    const gy = Math.max(0.5, Math.min(K - 0.501, y * K));
    const i = Math.max(1, Math.min(N - 2, Math.floor(gx)));
    const j = Math.max(1, Math.min(N - 2, Math.floor(gy)));
    const c = j * N + i;
    const u = (this.psi[c + N] - this.psi[c - N]) / (2.0 * h);
    const v = -(this.psi[c + 1] - this.psi[c - 1]) / (2.0 * h);
    return [u, v];
  }

  _advectParticles(dtP) {
    for (let p = 0; p < this.numParticles; p++) {
      const x0 = this.px[p];
      const y0 = this.py[p];
      this.pxPrev[p] = x0;
      this.pyPrev[p] = y0;
      const [u1, v1] = this._velocityAt(x0, y0);
      const xm = Math.max(0.01, Math.min(0.99, x0 + 0.5 * dtP * u1));
      const ym = Math.max(0.01, Math.min(0.99, y0 + 0.5 * dtP * v1));
      const [u2, v2] = this._velocityAt(xm, ym);
      let xn = x0 + dtP * u2;
      let yn = y0 + dtP * v2;
      if (xn <= 0.008 || xn >= 0.992 || yn <= 0.008 || yn >= 0.992) {
        xn = Math.max(0.015, Math.min(0.985, xn));
        yn = Math.max(0.015, Math.min(0.985, yn));
      }
      this.px[p] = xn;
      this.py[p] = yn;
    }
  }

  quickSpinup(perturb = true) {
    this.resetFlow();
    const ladder = [250, 1000, 4000].filter((r) => r < this.reynolds);
    ladder.push(this.reynolds);
    for (const rStage of ladder) {
      const stageDt = Math.min(0.38 * this.h, 0.2 * rStage * this.h * this.h);
      const steps = Math.min(900, Math.max(180, Math.round(5.5 / stageDt)));
      this.step(steps, rStage, false);
    }
    if (perturb && this.reynolds >= 2500) {
      this.injectImpulse(0.76, 0.23, 5.2, 0.055);
      this.injectImpulse(0.23, 0.23, -4.0, 0.055);
    }
    this.time = 0.0;
    this.history = [];
    this.recordSample();
  }

  injectImpulse(x0, y0, strength = 6.0, radius = 0.06) {
    const N = this.n;
    const inv2R2 = 1.0 / (2.0 * radius * radius);
    for (let j = 1; j < N - 1; j++) {
      const y = j * this.h;
      const dy2 = (y - y0) * (y - y0);
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        const x = i * this.h;
        const r2 = (x - x0) * (x - x0) + dy2;
        if (r2 < 9 * radius * radius) {
          this.omega[row + i] += strength * Math.exp(-r2 * inv2R2);
        }
      }
    }
    this.solvePoisson(this.omega, this.psi);
    this.applyWallVorticity(this.omega, this.psi);
  }

  observables() {
    const N = this.n;
    const h = this.h;
    const dA = h * h;
    let ke = 0;
    let ens = 0;
    for (let j = 1; j < N - 1; j++) {
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        const c = row + i;
        const u = (this.psi[c + N] - this.psi[c - N]) / (2 * h);
        const v = -(this.psi[c + 1] - this.psi[c - 1]) / (2 * h);
        ke += u * u + v * v;
        ens += this.omega[c] * this.omega[c];
      }
    }
    return { energy: 0.5 * ke * dA, enstrophy: 0.5 * ens * dA };
  }

  extractTopology(psiThreshold = 2e-5) {
    const N = this.n;
    const h = this.h;
    const psi = this.psi;

    // 1. Primary center (minimum psi < 0)
    let minVal = Infinity;
    let minI = Math.floor(N / 2);
    let minJ = Math.floor(N / 2);
    for (let j = 1; j < N - 1; j++) {
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        const v = psi[row + i];
        if (v < minVal) {
          minVal = v;
          minI = i;
          minJ = j;
        }
      }
    }
    const primary = { x: minI * h, y: minJ * h, psi: minVal };

    // 2. 8-connected components of counter-rotating corner zones (psi > psiThreshold)
    const mask = new Uint8Array(N * N);
    for (let j = 1; j < N - 1; j++) {
      const y = j * h;
      const row = j * N;
      for (let i = 1; i < N - 1; i++) {
        const x = i * h;
        if (x > 0.75 && y > 0.75) continue; // exclude top-right driving corner
        if (psi[row + i] > psiThreshold) mask[row + i] = 1;
      }
    }

    const compId = new Int32Array(N * N);
    let numComps = 0;
    const queue = new Int32Array(N * N);
    const comps = [];

    for (let j = 1; j < N - 1; j++) {
      for (let i = 1; i < N - 1; i++) {
        const start = j * N + i;
        if (!mask[start] || compId[start] !== 0) continue;
        numComps++;
        let qHead = 0;
        let qTail = 0;
        queue[qTail++] = start;
        compId[start] = numComps;
        const cells = [];
        while (qHead < qTail) {
          const cur = queue[qHead++];
          cells.push(cur);
          const cj = Math.floor(cur / N);
          const ci = cur % N;
          for (let dj = -1; dj <= 1; dj++) {
            for (let di = -1; di <= 1; di++) {
              if (dj === 0 && di === 0) continue;
              const nj = cj + dj;
              const ni = ci + di;
              const nb = nj * N + ni;
              if (mask[nb] && compId[nb] === 0) {
                compId[nb] = numComps;
                queue[qTail++] = nb;
              }
            }
          }
        }
        if (cells.length >= 2) comps.push(cells);
      }
    }

    const nearestCorner = (x, y) => {
      const u = 64.0 * (1.0 - y);
      const v = 64.0 * (1.0 - x);
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < 3; c++) {
        const dx = u - DEFAULT_CENTERS[c][0];
        const dy = v - DEFAULT_CENTERS[c][1];
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD) {
          bestD = d2;
          bestC = c;
        }
      }
      return bestC;
    };

    const ellipticCenters = [];
    const saddlePoints = [];
    const cornerHasSaddle = [false, false, false];
    const cornerCounts = [0, 0, 0];
    const tokens = [];

    for (const cells of comps) {
      const localMaxima = [];
      let bestCell = cells[0];
      for (const c of cells) {
        if (psi[c] > psi[bestCell]) bestCell = c;
        const cj = Math.floor(c / N);
        const ci = c % N;
        let isMax = true;
        const vc = psi[c];
        for (let dj = -1; dj <= 1 && isMax; dj++) {
          for (let di = -1; di <= 1; di++) {
            if (dj === 0 && di === 0) continue;
            if (psi[(cj + dj) * N + (ci + di)] > vc) {
              isMax = false;
              break;
            }
          }
        }
        if (isMax) localMaxima.push(c);
      }
      if (!localMaxima.length) localMaxima.push(bestCell);
      localMaxima.sort((a, b) => psi[b] - psi[a]);

      const merged = [];
      for (const c of localMaxima) {
        const cj = Math.floor(c / N);
        const ci = c % N;
        if (merged.some((m) => Math.abs(m.j - cj) <= 2 && Math.abs(m.i - ci) <= 2)) continue;
        merged.push({ i: ci, j: cj, x: ci * h, y: cj * h, psi: psi[c] });
      }

      const main = merged[0];
      const cIdx = nearestCorner(main.x, main.y);
      for (const pk of merged) {
        ellipticCenters.push({ x: pk.x, y: pk.y, psi: pk.psi, corner: cIdx });
      }
      if (merged.length >= 2) {
        const second = merged[1];
        const steps = Math.max(5, Math.round(Math.hypot(second.j - main.j, second.i - main.i)));
        let sadI = Math.round(0.5 * (main.i + second.i));
        let sadJ = Math.round(0.5 * (main.j + second.j));
        let sadVal = Infinity;
        for (let s = 1; s < steps; s++) {
          const frac = s / steps;
          const ti = Math.round(main.i + frac * (second.i - main.i));
          const tj = Math.round(main.j + frac * (second.j - main.j));
          const tv = psi[tj * N + ti];
          if (tv < sadVal) {
            sadVal = tv;
            sadI = ti;
            sadJ = tj;
          }
        }
        saddlePoints.push({ x: sadI * h, y: sadJ * h, psi: sadVal, corner: cIdx });
        tokens.push({ corner: cIdx, token: `c+${cIdx}(b++,L-)` });
        cornerHasSaddle[cIdx] = true;
        cornerCounts[cIdx]++;
      } else {
        tokens.push({ corner: cIdx, token: `c+${cIdx}` });
        cornerCounts[cIdx]++;
      }
    }

    tokens.sort((a, b) => a.corner - b.corner || a.token.localeCompare(b.token));
    const cot = `B+{${tokens.map((t) => t.token).join(".")}}`;
    const corners = [0, 1, 2].map((c) => (cornerHasSaddle[c] ? 3 : Math.min(2, cornerCounts[c])));
    return { cot, corners, primary, ellipticCenters, saddlePoints };
  }

  recordSample(perfNowMs = 0) {
    const obs = this.observables();
    const topo = this.extractTopology();
    const dtEst =
      this.history.length > 0
        ? Math.max(0.001, this.time - this.history[this.history.length - 1].time)
        : 0.02;

    let nodeId = this.cotToNodeId.get(topo.cot);
    if (nodeId === undefined) {
      nodeId = this.liveNodes.length;
      this.cotToNodeId.set(topo.cot, nodeId);
      this.liveNodes.push({
        id: nodeId,
        state: topo.cot,
        corners: topo.corners,
        samples: 0,
        runs: 0,
        exposure: 0,
        repPsi: Float32Array.from(this.psi),
        repOmega: Float32Array.from(this.omega),
        repTopo: topo,
      });
    }
    const nd = this.liveNodes[nodeId];
    nd.samples += 1;
    nd.exposure += dtEst;
    // Refresh representative snapshot once node is well-established (e.g. 4th sample)
    if (nd.samples === 4) {
      nd.repPsi = Float32Array.from(this.psi);
      nd.repOmega = Float32Array.from(this.omega);
      nd.repTopo = topo;
    }

    let transitioned = false;
    if (this.currentLiveNode < 0) {
      nd.runs += 1;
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

    const keepField = this.history.length % 2 === 0 || transitioned;
    const item = {
      time: +this.time.toFixed(4),
      cot: topo.cot,
      nodeId,
      prevNodeId: this.prevLiveNode,
      transitioned,
      corners: topo.corners,
      energy: obs.energy,
      enstrophy: obs.enstrophy,
      topo,
      snapPsi: keepField ? Float32Array.from(this.psi) : null,
      snapOmega: keepField ? Float32Array.from(this.omega) : null,
    };
    this.history.push(item);

    // Prune old field buffers beyond maxFieldSnapshots while keeping scalar/COT history
    if (this.history.length > this.maxFieldSnapshots * 2) {
      const dropIdx = this.history.length - this.maxFieldSnapshots * 2 - 1;
      if (dropIdx >= 0 && this.history[dropIdx]) {
        this.history[dropIdx].snapPsi = null;
        this.history[dropIdx].snapOmega = null;
      }
    }
    if (this.history.length > this.maxHistory) this.history.shift();
    return item;
  }

  restoreToNodeState(nodeId) {
    if (nodeId < 0 || nodeId >= this.liveNodes.length) return false;
    const nd = this.liveNodes[nodeId];
    if (!nd.repPsi || nd.repPsi.length !== this.psi.length) return false;
    for (let i = 0; i < this.psi.length; i++) {
      this.psi[i] = nd.repPsi[i];
      this.omega[i] = nd.repOmega[i];
    }
    this.applyWallVorticity(this.omega, this.psi);
    return true;
  }

  getLiveGraphObject() {
    const k = this.liveNodes.length;
    const totalValid = Math.max(
      1,
      this.liveNodes.reduce((acc, nd) => acc + nd.samples, 0)
    );
    const edges = [];
    const outSum = new Float64Array(k);
    const adj = Array.from({ length: k }, () => []);
    for (const [key, w] of this.liveEdges.entries()) {
      const [uStr, vStr] = key.split(":");
      const u = parseInt(uStr, 10);
      const v = parseInt(vStr, 10);
      const e = { source: u, target: v, weight: w, skip: 0 };
      edges.push(e);
      outSum[u] += w;
      adj[u].push(e);
    }
    edges.sort((a, b) => b.weight - a.weight || a.source - b.source);

    let occEntropy = 0;
    let condEntropy = 0;
    let activeOcc = 0;
    for (let u = 0; u < k; u++) {
      const s = this.liveNodes[u].samples;
      if (s > 0) {
        const p = s / totalValid;
        occEntropy -= p * Math.log2(p);
        if (outSum[u] > 0) {
          let rowH = 0;
          for (const e of adj[u]) {
            const pe = e.weight / outSum[u];
            rowH -= pe * Math.log2(pe);
          }
          condEntropy += s * rowH;
          activeOcc += s;
        }
      }
    }
    if (activeOcc > 0) condEntropy /= activeOcc;

    return {
      nodes: this.liveNodes,
      edges,
      invalidFrames: 0,
      totalTransitions: this.totalLiveTransitions,
      totalSkipTransitions: 0,
      occupancyEntropy: occEntropy,
      conditionalEntropy: condEntropy,
    };
  }

  exportToTfdaCase() {
    if (this.history.length < 20) return null;
    const hist = this.history;
    const n = hist.length;
    const dt =
      n > 1 && hist[n - 1].time > hist[0].time
        ? +((hist[n - 1].time - hist[0].time) / (n - 1)).toFixed(5)
        : 0.02;

    const counts = new Map();
    const cornerByCot = new Map();
    for (const h of hist) {
      counts.set(h.cot, (counts.get(h.cot) || 0) + 1);
      if (!cornerByCot.has(h.cot)) cornerByCot.set(h.cot, h.corners);
    }
    const orderedCots = [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a));
    if (orderedCots.length < 2) {
      // Ensure at least 2 states if flow was completely steady
      orderedCots.push("B+{c+0.c+1}");
      cornerByCot.set("B+{c+0.c+1}", [1, 1, 0]);
    }
    const cotToId = new Map(orderedCots.map((c, idx) => [c, idx]));

    const nodes = orderedCots.map((c, idx) => ({
      id: idx,
      state: c,
      corners: cornerByCot.get(c),
      samples: counts.get(c) || 0,
      runs: 1,
      exposure: +((counts.get(c) || 0) * dt).toFixed(3),
      energy: 0,
      enstrophy: 0,
    }));

    const rle = [];
    let cur = cotToId.get(hist[0].cot);
    let len = 1;
    for (let i = 1; i < n; i++) {
      const id = cotToId.get(hist[i].cot);
      if (id === cur) len++;
      else {
        rle.push([cur, len]);
        cur = id;
        len = 1;
      }
    }
    rle.push([cur, len]);

    return {
      reynolds: Math.round(this.reynolds),
      customLabel: `Live Sim Re=${Math.round(this.reynolds)} (${n} frames)`,
      dt: Math.max(0.001, dt),
      t0: hist[0].time,
      n,
      nodes,
      edges: [],
      rle,
      obs_stride: 1,
      energyRaw: Float64Array.from(hist, (h) => h.energy),
      enstrophyRaw: Float64Array.from(hist, (h) => h.enstrophy),
    };
  }
}

function rdbuColor(val, lim) {
  const t = Math.max(-1, Math.min(1, val / lim));
  // Diverging blue (-1) -> light slate/white (0) -> crimson/red (+1)
  if (t < 0) {
    const s = -t;
    const r = Math.round(248 * (1 - s) + 23 * s);
    const g = Math.round(250 * (1 - s) + 92 * s);
    const b = Math.round(252 * (1 - s) + 168 * s);
    return [r, g, b];
  }
  const s = t;
  const r = Math.round(248 * (1 - s) + 185 * s);
  const g = Math.round(250 * (1 - s) + 48 * s);
  const b = Math.round(252 * (1 - s) + 28 * s);
  return [r, g, b];
}

function speedColor(mag, maxMag) {
  const t = Math.max(0, Math.min(1, Math.sqrt(mag / Math.max(1e-9, maxMag))));
  const r = Math.round(15 + 225 * Math.pow(t, 1.6));
  const g = Math.round(28 + 185 * t);
  const b = Math.round(68 + 130 * (1 - 0.55 * t));
  return [r, g, b];
}

// Marching-squares iso-contour stroke on grid field[j * N + i] (j=0 bottom, j=N-1 top)
function strokeIsoContour(ctx, field, N, level, x0, y0, boxSize) {
  const K = N - 1;
  const scale = boxSize / K;
  const toX = (gx) => x0 + gx * scale;
  const toY = (gy) => y0 + boxSize - gy * scale;

  ctx.beginPath();
  for (let j = 0; j < K; j++) {
    const r0 = j * N;
    const r1 = (j + 1) * N;
    for (let i = 0; i < K; i++) {
      const v00 = field[r0 + i] - level;
      const v10 = field[r0 + i + 1] - level;
      const v11 = field[r1 + i + 1] - level;
      const v01 = field[r1 + i] - level;

      const idx =
        (v00 >= 0 ? 1 : 0) |
        (v10 >= 0 ? 2 : 0) |
        (v11 >= 0 ? 4 : 0) |
        (v01 >= 0 ? 8 : 0);
      if (idx === 0 || idx === 15) continue;

      const interp = (a, b) => {
        const d = a - b;
        return Math.abs(d) > 1e-14 ? a / d : 0.5;
      };
      // Edges: 0=bottom(v00..v10), 1=right(v10..v11), 2=top(v01..v11), 3=left(v00..v01)
      const pt = (edge) => {
        if (edge === 0) return [toX(i + interp(v00, v10)), toY(j)];
        if (edge === 1) return [toX(i + 1), toY(j + interp(v10, v11))];
        if (edge === 2) return [toX(i + interp(v01, v11)), toY(j + 1)];
        return [toX(i), toY(j + interp(v00, v01))];
      };

      const segs =
        idx === 1 || idx === 14
          ? [[3, 0]]
          : idx === 2 || idx === 13
            ? [[0, 1]]
            : idx === 3 || idx === 12
              ? [[3, 1]]
              : idx === 4 || idx === 11
                ? [[1, 2]]
                : idx === 6 || idx === 9
                  ? [[0, 2]]
                  : idx === 7 || idx === 8
                    ? [[3, 2]]
                    : idx === 5
                      ? [[3, 2], [0, 1]]
                      : [[3, 0], [1, 2]];

      for (const [eA, eB] of segs) {
        const [ax, ay] = pt(eA);
        const [bx, by] = pt(eB);
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
      }
    }
  }
  ctx.stroke();
}

let offscreenCanvas = null;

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
    lang = "en",
  } = {}
) {
  const { ctx, width } = setupHiDPICanvas(canvas, Math.min(470, Math.max(350, widthGuess(canvas))));
  const height = parseFloat(canvas.style.height) || 430;
  const padT = 26;
  const padB = 18;
  const padX = 20;
  const boxSize = Math.max(180, Math.min(width - 2 * padX, height - padT - padB));
  const x0 = Math.round((width - boxSize) / 2);
  const y0 = padT;

  const N = sim.n;
  if (!offscreenCanvas) offscreenCanvas = document.createElement("canvas");
  if (offscreenCanvas.width !== N || offscreenCanvas.height !== N) {
    offscreenCanvas.width = N;
    offscreenCanvas.height = N;
  }
  const octx = offscreenCanvas.getContext("2d");
  const img = octx.createImageData(N, N);
  const data = img.data;

  const psi = overridePsi || sim.psi;
  const omega = overrideOmega || sim.omega;
  let psiMin = -0.05;
  let psiMax = 0.001;
  for (let idx = 0; idx < N * N; idx++) {
    if (psi[idx] < psiMin) psiMin = psi[idx];
    if (psi[idx] > psiMax) psiMax = psi[idx];
  }

  for (let j = 0; j < N; j++) {
    const imgRow = (N - 1 - j) * N;
    const simRow = j * N;
    for (let i = 0; i < N; i++) {
      let rgb;
      if (fieldMode === "vorticity") {
        rgb = rdbuColor(omega[simRow + i], 12.0);
      } else if (fieldMode === "psi") {
        const pv = psi[simRow + i];
        rgb = pv < 0 ? rdbuColor(pv, Math.abs(psiMin)) : rdbuColor(pv, Math.max(1e-4, psiMax));
      } else {
        const jj = Math.max(1, Math.min(N - 2, j));
        const ii = Math.max(1, Math.min(N - 2, i));
        const c = jj * N + ii;
        const u = j === N - 1 ? sim.uLid[i] : (psi[c + N] - psi[c - N]) / (2 * sim.h);
        const v = -(psi[c + 1] - psi[c - 1]) / (2 * sim.h);
        rgb = speedColor(Math.hypot(u, v), 1.0);
      }
      const pOff = (imgRow + i) * 4;
      data[pOff] = rgb[0];
      data[pOff + 1] = rgb[1];
      data[pOff + 2] = rgb[2];
      data[pOff + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(offscreenCanvas, x0, y0, boxSize, boxSize);

  // Clip inside cavity square
  ctx.beginPath();
  ctx.rect(x0, y0, boxSize, boxSize);
  ctx.clip();

  // Iso-psi streamline contours
  if (showStreamlines) {
    ctx.strokeStyle =
      fieldMode === "speed" ? "rgba(241, 245, 249, 0.55)" : "rgba(15, 23, 42, 0.72)";
    ctx.lineWidth = 1.05;
    const nNeg = 9;
    for (let k = 1; k <= nNeg; k++) {
      const lvl = psiMin * 0.94 * Math.pow(k / nNeg, 1.35);
      if (lvl < -5e-5) strokeIsoContour(ctx, psi, N, lvl, x0, y0, boxSize);
    }

    // Logarithmically spaced positive contours for secondary corner eddies
    if (psiMax > 2e-5) {
      ctx.strokeStyle = fieldMode === "speed" ? "#fde047" : "#d97706";
      ctx.lineWidth = 1.45;
      const lo = Math.log10(2e-5);
      const hi = Math.log10(Math.max(4e-5, psiMax * 0.92));
      const nPos = 5;
      for (let k = 0; k < nPos; k++) {
        const lvl = Math.pow(10, lo + ((hi - lo) * k) / Math.max(1, nPos - 1));
        strokeIsoContour(ctx, psi, N, lvl, x0, y0, boxSize);
      }
    }
  }

  // Lagrangian tracer particles
  if (showParticles) {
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

  // Critical points & monitored corner boxes
  if (showCritical && topo) {
    const cornerBoxes = [
      { label: "c0 (BR)", x: x0 + boxSize * 0.68, y: y0 + boxSize * 0.68, w: boxSize * 0.31, h: boxSize * 0.31 },
      { label: "c1 (BL)", x: x0 + boxSize * 0.01, y: y0 + boxSize * 0.68, w: boxSize * 0.31, h: boxSize * 0.31 },
      { label: "c2 (TL)", x: x0 + boxSize * 0.01, y: y0 + boxSize * 0.06, w: boxSize * 0.27, h: boxSize * 0.32 },
    ];
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "rgba(15, 23, 42, 0.42)";
    ctx.lineWidth = 1.1;
    ctx.font = "700 10.5px Consolas, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    for (let c = 0; c < 3; c++) {
      const b = cornerBoxes[c];
      ctx.strokeRect(b.x, b.y, b.w, b.h);
      ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
      ctx.fillRect(b.x + 3, b.y + 3, 76, 15);
      ctx.fillStyle = "#0f172a";
      ctx.fillText(`${b.label}=${topo.corners[c]}`, b.x + 6, b.y + 14);
    }
    ctx.restore();

    // Primary vortex center
    const px = x0 + topo.primary.x * boxSize;
    const py = y0 + (1.0 - topo.primary.y) * boxSize;
    ctx.beginPath();
    ctx.arc(px, py, 5.5, 0, 2 * Math.PI);
    ctx.fillStyle = "#0f172a";
    ctx.fill();
    ctx.lineWidth = 1.6;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    // Secondary elliptic centers (c+)
    for (const ec of topo.ellipticCenters) {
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

    // Hyperbolic saddle points (b++)
    for (const sp of topo.saddlePoints) {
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

  // Cavity border & moving top lid banner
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
  ctx.font = '700 11.5px "Segoe UI", sans-serif';
  ctx.textAlign = "center";
  ctx.fillText(
    lang === "ja"
      ? `上蓋駆動 U(x) →   (クリック/ドラッグで渦インパルス注入)`
      : `Moving Top Lid U(x) →   (Click/drag inside cavity to inject vortex impulse)`,
    x0 + boxSize / 2,
    y0 - 8
  );

  return { x0, y0, boxSize };
}

function widthGuess(canvas) {
  return Math.floor(canvas.parentElement.getBoundingClientRect().width || 440);
}

export function drawPlanarCotTree(canvas, topo, lang = "en") {
  const { ctx, width, height } = setupHiDPICanvas(canvas, 195);
  if (!topo) return;

  const rootX = width * 0.5;
  const rootY = 30;

  // Build tree children under outer boundary root B+
  const branches = [
    { label: "Core ψ<0", sub: "primary", color: "#173b56", saddle: false },
  ];
  const cornerNames = ["c+0 (BR)", "c+1 (BL)", "c+2 (TL)"];
  for (let c = 0; c < 3; c++) {
    const code = topo.corners[c];
    if (code === 1) {
      branches.push({ label: cornerNames[c], sub: "single eddy", color: "#007c83", saddle: false });
    } else if (code === 2) {
      branches.push({ label: cornerNames[c], sub: "eddy #1", color: "#176a97", saddle: false });
      branches.push({ label: cornerNames[c], sub: "eddy #2", color: "#176a97", saddle: false });
    } else if (code === 3) {
      branches.push({ label: cornerNames[c], sub: "b++ saddle", color: "#c2410c", saddle: true });
    }
  }

  const midY = 98;
  const leafY = 158;
  const spacing = width / (branches.length + 1);

  // Edges from B+ root
  for (let idx = 0; idx < branches.length; idx++) {
    const bx = spacing * (idx + 1);
    const br = branches[idx];
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(rootX, rootY + 13);
    ctx.lineTo(bx, midY - 13);
    ctx.stroke();

    if (br.saddle) {
      // Saddle node branches into two enclosed sub-vortices (b++, L-)
      for (const dx of [-24, 24]) {
        ctx.strokeStyle = "#c2410c";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(bx, midY + 12);
        ctx.lineTo(bx + dx, leafY - 10);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(bx + dx, leafY, 9, 0, 2 * Math.PI);
        ctx.fillStyle = "#f59e0b";
        ctx.fill();
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = 1.1;
        ctx.stroke();

        ctx.fillStyle = "#0f172a";
        ctx.font = "700 8.5px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(dx < 0 ? "c+" : "L-", bx + dx, leafY + 0.5);
      }
    }

    ctx.beginPath();
    ctx.arc(bx, midY, 13, 0, 2 * Math.PI);
    ctx.fillStyle = br.color;
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.fillStyle = "#ffffff";
    ctx.font = "700 9px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(br.saddle ? "b++" : idx === 0 ? "c-" : `c+${br.label[2]}`, bx, midY + 0.5);

    ctx.fillStyle = "#334155";
    ctx.font = '600 10px "Segoe UI", sans-serif';
    ctx.fillText(br.label, bx, midY + (br.saddle ? -21 : 23));
  }

  // Root node B+
  ctx.beginPath();
  ctx.roundRect(rootX - 36, rootY - 13, 72, 26, 6);
  ctx.fillStyle = "#0f172a";
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 11px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("Root B+", rootX, rootY);

  ctx.fillStyle = "#0f4c5c";
  ctx.font = "700 11px Consolas, monospace";
  ctx.textAlign = "left";
  ctx.fillText(
    `${lang === "ja" ? "抽出 COT:" : "Extracted COT:"} ${topo.cot}`,
    12,
    height - 10
  );
}

let thumbOffscreen = null;

export function drawStateThumbnail(canvas, nodeObj, gridN) {
  const { ctx, width, height } = setupHiDPICanvas(canvas, 130);
  if (!nodeObj || !nodeObj.repPsi || !nodeObj.repOmega) return;
  const N = gridN;
  if (nodeObj.repPsi.length !== N * N) return;

  if (!thumbOffscreen) thumbOffscreen = document.createElement("canvas");
  if (thumbOffscreen.width !== N || thumbOffscreen.height !== N) {
    thumbOffscreen.width = N;
    thumbOffscreen.height = N;
  }
  const octx = thumbOffscreen.getContext("2d");
  const img = octx.createImageData(N, N);
  const data = img.data;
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
  octx.putImageData(img, 0, 0);

  const boxSize = Math.min(width - 8, height - 8);
  const x0 = Math.round((width - boxSize) / 2);
  const y0 = Math.round((height - boxSize) / 2);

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
    for (const ec of topo.ellipticCenters) {
      ctx.beginPath();
      ctx.arc(x0 + ec.x * boxSize, y0 + (1 - ec.y) * boxSize, 3.2, 0, 2 * Math.PI);
      ctx.fillStyle = "#f59e0b";
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 0.9;
      ctx.stroke();
    }
    for (const sp of topo.saddlePoints) {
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

  ctx.strokeStyle = nodeRankColor(nodeObj.id);
  ctx.lineWidth = 2.4;
  ctx.strokeRect(x0, y0, boxSize, boxSize);
}

export function drawIntegratedSimTimeline(canvas, history, viewIndex, lang = "en") {
  const { ctx, width, height } = setupHiDPICanvas(canvas, 175);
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

  // Top strip: color-coded COT State Barcode S(t) matching Transition Graph node colors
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

  // Bottom chart: Normalized E(t) & Z(t) + vertical transition lines
  const chTop = barY + barH + 10;
  const chH = Math.max(48, plotH - barH - 10);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(padL, chTop, plotW, chH);
  ctx.strokeStyle = "#dbe3ec";
  ctx.strokeRect(padL, chTop, plotW, chH);

  // Dotted vertical lines at topological state transitions S_u -> S_v
  ctx.save();
  ctx.strokeStyle = "rgba(100, 116, 139, 0.35)";
  ctx.lineWidth = 0.9;
  ctx.setLineDash([2, 2]);
  for (let i = 1; i < n; i++) {
    if (history[i].nodeId !== history[i - 1].nodeId) {
      const x = xOfIdx(i);
      ctx.beginPath();
      ctx.moveTo(x, barY + barH);
      ctx.lineTo(x, chTop + chH);
      ctx.stroke();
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

  ctx.fillStyle = "#334155";
  ctx.font = '600 10px "Segoe UI", sans-serif';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("E(t), Z(t)", padL - 7, chTop + chH / 2);

  // X ticks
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

  // Active playhead / scrub cursor
  const cIdx = Math.max(0, Math.min(n - 1, viewIndex));
  const cx = xOfIdx(cIdx);
  ctx.strokeStyle = "#dc2626";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  ctx.moveTo(cx, padT - 2);
  ctx.lineTo(cx, padT + plotH + 2);
  ctx.stroke();

  if (cIdx < n - 1) {
    ctx.fillStyle = "rgba(220, 38, 38, 0.9)";
    ctx.font = '700 10px "Segoe UI", sans-serif';
    ctx.textAlign = cx > padL + plotW - 95 ? "right" : "left";
    ctx.fillText(
      lang === "ja" ? "履歴再生中" : "REPLAY",
      cx + (cx > padL + plotW - 95 ? -5 : 5),
      chTop + 6
    );
  }

  return { padL, plotW, n, tMin, tMax };
}
