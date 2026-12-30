// Zero-dependency Node >= 20 test suite (`node --test tests/js/parity.test.mjs`) verifying
// mathematical invariants, Python <-> JavaScript numerical parity, all 25 stored DNS graph
// statistics, Merge-Tree topology & Marching Squares sign invariance, and honest missing-data handling.

import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  unpackTrajectory,
  buildTransitionGraph,
  buildUnionGraphDiff,
  transitionJsDivergence,
  symbolicRecurrenceCurve,
  estimateTrainingCarrier,
  evaluateHarmonicPhaseSkill,
  discreteTransferEntropyWithNull,
  generateSyntheticCase,
  parseCustomFileText,
  annotateCotRow,
} from "../../docs/js/kernels.js";
import {
  nearestCornerIndex,
  extractFlowTopology,
  marchingSquaresSegments,
} from "../../docs/js/topology.js";
import { CavityFluidSimulator } from "../../docs/js/fluid-core.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "../..");

const summaryData = JSON.parse(
  fs.readFileSync(path.join(REPO_ROOT, "docs/data/summary_25re.json"), "utf8")
);
const trajMap = JSON.parse(
  fs.readFileSync(path.join(REPO_ROOT, "docs/data/trajectories_25re.json"), "utf8")
);

test("Paper Eq. (7) corner convention c0=TL, c1=BL, c2=BR and tie rejection", () => {
  assert.equal(nearestCornerIndex(0.15, 0.85), 0); // Top-Left -> c0
  assert.equal(nearestCornerIndex(0.15, 0.15), 1); // Bottom-Left -> c1
  assert.equal(nearestCornerIndex(0.85, 0.15), 2); // Bottom-Right -> c2

  // Exact tie at (50, 25) between (50, 0) and (50, 50) must return null (unresolved), matching Python cot.py
  assert.equal(annotateCotRow("B+{c+}", "[(50.0, 25.0)]"), null);
  const valid = annotateCotRow("B+{c+.c+.c+}", "[(52.0, 12.0), (47.0, 52.0), (20.0, 54.0)]");
  assert.equal(valid.state, "B+{c+0.c+1.c+2}");
  assert.deepEqual(valid.corners, [1, 1, 1]);
});

test("All 25 DNS presets match Python graph node/edge counts and departure-weighted entropy", () => {
  assert.equal(summaryData.reynolds_list.length, 25);
  for (const cMeta of summaryData.cases) {
    const key = String(cMeta.reynolds);
    const unp = unpackTrajectory(trajMap[key]);
    const g = buildTransitionGraph(unp, "skip");
    assert.equal(g.nodes.length, cMeta.nodes, `node count mismatch at Re=${key}`);
    assert.equal(g.edges.length, cMeta.edges, `edge count mismatch at Re=${key}`);
    assert.equal(g.totalTransitions, cMeta.transitions, `transition mismatch at Re=${key}`);
    assert.equal(g.totalSkipTransitions, cMeta.skip_transitions, `skip mismatch at Re=${key}`);
    assert.ok(
      Math.abs(g.occupancyEntropy - cMeta.occupancy_entropy_bits) < 1e-5,
      `occupancy entropy mismatch at Re=${key}: JS=${g.occupancyEntropy} vs Py=${cMeta.occupancy_entropy_bits}`
    );
    assert.ok(
      Math.abs(g.conditionalEntropy - cMeta.conditional_entropy_bits) < 1e-5,
      `conditional entropy mismatch at Re=${key}: JS=${g.conditionalEntropy} vs Py=${cMeta.conditional_entropy_bits}`
    );
  }
});

test("Full integer-lag recurrence finds exact leading peaks on Re=14750 and Re=15000", () => {
  const unp14750 = unpackTrajectory(trajMap["14750"]);
  const rec14750 = symbolicRecurrenceCurve(
    unp14750.states,
    unp14750.nodes.length,
    unp14750.dt,
    2.0,
    35.0,
    1
  );
  assert.ok(Math.abs(rec14750.peaks[0].period - 6.37) < 1e-6);

  const unp15000 = unpackTrajectory(trajMap["15000"]);
  const rec15000 = symbolicRecurrenceCurve(
    unp15000.states,
    unp15000.nodes.length,
    unp15000.dt,
    2.0,
    35.0,
    1
  );
  assert.ok(Math.abs(rec15000.peaks[0].period - 12.77) < 1e-6);
});

test("Training-only harmonic carrier estimation is strictly invariant to held-out suffix", () => {
  const n = 2000;
  const dt = 0.01;
  const prefix = new Int32Array(1000);
  for (let i = 0; i < 1000; i++) prefix[i] = Math.floor(((i * dt) % 5.0) / 1.0) % 5;

  const series1 = new Int32Array(n);
  const series2 = new Int32Array(n);
  series1.set(prefix, 0);
  series2.set(prefix, 0);
  for (let i = 1000; i < n; i++) {
    series1[i] = Math.floor(((i * dt) % 5.0) / 1.0) % 5;
    series2[i] = Math.floor(((i * dt) % 3.1) / 0.62) % 5;
  }

  const est1 = estimateTrainingCarrier(series1, 5, dt, { trainFraction: 0.5, harmonics: 4 });
  const est2 = estimateTrainingCarrier(series2, 5, dt, { trainFraction: 0.5, harmonics: 4 });
  assert.equal(est1.status, "ok");
  assert.equal(est1.carrierPeriod, est2.carrierPeriod);
  assert.ok(Math.abs(est1.carrierPeriod - 5.0) < 0.15);

  // Nyquist violation returns unsupported NaN rather than misleading 0 skill
  const nyq = evaluateHarmonicPhaseSkill(series1, 5, 1.0, 4.0, 6, 0.5);
  assert.equal(nyq.status, "unsupported");
  assert.ok(Number.isNaN(nyq.testSkill));
});

test("Marching Squares asymptotic decider Q = a00*a11 - a10*a01 is sign-invariant", () => {
  // Saddle-decider counterexample: [[1, -2], [-2, 1]] has saddle -0.5 < 0 -> positive corners disconnected
  const cellPos = new Float64Array([1, -2, -2, 1]);
  const cellNeg = new Float64Array([-1, 2, 2, -1]);
  const segPos = marchingSquaresSegments(cellPos, 2, 0.0);
  const segNeg = marchingSquaresSegments(cellNeg, 2, 0.0);
  assert.equal(segPos.length, 8);
  assert.equal(segNeg.length, 8);
  for (let i = 0; i < segPos.length; i++) {
    assert.ok(Math.abs(segPos[i] - segNeg[i]) < 1e-12);
  }
});

test("DST-I Poisson eigenmode, Merge-Tree saddle membership, and fixed-clock solver invariants", () => {
  const N = 33;
  const K = N - 1;
  const sim = new CavityFluidSimulator(N, 5000, { sampleDt: 0.02 });
  // Analytic Dirichlet eigenmode sin(2*pi*x)*sin(3*pi*y) -> discrete eigenvalue eig[2, 1]
  const psiExact = new Float64Array(N * N);
  const omegaIn = new Float64Array(N * N);
  const s2x = Math.sin((Math.PI * 2) / (2 * K)) ** 2;
  const s2y = Math.sin((Math.PI * 3) / (2 * K)) ** 2;
  const lamDiscrete = (-4.0 / (sim.h * sim.h)) * (s2x + s2y);
  for (let j = 1; j < N - 1; j++) {
    for (let i = 1; i < N - 1; i++) {
      const val = Math.sin((2 * Math.PI * i) / K) * Math.sin((3 * Math.PI * j) / K);
      psiExact[j * N + i] = val;
      omegaIn[j * N + i] = -lamDiscrete * val;
    }
  }
  const psiOut = new Float64Array(N * N);
  sim.solvePoisson(omegaIn, psiOut);
  for (let idx = 0; idx < N * N; idx++) {
    assert.ok(Math.abs(psiOut[idx] - psiExact[idx]) < 1e-12);
  }

  // Merge-Tree saddle detection on bottom-right (c2) double-peaked eddy
  const testPsi = new Float64Array(N * N);
  for (let j = 1; j < N - 1; j++) {
    const y = j * sim.h;
    for (let i = 1; i < N - 1; i++) {
      const x = i * sim.h;
      let v = -0.1 * Math.sin(Math.PI * x) * Math.sin(Math.PI * y);
      if (x > 0.68 && y < 0.34) {
        const b1 = 4e-3 * Math.exp(-((x - 0.8) ** 2 + (y - 0.14) ** 2) / (2 * 0.04 ** 2));
        const b2 = 4e-3 * Math.exp(-((x - 0.91) ** 2 + (y - 0.24) ** 2) / (2 * 0.04 ** 2));
        const ridge = 1.5e-3 * Math.exp(-((x - 0.855) ** 2 + (y - 0.19) ** 2) / (2 * 0.05 ** 2));
        v = b1 + b2 + ridge;
      }
      testPsi[j * N + i] = v;
    }
  }
  const topo = extractFlowTopology(testPsi, N, { psiThreshold: 2e-5, persistenceTau: 5e-5 });
  assert.ok(topo.cot.includes("c+2(b++,L-)"), `expected c+2(b++,L-), got ${topo.cot}`);
  assert.equal(topo.corners[2], 3);
  for (const sd of topo.saddlePoints) {
    assert.ok(sd.psi >= 2e-5, `reported saddle psi=${sd.psi} must lie inside superlevel component`);
  }

  // Fixed physical sampling clock & bounded snapshot ring buffer
  sim.quickSpinup(true, 1.5);
  for (let k = 0; k < 25; k++) sim.advanceOneSample(0, true);
  assert.equal(sim.history.length, 26);
  for (let k = 1; k < sim.history.length; k++) {
    assert.ok(Math.abs(sim.history[k].time - sim.history[k - 1].time - 0.02) < 1e-12);
    for (const sd of sim.history[k].topo.saddlePoints) {
      assert.ok(sd.psi >= 2e-5);
    }
  }
});

test("Custom loader rejects irregular timestamps and never fabricates missing energy/enstrophy", () => {
  const lines = ["time,state"];
  for (let i = 0; i < 40; i++) {
    lines.push(`${(i * 0.01).toFixed(2)},${i % 2 === 0 ? "Alpha" : "Beta"}`);
  }
  const parsed = parseCustomFileText(lines.join("\n"), "nominal.csv");
  assert.equal(parsed.hasObservables, false);
  assert.equal(parsed.hasCorners, false);
  assert.equal(parsed.energyRaw.length, 0);

  // Irregular timestamp gap must throw instead of silently compressing clock
  const gapped = ["time,state", "0.00,A", "0.01,B", "0.02,A", "1.03,B", "1.04,A"];
  assert.throws(() => parseCustomFileText(gapped.join("\n"), "gapped.csv"), /Irregular timestamp/);
});

test("Unidirectional synthetic benchmark preserves (c0, c1), forward TE > reverse TE, and 0% error", () => {
  const syn = generateSyntheticCase("unidirectional", {
    samples: 4000,
    errorRate: 0.0,
    seed: 42,
  });
  const unp = unpackTrajectory(syn);
  for (let i = 0; i < unp.n; i++) assert.ok(unp.states[i] >= 0);

  const resFwd = discreteTransferEntropyWithNull(unp.c0, unp.c1, {
    nBins: 4,
    history: 1,
    delay: 1,
    horizons: [15],
    blockSize: 400,
    surrogates: 19,
  });
  const resRev = discreteTransferEntropyWithNull(unp.c1, unp.c0, {
    nBins: 4,
    history: 1,
    delay: 1,
    horizons: [15],
    blockSize: 400,
    surrogates: 19,
  });
  assert.equal(resFwd.status, "ok");
  assert.ok(
    resFwd.obsMax > resRev.obsMax + 0.3,
    `expected forward TE (${resFwd.obsMax}) >> reverse TE (${resRev.obsMax})`
  );

  // Union diff & JS divergence symmetry check
  const gA = buildTransitionGraph(unpackTrajectory(trajMap["14000"]));
  const gB = buildTransitionGraph(unpackTrajectory(trajMap["15300"]));
  const diff = buildUnionGraphDiff(gA, gB);
  assert.ok(diff.jsDivergence > 0 && diff.jsDivergence <= 1.0);
  assert.ok(Math.abs(transitionJsDivergence(gA, gB) - transitionJsDivergence(gB, gA)) < 1e-12);
});

test("Cross-language Python <-> JavaScript SSP-RK3 + Woods-2 + Trapezoidal Quadrature parity", () => {
  const simJs = new CavityFluidSimulator(33, 5000, { wallOrder: 2 });
  simJs.dt = 0.005;
  simJs.injectImpulse(0.7, 0.3, 4.0, 0.08, false);
  simJs.step(5, null, false, "rk3");
  const obsJs = simJs.observables();
  let minPsiJs = Infinity;
  for (let i = 0; i < simJs.psi.length; i++) if (simJs.psi[i] < minPsiJs) minPsiJs = simJs.psi[i];

  const pyCode = [
    "import json, sys, numpy as np",
    "sys.path.insert(0, 'src')",
    "from lid_cavity.simulation import CavityFlowSolver",
    "s = CavityFlowSolver(5000.0, grid_points=33, dt=0.005, wall_order=2)",
    "s.inject_vortex_impulse(0.7, 0.3, strength=4.0, radius=0.08)",
    "s.step(5, scheme='rk3')",
    "obs = s.observables()",
    "print(json.dumps({'min_psi': float(np.min(s.psi)), 'energy': obs['energy'], 'enstrophy': obs['enstrophy']}))",
  ].join("; ");

  const pyOut = execFileSync("python", ["-B", "-X", "utf8", "-c", pyCode], {
    cwd: REPO_ROOT,
    encoding: "utf8",
  });
  const pyRes = JSON.parse(pyOut.trim());

  assert.ok(Math.abs(minPsiJs - pyRes.min_psi) < 1e-12, `min_psi drift: ${minPsiJs} vs ${pyRes.min_psi}`);
  assert.ok(Math.abs(obsJs.energy - pyRes.energy) < 1e-12, `energy drift: ${obsJs.energy} vs ${pyRes.energy}`);
  assert.ok(
    Math.abs(obsJs.enstrophy - pyRes.enstrophy) < 1e-9,
    `enstrophy drift: ${obsJs.enstrophy} vs ${pyRes.enstrophy}`
  );
});
