import {
  unpackTrajectory,
  buildTransitionGraph,
  symbolicRecurrenceCurve,
  numericAcfAndPsd,
  indicatorSpectrum,
  evaluateHarmonicPhaseSkill,
  quantizeSeriesByTrainQuantiles,
  discreteTransferEntropyWithNull,
  generateSyntheticCase,
  parseCustomFileText,
} from "./kernels.js";
import {
  computeGraphLayout,
  drawTransitionGraph,
  drawCavitySchematic,
  drawTimeSeriesScrubber,
  drawScientificChart,
  nodeRankColor,
} from "./charts.js";
import {
  CavityFluidSimulator,
  drawFluidField,
  drawPlanarCotTree,
  drawStateThumbnail,
  drawIntegratedSimTimeline,
} from "./fluid.js";
import { I18N, applyTranslations } from "./i18n.js";

const state = {
  lang: "en",
  summaryData: null,
  trajMap: null,
  customCases: new Map(),
  unpackedCache: new Map(),

  // Tab 1: Integrated Live Fluid Simulation + Dynamic COT Transition Graph
  sim: null,
  simRunning: true,
  simRe: 8500,
  simGrid: 65,
  simField: "vorticity",
  simStreamlines: true,
  simParticles: true,
  simCritical: true,
  fluidBoxGeom: null,
  simSelectedNode: -1, // -1 = follow active node automatically; >=0 = user-inspected node
  simGraphHits: [],
  simScrubIndex: null, // null = LIVE; integer = rewound history index
  simTimelineGeom: null,
  cachedSimLayout: null,
  cachedSimTopoSig: "",

  // Tab 2: Paper DNS 25-Re Graph Comparison
  keyA: "14000",
  keyB: "15400",
  errorPolicy: "skip",
  playing: false,
  speed: 1.0,
  cursorIndex: 0,
  selectedNodeA: 0,
  selectedNodeB: 0,
  hitTargetsA: [],
  hitTargetsB: [],
  scrubGeom: null,

  // Tab 3: Period
  periodKey: "15300",
  maxLag: 35,
  harmonics: 6,
  trainSplit: 0.5,
  acrossChartGeom: null,

  // Tab 4: Dependence
  teKey: "14000",
  teMode: "corners",
  teHistory: 2,
  teDelay: 15,
  teBlock: 500,
  depRe: 15300,
};

function getCaseObj(key) {
  if (state.customCases.has(key)) return state.customCases.get(key);
  return state.trajMap[key];
}

function getUnpacked(key) {
  if (!state.unpackedCache.has(key)) {
    const raw = getCaseObj(key);
    if (!raw) return null;
    state.unpackedCache.set(key, unpackTrajectory(raw));
  }
  return state.unpackedCache.get(key);
}

function populateSeriesDropdowns() {
  const selects = [
    document.getElementById("select-case-a"),
    document.getElementById("select-case-b"),
    document.getElementById("select-period-re"),
    document.getElementById("select-te-re"),
  ];
  const reKeys = state.summaryData.reynolds_list.map(String);
  const customKeys = [...state.customCases.keys()];

  selects.forEach((sel) => {
    const prev = sel.value;
    sel.innerHTML = "";
    for (const k of customKeys) {
      const opt = document.createElement("option");
      opt.value = k;
      opt.textContent = state.customCases.get(k).customLabel || k;
      sel.appendChild(opt);
    }
    for (const k of reKeys) {
      const opt = document.createElement("option");
      opt.value = k;
      const cMeta = state.summaryData.cases.find((c) => String(c.reynolds) === k);
      opt.textContent = cMeta ? `Re = ${k} (${cMeta.nodes} states)` : `Re = ${k}`;
      sel.appendChild(opt);
    }
    if ([...customKeys, ...reKeys].includes(prev)) sel.value = prev;
  });

  document.getElementById("select-case-a").value = state.keyA;
  document.getElementById("select-case-b").value = state.keyB;
  document.getElementById("select-period-re").value = state.periodKey;
  document.getElementById("select-te-re").value = state.teKey;
}

function findNearestSnapshotFields(sim, targetIdx, fallbackNodeId) {
  // Search nearby history frames for saved snapPsi/snapOmega, falling back to node representative field
  const hist = sim.history;
  for (let delta = 0; delta <= 2; delta++) {
    for (const sign of [1, -1]) {
      const j = targetIdx + sign * delta;
      if (j >= 0 && j < hist.length && hist[j].snapPsi && hist[j].snapOmega) {
        return { psi: hist[j].snapPsi, omega: hist[j].snapOmega };
      }
    }
  }
  const nd = sim.liveNodes[fallbackNodeId];
  if (nd && nd.repPsi && nd.repOmega) {
    return { psi: nd.repPsi, omega: nd.repOmega };
  }
  return { psi: null, omega: null };
}

function renderTabSim(perfNow = performance.now()) {
  const sim = state.sim;
  if (!sim || !sim.history.length) return;

  const hist = sim.history;
  const isReplay = state.simScrubIndex !== null && state.simScrubIndex < hist.length - 1;
  const viewIdx = isReplay
    ? Math.max(0, Math.min(hist.length - 1, state.simScrubIndex))
    : hist.length - 1;
  const frameItem = hist[viewIdx];
  const actNodeId = frameItem.nodeId;
  const prevNodeId = frameItem.prevNodeId;
  const actColor = nodeRankColor(actNodeId);

  let overridePsi = null;
  let overrideOmega = null;
  if (isReplay) {
    const fields = findNearestSnapshotFields(sim, viewIdx, actNodeId);
    overridePsi = fields.psi;
    overrideOmega = fields.omega;
  }

  // 1. Left: 2D Cavity Flow Field + Planar COT Tree
  state.fluidBoxGeom = drawFluidField(
    document.getElementById("canvas-fluid"),
    sim,
    frameItem.topo,
    {
      fieldMode: state.simField,
      showStreamlines: state.simStreamlines,
      showParticles: state.simParticles && !isReplay,
      showCritical: state.simCritical,
      overridePsi,
      overrideOmega,
      activeBorderColor: actColor,
      lang: state.lang,
    }
  );

  drawPlanarCotTree(document.getElementById("canvas-cot-tree"), frameItem.topo, state.lang);

  // Active state color-matched pill in top bar
  const pill = document.getElementById("sim-active-state-pill");
  const shortCot =
    frameItem.cot.length > 26 ? `${frameItem.cot.slice(0, 25)}…` : frameItem.cot;
  pill.textContent = `S${actNodeId}: ${shortCot}`;
  pill.style.background = actColor;
  pill.style.borderColor = actColor;

  document.getElementById("meta-sim-corners").textContent =
    `corners: (${frameItem.corners.join(", ")})`;
  document.getElementById("sim-status-badge").textContent =
    `t = ${frameItem.time.toFixed(2)} · frame ${viewIdx + 1}/${hist.length}`;
  document.getElementById("meta-sim-scrub").textContent = isReplay
    ? state.lang === "ja"
      ? `履歴再生 t = ${frameItem.time.toFixed(2)}`
      : `REPLAY t = ${frameItem.time.toFixed(2)}`
    : "LIVE";

  document.getElementById("sim-live-metrics").innerHTML = [
    ["Active Node", `S${actNodeId}`],
    ["ψ_min (Core)", frameItem.topo.primary.psi.toFixed(4)],
    ["Corner Centers", `${frameItem.topo.ellipticCenters.length}`],
    ["Saddles (b++)", `${frameItem.topo.saddlePoints.length}`],
    ["Energy E(t)", frameItem.energy.toFixed(5)],
    ["Enstrophy Z(t)", frameItem.enstrophy.toFixed(2)],
  ]
    .map(
      ([l, v]) =>
        `<div class="metric-box"><span class="metric-label">${l}</span><span class="metric-val">${v}</span></div>`
    )
    .join("");

  // 2. Right Top: Live Growing & Animating COT State Transition Graph
  const liveGraph = sim.getLiveGraphObject();
  const topoSig = `${liveGraph.nodes.length}:${liveGraph.edges.length}`;
  if (!state.cachedSimLayout || state.cachedSimTopoSig !== topoSig) {
    state.cachedSimLayout = computeGraphLayout(liveGraph);
    state.cachedSimTopoSig = topoSig;
  }
  const pulseElapsed = perfNow - sim.lastTransitionPerfMs;
  const pulseProgress =
    !isReplay && pulseElapsed >= 0 && pulseElapsed <= 700
      ? pulseElapsed / 700.0
      : isReplay && frameItem.transitioned
        ? 0.55
        : -1;

  const inspectedId =
    state.simSelectedNode >= 0 && state.simSelectedNode < liveGraph.nodes.length
      ? state.simSelectedNode
      : actNodeId;

  state.simGraphHits = drawTransitionGraph(
    document.getElementById("canvas-sim-live-graph"),
    liveGraph,
    state.cachedSimLayout,
    {
      activeNode: actNodeId,
      prevNode: prevNodeId,
      selectedNode: inspectedId,
      pulseProgress,
      colorByNodeId: true,
      height: 315,
    }
  );

  document.getElementById("meta-sim-unique").textContent =
    `|V| = ${liveGraph.nodes.length} · |E| = ${liveGraph.edges.length}`;

  const dict = I18N[state.lang];
  document.getElementById("sim-graph-metrics").innerHTML = [
    [dict.mStates, `${liveGraph.nodes.length}`],
    [dict.mEdges, `${liveGraph.edges.length}`],
    [dict.mTrans, `${liveGraph.totalTransitions}`],
    [dict.mOccH, liveGraph.occupancyEntropy.toFixed(2)],
    [dict.mCondH, liveGraph.conditionalEntropy.toFixed(2)],
  ]
    .map(
      ([l, v]) =>
        `<div class="metric-box"><span class="metric-label">${l}</span><span class="metric-val">${v}</span></div>`
    )
    .join("");

  // 3. Right Bottom: Inspected Node Representative 2D Streamline Thumbnail & Metadata
  const inspectedNode = liveGraph.nodes[inspectedId];
  if (inspectedNode) {
    drawStateThumbnail(document.getElementById("canvas-state-thumb"), inspectedNode, sim.n);
    const totalFrames = Math.max(
      1,
      liveGraph.nodes.reduce((acc, nd) => acc + nd.samples, 0)
    );
    const sharePct = ((100 * inspectedNode.samples) / totalFrames).toFixed(1);
    const outEdges = liveGraph.edges
      .filter((e) => e.source === inspectedId)
      .slice(0, 4)
      .map((e) => `S${e.target} (${e.weight})`)
      .join(", ");
    const lockNote =
      state.simSelectedNode >= 0
        ? state.lang === "ja"
          ? " [固定選択中・再クリックで自動追従]"
          : " [pinned · click node again to auto-follow]"
        : state.lang === "ja"
          ? " [現在状態に自動追従中]"
          : " [following active state]";
    const nColor = nodeRankColor(inspectedId);
    document.getElementById("sim-node-inspector").innerHTML =
      `<div style="margin-bottom:0.25rem;"><span class="mono-badge" style="background:${nColor};color:#fff;border-color:${nColor};font-weight:700;">Node S${inspectedId}</span>` +
      `<span style="font-size:0.78rem;color:#64748b;">${lockNote}</span></div>` +
      `<div>Corners: <code>(${inspectedNode.corners.join(", ")})</code> &nbsp;·&nbsp; ` +
      `Occupancy: <strong>${inspectedNode.samples}</strong> frames (<strong>${sharePct}%</strong>, ${inspectedNode.runs} visits)</div>` +
      `<div style="font-size:0.8rem;color:#475569;">Outbound: ${outEdges || "–"}</div>` +
      `<div class="cot-string" style="margin-top:0.2rem;">${inspectedNode.state}</div>`;
  }

  // 4. Bottom Full-Width: Synchronized State Barcode S(t) + E(t), Z(t) Timeline
  state.simTimelineGeom = drawIntegratedSimTimeline(
    document.getElementById("canvas-sim-timeline"),
    hist,
    viewIdx,
    state.lang
  );
}

function prevValidState(states, idx, policy) {
  for (let i = idx - 1; i >= 0; i--) {
    if (states[i] < 0) {
      if (policy === "break") return -1;
      continue;
    }
    if (states[i] !== states[idx]) return states[i];
  }
  return -1;
}

function renderMetricsStrip(containerId, graph) {
  const el = document.getElementById(containerId);
  const dict = I18N[state.lang];
  const items = [
    [dict.mStates, `${graph.nodes.length}`],
    [dict.mEdges, `${graph.edges.length}`],
    [dict.mTrans, `${graph.totalTransitions}`],
    [dict.mSkips, `${graph.totalSkipTransitions}`],
    [dict.mOccH, graph.occupancyEntropy.toFixed(3)],
    [dict.mCondH, graph.conditionalEntropy.toFixed(3)],
  ];
  el.innerHTML = items
    .map(
      ([lbl, val]) =>
        `<div class="metric-box"><span class="metric-label">${lbl}</span><span class="metric-val">${val}</span></div>`
    )
    .join("");
}

function renderInspector(elId, unpacked, graph, selectedId, activeId, timeVal) {
  const el = document.getElementById(elId);
  const showId = selectedId >= 0 && selectedId < graph.nodes.length ? selectedId : activeId;
  if (showId < 0 || showId >= graph.nodes.length) {
    el.innerHTML = `<strong>t = ${timeVal.toFixed(2)}</strong> — <span class="cot-string">status: unresolved COT frame (${state.errorPolicy})</span>`;
    return;
  }
  const nd = graph.nodes[showId];
  const totalValid = Math.max(1, unpacked.n - graph.invalidFrames);
  const share = ((100 * nd.samples) / totalValid).toFixed(1);
  el.innerHTML =
    `<div><strong>State S${nd.id}</strong> &nbsp;|&nbsp; corners <code>(${nd.corners.join(", ")})</code> &nbsp;|&nbsp; ` +
    `occupancy: <strong>${nd.samples}</strong> frames (${share}%, ${nd.exposure.toFixed(2)} time units, ${nd.runs} runs)</div>` +
    `<div class="cot-string">COT: ${nd.state}</div>`;
}

function renderStateTable(unpacked, graph) {
  const tbody = document.querySelector("#table-states-a tbody");
  const totalValid = Math.max(1, unpacked.n - graph.invalidFrames);
  tbody.innerHTML = graph.nodes
    .map((nd) => {
      const cls = nd.id === state.selectedNodeA ? 'class="selected-row"' : "";
      const pct = ((100 * nd.samples) / totalValid).toFixed(2);
      return (
        `<tr data-node-id="${nd.id}" ${cls}>` +
        `<td class="left"><code>S${nd.id}</code></td>` +
        `<td class="left"><code>(${nd.corners.join(",")})</code></td>` +
        `<td>${nd.samples}</td>` +
        `<td>${pct}%</td>` +
        `<td>${nd.runs}</td>` +
        `<td>${nd.exposure.toFixed(2)}</td>` +
        `<td class="left"><code style="font-size:0.78rem">${nd.state}</code></td>` +
        `</tr>`
      );
    })
    .join("");
  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.selectedNodeA = parseInt(tr.getAttribute("data-node-id"), 10);
      renderTab1(false);
    });
  });
}

let cachedGraphA = null;
let cachedLayoutA = null;
let cachedGraphAKey = "";
let cachedGraphB = null;
let cachedLayoutB = null;
let cachedGraphBKey = "";

function renderTab1(rebuildGraphs = true) {
  const unpA = getUnpacked(state.keyA);
  const unpB = getUnpacked(state.keyB);
  if (!unpA || !unpB) return;

  const gKeyA = `${state.keyA}:${state.errorPolicy}`;
  if (rebuildGraphs || cachedGraphAKey !== gKeyA) {
    cachedGraphA = buildTransitionGraph(unpA, state.errorPolicy);
    cachedLayoutA = computeGraphLayout(cachedGraphA);
    cachedGraphAKey = gKeyA;
    if (state.selectedNodeA >= cachedGraphA.nodes.length) state.selectedNodeA = 0;
    renderMetricsStrip("metrics-a", cachedGraphA);
    renderStateTable(unpA, cachedGraphA);
    document.getElementById("meta-graph-a").textContent = unpA.label;
  }

  const gKeyB = `${state.keyB}:${state.errorPolicy}`;
  if (rebuildGraphs || cachedGraphBKey !== gKeyB) {
    cachedGraphB = buildTransitionGraph(unpB, state.errorPolicy);
    cachedLayoutB = computeGraphLayout(cachedGraphB);
    cachedGraphBKey = gKeyB;
    if (state.selectedNodeB >= cachedGraphB.nodes.length) state.selectedNodeB = 0;
    renderMetricsStrip("metrics-b", cachedGraphB);
    document.getElementById("meta-graph-b").textContent = unpB.label;
  }

  const idxA = Math.min(unpA.n - 1, Math.max(0, state.cursorIndex));
  const idxB = Math.min(unpB.n - 1, Math.floor((idxA / Math.max(1, unpA.n - 1)) * (unpB.n - 1)));
  const tNow = unpA.t0 + idxA * unpA.dt;

  document.getElementById("time-readout").textContent = `t = ${tNow.toFixed(2)} (${idxA + 1}/${unpA.n})`;
  const slider = document.getElementById("slider-time");
  slider.max = String(unpA.n - 1);
  slider.value = String(idxA);

  const actA = unpA.states[idxA];
  const prevA = actA >= 0 ? prevValidState(unpA.states, idxA, state.errorPolicy) : -1;
  const actB = unpB.states[idxB];
  const prevB = actB >= 0 ? prevValidState(unpB.states, idxB, state.errorPolicy) : -1;

  state.hitTargetsA = drawTransitionGraph(
    document.getElementById("canvas-graph-a"),
    cachedGraphA,
    cachedLayoutA,
    { activeNode: actA, prevNode: prevA, selectedNode: state.selectedNodeA, height: 320 }
  );
  state.hitTargetsB = drawTransitionGraph(
    document.getElementById("canvas-graph-b"),
    cachedGraphB,
    cachedLayoutB,
    { activeNode: actB, prevNode: prevB, selectedNode: state.selectedNodeB, height: 320 }
  );

  renderInspector("inspector-a", unpA, cachedGraphA, state.selectedNodeA, actA, tNow);
  renderInspector("inspector-b", unpB, cachedGraphB, state.selectedNodeB, actB, tNow);

  drawCavitySchematic(
    document.getElementById("canvas-cavity-a"),
    {
      time: tNow,
      nodeId: actA,
      corners: actA >= 0 ? cachedGraphA.nodes[actA].corners : [-1, -1, -1],
    },
    state.lang
  );
  drawCavitySchematic(
    document.getElementById("canvas-cavity-b"),
    {
      time: unpB.t0 + idxB * unpB.dt,
      nodeId: actB,
      corners: actB >= 0 ? cachedGraphB.nodes[actB].corners : [-1, -1, -1],
    },
    state.lang
  );

  state.scrubGeom = drawTimeSeriesScrubber(
    document.getElementById("canvas-scrubber"),
    unpA,
    unpB,
    tNow
  );
}

function renderTab2() {
  const cases = state.summaryData.cases;
  const reArr = cases.map((c) => c.reynolds);
  const sH3 = cases.map((c) => c.harmonic.test_skill_H3);
  const sH6 = cases.map((c) => c.harmonic.carrier_test_skill_H6);
  const sH12 = cases.map((c) => c.harmonic.test_skill_H12);
  const rPhi = cases.map((c) => c.harmonic.recurrence_near_carrier);

  const currentUnp = getUnpacked(state.periodKey);
  const activeReNum = /^\d+$/.test(state.periodKey) ? parseInt(state.periodKey, 10) : null;

  state.acrossChartGeom = drawScientificChart(
    document.getElementById("canvas-across-re"),
    [
      { x: reArr, y: sH6, color: "#176a97", width: 2.0, points: true, pointRadius: 3.3 },
      { x: reArr, y: sH3, color: "#7aaec8", width: 1.3, dashed: true },
      { x: reArr, y: sH12, color: "#c47a1c", width: 1.3, dashed: true },
      { x: reArr, y: rPhi, color: "#007c83", width: 2.0, points: true, pointRadius: 3.0 },
    ],
    {
      height: 235,
      xLabel: state.lang === "ja" ? "Reynolds 数 Re" : "Reynolds number Re",
      yLabel: state.lang === "ja" ? "S_H / 再帰一致度 R_φ" : "Skill S_H / Recurrence R_φ",
      xDomain: [13950, 16050],
      yDomain: [-0.02, 1.05],
      highlightX: activeReNum,
    }
  );

  if (!currentUnp) return;
  document.getElementById("meta-period-series").textContent = currentUnp.label;

  const maxSpan = Math.max(2.0, (currentUnp.n * currentUnp.dt) / 4.2);
  const maxP = Math.min(state.maxLag, maxSpan);
  const minP = Math.min(2.0, maxP * 0.35);
  const lagStride = currentUnp.n >= 15000 ? 2 : 1;
  const rec = symbolicRecurrenceCurve(
    currentUnp.states,
    currentUnp.nodes.length,
    currentUnp.dt,
    minP,
    maxP,
    lagStride
  );
  const obsDt = currentUnp.dt * currentUnp.obsStride;
  const numDiag = numericAcfAndPsd(currentUnp.energy, obsDt, minP, maxP);
  const indSpec = indicatorSpectrum(currentUnp.states, currentUnp.nodes.length, currentUnp.dt);

  let bestSpecF = 1 / Math.max(1.0, maxP * 0.5);
  let bestSpecPow = -1;
  for (let i = 1; i < indSpec.frequency.length; i++) {
    const f = indSpec.frequency[i];
    if (f >= 1.0 / Math.max(2.5, maxP) && f <= 0.5 / currentUnp.dt && indSpec.power[i] > bestSpecPow) {
      bestSpecPow = indSpec.power[i];
      bestSpecF = f;
    }
  }
  const presetCase = activeReNum ? cases.find((c) => c.reynolds === activeReNum) : null;
  const carrierT = presetCase?.harmonic?.carrier_period || +(1.0 / bestSpecF).toFixed(4);

  drawScientificChart(
    document.getElementById("canvas-recurrence"),
    [{ x: rec.periods, y: rec.scores, color: "#007c83", width: 1.6 }],
    {
      height: 225,
      xLabel:
        state.lang === "ja" ? "ラグ / 周期候補 (無次元時間)" : "Lag / candidate period (flow time units)",
      yLabel: "R_ℓ",
      xDomain: [minP, maxP],
      vLines: [{ x: carrierT, color: "#c2410c" }],
      markers: rec.peaks
        .slice(0, 3)
        .map((p) => ({ x: p.period, y: p.score, color: "#0f172a", r: 3.8 })),
    }
  );

  drawScientificChart(
    document.getElementById("canvas-acf"),
    [{ x: numDiag.acfPeriods, y: numDiag.acfScores, color: "#ad4b22", width: 1.6 }],
    {
      height: 225,
      xLabel:
        state.lang === "ja" ? "ラグ / 周期候補 (無次元時間)" : "Lag / candidate period (flow time units)",
      yLabel: "Energy ACF C_ℓ",
      xDomain: [minP, maxP],
      vLines: [{ x: carrierT, color: "#c2410c" }],
      markers: numDiag.acfPeaks
        .slice(0, 3)
        .map((p) => ({ x: p.period, y: p.score, color: "#0f172a", r: 3.8 })),
    }
  );

  const fMaxPlot = activeReNum ? 0.5 : Math.min(2.0, 0.5 / Math.max(0.01, currentUnp.dt));
  const normBand = (freqArr, powArr) => {
    let mx = 0;
    const xs = [];
    const ys = [];
    for (let i = 1; i < freqArr.length; i++) {
      if (freqArr[i] >= 0.02 && freqArr[i] <= fMaxPlot) {
        if (powArr[i] > mx) mx = powArr[i];
      }
    }
    const scale = mx > 0 ? 1 / mx : 1;
    for (let i = 1; i < freqArr.length; i++) {
      if (freqArr[i] >= 0.02 && freqArr[i] <= fMaxPlot) {
        xs.push(freqArr[i]);
        ys.push(powArr[i] * scale);
      }
    }
    return { x: xs, y: ys };
  };
  const cotBand = normBand(indSpec.frequency, indSpec.power);
  const enBand = normBand(numDiag.psdFreq, numDiag.psdPower);

  drawScientificChart(
    document.getElementById("canvas-spectra"),
    [
      { x: cotBand.x, y: cotBand.y, color: "#176a97", width: 1.5 },
      { x: enBand.x, y: enBand.y, color: "#c47a1c", width: 1.4 },
    ],
    {
      height: 230,
      xLabel: state.lang === "ja" ? "周波数 f (1 / 時間単位)" : "Frequency f (inverse flow time)",
      yLabel: state.lang === "ja" ? "正規化パワー" : "Normalized power",
      xDomain: [0.02, fMaxPlot],
      yDomain: [-0.02, 1.06],
    }
  );

  const liveHarm = evaluateHarmonicPhaseSkill(
    currentUnp.states,
    currentUnp.nodes.length,
    currentUnp.dt,
    carrierT,
    state.harmonics,
    state.trainSplit
  );
  const topRec = rec.peaks[0]
    ? `${rec.peaks[0].period.toFixed(2)} (${rec.peaks[0].score.toFixed(3)})`
    : "none";
  const topAcf = numDiag.acfPeaks[0]
    ? `${numDiag.acfPeaks[0].period.toFixed(2)} (${numDiag.acfPeaks[0].score.toFixed(3)})`
    : "none";

  let recAtCarrier = 0;
  let bestDiff = Infinity;
  for (let i = 0; i < rec.periods.length; i++) {
    const d = Math.abs(rec.periods[i] - carrierT);
    if (d < bestDiff) {
      bestDiff = d;
      recAtCarrier = rec.scores[i];
    }
  }

  document.getElementById("harmonic-live-metrics").innerHTML = [
    [state.lang === "ja" ? "搬送周期候補 T₀" : "Carrier Candidate T₀", carrierT.toFixed(3)],
    [
      state.lang === "ja"
        ? `後半 Brier skill (H=${state.harmonics})`
        : `Held-Out Skill (H=${state.harmonics})`,
      Number.isFinite(liveHarm.testSkill) ? liveHarm.testSkill.toFixed(3) : "–",
    ],
    [state.lang === "ja" ? "搬送周期での R_φ" : "Carrier Recurrence R_φ", recAtCarrier.toFixed(3)],
    [state.lang === "ja" ? "最大再帰ピーク" : "Top Recurrence Peak", topRec],
    [state.lang === "ja" ? "最大 Energy ACF" : "Top Energy ACF Peak", topAcf],
    [
      state.lang === "ja" ? "学習 / 評価フレーム" : "Train / Test Valid",
      `${liveHarm.trainObserved || 0} / ${liveHarm.testObserved || 0}`,
    ],
  ]
    .map(
      ([l, v]) =>
        `<div class="metric-box"><span class="metric-label">${l}</span><span class="metric-val">${v}</span></div>`
    )
    .join("");
}

function renderTab3() {
  const unp = getUnpacked(state.teKey);
  if (!unp) return;

  let seriesA;
  let seriesB;
  let nBins = 4;
  let labelFwd = "c0 → c1";
  let labelRev = "c1 → c0";
  const horizons = [1, 5, 10, 20, 30, 50, 80];

  if (state.teMode === "corners") {
    const startIdx = unp.n >= 2000 ? Math.floor(unp.n * 0.75) : 0;
    seriesA = unp.c0.subarray(startIdx);
    seriesB = unp.c1.subarray(startIdx);
    nBins = 4;
  } else {
    const bins = state.teMode === "quant3" ? 3 : state.teMode === "quant6" ? 6 : 4;
    nBins = bins;
    const obsLen = unp.energy.length;
    const mask = new Uint8Array(obsLen);
    for (let i = 0; i < obsLen; i++) {
      const fIdx = Math.min(unp.n - 1, i * unp.obsStride);
      mask[i] = unp.states[fIdx] >= 0 ? 1 : 0;
    }
    const trainEnd = Math.max(10, Math.floor(obsLen * 0.45));
    const testStart = obsLen >= 1000 ? Math.floor(obsLen * 0.72) : 0;
    const qE = quantizeSeriesByTrainQuantiles(unp.energy, bins, mask, trainEnd);
    const qZ = quantizeSeriesByTrainQuantiles(unp.enstrophy, bins, mask, trainEnd);
    seriesA = qE.subarray(testStart);
    seriesB = qZ.subarray(testStart);
    labelFwd = `Energy → Enstrophy (${bins} bins)`;
    labelRev = `Enstrophy → Energy (${bins} bins)`;
  }

  const effDelay =
    state.teMode === "corners"
      ? state.teDelay
      : Math.max(1, Math.round(state.teDelay / unp.obsStride));
  const effHorizons =
    state.teMode === "corners"
      ? horizons.filter((h) => h < seriesA.length * 0.25)
      : horizons
          .map((h) => Math.max(1, Math.round(h / unp.obsStride)))
          .filter((h) => h < seriesA.length * 0.25);
  const safeHorizons = effHorizons.length ? effHorizons : [1, 2, 4];
  const physHorizons =
    state.teMode === "corners"
      ? safeHorizons.map((h) => +(h * unp.dt).toFixed(3))
      : safeHorizons.map((h) => +(h * unp.dt * unp.obsStride).toFixed(3));

  const resFwd = discreteTransferEntropyWithNull(seriesA, seriesB, {
    nBins,
    history: state.teHistory,
    delay: effDelay,
    horizons: safeHorizons,
    blockSize: state.teBlock,
    surrogates: 49,
    seed: 42,
  });
  const resRev = discreteTransferEntropyWithNull(seriesB, seriesA, {
    nBins,
    history: state.teHistory,
    delay: effDelay,
    horizons: safeHorizons,
    blockSize: state.teBlock,
    surrogates: 49,
    seed: 142,
  });

  drawScientificChart(
    document.getElementById("canvas-live-te"),
    [
      { x: physHorizons, y: resFwd.observed, color: "#007c83", width: 2.0, points: true },
      { x: physHorizons, y: resFwd.nullMean, color: "#007c83", width: 1.2, dashed: true },
      { x: physHorizons, y: resRev.observed, color: "#ad4b22", width: 2.0, points: true },
      { x: physHorizons, y: resRev.nullMean, color: "#ad4b22", width: 1.2, dashed: true },
    ],
    {
      height: 245,
      xLabel:
        state.lang === "ja" ? "予測ホライズン h (無次元時間)" : "Prediction horizon h (flow time units)",
      yLabel: "Transfer Entropy (bits)",
    }
  );

  const nullDesc = resFwd.isExact
    ? "Exact 4! = 24 block permutations"
    : `MC 49 surrogates (${resFwd.nBlocks} blocks × ${resFwd.effectiveBlockSize})`;
  document.getElementById("te-live-summary").innerHTML = [
    [`Max TE (${labelFwd})`, `${resFwd.obsMax.toFixed(4)} bits`],
    [`Block-null p (${labelFwd})`, resFwd.pValue.toFixed(3)],
    [`Max TE (${labelRev})`, `${resRev.obsMax.toFixed(4)} bits`],
    [`Block-null p (${labelRev})`, resRev.pValue.toFixed(3)],
    ["Null Reference", nullDesc],
  ]
    .map(
      ([l, v]) =>
        `<div class="metric-box"><span class="metric-label">${l}</span><span class="metric-val">${v}</span></div>`
    )
    .join("");

  renderPrecomputedDependencePanels();
}

function renderPrecomputedDependencePanels() {
  const reKey = String(state.depRe);
  const catObj = state.summaryData.categorical_curves_h30[reKey] || {};
  const c01 = catObj.c0_to_c1 || [];
  const c10 = catObj.c1_to_c0 || [];

  drawScientificChart(
    document.getElementById("canvas-precomp-cat"),
    [
      {
        x: c01.map((d) => d.L),
        y: c01.map((d) => d.mean),
        yLow: c01.map((d) => d.min),
        yHigh: c01.map((d) => d.max),
        color: "#007c83",
        bandColor: "rgba(0, 124, 131, 0.14)",
        width: 1.8,
        points: true,
      },
      {
        x: c10.map((d) => d.L),
        y: c10.map((d) => d.mean),
        yLow: c10.map((d) => d.min),
        yHigh: c10.map((d) => d.max),
        color: "#ad4b22",
        bandColor: "rgba(173, 75, 34, 0.14)",
        width: 1.8,
        points: true,
      },
    ],
    {
      height: 225,
      xLabel: "Library size L (held-out evaluation)",
      yLabel: "Incremental Brier gain (h=0.3)",
    }
  );

  const ccmRows = state.summaryData.strict_ccm_h0_6re.filter((r) => r.reynolds === state.depRe);
  const e2z = ccmRows.filter((r) => r.manifold === "energy");
  const z2e = ccmRows.filter((r) => r.manifold === "enstrophy");

  drawScientificChart(
    document.getElementById("canvas-precomp-ccm"),
    [
      {
        x: e2z.map((d) => d.library_size),
        y: e2z.map((d) => d.rho_mean),
        yLow: e2z.map((d) => d.rho_min),
        yHigh: e2z.map((d) => d.rho_max),
        color: "#176a97",
        bandColor: "rgba(23, 106, 151, 0.14)",
        width: 1.8,
        points: true,
      },
      {
        x: z2e.map((d) => d.library_size),
        y: z2e.map((d) => d.rho_mean),
        yLow: z2e.map((d) => d.rho_min),
        yHigh: z2e.map((d) => d.rho_max),
        color: "#8b5cf6",
        bandColor: "rgba(139, 92, 246, 0.14)",
        width: 1.8,
        points: true,
      },
    ],
    {
      height: 225,
      xLabel: "CCM library size L (strict temporal exclusion)",
      yLabel: "Cross-map skill ρ (h=0)",
      yDomain: [-0.1, 1.05],
    }
  );
}

function activateTab(targetId) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.getAttribute("data-tab") === targetId);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === targetId);
  });
  if (targetId === "panel-sim") renderTabSim();
  else if (targetId === "panel-graph") renderTab1(false);
  else if (targetId === "panel-period") renderTab2();
  else if (targetId === "panel-dependence") renderTab3();
}

function registerCustomCase(key, caseObj) {
  state.customCases.set(key, caseObj);
  state.unpackedCache.delete(key);
  state.keyA = key;
  state.periodKey = key;
  state.teKey = key;
  state.cursorIndex = 0;
  state.selectedNodeA = 0;
  populateSeriesDropdowns();
  cachedGraphAKey = "";
  renderTab1(true);
  renderTab2();
  renderTab3();
}

function resetSimUiState() {
  state.simSelectedNode = -1;
  state.simScrubIndex = null;
  state.cachedSimLayout = null;
  state.cachedSimTopoSig = "";
}

function warmAdvanceSim(frames = 60) {
  for (let i = 0; i < frames; i++) {
    state.sim.step(4, null, false);
    state.sim.recordSample(performance.now());
  }
}

async function readDroppedFile(file) {
  if (file.name.endsWith(".gz")) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("This browser does not support DecompressionStream for .gz files.");
    }
    const ds = new DecompressionStream("gzip");
    const decompressed = file.stream().pipeThrough(ds);
    return await new Response(decompressed).text();
  }
  return await file.text();
}

function syncSimToggleBtn() {
  const btn = document.getElementById("btn-sim-toggle");
  btn.textContent = state.simRunning ? I18N[state.lang].btnSimPause : I18N[state.lang].btnSimPlay;
}

function wireEvents() {
  document.getElementById("btn-lang").addEventListener("click", () => {
    state.lang = state.lang === "en" ? "ja" : "en";
    applyTranslations(state.lang);
    syncSimToggleBtn();
    renderTabSim();
    renderTab1(true);
    renderTab2();
    renderTab3();
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.getAttribute("data-tab")));
  });

  // Tab 1: Integrated Fluid Simulation & Live COT Transition Graph
  const setSimRe = (reVal, doSpinup = false) => {
    state.simRe = reVal;
    state.sim.reynolds = reVal;
    document.getElementById("slider-sim-re").value = String(reVal);
    document.getElementById("val-sim-re").textContent = `Re = ${reVal}`;
    if (doSpinup) {
      resetSimUiState();
      state.sim.quickSpinup(true);
      warmAdvanceSim(50);
      state.simRunning = true;
      syncSimToggleBtn();
      renderTabSim();
    }
  };
  document.getElementById("slider-sim-re").addEventListener("input", (e) => {
    setSimRe(parseInt(e.target.value, 10) || 5000, false);
  });
  document.querySelectorAll(".sim-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setSimRe(parseInt(btn.getAttribute("data-re"), 10), true);
    });
  });
  document.getElementById("select-sim-grid").addEventListener("change", (e) => {
    state.simGrid = parseInt(e.target.value, 10) || 65;
    resetSimUiState();
    state.sim.initGrid(state.simGrid, state.simRe);
    state.sim.quickSpinup(true);
    warmAdvanceSim(state.simGrid <= 65 ? 45 : 15);
    document.getElementById("meta-sim-fps").textContent =
      `${state.simGrid}×${state.simGrid} · Arakawa + DST-I`;
    renderTabSim();
  });
  document.getElementById("select-sim-field").addEventListener("change", (e) => {
    state.simField = e.target.value;
    renderTabSim();
  });
  document.getElementById("chk-sim-stream").addEventListener("change", (e) => {
    state.simStreamlines = e.target.checked;
    renderTabSim();
  });
  document.getElementById("chk-sim-part").addEventListener("change", (e) => {
    state.simParticles = e.target.checked;
    renderTabSim();
  });
  document.getElementById("chk-sim-crit").addEventListener("change", (e) => {
    state.simCritical = e.target.checked;
    renderTabSim();
  });

  document.getElementById("btn-sim-toggle").addEventListener("click", () => {
    state.simRunning = !state.simRunning;
    if (state.simRunning) {
      state.simScrubIndex = null; // Exit replay mode back to LIVE
    }
    syncSimToggleBtn();
    renderTabSim();
  });
  document.getElementById("btn-sim-spinup").addEventListener("click", () => {
    resetSimUiState();
    state.sim.quickSpinup(true);
    warmAdvanceSim(50);
    state.simRunning = true;
    syncSimToggleBtn();
    renderTabSim();
  });
  document.getElementById("btn-sim-reset").addEventListener("click", () => {
    resetSimUiState();
    state.sim.resetFlow();
    state.sim.recordSample(performance.now());
    state.simRunning = true;
    syncSimToggleBtn();
    renderTabSim();
  });
  document.getElementById("btn-sim-export").addEventListener("click", () => {
    while (state.sim.history.length < 140) {
      state.sim.step(4, null, false);
      state.sim.recordSample(performance.now());
    }
    const simCase = state.sim.exportToTfdaCase();
    if (simCase) {
      registerCustomCase("live_sim_flow", simCase);
      activateTab("panel-period");
    }
  });

  // Click node on Live COT Transition Graph -> inspect thumbnail (click again to unpin)
  const simGraphCanvas = document.getElementById("canvas-sim-live-graph");
  simGraphCanvas.addEventListener("click", (ev) => {
    const rect = simGraphCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    for (const hit of state.simGraphHits) {
      if (Math.hypot(x - hit.x, y - hit.y) <= hit.r) {
        state.simSelectedNode = state.simSelectedNode === hit.id ? -1 : hit.id;
        renderTabSim();
        return;
      }
    }
  });

  // Restore live 2D fluid solver directly to inspected graph node's flow field
  document.getElementById("btn-restore-node").addEventListener("click", () => {
    const liveGraph = state.sim.getLiveGraphObject();
    const targetId =
      state.simSelectedNode >= 0 && state.simSelectedNode < liveGraph.nodes.length
        ? state.simSelectedNode
        : state.sim.currentLiveNode;
    if (state.sim.restoreToNodeState(targetId)) {
      state.simScrubIndex = null;
      state.sim.recordSample(performance.now());
      renderTabSim();
    }
  });

  // Bidirectional timeline scrubber on Tab 1 (rewinds BOTH 2D fluid field & COT Transition Graph)
  const simTimeline = document.getElementById("canvas-sim-timeline");
  let draggingSimTime = false;
  const scrubSimAt = (clientX) => {
    if (!state.simTimelineGeom || !state.sim.history.length) return;
    const rect = simTimeline.getBoundingClientRect();
    const x = clientX - rect.left;
    const frac = Math.max(
      0,
      Math.min(1, (x - state.simTimelineGeom.padL) / state.simTimelineGeom.plotW)
    );
    state.simRunning = false;
    state.simScrubIndex = Math.round(frac * (state.sim.history.length - 1));
    syncSimToggleBtn();
    renderTabSim();
  };
  simTimeline.addEventListener("pointerdown", (ev) => {
    draggingSimTime = true;
    simTimeline.setPointerCapture(ev.pointerId);
    scrubSimAt(ev.clientX);
  });
  simTimeline.addEventListener("pointermove", (ev) => {
    if (draggingSimTime) scrubSimAt(ev.clientX);
  });
  simTimeline.addEventListener("pointerup", () => {
    draggingSimTime = false;
  });

  // Mouse/pointer vortex impulse inside cavity canvas
  const fluidCanvas = document.getElementById("canvas-fluid");
  let draggingFluid = false;
  let prevMouse = null;
  const injectAtPointer = (ev, signHint = 1) => {
    if (!state.fluidBoxGeom) return;
    const rect = fluidCanvas.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    const { x0, y0, boxSize } = state.fluidBoxGeom;
    const fx = (px - x0) / boxSize;
    const fy = 1.0 - (py - y0) / boxSize;
    if (fx > 0.03 && fx < 0.97 && fy > 0.03 && fy < 0.97) {
      state.simScrubIndex = null;
      state.sim.injectImpulse(fx, fy, 6.5 * signHint, 0.055);
      if (!state.simRunning) {
        state.sim.recordSample(performance.now());
        renderTabSim();
      }
    }
  };
  fluidCanvas.addEventListener("pointerdown", (ev) => {
    draggingFluid = true;
    prevMouse = { x: ev.clientX, y: ev.clientY };
    fluidCanvas.setPointerCapture(ev.pointerId);
    injectAtPointer(ev, ev.shiftKey ? -1 : 1);
  });
  fluidCanvas.addEventListener("pointermove", (ev) => {
    if (!draggingFluid) return;
    const dx = prevMouse ? ev.clientX - prevMouse.x : 0;
    prevMouse = { x: ev.clientX, y: ev.clientY };
    injectAtPointer(ev, dx >= 0 ? 0.55 : -0.55);
  });
  fluidCanvas.addEventListener("pointerup", () => {
    draggingFluid = false;
    prevMouse = null;
  });

  // Tab 2 controls
  document.getElementById("select-case-a").addEventListener("change", (e) => {
    state.keyA = e.target.value;
    state.cursorIndex = 0;
    state.selectedNodeA = 0;
    renderTab1(true);
  });
  document.getElementById("select-case-b").addEventListener("change", (e) => {
    state.keyB = e.target.value;
    state.selectedNodeB = 0;
    renderTab1(true);
  });
  document.getElementById("select-error-policy").addEventListener("change", (e) => {
    state.errorPolicy = e.target.value;
    renderTab1(true);
  });

  const btnPlay = document.getElementById("btn-play");
  btnPlay.addEventListener("click", () => {
    state.playing = !state.playing;
    const dict = I18N[state.lang];
    btnPlay.textContent = state.playing ? dict.btnPause : dict.btnPlay;
  });

  document.getElementById("select-speed").addEventListener("change", (e) => {
    state.speed = parseFloat(e.target.value) || 1.0;
  });
  document.getElementById("slider-time").addEventListener("input", (e) => {
    state.cursorIndex = parseInt(e.target.value, 10) || 0;
    renderTab1(false);
  });

  const bindNodeClick = (canvasId, isA) => {
    const c = document.getElementById(canvasId);
    c.addEventListener("click", (ev) => {
      const rect = c.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const y = ev.clientY - rect.top;
      const targets = isA ? state.hitTargetsA : state.hitTargetsB;
      for (const t of targets) {
        if (Math.hypot(x - t.x, y - t.y) <= t.r) {
          if (isA) {
            state.selectedNodeA = t.id;
            renderStateTable(getUnpacked(state.keyA), cachedGraphA);
          } else {
            state.selectedNodeB = t.id;
          }
          renderTab1(false);
          break;
        }
      }
    });
  };
  bindNodeClick("canvas-graph-a", true);
  bindNodeClick("canvas-graph-b", false);

  const scrubCanvas = document.getElementById("canvas-scrubber");
  let draggingScrub = false;
  const scrubAt = (clientX) => {
    if (!state.scrubGeom) return;
    const rect = scrubCanvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const frac = Math.max(0, Math.min(1, (x - state.scrubGeom.padL) / state.scrubGeom.plotW));
    const unpA = getUnpacked(state.keyA);
    if (unpA) {
      state.cursorIndex = Math.round(frac * (unpA.n - 1));
      renderTab1(false);
    }
  };
  scrubCanvas.addEventListener("pointerdown", (e) => {
    draggingScrub = true;
    scrubCanvas.setPointerCapture(e.pointerId);
    scrubAt(e.clientX);
  });
  scrubCanvas.addEventListener("pointermove", (e) => {
    if (draggingScrub) scrubAt(e.clientX);
  });
  scrubCanvas.addEventListener("pointerup", () => {
    draggingScrub = false;
  });

  // Tab 3 controls
  document.getElementById("select-period-re").addEventListener("change", (e) => {
    state.periodKey = e.target.value;
    renderTab2();
  });
  document.getElementById("slider-max-lag").addEventListener("input", (e) => {
    state.maxLag = parseInt(e.target.value, 10);
    document.getElementById("val-max-lag").textContent = `${state.maxLag}`;
    renderTab2();
  });
  document.getElementById("slider-harmonics").addEventListener("input", (e) => {
    state.harmonics = parseInt(e.target.value, 10);
    document.getElementById("val-harmonics").textContent = `H = ${state.harmonics}`;
    renderTab2();
  });
  document.getElementById("slider-train-split").addEventListener("input", (e) => {
    state.trainSplit = parseInt(e.target.value, 10) / 100;
    document.getElementById("val-train-split").textContent = `${Math.round(state.trainSplit * 100)}%`;
    renderTab2();
  });

  const acrossCanvas = document.getElementById("canvas-across-re");
  acrossCanvas.addEventListener("click", (ev) => {
    if (!state.acrossChartGeom) return;
    const rect = acrossCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const { padL, plotW, xMin, xMax } = state.acrossChartGeom;
    if (x < padL || x > padL + plotW) return;
    const clickedRe = xMin + ((x - padL) / plotW) * (xMax - xMin);
    let nearest = state.summaryData.reynolds_list[0];
    let bestD = Infinity;
    for (const r of state.summaryData.reynolds_list) {
      const d = Math.abs(r - clickedRe);
      if (d < bestD) {
        bestD = d;
        nearest = r;
      }
    }
    state.periodKey = String(nearest);
    document.getElementById("select-period-re").value = state.periodKey;
    renderTab2();
  });

  // Tab 4 controls
  document.getElementById("select-te-re").addEventListener("change", (e) => {
    state.teKey = e.target.value;
    renderTab3();
  });
  document.getElementById("select-te-mode").addEventListener("change", (e) => {
    state.teMode = e.target.value;
    renderTab3();
  });
  document.getElementById("slider-te-history").addEventListener("input", (e) => {
    state.teHistory = parseInt(e.target.value, 10);
    document.getElementById("val-te-history").textContent = `${state.teHistory}`;
  });
  document.getElementById("slider-te-delay").addEventListener("input", (e) => {
    state.teDelay = parseInt(e.target.value, 10);
    document.getElementById("val-te-delay").textContent = `${state.teDelay}`;
  });
  document.getElementById("slider-te-block").addEventListener("input", (e) => {
    state.teBlock = parseInt(e.target.value, 10);
    document.getElementById("val-te-block").textContent = `${state.teBlock}`;
  });
  document.getElementById("btn-recompute-te").addEventListener("click", () => renderTab3());
  document.getElementById("select-dep-re").addEventListener("change", (e) => {
    state.depRe = parseInt(e.target.value, 10);
    renderPrecomputedDependencePanels();
  });

  document.getElementById("btn-load-synth").addEventListener("click", () => {
    const preset = document.getElementById("select-synth-preset").value;
    const samples = parseInt(document.getElementById("input-synth-samples").value, 10) || 6000;
    const errPct = parseFloat(document.getElementById("input-synth-err").value) || 1.2;
    const synthCase = generateSyntheticCase(preset, {
      samples: Math.max(1000, Math.min(20000, samples)),
      errorRate: Math.max(0, Math.min(0.3, errPct / 100)),
      seed: Date.now() & 0xffff,
    });
    const key = `synth_${preset}`;
    registerCustomCase(key, synthCase);
    document.getElementById("custom-status").textContent =
      `Loaded ${synthCase.customLabel} (${synthCase.n} frames, ${synthCase.nodes.length} states). Active across Tabs 2–4.`;
  });

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const handleFile = async (file) => {
    const statusEl = document.getElementById("custom-status");
    try {
      statusEl.textContent = `Parsing ${file.name} locally...`;
      const text = await readDroppedFile(file);
      const parsed = parseCustomFileText(text, file.name);
      const key = `file_${file.name.replace(/[^a-zA-Z0-9_]/g, "_")}`;
      registerCustomCase(key, parsed);
      statusEl.textContent =
        `Parsed ${file.name} (${parsed.n} rows, dt=${parsed.dt}, ${parsed.nodes.length} distinct states). Loaded across Tabs 2–4.`;
    } catch (err) {
      statusEl.textContent = `Parse error: ${err.message}`;
    }
  };

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) handleFile(e.target.files[0]);
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer?.files?.[0]) handleFile(e.dataTransfer.files[0]);
  });

  const btnCopy = document.getElementById("btn-copy-bib");
  btnCopy.addEventListener("click", async () => {
    const bib = document.getElementById("bibtex-source").textContent;
    await navigator.clipboard.writeText(bib);
    const dict = I18N[state.lang];
    btnCopy.textContent = dict.copiedBib;
    setTimeout(() => {
      btnCopy.textContent = I18N[state.lang].btnCopyBib;
    }, 1600);
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      const activePanel = document.querySelector(".tab-panel.active")?.id;
      if (activePanel === "panel-sim") renderTabSim();
      else if (activePanel === "panel-graph") renderTab1(false);
      else if (activePanel === "panel-period") renderTab2();
      else if (activePanel === "panel-dependence") renderTab3();
    }, 100);
  });
}

function startMainLoop() {
  let lastTs = performance.now();
  function tick(now) {
    const dtSec = (now - lastTs) / 1000;
    lastTs = now;
    const activePanel = document.querySelector(".tab-panel.active")?.id;

    if (activePanel === "panel-sim" && state.simRunning && state.sim) {
      const substeps = state.simGrid <= 65 ? 5 : 3;
      state.sim.step(substeps, null, state.simParticles);
      state.sim.recordSample(now);
      renderTabSim(now);
    } else if (activePanel === "panel-graph" && state.playing) {
      const unpA = getUnpacked(state.keyA);
      if (unpA) {
        const stepFrames = Math.max(1, Math.round(dtSec * 140 * state.speed));
        state.cursorIndex = (state.cursorIndex + stepFrames) % unpA.n;
        renderTab1(false);
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

async function init() {
  state.sim = new CavityFluidSimulator(state.simGrid, state.simRe);
  state.sim.quickSpinup(true);
  warmAdvanceSim(55);

  const [sumResp, trajResp] = await Promise.all([
    fetch("./data/summary_25re.json"),
    fetch("./data/trajectories_25re.json"),
  ]);
  if (!sumResp.ok || !trajResp.ok) {
    throw new Error("Failed to load preset simulation JSON files.");
  }
  state.summaryData = await sumResp.json();
  state.trajMap = await trajResp.json();

  populateSeriesDropdowns();
  applyTranslations(state.lang);
  wireEvents();
  renderTabSim();

  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  }
  startMainLoop();
}

init().catch((err) => {
  console.error(err);
  const main = document.querySelector(".main-container");
  if (main) {
    const box = document.createElement("div");
    box.className = "note-callout";
    box.textContent = `Initialization error: ${err.message}`;
    main.prepend(box);
  }
});
