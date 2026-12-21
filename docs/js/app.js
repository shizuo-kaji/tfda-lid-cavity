import {
  unpackTrajectory,
  buildTransitionGraph,
  buildUnionGraphDiff,
  computeEdgeEventResponse,
  computeDwellSurvival,
  symbolicRecurrenceCurve,
  numericAcfAndPsd,
  indicatorSpectrum,
  estimateTrainingCarrier,
  evaluateHarmonicPhaseSkill,
  quantizeSeriesByTrainQuantiles,
  discreteTransferEntropyWithNull,
  generateSyntheticCase,
  parseCustomFileText,
  transitionJsDivergence,
} from "./kernels.js";
import {
  computeGraphLayout,
  drawTransitionGraph,
  drawUnionDiffGraph,
  drawJsDivergenceHeatmap,
  drawCavitySchematic,
  drawTimeSeriesScrubber,
  drawScientificChart,
  hitTestGraph,
  nodeRankColor,
} from "./charts.js";
import {
  FluidSimController,
  drawFluidField,
  drawPlanarCotTree,
  drawPersistenceDiagram,
  drawStateThumbnail,
  drawIntegratedSimTimeline,
} from "./fluid.js";
import { I18N, applyTranslations } from "./i18n.js";

const reducedMotion =
  typeof window !== "undefined" &&
  window.matchMedia &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = {
  lang: "en",
  activeTab: "panel-sim",
  summaryData: null,
  trajMap: null,
  customCases: new Map(),
  unpackedCache: new Map(),
  recurrenceCache: new Map(),
  presetAtlasCache: null,
  presetAtlasPolicy: "",

  // Tab 1: Integrated Live Fluid Simulation + Persistence Diagram + Rewindable COT Graph
  sim: null,
  simRunning: !reducedMotion,
  simRe: 8500,
  simTau: Math.pow(10, -3.8),
  simGrid: 65,
  simField: "vorticity",
  simStreamlines: true,
  simParticles: true,
  simCritical: true,
  fluidBoxGeom: null,
  simSelectedNode: -1,
  simSelectedEdge: null, // { source, target } in current liveGraph coordinates
  simGraphHits: null,
  simScrubIndex: null,
  simTimelineGeom: null,
  cachedSimLayout: null,
  cachedSimTopoSig: "",
  lastA11ySig: "",

  // Tab 2: 25-Re Graph Diff & Regime Atlas
  keyA: "14000",
  keyB: "15400",
  graphView: "side",
  errorPolicy: "skip",
  playing: false,
  playCarry: 0.0,
  speed: 1.0,
  cursorIndex: 0,
  selectedNodeA: 0,
  selectedNodeB: 0,
  selectedDnsEdge: null, // { side: "A" | "B" | "union", source, target, edge }
  hitTargetsA: null,
  hitTargetsB: null,
  hitTargetsUnion: null,
  scrubGeom: null,
  heatmapGeom: null,

  // Tab 3: Period & Harmonic Diagnostics
  periodKey: "15300",
  maxLag: 35,
  harmonics: 6,
  trainSplit: 0.5,
  acrossChartGeom: null,

  // Tab 4: Dependence & Custom Data
  teKey: "14000",
  teMode: "corners",
  teHistory: 2,
  teDelay: 15,
  teBlock: 500,
  depRe: 15300,
};

function clearChildren(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
}

function renderMetricBoxes(containerId, items) {
  const el = document.getElementById(containerId);
  if (!el) return;
  clearChildren(el);
  for (const [lbl, val] of items) {
    const box = document.createElement("div");
    box.className = "metric-box";
    const sLbl = document.createElement("span");
    sLbl.className = "metric-label";
    sLbl.textContent = lbl;
    const sVal = document.createElement("span");
    sVal.className = "metric-val";
    sVal.textContent = val;
    box.append(sLbl, sVal);
    el.appendChild(box);
  }
}

function getCaseObj(key) {
  if (state.customCases.has(key)) return state.customCases.get(key);
  return state.trajMap ? state.trajMap[key] : null;
}

function getUnpacked(key) {
  if (!state.unpackedCache.has(key)) {
    const raw = getCaseObj(key);
    if (!raw) return null;
    state.unpackedCache.set(key, unpackTrajectory(raw));
  }
  return state.unpackedCache.get(key);
}

function getCachedRecurrence(key, unpacked, minP, maxP) {
  const cKey = `${key}:${minP.toFixed(3)}:${maxP.toFixed(3)}:${unpacked.n}`;
  if (!state.recurrenceCache.has(cKey)) {
    state.recurrenceCache.set(
      cKey,
      symbolicRecurrenceCurve(unpacked.states, unpacked.nodes.length, unpacked.dt, minP, maxP, 1)
    );
  }
  return state.recurrenceCache.get(cKey);
}

function ensurePresetAtlas() {
  if (!state.summaryData || !state.trajMap) return null;
  if (state.presetAtlasCache && state.presetAtlasPolicy === state.errorPolicy) {
    return state.presetAtlasCache;
  }
  const reList = state.summaryData.reynolds_list;
  const graphs = reList.map((r) => buildTransitionGraph(getUnpacked(String(r)), state.errorPolicy));
  const n = reList.length;
  const matrix = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = transitionJsDivergence(graphs[i], graphs[j]) ?? 0;
      matrix[i][j] = d;
      matrix[j][i] = d;
    }
  }
  const h1Arr = graphs.map((g) => (g.conditionalEntropy !== null ? g.conditionalEntropy : 0));
  const memArr = graphs.map((g) =>
    g.markovMemory?.gain !== null && g.markovMemory?.gain !== undefined ? g.markovMemory.gain : 0
  );
  state.presetAtlasCache = { reList, graphs, matrix, h1Arr, memArr };
  state.presetAtlasPolicy = state.errorPolicy;
  return state.presetAtlasCache;
}

function populateSeriesDropdowns() {
  if (!state.summaryData) return;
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
    clearChildren(sel);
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

// ---------------------------------------------------------------------------
// TAB 1: Integrated 2D Fluid Simulation + Persistence Diagram + Rewindable Graph
// ---------------------------------------------------------------------------

function getInspectedSimNodeGlobalId(liveGraph, frameItem) {
  if (
    state.simSelectedNode >= 0 &&
    state.simSelectedNode < liveGraph.nodes.length
  ) {
    return liveGraph.nodes[state.simSelectedNode].globalId ?? state.simSelectedNode;
  }
  return frameItem ? frameItem.nodeId : state.sim.currentLiveNode;
}

function renderSimA11yStrip(liveGraph) {
  const sig = `${liveGraph.nodes.length}:${liveGraph.edges.length}:${state.simSelectedNode}:${state.simSelectedEdge ? `${state.simSelectedEdge.source}->${state.simSelectedEdge.target}` : "none"}`;
  if (sig === state.lastA11ySig) return;
  state.lastA11ySig = sig;
  const strip = document.getElementById("sim-a11y-selector");
  clearChildren(strip);
  for (const nd of liveGraph.nodes.slice(0, 10)) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `pill-btn${state.simSelectedNode === nd.id && !state.simSelectedEdge ? " active" : ""}`;
    btn.textContent = `S${nd.globalId ?? nd.id} (${nd.samples})`;
    btn.addEventListener("click", () => {
      state.simSelectedEdge = null;
      state.simSelectedNode = state.simSelectedNode === nd.id ? -1 : nd.id;
      renderTabSim();
    });
    strip.appendChild(btn);
  }
  for (const e of liveGraph.edges.slice(0, 6)) {
    const su = liveGraph.nodes[e.source]?.globalId ?? e.source;
    const sv = liveGraph.nodes[e.target]?.globalId ?? e.target;
    const isAct =
      state.simSelectedEdge &&
      state.simSelectedEdge.source === e.source &&
      state.simSelectedEdge.target === e.target;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `pill-btn${isAct ? " active" : ""}`;
    btn.textContent = `S${su}→S${sv} (${e.weight})`;
    btn.addEventListener("click", () => {
      if (isAct) state.simSelectedEdge = null;
      else state.simSelectedEdge = { source: e.source, target: e.target };
      renderTabSim();
    });
    strip.appendChild(btn);
  }
}

function renderTabSim(perfNow = performance.now()) {
  if (state.activeTab !== "panel-sim") return;
  const sim = state.sim;
  if (!sim || !sim.history.length) return;

  const hist = sim.history;
  const isReplay = state.simScrubIndex !== null && state.simScrubIndex < hist.length - 1;
  const viewIdx = isReplay
    ? Math.max(0, Math.min(hist.length - 1, state.simScrubIndex))
    : hist.length - 1;
  const frameItem = hist[viewIdx];
  const globalActId = frameItem.nodeId;
  const globalPrevId = frameItem.prevNodeId;
  const actColor = nodeRankColor(globalActId);

  let overridePsi = null;
  let overrideOmega = null;
  let fieldCaption = "";
  if (isReplay) {
    const fieldMatch = sim.findFieldForFrame(viewIdx);
    overridePsi = fieldMatch.psi;
    overrideOmega = fieldMatch.omega;
    if (fieldMatch.isRepresentative) {
      fieldCaption =
        state.lang === "ja"
          ? `履歴 t=${frameItem.time.toFixed(2)} (状態 S${globalActId} 代表スナップショット表示)`
          : `Replay t=${frameItem.time.toFixed(2)} (showing representative field of S${globalActId})`;
    }
  }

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
      fieldCaption,
      lang: state.lang,
    }
  );

  drawPlanarCotTree(document.getElementById("canvas-cot-tree"), frameItem.topo, state.lang);
  drawPersistenceDiagram(
    document.getElementById("canvas-persistence"),
    frameItem.topo,
    state.simTau,
    state.lang
  );

  const pill = document.getElementById("sim-active-state-pill");
  const shortCot =
    frameItem.cot.length > 26 ? `${frameItem.cot.slice(0, 25)}…` : frameItem.cot;
  pill.textContent = `S${globalActId}: ${shortCot}`;
  pill.style.background = actColor;
  pill.style.borderColor = actColor;

  document.getElementById("meta-sim-corners").textContent =
    `c0..c2: (${frameItem.corners.join(", ")})`;
  document.getElementById("meta-sim-pers").textContent =
    `P_tot = ${(frameItem.totalPersistence || 0).toExponential(2)}`;

  const ff = sim.fastForwardProgress;
  document.getElementById("sim-status-badge").textContent = ff
    ? `Fast-forward ${ff.done}/${ff.total}…`
    : `t = ${frameItem.time.toFixed(2)} · frame ${viewIdx + 1}/${hist.length}`;
  document.getElementById("meta-sim-fps").textContent =
    `${sim.n}×${sim.n} · Re_h=${sim.cellRe.toFixed(0)} · CFL=${sim.cfl.toFixed(2)}`;
  document.getElementById("meta-sim-scrub").textContent = isReplay
    ? state.lang === "ja"
      ? `履歴巻戻し t = ${frameItem.time.toFixed(2)}`
      : `REPLAY t = ${frameItem.time.toFixed(2)}`
    : "LIVE";

  renderMetricBoxes("sim-live-metrics", [
    ["Active State", `S${globalActId}`],
    ["ψ_min (Core)", frameItem.topo.primary.psi.toFixed(4)],
    ["Corner Eddies", `${frameItem.topo.ellipticCenters.length}`],
    ["Saddles (b++)", `${frameItem.topo.saddlePoints.length}`],
    ["Energy E(t)", frameItem.energy.toFixed(5)],
    ["Enstrophy Z(t)", frameItem.enstrophy.toFixed(2)],
  ]);

  // Cumulative transition graph rewound to viewIdx!
  const liveGraph = sim.getLiveGraphObject(viewIdx);
  const localByGlobal = new Map(liveGraph.nodes.map((nd) => [nd.globalId ?? nd.id, nd.id]));
  const localAct = localByGlobal.get(globalActId) ?? -1;
  const localPrev = localByGlobal.get(globalPrevId) ?? -1;

  const topoSig = `${liveGraph.nodes.length}:${liveGraph.edges.length}`;
  if (!state.cachedSimLayout || state.cachedSimTopoSig !== topoSig) {
    state.cachedSimLayout = computeGraphLayout(liveGraph);
    state.cachedSimTopoSig = topoSig;
  }

  if (
    state.simSelectedEdge &&
    !liveGraph.edges.some(
      (e) =>
        e.source === state.simSelectedEdge.source && e.target === state.simSelectedEdge.target
    )
  ) {
    state.simSelectedEdge = null;
  }

  const pulseElapsed = perfNow - sim.lastTransitionPerfMs;
  const pulseProgress =
    !isReplay && pulseElapsed >= 0 && pulseElapsed <= 700
      ? pulseElapsed / 700.0
      : isReplay && frameItem.transitioned
        ? 0.55
        : -1;

  const inspectedLocalId =
    state.simSelectedNode >= 0 && state.simSelectedNode < liveGraph.nodes.length
      ? state.simSelectedNode
      : Math.max(0, localAct);

  state.simGraphHits = drawTransitionGraph(
    document.getElementById("canvas-sim-live-graph"),
    liveGraph,
    state.cachedSimLayout,
    {
      activeNode: localAct,
      prevNode: localPrev,
      selectedNode: state.simSelectedEdge ? -1 : inspectedLocalId,
      selectedEdge: state.simSelectedEdge,
      pulseProgress,
      colorByNodeId: true,
      height: 300,
    }
  );
  renderSimA11yStrip(liveGraph);

  document.getElementById("meta-sim-unique").textContent =
    `|V| = ${liveGraph.nodes.length} · |E| = ${liveGraph.edges.length}`;

  const dict = I18N[state.lang];
  renderMetricBoxes("sim-graph-metrics", [
    [dict.mStates, `${liveGraph.nodes.length}`],
    [dict.mEdges, `${liveGraph.edges.length}`],
    [dict.mTrans, `${liveGraph.totalTransitions}`],
    [dict.mOccH, liveGraph.occupancyEntropy.toFixed(2)],
    [
      dict.mCondH,
      liveGraph.conditionalEntropy !== null ? liveGraph.conditionalEntropy.toFixed(2) : "–",
    ],
    [
      dict.mMemGain,
      liveGraph.markovMemory?.gain !== null ? liveGraph.markovMemory.gain.toFixed(2) : "–",
    ],
  ]);

  // Dual Node / Directed-Edge Inspector
  const inspectorEl = document.getElementById("sim-node-inspector");
  const afterWrap = document.getElementById("wrap-state-thumb-after");
  const respWrap = document.getElementById("wrap-sim-edge-resp");
  const restoreBtn = document.getElementById("btn-restore-node");
  let highlightTimelineIndices = [];

  if (state.simSelectedEdge) {
    const edgeObj = liveGraph.edges.find(
      (e) =>
        e.source === state.simSelectedEdge.source && e.target === state.simSelectedEdge.target
    );
    const srcNode = liveGraph.nodes[state.simSelectedEdge.source];
    const dstNode = liveGraph.nodes[state.simSelectedEdge.target];
    if (edgeObj && srcNode && dstNode) {
      afterWrap.classList.remove("hidden-block");
      restoreBtn.classList.add("hidden-block");
      drawStateThumbnail(
        document.getElementById("canvas-state-thumb"),
        srcNode,
        sim.n,
        `Before S${srcNode.globalId ?? srcNode.id}`
      );
      drawStateThumbnail(
        document.getElementById("canvas-state-thumb-after"),
        dstNode,
        sim.n,
        `After S${dstNode.globalId ?? dstNode.id}`
      );

      const srcOut = liveGraph.edges
        .filter((e) => e.source === edgeObj.source)
        .reduce((acc, e) => acc + e.weight, 0);
      const condProb = srcOut > 0 ? (edgeObj.weight / srcOut).toFixed(3) : "1.000";
      highlightTimelineIndices = edgeObj.occurrences || [];

      clearChildren(inspectorEl);
      const titleDiv = document.createElement("div");
      titleDiv.style.fontWeight = "700";
      titleDiv.textContent = `Transition S${srcNode.globalId ?? srcNode.id} → S${dstNode.globalId ?? dstNode.id}  (count: ${edgeObj.weight}, P = ${condProb})`;
      const subDiv = document.createElement("div");
      subDiv.className = "cot-string";
      subDiv.textContent = `${srcNode.state}  →  ${dstNode.state}`;
      const occStrip = document.createElement("div");
      occStrip.className = "pill-strip";
      for (const occIdx of highlightTimelineIndices.slice(-8)) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "pill-btn";
        b.textContent = `t=${hist[occIdx].time.toFixed(2)}`;
        b.addEventListener("click", () => {
          state.simRunning = false;
          state.simScrubIndex = occIdx;
          syncSimToggleBtn();
          renderTabSim();
        });
        occStrip.appendChild(b);
      }
      inspectorEl.append(titleDiv, subDiv, occStrip);

      const resp = computeEdgeEventResponse(hist.slice(0, viewIdx + 1), highlightTimelineIndices, 20);
      if (resp) {
        respWrap.classList.remove("hidden-block");
        drawScientificChart(
          document.getElementById("canvas-sim-edge-resp"),
          [
            {
              x: resp.tauAxis,
              y: resp.dEnergy.med,
              yLow: resp.dEnergy.q25,
              yHigh: resp.dEnergy.q75,
              color: "#007c83",
              bandColor: "rgba(0, 124, 131, 0.16)",
              width: 1.8,
            },
          ],
          {
            height: 135,
            xLabel: state.lang === "ja" ? "遷移からの経過時間 τ" : "Elapsed time τ from transition",
            yLabel: "ΔE(τ)",
            vLines: [{ x: 0, color: "#dc2626" }],
          }
        );
      } else {
        respWrap.classList.add("hidden-block");
      }
    }
  } else {
    afterWrap.classList.add("hidden-block");
    respWrap.classList.add("hidden-block");
    restoreBtn.classList.remove("hidden-block");
    const inspectedNode = liveGraph.nodes[inspectedLocalId];
    if (inspectedNode) {
      drawStateThumbnail(document.getElementById("canvas-state-thumb"), inspectedNode, sim.n);
      const totalFrames = Math.max(
        1,
        liveGraph.nodes.reduce((acc, nd) => acc + nd.samples, 0)
      );
      const sharePct = ((100 * inspectedNode.samples) / totalFrames).toFixed(1);
      const outEdges = liveGraph.edges
        .filter((e) => e.source === inspectedLocalId)
        .slice(0, 4)
        .map((e) => `S${liveGraph.nodes[e.target]?.globalId ?? e.target} (${e.weight})`)
        .join(", ");
      const gid = inspectedNode.globalId ?? inspectedLocalId;
      const nColor = nodeRankColor(gid);

      clearChildren(inspectorEl);
      const topLine = document.createElement("div");
      topLine.style.marginBottom = "0.25rem";
      const badge = document.createElement("span");
      badge.className = "mono-badge";
      badge.style.background = nColor;
      badge.style.color = "#fff";
      badge.style.borderColor = nColor;
      badge.style.fontWeight = "700";
      badge.textContent = `Node S${gid}`;
      const note = document.createElement("span");
      note.style.fontSize = "0.78rem";
      note.style.color = "#64748b";
      note.textContent =
        state.simSelectedNode >= 0
          ? state.lang === "ja"
            ? " [固定選択中・再クリックで自動追従]"
            : " [pinned · click again to auto-follow]"
          : state.lang === "ja"
            ? " [現在状態に自動追従]"
            : " [following active state]";
      topLine.append(badge, note);

      const midLine = document.createElement("div");
      midLine.textContent = `Corners (TL,BL,BR): (${inspectedNode.corners.join(", ")}) · ${inspectedNode.samples} frames (${sharePct}%, ${inspectedNode.runs} visits)`;
      const outLine = document.createElement("div");
      outLine.style.fontSize = "0.8rem";
      outLine.style.color = "#475569";
      outLine.textContent = `Outbound: ${outEdges || "–"}`;
      const cotLine = document.createElement("div");
      cotLine.className = "cot-string";
      cotLine.style.marginTop = "0.2rem";
      cotLine.textContent = inspectedNode.state;
      inspectorEl.append(topLine, midLine, outLine, cotLine);
    }
  }

  state.simTimelineGeom = drawIntegratedSimTimeline(
    document.getElementById("canvas-sim-timeline"),
    hist,
    viewIdx,
    state.lang,
    highlightTimelineIndices
  );
}

// ---------------------------------------------------------------------------
// TAB 2: 25-Re Graph Diff, Edge Event Inspector & Topological Regime Atlas
// ---------------------------------------------------------------------------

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
  const dict = I18N[state.lang];
  renderMetricBoxes(containerId, [
    [dict.mStates, `${graph.nodes.length}`],
    [dict.mEdges, `${graph.edges.length}`],
    [dict.mTrans, `${graph.totalTransitions}`],
    [dict.mSkips, `${graph.totalSkipTransitions}`],
    [dict.mOccH, graph.occupancyEntropy.toFixed(3)],
    [
      dict.mCondH,
      graph.conditionalEntropy !== null ? graph.conditionalEntropy.toFixed(3) : "–",
    ],
    [
      dict.mMemGain,
      graph.markovMemory?.gain !== null ? graph.markovMemory.gain.toFixed(3) : "–",
    ],
  ]);
}

function renderSafeInspector(elId, unpacked, graph, selectedId, activeId, timeVal) {
  const el = document.getElementById(elId);
  clearChildren(el);
  const showId = selectedId >= 0 && selectedId < graph.nodes.length ? selectedId : activeId;
  if (showId < 0 || showId >= graph.nodes.length) {
    const strong = document.createElement("strong");
    strong.textContent = `t = ${timeVal.toFixed(2)} — `;
    const span = document.createElement("span");
    span.className = "cot-string";
    span.textContent = `status: unresolved COT frame (${state.errorPolicy})`;
    el.append(strong, span);
    return;
  }
  const nd = graph.nodes[showId];
  const totalValid = Math.max(1, unpacked.n - graph.invalidFrames);
  const share = ((100 * nd.samples) / totalValid).toFixed(1);
  const cornerText = unpacked.hasCorners ? `(${nd.corners.join(", ")})` : "n/a";

  const line1 = document.createElement("div");
  const stStrong = document.createElement("strong");
  stStrong.textContent = `State S${nd.id}`;
  line1.append(
    stStrong,
    `  |  corners (TL,BL,BR): ${cornerText}  |  occupancy: ${nd.samples} frames (${share}%, ${nd.exposure.toFixed(2)} time units, ${nd.runs} runs)`
  );
  const line2 = document.createElement("div");
  line2.className = "cot-string";
  line2.textContent = `COT: ${nd.state}`;
  el.append(line1, line2);
}

function syncSelectedStateRowHighlight() {
  const tbody = document.querySelector("#table-states-a tbody");
  if (!tbody) return;
  tbody.querySelectorAll("tr").forEach((tr) => {
    const id = parseInt(tr.getAttribute("data-node-id"), 10);
    tr.classList.toggle("selected-row", id === state.selectedNodeA);
  });
}

function renderStateTable(unpacked, graph) {
  const tbody = document.querySelector("#table-states-a tbody");
  clearChildren(tbody);
  const totalValid = Math.max(1, unpacked.n - graph.invalidFrames);

  for (const nd of graph.nodes) {
    const tr = document.createElement("tr");
    tr.setAttribute("data-node-id", String(nd.id));
    tr.setAttribute("tabindex", "0");
    if (nd.id === state.selectedNodeA) tr.classList.add("selected-row");

    const pct = ((100 * nd.samples) / totalValid).toFixed(2);
    const cells = [
      { text: `S${nd.id}`, left: true, code: true },
      { text: unpacked.hasCorners ? `(${nd.corners.join(",")})` : "–", left: true, code: true },
      { text: `${nd.samples}` },
      { text: `${pct}%` },
      { text: `${nd.runs}` },
      { text: nd.exposure.toFixed(2) },
      { text: nd.state, left: true, code: true },
    ];
    for (const c of cells) {
      const td = document.createElement("td");
      if (c.left) td.classList.add("left");
      if (c.code) {
        const codeEl = document.createElement("code");
        codeEl.textContent = c.text;
        td.appendChild(codeEl);
      } else {
        td.textContent = c.text;
      }
      tr.appendChild(td);
    }
    const selectRow = () => {
      state.selectedNodeA = nd.id;
      state.selectedDnsEdge = null;
      syncSelectedStateRowHighlight();
      renderTab1(false);
    };
    tr.addEventListener("click", selectRow);
    tr.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        selectRow();
      }
    });
    tbody.appendChild(tr);
  }
}

let cachedGraphA = null;
let cachedLayoutA = null;
let cachedGraphAKey = "";
let cachedGraphB = null;
let cachedLayoutB = null;
let cachedGraphBKey = "";
let cachedUnionDiff = null;
let cachedUnionLayout = null;
let cachedUnionKey = "";

function renderDnsEdgeInspectorCard(unpA, unpB) {
  const card = document.getElementById("card-dns-edge-inspector");
  const sel = state.selectedDnsEdge;
  if (!sel) {
    card.classList.add("hidden-block");
    return;
  }
  card.classList.remove("hidden-block");
  const detailsEl = document.getElementById("dns-edge-details");
  clearChildren(detailsEl);

  const isB = sel.side === "B";
  const unp = isB ? unpB : unpA;
  const graph = sel.side === "union" ? cachedUnionDiff : isB ? cachedGraphB : cachedGraphA;
  const srcNode = graph.nodes[sel.source];
  const dstNode = graph.nodes[sel.target];
  const occ =
    sel.side === "union"
      ? sel.edge.occurrencesA?.length
        ? sel.edge.occurrencesA
        : sel.edge.occurrencesB || []
      : sel.edge.occurrences || [];
  const occIsB = sel.side === "union" && !sel.edge.occurrencesA?.length;
  const targetUnp = occIsB ? unpB : unp;

  const headerLine = document.createElement("div");
  headerLine.style.fontWeight = "700";
  const tag = sel.side === "union" ? `Union (${sel.edge.membership})` : `Series ${sel.side}`;
  headerLine.textContent = `[${tag}]  ${srcNode?.state || sel.source}  →  ${dstNode?.state || sel.target}   (transitions: ${sel.edge.weight})`;

  const occStrip = document.createElement("div");
  occStrip.className = "pill-strip";
  for (const idx of occ.slice(0, 14)) {
    const tOcc = targetUnp.t0 + idx * targetUnp.dt;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "pill-btn";
    btn.textContent = `t=${tOcc.toFixed(2)}`;
    btn.addEventListener("click", () => {
      const frac = idx / Math.max(1, targetUnp.n - 1);
      state.cursorIndex = Math.round(frac * (unpA.n - 1));
      renderTab1(false);
    });
    occStrip.appendChild(btn);
  }
  detailsEl.append(headerLine, occStrip);

  const resp = computeEdgeEventResponse(targetUnp, occ, 30);
  if (resp) {
    drawScientificChart(
      document.getElementById("canvas-dns-edge-energy"),
      [
        {
          x: resp.tauAxis,
          y: resp.dEnergy.med,
          yLow: resp.dEnergy.q25,
          yHigh: resp.dEnergy.q75,
          color: "#007c83",
          bandColor: "rgba(0, 124, 131, 0.15)",
          width: 1.8,
        },
      ],
      {
        height: 175,
        xLabel: "Elapsed time τ around transition",
        yLabel: `ΔE(τ) (n=${resp.usedEvents})`,
        vLines: [{ x: 0, color: "#dc2626" }],
      }
    );
    drawScientificChart(
      document.getElementById("canvas-dns-edge-enstrophy"),
      [
        {
          x: resp.tauAxis,
          y: resp.dEnstrophy.med,
          yLow: resp.dEnstrophy.q25,
          yHigh: resp.dEnstrophy.q75,
          color: "#c47a1c",
          bandColor: "rgba(196, 122, 28, 0.15)",
          width: 1.8,
        },
      ],
      {
        height: 175,
        xLabel: "Elapsed time τ around transition",
        yLabel: `ΔZ(τ) (n=${resp.usedEvents})`,
        vLines: [{ x: 0, color: "#dc2626" }],
      }
    );
  } else {
    const msg = targetUnp.hasObservables
      ? "Insufficient interior window around transition"
      : "No physical energy/enstrophy column in this series";
    drawScientificChart(document.getElementById("canvas-dns-edge-energy"), [], {
      height: 175,
      emptyMessage: msg,
    });
    drawScientificChart(document.getElementById("canvas-dns-edge-enstrophy"), [], {
      height: 175,
      emptyMessage: msg,
    });
  }
}

function renderRegimeAtlasPanels(unpA, graphA) {
  const atlas = ensurePresetAtlas();
  if (atlas) {
    const reA = /^\d+$/.test(state.keyA) ? parseInt(state.keyA, 10) : null;
    const reB = /^\d+$/.test(state.keyB) ? parseInt(state.keyB, 10) : null;
    state.heatmapGeom = drawJsDivergenceHeatmap(
      document.getElementById("canvas-js-heatmap"),
      atlas.matrix,
      atlas.reList,
      { activeReA: reA, activeReB: reB, height: 295, lang: state.lang }
    );
    drawScientificChart(
      document.getElementById("canvas-markov-memory"),
      [
        {
          x: atlas.reList,
          y: atlas.h1Arr,
          color: "#176a97",
          width: 1.9,
          points: true,
          pointRadius: 2.8,
        },
        {
          x: atlas.reList,
          y: atlas.memArr,
          color: "#c2410c",
          width: 1.9,
          points: true,
          pointRadius: 2.8,
        },
      ],
      {
        height: 185,
        xLabel: "Reynolds number Re",
        yLabel: "Jump bits",
        xDomain: [13950, 16050],
        highlightX: reA,
      }
    );
  }

  const surv = computeDwellSurvival(graphA, 4);
  if (surv.length > 0) {
    const palette = ["#007c83", "#176a97", "#c47a1c", "#6b4c9a"];
    document.getElementById("meta-dwell-cv").textContent = surv
      .slice(0, 2)
      .map((s) => `S${s.nodeId} CV=${s.cv.toFixed(2)}`)
      .join(" · ");
    drawScientificChart(
      document.getElementById("canvas-dwell-survival"),
      surv.map((s, idx) => ({
        x: s.x,
        y: s.y,
        color: palette[idx % palette.length],
        width: 1.7,
      })),
      {
        height: 165,
        xLabel: state.lang === "ja" ? "滞在時間 τ (時間単位)" : "Dwell duration τ (flow time units)",
        yLabel: "P(dwell ≥ τ)",
        yDomain: [0, 1.05],
      }
    );
  } else {
    document.getElementById("meta-dwell-cv").textContent = "steady / single run";
    drawScientificChart(document.getElementById("canvas-dwell-survival"), [], {
      height: 165,
      emptyMessage: "Fewer than 3 visits per state (steady or single-run trajectory)",
    });
  }
}

function renderTab1(rebuildGraphs = true) {
  if (state.activeTab !== "panel-graph") return;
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
  } else {
    syncSelectedStateRowHighlight();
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

  const uKey = `${gKeyA}||${gKeyB}`;
  if (rebuildGraphs || cachedUnionKey !== uKey) {
    cachedUnionDiff = buildUnionGraphDiff(cachedGraphA, cachedGraphB);
    cachedUnionLayout = computeGraphLayout(cachedUnionDiff);
    cachedUnionKey = uKey;
  }

  const sideWrap = document.getElementById("side-by-side-graphs");
  const unionCard = document.getElementById("union-diff-card");
  if (state.graphView === "union") {
    sideWrap.classList.add("hidden-block");
    unionCard.classList.remove("hidden-block");
  } else {
    sideWrap.classList.remove("hidden-block");
    unionCard.classList.add("hidden-block");
  }

  const idxA = Math.min(unpA.n - 1, Math.max(0, state.cursorIndex));
  const frac = idxA / Math.max(1, unpA.n - 1);
  const idxB = Math.min(unpB.n - 1, Math.round(frac * (unpB.n - 1)));
  const tNowA = unpA.t0 + idxA * unpA.dt;
  const tNowB = unpB.t0 + idxB * unpB.dt;

  document.getElementById("time-readout").textContent =
    `t_A = ${tNowA.toFixed(2)} (${idxA + 1}/${unpA.n})`;
  const slider = document.getElementById("slider-time");
  slider.max = String(Math.max(1, unpA.n - 1));
  slider.value = String(idxA);

  const actA = unpA.states[idxA];
  const prevA = actA >= 0 ? prevValidState(unpA.states, idxA, state.errorPolicy) : -1;
  const actB = unpB.states[idxB];
  const prevB = actB >= 0 ? prevValidState(unpB.states, idxB, state.errorPolicy) : -1;

  if (state.graphView === "side") {
    state.hitTargetsA = drawTransitionGraph(
      document.getElementById("canvas-graph-a"),
      cachedGraphA,
      cachedLayoutA,
      {
        activeNode: actA,
        prevNode: prevA,
        selectedNode: state.selectedNodeA,
        selectedEdge: state.selectedDnsEdge?.side === "A" ? state.selectedDnsEdge : null,
        height: 320,
      }
    );
    state.hitTargetsB = drawTransitionGraph(
      document.getElementById("canvas-graph-b"),
      cachedGraphB,
      cachedLayoutB,
      {
        activeNode: actB,
        prevNode: prevB,
        selectedNode: state.selectedNodeB,
        selectedEdge: state.selectedDnsEdge?.side === "B" ? state.selectedDnsEdge : null,
        height: 320,
      }
    );
    renderSafeInspector("inspector-a", unpA, cachedGraphA, state.selectedNodeA, actA, tNowA);
    renderSafeInspector("inspector-b", unpB, cachedGraphB, state.selectedNodeB, actB, tNowB);
  } else {
    state.hitTargetsUnion = drawUnionDiffGraph(
      document.getElementById("canvas-union-graph"),
      cachedUnionDiff,
      cachedUnionLayout,
      {
        selectedEdge: state.selectedDnsEdge?.side === "union" ? state.selectedDnsEdge : null,
        height: 335,
      }
    );
    const jsdStr =
      cachedUnionDiff.jsDivergence !== null ? cachedUnionDiff.jsDivergence.toFixed(4) : "–";
    document.getElementById("meta-union-jsd").textContent = `JSD(A ∥ B) = ${jsdStr} bits`;
    renderMetricBoxes("union-metrics", [
      ["Union States |V_A ∪ V_B|", `${cachedUnionDiff.nodes.length}`],
      ["Shared States", `${cachedUnionDiff.sharedNodes}`],
      ["A-Only / B-Only States", `${cachedUnionDiff.onlyANodes} / ${cachedUnionDiff.onlyBNodes}`],
      ["Shared Edges", `${cachedUnionDiff.sharedEdges}`],
      ["A-Only / B-Only Edges", `${cachedUnionDiff.onlyAEdges} / ${cachedUnionDiff.onlyBEdges}`],
      ["JS Divergence (bits)", jsdStr],
    ]);
    const uInsp = document.getElementById("union-inspector");
    uInsp.textContent =
      state.lang === "ja"
        ? `${unpA.label} と ${unpB.label} の正準 COT ラベル統合グラフ。有向辺をクリックすると遷移前後のエネルギー・エンストロフィー応答を表示します。`
        : `Canonical COT state-label union comparing ${unpA.label} vs. ${unpB.label}. Click any directed edge to inspect occurrence times and ΔE(τ), ΔZ(τ) responses.`;
  }

  renderDnsEdgeInspectorCard(unpA, unpB);

  drawCavitySchematic(
    document.getElementById("canvas-cavity-a"),
    {
      time: tNowA,
      nodeId: actA,
      corners: actA >= 0 && unpA.hasCorners ? cachedGraphA.nodes[actA].corners : [-1, -1, -1],
    },
    state.lang
  );
  drawCavitySchematic(
    document.getElementById("canvas-cavity-b"),
    {
      time: tNowB,
      nodeId: actB,
      corners: actB >= 0 && unpB.hasCorners ? cachedGraphB.nodes[actB].corners : [-1, -1, -1],
    },
    state.lang
  );

  state.scrubGeom = drawTimeSeriesScrubber(
    document.getElementById("canvas-scrubber"),
    unpA,
    unpB,
    frac
  );

  if (rebuildGraphs) {
    renderRegimeAtlasPanels(unpA, cachedGraphA);
  }
}

// ---------------------------------------------------------------------------
// TAB 3: Symbolic Recurrence & Strictly Held-Out Harmonic Diagnostics
// ---------------------------------------------------------------------------

function renderTab2() {
  if (state.activeTab !== "panel-period" || !state.summaryData) return;
  const cases = state.summaryData.cases;
  const reArr = cases.map((c) => c.reynolds);
  const sH3 = cases.map((c) => c.harmonic.test_skill_H3);
  const sH6 = cases.map((c) => c.harmonic.carrier_test_skill_H6);
  const sH12 = cases.map((c) => c.harmonic.test_skill_H12);
  const rPhi = cases.map((c) => c.harmonic.recurrence_near_carrier);

  const currentUnp = getUnpacked(state.periodKey);
  const activeReNum = /^\d+$/.test(state.periodKey) ? parseInt(state.periodKey, 10) : null;

  // Dynamic lower bound so negative recurrence (e.g. Re=15950 R_phi = -0.042) is never clipped (fixes Codex F26)
  const minAcrossY = Math.min(-0.06, ...rPhi, ...sH3, ...sH6, ...sH12) - 0.02;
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
      yDomain: [minAcrossY, 1.05],
      highlightX: activeReNum,
    }
  );

  if (!currentUnp) return;
  document.getElementById("meta-period-series").textContent = currentUnp.label;

  const maxSpan = Math.max(2.0, (currentUnp.n * currentUnp.dt) / 4.0);
  const maxP = Math.min(state.maxLag, maxSpan);
  const minP = Math.min(2.0, maxP * 0.35);

  // Full integer-lag recurrence curve (lagStride = 1, memoized; fixes Codex F13 & Claude F13)
  const rec = getCachedRecurrence(state.periodKey, currentUnp, minP, maxP);
  const minCov =
    rec.coverage.length > 0 ? Math.min(...rec.coverage) : 0;
  document.getElementById("meta-rec-coverage").textContent =
    rec.coverage.length > 0
      ? `pair coverage ≥ ${(100 * minCov).toFixed(1)}%`
      : "single-state / short series";

  // Strictly training-only carrier estimation (reuses precomputed 50% carrier only when trainSplit === 0.5 and H === 6; fixes Codex F12)
  const presetCase = activeReNum ? cases.find((c) => c.reynolds === activeReNum) : null;
  let carrierT = NaN;
  if (presetCase && Math.abs(state.trainSplit - 0.5) < 1e-6 && state.harmonics <= 12) {
    carrierT = presetCase.harmonic.carrier_period;
  } else {
    const est = estimateTrainingCarrier(
      currentUnp.states,
      currentUnp.nodes.length,
      currentUnp.dt,
      {
        trainFraction: state.trainSplit,
        minPeriod: minP,
        maxPeriod: Math.min(24.0, maxP),
        harmonics: state.harmonics,
      }
    );
    carrierT = est.carrierPeriod;
  }

  if (currentUnp.nodes.length < 2 || !rec.periods.length) {
    drawScientificChart(document.getElementById("canvas-recurrence"), [], {
      height: 225,
      emptyMessage:
        currentUnp.nodes.length < 2
          ? "Steady trajectory (1 topological state): recurrence undefined"
          : "Series shorter than 4 candidate cycles",
    });
  } else {
    drawScientificChart(
      document.getElementById("canvas-recurrence"),
      [{ x: rec.periods, y: rec.scores, color: "#007c83", width: 1.6 }],
      {
        height: 225,
        xLabel:
          state.lang === "ja"
            ? "ラグ / 周期候補 (無次元時間)"
            : "Lag / candidate period (flow time units)",
        yLabel: "R_ℓ",
        xDomain: [minP, maxP],
        vLines: Number.isFinite(carrierT) ? [{ x: carrierT, color: "#c2410c" }] : [],
        markers: rec.peaks
          .slice(0, 3)
          .map((p) => ({ x: p.period, y: p.score, color: "#0f172a", r: 3.8 })),
      }
    );
  }

  const obsDt = currentUnp.dt * currentUnp.obsStride;
  const numDiag = currentUnp.hasObservables
    ? numericAcfAndPsd(currentUnp.energy, obsDt, minP, maxP)
    : { available: false, acfPeaks: [] };

  if (!currentUnp.hasObservables || !numDiag.available) {
    drawScientificChart(document.getElementById("canvas-acf"), [], {
      height: 225,
      emptyMessage:
        state.lang === "ja"
          ? "このファイルには物理エネルギー列が含まれていません（人工信号は補完しません）"
          : "No physical energy column in this file (no synthetic signal substituted)",
    });
  } else {
    drawScientificChart(
      document.getElementById("canvas-acf"),
      [{ x: numDiag.acfPeriods, y: numDiag.acfScores, color: "#ad4b22", width: 1.6 }],
      {
        height: 225,
        xLabel:
          state.lang === "ja"
            ? "ラグ / 周期候補 (無次元時間)"
            : "Lag / candidate period (flow time units)",
        yLabel: "Energy ACF C_ℓ",
        xDomain: [minP, maxP],
        vLines: Number.isFinite(carrierT) ? [{ x: carrierT, color: "#c2410c" }] : [],
        markers: numDiag.acfPeaks
          .slice(0, 3)
          .map((p) => ({ x: p.period, y: p.score, color: "#0f172a", r: 3.8 })),
      }
    );
  }

  const indSpec = indicatorSpectrum(currentUnp.states, currentUnp.nodes.length, currentUnp.dt);
  const fMaxPlot = activeReNum ? 0.5 : Math.min(2.0, 0.5 / Math.max(0.01, currentUnp.dt));
  const normBand = (freqArr, powArr) => {
    if (!freqArr || !powArr || !freqArr.length) return { x: [], y: [] };
    let mx = 0;
    const xs = [];
    const ys = [];
    for (let i = 1; i < freqArr.length; i++) {
      if (freqArr[i] >= 0.02 && freqArr[i] <= fMaxPlot && powArr[i] > mx) mx = powArr[i];
    }
    if (mx <= 0) return { x: [], y: [] };
    for (let i = 1; i < freqArr.length; i++) {
      if (freqArr[i] >= 0.02 && freqArr[i] <= fMaxPlot) {
        xs.push(freqArr[i]);
        ys.push(powArr[i] / mx);
      }
    }
    return { x: xs, y: ys };
  };
  const cotBand = normBand(indSpec.frequency, indSpec.power);
  const availBand = normBand(indSpec.frequency, indSpec.availabilityPower);
  const specSeries = [];
  if (cotBand.x.length) specSeries.push({ x: cotBand.x, y: cotBand.y, color: "#176a97", width: 1.5 });
  if (currentUnp.hasObservables && numDiag.available) {
    const enBand = normBand(numDiag.psdFreq, numDiag.psdPower);
    if (enBand.x.length) specSeries.push({ x: enBand.x, y: enBand.y, color: "#c47a1c", width: 1.4 });
  }
  if (availBand.x.length) {
    specSeries.push({ x: availBand.x, y: availBand.y, color: "#94a3b8", width: 1.1, dashed: true });
  }

  drawScientificChart(document.getElementById("canvas-spectra"), specSeries, {
    height: 230,
    xLabel: state.lang === "ja" ? "周波数 f (1 / 時間単位)" : "Frequency f (inverse flow time)",
    yLabel: state.lang === "ja" ? "正規化パワー" : "Normalized power",
    xDomain: [0.02, fMaxPlot],
    yDomain: [-0.02, 1.06],
    emptyMessage: specSeries.length ? "" : "Insufficient symbolic variability for spectrum",
  });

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
  const topAcf =
    currentUnp.hasObservables && numDiag.acfPeaks?.[0]
      ? `${numDiag.acfPeaks[0].period.toFixed(2)} (${numDiag.acfPeaks[0].score.toFixed(3)})`
      : "unavailable";

  let recAtCarrier = NaN;
  if (Number.isFinite(carrierT) && rec.periods.length) {
    let bestDiff = Infinity;
    let bestScore = NaN;
    for (let i = 0; i < rec.periods.length; i++) {
      const d = Math.abs(rec.periods[i] - carrierT);
      if (d < bestDiff && Number.isFinite(rec.scores[i])) {
        bestDiff = d;
        bestScore = rec.scores[i];
      }
    }
    if (bestDiff <= 0.55 * currentUnp.dt) recAtCarrier = bestScore;
  }

  renderMetricBoxes("harmonic-live-metrics", [
    [
      state.lang === "ja" ? "学習推定搬送周期 T₀" : "Training Carrier T₀",
      Number.isFinite(carrierT) ? carrierT.toFixed(3) : "unavailable",
    ],
    [
      state.lang === "ja"
        ? `後半 Brier skill (H=${state.harmonics})`
        : `Held-Out Skill (H=${state.harmonics})`,
      liveHarm.status === "ok" && Number.isFinite(liveHarm.testSkill)
        ? liveHarm.testSkill.toFixed(3)
        : `unavailable (${liveHarm.reason || "n/a"})`,
    ],
    [
      state.lang === "ja" ? "搬送周期での R_φ" : "Carrier Recurrence R_φ",
      Number.isFinite(recAtCarrier) ? recAtCarrier.toFixed(3) : "unavailable",
    ],
    [state.lang === "ja" ? "最大再帰ピーク" : "Top Recurrence Peak", topRec],
    [state.lang === "ja" ? "最大 Energy ACF" : "Top Energy ACF Peak", topAcf],
    [
      state.lang === "ja" ? "学習 / 評価フレーム" : "Train / Test Valid",
      `${liveHarm.trainObserved || 0} / ${liveHarm.testObserved || 0}`,
    ],
  ]);
}

// ---------------------------------------------------------------------------
// TAB 4: Predictive Information (Honest Missingness & Block Support)
// ---------------------------------------------------------------------------

function renderTab3() {
  if (state.activeTab !== "panel-dependence") return;
  const unp = getUnpacked(state.teKey);
  if (!unp) return;

  // Sync mode options availability cleanly
  const modeSel = document.getElementById("select-te-mode");
  for (const opt of modeSel.options) {
    if (opt.value === "corners") opt.disabled = !unp.hasCorners;
    else opt.disabled = !unp.hasObservables || unp.enstrophy.length < 16;
  }
  if (state.teMode === "corners" && !unp.hasCorners && unp.hasObservables) {
    state.teMode = "quant4";
    modeSel.value = "quant4";
  } else if (state.teMode !== "corners" && (!unp.hasObservables || unp.enstrophy.length < 16) && unp.hasCorners) {
    state.teMode = "corners";
    modeSel.value = "corners";
  }

  const unavailableCorners = state.teMode === "corners" && !unp.hasCorners;
  const unavailableObs =
    state.teMode !== "corners" && (!unp.hasObservables || unp.enstrophy.length < 16);
  if (unavailableCorners || unavailableObs) {
    drawScientificChart(document.getElementById("canvas-live-te"), [], {
      height: 245,
      emptyMessage: unavailableCorners
        ? "No corner codes (c0, c1, c2) in this series"
        : "No physical energy & enstrophy columns in this series",
    });
    renderMetricBoxes("te-live-summary", [
      ["Status", unavailableCorners ? "Corners unavailable" : "Observables unavailable"],
    ]);
    renderPrecomputedDependencePanels();
    return;
  }

  let seriesA;
  let seriesB;
  let nBins = 4;
  let labelFwd = "c0 (TL) → c1 (BL)";
  let labelRev = "c1 (BL) → c0 (TL)";
  let evalSpanDesc = "";
  const horizons = [1, 5, 10, 20, 30, 50, 80];

  if (state.teMode === "corners") {
    const isHeldOut = unp.n >= 2000;
    const startIdx = isHeldOut ? Math.floor(unp.n * 0.75) : 0;
    seriesA = unp.c0.subarray(startIdx);
    seriesB = unp.c1.subarray(startIdx);
    nBins = 4;
    evalSpanDesc = isHeldOut
      ? `held-out suffix [${startIdx}, ${unp.n}) (${seriesA.length} frames)`
      : `exploratory full series [0, ${unp.n}) (<2000 frames)`;
  } else {
    const bins = state.teMode === "quant3" ? 3 : state.teMode === "quant6" ? 6 : 4;
    nBins = bins;
    const obsLen = Math.min(unp.energy.length, unp.enstrophy.length);
    const mask = new Uint8Array(obsLen);
    for (let i = 0; i < obsLen; i++) {
      const fIdx = Math.min(unp.n - 1, i * unp.obsStride);
      mask[i] =
        unp.states[fIdx] >= 0 &&
        Number.isFinite(unp.energy[i]) &&
        Number.isFinite(unp.enstrophy[i])
          ? 1
          : 0;
    }
    const isHeldOut = obsLen >= 1000;
    const trainEnd = isHeldOut ? Math.floor(obsLen * 0.45) : obsLen;
    const testStart = isHeldOut ? Math.floor(obsLen * 0.75) : 0;
    const qE = quantizeSeriesByTrainQuantiles(unp.energy.subarray(0, obsLen), bins, mask, trainEnd);
    const qZ = quantizeSeriesByTrainQuantiles(unp.enstrophy.subarray(0, obsLen), bins, mask, trainEnd);
    seriesA = qE.quantized.subarray(testStart);
    seriesB = qZ.quantized.subarray(testStart);
    labelFwd = `Energy → Enstrophy (${bins} bins)`;
    labelRev = `Enstrophy → Energy (${bins} bins)`;
    evalSpanDesc = isHeldOut
      ? `held-out suffix [${testStart}, ${obsLen}) · quantiles from [0, ${trainEnd})`
      : `exploratory full series [0, ${obsLen}) (<1000 obs)`;
  }

  document.getElementById("meta-te-eval-span").textContent = evalSpanDesc;

  const sampleDt = state.teMode === "corners" ? unp.dt : unp.dt * unp.obsStride;
  const effDelay =
    state.teMode === "corners"
      ? state.teDelay
      : Math.max(1, Math.round(state.teDelay / unp.obsStride));
  const rawH =
    state.teMode === "corners"
      ? horizons
      : [...new Set(horizons.map((h) => Math.max(1, Math.round(h / unp.obsStride))))];
  const effHorizons = rawH.filter((h) => h + (state.teHistory - 1) * effDelay + 8 < seriesA.length);

  if (!effHorizons.length) {
    drawScientificChart(document.getElementById("canvas-live-te"), [], {
      height: 245,
      emptyMessage: "Series too short for requested history k and delay τ",
    });
    renderMetricBoxes("te-live-summary", [["Status", "Insufficient samples for TE window"]]);
    renderPrecomputedDependencePanels();
    return;
  }

  const physHorizons = effHorizons.map((h) => +(h * sampleDt).toFixed(4));
  const resFwd = discreteTransferEntropyWithNull(seriesA, seriesB, {
    nBins,
    history: state.teHistory,
    delay: effDelay,
    horizons: effHorizons,
    blockSize: state.teBlock,
    surrogates: 49,
    seed: 42,
  });
  const resRev = discreteTransferEntropyWithNull(seriesB, seriesA, {
    nBins,
    history: state.teHistory,
    delay: effDelay,
    horizons: effHorizons,
    blockSize: state.teBlock,
    surrogates: 49,
    seed: 142,
  });

  const chartSeries = [
    { x: physHorizons, y: resFwd.observed, color: "#007c83", width: 2.0, points: true },
    { x: physHorizons, y: resRev.observed, color: "#ad4b22", width: 2.0, points: true },
  ];
  if (resFwd.status === "ok") {
    chartSeries.push({ x: physHorizons, y: resFwd.nullMean, color: "#007c83", width: 1.2, dashed: true });
    chartSeries.push({ x: physHorizons, y: resRev.nullMean, color: "#ad4b22", width: 1.2, dashed: true });
  }

  drawScientificChart(document.getElementById("canvas-live-te"), chartSeries, {
    height: 245,
    xLabel:
      state.lang === "ja"
        ? "予測ホライズン h (無次元時間)"
        : "Prediction horizon h (flow time units)",
    yLabel: "Transfer Entropy (bits)",
  });

  const minTuples = Math.min(...resFwd.tupleCounts);
  let nullDesc;
  if (resFwd.status !== "ok") {
    nullDesc = `Unavailable: ${resFwd.nBlocks} blocks at size ${state.teBlock} (need ≥ 4 blocks; reduce Block Size)`;
  } else if (resFwd.isExact) {
    nullDesc = `Exact ${resFwd.nBlocks}! = ${resFwd.actualSurrogates} perms (min p=${resFwd.minimumP.toFixed(3)})`;
  } else {
    nullDesc = `MC ${resFwd.actualSurrogates} surrogates (${resFwd.nBlocks} blocks × ${resFwd.effectiveBlockSize})`;
  }

  renderMetricBoxes("te-live-summary", [
    [
      `Max TE (${labelFwd})`,
      Number.isFinite(resFwd.obsMax) ? `${resFwd.obsMax.toFixed(4)} bits` : "–",
    ],
    [
      `Block-null p (${labelFwd})`,
      Number.isFinite(resFwd.pValue) ? resFwd.pValue.toFixed(3) : "need ≥4 blocks",
    ],
    [
      `Max TE (${labelRev})`,
      Number.isFinite(resRev.obsMax) ? `${resRev.obsMax.toFixed(4)} bits` : "–",
    ],
    [
      `Block-null p (${labelRev})`,
      Number.isFinite(resRev.pValue) ? resRev.pValue.toFixed(3) : "need ≥4 blocks",
    ],
    ["Valid Tuples / Delay", `${minTuples}+ tuples · Δτ=${(effDelay * sampleDt).toFixed(2)}`],
    ["Null Reference", nullDesc],
  ]);

  renderPrecomputedDependencePanels();
}

function renderPrecomputedDependencePanels() {
  if (!state.summaryData) return;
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

// ---------------------------------------------------------------------------
// Tab Navigation, Safe Registration & Event Wiring
// ---------------------------------------------------------------------------

function renderActiveTab(rebuildGraphs = true) {
  if (state.activeTab === "panel-sim") renderTabSim();
  else if (state.activeTab === "panel-graph") renderTab1(rebuildGraphs);
  else if (state.activeTab === "panel-period") renderTab2();
  else if (state.activeTab === "panel-dependence") renderTab3();
}

function activateTab(targetId) {
  state.activeTab = targetId;
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const isAct = b.getAttribute("data-tab") === targetId;
    b.classList.toggle("active", isAct);
    b.setAttribute("aria-selected", isAct ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === targetId);
  });
  renderActiveTab(true);
}

function registerCustomCase(key, caseObj) {
  state.customCases.set(key, caseObj);
  state.unpackedCache.delete(key);
  for (const ck of [...state.recurrenceCache.keys()]) {
    if (ck.startsWith(`${key}:`)) state.recurrenceCache.delete(ck);
  }
  state.keyA = key;
  state.periodKey = key;
  state.teKey = key;
  state.cursorIndex = 0;
  state.selectedNodeA = 0;
  state.selectedDnsEdge = null;
  populateSeriesDropdowns();
  cachedGraphAKey = "";
  cachedUnionKey = "";
  // Only render the currently visible active tab so hidden 0-width canvases never throw (fixes Codex F5)
  renderActiveTab(true);
}

function resetSimUiState() {
  state.simSelectedNode = -1;
  state.simSelectedEdge = null;
  state.simScrubIndex = null;
  state.cachedSimLayout = null;
  state.cachedSimTopoSig = "";
  state.lastA11ySig = "";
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

function triggerTextDownload(filename, content) {
  const blob = new Blob([content], { type: "text/tab-separated-values;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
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
    const btnPlay = document.getElementById("btn-play");
    btnPlay.textContent = state.playing ? I18N[state.lang].btnPause : I18N[state.lang].btnPlay;
    cachedGraphAKey = "";
    cachedGraphBKey = "";
    renderActiveTab(true);
  });

  const tabBtns = [...document.querySelectorAll(".tab-btn")];
  tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => activateTab(btn.getAttribute("data-tab")));
    btn.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowRight" || ev.key === "ArrowLeft") {
        ev.preventDefault();
        const nextIdx =
          (idx + (ev.key === "ArrowRight" ? 1 : tabBtns.length - 1)) % tabBtns.length;
        tabBtns[nextIdx].focus();
        activateTab(tabBtns[nextIdx].getAttribute("data-tab"));
      }
    });
  });

  // Tab 1 controls
  const setSimRe = (reVal, doSpinup = false) => {
    state.simRe = reVal;
    document.getElementById("slider-sim-re").value = String(reVal);
    document.getElementById("val-sim-re").textContent = `Re = ${reVal}`;
    if (doSpinup) {
      resetSimUiState();
      state.sim.initAndSpinup({
        gridN: state.simGrid,
        reynolds: reVal,
        spinup: true,
        perturb: true,
        warmSamples: state.simGrid <= 65 ? 45 : 20,
      });
      state.simRunning = !reducedMotion;
      syncSimToggleBtn();
    } else {
      state.sim.setParams({ reynolds: reVal });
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

  document.getElementById("slider-sim-tau").addEventListener("input", (e) => {
    const logVal = parseFloat(e.target.value);
    state.simTau = Math.pow(10, Number.isFinite(logVal) ? logVal : -3.8);
    document.getElementById("val-sim-tau").textContent = `τ = ${state.simTau.toExponential(1)}`;
    state.sim.setParams({ persistenceTau: state.simTau });
  });

  document.getElementById("select-sim-grid").addEventListener("change", (e) => {
    state.simGrid = parseInt(e.target.value, 10) || 65;
    resetSimUiState();
    state.sim.initAndSpinup({
      gridN: state.simGrid,
      reynolds: state.simRe,
      spinup: true,
      perturb: true,
      warmSamples: state.simGrid <= 65 ? 40 : 15,
    });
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
    if (state.simRunning) state.simScrubIndex = null;
    syncSimToggleBtn();
    renderTabSim();
  });
  document.getElementById("btn-sim-spinup").addEventListener("click", () => {
    resetSimUiState();
    state.sim.initAndSpinup({
      gridN: state.simGrid,
      reynolds: state.simRe,
      spinup: true,
      perturb: true,
      warmSamples: state.simGrid <= 65 ? 45 : 20,
    });
    state.simRunning = true;
    syncSimToggleBtn();
  });
  document.getElementById("btn-sim-ff").addEventListener("click", () => {
    state.simScrubIndex = null;
    state.sim.fastForward(500);
    renderTabSim();
  });
  document.getElementById("btn-sim-reset").addEventListener("click", () => {
    resetSimUiState();
    state.sim.initAndSpinup({
      gridN: state.simGrid,
      reynolds: state.simRe,
      spinup: false,
      perturb: false,
      warmSamples: 2,
    });
    state.simRunning = true;
    syncSimToggleBtn();
  });
  document.getElementById("btn-sim-download-tsv").addEventListener("click", () => {
    const files = state.sim.exportSimulatedTsvFiles();
    triggerTextDownload(files.cotFilename, files.cotTsv);
    setTimeout(() => triggerTextDownload(files.energyFilename, files.energyTsv), 180);
  });
  document.getElementById("btn-sim-export").addEventListener("click", async () => {
    if (state.sim.history.length < 120) {
      await state.sim.fastForward(120 - state.sim.history.length);
    }
    const simCase = state.sim.exportToTfdaCase();
    if (simCase) {
      activateTab("panel-period");
      registerCustomCase("live_sim_flow", simCase);
    }
  });

  // Click node OR directed edge on Live COT Transition Graph
  const simGraphCanvas = document.getElementById("canvas-sim-live-graph");
  simGraphCanvas.addEventListener("click", (ev) => {
    const rect = simGraphCanvas.getBoundingClientRect();
    const hit = hitTestGraph(state.simGraphHits, ev.clientX - rect.left, ev.clientY - rect.top);
    if (!hit) return;
    if (hit.kind === "node") {
      state.simSelectedEdge = null;
      state.simSelectedNode = state.simSelectedNode === hit.id ? -1 : hit.id;
    } else if (hit.kind === "edge") {
      const same =
        state.simSelectedEdge &&
        state.simSelectedEdge.source === hit.source &&
        state.simSelectedEdge.target === hit.target;
      state.simSelectedEdge = same ? null : { source: hit.source, target: hit.target };
    }
    renderTabSim();
  });

  // Restore live 2D fluid solver to the exact inspected node (matches replay & pinned node; fixes Codex F11)
  document.getElementById("btn-restore-node").addEventListener("click", () => {
    const hist = state.sim.history;
    if (!hist.length) return;
    const isReplay = state.simScrubIndex !== null && state.simScrubIndex < hist.length - 1;
    const viewIdx = isReplay
      ? Math.max(0, Math.min(hist.length - 1, state.simScrubIndex))
      : hist.length - 1;
    const liveGraph = state.sim.getLiveGraphObject(viewIdx);
    const targetGlobalId = getInspectedSimNodeGlobalId(liveGraph, hist[viewIdx]);
    if (state.sim.restoreToNodeState(targetGlobalId)) {
      state.simScrubIndex = null;
      renderTabSim();
    }
  });

  // Bidirectional timeline scrubber + Keyboard Arrow/Home/End support on Tab 1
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
  simTimeline.addEventListener("keydown", (ev) => {
    const len = state.sim.history.length;
    if (!len) return;
    const cur = state.simScrubIndex === null ? len - 1 : state.simScrubIndex;
    let next = null;
    if (ev.key === "ArrowLeft") next = Math.max(0, cur - (ev.shiftKey ? 10 : 1));
    else if (ev.key === "ArrowRight") next = Math.min(len - 1, cur + (ev.shiftKey ? 10 : 1));
    else if (ev.key === "Home") next = 0;
    else if (ev.key === "End") next = len - 1;
    if (next !== null) {
      ev.preventDefault();
      state.simRunning = false;
      state.simScrubIndex = next === len - 1 ? null : next;
      syncSimToggleBtn();
      renderTabSim();
    }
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
      state.sim.injectImpulse(fx, fy, 6.5 * signHint, 0.055, !state.simRunning);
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
    state.selectedDnsEdge = null;
    renderTab1(true);
  });
  document.getElementById("select-case-b").addEventListener("change", (e) => {
    state.keyB = e.target.value;
    state.selectedNodeB = 0;
    state.selectedDnsEdge = null;
    renderTab1(true);
  });
  document.getElementById("select-graph-view").addEventListener("change", (e) => {
    state.graphView = e.target.value;
    state.selectedDnsEdge = null;
    renderTab1(false);
  });
  document.getElementById("select-error-policy").addEventListener("change", (e) => {
    state.errorPolicy = e.target.value;
    state.selectedDnsEdge = null;
    renderTab1(true);
  });
  document.getElementById("btn-close-dns-edge").addEventListener("click", () => {
    state.selectedDnsEdge = null;
    renderTab1(false);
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

  const bindDnsGraphClick = (canvasId, side) => {
    const c = document.getElementById(canvasId);
    c.addEventListener("click", (ev) => {
      const rect = c.getBoundingClientRect();
      const hits =
        side === "A"
          ? state.hitTargetsA
          : side === "B"
            ? state.hitTargetsB
            : state.hitTargetsUnion;
      const hit = hitTestGraph(hits, ev.clientX - rect.left, ev.clientY - rect.top);
      if (!hit) return;
      if (hit.kind === "node") {
        state.selectedDnsEdge = null;
        if (side === "A") {
          state.selectedNodeA = hit.id;
          syncSelectedStateRowHighlight();
        } else if (side === "B") {
          state.selectedNodeB = hit.id;
        }
      } else if (hit.kind === "edge") {
        const same =
          state.selectedDnsEdge &&
          state.selectedDnsEdge.side === side &&
          state.selectedDnsEdge.source === hit.source &&
          state.selectedDnsEdge.target === hit.target;
        state.selectedDnsEdge = same
          ? null
          : { side, source: hit.source, target: hit.target, edge: hit.edge };
      }
      renderTab1(false);
    });
  };
  bindDnsGraphClick("canvas-graph-a", "A");
  bindDnsGraphClick("canvas-graph-b", "B");
  bindDnsGraphClick("canvas-union-graph", "union");

  // Click cell on 25x25 JS Divergence Heatmap -> select (Re_A, Re_B)
  const heatCanvas = document.getElementById("canvas-js-heatmap");
  heatCanvas.addEventListener("click", (ev) => {
    if (!state.heatmapGeom) return;
    const rect = heatCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    const { x0, y0, side, cell, n, reList } = state.heatmapGeom;
    if (x < x0 || x >= x0 + side || y < y0 || y >= y0 + side) return;
    const col = Math.min(n - 1, Math.max(0, Math.floor((x - x0) / cell)));
    const row = Math.min(n - 1, Math.max(0, Math.floor((y - y0) / cell)));
    state.keyA = String(reList[row]);
    state.keyB = String(reList[col]);
    document.getElementById("select-case-a").value = state.keyA;
    document.getElementById("select-case-b").value = state.keyB;
    state.selectedDnsEdge = null;
    renderTab1(true);
  });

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
  scrubCanvas.addEventListener("keydown", (ev) => {
    const unpA = getUnpacked(state.keyA);
    if (!unpA) return;
    let next = null;
    const step = ev.shiftKey ? 50 : 5;
    if (ev.key === "ArrowLeft") next = Math.max(0, state.cursorIndex - step);
    else if (ev.key === "ArrowRight") next = Math.min(unpA.n - 1, state.cursorIndex + step);
    else if (ev.key === "Home") next = 0;
    else if (ev.key === "End") next = unpA.n - 1;
    if (next !== null) {
      ev.preventDefault();
      state.cursorIndex = next;
      renderTab1(false);
    }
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
    const rawErr = parseFloat(document.getElementById("input-synth-err").value);
    const errPct = Number.isFinite(rawErr) ? rawErr : 1.2;
    const synthCase = generateSyntheticCase(preset, {
      samples: Math.max(1000, Math.min(20000, samples)),
      errorRate: Math.max(0, Math.min(0.3, errPct / 100)),
      seed: 42,
    });
    const key = `synth_${preset}`;
    registerCustomCase(key, synthCase);
    document.getElementById("custom-status").textContent =
      `Loaded ${synthCase.customLabel} (${synthCase.n} frames, ${synthCase.nodes.length} states, error=${errPct}%). Active across Tabs 2–4.`;
  });

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const browseBtn = document.getElementById("btn-browse-file");
  const handleFile = async (file) => {
    const statusEl = document.getElementById("custom-status");
    try {
      statusEl.textContent = `Parsing ${file.name} locally...`;
      const text = await readDroppedFile(file);
      const parsed = parseCustomFileText(text, file.name);
      const key = `file_${file.name.replace(/[^a-zA-Z0-9_]/g, "_")}`;
      registerCustomCase(key, parsed);
      const obsNote = parsed.hasObservables ? "energy/enstrophy loaded" : "no physical observables";
      const corNote = parsed.hasCorners ? "corners available" : "nominal states only";
      statusEl.textContent =
        `Parsed ${file.name} (${parsed.n} rows, Δt=${parsed.dt}, ${parsed.nodes.length} states; ${obsNote}; ${corNote}). Loaded across Tabs 2–4.`;
    } catch (err) {
      statusEl.textContent = `Parse error: ${err.message}`;
    }
  };

  browseBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    fileInput.click();
  });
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
    resizeTimer = setTimeout(() => renderActiveTab(false), 100);
  });
}

function startMainLoop() {
  let lastTs = performance.now();
  function tick(now) {
    const dtSec = Math.min(0.1, (now - lastTs) / 1000);
    lastTs = now;

    if (state.activeTab === "panel-sim" && state.simRunning && state.sim && !state.sim.busy) {
      state.sim.requestStepSamples(1);
    } else if (state.activeTab === "panel-graph" && state.playing) {
      const unpA = getUnpacked(state.keyA);
      if (unpA) {
        // Fractional playback accumulator so 0.25x and 0.5x are refresh-rate independent (fixes Codex F26)
        state.playCarry += dtSec * 140 * state.speed;
        const stepFrames = Math.floor(state.playCarry);
        if (stepFrames >= 1) {
          state.playCarry -= stepFrames;
          state.cursorIndex = (state.cursorIndex + stepFrames) % unpA.n;
          renderTab1(false);
        }
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

async function init() {
  // Start preset JSON fetch immediately in parallel with non-blocking Web Worker spin-up (fixes Claude F3)
  const dataPromise = Promise.all([
    fetch("./data/summary_25re.json"),
    fetch("./data/trajectories_25re.json"),
  ]);

  state.sim = new FluidSimController(state.simGrid, state.simRe, {
    psiThreshold: 2e-5,
    persistenceTau: state.simTau,
    sampleDt: 0.02,
  });
  state.sim.onUpdate = () => {
    if (state.activeTab === "panel-sim") renderTabSim();
  };

  applyTranslations(state.lang);
  wireEvents();
  syncSimToggleBtn();

  document.getElementById("sim-status-badge").textContent =
    state.lang === "ja" ? "Worker スピンアップ中…" : "Worker spinning up…";
  const spinupPromise = state.sim.initAndSpinup({
    gridN: state.simGrid,
    reynolds: state.simRe,
    spinup: true,
    perturb: true,
    warmSamples: 45,
  });

  const [sumResp, trajResp] = await dataPromise;
  if (!sumResp.ok || !trajResp.ok) {
    throw new Error("Failed to load preset simulation JSON files.");
  }
  state.summaryData = await sumResp.json();
  state.trajMap = await trajResp.json();
  populateSeriesDropdowns();

  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  }

  await spinupPromise;
  renderActiveTab(true);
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
