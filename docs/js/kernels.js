// Zero-dependency typed-array mathematical kernels for TFDA symbolic & continuous series,
// cross-Reynolds union graph comparison, Jensen-Shannon edge-flux divergence, order-2 Markov
// memory diagnostics, event-triggered observable responses, and honest missing-data handling.

import { DEFAULT_CENTERS } from "./topology.js";

export { DEFAULT_CENTERS };

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function dequantizeU16(qObj) {
  if (!qObj || !Array.isArray(qObj.q)) return new Float64Array(0);
  const { min, max, q } = qObj;
  const span = max - min;
  const out = new Float64Array(q.length);
  for (let i = 0; i < q.length; i++) {
    out[i] = min + (q[i] / 65535.0) * span;
  }
  return out;
}

export function unpackTrajectory(caseObj) {
  const n = caseObj.n;
  const states = new Int32Array(n);
  let pos = 0;
  for (const [sid, len] of caseObj.rle) {
    states.fill(sid, pos, Math.min(n, pos + len));
    pos += len;
  }
  const hasCorners = caseObj.hasCorners !== false;
  const c0 = new Int8Array(n).fill(-1);
  const c1 = new Int8Array(n).fill(-1);
  const c2 = new Int8Array(n).fill(-1);
  const nodes = caseObj.nodes || [];
  if (hasCorners) {
    for (let i = 0; i < n; i++) {
      const s = states[i];
      if (s >= 0 && s < nodes.length && Array.isArray(nodes[s].corners)) {
        const cr = nodes[s].corners;
        c0[i] = cr[0] ?? -1;
        c1[i] = cr[1] ?? -1;
        c2[i] = cr[2] ?? -1;
      }
    }
  }
  const energy = caseObj.energyRaw
    ? Float64Array.from(caseObj.energyRaw)
    : dequantizeU16(caseObj.energy);
  const enstrophy = caseObj.enstrophyRaw
    ? Float64Array.from(caseObj.enstrophyRaw)
    : dequantizeU16(caseObj.enstrophy);

  let finiteEnergy = 0;
  for (let i = 0; i < energy.length; i++) {
    if (Number.isFinite(energy[i])) finiteEnergy++;
  }
  const hasObservables =
    caseObj.hasObservables !== undefined ? Boolean(caseObj.hasObservables) : finiteEnergy >= 16;

  return {
    reynolds: caseObj.reynolds,
    label: caseObj.customLabel || `Re = ${caseObj.reynolds}`,
    dt: caseObj.dt,
    t0: caseObj.t0,
    n,
    nodes,
    states,
    c0,
    c1,
    c2,
    obsStride: caseObj.obs_stride || 1,
    hasObservables,
    hasCorners,
    breakIndices: new Set(caseObj.breakIndices || []),
    energy,
    enstrophy,
  };
}

export function computeJumpChainMemory(states, errorPolicy = "skip", breakSet = null) {
  const segments = [];
  let cur = [];
  for (let i = 0; i < states.length; i++) {
    if (breakSet && breakSet.has(i) && cur.length) {
      segments.push(cur);
      cur = [];
    }
    const s = states[i];
    if (s < 0) {
      if (errorPolicy === "break" && cur.length) {
        segments.push(cur);
        cur = [];
      }
      continue;
    }
    if (!cur.length || cur[cur.length - 1] !== s) {
      cur.push(s);
    }
  }
  if (cur.length) segments.push(cur);

  let nPairs = 0;
  const pairCounts = new Map();
  const srcCounts = new Map();
  let nTri = 0;
  const triCounts = new Map();
  const hist2Counts = new Map();
  const midCounts = new Map();
  const midNextCounts = new Map();

  for (const seg of segments) {
    for (let i = 0; i + 1 < seg.length; i++) {
      const u = seg[i];
      const v = seg[i + 1];
      nPairs++;
      const pk = `${u}:${v}`;
      pairCounts.set(pk, (pairCounts.get(pk) || 0) + 1);
      srcCounts.set(u, (srcCounts.get(u) || 0) + 1);
    }
    for (let i = 0; i + 2 < seg.length; i++) {
      const w = seg[i];
      const u = seg[i + 1];
      const v = seg[i + 2];
      nTri++;
      const tk = `${w}:${u}:${v}`;
      const hk = `${w}:${u}`;
      const mnk = `${u}:${v}`;
      triCounts.set(tk, (triCounts.get(tk) || 0) + 1);
      hist2Counts.set(hk, (hist2Counts.get(hk) || 0) + 1);
      midCounts.set(u, (midCounts.get(u) || 0) + 1);
      midNextCounts.set(mnk, (midNextCounts.get(mnk) || 0) + 1);
    }
  }

  if (nPairs === 0) {
    return { jumpSteps: 0, triples: 0, h1: null, h1Matched: null, h2: null, gain: null };
  }
  let h1 = 0;
  for (const [pk, c] of pairCounts.entries()) {
    const u = parseInt(pk.split(":")[0], 10);
    h1 -= (c / nPairs) * Math.log2(c / srcCounts.get(u));
  }
  if (nTri === 0) {
    return {
      jumpSteps: nPairs,
      triples: 0,
      h1: Math.max(0, h1),
      h1Matched: null,
      h2: null,
      gain: null,
    };
  }
  let h1Tri = 0;
  for (const [mnk, c] of midNextCounts.entries()) {
    const u = parseInt(mnk.split(":")[0], 10);
    h1Tri -= (c / nTri) * Math.log2(c / midCounts.get(u));
  }
  let h2 = 0;
  for (const [tk, c] of triCounts.entries()) {
    const parts = tk.split(":");
    const hk = `${parts[0]}:${parts[1]}`;
    h2 -= (c / nTri) * Math.log2(c / hist2Counts.get(hk));
  }
  const cleanH1 = Math.max(0, h1);
  const rawGain = Math.max(0, h1Tri - h2);
  return {
    jumpSteps: nPairs,
    triples: nTri,
    h1: cleanH1,
    h1Matched: Math.max(0, h1Tri),
    h2: Math.max(0, h2),
    gain: Math.min(cleanH1, rawGain),
  };
}

export function buildTransitionGraph(unpacked, errorPolicy = "skip") {
  const { states, nodes, dt, breakIndices } = unpacked;
  const k = nodes.length;
  const sampleCounts = new Int32Array(k);
  const runCounts = new Int32Array(k);
  const exposure = new Float64Array(k);
  const dwellByNode = Array.from({ length: k }, () => []);
  let invalidFrames = 0;

  for (let i = 0; i < states.length; i++) {
    const s = states[i];
    if (s < 0) {
      invalidFrames++;
    } else {
      sampleCounts[s]++;
      if (i + 1 < states.length) {
        exposure[s] += dt;
      }
    }
  }

  const edgeWeights = new Map();
  const edgeSkips = new Map();
  const edgeOccurrences = new Map();
  let prevState = -1;
  let curRunLen = 0;
  let sawErrorSincePrev = false;
  let totalTransitions = 0;
  let totalSkipTransitions = 0;

  for (let i = 0; i < states.length; i++) {
    if (breakIndices && breakIndices.has(i)) {
      if (prevState >= 0 && curRunLen > 0) dwellByNode[prevState].push(curRunLen * dt);
      prevState = -1;
      curRunLen = 0;
      sawErrorSincePrev = false;
    }
    const s = states[i];
    if (s < 0) {
      if (errorPolicy === "break") {
        if (prevState >= 0 && curRunLen > 0) dwellByNode[prevState].push(curRunLen * dt);
        prevState = -1;
        curRunLen = 0;
        sawErrorSincePrev = false;
      } else if (prevState >= 0) {
        sawErrorSincePrev = true;
      }
      continue;
    }
    if (prevState < 0) {
      runCounts[s]++;
      prevState = s;
      curRunLen = 1;
      sawErrorSincePrev = false;
    } else if (s === prevState) {
      curRunLen++;
      sawErrorSincePrev = false;
    } else {
      if (curRunLen > 0) dwellByNode[prevState].push(curRunLen * dt);
      runCounts[s]++;
      const key = `${prevState}:${s}`;
      edgeWeights.set(key, (edgeWeights.get(key) || 0) + 1);
      if (!edgeOccurrences.has(key)) edgeOccurrences.set(key, []);
      edgeOccurrences.get(key).push(i);
      totalTransitions++;
      if (sawErrorSincePrev) {
        edgeSkips.set(key, (edgeSkips.get(key) || 0) + 1);
        totalSkipTransitions++;
      }
      prevState = s;
      curRunLen = 1;
      sawErrorSincePrev = false;
    }
  }
  if (prevState >= 0 && curRunLen > 0) dwellByNode[prevState].push(curRunLen * dt);

  const edges = [];
  const outSum = new Float64Array(k);
  for (const [key, w] of edgeWeights.entries()) {
    const [uStr, vStr] = key.split(":");
    const u = parseInt(uStr, 10);
    const v = parseInt(vStr, 10);
    const sk = edgeSkips.get(key) || 0;
    edges.push({
      source: u,
      target: v,
      weight: w,
      skip: sk,
      occurrences: edgeOccurrences.get(key) || [],
    });
    outSum[u] += w;
  }
  edges.sort((a, b) => b.weight - a.weight || a.source - b.source || a.target - b.target);

  const totalValid = states.length - invalidFrames;
  let occEntropy = 0;
  if (totalValid > 0) {
    for (let u = 0; u < k; u++) {
      if (sampleCounts[u] > 0) {
        const p = sampleCounts[u] / totalValid;
        occEntropy -= p * Math.log2(p);
      }
    }
  }

  // Departure-weighted jump-chain conditional entropy (exact parity with Python graph.py:142-154)
  let condEntropy = null;
  const adj = Array.from({ length: k }, () => []);
  for (const e of edges) adj[e.source].push(e);
  if (totalTransitions > 0) {
    let weightedH = 0;
    for (let u = 0; u < k; u++) {
      if (outSum[u] > 0) {
        let rowH = 0;
        for (const e of adj[u]) {
          const p = e.weight / outSum[u];
          rowH -= p * Math.log2(p);
        }
        weightedH += outSum[u] * rowH;
      }
    }
    condEntropy = weightedH / totalTransitions;
  }

  const graphNodes = nodes.map((nd, idx) => ({
    ...nd,
    samples: sampleCounts[idx],
    runs: runCounts[idx],
    exposure: exposure[idx],
    outWeight: outSum[idx],
    dwellTimes: dwellByNode[idx],
  }));

  const markovMemory = computeJumpChainMemory(states, errorPolicy, breakIndices);

  return {
    nodes: graphNodes,
    edges,
    invalidFrames,
    totalTransitions,
    totalSkipTransitions,
    occupancyEntropy: occEntropy,
    conditionalEntropy: condEntropy,
    markovMemory,
  };
}

/**
 * Jensen-Shannon divergence (bits, in [0, 1]) between edge-flux distributions of two graphs
 * matched by their canonical location-annotated COT state strings.
 */
export function transitionJsDivergence(graphA, graphB) {
  if (!graphA || !graphB || graphA.totalTransitions <= 0 || graphB.totalTransitions <= 0) {
    return null;
  }
  const mapA = new Map();
  const mapB = new Map();
  const keys = new Set();
  for (const e of graphA.edges) {
    const k = `${graphA.nodes[e.source].state}|||${graphA.nodes[e.target].state}`;
    mapA.set(k, e.weight / graphA.totalTransitions);
    keys.add(k);
  }
  for (const e of graphB.edges) {
    const k = `${graphB.nodes[e.source].state}|||${graphB.nodes[e.target].state}`;
    mapB.set(k, e.weight / graphB.totalTransitions);
    keys.add(k);
  }
  let klPM = 0;
  let klQM = 0;
  for (const k of keys) {
    const p = mapA.get(k) || 0;
    const q = mapB.get(k) || 0;
    const m = 0.5 * (p + q);
    if (p > 0 && m > 0) klPM += p * Math.log2(p / m);
    if (q > 0 && m > 0) klQM += q * Math.log2(q / m);
  }
  return Math.max(0, Math.min(1, 0.5 * (klPM + klQM)));
}

/**
 * Construct a canonical Union Transition Graph over V_A U V_B to directly visualize shared
 * transitions versus bifurcations exclusive to Series A or Series B.
 */
export function buildUnionGraphDiff(graphA, graphB) {
  const stateMap = new Map();
  const addNode = (nd, side) => {
    if (!stateMap.has(nd.state)) {
      stateMap.set(nd.state, {
        state: nd.state,
        corners: nd.corners,
        samplesA: 0,
        samplesB: 0,
        idA: -1,
        idB: -1,
      });
    }
    const entry = stateMap.get(nd.state);
    if (side === "A") {
      entry.samplesA = nd.samples;
      entry.idA = nd.id;
    } else {
      entry.samplesB = nd.samples;
      entry.idB = nd.id;
    }
  };
  for (const nd of graphA.nodes) if (nd.samples > 0) addNode(nd, "A");
  for (const nd of graphB.nodes) if (nd.samples > 0) addNode(nd, "B");

  const sortedStates = [...stateMap.values()].sort(
    (a, b) => b.samplesA + b.samplesB - (a.samplesA + a.samplesB) || a.state.localeCompare(b.state)
  );
  const stateToUnionId = new Map();
  const nodes = sortedStates.map((entry, idx) => {
    stateToUnionId.set(entry.state, idx);
    const membership =
      entry.samplesA > 0 && entry.samplesB > 0
        ? "shared"
        : entry.samplesA > 0
          ? "onlyA"
          : "onlyB";
    return {
      id: idx,
      state: entry.state,
      corners: entry.corners,
      samples: entry.samplesA + entry.samplesB,
      samplesA: entry.samplesA,
      samplesB: entry.samplesB,
      idA: entry.idA,
      idB: entry.idB,
      membership,
    };
  });

  const edgeMap = new Map();
  for (const e of graphA.edges) {
    const u = stateToUnionId.get(graphA.nodes[e.source].state);
    const v = stateToUnionId.get(graphA.nodes[e.target].state);
    if (u === undefined || v === undefined) continue;
    const k = `${u}:${v}`;
    edgeMap.set(k, {
      source: u,
      target: v,
      weightA: e.weight,
      weightB: 0,
      occurrencesA: e.occurrences || [],
      occurrencesB: [],
    });
  }
  for (const e of graphB.edges) {
    const u = stateToUnionId.get(graphB.nodes[e.source].state);
    const v = stateToUnionId.get(graphB.nodes[e.target].state);
    if (u === undefined || v === undefined) continue;
    const k = `${u}:${v}`;
    if (!edgeMap.has(k)) {
      edgeMap.set(k, {
        source: u,
        target: v,
        weightA: 0,
        weightB: e.weight,
        occurrencesA: [],
        occurrencesB: e.occurrences || [],
      });
    } else {
      const item = edgeMap.get(k);
      item.weightB = e.weight;
      item.occurrencesB = e.occurrences || [];
    }
  }

  const edges = [...edgeMap.values()].map((e) => ({
    ...e,
    weight: e.weightA + e.weightB,
    membership: e.weightA > 0 && e.weightB > 0 ? "shared" : e.weightA > 0 ? "onlyA" : "onlyB",
  }));
  edges.sort((a, b) => b.weight - a.weight || a.source - b.source);

  const sharedNodes = nodes.filter((n) => n.membership === "shared").length;
  const sharedEdges = edges.filter((e) => e.membership === "shared").length;
  const jsDiv = transitionJsDivergence(graphA, graphB);

  return {
    nodes,
    edges,
    sharedNodes,
    onlyANodes: nodes.filter((n) => n.membership === "onlyA").length,
    onlyBNodes: nodes.filter((n) => n.membership === "onlyB").length,
    sharedEdges,
    onlyAEdges: edges.filter((e) => e.membership === "onlyA").length,
    onlyBEdges: edges.filter((e) => e.membership === "onlyB").length,
    jsDivergence: jsDiv,
  };
}

/**
 * Compute event-aligned median & interquartile (25%-75%) observable trajectories around
 * directed transition occurrences t_0 (for either unpacked DNS trajectories or live simulation history).
 */
export function computeEdgeEventResponse(sourceData, occurrences, halfWindowObs = 25) {
  if (!occurrences || !occurrences.length) return null;
  let dtObs;
  let energyArr;
  let enstrophyArr;
  let obsIndexOfSample;

  if (Array.isArray(sourceData)) {
    // Live simulation history array
    if (sourceData.length < 6) return null;
    dtObs = sourceData.length > 1 ? sourceData[1].time - sourceData[0].time : 0.02;
    energyArr = Float64Array.from(sourceData, (h) => h.energy);
    enstrophyArr = Float64Array.from(sourceData, (h) => h.enstrophy);
    obsIndexOfSample = (idx) => idx;
  } else {
    // Unpacked trajectory object
    if (!sourceData || !sourceData.hasObservables || sourceData.energy.length < 8) return null;
    const stride = sourceData.obsStride || 1;
    dtObs = sourceData.dt * stride;
    energyArr = sourceData.energy;
    enstrophyArr = sourceData.enstrophy;
    obsIndexOfSample = (idx) => Math.round(idx / stride);
  }

  const len = energyArr.length;
  const hw = Math.max(4, Math.min(halfWindowObs, Math.floor(len / 4)));
  const offsets = [];
  for (let k = -hw; k <= hw; k++) offsets.push(k);
  const tauAxis = Float64Array.from(offsets, (k) => +(k * dtObs).toFixed(4));

  const eBuckets = offsets.map(() => []);
  const zBuckets = offsets.map(() => []);
  let usedEvents = 0;

  for (const sIdx of occurrences) {
    const center = obsIndexOfSample(sIdx);
    if (center - hw < 0 || center + hw >= len) continue;
    const e0 = energyArr[center];
    const z0 = enstrophyArr[center];
    if (!Number.isFinite(e0) || !Number.isFinite(z0)) continue;
    let clean = true;
    for (let k = -hw; k <= hw; k++) {
      if (!Number.isFinite(energyArr[center + k]) || !Number.isFinite(enstrophyArr[center + k])) {
        clean = false;
        break;
      }
    }
    if (!clean) continue;
    usedEvents++;
    for (let j = 0; j < offsets.length; j++) {
      const idx = center + offsets[j];
      eBuckets[j].push(energyArr[idx] - e0);
      zBuckets[j].push(enstrophyArr[idx] - z0);
    }
  }

  if (usedEvents === 0) return null;

  const quantile = (sorted, q) => {
    const p = q * (sorted.length - 1);
    const lo = Math.floor(p);
    const frac = p - lo;
    return lo + 1 < sorted.length ? sorted[lo] * (1 - frac) + sorted[lo + 1] * frac : sorted[lo];
  };

  const summarize = (buckets) => {
    const med = new Float64Array(offsets.length);
    const q25 = new Float64Array(offsets.length);
    const q75 = new Float64Array(offsets.length);
    for (let j = 0; j < buckets.length; j++) {
      const arr = buckets[j].slice().sort((a, b) => a - b);
      med[j] = quantile(arr, 0.5);
      q25[j] = quantile(arr, 0.25);
      q75[j] = quantile(arr, 0.75);
    }
    return { med, q25, q75 };
  };

  return {
    usedEvents,
    tauAxis,
    dEnergy: summarize(eBuckets),
    dEnstrophy: summarize(zBuckets),
  };
}

export function computeDwellSurvival(graph, topK = 4) {
  const candidates = graph.nodes
    .filter((nd) => nd.dwellTimes && nd.dwellTimes.length >= 3)
    .slice(0, topK);
  return candidates.map((nd) => {
    const sorted = nd.dwellTimes.slice().sort((a, b) => a - b);
    const m = sorted.length;
    const xs = [0];
    const ys = [1.0];
    for (let i = 0; i < m; i++) {
      const t = sorted[i];
      const surv = (m - i) / m;
      xs.push(t);
      ys.push(surv);
    }
    const mean = sorted.reduce((a, b) => a + b, 0) / m;
    const variance =
      m > 1 ? sorted.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / (m - 1) : 0;
    const cv = mean > 0 ? Math.sqrt(variance) / mean : 0;
    return {
      nodeId: nd.id,
      state: nd.state,
      visits: m,
      meanDwell: mean,
      cv,
      x: Float64Array.from(xs),
      y: Float64Array.from(ys),
    };
  });
}

export function symbolicRecurrenceCurve(
  states,
  nStates,
  dt,
  minPeriod = 2.0,
  maxPeriod = 40.0,
  lagStride = 1
) {
  const n = states.length;
  const low = Math.max(2, Math.ceil(minPeriod / dt - 1e-6));
  const high = Math.min(Math.floor(n / 4), Math.floor(maxPeriod / dt + 1e-6));
  if (high < low || nStates < 2) {
    return {
      periods: new Float64Array(0),
      scores: new Float64Array(0),
      coverage: new Float64Array(0),
      peaks: [],
    };
  }

  const stride = Math.max(1, lagStride | 0);
  const lags = [];
  for (let lag = low; lag <= high; lag += stride) lags.push(lag);
  const periods = new Float64Array(lags.length);
  const scores = new Float64Array(lags.length);
  const coverage = new Float64Array(lags.length);
  const countsA = new Int32Array(nStates);
  const countsB = new Int32Array(nStates);

  for (let idx = 0; idx < lags.length; idx++) {
    const lag = lags[idx];
    periods[idx] = lag * dt;
    countsA.fill(0);
    countsB.fill(0);
    let validPairs = 0;
    let matches = 0;
    const limit = n - lag;
    for (let i = 0; i < limit; i++) {
      const a = states[i];
      const b = states[i + lag];
      if (a >= 0 && b >= 0) {
        validPairs++;
        countsA[a]++;
        countsB[b]++;
        if (a === b) matches++;
      }
    }
    coverage[idx] = limit > 0 ? validPairs / limit : 0;
    if (validPairs < 3 * lag) {
      scores[idx] = NaN;
      continue;
    }
    let dot = 0;
    for (let c = 0; c < nStates; c++) {
      dot += countsA[c] * countsB[c];
    }
    const chance = dot / (validPairs * validPairs);
    const agree = matches / validPairs;
    scores[idx] = chance < 1 ? (agree - chance) / (1 - chance) : 0;
  }

  const peaks = findInteriorPeaks(periods, scores, 5);
  return { periods, scores, coverage, peaks };
}

export function findInteriorPeaks(xArr, yArr, maxPeaks = 5) {
  const idxList = [];
  let maxVal = 0;
  for (let i = 0; i < yArr.length; i++) {
    if (Number.isFinite(yArr[i]) && yArr[i] > maxVal) maxVal = yArr[i];
  }
  const floor = Math.max(1e-12, maxVal * 1e-9);
  for (let i = 1; i + 1 < yArr.length; i++) {
    const yPrev = yArr[i - 1];
    const yCur = yArr[i];
    const yNext = yArr[i + 1];
    if (!Number.isFinite(yPrev) || !Number.isFinite(yCur) || !Number.isFinite(yNext)) continue;
    if (yCur > yPrev && yCur >= yNext && yCur > floor) {
      idxList.push(i);
    }
  }
  idxList.sort((a, b) => yArr[b] - yArr[a] || xArr[a] - xArr[b]);
  return idxList.slice(0, maxPeaks).map((i, r) => ({
    rank: r + 1,
    period: xArr[i],
    score: yArr[i],
  }));
}

export function fftRadix2(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }
}

function nextPow2(v) {
  let p = 1;
  while (p < v) p <<= 1;
  return p;
}

export function numericAcfAndPsd(signal, obsDt, minPeriod = 2.0, maxPeriod = 40.0) {
  const n = signal.length;
  let finiteCount = 0;
  for (let i = 0; i < n; i++) if (Number.isFinite(signal[i])) finiteCount++;
  if (n < 16 || finiteCount < n) {
    return {
      available: false,
      acfPeriods: new Float64Array(0),
      acfScores: new Float64Array(0),
      acfPeaks: [],
      psdFreq: new Float64Array(0),
      psdPower: new Float64Array(0),
      psdPeriodAxis: new Float64Array(0),
      psdPeriodPower: new Float64Array(0),
      psdPeaks: [],
    };
  }
  let mean = 0;
  for (let i = 0; i < n; i++) mean += signal[i];
  mean /= n;
  let varSum = 0;
  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = signal[i] - mean;
    z[i] = d;
    varSum += d * d;
  }
  if (varSum <= 0) {
    return {
      available: false,
      acfPeriods: new Float64Array(0),
      acfScores: new Float64Array(0),
      acfPeaks: [],
      psdFreq: new Float64Array(0),
      psdPower: new Float64Array(0),
      psdPeriodAxis: new Float64Array(0),
      psdPeriodPower: new Float64Array(0),
      psdPeaks: [],
    };
  }
  const std = Math.sqrt(varSum / n);
  for (let i = 0; i < n; i++) z[i] /= std;

  const m = nextPow2(2 * n);
  const re = new Float64Array(m);
  const im = new Float64Array(m);
  re.set(z);
  fftRadix2(re, im);
  for (let i = 0; i < m; i++) {
    re[i] = re[i] * re[i] + im[i] * im[i];
    im[i] = 0;
  }
  fftRadix2(re, im);
  const low = Math.max(2, Math.ceil(minPeriod / obsDt - 1e-6));
  const high = Math.min(Math.floor(n / 4), Math.floor(maxPeriod / obsDt + 1e-6));
  const acfLen = Math.max(0, high - low + 1);
  const acfPeriods = new Float64Array(acfLen);
  const acfScores = new Float64Array(acfLen);
  for (let lag = low; lag <= high; lag++) {
    acfPeriods[lag - low] = lag * obsDt;
    acfScores[lag - low] = re[lag] / (m * n);
  }
  const acfPeaks = findInteriorPeaks(acfPeriods, acfScores, 5);

  const nFft = nextPow2(n);
  const hRe = new Float64Array(nFft);
  const hIm = new Float64Array(nFft);
  let winNorm = 0;
  for (let i = 0; i < n; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
    hRe[i] = z[i] * w;
    winNorm += w * w;
  }
  fftRadix2(hRe, hIm);
  const half = nFft >> 1;
  const fs = 1.0 / obsDt;
  const psdFreq = new Float64Array(half + 1);
  const psdPower = new Float64Array(half + 1);
  let totalPower = 0;
  for (let k = 0; k <= half; k++) {
    psdFreq[k] = (k * fs) / nFft;
    const mag2 = (hRe[k] * hRe[k] + hIm[k] * hIm[k]) / Math.max(1e-12, winNorm * fs);
    psdPower[k] = k > 0 && k < half ? 2 * mag2 : mag2;
    totalPower += psdPower[k];
  }

  const effMin = Math.max(2 * obsDt, minPeriod);
  const effMax = Math.min((n * obsDt) / 4, maxPeriod);
  const pBins = [];
  for (let k = half; k >= 1; k--) {
    const per = 1.0 / psdFreq[k];
    if (per >= effMin - 1e-12 && per <= effMax + 1e-12) {
      pBins.push([per, totalPower > 0 ? psdPower[k] / totalPower : 0]);
    }
  }
  const psdPeriodAxis = Float64Array.from(pBins, (d) => d[0]);
  const psdPeriodPower = Float64Array.from(pBins, (d) => d[1]);
  const psdPeaks = findInteriorPeaks(psdPeriodAxis, psdPeriodPower, 5);

  return {
    available: true,
    acfPeriods,
    acfScores,
    acfPeaks,
    psdFreq,
    psdPower,
    psdPeriodAxis,
    psdPeriodPower,
    psdPeaks,
  };
}

function solveLinearSystem(A, B, dim, rhsCols) {
  const M = new Float64Array(dim * (dim + rhsCols));
  const width = dim + rhsCols;
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < dim; c++) M[r * width + c] = A[r * dim + c];
    for (let c = 0; c < rhsCols; c++) M[r * width + dim + c] = B[r * rhsCols + c];
  }
  for (let col = 0; col < dim; col++) {
    let pivot = col;
    let maxAbs = Math.abs(M[col * width + col]);
    for (let r = col + 1; r < dim; r++) {
      const v = Math.abs(M[r * width + col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivot = r;
      }
    }
    if (pivot !== col) {
      for (let c = col; c < width; c++) {
        const tmp = M[col * width + c];
        M[col * width + c] = M[pivot * width + c];
        M[pivot * width + c] = tmp;
      }
    }
    const diag = M[col * width + col] || 1e-12;
    for (let r = col + 1; r < dim; r++) {
      const factor = M[r * width + col] / diag;
      if (factor === 0) continue;
      for (let c = col; c < width; c++) {
        M[r * width + c] -= factor * M[col * width + c];
      }
    }
  }
  const X = new Float64Array(dim * rhsCols);
  for (let r = dim - 1; r >= 0; r--) {
    const diag = M[r * width + r] || 1e-12;
    for (let c = 0; c < rhsCols; c++) {
      let sum = M[r * width + dim + c];
      for (let k = r + 1; k < dim; k++) {
        sum -= M[r * width + k] * X[k * rhsCols + c];
      }
      X[r * rhsCols + c] = sum / diag;
    }
  }
  return X;
}

export function indicatorSpectrum(states, nStates, dt) {
  const n = states.length;
  const nFft = nextPow2(Math.max(4, n));
  const half = nFft >> 1;
  const fs = 1.0 / dt;
  const freq = new Float64Array(half + 1);
  for (let k = 0; k <= half; k++) freq[k] = (k * fs) / nFft;
  const sumPower = new Float64Array(half + 1);
  const availPower = new Float64Array(half + 1);

  if (n < 4 || nStates < 2) {
    return { frequency: freq, power: sumPower, availabilityPower: availPower };
  }

  const counts = new Int32Array(nStates);
  let nValid = 0;
  for (let i = 0; i < n; i++) {
    const s = states[i];
    if (s >= 0 && s < nStates) {
      counts[s]++;
      nValid++;
    }
  }
  let activeCats = 0;
  for (let c = 0; c < nStates; c++) if (counts[c] > 0) activeCats++;
  if (nValid < 4 || activeCats < 2) {
    return { frequency: freq, power: sumPower, availabilityPower: availPower };
  }

  // Cap spectral sum to top 48 occupied states if high-cardinality custom file is loaded (Codex F27)
  let catIndices = Array.from({ length: nStates }, (_, c) => c).filter((c) => counts[c] > 0);
  if (catIndices.length > 48) {
    catIndices.sort((a, b) => counts[b] - counts[a]);
    catIndices = catIndices.slice(0, 48);
  }

  const hann = new Float64Array(n);
  let winNorm = 0;
  for (let i = 0; i < n; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
    hann[i] = w;
    winNorm += w * w;
  }
  const denom = Math.max(1e-12, winNorm * fs);

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);

  // Availability mask Hann spectrum (exposes sampling-gap spectral leakage)
  const maskMean = nValid / n;
  re.fill(0);
  im.fill(0);
  for (let i = 0; i < n; i++) {
    re[i] = ((states[i] >= 0 ? 1.0 : 0.0) - maskMean) * hann[i];
  }
  fftRadix2(re, im);
  for (let k = 0; k <= half; k++) {
    const mag2 = (re[k] * re[k] + im[k] * im[k]) / denom;
    availPower[k] = k > 0 && k < half ? 2 * mag2 : mag2;
  }

  for (const c of catIndices) {
    const mean = counts[c] / nValid;
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < n; i++) {
      const s = states[i];
      if (s >= 0) {
        re[i] = ((s === c ? 1.0 : 0.0) - mean) * hann[i];
      }
    }
    fftRadix2(re, im);
    for (let k = 0; k <= half; k++) {
      const mag2 = (re[k] * re[k] + im[k] * im[k]) / denom;
      sumPower[k] += k > 0 && k < half ? 2 * mag2 : mag2;
    }
  }
  return { frequency: freq, power: sumPower, availabilityPower: availPower };
}

function fitHarmonicCoefficients(states, nStates, dt, trainSamples, freq, harmonics) {
  const dim = 1 + 2 * harmonics;
  const XtX = new Float64Array(dim * dim);
  const XtY = new Float64Array(dim * nStates);
  const trainCounts = new Float64Array(nStates);
  let trainValid = 0;
  const basisRow = new Float64Array(dim);
  basisRow[0] = 1.0;

  for (let i = 0; i < trainSamples; i++) {
    const s = states[i];
    if (s < 0 || s >= nStates) continue;
    trainValid++;
    trainCounts[s] += 1.0;
    const baseAngle = 2 * Math.PI * (i * dt) * freq;
    for (let h = 1; h <= harmonics; h++) {
      basisRow[h] = Math.cos(baseAngle * h);
      basisRow[harmonics + h] = Math.sin(baseAngle * h);
    }
    for (let r = 0; r < dim; r++) {
      const br = basisRow[r];
      XtY[r * nStates + s] += br;
      for (let c = r; c < dim; c++) {
        XtX[r * dim + c] += br * basisRow[c];
      }
    }
  }
  let distinctTrain = 0;
  for (let c = 0; c < nStates; c++) if (trainCounts[c] > 0) distinctTrain++;
  if (trainValid < 4 * harmonics || distinctTrain < 2) return null;

  for (let r = 0; r < dim; r++) {
    XtX[r * dim + r] += 1e-9;
    for (let c = 0; c < r; c++) XtX[r * dim + c] = XtX[c * dim + r];
  }
  const coef = solveLinearSystem(XtX, XtY, dim, nStates);

  // Compute training ridge MSE loss for sub-bin frequency refinement (strictly on training prefix!)
  let lossSum = 0;
  for (let i = 0; i < trainSamples; i++) {
    const s = states[i];
    if (s < 0 || s >= nStates) continue;
    const baseAngle = 2 * Math.PI * (i * dt) * freq;
    for (let h = 1; h <= harmonics; h++) {
      basisRow[h] = Math.cos(baseAngle * h);
      basisRow[harmonics + h] = Math.sin(baseAngle * h);
    }
    for (let c = 0; c < nStates; c++) {
      let v = 0;
      for (let r = 0; r < dim; r++) v += basisRow[r] * coef[r * nStates + c];
      const d = v - (c === s ? 1.0 : 0.0);
      lossSum += d * d;
    }
  }
  return { coef, trainCounts, trainValid, trainLoss: lossSum / trainValid };
}

/**
 * Estimate the dominant carrier period strictly from the training prefix states[0..trainSamples-1]
 * with sub-bin ridge-loss refinement (zero held-out evaluation leakage; fixes Codex F12).
 */
export function estimateTrainingCarrier(
  states,
  nStates,
  dt,
  {
    trainFraction = 0.5,
    minPeriod = 2.0,
    maxPeriod = 24.0,
    harmonics = 6,
  } = {}
) {
  const n = states.length;
  const trainSamples = Math.floor(n * trainFraction);
  if (nStates < 2 || trainSamples < Math.max(16, 4 * harmonics) || minPeriod >= maxPeriod) {
    return { status: "unsupported", carrierPeriod: NaN, carrierFreq: NaN };
  }
  const nyquistF = 0.5 / dt;
  const fMin = 1.0 / maxPeriod;
  const fMax = Math.min(1.0 / minPeriod, (nyquistF * 0.999) / harmonics);
  if (fMax <= fMin) {
    return { status: "unsupported", carrierPeriod: NaN, carrierFreq: NaN };
  }

  const trainPrefix = states.subarray(0, trainSamples);
  const spec = indicatorSpectrum(trainPrefix, nStates, dt);
  let bestIdx = -1;
  let bestPow = -1;
  for (let i = 1; i + 1 < spec.frequency.length; i++) {
    const f = spec.frequency[i];
    if (f < fMin || f > fMax) continue;
    const p = spec.power[i];
    if (p > spec.power[i - 1] && p >= spec.power[i + 1] && p > bestPow) {
      bestPow = p;
      bestIdx = i;
    }
  }
  if (bestIdx < 0) {
    for (let i = 1; i < spec.frequency.length; i++) {
      const f = spec.frequency[i];
      if (f >= fMin && f <= fMax && spec.power[i] > bestPow) {
        bestPow = spec.power[i];
        bestIdx = i;
      }
    }
  }
  if (bestIdx < 0 || bestPow <= 0) {
    return { status: "unsupported", carrierPeriod: NaN, carrierFreq: NaN };
  }

  const seedF = spec.frequency[bestIdx];
  const df = 1.0 / (trainSamples * dt);
  const lo = Math.max(fMin, seedF - 0.5 * df);
  const hi = Math.min(fMax, seedF + 0.5 * df);
  const capStates = Math.min(nStates, 24);
  let bestF = seedF;
  let bestLoss = Infinity;
  const steps = 9;
  for (let k = 0; k < steps; k++) {
    const fCand = lo + ((hi - lo) * k) / (steps - 1);
    const fit = fitHarmonicCoefficients(trainPrefix, capStates, dt, trainSamples, fCand, harmonics);
    if (fit && fit.trainLoss < bestLoss) {
      bestLoss = fit.trainLoss;
      bestF = fCand;
    }
  }
  return {
    status: "ok",
    carrierFreq: bestF,
    carrierPeriod: 1.0 / bestF,
  };
}

export function evaluateHarmonicPhaseSkill(
  states,
  nStates,
  dt,
  period,
  harmonics = 6,
  trainFraction = 0.5
) {
  const n = states.length;
  const trainSamples = Math.floor(n * trainFraction);
  if (!Number.isFinite(period) || period <= 0) {
    return {
      status: "unsupported",
      reason: "no_carrier",
      period,
      harmonics,
      trainLoss: NaN,
      testBrier: NaN,
      baselineBrier: NaN,
      testSkill: NaN,
      trainObserved: 0,
      testObserved: 0,
    };
  }
  const freq = 1.0 / period;
  if (freq * harmonics >= 0.5 / dt) {
    return {
      status: "unsupported",
      reason: "nyquist_exceeded",
      period,
      harmonics,
      trainLoss: NaN,
      testBrier: NaN,
      baselineBrier: NaN,
      testSkill: NaN,
      trainObserved: 0,
      testObserved: 0,
    };
  }
  if (nStates < 2 || trainSamples < 4 * harmonics || n - trainSamples < 4) {
    return {
      status: "unsupported",
      reason: "insufficient_samples",
      period,
      harmonics,
      trainLoss: NaN,
      testBrier: NaN,
      baselineBrier: NaN,
      testSkill: NaN,
      trainObserved: 0,
      testObserved: 0,
    };
  }

  const fit = fitHarmonicCoefficients(states, nStates, dt, trainSamples, freq, harmonics);
  if (!fit) {
    return {
      status: "unsupported",
      reason: "insufficient_train_variability",
      period,
      harmonics,
      trainLoss: NaN,
      testBrier: NaN,
      baselineBrier: NaN,
      testSkill: NaN,
      trainObserved: 0,
      testObserved: 0,
    };
  }

  const { coef, trainCounts, trainValid, trainLoss } = fit;
  const dim = 1 + 2 * harmonics;
  const basisRow = new Float64Array(dim);
  basisRow[0] = 1.0;
  const marginal = new Float64Array(nStates);
  for (let c = 0; c < nStates; c++) marginal[c] = trainCounts[c] / trainValid;

  let testValid = 0;
  let brierSum = 0;
  let baseSum = 0;
  const probs = new Float64Array(nStates);
  for (let i = trainSamples; i < n; i++) {
    const s = states[i];
    if (s < 0 || s >= nStates) continue;
    testValid++;
    const baseAngle = 2 * Math.PI * (i * dt) * freq;
    for (let h = 1; h <= harmonics; h++) {
      basisRow[h] = Math.cos(baseAngle * h);
      basisRow[harmonics + h] = Math.sin(baseAngle * h);
    }
    let pSum = 0;
    for (let c = 0; c < nStates; c++) {
      let v = 0;
      for (let r = 0; r < dim; r++) v += basisRow[r] * coef[r * nStates + c];
      const clipped = v > 0 ? v : 0;
      probs[c] = clipped;
      pSum += clipped;
    }
    const inv = pSum > 0 ? 1.0 / pSum : 0;
    for (let c = 0; c < nStates; c++) {
      const truth = c === s ? 1.0 : 0.0;
      const p = pSum > 0 ? probs[c] * inv : marginal[c];
      const d = p - truth;
      const db = marginal[c] - truth;
      brierSum += d * d;
      baseSum += db * db;
    }
  }
  if (testValid < 2 || baseSum <= 0) {
    return {
      status: "unsupported",
      reason: "insufficient_test_support",
      period,
      harmonics,
      trainLoss,
      testBrier: NaN,
      baselineBrier: NaN,
      testSkill: NaN,
      trainObserved: trainValid,
      testObserved: testValid,
    };
  }
  const testBrier = brierSum / testValid;
  const baselineBrier = baseSum / testValid;
  return {
    status: "ok",
    period,
    harmonics,
    trainLoss,
    testBrier,
    baselineBrier,
    testSkill: 1.0 - testBrier / baselineBrier,
    trainObserved: trainValid,
    testObserved: testValid,
  };
}

export function quantizeSeriesByTrainQuantiles(signal, bins, maskValid, trainEnd) {
  const trainVals = [];
  const limit = Math.min(signal.length, trainEnd);
  for (let i = 0; i < limit; i++) {
    if ((!maskValid || maskValid[i]) && Number.isFinite(signal[i])) trainVals.push(signal[i]);
  }
  trainVals.sort((a, b) => a - b);
  if (trainVals.length < bins * 2) {
    return { quantized: new Int8Array(signal.length).fill(-1), cuts: [] };
  }
  const cuts = [];
  for (let b = 1; b < bins; b++) {
    const pos = (b / bins) * (trainVals.length - 1);
    const lo = Math.floor(pos);
    const frac = pos - lo;
    const v =
      lo + 1 < trainVals.length
        ? trainVals[lo] * (1 - frac) + trainVals[lo + 1] * frac
        : trainVals[lo] || 0;
    cuts.push(v);
  }
  const out = new Int8Array(signal.length);
  for (let i = 0; i < signal.length; i++) {
    if ((maskValid && !maskValid[i]) || !Number.isFinite(signal[i])) {
      out[i] = -1;
      continue;
    }
    let bin = 0;
    while (bin < cuts.length && signal[i] >= cuts[bin]) bin++;
    out[i] = bin;
  }
  return { quantized: out, cuts };
}

function discreteTeSingle(source, target, nBins, history, delay, horizon) {
  const n = target.length;
  const start = (history - 1) * delay;
  const end = n - horizon;
  if (end <= start) return { te: NaN, validTuples: 0 };

  let pastStates = 1;
  for (let k = 0; k < history; k++) pastStates *= nBins;
  const totalCells = nBins * pastStates * nBins;
  const xyz = new Int32Array(totalCells);
  const xz = new Int32Array(nBins * pastStates);
  const yz = new Int32Array(nBins * pastStates);
  const zc = new Int32Array(pastStates);

  let valid = 0;
  for (let t = start; t < end; t++) {
    const x = source[t];
    const y = target[t + horizon];
    if (x < 0 || y < 0 || x >= nBins || y >= nBins) continue;
    let zCode = 0;
    let ok = true;
    for (let k = 0; k < history; k++) {
      const pk = target[t - k * delay];
      if (pk < 0 || pk >= nBins) {
        ok = false;
        break;
      }
      zCode = zCode * nBins + pk;
    }
    if (!ok) continue;
    valid++;
    zc[zCode]++;
    xz[x * pastStates + zCode]++;
    yz[y * pastStates + zCode]++;
    xyz[(x * pastStates + zCode) * nBins + y]++;
  }
  if (valid === 0) return { te: NaN, validTuples: 0 };

  // Collect terms in deterministic sorted value order and use Neumaier compensated summation (Codex F3)
  const terms = [];
  for (let x = 0; x < nBins; x++) {
    for (let z = 0; z < pastStates; z++) {
      const cXZ = xz[x * pastStates + z];
      if (cXZ === 0) continue;
      const cZ = zc[z];
      const base = (x * pastStates + z) * nBins;
      for (let y = 0; y < nBins; y++) {
        const cXYZ = xyz[base + y];
        if (cXYZ === 0) continue;
        const cYZ = yz[y * pastStates + z];
        terms.push((cXYZ / valid) * Math.log2((cXYZ * cZ) / (cXZ * cYZ)));
      }
    }
  }
  terms.sort((a, b) => a - b);
  let sum = 0.0;
  let comp = 0.0;
  for (let i = 0; i < terms.length; i++) {
    const t = sum + terms[i];
    if (Math.abs(sum) >= Math.abs(terms[i])) comp += sum - t + terms[i];
    else comp += terms[i] - t + sum;
    sum = t;
  }
  return { te: sum + comp, validTuples: valid };
}

function permuteRetainedBlocks(arr, blockSize, permOrder) {
  const pos = [];
  for (let i = 0; i < arr.length; i++) if (arr[i] >= 0) pos.push(i);
  const nBlocks = permOrder.length;
  const out = Int8Array.from(arr);
  for (let b = 0; b < nBlocks; b++) {
    const srcBlock = permOrder[b];
    for (let j = 0; j < blockSize; j++) {
      out[pos[b * blockSize + j]] = arr[pos[srcBlock * blockSize + j]];
    }
  }
  return out;
}

function allPermutationsK(k) {
  const res = [];
  const items = Array.from({ length: k }, (_, i) => i);
  function backtrack(first) {
    if (first === k) {
      res.push(items.slice());
      return;
    }
    for (let i = first; i < k; i++) {
      [items[first], items[i]] = [items[i], items[first]];
      backtrack(first + 1);
      [items[first], items[i]] = [items[i], items[first]];
    }
  }
  backtrack(0);
  return res;
}

export function discreteTransferEntropyWithNull(
  source,
  target,
  {
    nBins = 4,
    history = 2,
    delay = 10,
    horizons = [1, 5, 10, 20, 30, 50],
    blockSize = 400,
    surrogates = 49,
    seed = 42,
    exactMaxBlocks = 5,
  } = {}
) {
  let validCount = 0;
  for (let i = 0; i < source.length; i++) if (source[i] >= 0) validCount++;

  const maxSpan = (history - 1) * delay + Math.max(...horizons);
  const evals = horizons.map((h) => discreteTeSingle(source, target, nBins, history, delay, h));
  const observed = evals.map((e) => e.te);
  const tupleCounts = evals.map((e) => e.validTuples);
  const minTuples = Math.min(...tupleCounts);
  const finiteObs = observed.filter((v) => Number.isFinite(v));
  const obsMax = finiteObs.length ? Math.max(...finiteObs) : NaN;

  // Never silently alter requested blockSize without reporting; require >= 4 blocks & valid support (Codex F14)
  const nBlocks = blockSize > maxSpan ? Math.floor(validCount / blockSize) : 0;
  if (nBlocks < 4 || minTuples < 8 || !Number.isFinite(obsMax)) {
    return {
      status: blockSize <= maxSpan ? "block_too_small_for_window" : "insufficient_blocks",
      horizons,
      observed,
      tupleCounts,
      nullMean: horizons.map(() => NaN),
      obsMax,
      pValue: NaN,
      minimumP: NaN,
      nBlocks,
      requestedBlockSize: blockSize,
      effectiveBlockSize: blockSize,
      retainedCount: validCount,
      actualSurrogates: 0,
      isExact: false,
    };
  }

  let nullOrders = [];
  let isExact = false;
  if (nBlocks >= 4 && nBlocks <= exactMaxBlocks) {
    nullOrders = allPermutationsK(nBlocks);
    isExact = true;
  } else {
    const rng = mulberry32(seed);
    for (let s = 0; s < surrogates; s++) {
      const order = Array.from({ length: nBlocks }, (_, i) => i);
      for (let i = nBlocks - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
      }
      nullOrders.push(order);
    }
  }

  const nullCurves = horizons.map(() => []);
  const nullMaxima = [];
  for (const order of nullOrders) {
    const sx = permuteRetainedBlocks(source, blockSize, order);
    let m = -Infinity;
    for (let hi = 0; hi < horizons.length; hi++) {
      const val = discreteTeSingle(sx, target, nBins, history, delay, horizons[hi]).te;
      if (Number.isFinite(val)) {
        nullCurves[hi].push(val);
        if (val > m) m = val;
      }
    }
    if (Number.isFinite(m)) nullMaxima.push(m);
  }

  const nullMean = nullCurves.map((arr) =>
    arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : NaN
  );
  let pValue = NaN;
  let minimumP = NaN;
  if (nullMaxima.length > 0) {
    const ge = nullMaxima.filter((v) => v >= obsMax - 1e-12).length;
    if (isExact) {
      pValue = ge / nullMaxima.length;
      minimumP = 1.0 / nullMaxima.length;
    } else {
      pValue = (1 + ge) / (nullMaxima.length + 1);
      minimumP = 1.0 / (nullMaxima.length + 1);
    }
  }

  return {
    status: "ok",
    horizons,
    observed,
    tupleCounts,
    nullMean,
    obsMax,
    pValue,
    minimumP,
    nBlocks,
    requestedBlockSize: blockSize,
    effectiveBlockSize: blockSize,
    retainedCount: validCount,
    actualSurrogates: nullMaxima.length,
    isExact,
  };
}

function makeCotFromCorners(c0, c1, c2) {
  const tokens = [];
  const pushCorner = (idx, code) => {
    if (code === 1) tokens.push(`c+${idx}`);
    else if (code === 2) tokens.push(`c+${idx}`, `c+${idx}`);
    else if (code === 3) tokens.push(`c+${idx}(b++,L-)`);
  };
  pushCorner(0, c0);
  pushCorner(1, c1);
  pushCorner(2, c2);
  return { state: `B+{${tokens.join(".")}}`, corners: [c0, c1, c2] };
}

export function generateSyntheticCase(
  preset = "periodic",
  { samples = 6000, dt = 0.01, errorRate = 0.012, jitter = 0.015, seed = 42 } = {}
) {
  const rng = mulberry32(seed);
  // Build templates directly from intended corner tuples so decoded (c0, c1, c2) match 100% (fixes Codex F16)
  const baseTuples = [
    [1, 1, 1],
    [3, 2, 1],
    [2, 1, 1],
    [1, 3, 1],
    [1, 2, 1],
    [2, 2, 1],
    [3, 3, 1],
    [1, 1, 3],
    [2, 3, 1],
  ];
  let templates = baseTuples.map(([a, b, c]) => makeCotFromCorners(a, b, c));
  if (preset === "unidirectional") {
    templates = [];
    for (let c0 = 1; c0 <= 3; c0++) {
      for (let c1 = 1; c1 <= 3; c1++) {
        templates.push(makeCotFromCorners(c0, c1, 1));
      }
    }
  }

  let basePeriod = 5.14;
  let modAmp = 0.0;
  let driftScale = jitter;
  let label = "Synthetic Periodic (T≈5.14)";
  let nominalRe = 14000;
  if (preset === "subharmonic") {
    basePeriod = 6.4;
    modAmp = 0.45;
    driftScale = jitter * 1.4;
    label = "Synthetic Subharmonic 3T0 (T0≈6.40)";
    nominalRe = 15300;
  } else if (preset === "chaotic") {
    basePeriod = 6.44;
    modAmp = 0.9;
    driftScale = Math.max(0.055, jitter * 4.0);
    label = "Synthetic Phase-Drifting Multi-State";
    nominalRe = 16000;
  } else if (preset === "unidirectional") {
    basePeriod = 5.8;
    modAmp = 0.5;
    label = "Synthetic Unidirectional Corner Lag (c0 -> c1)";
    nominalRe = 15100;
  }

  const states = new Int32Array(samples);
  const energyRaw = new Float64Array(samples);
  const enstrophyRaw = new Float64Array(samples);
  let phase = 0;
  const omega = (2 * Math.PI) / basePeriod;
  const c0Hist = new Int8Array(samples);

  for (let i = 0; i < samples; i++) {
    const u1 = Math.max(1e-9, rng());
    const u2 = rng();
    const zNorm = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    phase += omega * dt + driftScale * Math.sqrt(dt) * zNorm;
    const sub = Math.sin(phase / 3.0);

    energyRaw[i] =
      0.0935 +
      0.0022 * Math.cos(phase) +
      0.0008 * Math.sin(2 * phase) +
      0.0012 * modAmp * Math.cos(phase / 3.0) +
      0.00005 * zNorm;
    enstrophyRaw[i] =
      18.3 +
      0.52 * Math.sin(phase + 0.35) +
      0.2 * Math.cos(2 * phase) +
      0.28 * modAmp * Math.sin(phase / 3.0 + 0.2) +
      0.01 * zNorm;

    if (errorRate > 0 && rng() < errorRate) {
      states[i] = -1;
      c0Hist[i] = -1;
      continue;
    }

    if (preset === "unidirectional") {
      // Genuine first-order Markov driver c0 with lag-15 directional copy to c1
      const prevC0 = i > 0 && c0Hist[i - 1] > 0 ? c0Hist[i - 1] : 1;
      const c0Val = rng() < 0.14 ? 1 + Math.floor(rng() * 3) : prevC0;
      c0Hist[i] = c0Val;
      const lagSrc = i >= 15 && c0Hist[i - 15] > 0 ? c0Hist[i - 15] : 1;
      const c1Val = rng() < 0.06 ? 1 + Math.floor(rng() * 3) : lagSrc;
      states[i] = (c0Val - 1) * 3 + (c1Val - 1);
      continue;
    }

    const wrapped = ((phase % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
    let idx = Math.floor((wrapped / (2 * Math.PI)) * 6);
    if (modAmp > 0.2 && (idx === 1 || idx === 3) && sub > 0.35 - 0.25 * modAmp) {
      // Pure 3-cycle subharmonic index (modulo 3 -> templates 6, 7, 8; fixes 12*T0 beat in Codex F16)
      idx = 6 + (Math.floor(phase / (2 * Math.PI)) % 3);
    }
    states[i] = Math.max(0, Math.min(templates.length - 1, idx));
  }

  return buildCaseFromArrays(states, templates, energyRaw, enstrophyRaw, dt, 5000.01, nominalRe, label, {
    hasObservables: true,
    hasCorners: true,
  });
}

function buildCaseFromArrays(
  states,
  templates,
  energyRaw,
  enstrophyRaw,
  dt,
  t0,
  reynolds,
  customLabel,
  { hasObservables = true, hasCorners = true } = {}
) {
  const counts = new Map();
  for (let i = 0; i < states.length; i++) {
    const s = states[i];
    if (s >= 0) counts.set(s, (counts.get(s) || 0) + 1);
  }
  const sortedOld = [...counts.keys()].sort(
    (a, b) => counts.get(b) - counts.get(a) || templates[a].state.localeCompare(templates[b].state)
  );
  const oldToNew = new Map(sortedOld.map((oldId, newId) => [oldId, newId]));
  const rle = [];
  let cur = states[0] >= 0 ? oldToNew.get(states[0]) : -1;
  let len = 1;
  for (let i = 1; i < states.length; i++) {
    const nxt = states[i] >= 0 ? oldToNew.get(states[i]) : -1;
    if (nxt === cur) len++;
    else {
      rle.push([cur, len]);
      cur = nxt;
      len = 1;
    }
  }
  rle.push([cur, len]);

  const nodes = sortedOld.map((oldId, newId) => ({
    id: newId,
    state: templates[oldId].state,
    corners: templates[oldId].corners,
    samples: counts.get(oldId),
    runs: 1,
    exposure: +(counts.get(oldId) * dt).toFixed(4),
    energy: null,
    enstrophy: null,
  }));

  return {
    reynolds,
    customLabel,
    dt,
    t0,
    n: states.length,
    nodes,
    edges: [],
    rle,
    obs_stride: 1,
    hasObservables,
    hasCorners,
    energyRaw: hasObservables ? energyRaw : new Float64Array(0),
    enstrophyRaw: hasObservables ? enstrophyRaw : new Float64Array(0),
  };
}

export function extractCornersFromLabelledCot(labelled) {
  const start = labelled.indexOf("B+{");
  if (start < 0) return null;
  let depthB = 1;
  let endB = start + 3;
  while (endB < labelled.length && depthB > 0) {
    if (labelled[endB] === "{") depthB++;
    else if (labelled[endB] === "}") depthB--;
    endB++;
  }
  if (depthB !== 0) return null;

  const corners = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const re = new RegExp(`c\\+${c}(?!\\d)`, "g");
    let count = 0;
    let hasSaddle = false;
    let m;
    while ((m = re.exec(labelled)) !== null) {
      count++;
      const cur = m.index + m[0].length;
      if (labelled[cur] === "(") {
        let depth = 1;
        let end = cur + 1;
        while (end < labelled.length && depth > 0) {
          if (labelled[end] === "(") depth++;
          else if (labelled[end] === ")") depth--;
          end++;
        }
        if (depth !== 0) return null;
        if (labelled.slice(cur, end).includes("b++")) hasSaddle = true;
      }
    }
    corners[c] = hasSaddle ? 3 : Math.min(2, count);
  }
  return corners;
}

export function annotateCotRow(cotStr, infoStr, centers = DEFAULT_CENTERS) {
  if (!cotStr || cotStr.trim().toLowerCase() === "error") return null;
  const matches = [...cotStr.matchAll(/c\+(?!\d)/g)];
  const coordMatches = [...(infoStr || "").matchAll(/([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*,\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)/g)];
  if (coordMatches.length !== matches.length) return null;

  const nearest = [];
  for (const m of coordMatches) {
    const x = parseFloat(m[1]);
    const y = parseFloat(m[2]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    const dists = centers.map(([cx, cy], idx) => ({
      idx,
      d2: (x - cx) * (x - cx) + (y - cy) * (y - cy),
    }));
    dists.sort((a, b) => a.d2 - b.d2);
    // Exact tie rejection matching Python src/lid_cavity/cot.py:68-71 (fixes Codex F21)
    if (dists.length > 1 && Math.abs(dists[0].d2 - dists[1].d2) <= 1e-8 + 1e-5 * Math.abs(dists[1].d2)) {
      return null;
    }
    nearest.push(dists[0].idx);
  }

  let idx = 0;
  const labelled = cotStr.replace(/c\+(?!\d)/g, () => `c+${nearest[idx++]}`);
  const corners = extractCornersFromLabelledCot(labelled);
  if (!corners) return null;
  return { state: labelled, corners };
}

export function parseCustomFileText(text, filename = "custom.csv") {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("#"));
  if (lines.length < 4) throw new Error("File must contain a header and at least 3 data rows.");
  const sep = lines[0].includes("\t") ? "\t" : ",";
  const splitRow = (line) => {
    if (sep === "\t") return line.split("\t").map((s) => s.trim().replace(/^"|"$/g, ""));
    const cols = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') inQuotes = !inQuotes;
      else if (ch === "," && !inQuotes) {
        cols.push(cur.trim());
        cur = "";
      } else cur += ch;
    }
    cols.push(cur.trim());
    return cols;
  };

  const header = splitRow(lines[0]).map((h) => h.toLowerCase());
  const idxTime = header.indexOf("time");
  const idxCot = header.indexOf("cot");
  const idxInfo = header.indexOf("info");
  const idxState = header.indexOf("state");
  const idxEnergy = header.indexOf("energy");
  const idxEnstrophy = header.indexOf("enstrophy");
  const idxC0 = header.indexOf("c0");
  const idxC1 = header.indexOf("c1");
  const idxC2 = header.indexOf("c2");

  const rows = lines.slice(1).map(splitRow);
  const n = rows.length;
  const times = new Float64Array(n);
  if (idxTime >= 0) {
    for (let i = 0; i < n; i++) {
      const tv = parseFloat(rows[i][idxTime]);
      if (!Number.isFinite(tv)) {
        throw new Error(`Non-finite timestamp at data row ${i + 1}.`);
      }
      times[i] = tv;
    }
    const diffs = new Float64Array(n - 1);
    for (let i = 0; i < n - 1; i++) {
      diffs[i] = times[i + 1] - times[i];
      if (diffs[i] <= 0) {
        throw new Error(`Timestamps must be strictly increasing (violation at row ${i + 2}).`);
      }
    }
    const sortedDiffs = Float64Array.from(diffs).sort();
    const medDt = sortedDiffs[Math.floor(sortedDiffs.length / 2)];
    for (let i = 0; i < n - 1; i++) {
      if (Math.abs(diffs[i] - medDt) > 1e-6 + 1e-5 * Math.abs(medDt)) {
        throw new Error(
          `Irregular timestamp spacing at row ${i + 2}: Δt=${diffs[i].toPrecision(6)} vs median Δt=${medDt.toPrecision(6)}. Do not compress gaps.`
        );
      }
    }
  } else {
    for (let i = 0; i < n; i++) times[i] = i * 0.01;
  }
  const dt = n > 1 ? times[1] - times[0] : 0.01;
  const t0 = times[0];

  const isRawCot = idxCot >= 0 && idxInfo >= 0 && idxState < 0;
  const hasExplicitCornerCols = idxC0 >= 0 && idxC1 >= 0 && idxC2 >= 0;
  let hasCorners = isRawCot || hasExplicitCornerCols;
  let inferredCotCornersAllValid = idxState >= 0 && !hasExplicitCornerCols;

  const templateMap = new Map();
  const templates = [];
  const states = new Int32Array(n);
  const energyRaw = new Float64Array(n).fill(NaN);
  const enstrophyRaw = new Float64Array(n).fill(NaN);
  let finiteEnergyCount = 0;
  let finiteEnstrophyCount = 0;

  for (let i = 0; i < n; i++) {
    const r = rows[i];
    let st = null;
    let corners = [-1, -1, -1];
    if (isRawCot) {
      const ann = annotateCotRow(r[idxCot], r[idxInfo]);
      if (ann) {
        st = ann.state;
        corners = ann.corners;
      }
    } else if (idxState >= 0) {
      const rawSt = r[idxState];
      if (rawSt && rawSt.toLowerCase() !== "nan" && rawSt.toLowerCase() !== "error") {
        st = rawSt;
        if (hasExplicitCornerCols) {
          const p0 = parseInt(r[idxC0], 10);
          const p1 = parseInt(r[idxC1], 10);
          const p2 = parseInt(r[idxC2], 10);
          corners = [
            Number.isFinite(p0) ? p0 : -1,
            Number.isFinite(p1) ? p1 : -1,
            Number.isFinite(p2) ? p2 : -1,
          ];
        } else {
          const parsedCorners = extractCornersFromLabelledCot(rawSt);
          if (parsedCorners) {
            corners = parsedCorners;
          } else {
            inferredCotCornersAllValid = false;
          }
        }
      }
    } else {
      const col = idxTime === 0 ? 1 : 0;
      const rawSt = r[col];
      if (rawSt && rawSt.toLowerCase() !== "nan" && rawSt.toLowerCase() !== "error") {
        st = rawSt;
      }
      hasCorners = false;
    }

    if (!st) {
      states[i] = -1;
    } else {
      if (!templateMap.has(st)) {
        templateMap.set(st, templates.length);
        templates.push({ state: st, corners });
      }
      states[i] = templateMap.get(st);
    }

    if (idxEnergy >= 0 && r[idxEnergy] !== "") {
      const ev = parseFloat(r[idxEnergy]);
      if (Number.isFinite(ev)) {
        energyRaw[i] = ev;
        finiteEnergyCount++;
      }
    }
    if (idxEnstrophy >= 0 && r[idxEnstrophy] !== "") {
      const zv = parseFloat(r[idxEnstrophy]);
      if (Number.isFinite(zv)) {
        enstrophyRaw[i] = zv;
        finiteEnstrophyCount++;
      }
    }
  }

  if (inferredCotCornersAllValid && templates.length > 0) hasCorners = true;
  if (templates.length < 1) {
    throw new Error("No valid topological or categorical state rows found in file.");
  }

  // Honest observable availability: never fabricate sinusoids for missing energy/enstrophy (Claude F2 / Codex F4)
  const hasObservables = idxEnergy >= 0 && finiteEnergyCount >= Math.min(16, n);
  const hasEnstrophy = idxEnstrophy >= 0 && finiteEnstrophyCount >= Math.min(16, n);

  const reMatch = filename.match(/(?:Re_?)?(\d{3,5})/i);
  const reGuess = reMatch ? parseInt(reMatch[1], 10) : 0;

  return buildCaseFromArrays(
    states,
    templates,
    hasObservables ? energyRaw : new Float64Array(0),
    hasEnstrophy ? enstrophyRaw : new Float64Array(0),
    dt,
    t0,
    reGuess,
    `Local: ${filename}`,
    {
      hasObservables,
      hasCorners,
    }
  );
}
