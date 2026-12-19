// Zero-dependency typed-array mathematical kernels for TFDA symbolic & continuous series.

export const DEFAULT_CENTERS = [
  [50.0, 0.0],
  [50.0, 50.0],
  [0.0, 50.0],
];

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
  const states = new Int16Array(n);
  let pos = 0;
  for (const [sid, len] of caseObj.rle) {
    states.fill(sid, pos, pos + len);
    pos += len;
  }
  const c0 = new Int8Array(n);
  const c1 = new Int8Array(n);
  const c2 = new Int8Array(n);
  const nodes = caseObj.nodes;
  for (let i = 0; i < n; i++) {
    const s = states[i];
    if (s < 0 || s >= nodes.length) {
      c0[i] = -1;
      c1[i] = -1;
      c2[i] = -1;
    } else {
      const cr = nodes[s].corners;
      c0[i] = cr[0] ?? 0;
      c1[i] = cr[1] ?? 0;
      c2[i] = cr[2] ?? 0;
    }
  }
  const energy = caseObj.energyRaw
    ? Float64Array.from(caseObj.energyRaw)
    : dequantizeU16(caseObj.energy);
  const enstrophy = caseObj.enstrophyRaw
    ? Float64Array.from(caseObj.enstrophyRaw)
    : dequantizeU16(caseObj.enstrophy);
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
    energy,
    enstrophy,
  };
}

export function buildTransitionGraph(unpacked, errorPolicy = "skip") {
  const { states, nodes, dt } = unpacked;
  const k = nodes.length;
  const sampleCounts = new Int32Array(k);
  const runCounts = new Int32Array(k);
  const exposure = new Float64Array(k);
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

  // Collapse into runs according to errorPolicy ("skip" bridges -1; "break" interrupts at -1)
  const edgeWeights = new Map();
  const edgeSkips = new Map();
  let prevState = -1;
  let sawErrorSincePrev = false;
  let totalTransitions = 0;
  let totalSkipTransitions = 0;

  for (let i = 0; i < states.length; i++) {
    const s = states[i];
    if (s < 0) {
      if (errorPolicy === "break") {
        prevState = -1;
        sawErrorSincePrev = false;
      } else if (prevState >= 0) {
        sawErrorSincePrev = true;
      }
      continue;
    }
    if (prevState < 0) {
      runCounts[s]++;
      prevState = s;
      sawErrorSincePrev = false;
    } else if (s === prevState) {
      sawErrorSincePrev = false;
    } else {
      runCounts[s]++;
      const key = prevState * k + s;
      edgeWeights.set(key, (edgeWeights.get(key) || 0) + 1);
      totalTransitions++;
      if (sawErrorSincePrev) {
        edgeSkips.set(key, (edgeSkips.get(key) || 0) + 1);
        totalSkipTransitions++;
      }
      prevState = s;
      sawErrorSincePrev = false;
    }
  }

  const edges = [];
  const outSum = new Float64Array(k);
  for (const [key, w] of edgeWeights.entries()) {
    const u = Math.floor(key / k);
    const v = key % k;
    const sk = edgeSkips.get(key) || 0;
    edges.push({ source: u, target: v, weight: w, skip: sk });
    outSum[u] += w;
  }
  edges.sort((a, b) => b.weight - a.weight || a.source - b.source);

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

  let condEntropy = 0;
  let activeOccWeight = 0;
  const adj = Array.from({ length: k }, () => []);
  for (const e of edges) {
    adj[e.source].push(e);
  }
  for (let u = 0; u < k; u++) {
    if (outSum[u] > 0 && sampleCounts[u] > 0) {
      let rowH = 0;
      for (const e of adj[u]) {
        const p = e.weight / outSum[u];
        rowH -= p * Math.log2(p);
      }
      condEntropy += sampleCounts[u] * rowH;
      activeOccWeight += sampleCounts[u];
    }
  }
  if (activeOccWeight > 0) condEntropy /= activeOccWeight;

  const graphNodes = nodes.map((nd, idx) => ({
    ...nd,
    samples: sampleCounts[idx],
    runs: runCounts[idx],
    exposure: exposure[idx],
  }));

  return {
    nodes: graphNodes,
    edges,
    invalidFrames,
    totalTransitions,
    totalSkipTransitions,
    occupancyEntropy: occEntropy,
    conditionalEntropy: condEntropy,
  };
}

export function symbolicRecurrenceCurve(
  states,
  nStates,
  dt,
  minPeriod = 2.0,
  maxPeriod = 40.0,
  lagStride = 2
) {
  const n = states.length;
  const low = Math.max(2, Math.ceil(minPeriod / dt - 1e-6));
  const high = Math.min(Math.floor(n / 4), Math.floor(maxPeriod / dt + 1e-6));
  if (high < low || nStates < 2) return { periods: new Float64Array(0), scores: new Float64Array(0), peaks: [] };

  const lags = [];
  for (let lag = low; lag <= high; lag += lagStride) lags.push(lag);
  const periods = new Float64Array(lags.length);
  const scores = new Float64Array(lags.length);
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
    if (validPairs < 3 * lag) {
      scores[idx] = 0;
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
  return { periods, scores, peaks };
}

export function findInteriorPeaks(xArr, yArr, maxPeaks = 5) {
  const idxList = [];
  let maxVal = 0;
  for (let i = 0; i < yArr.length; i++) if (yArr[i] > maxVal) maxVal = yArr[i];
  const floor = Math.max(1e-12, maxVal * 1e-9);
  for (let i = 1; i + 1 < yArr.length; i++) {
    if (yArr[i] > yArr[i - 1] && yArr[i] >= yArr[i + 1] && yArr[i] > floor) {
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

// In-place radix-2 Cooley-Tukey FFT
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
  if (n < 16) {
    return {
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
  const std = Math.sqrt(varSum / n) || 1.0;
  for (let i = 0; i < n; i++) z[i] /= std;

  // FFT-based standardized ACF
  const m = nextPow2(2 * n);
  const re = new Float64Array(m);
  const im = new Float64Array(m);
  re.set(z);
  fftRadix2(re, im);
  for (let i = 0; i < m; i++) {
    const p = re[i] * re[i] + im[i] * im[i];
    re[i] = p;
    im[i] = 0;
  }
  // Inverse FFT via conjugate property (inputs are real symmetric)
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

  // Hann periodogram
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

  const pBins = [];
  for (let k = half; k >= 1; k--) {
    const per = 1.0 / psdFreq[k];
    if (per >= minPeriod && per <= maxPeriod) {
      pBins.push([per, totalPower > 0 ? psdPower[k] / totalPower : 0]);
    }
  }
  const psdPeriodAxis = Float64Array.from(pBins, (d) => d[0]);
  const psdPeriodPower = Float64Array.from(pBins, (d) => d[1]);
  const psdPeaks = findInteriorPeaks(psdPeriodAxis, psdPeriodPower, 5);

  return {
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
  // Solve A * X = B via Gaussian elimination with partial pivoting (A: dim x dim, B: dim x rhsCols)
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
  const nFft = nextPow2(n);
  const half = nFft >> 1;
  const fs = 1.0 / dt;
  const freq = new Float64Array(half + 1);
  for (let k = 0; k <= half; k++) freq[k] = (k * fs) / nFft;
  const sumPower = new Float64Array(half + 1);

  const counts = new Int32Array(nStates);
  let nValid = 0;
  for (let i = 0; i < n; i++) {
    if (states[i] >= 0) {
      counts[states[i]]++;
      nValid++;
    }
  }
  if (nValid < 4 || nStates < 2) return { frequency: freq, power: sumPower };

  const hann = new Float64Array(n);
  let winNorm = 0;
  for (let i = 0; i < n; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1));
    hann[i] = w;
    winNorm += w * w;
  }

  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  for (let c = 0; c < nStates; c++) {
    if (counts[c] === 0) continue;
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
    const denom = Math.max(1e-12, winNorm * fs);
    for (let k = 0; k <= half; k++) {
      const mag2 = (re[k] * re[k] + im[k] * im[k]) / denom;
      sumPower[k] += k > 0 && k < half ? 2 * mag2 : mag2;
    }
  }
  return { frequency: freq, power: sumPower };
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
  const freq = 1.0 / period;
  if (
    nStates < 2 ||
    trainSamples < 4 * harmonics ||
    n - trainSamples < 10 ||
    freq * harmonics >= 0.5 / dt
  ) {
    return { period, harmonics, trainLoss: NaN, testBrier: NaN, baselineBrier: NaN, testSkill: 0 };
  }
  const dim = 1 + 2 * harmonics;
  const XtX = new Float64Array(dim * dim);
  const XtY = new Float64Array(dim * nStates);
  const trainCounts = new Float64Array(nStates);
  let trainValid = 0;
  const basisRow = new Float64Array(dim);
  basisRow[0] = 1.0;

  for (let i = 0; i < trainSamples; i++) {
    const s = states[i];
    if (s < 0) continue;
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
  for (let r = 0; r < dim; r++) {
    XtX[r * dim + r] += 1e-9;
    for (let c = 0; c < r; c++) XtX[r * dim + c] = XtX[c * dim + r];
  }
  if (trainValid < 4 * harmonics) {
    return { period, harmonics, trainLoss: NaN, testBrier: NaN, baselineBrier: NaN, testSkill: 0 };
  }
  const coef = solveLinearSystem(XtX, XtY, dim, nStates);
  const marginal = new Float64Array(nStates);
  for (let c = 0; c < nStates; c++) marginal[c] = trainCounts[c] / trainValid;

  let testValid = 0;
  let brierSum = 0;
  let baseSum = 0;
  const probs = new Float64Array(nStates);
  for (let i = trainSamples; i < n; i++) {
    const s = states[i];
    if (s < 0) continue;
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
  const testBrier = testValid > 0 ? brierSum / testValid : NaN;
  const baselineBrier = testValid > 0 ? baseSum / testValid : NaN;
  const testSkill = baselineBrier > 0 ? 1.0 - testBrier / baselineBrier : 0.0;
  return {
    period,
    harmonics,
    testBrier,
    baselineBrier,
    testSkill,
    trainObserved: trainValid,
    testObserved: testValid,
  };
}

export function quantizeSeriesByTrainQuantiles(signal, bins, maskValid, trainEnd) {
  const trainVals = [];
  const limit = Math.min(signal.length, trainEnd);
  for (let i = 0; i < limit; i++) {
    if (!maskValid || maskValid[i]) trainVals.push(signal[i]);
  }
  trainVals.sort((a, b) => a - b);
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
    if (maskValid && !maskValid[i]) {
      out[i] = -1;
      continue;
    }
    let bin = 0;
    while (bin < cuts.length && signal[i] >= cuts[bin]) bin++;
    out[i] = bin;
  }
  return out;
}

function discreteTeSingle(source, target, nBins, history, delay, horizon) {
  const n = target.length;
  const start = (history - 1) * delay;
  const end = n - horizon;
  if (end <= start) return { te: 0, validTuples: 0 };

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
    if (x < 0 || y < 0) continue;
    let zCode = 0;
    let ok = true;
    for (let k = 0; k < history; k++) {
      const pk = target[t - k * delay];
      if (pk < 0) {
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
  if (valid === 0) return { te: 0, validTuples: 0 };

  let bits = 0;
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
        bits += (cXYZ / valid) * Math.log2((cXYZ * cZ) / (cXZ * cYZ));
      }
    }
  }
  return { te: bits, validTuples: valid };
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

function allPermutations4() {
  const res = [];
  const items = [0, 1, 2, 3];
  function backtrack(first) {
    if (first === 4) {
      res.push(items.slice());
      return;
    }
    for (let i = first; i < 4; i++) {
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
  } = {}
) {
  let validCount = 0;
  for (let i = 0; i < source.length; i++) if (source[i] >= 0) validCount++;
  const effBlock = Math.min(blockSize, Math.max(10, Math.floor(validCount / 4)));
  const nBlocks = Math.floor(validCount / effBlock);

  const observed = horizons.map((h) => discreteTeSingle(source, target, nBins, history, delay, h).te);
  const obsMax = Math.max(...observed);

  let nullOrders = [];
  let isExact = false;
  if (nBlocks === 4) {
    nullOrders = allPermutations4();
    isExact = true;
  } else if (nBlocks >= 4) {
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
    const sx = permuteRetainedBlocks(source, effBlock, order);
    let m = -Infinity;
    for (let hi = 0; hi < horizons.length; hi++) {
      const val = discreteTeSingle(sx, target, nBins, history, delay, horizons[hi]).te;
      nullCurves[hi].push(val);
      if (val > m) m = val;
    }
    nullMaxima.push(m);
  }

  const nullMean = nullCurves.map((arr) =>
    arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0
  );
  let pValue = 1.0;
  if (nullMaxima.length > 0) {
    if (isExact) {
      const ge = nullMaxima.filter((v) => v >= obsMax - 1e-12).length;
      pValue = ge / nullMaxima.length;
    } else {
      const ge = nullMaxima.filter((v) => v >= obsMax).length;
      pValue = (1 + ge) / (nullMaxima.length + 1);
    }
  }

  return {
    horizons,
    observed,
    nullMean,
    obsMax,
    pValue,
    nBlocks,
    effectiveBlockSize: effBlock,
    isExact,
  };
}

export function generateSyntheticCase(
  preset = "periodic",
  { samples = 6000, dt = 0.01, errorRate = 0.012, jitter = 0.015, seed = 42 } = {}
) {
  const rng = mulberry32(seed);
  const templates = [
    { state: "B+{c+0.c+1.c+2}", corners: [1, 1, 1] },
    { state: "B+{c+0(b++,L-).c+1.c+1.c+2}", corners: [3, 2, 1] },
    { state: "B+{c+0.c+0.c+1.c+2}", corners: [2, 1, 1] },
    { state: "B+{c+0.c+1(b++,L-).c+2}", corners: [1, 3, 1] },
    { state: "B+{c+0.c+1.c+1.c+2}", corners: [1, 2, 1] },
    { state: "B+{c+0.c+0.c+1.c+1.c+2}", corners: [2, 2, 1] },
    { state: "B+{c+0(b++,L-).c+1(b++,L-).c+2}", corners: [3, 3, 1] },
    { state: "B+{c+0.c+1.c+2(b++,L-)}", corners: [1, 1, 3] },
    { state: "B+{c+0.c+0.c+1(b++,L-).c+2}", corners: [2, 3, 1] },
    { state: "B+{c+0(b++,L-).c+1.c+2(b++,L-)}", corners: [3, 1, 3] },
  ];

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

  const states = new Int16Array(samples);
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

    if (rng() < errorRate) {
      states[i] = -1;
      c0Hist[i] = -1;
      continue;
    }

    if (preset === "unidirectional") {
      const c0Val = rng() < 0.06 ? Math.floor(rng() * 3) + 1 : i > 0 && c0Hist[i - 1] > 0 ? c0Hist[i - 1] : 1 + (Math.floor(phase) % 3);
      c0Hist[i] = c0Val;
      const lagIdx = i >= 15 && c0Hist[i - 15] > 0 ? c0Hist[i - 15] : 1;
      const c1Val = rng() < 0.08 ? 1 + Math.floor(rng() * 3) : lagIdx;
      const mapped = ((c0Val - 1) * 3 + (c1Val - 1)) % templates.length;
      states[i] = mapped;
      continue;
    }

    const wrapped = ((phase % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
    let idx = Math.floor((wrapped / (2 * Math.PI)) * 6);
    if (modAmp > 0.2 && (idx === 1 || idx === 3) && sub > 0.35 - 0.25 * modAmp) {
      idx = 6 + (Math.floor(phase / (2 * Math.PI)) % 4);
    }
    states[i] = Math.max(0, Math.min(templates.length - 1, idx));
  }

  return buildCaseFromArrays(states, templates, energyRaw, enstrophyRaw, dt, 5000.01, nominalRe, label);
}

function buildCaseFromArrays(states, templates, energyRaw, enstrophyRaw, dt, t0, reynolds, customLabel) {
  // Remap only visited states ordered by occupancy
  const counts = new Map();
  for (let i = 0; i < states.length; i++) {
    const s = states[i];
    if (s >= 0) counts.set(s, (counts.get(s) || 0) + 1);
  }
  const sortedOld = [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a));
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
    exposure: +(counts.get(oldId) * dt).toFixed(3),
    energy: 0.0935,
    enstrophy: 18.3,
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
    energyRaw,
    enstrophyRaw,
  };
}

function annotateCotRow(cotStr, infoStr) {
  if (!cotStr || cotStr.trim().toLowerCase() === "error") return null;
  const matches = [...cotStr.matchAll(/c\+(?!\d)/g)];
  const coordMatches = [...(infoStr || "").matchAll(/([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)/g)];
  if (coordMatches.length !== matches.length) return null;
  const nearest = coordMatches.map((m) => {
    const x = parseFloat(m[1]);
    const y = parseFloat(m[2]);
    let bestC = 0;
    let bestD = Infinity;
    for (let c = 0; c < DEFAULT_CENTERS.length; c++) {
      const dx = x - DEFAULT_CENTERS[c][0];
      const dy = y - DEFAULT_CENTERS[c][1];
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD) {
        bestD = d2;
        bestC = c;
      }
    }
    return bestC;
  });
  let idx = 0;
  const labelled = cotStr.replace(/c\+(?!\d)/g, () => `c+${nearest[idx++]}`);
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
        if (labelled.slice(cur, end).includes("b++")) hasSaddle = true;
      }
    }
    corners[c] = hasSaddle ? 3 : Math.min(2, count);
  }
  return { state: labelled, corners };
}

export function parseCustomFileText(text, filename = "custom.csv") {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !l.startsWith("#"));
  if (lines.length < 10) throw new Error("File must contain a header and at least 10 data rows.");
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
  for (let i = 0; i < n; i++) {
    times[i] = idxTime >= 0 ? parseFloat(rows[i][idxTime]) : i * 0.01;
  }
  const dt = n > 1 && Number.isFinite(times[1] - times[0]) && times[1] > times[0] ? +(times[1] - times[0]).toFixed(6) : 0.01;
  const t0 = Number.isFinite(times[0]) ? times[0] : 0.0;

  const templateMap = new Map();
  const templates = [];
  const states = new Int16Array(n);
  const energyRaw = new Float64Array(n);
  const enstrophyRaw = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    const r = rows[i];
    let st = null;
    let corners = [0, 0, 0];
    if (idxCot >= 0 && idxInfo >= 0 && idxState < 0) {
      const ann = annotateCotRow(r[idxCot], r[idxInfo]);
      if (ann) {
        st = ann.state;
        corners = ann.corners;
      }
    } else if (idxState >= 0) {
      const rawSt = r[idxState];
      if (rawSt && rawSt.toLowerCase() !== "nan" && rawSt.toLowerCase() !== "error") {
        st = rawSt;
        corners = [
          idxC0 >= 0 && r[idxC0] !== "" ? parseInt(r[idxC0], 10) || 0 : 0,
          idxC1 >= 0 && r[idxC1] !== "" ? parseInt(r[idxC1], 10) || 0 : 0,
          idxC2 >= 0 && r[idxC2] !== "" ? parseInt(r[idxC2], 10) || 0 : 0,
        ];
      }
    } else {
      // Fallback: treat second column as symbolic/categorical state
      const col = idxTime === 0 ? 1 : 0;
      const rawSt = r[col];
      if (rawSt && rawSt.toLowerCase() !== "nan" && rawSt.toLowerCase() !== "error") {
        st = rawSt;
        const code = Math.abs(
          Array.from(rawSt).reduce((acc, ch) => (acc * 31 + ch.charCodeAt(0)) | 0, 0)
        );
        corners = [code % 4, Math.floor(code / 4) % 4, Math.floor(code / 16) % 4];
      }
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

    const eVal = idxEnergy >= 0 ? parseFloat(r[idxEnergy]) : NaN;
    const zVal = idxEnstrophy >= 0 ? parseFloat(r[idxEnstrophy]) : NaN;
    energyRaw[i] = Number.isFinite(eVal) ? eVal : 0.093 + 0.001 * Math.cos(i * 0.02);
    enstrophyRaw[i] = Number.isFinite(zVal) ? zVal : 18.2 + 0.2 * Math.sin(i * 0.02);
  }

  if (templates.length < 2) {
    throw new Error("Need at least two distinct valid topological/symbolic states in the file.");
  }
  return buildCaseFromArrays(
    states,
    templates,
    energyRaw,
    enstrophyRaw,
    dt,
    t0,
    0,
    `Custom: ${filename}`
  );
}
