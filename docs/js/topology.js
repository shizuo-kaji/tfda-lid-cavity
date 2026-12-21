// Persistence-simplified level-set Merge-Tree streamline topology extractor & asymptotic-decider
// Marching Squares contour generator (pure ES2022 module, zero DOM dependencies; shared by
// browser UI, Web Worker, and Node parity tests).

export const DEFAULT_CENTERS = [
  [50.0, 0.0], // c0: Top-Left (TL) — arXiv:2502.00664 Eq. (7)
  [50.0, 50.0], // c1: Bottom-Left (BL)
  [0.0, 50.0], // c2: Bottom-Right (BR)
];

export const CORNER_NAMES_EN = ["c0 (TL)", "c1 (BL)", "c2 (BR)"];
export const CORNER_NAMES_JA = ["c0 (左上)", "c1 (左下)", "c2 (右下)"];

export function toExporterCoords(x, y, scale = 64.0) {
  return [
    Math.round(scale * (1.0 - x) * 10000) / 10000,
    Math.round(scale * (1.0 - y) * 10000) / 10000,
  ];
}

export function nearestCornerIndex(x, y, centers = DEFAULT_CENTERS) {
  const [u, v] = toExporterCoords(x, y);
  let bestC = 0;
  let bestD = Infinity;
  for (let c = 0; c < centers.length; c++) {
    const dx = u - centers[c][0];
    const dy = v - centers[c][1];
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD) {
      bestD = d2;
      bestC = c;
    }
  }
  return bestC;
}

export function bilinearCellCenterValues(psi, n) {
  const m = n - 1;
  const out = new Float64Array(m * m);
  for (let j = 0; j < m; j++) {
    const r0 = j * n;
    const r1 = (j + 1) * n;
    const ro = j * m;
    for (let i = 0; i < m; i++) {
      const v00 = psi[r0 + i];
      const v10 = psi[r0 + i + 1];
      const v01 = psi[r1 + i];
      const v11 = psi[r1 + i + 1];
      const denom = v00 + v11 - v10 - v01;
      const avg = 0.25 * (v00 + v10 + v01 + v11);
      if (Math.abs(denom) > 1e-14) {
        const xi = (v00 - v01) / denom;
        const eta = (v00 - v10) / denom;
        if (xi > 0.0 && xi < 1.0 && eta > 0.0 && eta < 1.0) {
          const sad = (v00 * v11 - v10 * v01) / denom;
          const lo = Math.min(v00, v10, v01, v11);
          const hi = Math.max(v00, v10, v01, v11);
          out[ro + i] = Math.max(lo, Math.min(hi, sad));
          continue;
        }
      }
      out[ro + i] = avg;
    }
  }
  return out;
}

export function refineCriticalPoint2D(psi, n, jIn, iIn, h) {
  const j = Math.max(1, Math.min(n - 2, jIn));
  const i = Math.max(1, Math.min(n - 2, iIn));
  const rm = (j - 1) * n;
  const r0 = j * n;
  const rp = (j + 1) * n;
  const gx = 0.5 * (psi[r0 + i + 1] - psi[r0 + i - 1]);
  const gy = 0.5 * (psi[rp + i] - psi[rm + i]);
  const hxx = psi[r0 + i + 1] - 2.0 * psi[r0 + i] + psi[r0 + i - 1];
  const hyy = psi[rp + i] - 2.0 * psi[r0 + i] + psi[rm + i];
  const hxy = 0.25 * (psi[rp + i + 1] - psi[rp + i - 1] - psi[rm + i + 1] + psi[rm + i - 1]);
  const det = hxx * hyy - hxy * hxy;
  let ox = 0.0;
  let oy = 0.0;
  if (Math.abs(det) > 1e-12) {
    ox = -(hyy * gx - hxy * gy) / det;
    oy = -(-hxy * gx + hxx * gy) / det;
  } else {
    ox = Math.abs(hxx) > 1e-12 ? -gx / hxx : 0.0;
    oy = Math.abs(hyy) > 1e-12 ? -gy / hyy : 0.0;
  }
  ox = Math.max(-0.5, Math.min(0.5, ox));
  oy = Math.max(-0.5, Math.min(0.5, oy));
  const val =
    psi[r0 + i] + gx * ox + gy * oy + 0.5 * (hxx * ox * ox + 2.0 * hxy * ox * oy + hyy * oy * oy);
  return { x: (i + ox) * h, y: (j + oy) * h, val, det };
}

function serializePositiveTree(node, cornerIdx = null) {
  const prefix = cornerIdx !== null ? `c+${cornerIdx}` : "c+";
  if (node.type === "leaf") return prefix;
  const extra = node.children.slice(1);
  const innerParts = extra.map((child) => {
    if (child.type === "leaf") return "L-";
    const sub = serializePositiveTree(child, null);
    return "L-" + sub.slice(2);
  });
  return `${prefix}(b++,${innerParts.join(",")})`;
}

function superlevelMergeTree(
  psi,
  centersVal,
  n,
  { baseFloor, persistenceTau, separatrixFloor, excludeTopRight }
) {
  const m = n - 1;
  const h = 1.0 / m;
  const nGrid = n * n;
  const totalVerts = nGrid + m * m;
  const vals = new Float64Array(totalVerts);
  vals.set(psi, 0);
  vals.set(centersVal, nGrid);

  const activeList = [];
  for (let j = 1; j < n - 1; j++) {
    const y = j * h;
    const row = j * n;
    for (let i = 1; i < n - 1; i++) {
      const x = i * h;
      if (excludeTopRight && x > 0.78 && y > 0.78) continue;
      const v = row + i;
      if (vals[v] > baseFloor) activeList.push(v);
    }
  }
  for (let cj = 0; cj < m; cj++) {
    const yc = (cj + 0.5) * h;
    const cRow = nGrid + cj * m;
    for (let ci = 0; ci < m; ci++) {
      const xc = (ci + 0.5) * h;
      if (excludeTopRight && xc > 0.78 && yc > 0.78) continue;
      const cIdx = cRow + ci;
      if (vals[cIdx] > baseFloor) activeList.push(cIdx);
    }
  }
  if (!activeList.length) return { components: [], pairs: [] };

  activeList.sort((a, b) => vals[b] - vals[a] || a - b);

  const parent = new Int32Array(totalVerts).fill(-1);
  const compElder = new Int32Array(totalVerts).fill(-1);
  const compBirth = new Float64Array(totalVerts);
  const compTree = new Map();
  const compPeaks = new Map();
  const compSaddles = new Map();
  const pairs = [];

  const find = (u0) => {
    let root = u0;
    while (parent[root] !== root) root = parent[root];
    let u = u0;
    while (parent[u] !== root) {
      const nxt = parent[u];
      parent[u] = root;
      u = nxt;
    }
    return root;
  };

  const vertexXY = (v) => {
    if (v < nGrid) {
      const vj = Math.floor(v / n);
      const vi = v % n;
      if (vj >= 1 && vj <= n - 2 && vi >= 1 && vi <= n - 2) {
        const ref = refineCriticalPoint2D(psi, n, vj, vi, h);
        return { x: ref.x, y: ref.y, val: Math.max(vals[v], ref.val) };
      }
      return { x: vi * h, y: vj * h, val: vals[v] };
    }
    const rel = v - nGrid;
    const cj = Math.floor(rel / m);
    const ci = rel % m;
    return { x: (ci + 0.5) * h, y: (cj + 0.5) * h, val: vals[v] };
  };

  const saddleXY = (v) => {
    if (v < nGrid) {
      const vj = Math.floor(v / n);
      const vi = v % n;
      if (vj >= 1 && vj <= n - 2 && vi >= 1 && vi <= n - 2) {
        const ref = refineCriticalPoint2D(psi, n, vj, vi, h);
        if (ref.det < 0) {
          const clamped = Math.max(
            separatrixFloor,
            Math.min(vals[v] + Math.abs(vals[v]) * 0.2, ref.val)
          );
          return { x: ref.x, y: ref.y, val: clamped };
        }
      }
      return { x: vi * h, y: vj * h, val: vals[v] };
    }
    const rel = v - nGrid;
    const cj = Math.floor(rel / m);
    const ci = rel % m;
    const v00 = psi[cj * n + ci];
    const v10 = psi[cj * n + ci + 1];
    const v01 = psi[(cj + 1) * n + ci];
    const v11 = psi[(cj + 1) * n + ci + 1];
    const denom = v00 + v11 - v10 - v01;
    if (Math.abs(denom) > 1e-14) {
      const xi = (v00 - v01) / denom;
      const eta = (v00 - v10) / denom;
      if (xi > 0.0 && xi < 1.0 && eta > 0.0 && eta < 1.0) {
        return { x: (ci + xi) * h, y: (cj + eta) * h, val: vals[v] };
      }
    }
    return { x: (ci + 0.5) * h, y: (cj + 0.5) * h, val: vals[v] };
  };

  const ensureTree = (root, floorLevel) => {
    const existing = compTree.get(root);
    if (existing) return existing;
    if (compBirth[root] - floorLevel >= persistenceTau) {
      const pt = vertexXY(compElder[root]);
      const pk = { x: pt.x, y: pt.y, psi: pt.val };
      compPeaks.set(root, [pk]);
      const node = { type: "leaf", peak: pk };
      compTree.set(root, node);
      return node;
    }
    return null;
  };

  const pushNeighborRoot = (nb, list) => {
    if (parent[nb] >= 0) {
      const r = find(nb);
      if (!list.includes(r)) list.push(r);
    }
  };

  for (let idx = 0; idx < activeList.length; idx++) {
    const v = activeList[idx];
    const hv = vals[v];
    const nbrRoots = [];
    if (v < nGrid) {
      const vj = Math.floor(v / n);
      const vi = v % n;
      if (vj > 0) pushNeighborRoot(v - n, nbrRoots);
      if (vj + 1 < n) pushNeighborRoot(v + n, nbrRoots);
      if (vi > 0) pushNeighborRoot(v - 1, nbrRoots);
      if (vi + 1 < n) pushNeighborRoot(v + 1, nbrRoots);
      for (let dj = -1; dj <= 0; dj++) {
        const cj = vj + dj;
        if (cj >= 0 && cj < m) {
          for (let di = -1; di <= 0; di++) {
            const ci = vi + di;
            if (ci >= 0 && ci < m) pushNeighborRoot(nGrid + cj * m + ci, nbrRoots);
          }
        }
      }
    } else {
      const rel = v - nGrid;
      const cj = Math.floor(rel / m);
      const ci = rel % m;
      pushNeighborRoot(cj * n + ci, nbrRoots);
      pushNeighborRoot(cj * n + ci + 1, nbrRoots);
      pushNeighborRoot((cj + 1) * n + ci, nbrRoots);
      pushNeighborRoot((cj + 1) * n + ci + 1, nbrRoots);
    }

    if (nbrRoots.length === 0) {
      parent[v] = v;
      compElder[v] = v;
      compBirth[v] = hv;
      compPeaks.set(v, []);
      compSaddles.set(v, []);
    } else if (nbrRoots.length === 1) {
      parent[v] = nbrRoots[0];
    } else {
      nbrRoots.sort((a, b) => compBirth[b] - compBirth[a] || compElder[a] - compElder[b]);
      const rElder = nbrRoots[0];
      parent[v] = rElder;
      const sadPt = saddleXY(v);
      let minBirth = Infinity;
      for (const r of nbrRoots) if (compBirth[r] < minBirth) minBirth = compBirth[r];
      const sval = Math.min(sadPt.val, minBirth);

      const persistingBranches = [];
      let elderTree = hv >= separatrixFloor ? ensureTree(rElder, hv) : null;

      for (let k = 1; k < nbrRoots.length; k++) {
        const rYoung = nbrRoots[k];
        const bYoung = compBirth[rYoung];
        const pers = Math.max(0.0, bYoung - hv);
        const bPt = vertexXY(compElder[rYoung]);
        const survived = pers >= persistenceTau && hv >= separatrixFloor;
        if (pers > 1e-7) {
          pairs.push({
            birth: +bYoung.toFixed(7),
            death: +hv.toFixed(7),
            persistence: +pers.toFixed(7),
            kind: "internal_saddle",
            survived,
            x: +bPt.x.toFixed(5),
            y: +bPt.y.toFixed(5),
            sx: +sadPt.x.toFixed(5),
            sy: +sadPt.y.toFixed(5),
          });
        }
        const youngTree =
          hv >= separatrixFloor ? ensureTree(rYoung, hv) : compTree.get(rYoung) || null;
        if (hv >= separatrixFloor && youngTree && elderTree) {
          persistingBranches.push(youngTree);
          compPeaks.get(rElder).push(...(compPeaks.get(rYoung) || []));
          compSaddles.get(rElder).push(...(compSaddles.get(rYoung) || []));
        } else if (youngTree && !elderTree) {
          compTree.set(rElder, youngTree);
          elderTree = youngTree;
          compPeaks.get(rElder).push(...(compPeaks.get(rYoung) || []));
          compSaddles.get(rElder).push(...(compSaddles.get(rYoung) || []));
        }
        parent[rYoung] = rElder;
      }

      if (persistingBranches.length > 0 && elderTree) {
        const sadEntry = { x: sadPt.x, y: sadPt.y, psi: sval };
        compSaddles.get(rElder).push(sadEntry);
        compTree.set(rElder, {
          type: "saddle",
          saddle: sadEntry,
          children: [elderTree, ...persistingBranches],
        });
      }
    }
  }

  const finalRootSet = new Set();
  for (let i = 0; i < activeList.length; i++) finalRootSet.add(find(activeList[i]));
  const finalRoots = [...finalRootSet].sort((a, b) => a - b);

  const components = [];
  for (const root of finalRoots) {
    const bRoot = compBirth[root];
    const persRoot = Math.max(0.0, bRoot - separatrixFloor);
    const bPt = vertexXY(compElder[root]);
    const survived = persRoot >= persistenceTau && bRoot >= separatrixFloor;
    if (persRoot > 1e-7) {
      pairs.push({
        birth: +bRoot.toFixed(7),
        death: +separatrixFloor.toFixed(7),
        persistence: +persRoot.toFixed(7),
        kind: "corner_eddy",
        survived,
        x: +bPt.x.toFixed(5),
        y: +bPt.y.toFixed(5),
        sx: +bPt.x.toFixed(5),
        sy: +bPt.y.toFixed(5),
      });
    }
    if (!survived) continue;
    const treeNode = ensureTree(root, separatrixFloor);
    if (!treeNode) continue;
    components.push({
      birth: bPt.val,
      mainXY: [bPt.x, bPt.y],
      tree: treeNode,
      peaks: compPeaks.get(root) || [],
      saddles: compSaddles.get(root) || [],
    });
  }
  components.sort((a, b) => b.birth - a.birth);
  return { components, pairs };
}

export function extractFlowTopology(
  psi,
  n,
  { psiThreshold = 2e-5, persistenceTau = null, centers = DEFAULT_CENTERS } = {}
) {
  const tau = persistenceTau === null ? Math.max(psiThreshold, 1e-5) : persistenceTau;
  const sepFloor = psiThreshold > 0 ? Math.min(psiThreshold, tau) : 0.0;
  const h = 1.0 / (n - 1);
  const centersVal = bilinearCellCenterValues(psi, n);

  // 1. Primary clockwise vortex (minimum of psi < 0)
  let minVal = Infinity;
  let minI = Math.floor(n / 2);
  let minJ = Math.floor(n / 2);
  for (let j = 1; j < n - 1; j++) {
    const row = j * n;
    for (let i = 1; i < n - 1; i++) {
      const v = psi[row + i];
      if (v < minVal) {
        minVal = v;
        minI = i;
        minJ = j;
      }
    }
  }
  const refCore = refineCriticalPoint2D(psi, n, minJ, minI, h);
  const primary = { x: refCore.x, y: refCore.y, psi: Math.min(minVal, refCore.val) };

  const negPsi = new Float64Array(psi.length);
  for (let i = 0; i < psi.length; i++) negPsi[i] = -psi[i];
  const negCenters = new Float64Array(centersVal.length);
  for (let i = 0; i < centersVal.length; i++) negCenters[i] = -centersVal[i];

  const coreTau = Math.max(tau * 5.0, 5e-4);
  const { components: coreComps, pairs: negPairsRaw } = superlevelMergeTree(
    negPsi,
    negCenters,
    n,
    {
      baseFloor: 0.0,
      persistenceTau: coreTau,
      separatrixFloor: 0.0,
      excludeTopRight: false,
    }
  );
  const persistencePairs = [];
  for (const np of negPairsRaw) {
    if (np.persistence >= Math.max(tau, 1e-4)) {
      persistencePairs.push({
        ...np,
        kind: np.kind === "corner_eddy" ? "primary_core" : "core_split",
      });
    }
  }

  // 2. Counter-rotating corner separation zones & figure-eight saddles (psi > sepFloor)
  const { components: posComps, pairs: posPairs } = superlevelMergeTree(psi, centersVal, n, {
    baseFloor: sepFloor,
    persistenceTau: tau,
    separatrixFloor: sepFloor,
    excludeTopRight: true,
  });
  persistencePairs.push(...posPairs);

  const tokensRaw = [];
  const ellipticCenters = [];
  const saddlePoints = [];
  const cornerHasSaddle = [false, false, false];
  const cornerCounts = [0, 0, 0];

  for (const comp of posComps) {
    const [mx, my] = comp.mainXY;
    const cIdx = nearestCornerIndex(mx, my, centers);
    for (const pk of comp.peaks) {
      ellipticCenters.push({ x: pk.x, y: pk.y, psi: pk.psi, corner: cIdx });
    }
    for (const sd of comp.saddles) {
      saddlePoints.push({ x: sd.x, y: sd.y, psi: sd.psi, corner: cIdx });
    }
    const rawTok = serializePositiveTree(comp.tree, null);
    const annTok = serializePositiveTree(comp.tree, cIdx);
    const expXY = toExporterCoords(mx, my);
    tokensRaw.push({
      corner: cIdx,
      rawTok,
      annTok,
      expXY,
      branch: { ...comp.tree, corner: cIdx },
    });
    if (comp.saddles.length > 0) cornerHasSaddle[cIdx] = true;
    cornerCounts[cIdx]++;
  }

  tokensRaw.sort(
    (a, b) =>
      a.corner - b.corner ||
      a.rawTok.localeCompare(b.rawTok) ||
      a.expXY[0] - b.expXY[0] ||
      a.expXY[1] - b.expXY[1]
  );

  const rawCot = `B+{${tokensRaw.map((t) => t.rawTok).join(".")}}`;
  const cot = `B+{${tokensRaw.map((t) => t.annTok).join(".")}}`;
  const info =
    "[" + tokensRaw.map((t) => `(${t.expXY[0].toFixed(3)}, ${t.expXY[1].toFixed(3)})`).join(", ") + "]";
  const corners = [0, 1, 2].map((c) => (cornerHasSaddle[c] ? 3 : Math.min(2, cornerCounts[c])));

  persistencePairs.sort((a, b) => b.persistence - a.persistence);
  let totalPersistence = 0;
  for (const p of persistencePairs) {
    if (p.survived && p.kind !== "primary_core") totalPersistence += p.persistence;
  }

  return {
    cot,
    rawCot,
    info,
    corners,
    primary,
    ellipticCenters,
    saddlePoints,
    persistencePairs: persistencePairs.slice(0, 24),
    totalPersistence: +totalPersistence.toFixed(7),
    tree: {
      root: "B+",
      primary: { ...primary, coreComponents: coreComps.length },
      tau,
      branches: tokensRaw.map((t) => t.branch),
    },
  };
}

/**
 * Bilinear Marching Squares iso-contour segment generator with exact asymptotic decider
 * Q = (v00 - level)*(v11 - level) - (v10 - level)*(v01 - level) for ambiguous saddle cells (5 & 10).
 * Sign-invariant: marchingSquaresSegments(psi, n, c) === marchingSquaresSegments(-psi, n, -c).
 */
export function marchingSquaresSegments(field, n, level) {
  const segs = [];
  const invN = 1.0 / (n - 1);
  const interp = (a, b) => {
    const d = b - a;
    if (Math.abs(d) < 1e-15) return 0.5;
    return Math.max(0.0, Math.min(1.0, -a / d));
  };

  for (let j = 0; j < n - 1; j++) {
    const r0 = j * n;
    const r1 = (j + 1) * n;
    for (let i = 0; i < n - 1; i++) {
      const a00 = field[r0 + i] - level;
      const a10 = field[r0 + i + 1] - level;
      const a11 = field[r1 + i + 1] - level;
      const a01 = field[r1 + i] - level;
      const idx =
        (a00 >= 0 ? 1 : 0) | (a10 >= 0 ? 2 : 0) | (a11 >= 0 ? 4 : 0) | (a01 >= 0 ? 8 : 0);
      if (idx === 0 || idx === 15) continue;

      const edgePt = (e) => {
        if (e === 0) return [(i + interp(a00, a10)) * invN, j * invN];
        if (e === 1) return [(i + 1) * invN, (j + interp(a10, a11)) * invN];
        if (e === 2) return [(i + interp(a01, a11)) * invN, (j + 1) * invN];
        return [i * invN, (j + interp(a00, a01)) * invN];
      };

      if (idx === 5 || idx === 10) {
        const q = a00 * a11 - a10 * a01;
        if (Math.abs(q) <= 1e-15) {
          const denom = a00 + a11 - a10 - a01;
          const sx = (i + (Math.abs(denom) > 1e-15 ? (a00 - a01) / denom : 0.5)) * invN;
          const sy = (j + (Math.abs(denom) > 1e-15 ? (a00 - a10) / denom : 0.5)) * invN;
          for (let e = 0; e < 4; e++) {
            const p = edgePt(e);
            segs.push(p[0], p[1], sx, sy);
          }
        } else {
          const pairs = q > 0 ? [0, 1, 2, 3] : [0, 3, 1, 2];
          for (let k = 0; k < 4; k += 2) {
            const p1 = edgePt(pairs[k]);
            const p2 = edgePt(pairs[k + 1]);
            segs.push(p1[0], p1[1], p2[0], p2[1]);
          }
        }
        continue;
      }

      let pairs;
      switch (idx) {
        case 1:
        case 14:
          pairs = [3, 0];
          break;
        case 2:
        case 13:
          pairs = [0, 1];
          break;
        case 3:
        case 12:
          pairs = [3, 1];
          break;
        case 4:
        case 11:
          pairs = [1, 2];
          break;
        case 6:
        case 9:
          pairs = [0, 2];
          break;
        case 7:
        case 8:
          pairs = [3, 2];
          break;
        default:
          pairs = [];
      }
      if (pairs.length === 2) {
        const p1 = edgePt(pairs[0]);
        const p2 = edgePt(pairs[1]);
        segs.push(p1[0], p1[1], p2[0], p2[1]);
      }
    }
  }
  return segs;
}
