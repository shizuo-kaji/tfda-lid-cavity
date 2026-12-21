// High-DPI HTML5 Canvas renderers for COT transition graphs (with node & directed-edge
// hit-testing), cross-Reynolds canonical union diff graphs, 25x25 Jensen-Shannon divergence
// heatmaps, cavity corner schematics (c0=TL, c1=BL, c2=BR), and scientific plots.

const CORNER_PALETTE = [
  "#007c83",
  "#176a97",
  "#c47a1c",
  "#ad4b22",
  "#4f6d7a",
  "#6b4c9a",
  "#2b8a3e",
  "#b45309",
];

export const STATE_NODE_PALETTE = [
  "#007c83",
  "#176a97",
  "#c47a1c",
  "#ad4b22",
  "#6b4c9a",
  "#2b8a3e",
  "#4f6d7a",
  "#b45309",
  "#0284c7",
  "#9333ea",
  "#15803d",
  "#be123c",
];

export function nodeRankColor(id) {
  return id >= 0 ? STATE_NODE_PALETTE[id % STATE_NODE_PALETTE.length] : "#94a3b8";
}

export function setupHiDPICanvas(canvas, cssHeight) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const rawWidth = canvas.parentElement ? canvas.parentElement.clientWidth : 0;
  const hidden = rawWidth < 20;
  const cssWidth = Math.max(64, Math.floor(rawWidth));
  if (
    canvas.width !== Math.round(cssWidth * dpr) ||
    canvas.height !== Math.round(cssHeight * dpr)
  ) {
    canvas.width = Math.round(cssWidth * dpr);
    canvas.height = Math.round(cssHeight * dpr);
    canvas.style.height = `${cssHeight}px`;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssWidth, cssHeight);
  return { ctx, width: cssWidth, height: cssHeight, hidden };
}

export function cornerColor(corners) {
  if (!corners || corners[0] < 0) return CORNER_PALETTE[0];
  const hasSaddle0 = corners[0] === 3;
  const hasSaddle1 = corners[1] === 3;
  if (hasSaddle0 && hasSaddle1) return "#ad4b22";
  if (hasSaddle0) return "#c47a1c";
  if (hasSaddle1) return "#176a97";
  if (corners[2] === 3) return "#6b4c9a";
  return CORNER_PALETTE[Math.abs(corners[0] + corners[1] * 2 + corners[2]) % 3];
}

export function computeGraphLayout(graph) {
  const n = graph.nodes.length;
  if (n === 0) return [];
  if (n === 1) return [{ x: 0.5, y: 0.5 }];

  const visited = new Uint8Array(n);
  const adj = Array.from({ length: n }, () => []);
  for (const e of graph.edges) {
    adj[e.source].push(e);
  }
  for (const list of adj) list.sort((a, b) => b.weight - a.weight);

  const cycleOrder = [];
  let cur = 0;
  while (cycleOrder.length < n) {
    if (visited[cur]) {
      cur = visited.indexOf(0);
      if (cur < 0) break;
    }
    visited[cur] = 1;
    cycleOrder.push(cur);
    const nextEdge = adj[cur].find((e) => !visited[e.target]);
    if (nextEdge) cur = nextEdge.target;
  }

  const pos = Array.from({ length: n }, () => ({ x: 0.5, y: 0.5 }));
  if (n <= 14) {
    for (let rank = 0; rank < cycleOrder.length; rank++) {
      const id = cycleOrder[rank];
      const ang = -Math.PI / 2 + (2 * Math.PI * rank) / n;
      pos[id].x = 0.5 + 0.36 * Math.cos(ang);
      pos[id].y = 0.5 + 0.36 * Math.sin(ang);
    }
  } else {
    const innerCount = Math.min(10, Math.ceil(n * 0.32));
    const innerIds = cycleOrder.filter((id) => id < innerCount);
    const outerIds = cycleOrder.filter((id) => id >= innerCount);
    innerIds.forEach((id, idx) => {
      const ang = -Math.PI / 2 + (2 * Math.PI * idx) / Math.max(1, innerIds.length);
      pos[id].x = 0.5 + 0.2 * Math.cos(ang);
      pos[id].y = 0.5 + 0.2 * Math.sin(ang);
    });
    outerIds.forEach((id, idx) => {
      const ang = -Math.PI / 2 + (2 * Math.PI * idx) / Math.max(1, outerIds.length);
      pos[id].x = 0.5 + 0.41 * Math.cos(ang);
      pos[id].y = 0.5 + 0.41 * Math.sin(ang);
    });
  }
  return pos;
}

function sampleQuadraticCurve(x0, y0, cx, cy, x1, y1) {
  const pts = [];
  for (const t of [0.22, 0.38, 0.5, 0.65, 0.8]) {
    const omt = 1 - t;
    pts.push({
      x: omt * omt * x0 + 2 * omt * t * cx + t * t * x1,
      y: omt * omt * y0 + 2 * omt * t * cy + t * t * y1,
    });
  }
  return pts;
}

export function hitTestGraph(hits, x, y) {
  if (!hits) return null;
  const nodeHits = Array.isArray(hits) ? hits : hits.nodes || [];
  for (const h of nodeHits) {
    if (Math.hypot(x - h.x, y - h.y) <= h.r) {
      return { kind: "node", id: h.id };
    }
  }
  const edgeHits = Array.isArray(hits) ? [] : hits.edges || [];
  let bestEdge = null;
  let bestDist = 9.5;
  for (const eh of edgeHits) {
    for (const pt of eh.samples) {
      const d = Math.hypot(x - pt.x, y - pt.y);
      if (d < bestDist) {
        bestDist = d;
        bestEdge = eh;
      }
    }
  }
  if (bestEdge) {
    return { kind: "edge", source: bestEdge.source, target: bestEdge.target, edge: bestEdge.edge };
  }
  return null;
}

export function drawTransitionGraph(
  canvas,
  graph,
  layout,
  {
    activeNode = -1,
    prevNode = -1,
    selectedNode = -1,
    selectedEdge = null,
    pulseProgress = -1,
    colorByNodeId = false,
    height = 340,
  } = {}
) {
  const { ctx, width, height: h, hidden } = setupHiDPICanvas(canvas, height);
  const nodes = graph.nodes;
  const n = nodes.length;
  if (hidden || n === 0) return { nodes: [], edges: [] };

  const pad = 28;
  const toScreen = (p) => ({
    x: pad + p.x * (width - 2 * pad),
    y: pad + p.y * (h - 2 * pad),
  });
  const screenPos = layout.map(toScreen);
  const totalSamples = Math.max(1, nodes.reduce((acc, nd) => acc + nd.samples, 0));
  const radii = nodes.map((nd) => {
    const frac = nd.samples / totalSamples;
    const base = n > 24 ? 5.5 : 7.5;
    const scale = n > 24 ? 17 : 22;
    return base + scale * Math.sqrt(frac);
  });

  const maxW = Math.max(1, ...graph.edges.map((e) => e.weight));
  const pairSet = new Set(graph.edges.map((e) => `${e.source}:${e.target}`));
  const edgeHits = [];

  for (const e of graph.edges) {
    const p1 = screenPos[e.source];
    const p2 = screenPos[e.target];
    if (!p1 || !p2 || e.source === e.target) continue;
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const dist = Math.hypot(dx, dy) || 1;
    const ux = dx / dist;
    const uy = dy / dist;
    const hasReverse = pairSet.has(`${e.target}:${e.source}`);
    const bend = hasReverse ? Math.min(26, dist * 0.2) : Math.min(12, dist * 0.08);
    const nx = -uy;
    const ny = ux;
    const cx = 0.5 * (p1.x + p2.x) + nx * bend;
    const cy = 0.5 * (p1.y + p2.y) + ny * bend;

    const isSelEdge =
      selectedEdge && selectedEdge.source === e.source && selectedEdge.target === e.target;
    const isLiveEdge = e.source === prevNode && e.target === activeNode;
    const isTouchSelected =
      selectedNode >= 0 && (e.source === selectedNode || e.target === selectedNode);

    ctx.save();
    if (e.skip > 0 && e.skip === e.weight && !isSelEdge) {
      ctx.setLineDash([4, 3]);
    }
    const alpha =
      isSelEdge || isLiveEdge
        ? 0.98
        : selectedEdge
          ? 0.16
          : selectedNode >= 0
            ? isTouchSelected
              ? 0.82
              : 0.14
            : 0.24 + 0.58 * Math.sqrt(e.weight / maxW);
    ctx.strokeStyle = isSelEdge
      ? "#dc2626"
      : isLiveEdge
        ? "#c2410c"
        : e.skip > 0
          ? `rgba(180, 83, 9, ${alpha.toFixed(3)})`
          : `rgba(51, 65, 85, ${alpha.toFixed(3)})`;
    ctx.lineWidth = isSelEdge ? 3.2 : isLiveEdge ? 2.8 : 0.95 + 2.5 * (e.weight / maxW);

    const startX = p1.x + ux * radii[e.source];
    const startY = p1.y + uy * radii[e.source];
    const tdx = p2.x - cx;
    const tdy = p2.y - cy;
    const tlen = Math.hypot(tdx, tdy) || 1;
    const endX = p2.x - (tdx / tlen) * (radii[e.target] + 2);
    const endY = p2.y - (tdy / tlen) * (radii[e.target] + 2);

    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.quadraticCurveTo(cx, cy, endX, endY);
    ctx.stroke();

    if (isLiveEdge && pulseProgress >= 0 && pulseProgress <= 1) {
      const t = pulseProgress;
      const omt = 1 - t;
      const px = omt * omt * startX + 2 * omt * t * cx + t * t * endX;
      const py = omt * omt * startY + 2 * omt * t * cy + t * t * endY;
      ctx.beginPath();
      ctx.arc(px, py, 6.5, 0, 2 * Math.PI);
      ctx.fillStyle = "rgba(234, 88, 12, 0.28)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(px, py, 3.6, 0, 2 * Math.PI);
      ctx.fillStyle = "#ea580c";
      ctx.fill();
    }

    const headLen = isSelEdge || isLiveEdge ? 8.5 : 6;
    const ang = Math.atan2(p2.y - cy, p2.x - cx);
    ctx.setLineDash([]);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath();
    ctx.moveTo(endX, endY);
    ctx.lineTo(endX - headLen * Math.cos(ang - 0.42), endY - headLen * Math.sin(ang - 0.42));
    ctx.lineTo(endX - headLen * Math.cos(ang + 0.42), endY - headLen * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    edgeHits.push({
      source: e.source,
      target: e.target,
      edge: e,
      samples: sampleQuadraticCurve(startX, startY, cx, cy, endX, endY),
    });
  }

  const nodeHits = [];
  for (let i = 0; i < n; i++) {
    const p = screenPos[i];
    const r = radii[i];
    const isAct = i === activeNode;
    const isSel = i === selectedNode;
    const isEdgeEnd =
      selectedEdge && (i === selectedEdge.source || i === selectedEdge.target);

    if (isAct || isEdgeEnd) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, r + 5, 0, 2 * Math.PI);
      ctx.fillStyle = isEdgeEnd ? "rgba(220, 38, 38, 0.18)" : "rgba(194, 65, 12, 0.22)";
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
    ctx.fillStyle = colorByNodeId ? nodeRankColor(nodes[i].globalId ?? i) : cornerColor(nodes[i].corners);
    ctx.fill();
    ctx.lineWidth = isAct || isSel || isEdgeEnd ? 2.6 : 1.2;
    ctx.strokeStyle = isEdgeEnd ? "#dc2626" : isAct ? "#c2410c" : isSel ? "#0f172a" : "#ffffff";
    ctx.stroke();

    if (r >= 9 || n <= 16 || isAct || isSel || isEdgeEnd) {
      ctx.fillStyle = "#ffffff";
      ctx.font = `700 ${r >= 12 ? 10.5 : 9}px "Segoe UI", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const labelIdx = nodes[i].globalId ?? i;
      ctx.fillText(`S${labelIdx}`, p.x, p.y + 0.5);
    }
    nodeHits.push({ id: i, x: p.x, y: p.y, r: Math.max(r + 4, 11) });
  }
  return { nodes: nodeHits, edges: edgeHits };
}

/**
 * Draw canonical Cross-Reynolds Union Diff Graph highlighting shared backbone transitions
 * vs. Series-A-only and Series-B-only bifurcations.
 */
export function drawUnionDiffGraph(
  canvas,
  unionDiff,
  layout,
  { selectedEdge = null, height = 340 } = {}
) {
  const { ctx, width, height: h, hidden } = setupHiDPICanvas(canvas, height);
  const nodes = unionDiff.nodes;
  const n = nodes.length;
  if (hidden || n === 0) return { nodes: [], edges: [] };

  const pad = 28;
  const screenPos = layout.map((p) => ({
    x: pad + p.x * (width - 2 * pad),
    y: pad + p.y * (h - 2 * pad),
  }));
  const totalSamples = Math.max(1, nodes.reduce((acc, nd) => acc + nd.samples, 0));
  const radii = nodes.map((nd) => {
    const frac = nd.samples / totalSamples;
    return (n > 24 ? 5.5 : 7.2) + (n > 24 ? 16 : 21) * Math.sqrt(frac);
  });

  const maxW = Math.max(1, ...unionDiff.edges.map((e) => e.weight));
  const pairSet = new Set(unionDiff.edges.map((e) => `${e.source}:${e.target}`));
  const edgeHits = [];

  for (const e of unionDiff.edges) {
    const p1 = screenPos[e.source];
    const p2 = screenPos[e.target];
    if (!p1 || !p2 || e.source === e.target) continue;
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const dist = Math.hypot(dx, dy) || 1;
    const ux = dx / dist;
    const uy = dy / dist;
    const bend = pairSet.has(`${e.target}:${e.source}`)
      ? Math.min(25, dist * 0.2)
      : Math.min(12, dist * 0.08);
    const cx = 0.5 * (p1.x + p2.x) - uy * bend;
    const cy = 0.5 * (p1.y + p2.y) + ux * bend;

    const isSel =
      selectedEdge && selectedEdge.source === e.source && selectedEdge.target === e.target;
    const alpha = isSel ? 0.98 : 0.32 + 0.58 * Math.sqrt(e.weight / maxW);

    ctx.save();
    if (e.membership === "onlyB" && !isSel) ctx.setLineDash([5, 3]);
    ctx.strokeStyle = isSel
      ? "#dc2626"
      : e.membership === "shared"
        ? `rgba(51, 65, 85, ${alpha.toFixed(3)})`
        : e.membership === "onlyA"
          ? `rgba(0, 124, 131, ${alpha.toFixed(3)})`
          : `rgba(194, 65, 12, ${alpha.toFixed(3)})`;
    ctx.lineWidth = isSel ? 3.2 : 1.0 + 2.4 * (e.weight / maxW);

    const startX = p1.x + ux * radii[e.source];
    const startY = p1.y + uy * radii[e.source];
    const tdx = p2.x - cx;
    const tdy = p2.y - cy;
    const tlen = Math.hypot(tdx, tdy) || 1;
    const endX = p2.x - (tdx / tlen) * (radii[e.target] + 2);
    const endY = p2.y - (tdy / tlen) * (radii[e.target] + 2);

    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.quadraticCurveTo(cx, cy, endX, endY);
    ctx.stroke();

    const headLen = isSel ? 8.5 : 6;
    const ang = Math.atan2(p2.y - cy, p2.x - cx);
    ctx.setLineDash([]);
    ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath();
    ctx.moveTo(endX, endY);
    ctx.lineTo(endX - headLen * Math.cos(ang - 0.42), endY - headLen * Math.sin(ang - 0.42));
    ctx.lineTo(endX - headLen * Math.cos(ang + 0.42), endY - headLen * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    edgeHits.push({
      source: e.source,
      target: e.target,
      edge: e,
      samples: sampleQuadraticCurve(startX, startY, cx, cy, endX, endY),
    });
  }

  const nodeHits = [];
  for (let i = 0; i < n; i++) {
    const nd = nodes[i];
    const p = screenPos[i];
    const r = radii[i];
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
    ctx.fillStyle =
      nd.membership === "shared"
        ? "#334155"
        : nd.membership === "onlyA"
          ? "#007c83"
          : "#c2410c";
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    if (r >= 8.5 || n <= 18) {
      ctx.fillStyle = "#ffffff";
      ctx.font = `700 ${r >= 11.5 ? 9.8 : 8.5}px "Segoe UI", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`U${i}`, p.x, p.y + 0.5);
    }
    nodeHits.push({ id: i, x: p.x, y: p.y, r: Math.max(r + 4, 11) });
  }
  return { nodes: nodeHits, edges: edgeHits };
}

/**
 * Draw 25x25 symmetric Jensen-Shannon edge-flux divergence heatmap across Reynolds numbers.
 */
export function drawJsDivergenceHeatmap(
  canvas,
  matrix,
  reList,
  { activeReA = null, activeReB = null, height = 275, lang = "en" } = {}
) {
  const { ctx, width, height: h, hidden } = setupHiDPICanvas(canvas, height);
  const n = reList.length;
  if (hidden || !matrix || n === 0) return null;

  const padL = 52;
  const padT = 18;
  const padB = 42;
  const padR = 46;
  const side = Math.max(80, Math.min(width - padL - padR, h - padT - padB));
  const x0 = padL;
  const y0 = padT;
  const cell = side / n;

  const heatColor = (v) => {
    const t = Math.max(0, Math.min(1, v));
    // Light cream (0) -> teal-blue (0.5) -> deep rust-navy (1.0)
    if (t < 0.5) {
      const s = t * 2;
      return `rgb(${Math.round(248 - 225 * s)}, ${Math.round(250 - 140 * s)}, ${Math.round(252 - 101 * s)})`;
    }
    const s = (t - 0.5) * 2;
    return `rgb(${Math.round(23 + 171 * s)}, ${Math.round(110 - 45 * s)}, ${Math.round(151 - 139 * s)})`;
  };

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      ctx.fillStyle = heatColor(matrix[r][c]);
      ctx.fillRect(x0 + c * cell, y0 + r * cell, Math.ceil(cell), Math.ceil(cell));
    }
  }

  // Highlight active (ReA, ReB) cell
  const idxA = reList.indexOf(activeReA);
  const idxB = reList.indexOf(activeReB);
  if (idxA >= 0 && idxB >= 0) {
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.6;
    ctx.strokeRect(x0 + idxB * cell, y0 + idxA * cell, cell, cell);
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(x0 + idxB * cell, y0 + idxA * cell, cell, cell);
  }

  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.strokeRect(x0, y0, side, side);

  // Sparse Reynolds axis ticks
  ctx.fillStyle = "#475569";
  ctx.font = "9.5px Consolas, monospace";
  for (let i = 0; i < n; i++) {
    if (reList[i] % 500 === 0 || i === 0 || i === n - 1) {
      const cx = x0 + (i + 0.5) * cell;
      const cy = y0 + (i + 0.5) * cell;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(`${reList[i]}`, x0 - 5, cy);
      ctx.save();
      ctx.translate(cx, y0 + side + 5);
      ctx.rotate(-Math.PI / 4);
      ctx.textAlign = "right";
      ctx.textBaseline = "top";
      ctx.fillText(`${reList[i]}`, 0, 0);
      ctx.restore();
    }
  }

  // Colorbar on right
  const cbX = x0 + side + 12;
  const cbW = 10;
  for (let py = 0; py < side; py++) {
    const val = 1 - py / side;
    ctx.fillStyle = heatColor(val);
    ctx.fillRect(cbX, y0 + py, cbW, 1.5);
  }
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(cbX, y0, cbW, side);
  ctx.fillStyle = "#475569";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("1.0", cbX + cbW + 3, y0);
  ctx.textBaseline = "middle";
  ctx.fillText("JSD", cbX + cbW + 3, y0 + side / 2);
  ctx.textBaseline = "bottom";
  ctx.fillText("0.0", cbX + cbW + 3, y0 + side);

  ctx.fillStyle = "#173b56";
  ctx.font = '700 10px "Segoe UI", sans-serif';
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(
    lang === "ja"
      ? "クリックで (Re_A, Re_B) ペアを選択"
      : "Click cell to select (Re_A, Re_B)",
    x0,
    3
  );

  return { x0, y0, side, cell, n, reList };
}

export function drawCavitySchematic(canvas, frameState, lang = "en") {
  const { ctx, width, height, hidden } = setupHiDPICanvas(canvas, 210);
  if (hidden || width < 72) return;

  // Guard narrow viewports so size is strictly >= 40 and ellipse radii are NEVER negative (fixes Codex F5)
  const showSideLegend = width >= 250;
  const size = Math.max(40, Math.min(showSideLegend ? width - 160 : width - 36, height - 42, 152));
  const x0 = 18;
  const y0 = 28;

  ctx.fillStyle = "#f1f5f9";
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1.6;
  ctx.fillRect(x0, y0, size, size);
  ctx.strokeRect(x0, y0, size, size);

  ctx.strokeStyle = "#c2410c";
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x0 + size, y0);
  ctx.stroke();

  ctx.fillStyle = "#c2410c";
  ctx.font = '600 11px "Segoe UI", sans-serif';
  ctx.textAlign = "center";
  ctx.fillText(lang === "ja" ? "上蓋駆動 U →" : "Moving lid U →", x0 + size / 2, y0 - 9);

  const cx = x0 + size * 0.53;
  const cy = y0 + size * 0.48;
  ctx.strokeStyle = "rgba(2, 132, 199, 0.48)";
  ctx.lineWidth = 1.3;
  for (const frac of [0.36, 0.24, 0.12]) {
    const rx = Math.max(2, size * frac);
    const ry = Math.max(2, size * frac * 0.92);
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0.1, 0, 2 * Math.PI);
    ctx.stroke();
  }

  // Three monitored corners: c0 = Top-Left, c1 = Bottom-Left, c2 = Bottom-Right (arXiv:2502.00664 Eq. 7)
  const cSize = Math.max(12, Math.round(size * 0.26));
  const cornerRects = [
    { idx: 0, x: x0 + 2, y: y0 + 4, name: "c0" },
    { idx: 1, x: x0 + 2, y: y0 + size - cSize - 2, name: "c1" },
    { idx: 2, x: x0 + size - cSize - 2, y: y0 + size - cSize - 2, name: "c2" },
  ];

  const corners = frameState?.corners || [-1, -1, -1];
  const codePalette = {
    "-1": { fill: "#e2e8f0", stroke: "#94a3b8", descEn: "unavailable", descJa: "未定義/欠測" },
    0: { fill: "#f8fafc", stroke: "#64748b", descEn: "0: none", descJa: "0: 渦なし" },
    1: { fill: "#bae6fd", stroke: "#0284c7", descEn: "1: single eddy", descJa: "1: 単一隅渦" },
    2: { fill: "#99f6e4", stroke: "#007c83", descEn: "2: multi-eddy", descJa: "2: 複数隅渦" },
    3: { fill: "#fed7aa", stroke: "#c2410c", descEn: "3: saddle (b++)", descJa: "3: 鞍点分岐(b++)" },
  };

  for (const cr of cornerRects) {
    const code = corners[cr.idx] ?? -1;
    const st = codePalette[code] || codePalette["-1"];
    ctx.fillStyle = st.fill;
    ctx.strokeStyle = st.stroke;
    ctx.lineWidth = 1.5;
    ctx.fillRect(cr.x, cr.y, cSize, cSize);
    ctx.strokeRect(cr.x, cr.y, cSize, cSize);

    const mcx = cr.x + cSize / 2;
    const mcy = cr.y + cSize / 2 + 4;
    if (code === 1) {
      ctx.beginPath();
      ctx.arc(mcx, mcy, cSize * 0.2, 0, 2 * Math.PI);
      ctx.stroke();
    } else if (code === 2) {
      ctx.beginPath();
      ctx.arc(mcx - cSize * 0.14, mcy, cSize * 0.13, 0, 2 * Math.PI);
      ctx.arc(mcx + cSize * 0.14, mcy, cSize * 0.13, 0, 2 * Math.PI);
      ctx.stroke();
    } else if (code === 3) {
      ctx.beginPath();
      ctx.moveTo(mcx - 5, mcy - 4);
      ctx.lineTo(mcx + 5, mcy + 4);
      ctx.moveTo(mcx + 5, mcy - 4);
      ctx.lineTo(mcx - 5, mcy + 4);
      ctx.stroke();
    }

    ctx.fillStyle = "#0f172a";
    ctx.font = "700 9.8px Consolas, monospace";
    ctx.textAlign = "left";
    ctx.fillText(`${cr.name}=${code >= 0 ? code : "–"}`, cr.x + 2, cr.y + 10);
  }

  if (!showSideLegend) return;
  const lx = x0 + size + 16;
  ctx.textAlign = "left";
  ctx.fillStyle = "#0f172a";
  ctx.font = '700 11px "Segoe UI", sans-serif';
  ctx.fillText(
    lang === "ja" ? "隅コード (c0=左上,c1=左下,c2=右下)" : "Corners (c0=TL, c1=BL, c2=BR)",
    lx,
    y0 + 8
  );

  let ly = y0 + 25;
  for (const key of [0, 1, 2, 3, -1]) {
    const item = codePalette[key];
    ctx.fillStyle = item.fill;
    ctx.strokeStyle = item.stroke;
    ctx.lineWidth = 1.2;
    ctx.fillRect(lx, ly - 9, 11, 11);
    ctx.strokeRect(lx, ly - 9, 11, 11);
    ctx.fillStyle = "#334155";
    ctx.font = '10.5px "Segoe UI", sans-serif';
    ctx.fillText(lang === "ja" ? item.descJa : item.descEn, lx + 16, ly + 1);
    ly += 18;
  }

  if (frameState && ly + 18 <= y0 + size + 10) {
    ctx.fillStyle = "#173b56";
    ctx.font = "700 10.5px Consolas, monospace";
    ctx.fillText(`t = ${frameState.time.toFixed(2)}`, lx, y0 + size - 14);
    ctx.fillStyle = frameState.nodeId >= 0 ? "#007c83" : "#b91c1c";
    ctx.fillText(
      frameState.nodeId >= 0 ? `State S${frameState.nodeId}` : "status: unresolved",
      lx,
      y0 + size + 1
    );
  }
}

export function drawTimeSeriesScrubber(canvas, unpackedA, unpackedB, cursorFrac) {
  const { ctx, width, height, hidden } = setupHiDPICanvas(canvas, 200);
  if (hidden) return null;
  const padL = 66;
  const padR = 18;
  const padT = 14;
  const padB = 26;
  const plotW = Math.max(40, width - padL - padR);
  const plotH = height - padT - padB;

  const spanA = Math.max(1e-9, (unpackedA.n - 1) * unpackedA.dt);
  const spanB = Math.max(1e-9, (unpackedB.n - 1) * unpackedB.dt);
  const sharedPhysicalAxis =
    Math.abs(unpackedA.t0 - unpackedB.t0) < 1e-3 && Math.abs(spanA - spanB) < 1e-3;
  const tMin = unpackedA.t0;
  const tMax = unpackedA.t0 + spanA;
  const xOfFrac = (f) => padL + Math.max(0, Math.min(1, f)) * plotW;

  const track1Y = padT;
  const barH = 18;
  const drawStateStrip = (unpacked, yTop, tag) => {
    const step = Math.max(1, Math.floor(unpacked.n / plotW));
    for (let px = 0; px < plotW; px++) {
      const idx = Math.min(unpacked.n - 1, Math.floor((px / plotW) * unpacked.n));
      const sid = unpacked.states[idx];
      if (sid < 0) {
        ctx.fillStyle = "#ef4444";
      } else {
        const nd = unpacked.nodes[sid];
        ctx.fillStyle = cornerColor(nd?.corners);
      }
      ctx.fillRect(padL + px, yTop, Math.ceil(step > 1 ? 1.5 : plotW / unpacked.n + 0.5), barH);
    }
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, yTop, plotW, barH);
    ctx.fillStyle = "#334155";
    ctx.font = '600 10.5px "Segoe UI", sans-serif';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(tag, padL - 7, yTop + barH / 2);
  };

  drawStateStrip(unpackedA, track1Y, "COT A");
  drawStateStrip(unpackedB, track1Y + barH + 5, "COT B");

  const eTop = track1Y + 2 * barH + 16;
  const eH = Math.max(50, plotH - (2 * barH + 16));
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(padL, eTop, plotW, eH);
  ctx.strokeStyle = "#dbe3ec";
  ctx.strokeRect(padL, eTop, plotW, eH);

  const plotNormSignal = (unpacked, color) => {
    if (!unpacked.hasObservables || !unpacked.energy.length) return false;
    const arr = unpacked.energy;
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(arr[i])) continue;
      if (arr[i] < lo) lo = arr[i];
      if (arr[i] > hi) hi = arr[i];
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return false;
    const span = hi - lo || 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    const stridePoints = Math.max(1, Math.floor(arr.length / plotW));
    let started = false;
    for (let i = 0; i < arr.length; i += stridePoints) {
      if (!Number.isFinite(arr[i])) continue;
      // Align consistently by normalized progress [0, 1] when t0/duration differ (fixes Codex F26)
      const frac = arr.length > 1 ? i / (arr.length - 1) : 0;
      const x = xOfFrac(frac);
      const y = eTop + eH - 5 - ((arr[i] - lo) / span) * (eH - 10);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    return true;
  };

  const drewA = plotNormSignal(unpackedA, "#007c83");
  const drewB = plotNormSignal(unpackedB, "#c47a1c");
  if (!drewA && !drewB) {
    ctx.fillStyle = "#64748b";
    ctx.font = '11px "Segoe UI", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("No physical energy column in selected series", padL + plotW / 2, eTop + eH / 2);
  }

  ctx.fillStyle = "#334155";
  ctx.font = '600 10.5px "Segoe UI", sans-serif';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("E(t) norm", padL - 7, eTop + eH / 2);

  ctx.fillStyle = "#475569";
  ctx.font = "10.5px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const nTicks = Math.min(8, Math.max(4, Math.floor(plotW / 115)));
  for (let k = 0; k <= nTicks; k++) {
    const frac = k / nTicks;
    const x = xOfFrac(frac);
    ctx.beginPath();
    ctx.moveTo(x, padT + plotH);
    ctx.lineTo(x, padT + plotH + 4);
    ctx.strokeStyle = "#94a3b8";
    ctx.stroke();
    const lbl = sharedPhysicalAxis
      ? (tMin + (tMax - tMin) * frac).toFixed(1)
      : `${Math.round(frac * 100)}%`;
    ctx.fillText(lbl, x, padT + plotH + 6);
  }

  const cx = xOfFrac(cursorFrac);
  ctx.strokeStyle = "#dc2626";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(cx, padT - 2);
  ctx.lineTo(cx, padT + plotH + 2);
  ctx.stroke();

  return { padL, plotW, tMin, tMax };
}

function niceTicks(minVal, maxVal, targetCount = 5) {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) return [0, 1];
  if (Math.abs(maxVal - minVal) < 1e-12) {
    return [minVal - 0.5, minVal, minVal + 0.5];
  }
  const rawStep = (maxVal - minVal) / Math.max(2, targetCount);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const residual = rawStep / mag;
  let nice = 1;
  if (residual > 5) nice = 10;
  else if (residual > 2) nice = 5;
  else if (residual > 1) nice = 2;
  const step = nice * mag;
  const start = Math.ceil((minVal - 1e-12) / step) * step;
  const ticks = [];
  for (let v = start; v <= maxVal + step * 0.05; v += step) {
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  return ticks;
}

function formatTick(val, step) {
  const absStep = Math.abs(step) || 1;
  if (absStep >= 100) return `${Math.round(val)}`;
  if (absStep >= 1) return Number.isInteger(val) ? `${val}` : val.toFixed(1);
  if (absStep >= 0.1) return val.toFixed(2);
  if (absStep >= 0.01) return val.toFixed(3);
  return val.toExponential(1);
}

export function drawScientificChart(
  canvas,
  seriesList,
  {
    height = 250,
    xLabel = "",
    yLabel = "",
    xDomain = null,
    yDomain = null,
    zeroLine = true,
    vLines = [],
    markers = [],
    highlightX = null,
    emptyMessage = "",
  } = {}
) {
  const { ctx, width, height: h, hidden } = setupHiDPICanvas(canvas, height);
  if (hidden) return null;
  const padL = 62;
  const padR = 18;
  const padT = 16;
  const padB = xLabel ? 36 : 24;
  const plotW = Math.max(40, width - padL - padR);
  const plotH = Math.max(40, h - padT - padB);

  if (emptyMessage) {
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(padL, padT, plotW, plotH);
    ctx.strokeStyle = "#cbd5e1";
    ctx.strokeRect(padL, padT, plotW, plotH);
    ctx.fillStyle = "#64748b";
    ctx.font = '600 11.5px "Segoe UI", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(emptyMessage, padL + plotW / 2, padT + plotH / 2);
    return null;
  }

  let xMin = xDomain ? xDomain[0] : Infinity;
  let xMax = xDomain ? xDomain[1] : -Infinity;
  let yMin = yDomain ? yDomain[0] : Infinity;
  let yMax = yDomain ? yDomain[1] : -Infinity;

  for (const s of seriesList) {
    if (!s.x || !s.y) continue;
    for (let i = 0; i < s.x.length; i++) {
      const xv = s.x[i];
      const yv = s.y[i];
      if (!Number.isFinite(xv) || !Number.isFinite(yv)) continue;
      if (!xDomain) {
        if (xv < xMin) xMin = xv;
        if (xv > xMax) xMax = xv;
      }
      if (xv >= xMin && xv <= xMax) {
        if (yv < yMin) yMin = yv;
        if (yv > yMax) yMax = yv;
        if (s.yLow && Number.isFinite(s.yLow[i]) && s.yLow[i] < yMin) yMin = s.yLow[i];
        if (s.yHigh && Number.isFinite(s.yHigh[i]) && s.yHigh[i] > yMax) yMax = s.yHigh[i];
      }
    }
  }
  if (!Number.isFinite(xMin) || !Number.isFinite(xMax) || xMin === xMax) {
    xMin = 0;
    xMax = 1;
  }
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    yMin = 0;
    yMax = 1;
  }
  if (!yDomain) {
    if (zeroLine && yMin > 0) yMin = 0;
    const padY = (yMax - yMin || 1) * 0.08;
    yMin -= padY * 0.5;
    yMax += padY;
  }

  const xToPx = (x) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
  const yToPx = (y) => padT + plotH - ((y - yMin) / (yMax - yMin || 1)) * plotH;

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(padL, padT, plotW, plotH);

  const maxYTicks = Math.max(3, Math.floor(plotH / 34));
  const yTicks = niceTicks(yMin, yMax, maxYTicks);
  const yStep = yTicks.length > 1 ? yTicks[1] - yTicks[0] : 1;
  ctx.font = "10.5px Consolas, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  let lastLabelPy = Infinity;
  for (const yv of yTicks) {
    const py = yToPx(yv);
    if (py < padT - 1 || py > padT + plotH + 1) continue;
    ctx.strokeStyle = "#edf2f7";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, py);
    ctx.lineTo(padL + plotW, py);
    ctx.stroke();
    if (Math.abs(py - lastLabelPy) >= 16) {
      ctx.fillStyle = "#475569";
      ctx.fillText(formatTick(yv, yStep), padL - 7, py);
      lastLabelPy = py;
    }
  }

  const maxXTicks = Math.max(4, Math.floor(plotW / 75));
  const xTicks = niceTicks(xMin, xMax, maxXTicks);
  const xStep = xTicks.length > 1 ? xTicks[1] - xTicks[0] : 1;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const xv of xTicks) {
    const px = xToPx(xv);
    if (px < padL - 1 || px > padL + plotW + 1) continue;
    ctx.strokeStyle = "#edf2f7";
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
    ctx.fillStyle = "#475569";
    ctx.fillText(formatTick(xv, xStep), px, padT + plotH + 5);
  }

  if (zeroLine && yMin <= 0 && yMax >= 0) {
    const py0 = yToPx(0);
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, py0);
    ctx.lineTo(padL + plotW, py0);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  for (const vl of vLines) {
    if (!Number.isFinite(vl.x) || vl.x < xMin || vl.x > xMax) continue;
    const px = xToPx(vl.x);
    ctx.save();
    ctx.strokeStyle = vl.color || "#c2410c";
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }

  if (highlightX !== null && highlightX >= xMin && highlightX <= xMax) {
    const px = xToPx(highlightX);
    ctx.fillStyle = "rgba(0, 124, 131, 0.10)";
    ctx.fillRect(px - 6, padT, 12, plotH);
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, plotW, plotH);
  ctx.clip();

  for (const s of seriesList) {
    if (!s.x || !s.y || !s.x.length) continue;
    if (s.yLow && s.yHigh) {
      ctx.fillStyle = s.bandColor || "rgba(0, 124, 131, 0.14)";
      ctx.beginPath();
      let bStart = false;
      for (let i = 0; i < s.x.length; i++) {
        if (!Number.isFinite(s.x[i]) || !Number.isFinite(s.yHigh[i])) continue;
        const px = xToPx(s.x[i]);
        const py = yToPx(s.yHigh[i]);
        if (!bStart) {
          ctx.moveTo(px, py);
          bStart = true;
        } else ctx.lineTo(px, py);
      }
      for (let i = s.x.length - 1; i >= 0; i--) {
        if (!Number.isFinite(s.x[i]) || !Number.isFinite(s.yLow[i])) continue;
        ctx.lineTo(xToPx(s.x[i]), yToPx(s.yLow[i]));
      }
      if (bStart) {
        ctx.closePath();
        ctx.fill();
      }
    }

    ctx.strokeStyle = s.color || "#007c83";
    ctx.lineWidth = s.width || 1.5;
    if (s.dashed) ctx.setLineDash([5, 3]);
    else ctx.setLineDash([]);
    ctx.beginPath();
    let started = false;
    const decimate = Math.max(1, Math.floor(s.x.length / (plotW * 2)));
    for (let i = 0; i < s.x.length; i += decimate) {
      if (!Number.isFinite(s.x[i]) || !Number.isFinite(s.y[i])) {
        started = false;
        continue;
      }
      const px = xToPx(s.x[i]);
      const py = yToPx(s.y[i]);
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);

    if (s.points) {
      ctx.fillStyle = s.color || "#007c83";
      for (let i = 0; i < s.x.length; i++) {
        if (!Number.isFinite(s.x[i]) || !Number.isFinite(s.y[i])) continue;
        ctx.beginPath();
        ctx.arc(xToPx(s.x[i]), yToPx(s.y[i]), s.pointRadius || 3.2, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }

  for (const mk of markers) {
    if (!Number.isFinite(mk.x) || !Number.isFinite(mk.y)) continue;
    if (mk.x < xMin || mk.x > xMax || mk.y < yMin || mk.y > yMax) continue;
    ctx.fillStyle = mk.color || "#0f172a";
    ctx.beginPath();
    ctx.arc(xToPx(mk.x), yToPx(mk.y), mk.r || 3.8, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();

  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  ctx.fillStyle = "#334155";
  ctx.font = '600 11px "Segoe UI", sans-serif';
  if (xLabel) {
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(xLabel, padL + plotW / 2, h - 3);
  }
  if (yLabel) {
    ctx.save();
    ctx.translate(13, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }

  return { padL, padT, plotW, plotH, xMin, xMax, yMin, yMax };
}
