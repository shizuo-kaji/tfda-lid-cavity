export const I18N = {
  en: {
    siteTitle: "Topological Flow Data Analysis for Lid-Driven Cavity Transient Flows",
    siteSubtitle:
      "Fluid Simulation, Persistence Merge-Tree COT & Transition Graph Companion for Sakajo, Matsumoto, Kaji, Yokoyama & Uda (arXiv:2502.00664)",
    btnLang: "日本語 / EN",
    tabSim: "1. Integrated Simulation & COT Transition",
    tabGraph: "2. 25-Re Graph Diff & Regime Atlas",
    tabPeriod: "3. Symbolic Recurrence & Harmonic Diagnostics",
    tabDependence: "4. Predictive Information & Custom Data",
    tabReference: "5. Methodology & Citation",

    // Tab 1
    lblSimRe: "Reynolds Number Re:",
    lblSimTau: "Persistence τ:",
    lblSimGrid: "Grid:",
    lblSimField: "Background Field:",
    optFieldVort: "Vorticity ω(x, y)",
    optFieldPsi: "Streamfunction ψ(x, y)",
    optFieldSpeed: "Speed |u(x, y)|",
    lblShowStream: "Streamlines",
    lblShowPart: "Tracers",
    lblShowCrit: "Critical Points",
    btnSimPause: "Pause",
    btnSimPlay: "Resume Live",
    btnSimSpinup: "Spin-Up & Perturb",
    btnSimFf: "Fast-Forward +10t",
    btnSimReset: "Start from Rest",
    btnSimDownloadTsv: "Download TSV",
    btnSimExport: "Analyze Run in Tabs 2–4 →",
    hdrSimCanvas: "2D Cavity Flow Field (ψ–ω SSP-RK3 / IMEX) & Streamline Critical Points",
    hdrSimLiveGraph:
      "Live COT State Transition Graph G = (V, E) (Click Node OR Directed Edge to Inspect)",
    hdrSimNodeCard: "Node / Transition Edge Inspector — Streamlines & Event Response",
    btnRestoreNode: "Jump Live Flow to This Node",
    hdrSimTree: "Merge-Tree COT Hierarchy",
    hdrSimPers: "Streamfunction Persistence Diagram",
    hdrSimTimeline:
      "Synchronized COT Barcode S(t), Energy E(t), Enstrophy Z(t) & Persistence P(t) (Drag or ←/→ Keys to Rewind Flow & Graph)",
    noteSimDisclaimer:
      "Streamline topology is extracted via a stellar-bilinear level-set Merge Tree with tunable persistence threshold τ (corners c0=TL, c1=BL, c2=BR per arXiv:2502.00664 Eq. 7). Points crossing the τ-band in the Persistence Diagram correspond directly to topological bifurcations in the COT Transition Graph. Click any node OR directed arc (or use the keyboard buttons below the graph) to inspect before/after flow fields and ΔE(τ) responses; drag the timeline to rewind both the 2D fluid field and the cumulative graph.",

    // Tab 2
    lblCaseA: "Primary Series (A):",
    lblCaseB: "Comparison Series (B):",
    lblGraphView: "Graph View:",
    optViewSide: "Side-by-Side (A vs. B)",
    optViewUnion: "Canonical Union Diff (A ∪ B)",
    lblErrorPolicy: "Error Policy:",
    optSkip: "skip (bridge unresolved, track skips)",
    optBreak: "break (interrupt runs at error)",
    btnPlay: "Play",
    btnPause: "Pause",
    lblSpeed: "Speed:",
    lblTimeScrub: "Progress / Time:",

    hdrGraphA: "COT Transition Graph — Series A (Click Node or Edge)",
    hdrGraphB: "COT Transition Graph — Series B (Click Node or Edge)",
    hdrUnionGraph: "Canonical Union Transition Diff Graph G(A ∪ B) — Shared vs. Exclusive Bifurcations",
    hdrDnsEdgeCard: "Selected Directed Transition S_u → S_v — Event Occurrences & ΔE(τ), ΔZ(τ) Response",
    hdrCavityA: "2D Cavity Corner Topology — Series A (c0=TL, c1=BL, c2=BR)",
    hdrCavityB: "2D Cavity Corner Topology — Series B (c0=TL, c1=BL, c2=BR)",
    hdrScrubber:
      "Synchronized Symbolic COT Strip & Global Kinetic Energy E(t) (Drag or ←/→ Keys to Scrub)",
    hdrJsHeatmap: "25-Reynolds Jensen–Shannon Edge-Flux Divergence Matrix (Click Cell)",
    hdrMarkovMem: "Topological Branching H₁ vs. Order-2 Non-Markov Phase Memory ΔH = H₁ − H₂",
    hdrDwellSurv: "Per-State Dwell-Time Survival Curves P(dwell ≥ τ) — Series A",
    hdrStateTable: "Topological States & Occupancy Table — Series A (Click or Enter to Inspect)",

    mStates: "COT States |V|",
    mEdges: "Directed Edges |E|",
    mTrans: "Transitions",
    mSkips: "Skip-Bridged",
    mOccH: "Occupancy H (bits)",
    mCondH: "Jump H₁ (bits)",
    mMemGain: "Memory ΔH (bits)",

    // Tab 3
    lblPeriodRe: "Inspect Series:",
    lblMaxLag: "Max Period Search:",
    lblHarmonics: "Fourier Harmonics H:",
    lblTrainSplit: "Training Prefix:",
    hdrAcrossRe:
      "Held-Out Harmonic Phase Skill S_H & Carrier Recurrence R_φ Across 25 Reynolds Numbers (Click Point)",
    hdrRecurrenceCurve: "Chance-Corrected Symbolic Recurrence R_ℓ (All Integer Lags)",
    hdrAcfCurve: "Standardized Global Kinetic Energy Autocorrelation C_ℓ",
    hdrMatchedSpectra:
      "Matched Normalized Spectra: COT Indicator Sum, Energy PSD & Availability Window",
    hdrHarmonicLive: "Training-Only Carrier Estimation & Held-Out Phase-Template Evaluation",
    notePeriod:
      "Carrier T₀ is estimated and sub-bin refined exclusively on the training prefix before scoring on the untouched suffix. Highest recurrence peaks can select subharmonic multiples m·T₀ (e.g., Re=14250 at 3T₀≈15.46, Re=15000 at 2T₀≈12.77).",

    // Tab 4
    lblTeRe: "Series:",
    lblTeMode: "Observable Pair:",
    optCorners: "Corner Categories (c0=TL ↔ c1=BL)",
    optQuant3: "Quantized Energy ↔ Enstrophy (3 bins)",
    optQuant4: "Quantized Energy ↔ Enstrophy (4 bins)",
    optQuant6: "Quantized Energy ↔ Enstrophy (6 bins)",
    lblTeHistory: "History k:",
    lblTeDelay: "Delay τ (samples):",
    lblTeBlock: "Block Size:",
    btnRecomputeTe: "Recompute TE & Null",
    hdrLiveTe: "Live Discrete Transfer Entropy & Retained-Block Permutation Null",
    hdrPrecompComparison:
      "Validated 6-Re Study Summary: Corner Categorical Brier Gain vs. Global Strict-Exclusion CCM",
    hdrCustomData: "Client-Side Synthetic Regime Generator & Local File Parser (.tsv / .csv / .gz)",
    lblSynthPreset: "Synthetic Regime:",
    btnLoadSynth: "Generate & Load into TFDA Tabs",
    btnBrowseFile: "Choose Local File (.tsv / .csv / .gz)",
    dropPrompt:
      "Drag & drop a local COT .tsv, *_frames.csv, .txt, or .gz file here — 100% client-side, no fabricated missing columns",
    noteDependence:
      "Observational prediction gain and Transfer Entropy measure conditional predictive information relative to a declared block-exchangeability null (exact 4!/5! or Monte Carlo), not direct physical forcing. Files without energy or corner columns disable only those panels instead of substituting synthetic signals.",

    // Tab 5
    hdrScheme: "End-to-End TFDA Computational Scheme",
    hdrEquations: "Core Mathematical Definitions",
    hdrCliQuick: "Python Package, Fluid Simulator & Reproducible CLI Quickstart",
    hdrCitation: "Verified Citation & Acknowledgments",
    btnCopyBib: "Copy BibTeX",
    copiedBib: "Copied!",
  },
  ja: {
    siteTitle: "Lid-Driven Cavity 遷移流のトポロジカル流体データ解析 (TFDA)",
    siteSubtitle:
      "流体シミュレーション×パーシステンス Merge-Tree COT・状態遷移統合可視化 — Sakajo, Matsumoto, Kaji, Yokoyama & Uda (arXiv:2502.00664)",
    btnLang: "EN / 日本語",
    tabSim: "1. 流体シミュレーション×COT遷移統合可視化",
    tabGraph: "2. 全25条件ユニオン差分グラフ＆レジーム地図",
    tabPeriod: "3. 記号再帰一致率と高調波周期診断",
    tabDependence: "4. 条件付き予測情報とローカルデータ解析",
    tabReference: "5. 手法概要・スキーム図・引用情報",

    // Tab 1
    lblSimRe: "Reynolds 数 Re:",
    lblSimTau: "パーシステンス閾値 τ:",
    lblSimGrid: "格子解像度:",
    lblSimField: "背景スカラー場:",
    optFieldVort: "渦度 ω(x, y)",
    optFieldPsi: "流れ関数 ψ(x, y)",
    optFieldSpeed: "流速絶対値 |u(x, y)|",
    lblShowStream: "等 ψ 流線",
    lblShowPart: "トレーサ粒子",
    lblShowCrit: "臨界点・隅領域",
    btnSimPause: "一時停止",
    btnSimPlay: "ライブ再開",
    btnSimSpinup: "発達流スピンアップ＆摂動",
    btnSimFf: "高速早送り +10t",
    btnSimReset: "静止状態から開始",
    btnSimDownloadTsv: "TSV 出力",
    btnSimExport: "記録軌道をタブ 2–4 で解析 →",
    hdrSimCanvas: "2次元キャビティ流体場（ψ–ω SSP-RK3 / IMEX）と流線臨界点",
    hdrSimLiveGraph:
      "リアルタイム COT 状態遷移グラフ G = (V, E)（ノードまたは有向辺クリックで詳細解析）",
    hdrSimNodeCard: "ノード／有向遷移エッジ解析 — 前後流線と物理量イベント応答",
    btnRestoreNode: "このノードの流体場へジャンプ",
    hdrSimTree: "瞬時 Merge-Tree COT 階層木",
    hdrSimPers: "流関数パーシステンス図 (ψ_sad, ψ_ext)",
    hdrSimTimeline:
      "同期 COT バーコード S(t)・E(t)・Z(t)・総パーシステンス P(t)（ドラッグまたは ←/→ キーで流場とグラフを同時巻戻し）",
    noteSimDisclaimer:
      "双線形鞍点判定と整合するレベル集合 Merge Tree とパーシステンス閾値 τ により流線トポロジー（隅番号 c0=左上, c1=左下, c2=右下：arXiv:2502.00664 式(7)準拠）を抽出します。左下パーシステンス図で点が τ バンドを越える瞬間が、右の遷移グラフの分岐遷移 S_u → S_v に対応します。ノードまたは有向辺をクリックすると遷移前後の流線と ΔE(τ) 応答を確認でき、下部タイムラインで流体場と累積グラフの成長過程を同時に巻き戻せます。",

    // Tab 2
    lblCaseA: "主系列 (A):",
    lblCaseB: "比較系列 (B):",
    lblGraphView: "表示形式:",
    optViewSide: "並列比較 (A vs. B)",
    optViewUnion: "共通状態ユニオン差分グラフ (A ∪ B)",
    lblErrorPolicy: "COT 欠測方針:",
    optSkip: "skip（前後有効状態を接続・回数記録）",
    optBreak: "break（欠測で run を分割）",
    btnPlay: "再生",
    btnPause: "一時停止",
    lblSpeed: "再生速度:",
    lblTimeScrub: "進行度／時刻:",

    hdrGraphA: "COT 状態遷移グラフ — 系列 A（ノード／有向辺クリック対応）",
    hdrGraphB: "COT 状態遷移グラフ — 系列 B（ノード／有向辺クリック対応）",
    hdrUnionGraph: "共通状態ユニオン遷移差分グラフ G(A ∪ B) — 共通骨格と固有分岐の可視化",
    hdrDnsEdgeCard: "選択された有向遷移 S_u → S_v — 発生時刻ジャンプと ΔE(τ), ΔZ(τ) 応答",
    hdrCavityA: "2次元キャビティ隅トポロジー — 系列 A (c0=左上, c1=左下, c2=右下)",
    hdrCavityB: "2次元キャビティ隅トポロジー — 系列 B (c0=左上, c1=左下, c2=右下)",
    hdrScrubber:
      "同期 COT 状態バーコードと全領域運動エネルギー E(t)（ドラッグまたは ←/→ キーで時刻移動）",
    hdrJsHeatmap: "全 25 条件のエッジフラックス Jensen–Shannon 距離行列（セルクリックで比較）",
    hdrMarkovMem: "ジャンプ鎖 1 次分岐 H₁ と 2 次非マルコフ位相記憶利得 ΔH = H₁ − H₂",
    hdrDwellSurv: "状態別滞在時間（Dwell-Time）生存関数 P(dwell ≥ τ) — 系列 A",
    hdrStateTable: "COT トポロジー状態・占有率一覧 — 系列 A（クリックまたは Enter で選択）",

    mStates: "COT 状態数 |V|",
    mEdges: "有向辺数 |E|",
    mTrans: "総遷移数",
    mSkips: "skip 経由遷移",
    mOccH: "占有エントロピー (bits)",
    mCondH: "遷移分岐 H₁ (bits)",
    mMemGain: "2次記憶 ΔH (bits)",

    // Tab 3
    lblPeriodRe: "解析対象の系列:",
    lblMaxLag: "最大探索周期:",
    lblHarmonics: "高調波次数 H:",
    lblTrainSplit: "前半学習割合:",
    hdrAcrossRe:
      "全 25 Reynolds 数にわたる後半予測 Brier skill S_H と搬送周期再帰一致率 R_φ（点クリックで選択）",
    hdrRecurrenceCurve: "偶然一致補正付き記号再帰一致率 R_ℓ（全整数ラグ厳密評価）",
    hdrAcfCurve: "標準化運動エネルギー自己相関関数 C_ℓ",
    hdrMatchedSpectra:
      "同一区間正規化スペクトル比較：COT 指示変数パワー和・運動エネルギー PSD・観測マスク窓",
    hdrHarmonicLive: "前半学習区間のみからの搬送周期推定と後半保持評価（リークなし）",
    notePeriod:
      "搬送周期候補 T₀ は学習プレフィックスのみからスペクトル推定・サブビン精密化され、未参照の後半データで評価されます。最大再帰ピークは基本周期の整数倍 m·T₀ を選び得ます（例：Re=14250 で 3T₀≈15.46、Re=15000 で 2T₀≈12.77）。",

    // Tab 4
    lblTeRe: "対象系列:",
    lblTeMode: "観測量ペア:",
    optCorners: "隅トポロジー状態 (c0=左上 ↔ c1=左下)",
    optQuant3: "分位点離散化 Energy ↔ Enstrophy (3 ビン)",
    optQuant4: "分位点離散化 Energy ↔ Enstrophy (4 ビン)",
    optQuant6: "分位点離散化 Energy ↔ Enstrophy (6 ビン)",
    lblTeHistory: "履歴長 k:",
    lblTeDelay: "遅延間隔 τ (点):",
    lblTeBlock: "ブロック長:",
    btnRecomputeTe: "TE・帰無分布を再計算",
    hdrLiveTe: "離散 Transfer Entropy と有効観測ブロック置換帰無検定（ブラウザ内計算）",
    hdrPrecompComparison: "検証済み 6 条件サマリ：隅カテゴリ追加 Brier 改善量 vs. 全領域厳密時間除外 CCM",
    hdrCustomData: "合成レジーム生成器 & ローカルファイル読み込み (.tsv / .csv / .gz・完全クライアント側処理)",
    lblSynthPreset: "合成データ種別:",
    btnLoadSynth: "生成して TFDA 解析タブに読み込む",
    btnBrowseFile: "ローカルファイルを選択 (.tsv / .csv / .gz)",
    dropPrompt:
      "手元の COT .tsv、*_frames.csv、.txt、または .gz ファイルをここにドロップ（物理量欠損時に人工信号を補完しません）",
    noteDependence:
      "追加 Brier 改善や Transfer Entropy は指定したブロック交換可能性の帰無仮説（厳密 4!/5! 列挙またはモンテカルロ）に対する条件付き予測情報です。energy 列や隅コード列を持たないファイルでは人工データを生成せず、該当パネルのみ明示的に無効化します。",

    // Tab 5
    hdrScheme: "TFDA エンドツーエンド解析スキーム",
    hdrEquations: "主要診断統計量の定義",
    hdrCliQuick: "Python パッケージ・流体シミュレータ・一括再現 CLI クイックスタート",
    hdrCitation: "引用情報（Citation）と謝辞",
    btnCopyBib: "BibTeX をコピー",
    copiedBib: "コピー完了",
  },
};

export function applyTranslations(lang) {
  const dict = I18N[lang] || I18N.en;
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key] !== undefined) {
      el.textContent = dict[key];
    }
  });
}
