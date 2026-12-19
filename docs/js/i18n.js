export const I18N = {
  en: {
    siteTitle: "Topological Flow Data Analysis for Lid-Driven Cavity Transient Flows",
    siteSubtitle:
      "Integrated Fluid Simulation, COT Transition Graph & Companion Code for Sakajo, Matsumoto, Kaji, Yokoyama & Uda (arXiv:2502.00664)",
    btnLang: "日本語 / EN",
    tabSim: "1. Integrated Simulation & COT Transition",
    tabGraph: "2. Paper DNS 25-Re Graph Comparison",
    tabPeriod: "3. Symbolic Recurrence & Harmonic Diagnostics",
    tabDependence: "4. Predictive Information & Custom Data",
    tabReference: "5. Methodology & Citation",

    // Tab 1: Integrated Fluid Simulation + COT Transition Graph
    lblSimRe: "Reynolds Number Re:",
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
    btnSimReset: "Start from Rest",
    btnSimExport: "Analyze Run in Recurrence & TE Tabs →",
    hdrSimCanvas: "2D Cavity Flow Field (ψ–ω Navier–Stokes) & Streamline Critical Points",
    hdrSimLiveGraph: "Live COT State Transition Graph G = (V, E) (Click Node to Inspect / Restore Flow)",
    hdrSimNodeCard: "Inspected Graph Node — Representative 2D Streamline Pattern",
    btnRestoreNode: "Jump Live Flow to This Node",
    hdrSimTree: "Instantaneous Planar COT Tree",
    hdrSimTimeline:
      "Synchronized COT State-Transition Barcode S(t) & Observables E(t), Z(t) (Click/Drag to Rewind Flow & Graph)",
    noteSimDisclaimer:
      "As the 2D cavity flow evolves or responds to mouse vortex impulses on the left, each topological streamline pattern B+{...} dynamically forms a node S_k in the Transition Graph on the right, and topological bifurcations animate as directed transitions S_u → S_v. Click any graph node to view its saved 2D flow field or jump the solver to that state; drag the bottom timeline to rewind both the 2D flow field and graph state.",

    // Tab 2: Paper DNS 25-Re Graph Comparison
    lblCaseA: "Primary Series (A):",
    lblCaseB: "Comparison Series (B):",
    lblErrorPolicy: "Error Policy:",
    optSkip: "skip (bridge unresolved, track skips)",
    optBreak: "break (interrupt runs at error)",
    btnPlay: "Play",
    btnPause: "Pause",
    lblSpeed: "Speed:",
    lblTimeScrub: "Physical Time:",

    hdrGraphA: "COT Transition Graph — Series A",
    hdrGraphB: "COT Transition Graph — Series B",
    hdrCavityA: "2D Cavity Corner Topology — Series A",
    hdrCavityB: "2D Cavity Corner Topology — Series B",
    hdrScrubber: "Synchronized Symbolic COT Strip & Global Kinetic Energy E(t) (Click/Drag to Scrub)",
    hdrStateTable: "Topological States & Occupancy Table (Click Row or Node to Inspect)",

    mStates: "COT States |V|",
    mEdges: "Directed Edges |E|",
    mTrans: "Transitions",
    mSkips: "Skip-Bridged",
    mOccH: "Occupancy H (bits)",
    mCondH: "Transition H (bits)",

    // Tab 3: Period
    lblPeriodRe: "Inspect Series:",
    lblMaxLag: "Max Period Search:",
    lblHarmonics: "Fourier Harmonics H:",
    lblTrainSplit: "Training Prefix:",
    hdrAcrossRe:
      "Held-Out Harmonic Phase Skill S_H & Carrier Recurrence R_φ Across 25 Reynolds Numbers (Click Point)",
    hdrRecurrenceCurve: "Chance-Corrected Symbolic Recurrence R_ℓ (Exact Location-Labelled COT)",
    hdrAcfCurve: "Standardized Global Kinetic Energy Autocorrelation C_ℓ",
    hdrMatchedSpectra: "Matched Normalized Spectra: COT One-Hot Indicator Sum vs. Global Energy PSD",
    hdrHarmonicLive: "Live Held-Out Harmonic Phase-Template Evaluation",
    notePeriod:
      "Highest recurrence peaks can select integer multiples m·T₀ (e.g., Re=14250 at 3T₀≈15.46, Re=15000 at 2T₀≈12.77). Comparing short carrier templates S_H with recurrence R_φ separates short oscillatory persistence from degradation of exact symbolic sequence repetition.",

    // Tab 4: Dependence
    lblTeRe: "Series:",
    lblTeMode: "Observable Pair:",
    optCorners: "Corner Categories (c0 ↔ c1)",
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
    dropPrompt:
      "Drag & drop a local COT .tsv, *_frames.csv, .txt, or .gz file here (or click to browse) — 100% client-side, no upload",
    noteDependence:
      "Observational prediction gain and Transfer Entropy measure conditional predictive information relative to a specified block-exchangeability null, not direct physical forcing. Global energy/enstrophy CCM does not substitute for local corner variables.",

    // Tab 5: Reference
    hdrScheme: "End-to-End TFDA Computational Scheme",
    hdrEquations: "Core Mathematical Definitions",
    hdrCliQuick: "Python Package, Fluid Simulator & CLI Quickstart",
    hdrCitation: "Verified Citation & Acknowledgments",
    btnCopyBib: "Copy BibTeX",
    copiedBib: "Copied!",
  },
  ja: {
    siteTitle: "Lid-Driven Cavity 遷移流のトポロジカル流体データ解析 (TFDA)",
    siteSubtitle:
      "流体シミュレーション×COT状態遷移統合可視化・論文付属コード — Sakajo, Matsumoto, Kaji, Yokoyama & Uda (arXiv:2502.00664)",
    btnLang: "EN / 日本語",
    tabSim: "1. 流体シミュレーション×COT遷移統合可視化",
    tabGraph: "2. 論文DNS全25条件の遷移グラフ比較",
    tabPeriod: "3. 記号再帰一致率と高調波周期診断",
    tabDependence: "4. 条件付き予測情報とローカルデータ解析",
    tabReference: "5. 手法概要・スキーム図・引用情報",

    // Tab 1: Integrated Fluid Simulation + COT Transition Graph
    lblSimRe: "Reynolds 数 Re:",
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
    btnSimReset: "静止状態から開始",
    btnSimExport: "記録軌道を周期・TE診断タブで解析 →",
    hdrSimCanvas: "2次元キャビティ流体場（ψ–ω Navier–Stokes）と流線臨界点",
    hdrSimLiveGraph: "リアルタイム COT 状態遷移グラフ G = (V, E)（ノードクリックで流線確認・状態復元）",
    hdrSimNodeCard: "選択ノードの代表 2次元流線パターン",
    btnRestoreNode: "このノードの流体場へジャンプ",
    hdrSimTree: "瞬時流線の平面 COT ツリー",
    hdrSimTimeline:
      "同期 COT 状態遷移バーコード S(t) と物理量 E(t), Z(t)（クリック/ドラッグで流体場と遷移グラフを同時巻き戻し）",
    noteSimDisclaimer:
      "左の2次元キャビティ流の時間発展やマウスによる渦インパルス注入に連動し、抽出された流線トポロジー B+{...} が右の遷移グラフのノード S_k としてリアルタイムに生成・成長し、鞍点分裂や渦合体が有向辺 S_u → S_v 上の遷移パルスとして可視化されます。任意のノードをクリックすると代表流線場を確認・復元でき、下部タイムラインをドラッグすると流体場とグラフ状態を同時に巻き戻せます。",

    // Tab 2: Paper DNS 25-Re Graph Comparison
    lblCaseA: "主系列 (A):",
    lblCaseB: "比較系列 (B):",
    lblErrorPolicy: "COT 欠測方針:",
    optSkip: "skip（前後有効状態を接続・回数記録）",
    optBreak: "break（欠測で run を分割）",
    btnPlay: "再生",
    btnPause: "一時停止",
    lblSpeed: "再生速度:",
    lblTimeScrub: "物理時刻:",

    hdrGraphA: "COT 状態遷移グラフ — 系列 A",
    hdrGraphB: "COT 状態遷移グラフ — 系列 B",
    hdrCavityA: "2次元キャビティ隅トポロジー — 系列 A",
    hdrCavityB: "2次元キャビティ隅トポロジー — 系列 B",
    hdrScrubber: "同期 COT 状態バーコードと全領域運動エネルギー E(t)（クリック・ドラッグで時刻移動）",
    hdrStateTable: "COT トポロジー状態・占有率一覧（行またはノードをクリックで詳細表示）",

    mStates: "COT 状態数 |V|",
    mEdges: "有向辺数 |E|",
    mTrans: "総遷移数",
    mSkips: "skip 経由遷移",
    mOccH: "占有エントロピー (bits)",
    mCondH: "条件付き遷移 H (bits)",

    // Tab 3: Period
    lblPeriodRe: "解析対象の系列:",
    lblMaxLag: "最大探索周期:",
    lblHarmonics: "高調波次数 H:",
    lblTrainSplit: "前半学習割合:",
    hdrAcrossRe:
      "全 25 Reynolds 数にわたる後半予測 Brier skill S_H と搬送周期再帰一致率 R_φ（点クリックで選択）",
    hdrRecurrenceCurve: "偶然一致補正付き記号再帰一致率 R_ℓ（位置ラベル付き完全 COT）",
    hdrAcfCurve: "標準化運動エネルギー自己相関関数 C_ℓ",
    hdrMatchedSpectra: "同一区間正規化スペクトル比較：COT 指示変数パワー和 vs. 運動エネルギー PSD",
    hdrHarmonicLive: "前半学習・後半保持評価による高調波位相回帰診断（リアルタイム再計算）",
    notePeriod:
      "最大の再帰ピークは基本周期の整数倍 m·T₀ を選び得ます（例：Re=14250 で 3T₀≈15.46、Re=15000 で 2T₀≈12.77）。短い周期成分の後半予測 skill S_H と同周期での再帰一致率 R_φ を併記することで、短周期振動の維持と COT 列の反復崩れを分離して観察できます。",

    // Tab 4: Dependence
    lblTeRe: "対象系列:",
    lblTeMode: "観測量ペア:",
    optCorners: "隅トポロジー状態 (c0 ↔ c1)",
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
    dropPrompt:
      "手元の COT .tsv、*_frames.csv、.txt、または .gz ファイルをここにドロップ（またはクリックして選択）— 外部送信なし",
    noteDependence:
      "追加 Brier 改善や Transfer Entropy は指定したブロック交換可能性の帰無仮説に対する条件付き予測情報であり、隅間の直接的な物理的因果機構を単独で確定するものではありません。また全領域 energy/enstrophy の CCM は局所隅領域の連続量を代替しません。",

    // Tab 5: Reference
    hdrScheme: "TFDA エンドツーエンド解析スキーム",
    hdrEquations: "主要診断統計量の定義",
    hdrCliQuick: "Python パッケージ・流体シミュレータ・CLI クイックスタート",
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
