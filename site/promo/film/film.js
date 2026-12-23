/* YoYo 宣传片 — Swiss Editorial Kinetic Blueprint (1080p @ 30fps, deterministic seek).
 * Act I  (s01-s04): Obsidian Entropy — duplicated scripts, red diff fractures, x4 stamp.
 * Pivot  (s05)    : Deconstruct -> Crystallize into Warm Ivory Architectural Paper.
 * Act II (s06-s10): Living Rectified-Flow SVG field, LazyRegistry + detach pulse,
 *                   live 6x10 matrix from assets/data.json, registry monoliths, compose blueprint.
 * Act III(s11-s13): Obsidian 5-Gate Rail + 258 completion ring, 5-rung qualification stair,
 *                   fail-closed boundary, and signature outro. */
(() => {
  const { camPath, L, DEFS } = S25;
  const stage = document.getElementById("stage");
  const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
  const outExpo = (x) => { x = clamp(x); return x === 1 ? 1 : 1 - Math.pow(2, -10 * x); };
  const inOutCubic = (x) => { x = clamp(x); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
  const outBack = (x) => { x = clamp(x); const c = 1.70158; return 1 + (c + 1) * Math.pow(x - 1, 3) + c * Math.pow(x - 1, 2); };
  const mix = (a, b, k) => a + (b - a) * clamp(k);
  const FPS = 30;

  let D, T, SHOTS;

  const fit = () => {
    const k = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
    stage.style.transform = `scale(${k})`;
    stage.style.transformOrigin = "0 0";
  };
  fit();
  window.addEventListener("resize", fit);

  const beat = (id) => T.beats.find((b) => b.id === id);
  const span = (id) => { const b = beat(id); return [b.start, b.end]; };
  const cue = (id, word) => {
    const b = beat(id);
    if (!b) return 0;
    if (!word) return b.start;
    const i = b.text.indexOf(word);
    return i < 0 ? b.start : (b.chars[i] ? b.chars[i][1] : b.start);
  };

  const dots = () => '<span class="dots"><i style="background:#e06c75"></i><i style="background:#f0a93b"></i><i style="background:#4fd1b0"></i></span>';
  const win = (x, y, w, h, title, body, opts = {}) => {
    const cls = opts.ivory ? "win-ivory" : "win";
    const dim = opts.dim ? "filter:brightness(.55) saturate(.6);" : "";
    return `<div class="${cls}" style="left:${x}px;top:${y}px;width:${w}px;height:${h}px;${dim}opacity:${opts.o ?? 1}">
      <div class="win-head">${dots()}<span>${title}</span></div>
      <div class="code-body" style="font-size:${opts.fs || 19}px;line-height:${opts.lh || 36}px">${body}</div>
    </div>`;
  };
  const codeLine = (n, text, hl = "", indent = 0) =>
    `<div class="line ${hl ? "hl-" + hl : ""}" style="padding-left:${18 + indent * 24}px"><span class="ln">${n}</span><span>${text}</span></div>`;

  const bgDark = (c, cp) => L(c, cp, 0.28, '<div class="worldgrid-dark"></div>', { mb: false });
  const bgIvory = (c, cp) => L(c, cp, 0.28, '<div class="worldgrid-ivory"></div>', { mb: false });
  const layer = (c, cp, z, html, o = {}) => L(c, cp, z, html, o);
  const cam = camPath;

  const SCRIPTS = ["train_sft.py", "train_dpo.py", "train_rl.py", "train_distill.py"];
  const SHARED_BLOCKS = ["load_model(cfg)", "add_noise(x0, t)", "ode_step(x, v, dt)", "lr_schedule(step)", "fsdp_wrap(model)"];

  // s01: Obsidian — Every new paper adds another duplicated training script
  function s01(t) {
    const [a] = span("s01");
    const c = cam(t, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 4.0, to: { x: 990, y: 525, s: 1.05 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 4.0, to: { x: 990, y: 525, s: 1.05 } }], 0.02);
    const items = [
      ["legacy_repo/", 0, "#647085"],
      ["├── train_sft.py", 0.35, "#eef2f7"],
      ["├── train_dpo.py", 0.85, "#f0a93b"],
      ["├── train_rl.py", 1.35, "#e06c75"],
      ["├── train_distill.py", 1.85, "#e06c75"],
      ["└── train_next_paper.py  # 复制第 5 份", 2.45, "#98a4b8"],
    ];
    const rows = items.map(([label, dt, col], idx) => {
      const k = outExpo((t - a - dt) / 0.45);
      return `<div style="display:flex;align-items:center;gap:14px;padding:10px 28px;opacity:${k};transform:translateX(${mix(-26, 0, k)}px);color:${col};font:600 ${idx ? 28 : 22}px var(--mono)">${label}</div>`;
    }).join("");
    const treeWin = `<div class="win" style="left:210px;top:170px;width:960px;height:600px">
      <div class="win-head">${dots()}<span>explorer · repo/</span></div>
      <div style="padding:28px 16px">${rows}</div></div>`;
    const counterK = outExpo((t - a - 1.2) / 0.6);
    const countNum = Math.min(5, 1 + Math.floor(Math.max(0, t - a - 0.3) / 0.55));
    const rightCard = `<div style="position:absolute;left:1250px;top:240px;opacity:${counterK}">
      <div style="font:700 18px var(--mono);color:var(--red);letter-spacing:.12em">SCRIPT ENTROPY</div>
      <div style="font:700 190px/.95 var(--num);color:var(--dark-fg);margin-top:8px">0${countNum}</div>
      <div style="font:600 26px var(--han);color:var(--dark-muted)">套平行训练脚本</div>
    </div>`;
    return { theme: "act-dark", html: bgDark(c, cp) + layer(c, cp, 1, treeWin + rightCard) };
  }

  // s02: Four duplicated scripts side-by-side
  function s02(t) {
    const [a] = span("s02");
    const moves = [{ t: a, d: 1.5, to: { s: 0.92 } }, { t: a + 1.8, d: 1.6, to: { s: 0.97 } }];
    const c = cam(t, { x: 960, y: 540, s: 1.04, t: a }, moves, 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 1.04, t: a }, moves, 0.02);
    const cols = SCRIPTS.map((name, i) => {
      const k = outExpo((t - a - i * 0.14) / 0.5);
      const x = 96 + i * 442;
      const body = SHARED_BLOCKS.map((ln, li) => codeLine(li + 1, ln, li < 3 ? "amber" : "")).join("");
      return `<div style="position:absolute;left:${x}px;top:${mix(260, 175, k)}px;opacity:${k}">${win(0, 0, 410, 560, name, body, { fs: 18, lh: 56 })}</div>`;
    }).join("");
    const badgeK = outExpo((t - a - 1.3) / 0.5);
    const badge = `<div style="position:absolute;left:960px;top:790px;transform:translateX(-50%);opacity:${badgeK};font:600 28px var(--han);color:var(--amber)">五块核心逻辑，一字不差地复制了四遍</div>`;
    return { theme: "act-dark", html: bgDark(c, cp) + layer(c, cp, 1, cols + badge) };
  }

  // s03: Same formula, four drifted spellings
  function s03(t) {
    const [a] = span("s03");
    const moves = [{ t: a, d: 3.0, to: { x: 945, s: 1.03 } }, { t: a + 3.2, d: 3.0, to: { x: 975, s: 1.0 } }];
    const c = cam(t, { x: 960, y: 540, s: 1.0, t: a }, moves, 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 1.0, t: a }, moves, 0.02);
    const variants = [
      "x_t = (1 - t) * x0 + t * noise",
      "xt = (1 - t) * clean + t * eps",
      "noisy = (1 - t) * lat + t * z",
      "x_t = lerp(x0, noise, t)",
    ];
    const cols = SCRIPTS.map((name, i) => {
      const scanK = clamp((t - a - 0.35 - i * 0.45) / 0.5);
      const body = codeLine(1, "def add_noise(x0, noise, t):") +
        codeLine(2, variants[i], scanK > 0.2 ? "red" : "") +
        codeLine(3, "    return x_t");
      return `<div style="position:absolute;left:${96 + i * 442}px;top:210px">${win(0, 0, 410, 320, name, body, { fs: 16, lh: 52 })}</div>`;
    }).join("");
    const k = outExpo((t - a - 1.2) / 0.6);
    const note = `<div style="position:absolute;left:960px;top:630px;transform:translateX(-50%);opacity:${k};padding:14px 34px;border-radius:999px;background:#e06c751f;border:1px solid #e06c7555;font:700 32px var(--han);color:var(--red)">四个名字，同一个加噪公式</div>`;
    return { theme: "act-dark", html: bgDark(c, cp) + layer(c, cp, 1, cols + note) };
  }

  // s04: Fix one formula -> patch four times -> x4 kinetic stamp
  function s04(t) {
    const [a] = span("s04");
    const stampT = a + 3.1;
    const shake = t >= stampT && t < stampT + 0.35 ? Math.sin((t - stampT) * 70) * (1 - (t - stampT) / 0.35) * 10 : 0;
    const c = cam(t, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 5.5, to: { y: 515 + shake, s: 1.05 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 5.5, to: { y: 515, s: 1.05 } }], 0.02);
    const cols = SCRIPTS.map((name, i) => {
      const done = t >= a + 0.6 + i * 0.65;
      const missed = i === 3 && !done;
      const body = codeLine(1, "def add_noise(x0, noise, t):") +
        codeLine(2, "x_t = (1 - t) * x0 + t * noise", done ? "amber" : "red") +
        codeLine(3, "    return x_t");
      const badge = done
        ? `<span style="position:absolute;right:16px;bottom:16px;padding:4px 12px;border-radius:8px;background:#0e6e5d28;border:1px solid #4fd1b044;font:700 16px var(--mono);color:var(--teal-bright)">✓ PATCHED</span>`
        : `<span style="position:absolute;right:16px;bottom:16px;padding:4px 12px;border-radius:8px;background:#e06c7524;border:1px solid #e06c7555;font:700 16px var(--mono);color:var(--red)">${missed ? "MISSED!" : "STALE"}</span>`;
      return `<div style="position:absolute;left:${96 + i * 442}px;top:215px;width:410px;height:310px">${win(0, 0, 410, 310, name, body, { fs: 16, lh: 50, dim: !done })}${badge}</div>`;
    }).join("");
    const k = outBack((t - stampT) / 0.45);
    const stamp = t >= stampT
      ? `<div style="position:absolute;left:960px;top:610px;transform:translateX(-50%) scale(${mix(1.7, 1, k)});opacity:${clamp((t - stampT) / 0.18)};font:700 164px/.9 var(--num);color:var(--red);text-shadow:0 18px 50px #000c">×4</div>` +
        `<div style="position:absolute;left:960px;top:772px;transform:translateX(-50%);opacity:${clamp((t - stampT - 0.15) / 0.25)};font:700 28px var(--han);color:var(--dark-muted)">漏改一个，实验就白跑</div>`
      : "";
    return { theme: "act-dark", html: bgDark(c, cp) + layer(c, cp, 1, cols + stamp) };
  }

  // s05: Pivot — Crystallize into Warm Ivory Architectural Paper
  function s05(t) {
    const [a] = span("s05");
    const c = cam(t, { x: 960, y: 540, s: 0.94, t: a }, [{ t: a, d: 2.8, to: { s: 1.02 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 0.94, t: a }, [{ t: a, d: 2.8, to: { s: 1.02 } }], 0.02);
    const parts = [
      ["flow_sample", "nn/", 130, 300],
      ["euler_flow_step", "nn/", 475, 220],
      ["flow_sft_loss", "algorithms/", 820, 300],
      ["BaseModelAdapter", "models/", 1165, 220],
      ["IdentityScorer", "rewards/", 1500, 300],
    ];
    const cards = parts.map(([fn, pkg, x, y], i) => {
      const k = outExpo((t - a - 0.18 - i * 0.11) / 0.6);
      return `<div class="chunk-card" style="left:${x}px;top:${mix(y + 180, y, k)}px;opacity:${k}">
        <b>${fn}</b><span>${pkg}</span></div>`;
    }).join("");
    const headK = outExpo((t - a) / 0.45);
    const header = `<div class="eyebrow" style="left:960px;top:120px;transform:translateX(-50%);color:var(--teal);opacity:${headK}">DECONSTRUCT → CRYSTALLIZE</div>
      <div class="h-title" style="left:960px;top:156px;transform:translateX(-50%);color:var(--ivory-fg);opacity:${headK}">拆掉脚本，只留下数学</div>`;
    return { theme: "act-ivory", html: bgIvory(c, cp) + layer(c, cp, 1, header + cards) };
  }

  // s06: Living 2D Rectified-Flow Vector Field + Real flow.py
  function s06(t) {
    const [a] = span("s06");
    const c = cam(t, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 5.5, to: { x: 985, s: 1.03 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 5.5, to: { x: 985, s: 1.03 } }], 0.02);
    const phase = (t - a) * 0.42;
    let arrows = "";
    for (let gy = 0; gy < 6; gy++) {
      for (let gx = 0; gx < 6; gx++) {
        const x0 = 130 + gx * 112;
        const y0 = 240 + gy * 102;
        const dx = (410 - x0) * 0.16;
        const dy = (500 - y0) * 0.16;
        arrows += `<line x1="${x0}" y1="${y0}" x2="${x0 + dx}" y2="${y0 + dy}" stroke="#0e6e5d55" stroke-width="2.2" marker-end="url(#arr)"/>`;
      }
    }
    let dotsHtml = "";
    for (let i = 0; i < 28; i++) {
      const u = (phase + i * 0.09) % 1;
      const ang = (i / 28) * Math.PI * 2;
      const nx = 410 + Math.cos(ang * 2.1) * 290;
      const ny = 495 + Math.sin(ang * 1.7) * 240;
      const cx = 410 + Math.cos(ang) * 108;
      const cy = 495 + Math.sin(ang) * 108;
      const px = mix(nx, cx, inOutCubic(u));
      const py = mix(ny, cy, inOutCubic(u));
      dotsHtml += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="5" fill="${i % 3 === 0 ? "#d94b38" : "#0e6e5d"}" opacity="${(1 - Math.abs(u - 0.5) * 0.5).toFixed(2)}"/>`;
    }
    const svgField = `<div class="win-ivory" style="left:90px;top:170px;width:720px;height:660px">
      <div class="win-head">${dots()}<span>rectified_flow · v = ε - x₀</span></div>
      <svg width="720" height="614" viewBox="80 180 660 614">
        <defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="#0e6e5d77"/></marker></defs>
        ${arrows}
        <circle cx="410" cy="495" r="108" fill="none" stroke="#0e6e5d38" stroke-width="2" stroke-dasharray="6 6"/>
        ${dotsHtml}
      </svg>
    </div>`;

    const codeBody = [
      ["def flow_sample(clean, time, noise):", ""],
      ['    """x_t = (1 - t) * x_0 + t * noise"""', ""],
      ["    return FlowSample(", ""],
      ["        noisy=(1 - t) * clean + t * noise,", "teal"],
      ["        target=noise - clean,", "teal"],
      ["    )", ""],
    ].map(([ln, hl], idx) => codeLine(idx + 1, ln, hl)).join("");
    const codeCard = win(860, 170, 960, 315, "src/mmtrainer/nn/flow.py", codeBody, { ivory: true, fs: 19, lh: 38 });
    const pillars = [
      ["nn/", "流插值 · ODE"],
      ["algorithms/", "纯数学损失"],
      ["models/", "模型适配器"],
      ["datasets/", "JSONL 沙箱"],
      ["rewards/", "打分协议"],
    ].map(([p, desc], idx) => {
      const k = outExpo((t - a - 0.5 - idx * 0.12) / 0.5);
      return `<div style="position:absolute;left:${860 + idx * 196}px;top:530px;width:180px;padding:18px 14px;border-radius:14px;background:#fff;border:1.5px solid var(--ivory-line);opacity:${k};transform:translateY(${mix(20, 0, k)}px)">
        <div style="font:700 20px var(--mono);color:var(--teal)">${p}</div>
        <div style="font:500 16px var(--han);color:var(--ivory-muted);margin-top:6px">${desc}</div>
      </div>`;
    }).join("");
    const isoNote = `<div style="position:absolute;left:860px;top:675px;width:960px;padding:18px 24px;border-radius:14px;background:var(--teal-soft);border:1px solid #0e6e5d33;font:600 24px var(--han);color:var(--teal);opacity:${outExpo((t - a - 1.6) / 0.5)}">✓ 中立核心零 PyTorch · 谁也不 import 谁</div>`;
    return { theme: "act-ivory", html: bgIvory(c, cp) + layer(c, cp, 1, svgField + codeCard + pillars + isoNote) };
  }

  // s07: Modular objective snap + LazyRegistry + detach shield
  function s07(t) {
    const [a] = span("s07");
    const c = cam(t, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 3.4, to: { s: 1.04 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 3.4, to: { s: 1.04 } }], 0.02);
    const codeBody = [
      ["def my_objective_loss(pred, target, *, ref):", ""],
      ["    baseline = ref.detach()  # 基准严格切断梯度", "teal"],
      ["    return ((pred - target) ** 2).mean()", ""],
      ['objectives.register("my_obj", my_objective_loss)', "teal"],
    ].map(([ln, hl], idx) => codeLine(idx + 1, ln, hl)).join("");
    const codeCard = win(180, 190, 1020, 340, "algorithms/ & LazyRegistry", codeBody, { ivory: true, fs: 21, lh: 52 });
    const pills = ["flow_sft_loss", "flow_dpo_loss", "lcm_consistency_loss", "on_policy_distill_loss", "flow_grpo"].map((name, i) => {
      const k = outExpo((t - a - 0.35 - i * 0.14) / 0.45);
      return `<div style="position:absolute;left:${180 + (i % 3) * 350}px;top:${590 + Math.floor(i / 3) * 78}px;width:328px;padding:14px 20px;border-radius:12px;background:#fff;border:1.5px solid var(--ivory-line);font:600 19px var(--mono);color:var(--ivory-fg);opacity:${k};transform:translateY(${mix(16, 0, k)}px)">● ${name}</div>`;
    }).join("");
    const badgeK = outBack((t - a - 1.1) / 0.5);
    const badge = `<div style="position:absolute;left:1270px;top:240px;width:470px;padding:34px;border-radius:20px;background:var(--teal);color:#fff;opacity:${clamp(badgeK)};transform:scale(${mix(0.92, 1, clamp(badgeK))})">
      <div style="font:700 16px var(--mono);opacity:.8">MODULAR PLUG-IN</div>
      <div style="font:800 42px/1.2 var(--han);margin-top:10px">+1 个纯函数</div>
      <div style="font:700 26px var(--mono);margin-top:14px;color:#b8f3e4">+1 行 LazyRegistry</div>
    </div>`;
    return { theme: "act-ivory", html: bgIvory(c, cp) + layer(c, cp, 1, codeCard + pills + badge) };
  }

  // s08: Live 6x10 Capability Matrix from D.matrix
  function s08(t) {
    const [a] = span("s08");
    const c = cam(t, { x: 960, y: 540, s: 0.98, t: a }, [{ t: a, d: 4.0, to: { s: 1.02 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 0.98, t: a }, [{ t: a, d: 4.0, to: { s: 1.02 } }], 0.02);
    const adapterCode = [
      ["class QwenEdit2Adapter(BaseModelAdapter):", ""],
      ['    plugin_id = "qwen_image_edit_2x"', "teal"],
      ['    capabilities = {"image_edit",', "teal"],
      ['                    "image_training"}', "teal"],
    ].map(([ln, hl], idx) => codeLine(idx + 1, ln, hl)).join("");
    const leftWin = win(90, 210, 620, 340, "models/qwen_image_edit2.py", adapterCode, { ivory: true, fs: 18, lh: 46 });

    const models = D.matrix.models;
    const rows = D.matrix.rows;
    const wave = (t - cue("s08", "十个目标")) * 7;
    const headerCells = `<div style="font:700 14px var(--mono);color:var(--ivory-faint)">OBJECTIVE</div>` +
      models.map((m) => `<div style="font:700 12px var(--mono);text-align:center;color:${m === "qwen_image_edit_2x" ? "var(--teal)" : "var(--ivory-muted)"}">${m.replace("_image_edit_2x", "_2x")}</div>`).join("");
    const matrixRows = rows.map((r, ri) => {
      const cells = r.cells.map((ok, ci) => {
        const lit = ok && (models[ci] !== "qwen_image_edit_2x" || wave >= ri * 0.55);
        return `<div class="matrix-cell" style="background:${lit ? "var(--teal-soft)" : "var(--ivory-soft)"};color:${lit ? "var(--teal)" : "#b6b3aa"};border:1px solid ${lit ? "#0e6e5d55" : "transparent"}">${ok ? "✓" : "·"}</div>`;
      }).join("");
      return `<div style="font:600 14px var(--mono);color:var(--ivory-fg);display:flex;align-items:center">${r.id}</div>${cells}`;
    }).join("");
    const matCard = `<div class="win-ivory" style="left:750px;top:145px;width:1080px;padding:20px 24px">
      <div style="font:700 18px var(--han);color:var(--ivory-fg);margin-bottom:14px">真实能力矩阵（来自注册表 · ${D.counts.models_shown} 模型 × ${D.counts.objectives} 目标）</div>
      <div class="matrix-grid" style="grid-template-columns:220px repeat(${models.length}, 1fr)">${headerCells}${matrixRows}</div>
    </div>`;
    return { theme: "act-ivory", html: bgIvory(c, cp) + layer(c, cp, 1, leftWin + matCard) };
  }

  // s09: Live Registry Terminal + 3 Rising Editorial Monolith Counters
  function s09(t) {
    const [a] = span("s09");
    const c = cam(t, { x: 960, y: 540, s: 0.98, t: a }, [{ t: a, d: 6.0, to: { y: 515, s: 1.02 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 0.98, t: a }, [{ t: a, d: 6.0, to: { y: 515, s: 1.02 } }], 0.02);
    const models = D.models.map((m) => `"${m.id}"`).slice(0, 4).join(", ");
    const objs = D.matrix.rows.map((r) => `"${r.id}"`).slice(0, 3).join(", ");
    const termBody = [
      `<div style="color:var(--amber)">$ mmtrain registry list</div>`,
      `<div>{</div>`,
      `<div>  <span style="color:var(--teal-bright)">"models"</span> (${D.counts.models}): [${models}, …],</div>`,
      `<div>  <span style="color:var(--teal-bright)">"objectives"</span> (${D.counts.objectives}): [${objs}, …],</div>`,
      `<div>  <span style="color:var(--teal-bright)">"rewards"</span> (${D.counts.rewards}): ["rational_rewards", "hpsv3pp", "identity", …]</div>`,
      `<div>}</div>`,
    ].join("");
    const term = `<div style="position:absolute;left:110px;top:170px;width:1040px;height:660px;border-radius:18px;background:#10151f;border:1px solid #263144;box-shadow:0 36px 80px -36px #16181d55;overflow:hidden">
      <div class="win-head">${dots()}<span>mmtrain registry list · live output</span></div>
      <div style="padding:28px;font:400 21px/52px var(--mono);color:#eef2f7">${termBody}</div>
    </div>`;

    const cards = [
      [D.counts.models, "模型适配器", 1210, 170, cue("s09", "七个")],
      [D.counts.objectives, "训练目标", 1210, 405, cue("s09", "十个")],
      [D.counts.rewards, "奖励后端", 1210, 640, cue("s09", "七个奖励")],
    ].map(([n, label, x, y, st]) => {
      const k = outExpo((t - st + 0.25) / 0.55);
      return `<div style="position:absolute;left:${x}px;top:${y}px;width:580px;height:190px;border-radius:18px;background:#fff;border:1.5px solid var(--ivory-line);display:flex;align-items:center;padding:0 40px;gap:34px;opacity:${k};transform:translateX(${mix(40, 0, k)}px);box-shadow:0 24px 56px -34px #16181d33">
        <div style="font:700 128px/.9 var(--num);color:var(--teal)">${n}</div>
        <div style="font:700 32px var(--han);color:var(--ivory-fg)">${label}</div>
      </div>`;
    }).join("");
    return { theme: "act-ivory", html: bgIvory(c, cp) + layer(c, cp, 1, term + cards) };
  }

  // s10: mmtrain compose Blueprint + LocalAssetStore + control_mask
  function s10(t) {
    const [a] = span("s10");
    const c = cam(t, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 6.0, to: { s: 1.03 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 6.0, to: { s: 1.03 } }], 0.02);
    const metrics = D.compose.metrics.slice(0, 4).map((m, i) => {
      const k = outExpo((t - a - 0.8 - i * 0.22) / 0.4);
      return `<div style="padding:14px 20px;border-radius:10px;background:var(--ivory-soft);font:600 20px var(--han);color:var(--ivory-fg);opacity:${k};margin-top:10px">● ${m}</div>`;
    }).join("");
    const leftCard = `<div class="win-ivory" style="left:120px;top:165px;width:820px;height:680px;padding:30px">
      <div style="font:700 16px var(--mono);color:var(--teal)">$ mmtrain compose --model qwen_image_edit_2x --objective image_sft</div>
      <div style="font:800 36px var(--han);margin-top:14px;color:var(--ivory-fg)">生成可执行训练蓝图</div>
      <div style="margin-top:24px">${metrics}</div>
    </div>`;
    const badges = [
      ["LocalAssetStore", "SHA-256 资产沙箱 + 符号链接防逃逸"],
      ["control_mask", "Letterbox + 变长多参考图动态填充"],
      ["IdentityScorer", "5 点 ArcFace 超球面余弦相似度"],
      ["Next Step", D.compose.next_step || "1 · CPU preflight → 5 · Frozen eval"],
    ].map(([kTitle, kDesc], i) => {
      const k = outExpo((t - a - 0.5 - i * 0.35) / 0.5);
      return `<div style="position:absolute;left:990px;top:${165 + i * 172}px;width:800px;padding:24px 30px;border-radius:16px;background:#fff;border:1.5px solid var(--ivory-line);opacity:${k};transform:translateY(${mix(24, 0, k)}px)">
        <div style="font:700 24px var(--mono);color:var(--teal)">${kTitle}</div>
        <div style="font:500 22px var(--han);color:var(--ivory-muted);margin-top:8px">${kDesc}</div>
      </div>`;
    }).join("");
    return { theme: "act-ivory", html: bgIvory(c, cp) + layer(c, cp, 1, leftCard + badges) };
  }

  // s11: Act III Obsidian — 5 Quality Gates + 258 Ring
  function s11(t) {
    const [a] = span("s11");
    const c = cam(t, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 3.5, to: { s: 1.03 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 3.5, to: { s: 1.03 } }], 0.02);
    const rails = D.gates.map(([name, desc], i) => {
      const on = t >= a + 0.25 + i * 0.35;
      return `<div class="gate-rail ${on ? "on" : ""}" style="left:120px;top:${180 + i * 114}px">
        <div style="width:32px;height:32px;border-radius:50%;background:${on ? "var(--teal-bright)" : "#232e42"};color:#0b0f17;display:flex;align-items:center;justify-content:center;font:800 18px var(--mono)">${on ? "✓" : i + 1}</div>
        <div style="font:700 24px var(--mono);color:#eef2f7">${name}</div>
        <div style="margin-left:auto;font:500 20px var(--han);color:#98a4b8">${desc}</div>
      </div>`;
    }).join("");
    const ringK = outExpo((t - a - 0.8) / 1.1);
    const circ = 2 * Math.PI * 190;
    const dash = circ * (1 - ringK);
    const shownCount = Math.round(D.counts.tests * ringK);
    const ringHtml = `<div style="position:absolute;left:1080px;top:210px;width:680px;height:540px;display:flex;flex-direction:column;align-items:center;justify-content:center">
      <svg width="460" height="460" viewBox="0 0 460 460">
        <circle cx="230" cy="230" r="190" fill="none" stroke="#1e2738" stroke-width="18"/>
        <circle cx="230" cy="230" r="190" fill="none" stroke="#4fd1b0" stroke-width="18" stroke-linecap="round"
          stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${dash.toFixed(1)}" transform="rotate(-90 230 230)"/>
      </svg>
      <div style="position:absolute;text-align:center">
        <div style="font:700 156px/.9 var(--num);color:#eef2f7">${shownCount}</div>
        <div style="font:600 26px var(--han);color:var(--teal-bright);margin-top:8px">TESTS PASSED</div>
      </div>
    </div>`;
    return { theme: "act-dark", html: bgDark(c, cp) + layer(c, cp, 1, rails + ringHtml) };
  }

  // s12: 5-Rung Qualification Staircase + launch_enabled = false
  function s12(t) {
    const [a] = span("s12");
    const c = cam(t, { x: 960, y: 540, s: 0.99, t: a }, [{ t: a, d: 5.2, to: { s: 1.03 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 0.99, t: a }, [{ t: a, d: 5.2, to: { s: 1.03 } }], 0.02);
    const rungs = [
      ["1", "CPU preflight", "组件可构造"],
      ["2", "GPU no-update", "数值有限"],
      ["3", "one-update", "梯度非 NaN"],
      ["4", "checkpoint", "SHA-256 一致"],
      ["5", "冻结评估", "登记 Receipt"],
    ];
    const stair = rungs.map(([n, title, desc], i) => {
      const on = t >= a + 0.35 + i * 0.45;
      return `<div class="rung-step ${on ? "on" : ""}" style="left:${110 + i * 345}px;top:${610 - i * 68}px;opacity:${on ? 1 : 0.35}">
        <div style="font:700 22px var(--mono);color:${on ? "var(--teal)" : "var(--ivory-faint)"}">${n} · ${title}</div>
        <div style="font:500 20px var(--han);color:var(--ivory-muted);margin-top:8px">${desc}</div>
      </div>`;
    }).join("");
    const warnK = outBack((t - cue("s12", "不等于")) / 0.45);
    const warn = `<div style="position:absolute;left:130px;top:140px;opacity:${clamp(warnK)};transform:scale(${mix(1.15, 1, clamp(warnK))})">
      <div style="font:700 18px var(--mono);color:var(--vermilion);letter-spacing:.12em">FAIL-CLOSED HONEST BOUNDARY</div>
      <div style="margin-top:10px;padding:12px 26px;border-radius:12px;background:#d94b3818;border:2px solid var(--vermilion);font:700 34px var(--mono);color:var(--vermilion)">launch_enabled = false</div>
    </div>`;
    return { theme: "act-ivory", html: bgIvory(c, cp) + layer(c, cp, 1, warn + stair) };
  }

  // s13: Signature Editorial Title Card
  function s13(t) {
    const [a] = span("s13");
    const c = cam(t, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 2.6, to: { s: 1.04 } }], 0.02);
    const cp = cam(t - 1 / FPS, { x: 960, y: 540, s: 1.0, t: a }, [{ t: a, d: 2.6, to: { s: 1.04 } }], 0.02);
    const k = outExpo((t - a) / 0.55);
    const u = outExpo((t - a - 0.55) / 0.5);
    const html = `<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;opacity:${k}">
      <div style="font:700 22px var(--mono);letter-spacing:.18em;color:var(--teal)">YOYO · YOU ONLY YIELD ONCE</div>
      <div style="font:800 92px/1.15 var(--han);color:var(--ivory-fg);margin-top:18px">换<span style="color:var(--teal)">零件</span>，不换整套脚本</div>
      <div style="width:140px;height:5px;border-radius:99px;background:var(--teal);margin-top:34px;opacity:${u}"></div>
      <div style="font:600 28px var(--mono);color:var(--ivory-muted);margin-top:24px;opacity:${u}">github.com/jackeyloveseven/yoyo</div>
    </div>`;
    return { theme: "act-ivory", html: bgIvory(c, cp) + layer(c, cp, 1, html) };
  }

  const FNS = { s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12, s13 };

  function buildShots() {
    return T.beats.map((b, i) => ({
      a: i === 0 ? 0 : b.start - 0.14,
      z: i === T.beats.length - 1 ? T.duration : T.beats[i + 1].start - 0.02,
      id: b.id,
      fn: FNS[b.id] || s13,
    }));
  }

  function subtitle(t, isDark) {
    const b = T.beats.find((x) => t >= x.start - 0.08 && t <= x.end + 0.24);
    if (!b) return "";
    const k = clamp(Math.min((t - b.start + 0.08) / 0.15, (b.end + 0.24 - t) / 0.15));
    const pillBg = isDark ? "rgba(11,15,23,0.82)" : "rgba(22,24,29,0.88)";
    return `<div style="position:absolute;left:0;right:0;bottom:42px;text-align:center;opacity:${k.toFixed(2)};z-index:60;pointer-events:none">
      <span style="display:inline-block;padding:8px 24px;border-radius:10px;background:${pillBg};border:1px solid #ffffff1a;font:500 34px var(--han);color:#fff">${b.text}</span></div>`;
  }

  function frame(t) {
    let idx = 0;
    for (let i = 0; i < SHOTS.length; i++) if (t >= SHOTS[i].a) idx = i;
    const cur = SHOTS[idx];
    const res = cur.fn(t);
    const fade = idx > 0 ? clamp((t - cur.a) / 0.22) : 1;
    let prevHtml = "";
    if (fade < 1 && idx > 0) {
      const prev = SHOTS[idx - 1].fn(t);
      prevHtml = `<div class="shot-frame ${prev.theme}">${DEFS}${prev.html}</div>`;
    }
    return prevHtml +
      `<div class="shot-frame ${res.theme}" style="opacity:${fade.toFixed(3)}">${DEFS}${res.html}</div>` +
      subtitle(t, res.theme === "act-dark");
  }

  window.ready = (async () => {
    D = await (await fetch("assets/data.json")).json();
    T = await (await fetch("timeline.json")).json();
    await document.fonts.load('100px "Bebas"');
    await document.fonts.ready;
    SHOTS = buildShots();
    stage.innerHTML = frame(0.2);
  })();

  window.seek = (t) => {
    stage.innerHTML = frame(t);
    return Promise.resolve();
  };
})();
