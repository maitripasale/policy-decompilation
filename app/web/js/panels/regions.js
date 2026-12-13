// "Region map" tab: where the certified rules program answers with a one-line
// rule (solid colour, proven) and where it falls back to the exact formula
// (faint colour = the network's choice there). Dots are states the agent visits.
import { $, h, loading } from "../util/dom.js";
import { api } from "../api.js";
import { env, state } from "../state.js";
import { baseEnv } from "../renderers/index.js";

const panel = $("#regionsPanel");
const DEFAULT_AXES = { "MountainCar-v0": [0, 1], "CartPole-v1": [2, 3], "Acrobot-v1": [4, 5] };
const ACTION_COLORS = ["--net", "--prog", "--good", "--bad"];
const axes = {};          // env id -> [x, y] chosen by the user
let ticket = 0;

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function rgba(hex, alpha) {
  const m = hex.replace("#", "");
  const n = parseInt(m.length === 3 ? m.split("").map((c) => c + c).join("") : m, 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

export async function renderRegions() {
  const e = env();
  if (!e) return;
  const [xd, yd] = axes[e.id] ?? DEFAULT_AXES[baseEnv(e.id)] ?? [0, 1];
  const my = ++ticket;
  panel.replaceChildren(loading("Building the region map…"));
  let data;
  try {
    data = await api.regions(e.id, state.seed, xd, yd);
  } catch (err) {
    if (my === ticket) panel.replaceChildren(h("p", { class: "error" }, err.message));
    return;
  }
  if (my !== ticket) return;

  const pick = (which) => h("select", {
    onchange: (ev) => {
      const v = Number(ev.target.value);
      const cur = [xd, yd];
      cur[which] = v;
      if (cur[0] === cur[1]) cur[1 - which] = [xd, yd][which];
      axes[e.id] = cur;
      renderRegions();
    },
  }, ...e.features.map((f, i) => h("option", { value: i, selected: i === (which ? yd : xd) }, f)));

  const intro = h("p", { class: "panel-intro" },
    `Agent ${state.seed}: ${data.rules} certified rule${data.rules === 1 ? "" : "s"}. `
    + `Solid colour = a region where the network is proven to always choose that action, so the program answers in one line. `
    + `Faint colour = the program uses the exact formula there (the colour shows the network's choice). `
    + `${data.decided_pct}% of the states this agent visits are decided by a rule.`);
  const controls = h("div", { class: "chart-controls" },
    h("span", { class: "muted" }, "x:"), pick(0), h("span", { class: "muted" }, "y:"), pick(1));
  const note = data.exact_slice ? null : h("p", { class: "muted small" },
    "A 2D slice: the other features are held at the median visited value ("
    + data.fixed.map((f) => `${f.name} = ${f.value.toPrecision(3)}`).join(", ")
    + "). Dots are projections of all visited states, so some fall in regions that differ in the hidden features.");

  const canvas = h("canvas", { class: "region-canvas", width: 720, height: 480,
    "aria-label": `Region map over ${data.x.name} and ${data.y.name}` });
  const legend = h("div", { class: "legend" },
    ...data.actions.map((a, i) => h("span", {}, h("i", { class: "dot", style: `background:${css(ACTION_COLORS[i % 4])}` }), a)),
    h("span", { class: "muted small" }, "solid: proven rule · faint: exact formula"));
  panel.replaceChildren(intro, controls, canvas, legend, ...(note ? [note] : []));
  draw(canvas, data);
}

function draw(canvas, data) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height, M = { l: 64, r: 12, t: 12, b: 44 };
  const pw = W - M.l - M.r, ph = H - M.t - M.b, n = data.grid;
  ctx.fillStyle = css("--canvas-bg");
  ctx.fillRect(0, 0, W, H);
  const cw = pw / n, ch = ph / n;
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const k = r * n + c;
      const rule = data.rule[k];
      const a = rule >= 0 ? rule : data.network[k];
      ctx.fillStyle = rgba(css(ACTION_COLORS[a % 4]), rule >= 0 ? 0.8 : 0.18);
      // row 0 is the lowest y value: draw it at the bottom. Whole-pixel edges
      // so translucent cells do not overlap and show seams.
      const x0 = Math.round(M.l + c * cw), x1 = Math.round(M.l + (c + 1) * cw);
      const y0 = Math.round(M.t + (n - 1 - r) * ch), y1 = Math.round(M.t + (n - r) * ch);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    }
  }
  const X = (v) => M.l + ((v - data.x.lo) / (data.x.hi - data.x.lo || 1)) * pw;
  const Y = (v) => M.t + (1 - (v - data.y.lo) / (data.y.hi - data.y.lo || 1)) * ph;
  ctx.fillStyle = css("--canvas-ink");
  for (const [x, y] of data.points) {
    ctx.globalAlpha = 0.55;
    ctx.fillRect(X(x) - 1, Y(y) - 1, 2, 2);
  }
  ctx.globalAlpha = 1;
  ctx.strokeStyle = css("--line");
  ctx.strokeRect(M.l, M.t, pw, ph);
  ctx.fillStyle = css("--text-2");
  ctx.font = "12px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(data.x.name, M.l + pw / 2, H - 8);
  for (const v of [data.x.lo, (data.x.lo + data.x.hi) / 2, data.x.hi]) ctx.fillText(v.toPrecision(3), X(v), M.t + ph + 16);
  ctx.textAlign = "right";
  for (const v of [data.y.lo, (data.y.lo + data.y.hi) / 2, data.y.hi]) ctx.fillText(v.toPrecision(3), M.l - 6, Y(v) + 4);
  ctx.save();
  ctx.translate(14, M.t + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText(data.y.name, 0, 0);
  ctx.restore();
}
