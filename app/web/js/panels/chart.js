// "Size vs faithfulness" tab: every program of the selected agent as a point,
// program size (AST nodes, log scale) against agreement with the network.
// Hover for details, click to replay that program.
import { $, escapeHtml, h } from "../util/dom.js";
import { methodLabel, pct } from "../util/format.js";
import { state } from "../state.js";

const panel = $("#chartPanel");
let metric = "step_agreement_pct";

const SERIES = [
  { id: "tree", label: "Decision tree", match: (m) => m.startsWith("tree"), color: "--prog", line: true },
  { id: "weights", label: "Weights: certified, rounded, simplified",
    match: (m) => m.startsWith("weights certified") || m.startsWith("weights simplified"), color: "--net", line: true },
  { id: "empirical", label: "Weights: empirical", match: (m) => m === "weights empirical", color: "--good" },
  { id: "hand", label: "Hand-written rule", match: (m) => m === "baseline hand rule", color: "--text-3" },
];

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export function renderChart(results, onSelect) {
  panel.innerHTML = "";
  if (!results) return;
  const agent = results.agents.find((a) => a.seed === state.seed) ?? results.agents[0];
  const controls = h("div", { class: "chart-controls" },
    h("span", { class: "muted" }, `Agent ${agent.seed}. Y axis:`),
    ...[["step_agreement_pct", "same move, % of steps"], ["perfect_episodes", "games matched at every step"]].map(([id, text]) =>
      h("label", { class: "inline-toggle" },
        h("input", { type: "radio", name: "metric", value: id, checked: metric === id,
          onchange: () => { metric = id; renderChart(results, onSelect); } }), text)));
  panel.append(h("p", { class: "panel-intro" },
    "Smaller programs are easier to read; higher is more faithful. The ideal is the top-left corner. "
    + "Reading the weights gives programs that are exact (top) but large; shrinking them costs faithfulness. "
    + "Click a point to replay that program."), controls);

  const pts = agent.methods
    .filter((m) => m[metric] !== undefined)
    .map((m) => ({ ...m, series: SERIES.find((s) => s.match(m.method)) }))
    .filter((p) => p.series);
  if (!pts.length) return;

  const W = 860, H = 380, M = { l: 58, r: 20, t: 16, b: 46 };
  const xs = pts.map((p) => Math.log10(p.ast_nodes));
  const x0 = Math.floor(Math.min(...xs) * 2) / 2, x1 = Math.ceil(Math.max(...xs) * 2) / 2;
  const yVal = (p) => (metric === "perfect_episodes" ? (100 * p.perfect_episodes) / p.num_episodes : p.step_agreement_pct);
  const yMin = Math.max(0, Math.floor(Math.min(...pts.map(yVal)) / 5) * 5 - 5);
  const X = (v) => M.l + ((Math.log10(v) - x0) / (x1 - x0 || 1)) * (W - M.l - M.r);
  const Y = (v) => M.t + (1 - (v - yMin) / (100 - yMin || 1)) * (H - M.t - M.b);

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Program size against faithfulness">`;
  // grid + axes
  for (let e = Math.ceil(x0); e <= x1; e++) {
    svg += `<line x1="${X(10 ** e)}" x2="${X(10 ** e)}" y1="${M.t}" y2="${H - M.b}" stroke="${css("--line")}"/>`;
    svg += `<text x="${X(10 ** e)}" y="${H - M.b + 18}" text-anchor="middle" font-size="12" fill="${css("--text-3")}">${(10 ** e).toLocaleString()}</text>`;
  }
  const yStep = 100 - yMin > 40 ? 20 : 5;
  for (let v = Math.ceil(yMin / yStep) * yStep; v <= 100; v += yStep) {
    svg += `<line x1="${M.l}" x2="${W - M.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="${css("--line")}"/>`;
    svg += `<text x="${M.l - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="12" fill="${css("--text-3")}">${v}%</text>`;
  }
  svg += `<text x="${(M.l + W - M.r) / 2}" y="${H - 8}" text-anchor="middle" font-size="12" fill="${css("--text-2")}">Program size (AST nodes, log scale)</text>`;
  svg += `<text transform="translate(14 ${(M.t + H - M.b) / 2}) rotate(-90)" text-anchor="middle" font-size="12" fill="${css("--text-2")}">${metric === "perfect_episodes" ? "Games matched at every step" : "Same move as the network"}</text>`;

  for (const s of SERIES) {
    const sp = pts.filter((p) => p.series === s).sort((a, b) => a.ast_nodes - b.ast_nodes);
    if (s.line && sp.length > 1) {
      svg += `<polyline fill="none" stroke="${css(s.color)}" stroke-width="2" opacity=".55" points="${sp.map((p) => `${X(p.ast_nodes)},${Y(yVal(p))}`).join(" ")}"/>`;
    }
    for (const p of sp) {
      const sel = p.method === state.method;
      svg += `<circle class="pt" data-method="${escapeHtml(p.method)}" cx="${X(p.ast_nodes)}" cy="${Y(yVal(p))}" r="${sel ? 8 : 6}"
        fill="${css(s.color)}" stroke="${sel ? css("--text") : css("--surface")}" stroke-width="2"/>`;
    }
  }
  svg += "</svg>";

  const tip = h("div", { class: "chart-tip", hidden: true });
  const wrap = h("div", { class: "chart-wrap", html: svg });
  wrap.append(tip);
  wrap.addEventListener("mousemove", (ev) => {
    const c = ev.target.closest(".pt");
    if (!c) { tip.hidden = true; return; }
    const p = pts.find((q) => q.method === c.dataset.method);
    tip.innerHTML = `<b>${escapeHtml(methodLabel(p.method))}</b><br>${p.ast_nodes.toLocaleString()} AST nodes<br>`
      + `same move ${pct(p.step_agreement_pct)} · ${p.perfect_episodes}/${p.num_episodes} games perfect`;
    const r = wrap.getBoundingClientRect();
    tip.hidden = false;
    const x = ev.clientX - r.left + 14;
    tip.style.left = `${Math.min(x, r.width - tip.offsetWidth - 4)}px`;
    tip.style.top = `${ev.clientY - r.top + 14}px`;
  });
  wrap.addEventListener("mouseleave", () => { tip.hidden = true; });
  wrap.addEventListener("click", (ev) => {
    const c = ev.target.closest(".pt");
    if (c) onSelect(agent.seed, c.dataset.method);
  });
  panel.append(wrap, h("div", { class: "legend", style: "margin-top:8px" },
    ...SERIES.map((s) => h("span", {}, h("i", { class: "dot", style: `background:${css(s.color)}` }), s.label))));
}
