// Replay of one /api/episode reply: two canvases (network's game, program's
// game), shared playback controls, disagreement ticks on the timeline and a
// per-step readout of the state, the network's outputs and both choices.
import { $, escapeHtml } from "../util/dom.js";
import { env, setState, state, subscribe } from "../state.js";
import { baseEnv, fitCanvas, rendererFor, STEP_RATE, themeColors } from "../renderers/index.js";

const stages = {
  original: { fig: $("#stageNet"), canvas: $("#stageNet canvas"), summary: $("#netSummary") },
  program: { fig: $("#stageProg"), canvas: $("#stageProg canvas"), summary: $("#progSummary") },
};
const scrub = $("#scrub");
const ticks = $("#ticks");
const stepLabel = $("#stepLabel");
const playBtn = $("#playBtn");
const hud = $("#hud");

let rafId = null;
let lastTime = 0;
let carry = 0;
let colors = themeColors();

const totalSteps = () => {
  const ep = state.episode;
  return ep ? Math.max(ep.original.steps.length, ep.program.steps.length) - 1 : 0;
};

/** The step record shown at time t for one game (games can end at different times). */
function stepAt(game, t) {
  const i = Math.min(t, game.steps.length - 1);
  return { step: game.steps[i], index: i, ended: i >= game.steps.length - 1 };
}

export function followedGame() {
  const ep = state.episode;
  if (!ep) return null;
  return state.followProg ? ep.program : ep.original;
}

function draw() {
  const ep = state.episode;
  const e = env();
  if (!ep || !e) return;
  const render = rendererFor(e.id);
  for (const [key, stage] of Object.entries(stages)) {
    const game = ep[key];
    const { step, ended } = stepAt(game, state.t);
    const { ctx, w, h } = fitCanvas(stage.canvas);
    const isNet = key === "original";
    const action = ended ? null : (isNet ? step.net : step.prog);
    const other = ended ? null : (isNet ? step.prog : step.net);
    render(ctx, w, h, step.obs, {
      action, other, colors, actionNames: e.actions, color: isNet ? colors.net : colors.prog,
    });
    stage.fig.classList.toggle("diff", !ended && step.net !== step.prog);
    const badge = stage.fig.querySelector(".stage-badge");
    badge.hidden = !ended;
    if (ended) badge.textContent = game.terminated ? "episode over" : "time limit";
  }
}

function renderHud() {
  const ep = state.episode;
  const e = env();
  if (!ep || !e) { hud.innerHTML = ""; return; }
  const game = followedGame();
  const { step, ended } = stepAt(game, state.t);
  const who = state.followProg ? "program's game" : "network's game";
  if (ended) {
    hud.innerHTML = `<div class="hud-box"><h3>State (${who})</h3><p>The ${who.replace("'s game", "")} finished after ${game.length} steps, return ${game.return}.</p></div>`;
    return;
  }
  const rows = e.features.map((f, i) =>
    `<tr><td>${escapeHtml(f)}</td><td>${step.obs[i].toFixed(4)}</td></tr>`).join("");
  const best = Math.max(...step.scores), worst = Math.min(...step.scores);
  const span = best - worst || 1;
  const scores = e.actions.map((a, i) => {
    const pctW = (100 * (step.scores[i] - worst)) / span;
    return `<tr><td>${escapeHtml(a)}${i === step.net ? " ★" : ""}</td><td>${step.scores[i].toFixed(4)}</td></tr>
            <tr><td colspan="2"><div class="bar"><i style="width:${pctW.toFixed(1)}%"></i></div></td></tr>`;
  }).join("");
  const same = step.net === step.prog;
  hud.innerHTML = `
    <div class="hud-box"><h3>State (${who})</h3><table>${rows}</table></div>
    <div class="hud-box"><h3>Network outputs</h3><table>${scores}</table>
      <p class="muted small" style="margin-top:6px">Gap between the two best: ${step.gap.toExponential(2)}</p></div>
    <div class="hud-box"><h3>Choices at this step</h3>
      <table>
        <tr><td>Network</td><td class="act net">${escapeHtml(e.actions[step.net])}</td></tr>
        <tr><td>Program</td><td class="act prog">${escapeHtml(e.actions[step.prog])}</td></tr>
      </table>
      <p style="margin-top:8px"><span class="pill ${same ? "good" : "bad"}">${same ? "Same move" : "Different move"}</span></p>
    </div>`;
}

function renderTicks() {
  ticks.innerHTML = "";
  const game = followedGame();
  const n = totalSteps();
  if (!game || n === 0) return;
  const frag = document.createDocumentFragment();
  game.steps.forEach((s, i) => {
    if (s.final || s.net === s.prog) return;
    const tick = document.createElement("i");
    tick.style.left = `calc(${(100 * i) / n}% - 1px)`;
    frag.append(tick);
  });
  ticks.append(frag);
}

function renderSummaries() {
  const ep = state.episode;
  for (const [key, stage] of Object.entries(stages)) {
    if (!ep) { stage.summary.textContent = ""; continue; }
    const g = ep[key];
    const label = key === "original" ? "program would differ" : "network would differ";
    stage.summary.textContent = `return ${g.return} · ${g.length} steps · ${label} on ${g.disagreements}`;
  }
}

function syncControls() {
  const n = totalSteps();
  scrub.max = String(n);
  scrub.value = String(state.t);
  stepLabel.textContent = `step ${state.t} / ${n}`;
  playBtn.classList.toggle("playing", state.playing);
  playBtn.setAttribute("aria-label", state.playing ? "Pause" : "Play");
}

function frame(now) {
  if (!state.playing) return;
  const rate = (STEP_RATE[baseEnv(state.envId)] || 30) * state.speed;
  carry += ((now - lastTime) / 1000) * rate;
  lastTime = now;
  const adv = Math.floor(carry);
  if (adv > 0) {
    carry -= adv;
    const t = Math.min(state.t + adv, totalSteps());
    setState({ t, playing: t < totalSteps() });
  }
  if (state.playing) rafId = requestAnimationFrame(frame);
}

export function play() {
  if (!state.episode) return;
  if (state.t >= totalSteps()) setState({ t: 0 });
  lastTime = performance.now();
  carry = 0;
  setState({ playing: true });
  cancelAnimationFrame(rafId);
  rafId = requestAnimationFrame(frame);
}

export function pause() {
  setState({ playing: false });
  cancelAnimationFrame(rafId);
}

export function seek(t) {
  setState({ t: Math.max(0, Math.min(totalSteps(), t)) });
}

export function initPlayer() {
  playBtn.addEventListener("click", () => (state.playing ? pause() : play()));
  $("#stepBack").addEventListener("click", () => { pause(); seek(state.t - 1); });
  $("#stepFwd").addEventListener("click", () => { pause(); seek(state.t + 1); });
  scrub.addEventListener("input", () => { pause(); seek(Number(scrub.value)); });
  $("#speed").addEventListener("change", (ev) => setState({ speed: Number(ev.target.value) }));
  $("#followProg").addEventListener("change", (ev) => setState({ followProg: ev.target.checked }));

  document.addEventListener("keydown", (ev) => {
    const tag = ev.target.tagName;
    if (["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(tag) && ev.target !== scrub) return;
    if (ev.code === "Space") { ev.preventDefault(); state.playing ? pause() : play(); }
    if (ev.code === "ArrowRight") { pause(); seek(state.t + 1); }
    if (ev.code === "ArrowLeft") { pause(); seek(state.t - 1); }
  });

  new ResizeObserver(() => draw()).observe($("#stageNet"));
  const themeChanged = () => { colors = themeColors(); draw(); };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", themeChanged);
  document.addEventListener("themechange", themeChanged);

  subscribe((patch) => {
    if ("episode" in patch) { renderTicks(); renderSummaries(); }
    if ("followProg" in patch) renderTicks();
    if ("episode" in patch || "t" in patch || "followProg" in patch) { draw(); renderHud(); }
    if ("episode" in patch || "t" in patch || "playing" in patch) syncControls();
  });
}

/** Draw an empty starting position before any episode is loaded. */
export function clearStages() {
  for (const stage of Object.values(stages)) {
    const { ctx, w, h } = fitCanvas(stage.canvas);
    ctx.fillStyle = colors.bg;
    ctx.fillRect(0, 0, w, h);
    stage.fig.classList.remove("diff");
    stage.fig.querySelector(".stage-badge").hidden = true;
    stage.summary.textContent = "";
  }
  hud.innerHTML = "";
  ticks.innerHTML = "";
}
