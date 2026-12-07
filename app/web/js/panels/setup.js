// Left column: choose the agent, the program and the game seed; shows the
// selected program's benchmark numbers.
import { $, h } from "../util/dom.js";
import { ci, groupLabel, methodLabel, pct } from "../util/format.js";
import { env, state } from "../state.js";

const agentSelect = $("#agentSelect");
const methodSelect = $("#methodSelect");
const gameSeed = $("#gameSeed");
const statsBox = $("#methodStats");
const errorBox = $("#setupError");

export function agentResults() {
  const res = state.results[state.envId];
  return res?.agents.find((a) => a.seed === state.seed) ?? null;
}

export function fillAgents() {
  const e = env();
  agentSelect.replaceChildren(...e.agents.map((a) => h("option", { value: a.seed },
    `Agent ${a.seed} · ${a.algo} ${a.hidden_dims.join("×")} · return ${a.eval_return?.toFixed(1) ?? "–"}`)));
  agentSelect.value = String(state.seed);
  $("#envGoal").textContent = e.goal;
}

export function fillMethods() {
  const agent = agentResults();
  methodSelect.replaceChildren();
  if (!agent) return;
  const groups = new Map();
  for (const m of agent.methods) {
    if (!groups.has(m.group)) groups.set(m.group, []);
    groups.get(m.group).push(m);
  }
  const order = ["weights certified", "weights empirical", "weights simplified", "tree", "baseline"];
  for (const g of order) {
    const items = groups.get(g);
    if (!items) continue;
    const og = h("optgroup", { label: groupLabel[g] ?? g });
    if (g === "weights simplified") items.sort((a, b) => b.ast_nodes - a.ast_nodes);
    for (const m of items) {
      og.append(h("option", { value: m.method },
        `${methodLabel(m.method)} (${m.ast_nodes.toLocaleString()} nodes)`));
    }
    methodSelect.append(og);
  }
  if (state.method === "custom") {
    methodSelect.append(h("option", { value: "custom" }, state.custom?.label ?? "Your program"));
  }
  methodSelect.value = state.method;
}

export function showStats() {
  statsBox.replaceChildren();
  if (state.method === "custom") {
    statsBox.append(h("p", { class: "muted small" },
      "This program is not part of the benchmark. Use “Check on 20 games” in the Rounding & editing tab to measure it."));
    return;
  }
  const m = agentResults()?.methods.find((x) => x.method === state.method);
  if (!m) return;
  const e = env();
  const perfectAll = m.perfect_episodes === m.num_episodes;
  const dl = h("dl", { class: "stats" },
    h("dt", {}, "Same move as the network"),
    h("dd", {}, pct(m.step_agreement_pct, 3), h("span", { class: "ci" }, `95%: ${ci(m.step_agreement_ci95)}`)),
    h("dt", {}, "Games matched at every step"),
    h("dd", {}, h("span", { class: `pill ${perfectAll ? "good" : m.perfect_episodes ? "neutral" : "bad"}` },
      `${m.perfect_episodes} / ${m.num_episodes}`)),
    h("dt", {}, "Return when the program plays"),
    h("dd", {}, `${m.candidate_mean_return ?? "–"}`, h("span", { class: "ci" }, `network: ${m.original_mean_return}`)),
    h("dt", {}, "Program size"),
    h("dd", {}, `${m.ast_nodes.toLocaleString()} AST nodes`));
  if (m.final_test) {
    dl.append(h("dt", {}, "Held-out final test"),
      h("dd", {}, pct(m.final_test.step_agreement_pct, 3),
        h("span", { class: "ci" }, `${m.final_test.perfect_episodes} / ${m.final_test.num_episodes} games perfect`)));
  }
  dl.append(h("dd", { class: "note" },
    `${m.num_episodes} unseen test games (seeds ${e.test_seeds[0]}–${e.test_seeds[1] - 1}); final test seeds ${e.final_test_seeds[0]}–${e.final_test_seeds[1] - 1}.`));
  statsBox.append(dl);
}

export function setGameSeed(v) { gameSeed.value = String(v); }
export function readGameSeed() {
  const v = Number(gameSeed.value);
  return Number.isInteger(v) && v >= 0 ? v : null;
}

export function showError(message) {
  errorBox.hidden = !message;
  errorBox.textContent = message || "";
}

export function initSetup({ onAgent, onMethod, onRun, onRandom }) {
  agentSelect.addEventListener("change", () => onAgent(Number(agentSelect.value)));
  methodSelect.addEventListener("change", () => onMethod(methodSelect.value));
  $("#runBtn").addEventListener("click", onRun);
  gameSeed.addEventListener("keydown", (ev) => { if (ev.key === "Enter") onRun(); });
  $("#randomSeed").addEventListener("click", onRandom);
}

export function setBusy(busy) {
  const btn = $("#runBtn");
  btn.disabled = busy;
  btn.textContent = busy ? "Playing…" : "Play both";
}
