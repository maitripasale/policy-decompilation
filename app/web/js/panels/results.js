// Results tab: every key method x every trained agent, with 95% intervals,
// plus the held-out final test. Clicking a cell loads that program and agent.
import { $, h } from "../util/dom.js";
import { ci, methodLabel, pct } from "../util/format.js";
import { env, state } from "../state.js";

const panel = $("#resultsPanel");

const ROWS = [
  ["Behavioural imitation", ["tree depth 2", "tree depth 4", "tree depth 6", "tree depth 8"]],
  ["Read from the weights", ["weights empirical", "weights certified", "weights certified tight",
    "weights certified rules", "weights certified 4 digits", "weights certified 3 digits"]],
  ["Baselines", ["baseline hand rule", "baseline random"]],
];

function findMethod(agent, name) {
  return agent.methods.find((m) => m.method === name)
    ?? agent.baselines.find((b) => b.method === name);
}

function pooledFinal(agents, name) {
  let match = 0, steps = 0, perfect = 0, eps = 0;
  for (const a of agents) {
    const ft = findMethod(a, name)?.final_test;
    if (!ft) continue;
    match += (ft.step_agreement_pct * (ft.steps_evaluated ?? 0)) / 100;
    steps += ft.steps_evaluated ?? 0;
    perfect += ft.perfect_episodes;
    eps += ft.num_episodes;
  }
  return eps ? { agree: steps ? (100 * match) / steps : null, perfect, eps } : null;
}

export function renderResults(results, onSelect) {
  const e = env();
  panel.innerHTML = "";
  if (!results || !e) return;
  const agents = results.agents;
  panel.append(h("p", { class: "panel-intro" },
    `Each cell: how often the program makes the same move as that trained agent, on ${e.test_seeds[1] - e.test_seeds[0]} unseen test games `
    + `(seeds ${e.test_seeds[0]}–${e.test_seeds[1] - 1}), with the 95% interval below; then how many of those games it matches at every single step. `
    + "The last column pools a held-out final test that was used only once. Click a cell to replay that program."));

  const head = h("tr", {}, h("th", {}, "Program"),
    ...agents.map((a) => h("th", {}, `Agent ${a.seed}`, h("span", { class: "sub" }, `return ${a.eval_return?.toFixed(1) ?? "–"}`))),
    h("th", {}, "Final test, pooled"));
  const body = h("tbody");
  for (const [group, names] of ROWS) {
    body.append(h("tr", { class: "group" }, h("td", { colspan: agents.length + 2 }, group)));
    for (const name of names) {
      if (!agents.some((a) => findMethod(a, name))) continue;
      const cells = agents.map((a) => {
        const m = findMethod(a, name);
        if (!m) return h("td", {}, "–");
        const playable = name !== "baseline random";
        const selected = state.seed === a.seed && state.method === name;
        return h("td", {
          class: `${playable ? "click" : ""} ${selected ? "sel" : ""}`,
          title: playable ? "Replay this program with this agent" : "",
          onclick: playable ? () => onSelect(a.seed, name) : null,
        },
        pct(m.step_agreement_pct),
        h("span", { class: "sub" }, ci(m.step_agreement_ci95)),
        h("span", { class: "sub" }, `${m.perfect_episodes}/${m.num_episodes} perfect`));
      });
      const f = pooledFinal(agents, name);
      body.append(h("tr", {},
        h("td", {}, methodLabel(name)),
        ...cells,
        h("td", {}, f ? pct(f.agree) : "–", f ? h("span", { class: "sub" }, `${f.perfect}/${f.eps} perfect`) : "")));
    }
  }
  panel.append(h("div", { class: "table-wrap" }, h("table", { class: "data" }, h("thead", {}, head), body)));

  // Neuron summary of the certified program, per agent
  const notes = agents.filter((a) => a.neurons).map((a) => {
    const n = a.neurons;
    return h("li", {}, `Agent ${a.seed}: of ${n.total_hidden_neurons} neurons, ${n.dead} proven always off, `
      + `${n.always_on} proven always on, ${n.switching} switch (kept as code lines); `
      + `${n.linear_regions_visited.toLocaleString()} distinct on/off patterns seen while decompiling.`);
  });
  if (notes.length) {
    panel.append(h("h3", { class: "card-title", style: "margin-top:16px" }, "Inside the certified programs"),
      h("ul", { class: "small muted" }, ...notes));
  }
  if (e.bounds_note) {
    panel.append(h("p", { class: "small muted", style: "margin-top:8px" },
      h("b", {}, "Proof box: "), e.bounds_note));
  }
}
