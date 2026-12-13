// "Where programs fail" tab: for the selected agent, in which situations each
// program disagrees with the network, compared with how common each situation is.
import { $, h } from "../util/dom.js";
import { methodLabel } from "../util/format.js";
import { state } from "../state.js";

const panel = $("#failuresPanel");

const CATS = [
  ["float_tie", "Float32 tie", "The network's two best outputs are equal up to float32 rounding, so it picks by index. Any recomputation may pick the other action: a precision artefact, not a decompilation error."],
  ["rare_state", "Rare state", "At least one input is outside the range seen while decompiling, so the program extrapolates."],
  ["close_call", "Close call", "The network was nearly undecided: its two best outputs are among the 10% closest of all test steps."],
  ["switch_moment", "Switch moment", "The network changes its move within 2 steps of this one."],
  ["other", "Other", "None of the above."],
];
const ORDER = ["tree depth 2", "tree depth 4", "tree depth 6", "tree depth 8", "weights empirical", "weights certified", "weights certified tight", "weights certified rules",
  "weights certified 4 digits", "weights certified 3 digits", "baseline hand rule"];

export function renderFailures(results) {
  panel.innerHTML = "";
  if (!results) return;
  const agent = results.agents.find((a) => a.seed === state.seed) ?? results.agents[0];
  const d = agent.disagreements;
  if (!d) {
    panel.append(h("p", { class: "muted" }, "No analysis for this agent yet. Run: python analyze.py --env <env> --seed <k>"));
    return;
  }
  const profiles = { ...d.programs };
  for (const b of agent.baselines) if (b.disagreements && b.method === "baseline hand rule") profiles[b.method] = b.disagreements;
  const names = ORDER.filter((n) => profiles[n]).concat(
    Object.keys(profiles).filter((n) => !ORDER.includes(n) && n.startsWith("weights simplified"))
      .sort((a, b) => parseInt(a.match(/\d+/)) - parseInt(b.match(/\d+/))));

  panel.append(h("p", { class: "panel-intro" },
    `Agent ${agent.seed}. Every test step is put in one situation (first match from left to right). Each cell shows what share of a program's `
    + "mistakes fall in that situation, and in brackets how many times more often than the situation occurs overall. "
    + "Values well above ×1 mean the mistakes concentrate there."));

  const head = h("tr", {}, h("th", {}, "Program"), h("th", {}, "Mistakes"),
    ...CATS.map(([, label, help]) => h("th", { title: help }, label)));
  const base = h("tr", {}, h("td", {}, h("i", {}, "All test steps")), h("td", {}, "–"),
    ...CATS.map(([id]) => h("td", {}, `${(d.base_rates_pct[id] ?? 0).toFixed(1)}%`)));
  const rows = names.map((n) => {
    const p = profiles[n];
    if (!p.disagreements) {
      return h("tr", {}, h("td", {}, methodLabel(n)), h("td", {}, "0"),
        h("td", { colspan: CATS.length, class: "muted" }, "never disagrees on the test games"));
    }
    return h("tr", {}, h("td", {}, methodLabel(n)), h("td", {}, p.disagreements.toLocaleString()),
      ...CATS.map(([id]) => {
        const c = p.categories[id];
        if (!c || !c.disagreements) return h("td", { class: "muted" }, "0");
        const hi = c.enrichment !== null && c.enrichment >= 2;
        return h("td", {}, `${c.share_of_disagreements_pct.toFixed(1)}%`,
          h("span", { class: `sub ${hi ? "enrich-hi" : ""}` }, c.enrichment === null ? "" : `×${c.enrichment.toFixed(1)}`));
      }));
  });
  panel.append(h("div", { class: "table-wrap" },
    h("table", { class: "data" }, h("thead", {}, head), h("tbody", {}, base, ...rows))));
  panel.append(h("ul", { class: "small muted", style: "margin-top:12px" },
    ...CATS.map(([, label, help]) => h("li", {}, h("b", {}, `${label}: `), help))));
}
