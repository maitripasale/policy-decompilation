// "Rounding & editing" tab.
//   Left : regenerate the certified program from the network's weights with
//          coefficients rounded to N significant digits, then check or play it.
//   Right: edit any program by hand and check it against the real network.
import { api } from "../api.js";
import { $, escapeHtml, h, loading } from "../util/dom.js";
import { ci, pct } from "../util/format.js";
import { state } from "../state.js";

const panel = $("#explorePanel");
const DIGITS = [null, 8, 6, 5, 4, 3, 2, 1];   // slider positions; null = exact
const QUICK_EPISODES = 20;

function resultView(r) {
  const ok = r.perfect_episodes === r.episodes;
  return h("div", { class: "result-box" },
    h("span", { class: `pill ${ok ? "good" : r.step_agreement_pct > 99 ? "neutral" : "bad"}` },
      ok ? "Matches the network on every step" : "Differs from the network"),
    h("dl", { class: "stats", style: "margin-top:8px" },
      h("dt", {}, "Same move"), h("dd", {}, pct(r.step_agreement_pct, 3), h("span", { class: "ci" }, ci(r.step_agreement_ci95))),
      h("dt", {}, "Games matched at every step"), h("dd", {}, `${r.perfect_episodes} / ${r.episodes}`),
      h("dt", {}, "Return when the program plays"), h("dd", {}, `${r.program_mean_return}`,
        h("span", { class: "ci" }, `network: ${r.network_mean_return}`)),
      h("dt", {}, "Program size"), h("dd", {}, `${r.ast_nodes.toLocaleString()} AST nodes`),
      h("dd", { class: "note" }, `First ${r.episodes} test games (seeds ${r.seeds[0]}–${r.seeds[1] - 1}).`)));
}

function errorView(err) {
  return h("p", { class: "error" }, err.message);
}

export function renderExplore(onPlayCustom, currentCode) {
  panel.innerHTML = "";

  // -- rounding explorer ------------------------------------------------------
  let generated = null;
  const codeBox = h("pre", { class: "code-view" });
  const slider = h("input", { type: "range", min: 0, max: DIGITS.length - 1, step: 1, value: 0, "aria-label": "Rounding" });
  const sliderLabel = h("span", { class: "num", style: "min-width:120px" }, "exact");
  const roundOut = h("div");
  const checkRound = h("button", { class: "btn", type: "button" }, `Check on ${QUICK_EPISODES} games`);
  const playRound = h("button", { class: "btn primary", type: "button" }, "Play it");

  let pending = 0;
  async function regenerate() {
    const digits = DIGITS[Number(slider.value)];
    sliderLabel.textContent = digits === null ? "exact" : `${digits} significant digit${digits > 1 ? "s" : ""}`;
    const ticket = ++pending;
    roundOut.replaceChildren(loading("Decompiling the network…"));
    try {
      const r = await api.decompile({ env: state.envId, seed: state.seed, digits, certified: true });
      if (ticket !== pending) return;
      generated = { ...r, label: digits === null ? "Certified (regenerated)" : `Certified, ${digits} digits (regenerated)` };
      codeBox.textContent = r.code;
      roundOut.replaceChildren(h("p", { class: "muted small" },
        `${r.ast_nodes.toLocaleString()} AST nodes · ${r.neurons.switching} switching neurons kept as code lines.`));
    } catch (err) {
      if (ticket === pending) roundOut.replaceChildren(errorView(err));
    }
  }
  slider.addEventListener("change", regenerate);
  slider.addEventListener("input", () => {
    const d = DIGITS[Number(slider.value)];
    sliderLabel.textContent = d === null ? "exact" : `${d} significant digit${d > 1 ? "s" : ""}`;
  });
  checkRound.addEventListener("click", () => check(generated?.code, roundOut, checkRound));
  playRound.addEventListener("click", () => generated && onPlayCustom(generated.code, generated.label));

  // -- program editor ---------------------------------------------------------
  const editor = h("textarea", { spellcheck: "false", "aria-label": "Program source" });
  editor.value = currentCode() || "";
  const editOut = h("div");
  const loadBtn = h("button", { class: "btn ghost", type: "button" }, "Load current program");
  const checkEdit = h("button", { class: "btn", type: "button" }, `Check on ${QUICK_EPISODES} games`);
  const playEdit = h("button", { class: "btn primary", type: "button" }, "Play it");
  loadBtn.addEventListener("click", () => { editor.value = currentCode() || ""; });
  checkEdit.addEventListener("click", () => check(editor.value, editOut, checkEdit));
  playEdit.addEventListener("click", () => onPlayCustom(editor.value, "Your edited program"));

  async function check(code, out, btn) {
    if (!code) return;
    btn.disabled = true;
    out.replaceChildren(loading(`Playing ${QUICK_EPISODES} games with the network and the program…`));
    try {
      const r = await api.evaluate({ env: state.envId, seed: state.seed, code, episodes: QUICK_EPISODES });
      out.replaceChildren(resultView(r));
    } catch (err) {
      out.replaceChildren(errorView(err));
    } finally {
      btn.disabled = false;
    }
  }

  panel.append(h("div", { class: "explore-grid" },
    h("section", {},
      h("h3", {}, "Round the exact program"),
      h("p", { class: "muted small" },
        `Regenerates agent ${state.seed}'s certified program from its weights with coefficients rounded to fewer digits. `
        + "Shorter numbers are easier to read, but the program stops being exact: watch where it starts to differ."),
      h("div", { class: "slider-row" }, h("span", { class: "muted small" }, "exact"), slider, sliderLabel),
      roundOut, codeBox,
      h("div", { class: "btn-row" }, checkRound, playRound)),
    h("section", {},
      h("h3", {}, "Edit a program"),
      h("p", { class: "muted small", html:
        `Change any line, for example a threshold or a coefficient, and check the result against the real network. `
        + `The program must define <code>${escapeHtml("def decompiled_policy(obs):")}</code> and return an action number.` }),
      editor,
      h("div", { class: "btn-row" }, loadBtn, checkEdit, playEdit),
      editOut)));
  regenerate();
}
