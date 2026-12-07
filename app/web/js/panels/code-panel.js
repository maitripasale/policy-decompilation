// Source view of the current program. While the replay runs it shows what the
// program did at this step:
//   decision trees  -> the lines on the path that was taken are highlighted
//   weight programs -> neurons that are 0 (switched off) at this step are greyed
import { $, escapeHtml, toast } from "../util/dom.js";
import { methodLabel } from "../util/format.js";
import { state, subscribe } from "../state.js";
import { followedGame } from "../replay/player.js";

const view = $("#codeView");
const meta = $("#codeMeta");
const hint = $("#codeHint");
let lineEls = [];
let currentCode = "";
let lastHl = "";

const KEYWORDS = /\b(def|return|if|else|elif|and|or|not|import|max|min)\b/g;

function highlightLine(text) {
  const commentAt = text.indexOf("#");
  const code = commentAt >= 0 ? text.slice(0, commentAt) : text;
  const comment = commentAt >= 0 ? text.slice(commentAt) : "";
  let html = escapeHtml(code)
    .replace(/\b(\d+\.?\d*(?:e[-+]?\d+)?)\b/gi, '<span class="nu">$1</span>')
    .replace(KEYWORDS, '<span class="kw">$1</span>')
    .replace(/\b(L\d+_N\d+)\b/g, '<span class="nn">$1</span>');
  if (comment) html += `<span class="cm">${escapeHtml(comment)}</span>`;
  return html;
}

export function showCode(code, { label, astNodes, branching } = {}) {
  currentCode = code;
  lastHl = "";
  const lines = code.replace(/\n$/, "").split("\n");
  view.innerHTML = lines.map((l) => `<span class="ln">${highlightLine(l)}</span>`).join("");
  lineEls = [...view.children];
  meta.textContent = `${label ?? ""} · ${lines.length} lines · ${astNodes ?? "?"} AST nodes`;
  hint.textContent = branching
    ? "Highlighted: the branch the program took at the current step."
    : "Each line computes one neuron of the network. Greyed lines are neurons that are switched off (zero) at the current step.";
  updateHighlight();
}

function updateHighlight() {
  const game = followedGame();
  if (!game || !lineEls.length) return;
  const step = game.steps[Math.min(state.t, game.steps.length - 1)];
  const hl = new Set(step && !step.final ? step.lines || [] : []);
  const off = new Set(step && !step.final ? step.off || [] : []);
  const key = [...hl].join(",") + "|" + [...off].join(",");
  if (key === lastHl) return;
  lastHl = key;
  lineEls.forEach((el, i) => {
    el.classList.toggle("hl", hl.has(i + 1));
    el.classList.toggle("off", off.has(i + 1));
  });
  if (hl.size && !state.playing) {
    const deepest = Math.max(...hl);
    lineEls[deepest - 1]?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  } else if (hl.size) {
    const deepest = Math.max(...hl);
    const el = lineEls[deepest - 1];
    if (el) {
      const top = el.offsetTop - view.offsetTop;
      if (top < view.scrollTop || top > view.scrollTop + view.clientHeight - 30) view.scrollTop = top - 60;
    }
  }
}

export function initCodePanel() {
  $("#copyCode").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(currentCode);
      toast("Program copied");
    } catch {
      toast("Copy failed: select the code and copy it manually");
    }
  });
  subscribe((patch) => {
    if ("t" in patch || "episode" in patch || "followProg" in patch) updateHighlight();
  });
}

export function codeLabel() {
  return state.method === "custom" ? (state.custom?.label ?? "Your program") : methodLabel(state.method ?? "");
}
