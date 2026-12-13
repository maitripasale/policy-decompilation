// Entry point: loads the catalog, wires the panels together and keeps the
// replay, code view and analysis tabs in step with the current selection.
import { api } from "./api.js";
import { $, $$, h, loading, toast } from "./util/dom.js";
import { env, readHash, setState, state, writeHash } from "./state.js";
import { clearStages, initPlayer, play, pause } from "./replay/player.js";
import { codeLabel, initCodePanel, showCode } from "./panels/code-panel.js";
import { fillAgents, fillMethods, initSetup, readGameSeed, setBusy, setGameSeed, showError, showStats } from "./panels/setup.js";
import { renderResults } from "./panels/results.js";
import { renderChart } from "./panels/chart.js";
import { renderFailures } from "./panels/failures.js";
import { renderRegions } from "./panels/regions.js";
import { renderExplore } from "./panels/explore.js";
import { renderAbout } from "./panels/about.js";

const DEFAULT_METHOD = "weights certified";
let activeTab = "results";
let currentCode = "";
let runTicket = 0;

// ---------------------------------------------------------------- theme
function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("pd-theme"); } catch { /* storage unavailable */ }
  if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
  $("#themeToggle").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("pd-theme", next); } catch { /* ignore */ }
    document.dispatchEvent(new Event("themechange"));
    renderTab();
  });
}

// ---------------------------------------------------------------- tabs
function initTabs() {
  $$("#tabs [role=tab]").forEach((btn) => btn.addEventListener("click", () => {
    activeTab = btn.dataset.tab;
    $$("#tabs [role=tab]").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
    $$(".tab-panel").forEach((p) => { p.hidden = p.dataset.panel !== activeTab; });
    renderTab();
  }));
}

function renderTab() {
  const res = state.results[state.envId];
  if (activeTab === "results") renderResults(res, selectProgram);
  if (activeTab === "chart") renderChart(res, selectProgram);
  if (activeTab === "regions") renderRegions();
  if (activeTab === "failures") renderFailures(res);
  if (activeTab === "explore") renderExplore(playCustom, () => currentCode);
  if (activeTab === "about") renderAbout();
}

// ---------------------------------------------------------------- environment tabs
function renderEnvTabs() {
  const nav = $("#envTabs");
  nav.replaceChildren(...state.catalog.environments.map((e) => h("button", {
    type: "button", role: "tab", "aria-selected": String(e.id === state.envId),
    onclick: () => e.id !== state.envId && selectEnv(e.id),
  }, e.title)));
}

async function selectEnv(envId, { seed = null, method = null, game = null } = {}) {
  pause();
  const e = state.catalog.environments.find((x) => x.id === envId);
  const agentSeed = e.agents.some((a) => a.seed === seed) ? seed : e.agents[0].seed;
  setState({ envId, seed: agentSeed, episode: null, t: 0, custom: null, method: null });
  renderEnvTabs();
  clearStages();
  $("#resultsPanel").replaceChildren(loading("Loading results…"));
  if (!state.results[envId]) {
    try {
      state.results[envId] = await api.results(envId);
    } catch (err) {
      showError(err.message);
      return;
    }
  }
  const agent = state.results[envId].agents.find((a) => a.seed === agentSeed);
  const ok = (m) => agent.methods.some((x) => x.method === m);
  setState({ method: ok(method) ? method : DEFAULT_METHOD });
  fillAgents();
  fillMethods();
  setGameSeed(Number.isInteger(game) ? game : e.test_seeds[0]);
  renderTab();
  await run();
}

// ---------------------------------------------------------------- selection
async function selectProgram(seed, method) {
  const changedAgent = seed !== state.seed;
  setState({ seed, method, custom: null });
  if (changedAgent) fillAgents();
  fillMethods();
  window.scrollTo({ top: 0, behavior: "smooth" });
  renderTab();
  await run();
}

function playCustom(code, label) {
  setState({ method: "custom", custom: { code, label } });
  fillMethods();
  window.scrollTo({ top: 0, behavior: "smooth" });
  run();
}

// ---------------------------------------------------------------- run an episode
async function run() {
  const e = env();
  if (!e || !state.method) return;
  const gameSeed = readGameSeed();
  if (gameSeed === null) { showError("The game seed must be a whole number ≥ 0."); return; }
  showError("");
  showStats();
  pause();
  setBusy(true);
  const ticket = ++runTicket;
  const body = { env: state.envId, seed: state.seed, game_seed: gameSeed };
  if (state.method === "custom") body.code = state.custom.code; else body.method = state.method;
  try {
    const [episode, program] = await Promise.all([
      api.episode(body),
      state.method === "custom"
        ? Promise.resolve({ code: state.custom.code, ast_nodes: null, branching: null })
        : api.program(state.envId, state.seed, state.method),
    ]);
    if (ticket !== runTicket) return;
    currentCode = program.code;
    setState({ gameSeed, episode, t: 0 });
    showCode(program.code, {
      label: codeLabel(), astNodes: program.ast_nodes ?? episode.ast_nodes,
      branching: program.branching ?? episode.branching,
    });
    writeHash();
    play();
  } catch (err) {
    if (ticket === runTicket) showError(err.message);
  } finally {
    if (ticket === runTicket) setBusy(false);
  }
}

// ---------------------------------------------------------------- start
async function start() {
  initTheme();
  initTabs();
  initPlayer();
  initCodePanel();
  initSetup({
    onAgent: (seed) => {
      const agent = state.results[state.envId].agents.find((a) => a.seed === seed);
      const keep = agent.methods.some((m) => m.method === state.method);
      setState({ seed, method: keep ? state.method : DEFAULT_METHOD, custom: null });
      fillMethods();
      renderTab();
      run();
    },
    onMethod: (method) => {
      if (method === "custom") return;
      setState({ method, custom: null });
      fillMethods();
      if (activeTab === "chart") renderTab();
      run();
    },
    onRun: run,
    onRandom: () => {
      const e = env();
      setGameSeed(10000 + Math.floor(Math.random() * 90000));
      toast(`Game ${readGameSeed()}: outside every seed range used to decompile, test or evaluate ${e.title}`);
      run();
    },
  });

  try {
    const catalog = await api.catalog();
    if (!catalog.environments.length) throw new Error("No benchmark results found. Run benchmark.py first.");
    setState({ catalog });
  } catch (err) {
    showError(`Could not reach the backend: ${err.message}`);
    return;
  }
  // A pasted or edited link (only the #hash changes) reloads the selection it names.
  window.addEventListener("hashchange", () => {
    const h2 = readHash();
    if (!state.catalog.environments.some((e) => e.id === h2.env)) return;
    if (h2.env === state.envId && h2.seed === state.seed && h2.method === state.method && h2.game === state.gameSeed) return;
    selectEnv(h2.env, { seed: h2.seed, method: h2.method, game: h2.game });
  });

  const hash = readHash();
  const envId = state.catalog.environments.some((e) => e.id === hash.env) ? hash.env : state.catalog.environments[0].id;
  await selectEnv(envId, { seed: hash.seed, method: hash.method, game: hash.game });
}

start();
