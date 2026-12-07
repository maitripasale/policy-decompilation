// Application state with change subscriptions, mirrored to the URL hash so a
// view can be bookmarked or shared (#env=CartPole-v1&seed=0&method=...&game=1000).

const listeners = new Set();

export const state = {
  catalog: null,        // /api/catalog
  results: {},          // env -> /api/results/<env>
  envId: null,
  seed: 0,
  method: null,         // saved program name, or "custom"
  custom: null,         // { code, label } when playing an edited / regenerated program
  gameSeed: null,
  episode: null,        // /api/episode reply
  t: 0,                 // current step in the replay
  playing: false,
  speed: 1,
  followProg: false,    // timeline marks and code highlight follow the program's game
};

export function setState(patch) {
  Object.assign(state, patch);
  for (const fn of listeners) fn(patch);
}

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function env() {
  return state.catalog?.environments.find((e) => e.id === state.envId) ?? null;
}

export function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return {
    env: p.get("env"),
    seed: p.has("seed") ? Number(p.get("seed")) : null,
    method: p.get("method"),
    game: p.has("game") ? Number(p.get("game")) : null,
  };
}

export function writeHash() {
  const p = new URLSearchParams();
  if (state.envId) p.set("env", state.envId);
  p.set("seed", state.seed);
  if (state.method && state.method !== "custom") p.set("method", state.method);
  if (state.gameSeed !== null) p.set("game", state.gameSeed);
  history.replaceState(null, "", `#${p}`);
}
