// Thin client for the Flask backend (app/server/main.py).

async function request(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let data = null;
  try {
    data = await res.json();
  } catch {
    throw new Error(`The server sent an unreadable reply (${res.status}).`);
  }
  if (!res.ok) throw new Error(data && data.error ? data.error : `Request failed (${res.status}).`);
  return data;
}

const post = (path, body) => request(path, { method: "POST", body: JSON.stringify(body) });

export const api = {
  catalog: () => request("/api/catalog"),
  results: (env) => request(`/api/results/${encodeURIComponent(env)}`),
  program: (env, seed, method) =>
    request(`/api/program?${new URLSearchParams({ env, seed, method })}`),
  episode: (body) => post("/api/episode", body),
  evaluate: (body) => post("/api/evaluate", body),
  decompile: (body) => post("/api/decompile", body),
  regions: (env, seed, x, y) => request(`/api/regions?${new URLSearchParams({ env, seed, x, y })}`),
};
