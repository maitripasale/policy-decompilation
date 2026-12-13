// Number formatting shared by every panel.

export const pct = (v, digits = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : `${v.toFixed(digits)}%`);

export const ci = (pair, digits = 2) =>
  Array.isArray(pair) ? `${pair[0].toFixed(digits)}–${pair[1].toFixed(digits)}%` : "";

export const num = (v, digits = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(digits));

export const int = (v) => (v === null || v === undefined ? "–" : Number(v).toLocaleString());

/** Readable names for methods ("weights certified 3 digits" -> "Certified, 3 digits"). */
export function methodLabel(method) {
  const m = method;
  let r;
  if ((r = m.match(/^tree depth (\d+)$/))) return `Decision tree, depth ${r[1]}`;
  if (m === "weights certified") return "Certified (exact)";
  if (m === "weights certified tight") return "Certified, tighter bounds (exact)";
  if (m === "weights certified rules") return "Certified rules + exact formula (exact)";
  if ((r = m.match(/^weights certified (\d+) digits$/))) return `Certified, rounded to ${r[1]} digits`;
  if (m === "weights empirical") return "Empirical folding (unproven)";
  if ((r = m.match(/^weights simplified (\d+) removed$/))) return `Simplified, ${r[1]} neurons removed`;
  if ((r = m.match(/^weights simplified -(\d+) neurons$/))) return `Simplified, ${r[1]} neurons removed`;
  if (m === "baseline hand rule") return "Hand-written one-line rule";
  if (m === "custom") return "Your program";
  return m;
}

export const groupLabel = {
  tree: "Decision tree (imitates behaviour)",
  "weights certified": "Read from the weights, proven exact",
  "weights empirical": "Read from the weights, unproven",
  "weights simplified": "Read from the weights, simplified (lossy)",
  baseline: "Baselines",
};
