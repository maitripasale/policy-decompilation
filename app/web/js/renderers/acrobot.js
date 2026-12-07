// Acrobot-v1: obs = [cos a1, sin a1, cos a2, sin a2, vel a1, vel a2].
// a1 = 0 hangs straight down; the goal is a tip height -cos(a1) - cos(a1 + a2) > 1.
// Actions apply torque -1 / 0 / +1 at the joint between the two links.
import { clear, label } from "./canvas.js";

export function drawAcrobot(ctx, w, h, obs, opt) {
  const c = opt.colors;
  clear(ctx, w, h, c);
  const a1 = Math.atan2(obs[1], obs[0]);
  const a2 = Math.atan2(obs[3], obs[2]);
  const unit = Math.min(w, h) * 0.21;
  const ox = w / 2;
  const oy = h * 0.5;

  // goal line at height 1 (one link length above the pivot)
  const goalY = oy - unit;
  ctx.strokeStyle = c.good;
  ctx.setLineDash([6, 6]);
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(w * 0.08, goalY);
  ctx.lineTo(w * 0.92, goalY);
  ctx.stroke();
  ctx.setLineDash([]);
  label(ctx, "goal", w * 0.92, goalY - 10, c.good, "right");

  // links (same geometry as gymnasium's renderer, y up)
  const p1 = [ox + unit * Math.sin(a1), oy + unit * Math.cos(a1)];
  const p2 = [p1[0] + unit * Math.sin(a1 + a2), p1[1] + unit * Math.cos(a1 + a2)];
  ctx.lineCap = "round";
  ctx.lineWidth = Math.max(7, unit * 0.14);
  ctx.strokeStyle = c.ink;
  ctx.beginPath();
  ctx.moveTo(ox, oy);
  ctx.lineTo(...p1);
  ctx.stroke();
  ctx.strokeStyle = opt.color;
  ctx.beginPath();
  ctx.moveTo(...p1);
  ctx.lineTo(...p2);
  ctx.stroke();
  for (const [x, y, r] of [[ox, oy, 6], [...p1, 6]]) {
    ctx.fillStyle = c.bg;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = c.ink;
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // torque at the middle joint: curved arrow
  const torque = (a) => (a === 0 ? -1 : a === 2 ? 1 : 0);
  const drawTorque = (a, color, r) => {
    const t = torque(a);
    if (!t) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.beginPath();
    const start = -Math.PI * 0.75, end = Math.PI * 0.25;
    ctx.arc(p1[0], p1[1], r, t > 0 ? start : end, t > 0 ? end : start, t < 0);
    ctx.stroke();
    ctx.restore();
  };
  drawTorque(opt.action, opt.color, 18);
  if (opt.other !== null && opt.other !== undefined && opt.other !== opt.action) drawTorque(opt.other, c.bad, 26);

  const height = -Math.cos(a1) - Math.cos(a1 + a2);
  const names = opt.actionNames || [];
  label(ctx, `tip height ${height.toFixed(2)} / 1.00   torque ${names[opt.action] ?? "–"}`, 12, 18, c.text3);
}
