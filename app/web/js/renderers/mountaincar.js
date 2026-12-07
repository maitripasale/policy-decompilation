// MountainCar-v0: obs = [position, velocity]; position in [-1.2, 0.6], flag at 0.5.
// The hill is y = sin(3x) (gymnasium draws it as 0.45 sin(3x) + 0.55).
import { arrow, clear, label } from "./canvas.js";

const MIN_X = -1.2;
const MAX_X = 0.6;
const GOAL_X = 0.5;
const hill = (x) => Math.sin(3 * x) * 0.45 + 0.55;

export function drawMountainCar(ctx, w, h, obs, opt) {
  const c = opt.colors;
  clear(ctx, w, h, c);
  const [pos, vel] = obs;
  const pad = w * 0.05;
  const sx = (w - 2 * pad) / (MAX_X - MIN_X);
  const sy = h * 0.72;
  const toX = (x) => pad + (x - MIN_X) * sx;
  const toY = (y) => h * 0.92 - y * sy;

  // ground
  ctx.beginPath();
  for (let i = 0; i <= 120; i++) {
    const x = MIN_X + ((MAX_X - MIN_X) * i) / 120;
    const px = toX(x), py = toY(hill(x));
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.lineTo(toX(MAX_X), h);
  ctx.lineTo(toX(MIN_X), h);
  ctx.closePath();
  ctx.fillStyle = c.faint;
  ctx.globalAlpha = 0.35;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = c.faint;
  ctx.lineWidth = 2;
  ctx.stroke();

  // flag
  const fx = toX(GOAL_X), fy = toY(hill(GOAL_X));
  ctx.strokeStyle = c.ink;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(fx, fy);
  ctx.lineTo(fx, fy - 34);
  ctx.stroke();
  ctx.fillStyle = c.good;
  ctx.beginPath();
  ctx.moveTo(fx, fy - 34);
  ctx.lineTo(fx + 18, fy - 28);
  ctx.lineTo(fx, fy - 22);
  ctx.closePath();
  ctx.fill();

  // car, tilted with the slope
  const px = toX(pos), py = toY(hill(pos));
  const slope = Math.atan2(Math.cos(3 * pos) * 3 * 0.45 * sy, sx);
  const carW = Math.max(34, w * 0.07), carH = carW * 0.45;
  ctx.save();
  ctx.translate(px, py);
  ctx.rotate(-slope);
  ctx.fillStyle = opt.color;
  ctx.beginPath();
  ctx.roundRect(-carW / 2, -carH - 6, carW, carH, 5);
  ctx.fill();
  ctx.fillStyle = c.ink;
  for (const wx of [-carW * 0.3, carW * 0.3]) {
    ctx.beginPath();
    ctx.arc(wx, -5, 5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // action: push left (0), none (1), push right (2)
  const dirOf = (a) => (a === 0 ? -1 : a === 2 ? 1 : 0);
  const d = dirOf(opt.action);
  if (d) arrow(ctx, px + d * (carW / 2 + 4), py - carH - 22, d, 30, opt.color);
  else if (opt.action === 1) label(ctx, "coast", px, py - carH - 22, opt.color, "center");
  if (opt.other !== null && opt.other !== undefined && opt.other !== opt.action) {
    const od = dirOf(opt.other);
    if (od) arrow(ctx, px + od * (carW / 2 + 4), py - carH - 40, od, 24, c.bad);
    else label(ctx, "coast", px, py - carH - 40, c.bad, "center");
  }
  label(ctx, `position ${pos.toFixed(3)}   velocity ${vel.toFixed(4)}`, 12, 18, c.text3);
}
