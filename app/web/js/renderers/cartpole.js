// CartPole-v1: obs = [cart_x, cart_v, pole_theta, pole_omega].
// The episode ends when |cart_x| > 2.4 or |pole_theta| > 12 degrees.
import { arrow, clear, label } from "./canvas.js";

const X_LIMIT = 2.4;
const THETA_LIMIT = (12 * Math.PI) / 180;

export function drawCartPole(ctx, w, h, obs, opt) {
  const c = opt.colors;
  clear(ctx, w, h, c);
  const [x, , theta] = obs;
  const scale = (w * 0.86) / (2 * X_LIMIT);
  const cx = w / 2 + x * scale;
  const trackY = h * 0.72;

  // track and limits
  ctx.strokeStyle = c.faint;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(w * 0.04, trackY);
  ctx.lineTo(w * 0.96, trackY);
  ctx.stroke();
  for (const lim of [-X_LIMIT, X_LIMIT]) {
    const lx = w / 2 + lim * scale;
    ctx.beginPath();
    ctx.moveTo(lx, trackY - 10);
    ctx.lineTo(lx, trackY + 10);
    ctx.stroke();
  }

  // safe-angle wedge
  const poleLen = Math.min(h * 0.55, scale * 1.2);
  const pivotY = trackY - 16;
  ctx.fillStyle = c.faint;
  ctx.globalAlpha = 0.25;
  ctx.beginPath();
  ctx.moveTo(cx, pivotY);
  ctx.arc(cx, pivotY, poleLen, -Math.PI / 2 - THETA_LIMIT, -Math.PI / 2 + THETA_LIMIT);
  ctx.closePath();
  ctx.fill();
  ctx.globalAlpha = 1;

  // cart
  const cartW = Math.max(44, scale * 0.5);
  const cartH = cartW * 0.5;
  ctx.fillStyle = opt.color;
  ctx.beginPath();
  ctx.roundRect(cx - cartW / 2, trackY - cartH / 2 - 8, cartW, cartH, 6);
  ctx.fill();

  // pole (theta > 0 leans right)
  const tipX = cx + poleLen * Math.sin(theta);
  const tipY = pivotY - poleLen * Math.cos(theta);
  ctx.strokeStyle = c.ink;
  ctx.lineWidth = Math.max(5, cartW * 0.11);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(cx, pivotY);
  ctx.lineTo(tipX, tipY);
  ctx.stroke();
  ctx.fillStyle = c.bg;
  ctx.beginPath();
  ctx.arc(cx, pivotY, 4, 0, Math.PI * 2);
  ctx.fill();

  // action: push left (0) / right (1)
  if (opt.action !== null && opt.action !== undefined) {
    const dir = opt.action === 1 ? 1 : -1;
    arrow(ctx, cx + dir * (cartW / 2 + 6), trackY - 8, dir, 34, opt.color);
  }
  if (opt.other !== null && opt.other !== undefined && opt.other !== opt.action) {
    const dir = opt.other === 1 ? 1 : -1;
    arrow(ctx, cx + dir * (cartW / 2 + 6), trackY + 18, dir, 26, c.bad);
  }
  label(ctx, `x ${x.toFixed(2)}   angle ${((theta * 180) / Math.PI).toFixed(1)}°`, 12, 18, c.text3);
}
