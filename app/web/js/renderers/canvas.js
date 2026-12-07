// Canvas plumbing shared by the game renderers: crisp drawing on high-DPI
// screens, colours taken from the CSS theme, and a small arrow helper.

export function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export function themeColors() {
  const s = getComputedStyle(document.documentElement);
  const v = (name) => s.getPropertyValue(name).trim();
  return {
    bg: v("--canvas-bg"), ink: v("--canvas-ink"), faint: v("--canvas-faint"),
    net: v("--net"), prog: v("--prog"), bad: v("--bad"), good: v("--good"), text3: v("--text-3"),
  };
}

/** Horizontal arrow from (x, y) pointing left (dir = -1) or right (dir = +1). */
export function arrow(ctx, x, y, dir, len, color) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  const tip = x + dir * len;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(tip - dir * 8, y);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(tip, y);
  ctx.lineTo(tip - dir * 10, y - 6);
  ctx.lineTo(tip - dir * 10, y + 6);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

export function label(ctx, text, x, y, color, align = "left", size = 12) {
  ctx.save();
  ctx.fillStyle = color;
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y);
  ctx.restore();
}

export function clear(ctx, w, h, c) {
  ctx.fillStyle = c.bg;
  ctx.fillRect(0, 0, w, h);
}
