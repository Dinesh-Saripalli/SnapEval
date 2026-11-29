// Drag four handles onto the board's outer corners; an 8x8 grid previews the result.
import { apply, homography, orderClockwise, squareCorners, type Point } from "./homography";

const HANDLE_HIT = 36; // touch radius in CSS pixels
const LOUPE = 110; // magnifier diameter in CSS pixels
const ZOOM = 3;
const PAD = 0.08; // margin around the photo (fraction of its longer side) so corners just outside the frame stay reachable

export class CornerEditor {
  private ctx: CanvasRenderingContext2D;
  private scale = 1; // image px -> CSS px
  private pad = 0; // in image pixels
  private dragging = -1;
  private pointer: Point | null = null;
  corners: Point[] = [];

  constructor(private canvas: HTMLCanvasElement, private image: HTMLCanvasElement, initial?: Point[]) {
    this.ctx = canvas.getContext("2d")!;
    const { width: w, height: h } = image;
    const inset = 0.15;
    this.pad = PAD * Math.max(w, h);
    // A board corner can lie just outside the photo; keep it where it is unless it's beyond the margin.
    const clamp = (p: Point) => ({
      x: Math.max(-this.pad, Math.min(w + this.pad, p.x)),
      y: Math.max(-this.pad, Math.min(h + this.pad, p.y)),
    });
    this.corners = initial
      ? initial.map(clamp)
      : [
          { x: w * inset, y: h * inset },
          { x: w * (1 - inset), y: h * inset },
          { x: w * (1 - inset), y: h * (1 - inset) },
          { x: w * inset, y: h * (1 - inset) },
        ];
    canvas.addEventListener("pointerdown", this.onDown);
    canvas.addEventListener("pointermove", this.onMove);
    canvas.addEventListener("pointerup", this.onUp);
    canvas.addEventListener("pointercancel", this.onUp);
    window.addEventListener("resize", this.layout);
    this.layout();
  }

  destroy() {
    window.removeEventListener("resize", this.layout);
    this.canvas.removeEventListener("pointerdown", this.onDown);
    this.canvas.removeEventListener("pointermove", this.onMove);
    this.canvas.removeEventListener("pointerup", this.onUp);
    this.canvas.removeEventListener("pointercancel", this.onUp);
  }

  /** Corners sorted clockwise from top-left, whatever order the user dragged them into. */
  orderedCorners(): Point[] {
    return orderClockwise(this.corners);
  }

  private layout = () => {
    const box = this.canvas.parentElement!.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const fullW = this.image.width + 2 * this.pad;
    const fullH = this.image.height + 2 * this.pad;
    this.scale = Math.min(box.width / fullW, box.height / fullH);
    const cssW = fullW * this.scale;
    const cssH = fullH * this.scale;
    this.canvas.style.width = `${cssW}px`;
    this.canvas.style.height = `${cssH}px`;
    this.canvas.width = Math.round(cssW * dpr);
    this.canvas.height = Math.round(cssH * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.draw();
  };

  private toImage(e: PointerEvent): Point {
    const r = this.canvas.getBoundingClientRect();
    return { x: (e.clientX - r.left) / this.scale - this.pad, y: (e.clientY - r.top) / this.scale - this.pad };
  }

  private onDown = (e: PointerEvent) => {
    const p = this.toImage(e);
    let best = -1;
    let bestD = HANDLE_HIT / this.scale;
    this.corners.forEach((c, i) => {
      const d = Math.hypot(c.x - p.x, c.y - p.y);
      if (d < bestD) {
        best = i;
        bestD = d;
      }
    });
    if (best < 0) return;
    this.dragging = best;
    this.canvas.setPointerCapture(e.pointerId);
    this.pointer = p;
    e.preventDefault();
    this.draw();
  };

  private onMove = (e: PointerEvent) => {
    if (this.dragging < 0) return;
    const p = this.toImage(e);
    p.x = Math.max(-this.pad, Math.min(this.image.width + this.pad, p.x));
    p.y = Math.max(-this.pad, Math.min(this.image.height + this.pad, p.y));
    this.corners[this.dragging] = p;
    this.pointer = p;
    this.draw();
  };

  private onUp = () => {
    this.dragging = -1;
    this.pointer = null;
    this.draw();
  };

  private draw() {
    const ctx = this.ctx;
    const s = this.scale;
    const w = this.image.width * s;
    const h = this.image.height * s;
    const o = this.pad * s;
    ctx.setTransform(window.devicePixelRatio || 1, 0, 0, window.devicePixelRatio || 1, 0, 0);
    ctx.clearRect(0, 0, w + 2 * o, h + 2 * o);
    ctx.fillStyle = "#111";
    ctx.fillRect(0, 0, w + 2 * o, h + 2 * o);
    ctx.translate(o, o); // draw in photo coordinates; the margin sits around it
    ctx.drawImage(this.image, 0, 0, w, h);

    const quad = this.orderedCorners();
    let m: number[] | null = null;
    try {
      m = homography(squareCorners(8), quad);
    } catch {
      m = null; // corners on a line; skip the grid until they're moved apart
    }
    if (m) {
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = "rgba(80, 220, 140, 0.9)";
      ctx.beginPath();
      for (let i = 0; i <= 8; i++) {
        const a = apply(m, { x: i, y: 0 });
        const b = apply(m, { x: i, y: 8 });
        const c = apply(m, { x: 0, y: i });
        const d = apply(m, { x: 8, y: i });
        ctx.moveTo(a.x * s, a.y * s);
        ctx.lineTo(b.x * s, b.y * s);
        ctx.moveTo(c.x * s, c.y * s);
        ctx.lineTo(d.x * s, d.y * s);
      }
      ctx.stroke();
    }

    this.corners.forEach((c, i) => {
      ctx.beginPath();
      ctx.arc(c.x * s, c.y * s, i === this.dragging ? 14 : 11, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255, 255, 255, 0.35)";
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#ffcc33";
      ctx.stroke();
    });

    if (this.pointer) {
      ctx.translate(-o, -o);
      this.drawLoupe(this.pointer);
    }
  }

  /** Magnified view of the area under the finger, in the corner away from it. */
  private drawLoupe(p: Point) {
    const ctx = this.ctx;
    const s = this.scale;
    const w = (this.image.width + 2 * this.pad) * s;
    const r = LOUPE / 2;
    const cx = (p.x + this.pad) * s < w / 2 ? w - r - 8 : r + 8;
    const cy = r + 8;
    const srcR = r / (ZOOM * s);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.clip();
    ctx.fillStyle = "#000";
    ctx.fillRect(cx - r, cy - r, LOUPE, LOUPE);
    ctx.drawImage(this.image, p.x - srcR, p.y - srcR, srcR * 2, srcR * 2, cx - r, cy - r, LOUPE, LOUPE);
    ctx.restore();
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - 10, cy);
    ctx.lineTo(cx + 10, cy);
    ctx.moveTo(cx, cy - 10);
    ctx.lineTo(cx, cy + 10);
    ctx.strokeStyle = "#ffcc33";
    ctx.stroke();
  }
}
