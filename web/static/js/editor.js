/**
 * Canvas 边界框编辑器 — 原图像素坐标系
 */
class BBoxEditor {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.image = null;
    this.imgW = 0;
    this.imgH = 0;
    this.scale = 1;
    this.offsetX = 0;
    this.offsetY = 0;
    this.boxes = [];
    this.selectedId = null;
    this.defaultLabel = "object";
    this.mode = "select"; // select | create
    this._drag = null;
    this._onChange = null;
    this._onSelect = null;

    this._onMouseDown = this._onMouseDown.bind(this);
    this._onMouseMove = this._onMouseMove.bind(this);
    this._onMouseUp = this._onMouseUp.bind(this);
    canvas.addEventListener("mousedown", this._onMouseDown);
    window.addEventListener("mousemove", this._onMouseMove);
    window.addEventListener("mouseup", this._onMouseUp);
  }

  onChange(fn) {
    this._onChange = fn;
  }

  onSelect(fn) {
    this._onSelect = fn;
  }

  _notifySelect() {
    if (this._onSelect) this._onSelect(this.getSelected());
  }

  setDefaultLabel(label) {
    this.defaultLabel = label || "object";
  }

  setMode(mode) {
    this.mode = mode;
    this.canvas.style.cursor = mode === "create" ? "crosshair" : "default";
  }

  _emit() {
    if (this._onChange) this._onChange(this.getObjects());
  }

  _uid() {
    return "b" + Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
  }

  async loadImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        this.image = img;
        this.imgW = img.naturalWidth;
        this.imgH = img.naturalHeight;
        this._fitCanvas();
        this.redraw();
        resolve({ width: this.imgW, height: this.imgH });
      };
      img.onerror = reject;
      img.src = url;
    });
  }

  setBoxes(objects) {
    this.boxes = (objects || [])
      .filter((o) => Array.isArray(o.bbox) && o.bbox.length === 4)
      .map((o) => ({
        id: o.id || this._uid(),
        label: o.label || this.defaultLabel,
        confidence: o.confidence ?? 1,
        bbox: o.bbox.slice(),
      }));
    this.selectedId = this.boxes.length ? this.boxes[0].id : null;
    this.redraw();
    this._emit();
  }

  getObjects() {
    return this.boxes.map((b) => ({
      label: b.label,
      confidence: b.confidence,
      bbox: b.bbox.map((v) => Math.round(v)),
      valid: true,
    }));
  }

  getSelected() {
    return this.boxes.find((b) => b.id === this.selectedId) || null;
  }

  deleteSelected() {
    if (!this.selectedId) return false;
    this.boxes = this.boxes.filter((b) => b.id !== this.selectedId);
    this.selectedId = this.boxes.length ? this.boxes[0].id : null;
    this.redraw();
    this._emit();
    this._notifySelect();
    return true;
  }

  addBox(x1, y1, x2, y2, label) {
    const b = this._clampBox(x1, y1, x2, y2);
    if (b[2] - b[0] < 8 || b[3] - b[1] < 8) return null;
    const box = {
      id: this._uid(),
      label: label || this.defaultLabel,
      confidence: 1,
      bbox: b,
    };
    this.boxes.push(box);
    this.selectedId = box.id;
    this.redraw();
    this._emit();
    return box;
  }

  _fitCanvas() {
    const parent = this.canvas.parentElement;
    const maxW = parent.clientWidth - 4;
    const maxH = parent.clientHeight - 4;
    this.scale = Math.min(maxW / this.imgW, maxH / this.imgH, 1);
    const cw = Math.round(this.imgW * this.scale);
    const ch = Math.round(this.imgH * this.scale);
    this.canvas.width = cw;
    this.canvas.height = ch;
    this.offsetX = 0;
    this.offsetY = 0;
  }

  resize() {
    if (this.image) {
      this._fitCanvas();
      this.redraw();
    }
  }

  _toCanvas(x, y) {
    return [x * this.scale + this.offsetX, y * this.scale + this.offsetY];
  }

  _toImage(cx, cy) {
    return [(cx - this.offsetX) / this.scale, (cy - this.offsetY) / this.scale];
  }

  _clampBox(x1, y1, x2, y2) {
    let a = Math.min(x1, x2);
    let b = Math.min(y1, y2);
    let c = Math.max(x1, x2);
    let d = Math.max(y1, y2);
    a = Math.max(0, Math.min(a, this.imgW));
    b = Math.max(0, Math.min(b, this.imgH));
    c = Math.max(0, Math.min(c, this.imgW));
    d = Math.max(0, Math.min(d, this.imgH));
    if (c - a < 8) c = Math.min(this.imgW, a + 8);
    if (d - b < 8) d = Math.min(this.imgH, b + 8);
    return [a, b, c, d];
  }

  _hitHandle(b, ix, iy) {
    const [x1, y1] = this._toCanvas(b.bbox[0], b.bbox[1]);
    const [x2, y2] = this._toCanvas(b.bbox[2], b.bbox[3]);
    const hs = 7;
    const pts = [
      [x1, y1, "tl"],
      [x2, y1, "tr"],
      [x2, y2, "br"],
      [x1, y2, "bl"],
    ];
    for (const [px, py, h] of pts) {
      if (Math.abs(ix - px) <= hs && Math.abs(iy - py) <= hs) return h;
    }
    return null;
  }

  _hitBox(b, ix, iy) {
    const [x1, y1] = this._toCanvas(b.bbox[0], b.bbox[1]);
    const [x2, y2] = this._toCanvas(b.bbox[2], b.bbox[3]);
    return ix >= x1 && ix <= x2 && iy >= y1 && iy <= y2;
  }

  _onMouseDown(e) {
    if (!this.image) return;
    const rect = this.canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    const [ix, iy] = this._toImage(cx, cy);

    if (this.mode === "create") {
      this._drag = { type: "create", x0: ix, y0: iy, x1: ix, y1: iy };
      return;
    }

    for (let i = this.boxes.length - 1; i >= 0; i--) {
      const b = this.boxes[i];
      const h = this._hitHandle(b, cx, cy);
      if (h) {
        this.selectedId = b.id;
        this._drag = { type: "resize", id: b.id, handle: h, start: b.bbox.slice(), ix, iy };
        this.redraw();
        this._notifySelect();
        return;
      }
    }
    for (let i = this.boxes.length - 1; i >= 0; i--) {
      const b = this.boxes[i];
      if (this._hitBox(b, cx, cy)) {
        this.selectedId = b.id;
        this._drag = { type: "move", id: b.id, start: b.bbox.slice(), ix, iy };
        this.redraw();
        this._notifySelect();
        return;
      }
    }
    this.selectedId = null;
    this.redraw();
    this._notifySelect();
  }

  _onMouseMove(e) {
    if (!this._drag || !this.image) return;
    const rect = this.canvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;
    const [ix, iy] = this._toImage(cx, cy);
    const d = this._drag;

    if (d.type === "create") {
      d.x1 = ix;
      d.y1 = iy;
      this.redraw(d);
      return;
    }

    const box = this.boxes.find((b) => b.id === d.id);
    if (!box) return;
    const dx = ix - d.ix;
    const dy = iy - d.iy;

    if (d.type === "move") {
      let [x1, y1, x2, y2] = d.start;
      const w = x2 - x1;
      const h = y2 - y1;
      x1 += dx;
      y1 += dy;
      x2 = x1 + w;
      y2 = y1 + h;
      if (x1 < 0) { x2 -= x1; x1 = 0; }
      if (y1 < 0) { y2 -= y1; y1 = 0; }
      if (x2 > this.imgW) { x1 -= x2 - this.imgW; x2 = this.imgW; }
      if (y2 > this.imgH) { y1 -= y2 - this.imgH; y2 = this.imgH; }
      box.bbox = [x1, y1, x2, y2];
    } else if (d.type === "resize") {
      let [x1, y1, x2, y2] = d.start;
      if (d.handle.includes("l")) x1 += dx;
      if (d.handle.includes("r")) x2 += dx;
      if (d.handle.includes("t")) y1 += dy;
      if (d.handle.includes("b")) y2 += dy;
      box.bbox = this._clampBox(x1, y1, x2, y2);
    }
    this.redraw();
  }

  _onMouseUp() {
    if (!this._drag) return;
    const d = this._drag;
    if (d.type === "create") {
      const nb = this.addBox(d.x0, d.y0, d.x1, d.y1, this.defaultLabel);
      if (nb) this.setMode("select");
    } else {
      this._emit();
    }
    this._drag = null;
    this.redraw();
  }

  redraw(previewDrag) {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    if (!this.image) return;

    ctx.drawImage(this.image, 0, 0, this.canvas.width, this.canvas.height);

    for (const b of this.boxes) {
      const sel = b.id === this.selectedId;
      this._drawBox(b, sel);
    }

    if (previewDrag && previewDrag.type === "create") {
      const [x1, y1, x2, y2] = this._clampBox(
        previewDrag.x0, previewDrag.y0, previewDrag.x1, previewDrag.y1
      );
      const [cx1, cy1] = this._toCanvas(x1, y1);
      const [cx2, cy2] = this._toCanvas(x2, y2);
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(cx1, cy1, cx2 - cx1, cy2 - cy1);
      ctx.setLineDash([]);
    }
  }

  _drawBox(b, selected) {
    const [cx1, cy1] = this._toCanvas(b.bbox[0], b.bbox[1]);
    const [cx2, cy2] = this._toCanvas(b.bbox[2], b.bbox[3]);
    const w = cx2 - cx1;
    const h = cy2 - cy1;
    const color = selected ? "#3b82f6" : "#22c55e";

    this.ctx.strokeStyle = color;
    this.ctx.lineWidth = selected ? 2.5 : 2;
    this.ctx.strokeRect(cx1, cy1, w, h);

    this.ctx.fillStyle = color + "22";
    this.ctx.fillRect(cx1, cy1, w, h);

    const label = `${b.label}${selected ? " ✦" : ""}`;
    this.ctx.font = "12px sans-serif";
    const tw = this.ctx.measureText(label).width + 8;
    this.ctx.fillStyle = color;
    this.ctx.fillRect(cx1, cy1 - 18, tw, 18);
    this.ctx.fillStyle = "#fff";
    this.ctx.fillText(label, cx1 + 4, cy1 - 5);

    if (selected) {
      const hs = 5;
      const corners = [[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]];
      this.ctx.fillStyle = "#fff";
      this.ctx.strokeStyle = color;
      for (const [px, py] of corners) {
        this.ctx.fillRect(px - hs, py - hs, hs * 2, hs * 2);
        this.ctx.strokeRect(px - hs, py - hs, hs * 2, hs * 2);
      }
    }
  }
}

window.BBoxEditor = BBoxEditor;
