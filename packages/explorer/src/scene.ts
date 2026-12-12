import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

export interface PointStyle {
  colour: string;
  size: number;
  alpha: number;
}

export interface Edge {
  a: ArrayLike<number>;
  b: ArrayLike<number>;
  label?: string;
  colour: string;
  directed?: boolean;
}

export interface Label {
  at: ArrayLike<number>;
  text: string;
  kind: "strong" | "edge" | "axis" | "";
}

const VERT = `
  attribute float size; attribute float alpha; attribute vec3 colour;
  varying float vAlpha; varying vec3 vColour;
  uniform float pixelRatio;
  void main() {
    vAlpha = alpha; vColour = colour;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = size * pixelRatio * clamp(4.2 / -mv.z, 0.6, 2.2);
  }`;
const FRAG = `
  varying float vAlpha; varying vec3 vColour;
  uniform vec3 surface;
  void main() {
    float r = length(gl_PointCoord - 0.5) * 2.0;
    if (r > 1.0) discard;
    // filled disc with a surface-coloured ring so overlapping marks stay separate
    vec3 c = mix(vColour, surface, smoothstep(0.72, 0.8, r));
    gl_FragColor = vec4(c, vAlpha * (1.0 - smoothstep(0.92, 1.0, r)));
  }`;

/** 4-D addresses drawn as a 3-D scatter; the fourth axis is handled by the caller (slice, tooltip). */
export class Scene3D {
  private renderer: THREE.WebGLRenderer;
  private camera = new THREE.PerspectiveCamera(45, 1, 0.01, 50);
  private scene = new THREE.Scene();
  private controls: OrbitControls;
  private points?: THREE.Points;
  private cloud?: THREE.Points;
  private lines = new THREE.Group();
  private positions: ArrayLike<number> = new Float32Array(0);
  private visible: boolean[] = [];
  private fixedLabels: Label[] = [];
  private names: string[] = [];
  private dirty = true;
  private axes: [number, number, number] = [0, 1, 2];
  onPick: (index: number) => void = () => {};
  onHover: (index: number, x: number, y: number) => void = () => {};
  /** Fired when the user finishes rotating, panning or zooming. */
  onViewChange: () => void = () => {};

  constructor(private canvas: HTMLCanvasElement, private overlay: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.camera.position.set(2.3, 1.7, 3.2);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.addEventListener("change", () => (this.dirty = true));
    this.controls.addEventListener("end", () => this.onViewChange());
    canvas.addEventListener("wheel", () => this.onViewChange(), { passive: true });
    const box = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(2, 2, 2)),
      new THREE.LineBasicMaterial({ color: 0x3a3a3a }),
    );
    this.scene.add(box, this.lines);
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement!);
    this.resize();

    let down: [number, number] | null = null;
    canvas.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY]));
    canvas.addEventListener("pointerup", (e) => {
      if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4) {
        const hit = this.hit(e);
        if (hit >= 0) this.onPick(hit);
      }
      down = null;
    });
    canvas.addEventListener("pointermove", (e) => {
      const r = canvas.getBoundingClientRect();
      this.onHover(e.buttons ? -1 : this.hit(e), e.clientX - r.left, e.clientY - r.top);
    });
    canvas.addEventListener("pointerleave", () => this.onHover(-1, 0, 0));
    const loop = () => {
      this.controls.update();
      if (this.dirty) this.render();
      requestAnimationFrame(loop);
    };
    loop();
  }

  /** Which three of the four axes are drawn as x, y, z. */
  setAxes(axes: [number, number, number]) {
    this.axes = axes;
  }

  toScene(a: ArrayLike<number>): THREE.Vector3 {
    const f = (i: number) => (a[this.axes[i]] / 255) * 2 - 1;
    return new THREE.Vector3(f(0), f(1), f(2));
  }

  private buildPoints(table: Uint8Array, style: (i: number) => PointStyle): THREE.Points {
    const n = table.length / 4;
    const pos = new Float32Array(n * 3), col = new Float32Array(n * 3), size = new Float32Array(n), alpha = new Float32Array(n);
    const c = new THREE.Color();
    for (let i = 0; i < n; i++) {
      const p = this.toScene(table.subarray(i * 4, i * 4 + 4));
      pos.set([p.x, p.y, p.z], i * 3);
      const s = style(i);
      c.set(s.colour);
      col.set([c.r, c.g, c.b], i * 3);
      size[i] = s.size;
      alpha[i] = s.alpha;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("colour", new THREE.BufferAttribute(col, 3));
    g.setAttribute("size", new THREE.BufferAttribute(size, 1));
    g.setAttribute("alpha", new THREE.BufferAttribute(alpha, 1));
    const m = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false,
      uniforms: { pixelRatio: { value: this.renderer.getPixelRatio() }, surface: { value: new THREE.Color(0x121212) } },
    });
    return new THREE.Points(g, m);
  }

  private swap(old: THREE.Points | undefined, next?: THREE.Points) {
    if (old) {
      this.scene.remove(old);
      old.geometry.dispose();
      (old.material as THREE.Material).dispose();
    }
    if (next) this.scene.add(next);
    this.dirty = true;
    return next;
  }

  setLandmarks(table: Uint8Array, names: string[], style: (i: number) => PointStyle) {
    this.points = this.swap(this.points, this.buildPoints(table, style));
    this.points!.renderOrder = 2;
    this.positions = this.points!.geometry.getAttribute("position").array;
    this.names = names;
    this.visible = names.map((_, i) => style(i).alpha > 0.3);
  }

  setCloud(table: Uint8Array | null, style: (i: number) => PointStyle) {
    this.cloud = this.swap(this.cloud, table ? this.buildPoints(table, style) : undefined);
  }

  setEdges(edges: Edge[]) {
    for (const child of [...this.lines.children]) {
      this.lines.remove(child);
      const o = child as THREE.Line;
      o.geometry?.dispose();
      (o.material as THREE.Material)?.dispose();
    }
    const byColour = new Map<string, number[]>();
    for (const e of edges) {
      const a = this.toScene(e.a), b = this.toScene(e.b);
      const list = byColour.get(e.colour) ?? byColour.set(e.colour, []).get(e.colour)!;
      list.push(a.x, a.y, a.z, b.x, b.y, b.z);
      if (e.directed) {
        // arrow head: a small cone just short of the target
        const dir = b.clone().sub(a);
        const len = dir.length();
        if (len > 1e-4) {
          const cone = new THREE.Mesh(new THREE.ConeGeometry(0.018, 0.06, 10), new THREE.MeshBasicMaterial({ color: e.colour }));
          cone.position.copy(a).addScaledVector(dir, Math.max(0, 1 - 0.05 / len));
          cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
          this.lines.add(cone);
        }
      }
    }
    for (const [colour, pts] of byColour) {
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      this.lines.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity: colour === "#3d3d3d" ? 0.7 : 1 })));
    }
    this.dirty = true;
  }

  /** Labels that are always shown (selection, neighbours, structure, relation names, axis names). */
  setLabels(labels: Label[]) {
    this.fixedLabels = labels;
    this.dirty = true;
  }

  focus(a: ArrayLike<number>) {
    const target = this.toScene(a);
    const offset = this.camera.position.clone().sub(this.controls.target);
    this.controls.target.copy(target);
    this.camera.position.copy(target).add(offset);
    this.dirty = true;
  }

  private project(v: THREE.Vector3): [number, number, number] {
    const p = v.clone().project(this.camera);
    return [((p.x + 1) / 2) * this.canvas.clientWidth, ((1 - p.y) / 2) * this.canvas.clientHeight, p.z];
  }

  /** Screen-space distance between two addresses, in CSS pixels: what the eye sees. */
  screenDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
    const p = this.project(this.toScene(a)), q = this.project(this.toScene(b));
    return Math.hypot(p[0] - q[0], p[1] - q[1]);
  }

  private hit(e: PointerEvent): number {
    const r = this.canvas.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    let best = -1, bestD = 12, v = new THREE.Vector3();
    for (let i = 0; i < this.names.length; i++) {
      if (!this.visible[i]) continue;
      const [px, py, pz] = this.project(v.fromArray(this.positions, i * 3));
      if (pz > 1) continue;
      const d = Math.hypot(px - x, py - y);
      if (d < bestD) (bestD = d), (best = i);
    }
    return best;
  }

  private resize() {
    const el = this.canvas.parentElement!;
    this.renderer.setSize(el.clientWidth, el.clientHeight, false);
    this.camera.aspect = el.clientWidth / Math.max(1, el.clientHeight);
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  private render() {
    this.dirty = false;
    this.renderer.render(this.scene, this.camera);
    // Labels: fixed ones first, then the landmarks nearest the camera, skipping collisions.
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    const taken: [number, number, number, number][] = [];
    const html: string[] = [];
    const place = (x: number, y: number, text: string, kind: string, force: boolean) => {
      const bw = text.length * 6.4 + 12, box: [number, number, number, number] = [x, y - 8, x + bw, y + 8];
      if (x < 0 || y < 0 || x > w || y > h) return;
      if (!force && taken.some((t) => box[0] < t[2] && box[2] > t[0] && box[1] < t[3] && box[3] > t[1])) return;
      taken.push(box);
      const safe = text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
      html.push(`<span class="lbl ${kind}" style="left:${x.toFixed(1)}px;top:${y.toFixed(1)}px">${safe}</span>`);
    };
    const fixedNames = new Set<string>();
    for (const l of this.fixedLabels) {
      const [x, y, z] = this.project(this.toScene(l.at));
      if (z < 1) place(x, y, l.text, l.kind, true);
      if (l.kind === "strong") fixedNames.add(l.text);
    }
    const v = new THREE.Vector3();
    const order: [number, number, number, number][] = [];
    for (let i = 0; i < this.names.length; i++) {
      if (!this.visible[i] || fixedNames.has(this.names[i])) continue;
      const [x, y, z] = this.project(v.fromArray(this.positions, i * 3));
      if (z < 1) order.push([z, x, y, i]);
    }
    order.sort((a, b) => a[0] - b[0]);
    let shown = 0;
    for (const [, x, y, i] of order) {
      if (shown >= 70) break;
      const before = html.length;
      place(x, y, this.names[i], "", false);
      if (html.length > before) shown++;
    }
    this.overlay.innerHTML = html.join("");
  }
}
