import "./style.css";
import {
  coarsen, decodeStructure, distance, encodeStructure, fromBase64, hasCycle, nearest, parseText, quantize,
  renderStructure, shapeSignature, toBase64, toHex, type Address, type SemanticStructure,
} from "@nss/core";
import { GROUPS, loadWorld, type World } from "./data.ts";
import { embed } from "./embedder.ts";
import { Scene3D, type Edge, type Label } from "./scene.ts";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

const world: World = await loadWorld();
const scene = new Scene3D($<HTMLCanvasElement>("canvas"), $("labels"));

const state = {
  space: world.spaces[0].id,
  selected: world.byLabel.get("motor") ?? 0,
  wAxis: 3,
  wCentre: 128,
  wWidth: 255,
  showTree: false,
  showLexicon: true,
  hidden: new Set<number>(),
  structure: { landmarks: [], connections: [] } as SemanticStructure,
  bits: 8,
  /** Where free text landed, when it is not an exact landmark. */
  probe: null as { text: string; address: Address } | null,
};

// ------------------------------------------------------------------ helpers
const table = () => world.tables[state.space];
const addr = (i: number): Address => Array.from(table().subarray(i * 4, i * 4 + 4)) as Address;
const meta = () => world.spaces.find((s) => s.id === state.space)!;
const label = (i: number) => world.landmarks[i].label;
const colour = (i: number) => GROUPS[world.landmarks[i].group].colour;
/** Nearest landmark to an address: how a receiver reads an address back. */
const resolve = (a: ArrayLike<number>) => nearest(table(), a, 1)[0];
const inSlice = (a: ArrayLike<number>) => state.wWidth >= 255 || Math.abs(a[state.wAxis] - state.wCentre) <= state.wWidth / 2;
const relationByCode = new Map(world.relations.map((r) => [r.code, r]));

function structureIndex(a: Address): number {
  const at = state.structure.landmarks.findIndex((l) => l.every((v, j) => v === a[j]));
  if (at >= 0) return at;
  state.structure.landmarks.push(a);
  return state.structure.landmarks.length - 1;
}

function connect(source: Address, relation: number, target: Address, negated = false) {
  const s = structureIndex(source), t = structureIndex(target);
  const dup = state.structure.connections.some((c) => c.source === s && c.target === t && c.relation === relation && !!c.negated === negated);
  if (!dup) state.structure.connections.push(negated ? { source: s, target: t, relation, negated } : { source: s, target: t, relation });
}

/** Drop landmarks no connection uses, so the wire format carries nothing idle. */
function prune() {
  const used = [...new Set(state.structure.connections.flatMap((c) => [c.source, c.target]))].sort((a, b) => a - b);
  const remap = new Map(used.map((old, i) => [old, i]));
  state.structure = {
    landmarks: used.map((i) => state.structure.landmarks[i]),
    connections: state.structure.connections.map((c) => ({ ...c, source: remap.get(c.source)!, target: remap.get(c.target)! })),
  };
}

// ------------------------------------------------------------------ drawing
function drawScene() {
  const spatial = [0, 1, 2, 3].filter((a) => a !== state.wAxis) as [number, number, number];
  scene.setAxes(spatial);
  const structured = new Set(state.structure.landmarks.map((a) => resolve(coarsen(a, state.bits)).index));
  scene.setLandmarks(table(), world.landmarks.map((l) => l.label), (i) => {
    const on = !state.hidden.has(world.landmarks[i].group) && inSlice(addr(i));
    const key = i === state.selected || structured.has(i);
    return { colour: colour(i), size: key ? 15 : 8, alpha: on || key ? 1 : 0.06 };
  });
  const lex = world.lexTables[state.space];
  scene.setCloud(state.showLexicon ? lex : null, (i) => ({ colour: "#8a8a8a", size: 3.2, alpha: inSlice(lex.subarray(i * 4, i * 4 + 4)) ? 0.28 : 0.03 }));

  const edges: Edge[] = [];
  const labels: Label[] = [];
  if (state.showTree) {
    world.landmarks.forEach((l, i) => {
      if (l.parent >= 0 && !state.hidden.has(l.group) && inSlice(addr(i))) edges.push({ a: addr(i), b: addr(l.parent), colour: "#3d3d3d" });
    });
  }
  const sel = addr(state.selected);
  for (const n of nearest(table(), sel, 6, state.selected)) {
    edges.push({ a: sel, b: addr(n.index), colour: "#5c5c5c" });
    labels.push({ at: addr(n.index), text: label(n.index), kind: "strong" });
  }
  labels.push({ at: sel, text: label(state.selected), kind: "strong" });
  for (const c of state.structure.connections) {
    const a = addr(resolve(coarsen(state.structure.landmarks[c.source], state.bits)).index);
    const b = addr(resolve(coarsen(state.structure.landmarks[c.target], state.bits)).index);
    const r = relationByCode.get(c.relation);
    edges.push({ a, b, colour: "#efefef", directed: r?.directed ?? true });
    const mid = a.map((v, j) => (v + b[j]) / 2);
    labels.push({ at: mid, text: (c.negated ? "not " : "") + (r?.id.replace(/_/g, " ") ?? "?"), kind: "edge" });
  }
  for (const i of structured) labels.push({ at: addr(i), text: label(i), kind: "strong" });
  if (state.probe) labels.push({ at: state.probe.address, text: `“${state.probe.text}”`, kind: "edge" });
  // axis names at the positive end of each drawn axis
  spatial.forEach((axis) => {
    const at = [128, 128, 128, 128];
    at[axis] = 268;
    labels.push({ at, text: meta().axes[axis], kind: "axis" });
  });
  scene.setEdges(edges);
  scene.setLabels(labels);
}

function drawHeader() {
  $("spaces").innerHTML = world.spaces.map((s) => `<button data-space="${s.id}" aria-pressed="${s.id === state.space}">${s.name}</button>`).join("");
  $("space-note").textContent = meta().description;
  $("w-axis").innerHTML = meta().axes.map((a, i) => `<option value="${i}" ${i === state.wAxis ? "selected" : ""}>${esc(a)}</option>`).join("");
  $("slice-note").textContent = state.wWidth >= 255
    ? `Showing every value of ${meta().axes[state.wAxis]}. Narrow the slice to see one layer of the fourth axis.`
    : `Showing ${meta().axes[state.wAxis]} from ${Math.max(0, Math.round(state.wCentre - state.wWidth / 2))} to ${Math.min(255, Math.round(state.wCentre + state.wWidth / 2))} of 0–255.`;
  $("legend").innerHTML = GROUPS.map((g, i) =>
    `<button data-group="${i}" aria-pressed="${!state.hidden.has(i)}"><span class="dot" style="background:${g.colour}"></span>${g.name}</button>`).join("");
}

function drawLandmark() {
  const i = state.selected, l = world.landmarks[i], a = addr(i);
  const chain: number[] = [];
  for (let p = l.parent; p >= 0; p = world.landmarks[p].parent) chain.unshift(p);
  const link = (j: number) => `<button class="link" data-go="${j}">${esc(label(j))}</button>`;
  const near = nearest(table(), a, 10, i);
  const facts = world.triples.filter(([s, , t]) => s === i || t === i);
  $("landmark").innerHTML = `
    <h2>Landmark</h2>
    <div class="crumbs">${chain.map(link).join(" › ") || "root"}</div>
    <h3><span class="dot" style="background:${colour(i)}"></span> ${esc(l.label)}</h3>
    <dl class="kv">
      <dt>Address</dt><dd class="mono">${toHex(a)} <span class="muted">(${a.join(", ")})</span></dd>
      <dt>Axes</dt><dd class="muted">${meta().axes.map((n, j) => `${esc(n)} ${a[j]}`).join(" · ")}</dd>
      ${world.children[i].length ? `<dt>Narrower</dt><dd>${world.children[i].map(link).join(", ")}</dd>` : ""}
    </dl>
    <h4>Nearest in all four dimensions</h4>
    <p class="muted">Distance in address steps, then how far apart they look on screen. A small first number with a large second one is a true neighbour that this view angle hides.</p>
    <ul class="list">${near.map((n) =>
      `<li><span class="dot" style="background:${colour(n.index)}"></span>${link(n.index)}<span class="num">${n.distance.toFixed(1)} · ${scene.screenDistance(a, addr(n.index)).toFixed(0)} px</span></li>`).join("")}</ul>
    ${facts.length ? `<h4>Known relations</h4><ul class="list">${facts.map(([s, r, t], k) =>
      `<li><span>${link(s)} <span class="muted">${esc(relationByCode.get(r)!.id.replace(/_/g, " "))}</span> ${link(t)}</span><span class="num"><button class="icon" data-fact="${k}" title="Add to structure" aria-label="Add to structure">+</button></span></li>`).join("")}</ul>` : ""}`;
  ($("landmark") as any)._facts = facts;
}

function drawStructure() {
  const s = state.structure;
  const names = s.landmarks.map((a) => label(resolve(coarsen(a, state.bits)).index));
  const sentences = renderStructure(s, world.relations, (i) => names[i]);
  const exact = renderStructure(s, world.relations, (i) => label(resolve(s.landmarks[i]).index));
  const wire = encodeStructure(s);
  const bytesAtBits = 2 + Math.ceil((s.landmarks.length * 4 * state.bits) / 8) + 3 * s.connections.length;
  const english = new TextEncoder().encode(exact.join(". ")).length;
  const changed = sentences.filter((t, i) => t !== exact[i]).length;
  const options = world.relations.map((r) => `<option value="${r.code}">${esc(r.id.replace(/_/g, " "))}</option>`).join("");
  $("structure").innerHTML = `
    <h2>Structure</h2>
    ${s.connections.length ? `
      <div class="out">${sentences.map((t, i) => `<div class="row" style="margin:0"><span class="sentence">${esc(t)}.</span><button class="icon" data-drop="${i}" style="margin-left:auto" aria-label="Remove">×</button></div>`).join("")}</div>
      <div class="stats">
        <div><b>${bytesAtBits}</b><span>bytes as NSS</span></div>
        <div><b>${english}</b><span>bytes as English</span></div>
        <div><b>${s.landmarks.length}/${s.connections.length}</b><span>landmarks / links</span></div>
      </div>
      <label class="field">Resolution <input id="bits" type="range" min="1" max="8" value="${state.bits}" /></label>
      <p class="muted">${state.bits} bits per axis. ${state.bits === 8 ? "Full precision: every landmark is recovered exactly."
        : changed ? `${changed} of ${sentences.length} sentences now read differently: the receiver gets the nearest landmark to a coarser address.`
        : "Still read back exactly at this precision."}</p>
      <h4>On the wire</h4>
      <div class="mono wire">${Array.from(wire, (b) => b.toString(16).padStart(2, "0")).join(" ")}</div>
      <h4>Shape</h4>
      <div class="mono wire">${esc(shapeSignature(s, world.relations))}${hasCycle(s) ? " · has a cycle" : ""}</div>
      <p class="muted">Structures with the same relational form always get the same shape string, whatever they are about. A matching string is strong evidence of the same form, not proof.</p>
      <div class="row"><button id="copy">Copy link</button><button id="clear">Clear</button><span id="copied" class="muted"></span></div>`
      : `<p class="muted">Nothing yet. Encode a sentence, press + beside a known relation, or connect two landmarks below.</p>`}
    <h4>Connect two landmarks</h4>
    <div class="connect">
      <input id="c-source" type="text" list="label-options" value="${esc(label(state.selected))}" aria-label="Source landmark" />
      <input id="c-target" type="text" list="label-options" placeholder="target" aria-label="Target landmark" />
      <div class="wide"><select id="c-relation" aria-label="Relation">${options}</select>
        <label class="check"><input id="c-not" type="checkbox" /> not</label><button id="c-add">Add</button></div>
    </div>
    <p id="c-error" class="muted"></p>
    <datalist id="label-options">${world.landmarks.map((l) => `<option value="${esc(l.label)}">`).join("")}</datalist>`;
}

function saveHash() {
  const parts = [`space=${state.space}`, `sel=${encodeURIComponent(label(state.selected))}`];
  if (state.structure.connections.length) parts.push(`s=${toBase64(encodeStructure(state.structure))}`);
  history.replaceState(null, "", `#${parts.join("&")}`);
}

function draw() {
  drawHeader();
  drawScene();
  drawLandmark();
  drawStructure();
  saveHash();
}

function select(i: number, fly = true) {
  state.selected = i;
  state.hidden.delete(world.landmarks[i].group);
  if (!inSlice(addr(i))) state.wCentre = addr(i)[state.wAxis];
  $<HTMLInputElement>("w-centre").value = String(state.wCentre);
  if (fly) scene.focus(addr(i));
  draw();
}

// ------------------------------------------------------------------ encode
class SpaceChanged extends Error {}

/** Text -> address in `space`. Throws if the user switched space while the encoder was working. */
async function locate(phrase: string, space: string, status: (m: string) => void): Promise<{ address: Address; exact: boolean }> {
  const hit = world.byLabel.get(phrase);
  if (hit !== undefined) return { address: addr(hit), exact: true };
  const [vector, projector] = await Promise.all([embed(phrase, status), world.projector(space)]);
  if (state.space !== space) throw new SpaceChanged();
  return { address: quantize(projector.encode(vector)), exact: false };
}

async function encodeText() {
  const text = $<HTMLTextAreaElement>("text").value.trim();
  const status = (m: string) => ($("encode-status").textContent = m);
  const log: string[] = [];
  const space = state.space;
  if (!text) return;
  $<HTMLButtonElement>("encode").disabled = true;
  try {
    const clauses = parseText(text, world.relations);
    const note = (phrase: string, found: { address: Address; exact: boolean }) => {
      const n = resolve(found.address);
      log.push(`<li><span>“${esc(phrase)}” → <button class="link" data-go="${n.index}">${esc(label(n.index))}</button></span><span class="num">${found.exact ? "exact" : `${n.distance.toFixed(1)} steps`}</span></li>`);
      return n.index;
    };
    if (clauses.length) {
      state.probe = null;
      // Locate everything first, commit afterwards: addresses from two spaces must never mix.
      const found = [];
      for (const c of clauses) found.push({ c, s: await locate(c.source, space, status), t: await locate(c.target, space, status) });
      for (const { c, s, t } of found) {
        note(c.source, s);
        note(c.target, t);
        connect(s.address, c.relation, t.address, c.negated);
      }
      status(`${clauses.length} relation${clauses.length > 1 ? "s" : ""} added to the structure.`);
    } else {
      // No relation phrase: treat the whole text as one concept and show where it lands.
      const found = await locate(text.toLowerCase().replace(/[.!?]+$/, ""), space, status);
      state.probe = found.exact ? null : { text, address: found.address };
      const lex = nearest(world.lexTables[state.space], found.address, 5).map((n) => world.lexicon[n.index]);
      select(note(text, found), true);
      log.push(`<li class="muted">Address ${toHex(found.address)}. Nearest background words: ${esc(lex.join(", "))}.</li>`);
      status("No relation phrase found, so this was located as a single concept.");
    }
  } catch (e) {
    if (e instanceof SpaceChanged) status("The space was switched while encoding. Nothing was added; press Encode again.");
    else status(`Could not load the sentence encoder (${(e as Error).message}). Exact landmark names still work.`);
  }
  $("encode-log").innerHTML = log.join("");
  $<HTMLButtonElement>("encode").disabled = false;
  draw();
}

// ------------------------------------------------------------------ events
document.addEventListener("click", (e) => {
  const el = (e.target as HTMLElement).closest<HTMLElement>("[data-go],[data-space],[data-group],[data-fact],[data-drop],#copy,#clear,#c-add,#encode");
  if (!el) return;
  if (el.dataset.go) return select(+el.dataset.go);
  if (el.dataset.space) {
    // Structures hold addresses, which only mean something in the space that made them:
    // carry the structure across by landmark identity instead.
    const ids = state.structure.landmarks.map((a) => resolve(a).index);
    state.space = el.dataset.space;
    state.structure.landmarks = ids.map(addr);
    state.probe = null;
    return draw();
  }
  if (el.dataset.group) {
    const g = +el.dataset.group;
    state.hidden.has(g) ? state.hidden.delete(g) : state.hidden.add(g);
    return draw();
  }
  if (el.dataset.fact) {
    const [s, r, t] = ($("landmark") as any)._facts[+el.dataset.fact];
    connect(addr(s), r, addr(t));
    return draw();
  }
  if (el.dataset.drop) {
    state.structure.connections.splice(+el.dataset.drop, 1);
    prune();
    return draw();
  }
  if (el.id === "clear") {
    state.structure = { landmarks: [], connections: [] };
    state.bits = 8;
    return draw();
  }
  if (el.id === "copy") {
    navigator.clipboard?.writeText(location.href).then(() => ($("copied").textContent = "Link copied."), () => ($("copied").textContent = "Copy the address bar instead."));
    return;
  }
  if (el.id === "encode") return void encodeText();
  if (el.id === "c-add") {
    const s = world.byLabel.get($<HTMLInputElement>("c-source").value.trim().toLowerCase());
    const t = world.byLabel.get($<HTMLInputElement>("c-target").value.trim().toLowerCase());
    if (s === undefined || t === undefined || s === t) {
      $("c-error").textContent = "Choose two different landmarks from the vocabulary.";
      return;
    }
    connect(addr(s), +$<HTMLSelectElement>("c-relation").value, addr(t), $<HTMLInputElement>("c-not").checked);
    return draw();
  }
});

document.addEventListener("input", (e) => {
  const el = e.target as HTMLInputElement;
  if (el.id === "bits") state.bits = +el.value;
  else if (el.id === "w-axis") state.wAxis = +el.value;
  else if (el.id === "w-centre") state.wCentre = +el.value;
  else if (el.id === "w-width") state.wWidth = +el.value;
  else if (el.id === "show-tree") state.showTree = el.checked;
  else if (el.id === "show-lexicon") state.showLexicon = el.checked;
  else if (el.id === "search") return search(el.value);
  else return;
  draw();
  if (el.id === "bits") $<HTMLInputElement>("bits").focus();
});

function search(query: string) {
  const q = query.trim().toLowerCase();
  if (!q) return void ($("results").innerHTML = "");
  const rank = (s: string) => (s === q ? 0 : s.startsWith(q) ? 1 : 2);
  const marks = world.landmarks.map((l, i) => ({ l: l.label, i })).filter((x) => x.l.includes(q)).sort((a, b) => rank(a.l) - rank(b.l) || a.l.length - b.l.length).slice(0, 8);
  const words = world.lexicon.map((w, i) => ({ w, i })).filter((x) => x.w.includes(q)).sort((a, b) => rank(a.w) - rank(b.w) || a.i - b.i).slice(0, 6);
  $("results").innerHTML =
    marks.map((m) => `<li><span class="dot" style="background:${colour(m.i)}"></span><button class="link" data-go="${m.i}">${esc(m.l)}</button><span class="num">landmark</span></li>`).join("") +
    words.map((x) => {
      const n = resolve(world.lexTables[state.space].subarray(x.i * 4, x.i * 4 + 4));
      return `<li><span class="dot" style="background:#8a8a8a"></span><span>${esc(x.w)} → <button class="link" data-go="${n.index}">${esc(label(n.index))}</button></span><span class="num">${n.distance.toFixed(1)} steps</span></li>`;
    }).join("") || `<li class="muted">No landmark or background word contains “${esc(q)}”. Use Encode to place any text.</li>`;
}

scene.onPick = (i) => select(i, false);
scene.onViewChange = () => drawLandmark(); // on-screen distances depend on the camera
scene.onHover = (i, x, y) => {
  const tip = $("tip");
  tip.hidden = i < 0;
  $("canvas").style.cursor = i < 0 ? "" : "pointer";
  if (i < 0) return;
  const a = addr(i);
  tip.innerHTML = `<b>${esc(label(i))}</b><br><span class="muted">${esc(GROUPS[world.landmarks[i].group].name)}</span><br>
    <span class="mono">${toHex(a)}</span> · ${esc(meta().axes[state.wAxis])} ${a[state.wAxis]}<br>
    <span class="muted">${distance(a, addr(state.selected)).toFixed(1)} steps from ${esc(label(state.selected))}</span>`;
  tip.style.left = `${Math.min(x + 14, $("stage").clientWidth - 250)}px`;
  tip.style.top = `${y + 14}px`;
};

// ------------------------------------------------------------------ start
const hash = new URLSearchParams(location.hash.slice(1));
if (world.spaces.some((s) => s.id === hash.get("space"))) state.space = hash.get("space")!;
if (world.byLabel.has(hash.get("sel") ?? "")) state.selected = world.byLabel.get(hash.get("sel")!)!;
try {
  if (hash.get("s")) state.structure = decodeStructure(fromBase64(hash.get("s")!));
} catch {
  // a damaged link simply starts with an empty structure
}
if (!state.structure.connections.length && !hash.get("sel")) {
  const at = (l: string) => addr(world.byLabel.get(l)!);
  const code = (id: string) => world.relations.find((r) => r.id === id)!.code;
  connect(at("friction"), code("causes"), at("overheating"));
  connect(at("overheating"), code("causes"), at("failure"));
  connect(at("lubrication"), code("prevents"), at("friction"));
}
draw();
