// Mavhir's page: read a structure or name, draw it as a plate, show the two readings.
const API = "/api/v1";
const EXAMPLES = {
  caffeine: { name: "Caffeine", smiles: "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", cid: 2519 },
  aspirin: { name: "Aspirin", smiles: "CC(=O)OC1=CC=CC=C1C(=O)O", cid: 2244 },
  paracetamol: { name: "Paracetamol", smiles: "CC(=O)NC1=CC=C(C=C1)O", cid: 1983 },
};
const SVG = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);
const form = $("read"), input = $("q"), err = $("err"), instrument = $("instrument");
let last = null, run = 0;

const fail = (message) => Object.assign(new Error(message), { shown: true });

async function getJSON(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, body };
}

async function resolve(query) {
  const example = EXAMPLES[query.toLowerCase()];
  if (example) return { ...example };
  const drawn = await getJSON(`${API}/chemical/depict?smiles=${encodeURIComponent(query)}`);
  if (drawn.ok) return { name: "Your structure", smiles: query, layout: drawn.body };
  const found = await getJSON(`${API}/chemical/lookup/${encodeURIComponent(query)}`);
  if (found.ok && found.body.found && found.body.canonical_smiles) {
    const name = query.charAt(0).toUpperCase() + query.slice(1);
    return { name, smiles: found.body.canonical_smiles, cid: found.body.cid };
  }
  throw fail("That isn’t a structure or a name we can find. A ring or bracket may be left open.");
}

async function read(query) {
  const mine = ++run;
  query = query.trim();
  if (!query) return showError("Paste a SMILES string or type a compound name.");
  showError("");
  instrument.setAttribute("aria-busy", "true");
  try {
    const compound = await resolve(query);
    if (!compound.layout) {
      const drawn = await getJSON(`${API}/chemical/depict?smiles=${encodeURIComponent(compound.smiles)}`);
      if (!drawn.ok) throw fail("That structure can’t be drawn. It may be too large.");
      compound.layout = drawn.body;
    }
    if (mine !== run) return;
    $("empty").hidden = true;
    $("name").textContent = compound.name;
    drawPlate(compound.layout, null);
    const predicted = await getJSON(`${API}/predict/smiles`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ smiles: compound.smiles, include_properties: true }),
    });
    if (mine !== run) return;
    if (!predicted.ok || !predicted.body.data) throw fail("The models aren’t answering right now. Try again in a minute.");
    const data = predicted.body.data;
    last = { compound, data };
    drawPlate(compound.layout, data.molecular_properties, false);
    writeFoot(compound, data);
    setReading($("ames"), data.predictions.ames_mutagenicity, "Mutagenic", "Not mutagenic");
    setReading($("carc"), data.predictions.carcinogenicity, "Carcinogenic", "Not carcinogenic");
  } catch (e) {
    if (mine !== run) return;
    showError(e.shown ? e.message : "Something went wrong reaching Mavhir. Try again in a minute.");
    if (!last) $("empty").hidden = false;
  } finally {
    if (mine === run) instrument.setAttribute("aria-busy", "false");
  }
}

function showError(message) {
  err.textContent = message;
  err.hidden = !message;
  form.classList.toggle("bad", Boolean(message));
  input.setAttribute("aria-invalid", message ? "true" : "false");
}

function setReading(el, p, yes, no) {
  el.classList.remove("positive", "high", "medium", "low");
  if (!p) {
    el.querySelector(".num").textContent = "–";
    el.querySelector(".verdict").textContent = "Not available";
    el.querySelector(".conf").textContent = "";
    return;
  }
  const positive = p.prediction === "mutagenic" || p.prediction === "carcinogenic";
  el.classList.add(p.confidence, positive ? "positive" : "negative");
  el.querySelector(".num").textContent = p.probability.toFixed(2);
  el.querySelector(".verdict").textContent = positive ? yes : no;
  el.querySelector(".conf").textContent = `${p.confidence} confidence`;
  el.querySelector(".scale").style.setProperty("--p", `${(p.probability * 100).toFixed(1)}%`);
}

function writeFoot({ cid, smiles }, data) {
  const parts = [data.molecular_formula, data.molecular_properties && `${data.molecular_properties.molecular_weight.toFixed(2)} Da`, cid && `PubChem CID ${cid}`, "drawn from SMILES"];
  $("foot").textContent = parts.filter(Boolean).join(" · ");
  $("mol").setAttribute("aria-label", `${$("name").textContent}, ${smiles}`);
}

const minus = (n, d) => (n < 0 ? "−" : "") + Math.abs(n).toFixed(d);

function drawPlate(layout, props, animate = true) {
  const svg = $("mol"), stage = $("stage"), dl = $("props");
  const W = svg.clientWidth, H = svg.clientHeight, wide = W >= 640;
  dl.replaceChildren();
  const rows = props ? [
    ["Polar surface", `${props.tpsa.toFixed(2)} Å²`, "hetero"],
    ["Aromatic rings", String(props.num_aromatic_rings), "ring"],
    ["LogP (Crippen)", minus(props.logp, 2)],
    [wide ? "H-bond acceptors · donors" : "H-bond acc · don", `${props.num_hba} · ${props.num_hbd}`, "nitrogen"],
    ["Heavy atoms", String(props.num_heavy_atoms)],
  ] : [];
  for (const [label, value] of rows) {
    const div = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = label; dd.textContent = value;
    div.append(dt, dd); dl.append(div);
  }

  const area = wide ? { x: 40, y: 100, w: W - 330, h: H - 196 } : { x: 14, y: 10, w: W - 28, h: H - 20 };
  const { atoms, bonds, rings } = layout;
  const lengths = bonds.map((b) => Math.hypot(atoms[b.from].x - atoms[b.to].x, atoms[b.from].y - atoms[b.to].y)).sort((a, b) => a - b);
  const unit = lengths[Math.floor(lengths.length / 2)] || 1;
  const xs = atoms.map((a) => a.x), ys = atoms.map((a) => a.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const s = Math.min(area.w / Math.max(x1 - x0, unit), area.h / Math.max(y1 - y0, unit), 84 / unit);
  const ox = area.x + (area.w - (x1 - x0) * s) / 2, oy = area.y + (area.h - (y1 - y0) * s) / 2;
  const P = (p) => [ox + (p.x - x0) * s, oy + (y1 - p.y) * s];
  const bond = unit * s, r = Math.max(9, Math.min(18, bond * 0.22)), off = Math.max(4, bond * 0.11);
  const cx = xs.reduce((a, b) => a + b, 0) / xs.length, cy = ys.reduce((a, b) => a + b, 0) / ys.length;
  const [ccx, ccy] = P({ x: cx, y: cy });

  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.replaceChildren();
  svg.classList.toggle("draw", animate && !matchMedia("(prefers-reduced-motion: reduce)").matches);
  const el = (tag, attrs, parent = svg) => {
    const n = document.createElementNS(SVG, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    parent.append(n);
    return n;
  };
  let order = 0;
  const line = (a, b) => {
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    el("line", { class: "bond", x1: a[0], y1: a[1], x2: b[0], y2: b[1], style: `--len:${len.toFixed(1)};--d:${order++ * 28}ms` });
  };

  for (const c of rings) { const [x, y] = P(c); el("circle", { class: "ring-c", cx: x, cy: y, r: 2 }); }
  for (const b of bonds) {
    const a = P(atoms[b.from]), z = P(atoms[b.to]);
    const dx = z[0] - a[0], dy = z[1] - a[1], n = Math.hypot(dx, dy) || 1;
    let nx = -dy / n, ny = dx / n;
    if (b.order === 1) { line(a, z); continue; }
    if (b.ring !== null && b.order === 2) {
      const [rx, ry] = P(rings[b.ring]);
      if ((rx - (a[0] + z[0]) / 2) * nx + (ry - (a[1] + z[1]) / 2) * ny < 0) { nx = -nx; ny = -ny; }
      line(a, z);
      const k = 0.17;
      line([a[0] + dx * k + nx * off * 2, a[1] + dy * k + ny * off * 2], [z[0] - dx * k + nx * off * 2, z[1] - dy * k + ny * off * 2]);
      continue;
    }
    const shifts = b.order === 3 ? [-1.6, 0, 1.6] : [-1, 1];
    for (const t of shifts) line([a[0] + nx * off * t, a[1] + ny * off * t], [z[0] + nx * off * t, z[1] + ny * off * t]);
  }

  const delay = (i) => `--d:${order * 28 + i * 18}ms`;
  atoms.forEach((a, i) => {
    const [x, y] = P(a);
    const g = el("g", { class: a.element === "C" ? "atom" : "atom hetero", style: delay(i) });
    if (a.element === "C") el("circle", { class: "carbon", cx: x, cy: y, r: Math.max(3, r * 0.3) }, g);
    else {
      el("circle", { cx: x, cy: y, r }, g);
      const t = el("text", { x, y, style: `font-size:${(r * 0.95).toFixed(1)}px` }, g);
      t.textContent = a.element + (a.charge > 0 ? "+" : a.charge < 0 ? "−" : "");
    }
    const vx = x - ccx, vy = y - ccy, vn = Math.hypot(vx, vy) || 1, d = (a.element === "C" ? 6 : r) + 11;
    if (bond >= 36) el("text", { class: "idx", x: x + (vx / vn) * d, y: y + (vy / vn) * d, style: delay(i) }).textContent = String(i + 1);
  });

  if (!wide || !props) return;
  // Leaders start from the right-most matching atom or ring, each a different one, so they run outward.
  const box = stage.getBoundingClientRect(), used = new Set();
  const rightmost = (points) => points.filter((p) => !used.has(p)).sort((a, b) => b.x - a.x)[0];
  const pick = {
    hetero: () => rightmost(atoms.filter((a) => a.element === "O")) || rightmost(atoms.filter((a) => a.element !== "C")),
    nitrogen: () => rightmost(atoms.filter((a) => a.element === "N")) || rightmost(atoms.filter((a) => a.element !== "C")),
    ring: () => rightmost(rings),
  };
  rows.forEach(([, , key], i) => {
    const point = key && pick[key]();
    if (!point || point.x < cx) return;
    used.add(point);
    const [ax, ay] = P(point);
    const dd = dl.children[i].getBoundingClientRect();
    const tx = dd.left - box.left - 10, ty = dd.top - box.top + 8;
    el("path", { class: "leader", d: `M${ax + (key === "ring" ? 0 : r + 2)} ${ay} L${tx - 20} ${ty} L${tx} ${ty}`, style: delay(atoms.length) });
    el("circle", { class: "anchor", cx: ax, cy: ay, r: 3, style: delay(atoms.length) });
  });
}

form.addEventListener("submit", (e) => { e.preventDefault(); read(input.value); });
document.querySelectorAll("[data-example]").forEach((b) => b.addEventListener("click", () => {
  const ex = EXAMPLES[b.dataset.example];
  input.value = ex.smiles;
  read(b.dataset.example);
}));
let resized;
addEventListener("resize", () => {
  clearTimeout(resized);
  resized = setTimeout(() => last && drawPlate(last.compound.layout, last.data.molecular_properties, false), 150);
});
read("caffeine");
