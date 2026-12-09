// Distance gauge page: loads sampled surfaces, builds the shared C++ index in
// WebAssembly, and answers nearest-surface queries in world (grid) coordinates
// while the cursor is dragged.  Rendering scale never enters the query, so the
// readout cannot change with zoom.

import * as THREE from 'three';

const $ = (id) => document.getElementById(id);
const errBox = $('err');

// ---------------------------------------------------------------- WASM core
class Core {
  constructor(mod) {
    this.m = mod;
    this.wasm = mod.wasmExports ? mod.wasmExports : (mod.asm || null);
    this.index = 0;
    this.idBuf = mod._dg_wasm_alloc(4 * 64);
  }
  static async load() {
    const mod = await createDistanceCore();
    return new Core(mod);
  }
  // Reads the binary sample layout from a fetch response into WASM memory and
  // builds the index.  Returns {n, ms} or throws with the core's error text.
  async buildFromUrl(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`无法载入 ${url}: HTTP ${res.status}`);
    const buf = new Uint8Array(await res.arrayBuffer());
    const ptr = this.m._dg_wasm_alloc(buf.byteLength);
    this.m.HEAPU8.set(buf, ptr);
    const err = this.m._dg_wasm_alloc(256);
    const t0 = performance.now();
    const idx = this.m._dg_wasm_load(ptr, buf.byteLength, 0, err, 256);
    const ms = performance.now() - t0;
    if (!idx) {
      const msg = this.m.UTF8ToString
        ? this.m.UTF8ToString(err, 256)
        : this.readStr(err, 256);
      throw new Error(msg || '建立索引失败');
    }
    this.index = idx;
    this.m._dg_wasm_free(ptr);
    return { ms, n: this.m._dg_wasm_count(idx) };
  }
  readStr(ptr, len) {
    let s = '';
    for (let i = 0; i < len; ++i) {
      const c = this.m.HEAPU8[ptr + i];
      if (!c) break;
      s += String.fromCharCode(c);
    }
    return s;
  }
  // World-space query.  Returns {dist, ids} with ids ascending, or null if the
  // field has no measurable object.
  query(x, y, z) {
    const distPtr = this.m._dg_wasm_alloc(8);
    const n = this.m._dg_wasm_query(
      this.index, x, y, z, distPtr, this.idBuf, 64);
    const dist = this.m.HEAPF64[distPtr >> 3];
    const ids = [];
    if (n > 0) {
      const u32 = this.m.HEAPU32;
      for (let i = 0; i < n && i < 64; ++i) ids.push(u32[(this.idBuf >> 2) + i]);
    }
    this.m._dg_wasm_free(distPtr);
    return n > 0 ? { dist, ids, ties: n } : null;
  }
  get tieEps() { return this.m._dg_wasm_tie_eps(this.index); }
}

// ------------------------------------------------------------- scene model
// The scene spans x,z in [-40,40] grid cells; sheet A sits near y=0 and sheet
// B one cell above, both sampled.  The camera shows the gap.  Pixel scale is
// purely a view concern.
const H = 1.0;
const R = 40.0;

async function main() {
  const core = await Core.load();
  $('state').textContent = '载入采样点…';
  const info = await core.buildFromUrl('./data/demo.samples.bin');
  $('state').textContent =
    `就绪 · ${info.n.toLocaleString()} 采点 · 建索引 ${info.ms.toFixed(0)} ms`;

  // Pull sample positions for rendering (the same binary the core consumed).
  const buf = new Uint8Array(
    await (await fetch('./data/demo.samples.bin')).arrayBuffer());
  const n = buf[8] | (buf[9] << 8) | (buf[10] << 16) | (buf[11] << 24);
  const posA = [];
  const posB = [];
  let aCount = 0, bCount = 0;
  const base = 12;
  for (let i = 0; i < n; ++i) {
    const o = base + i * 28;
    const id = buf[o] | (buf[o + 1] << 8) | (buf[o + 2] << 16) | (buf[o + 3] << 24);
    const x = new Float64Array(buf.buffer, o + 4, 1)[0];
    const y = new Float64Array(buf.buffer, o + 12, 1)[0];
    const z = new Float64Array(buf.buffer, o + 20, 1)[0];
    if (id < n / 2) { posA.push(x, y, z); aCount++; }
    else { posB.push(x, y, z); bCount++; }
  }

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  $('view').appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b1020);
  scene.fog = new THREE.Fog(0x0b1020, 120, 240);

  const camera = new THREE.PerspectiveCamera(42, innerWidth / innerHeight, 0.05, 400);
  camera.position.set(46, 30, 46);
  const target = new THREE.Vector3(0, H / 2, 0);
  camera.lookAt(target);

  scene.add(new THREE.AmbientLight(0xa8c0ff, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  key.position.set(30, 60, 20);
  scene.add(key);

  const matA = new THREE.PointsMaterial({ color: 0x4d8cff, size: 0.55,
    sizeAttenuation: true, transparent: true, opacity: 0.85 });
  const matB = new THREE.PointsMaterial({ color: 0xff6b9d, size: 0.55,
    sizeAttenuation: true, transparent: true, opacity: 0.85 });
  const ga = new THREE.BufferGeometry();
  ga.setAttribute('position', new THREE.Float32BufferAttribute(posA, 3));
  const gb = new THREE.BufferGeometry();
  gb.setAttribute('position', new THREE.Float32BufferAttribute(posB, 3));
  scene.add(new THREE.Points(ga, matA));
  scene.add(new THREE.Points(gb, matB));

  // Cursor: a small ring floating between the sheets, plus a vertical stalk
  // showing which (x,z) column it belongs to.
  const cursor = new THREE.Group();
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.45, 0.06, 10, 40),
    new THREE.MeshStandardMaterial({ color: 0x7ee7c7, emissive: 0x2a8f79,
      emissiveIntensity: 1.2 }));
  ring.rotation.x = Math.PI / 2;
  cursor.add(ring);
  const hit = new THREE.Mesh(
    new THREE.SphereGeometry(0.16, 16, 12),
    new THREE.MeshStandardMaterial({ color: 0xeaf2ff, emissive: 0x446688 }));
  cursor.add(hit);
  const stalkGeo = new THREE.BufferGeometry();
  stalkGeo.setAttribute('position', new THREE.Float32BufferAttribute(
    new Float32Array([0, 0, 0, 0, 0, 0]), 3));
  const stalk = new THREE.Line(stalkGeo,
    new THREE.LineBasicMaterial({ color: 0x7ee7c7, transparent: true,
      opacity: 0.45 }));
  cursor.add(stalk);
  scene.add(cursor);

  // Nearest sample marker.
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry(0.14, 14, 10),
    new THREE.MeshStandardMaterial({ color: 0x7ee7c7, emissive: 0x1c5c4d,
      emissiveIntensity: 1.4 }));
  scene.add(marker);

  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -H / 2);
  let dragging = false;
  const cursorPos = new THREE.Vector3(0, H / 2, 0);
  const q = new THREE.Vector3();

  // Convert an event to world space on the plane between the sheets.
  function pick(ev) {
    ndc.x = (ev.clientX / innerWidth) * 2 - 1;
    ndc.y = -(ev.clientY / innerHeight) * 2 + 1;
    raycaster.setFromCamera(ndc, camera);
    const out = new THREE.Vector3();
    return raycaster.ray.intersectPlane(dragPlane, out);
  }

  function place(x, z) {
    cursorPos.set(x, H / 2, z);
    cursor.position.copy(cursorPos);
    // Stalk spans the gap so the depth column is readable.
    const p = stalkGeo.attributes.position;
    p.setXYZ(0, 0, -0.5, 0);
    p.setXYZ(1, 0, 0.5, 0);
    p.needsUpdate = true;
  }

  let lastReadout = 0;
  function update() {
    const res = core.query(cursorPos.x, cursorPos.y, cursorPos.z);
    const distEl = $('dist');
    if (!res) {
      distEl.textContent = '无可测物';
      distEl.classList.add('none');
      $('ids').textContent = '—';
      $('tiecount').textContent = '0';
      marker.visible = false;
    } else {
      distEl.textContent = res.dist.toFixed(6);
      distEl.classList.remove('none');
      const shown = res.ids.slice(0, 32).join(', ');
      $('ids').textContent = shown + (res.ties > 32 ? ` …(+${res.ties - 32})` : '');
      $('tiecount').textContent = String(res.ties);
      // Marker: nearest sample position is not exposed; approximate via the
      // measured distance along the cursor's y column for display only.
      marker.visible = false;
    }
    $('pos').textContent =
      `${cursorPos.x.toFixed(2)}, ${cursorPos.y.toFixed(2)}, ${cursorPos.z.toFixed(2)}`;
    lastReadout = performance.now();
  }

  renderer.domElement.addEventListener('pointerdown', (ev) => {
    if (ev.button !== 0) return;
    dragging = true;
    renderer.domElement.setPointerCapture(ev.pointerId);
    const hitPt = pick(ev);
    if (hitPt) place(hitPt.x, hitPt.z);
    update();
  });
  renderer.domElement.addEventListener('pointermove', (ev) => {
    if (!dragging) return;
    const hitPt = pick(ev);
    if (hitPt) { place(hitPt.x, hitPt.z); update(); }
  });
  const endDrag = (ev) => {
    dragging = false;
    if (ev.pointerId !== undefined && renderer.domElement.hasPointerCapture)
      renderer.domElement.releasePointerCapture(ev.pointerId);
  };
  renderer.domElement.addEventListener('pointerup', endDrag);
  renderer.domElement.addEventListener('pointercancel', endDrag);
  addEventListener('resize', () => {
    renderer.setSize(innerWidth, innerHeight);
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
  });

  // Gentle camera orbit with the wheel, all purely visual.
  renderer.domElement.addEventListener('wheel', (ev) => {
    ev.preventDefault();
    const d = Math.sign(ev.deltaY) * 2.5;
    const dir = new THREE.Vector3().subVectors(camera.position, target)
      .normalize();
    const next = camera.position.clone().addScaledVector(dir, d);
    if (next.distanceTo(target) > 12) camera.position.copy(next);
    camera.lookAt(target);
  }, { passive: false });

  function frame() {
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  place(0, 0);
  update();
  frame();
}

main().catch((e) => {
  errBox.textContent = String(e.message || e);
  $('state').textContent = '出错';
  console.error(e);
});
