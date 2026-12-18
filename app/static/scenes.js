/* GridPulse 3D scenes (three.js r149, bundled in this folder).
 *
 * One engine draws a field of glowing bars. Python sends:
 *   bars:   [{x, z, w, c (hex colour), label}]   footprint and colour of each bar
 *   frames: [[h0, h1, ...], ...]                 bar heights per frame (one frame = static)
 *   frameLabels: ["00:00", ...]                  caption for each frame
 *   opts:   {camera:[x,y,z], spin, title, hint, legend:[[name, colour]], ring}
 * Drag to orbit, wheel to zoom, hover a bar for its label.
 */
(function () {
  const cfg = window.GP_SCENE;
  const root = document.getElementById("gp");
  const calm = !!cfg.opts.calm;
  root.tabIndex = 0; root.setAttribute("role", "img");
  root.setAttribute("aria-label", cfg.opts.summary || cfg.opts.title || "3D chart");
  const W = () => root.clientWidth, H = () => root.clientHeight;

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(W(), H());
  root.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x0b1220, cfg.opts.fog || 0.006);
  const cam = new THREE.PerspectiveCamera(45, W() / H(), 0.1, 2000);

  scene.add(new THREE.AmbientLight(0x8fa0c0, 1.5));
  const key = new THREE.DirectionalLight(0xffffff, 0.9); key.position.set(40, 80, 30); scene.add(key);
  const warm = new THREE.PointLight(0xff7a1a, 2.2, 260); warm.position.set(-40, 40, -30); scene.add(warm);
  const cool = new THREE.PointLight(0x22b8cf, 2.0, 260); cool.position.set(50, 30, 40); scene.add(cool);

  // ground: glowing grid
  const span = cfg.opts.ground || 140;
  const grid = new THREE.GridHelper(span, 56, 0x22b8cf, 0x1c2a44);
  grid.material.transparent = true; grid.material.opacity = 0.45; scene.add(grid);
  if (cfg.opts.ring) {
    for (const r of cfg.opts.ring) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(r - 0.08, r + 0.08, 128),
        new THREE.MeshBasicMaterial({ color: 0xff7a1a, transparent: true, opacity: 0.35, side: THREE.DoubleSide }));
      ring.rotation.x = -Math.PI / 2; ring.position.y = 0.02; scene.add(ring);
    }
  }

  // text labels on the ground (canvas sprites)
  for (const L of (cfg.opts.labels || [])) {
    const cv = document.createElement("canvas"); cv.width = 256; cv.height = 64;
    const cx = cv.getContext("2d"); cx.font = "bold 40px sans-serif"; cx.fillStyle = L.color || "#FFD1A8";
    cx.textAlign = "center"; cx.textBaseline = "middle"; cx.fillText(L.text, 128, 32);
    const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(cv), transparent: true,
                                                          depthWrite: false }));
    sp.position.set(L.x, L.y || 1.5, L.z); sp.scale.set(L.size || 8, (L.size || 8) / 4, 1); scene.add(sp);
  }

  // bars as one instanced mesh
  const n = cfg.bars.length;
  const geo = new THREE.BoxGeometry(1, 1, 1); geo.translate(0, 0.5, 0);
  const mat = new THREE.MeshStandardMaterial({ roughness: 0.35, metalness: 0.25, emissive: 0x111a2e,
                                               emissiveIntensity: 1.0, vertexColors: false });
  const mesh = new THREE.InstancedMesh(geo, mat, n);
  const col = new THREE.Color();
  cfg.bars.forEach((b, i) => mesh.setColorAt(i, col.set(b.c)));
  scene.add(mesh);
  // glow caps on top of each bar
  const capGeo = new THREE.BoxGeometry(1, 0.12, 1);
  const capMat = new THREE.MeshBasicMaterial({ toneMapped: false });
  const caps = new THREE.InstancedMesh(capGeo, capMat, n);
  cfg.bars.forEach((b, i) => caps.setColorAt(i, col.set(b.c).multiplyScalar(1.6)));
  scene.add(caps);

  // drifting energy particles
  const P = 900, pos = new Float32Array(P * 3), spd = new Float32Array(P);
  for (let i = 0; i < P; i++) {
    pos[3 * i] = (Math.random() - 0.5) * span; pos[3 * i + 1] = Math.random() * 60;
    pos[3 * i + 2] = (Math.random() - 0.5) * span; spd[i] = 0.02 + Math.random() * 0.08;
  }
  const pgeo = new THREE.BufferGeometry(); pgeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const pts = new THREE.Points(pgeo, new THREE.PointsMaterial({ size: 0.45, color: 0xffb36b, transparent: true,
                                                               opacity: 0.75, depthWrite: false,
                                                               blending: THREE.AdditiveBlending }));
  scene.add(pts);

  // camera orbit
  const c0 = cfg.opts.camera || [70, 55, 70];
  let radius = Math.hypot(c0[0], c0[1], c0[2]);
  let theta = Math.atan2(c0[2], c0[0]), phi = Math.acos(c0[1] / radius);
  let drag = null, spin = calm ? 0 : (cfg.opts.spin !== undefined ? cfg.opts.spin : 0.0016), idle = 0;
  const target = new THREE.Vector3(0, cfg.opts.targetY || 6, 0);
  root.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY]; idle = 0; });
  window.addEventListener("pointerup", () => { drag = null; });
  root.addEventListener("pointermove", e => {
    if (drag) {
      theta += (e.clientX - drag[0]) * 0.006; phi -= (e.clientY - drag[1]) * 0.006;
      phi = Math.max(0.25, Math.min(1.45, phi)); drag = [e.clientX, e.clientY];
    }
    hover(e);
  });
  root.addEventListener("wheel", e => {
    e.preventDefault(); radius = Math.max(25, Math.min(260, radius * (1 + Math.sign(e.deltaY) * 0.08)));
  }, { passive: false });

  // tooltip via raycast
  const tip = document.getElementById("tip");
  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
  function hover(e) {
    const r = renderer.domElement.getBoundingClientRect();
    mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(mouse, cam);
    const hit = ray.intersectObject(mesh)[0];
    if (hit && hit.instanceId !== undefined) {
      const b = cfg.bars[hit.instanceId];
      tip.innerHTML = b.label;
      tip.style.display = "block"; tip.style.left = (e.clientX - r.left + 14) + "px";
      tip.style.top = (e.clientY - r.top + 10) + "px";
    } else tip.style.display = "none";
  }

  // frames: heights interpolated between frames, intro grows from zero
  const F = cfg.frames.length, label = document.getElementById("frame");
  const frameMs = cfg.opts.frameMs || 900;
  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
  const t0 = performance.now();
  let paused = calm;
  const btn = document.getElementById("play");
  if (btn) {
    if (F < 2) btn.style.display = "none";
    btn.textContent = paused ? "▶" : "❚❚";
    btn.onclick = () => { paused = !paused; btn.textContent = paused ? "▶" : "❚❚"; };
  }
  // keyboard: arrows orbit, +/- zoom, space pauses
  root.addEventListener("keydown", e => {
    const k = e.key; let used = true; idle = 0;
    if (k === "ArrowLeft") theta -= 0.12; else if (k === "ArrowRight") theta += 0.12;
    else if (k === "ArrowUp") phi = Math.max(0.25, phi - 0.08);
    else if (k === "ArrowDown") phi = Math.min(1.45, phi + 0.08);
    else if (k === "+" || k === "=") radius = Math.max(25, radius * 0.9);
    else if (k === "-" || k === "_") radius = Math.min(260, radius * 1.1);
    else if (k === " " && btn && F > 1) btn.onclick();
    else used = false;
    if (used) e.preventDefault();
  });
  let pauseAt = 0, offset = 0;

  function heights(now) {
    let t = (now - t0 - offset) / frameMs;
    if (paused) { if (!pauseAt) pauseAt = now; t = (pauseAt - t0 - offset) / frameMs; }
    else if (pauseAt) { offset += now - pauseAt; pauseAt = 0; t = (now - t0 - offset) / frameMs; }
    const k = ((Math.floor(t) % F) + F) % F, k2 = (k + 1) % F, f = F > 1 ? t - Math.floor(t) : 0;
    const e = f * f * (3 - 2 * f);
    if (label && cfg.frameLabels) label.textContent = cfg.frameLabels[k];
    return [k, k2, e];
  }

  function animate(now) {
    requestAnimationFrame(animate);
    const grow = calm ? 1 : Math.min(1, (now - t0) / 1800), g = 1 - Math.pow(1 - grow, 3);
    const [k, k2, e] = heights(now);
    const A = cfg.frames[k], B = cfg.frames[k2];
    for (let i = 0; i < n; i++) {
      const b = cfg.bars[i];
      const h = Math.max(0.05, (A[i] * (1 - e) + B[i] * e) * g);
      p.set(b.x, 0, b.z); s.set(b.w, h, b.w); m4.compose(p, q, s); mesh.setMatrixAt(i, m4);
      p.set(b.x, h, b.z); s.set(b.w * 1.04, 1, b.w * 1.04); m4.compose(p, q, s); caps.setMatrixAt(i, m4);
    }
    mesh.instanceMatrix.needsUpdate = true; caps.instanceMatrix.needsUpdate = true;
    for (let i = 0; i < P && !calm; i++) {
      pos[3 * i + 1] += spd[i]; if (pos[3 * i + 1] > 60) pos[3 * i + 1] = 0;
    }
    pgeo.attributes.position.needsUpdate = true;
    if (!drag) { idle++; if (idle > 90) theta += spin; }
    cam.position.set(target.x + radius * Math.sin(phi) * Math.cos(theta), target.y + radius * Math.cos(phi),
                     target.z + radius * Math.sin(phi) * Math.sin(theta));
    cam.lookAt(target);
    warm.position.x = Math.sin(now / 2400) * 60; cool.position.z = Math.cos(now / 2900) * 60;
    renderer.render(scene, cam);
  }
  requestAnimationFrame(animate);
  window.GP_READY = true;

  window.addEventListener("resize", () => {
    renderer.setSize(W(), H()); cam.aspect = W() / H(); cam.updateProjectionMatrix();
  });
})();
