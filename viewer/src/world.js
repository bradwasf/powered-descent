import * as THREE from "three";

export function createWorld(scene, vehicle, { shadowSize = 2048 } = {}) {
  scene.background = new THREE.Color(0x070910);
  scene.fog = new THREE.FogExp2(0x1d2332, 0.00016);

  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(20000, 32, 16),
    new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
      vertexShader: "varying vec3 vDir; void main() { vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader:
        "varying vec3 vDir; void main() { float h = clamp(vDir.y, 0.0, 1.0); vec3 c = mix(vec3(0.0123, 0.0168, 0.0319), vec3(0.003, 0.004, 0.008), pow(h, 0.4)); gl_FragColor = vec4(c, 1.0); }",
    }),
  );
  sky.renderOrder = -1;
  scene.add(sky);

  const starPos = [];
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
  for (let i = 0; i < 1400; i++) {
    const az = rand() * Math.PI * 2;
    const el = Math.asin(0.04 + 0.96 * rand());
    starPos.push(9000 * Math.cos(el) * Math.cos(az), 9000 * Math.sin(el), 9000 * Math.cos(el) * Math.sin(az));
  }
  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute("position", new THREE.Float32BufferAttribute(starPos, 3));
  const stars = new THREE.Points(
    starGeo,
    new THREE.PointsMaterial({ color: 0x9fb2d9, size: 1.6, sizeAttenuation: false, fog: false, transparent: true, opacity: 0.7 }),
  );
  scene.add(stars);

  const groundMat = new THREE.MeshStandardMaterial({ color: 0x11141b, roughness: 0.96, metalness: 0.0 });
  groundMat.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vWorld;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;");
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
        varying vec3 vWorld;
        float gridLine(vec2 p, float cell) {
          vec2 q = p / cell;
          vec2 w = fwidth(q);
          vec2 g = abs(fract(q - 0.5) - 0.5) / max(w, vec2(1e-6));
          float line = 1.0 - min(min(g.x, g.y), 1.0);
          return line * clamp(1.0 - 2.5 * max(w.x, w.y), 0.0, 1.0);
        }`,
      )
      .replace(
        "#include <emissivemap_fragment>",
        `#include <emissivemap_fragment>
        float dist = length(vWorld - cameraPosition);
        float coarse = gridLine(vWorld.xz, 100.0) * exp(-dist / 2600.0);
        float fine = gridLine(vWorld.xz, 10.0) * exp(-dist / 260.0);
        totalEmissiveRadiance += vec3(0.20, 0.27, 0.42) * (0.55 * coarse + 0.28 * fine);`,
      );
  };
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(40000, 40000), groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  const pad = new THREE.Group();
  const disc = new THREE.Mesh(
    new THREE.CircleGeometry(26, 96),
    new THREE.MeshStandardMaterial({ color: 0x242934, roughness: 0.9 }),
  );
  disc.rotation.x = -Math.PI / 2;
  disc.position.y = 0.1;
  disc.receiveShadow = true;
  pad.add(disc);
  const ring = (inner, outer, color, opacity) => {
    const m = new THREE.Mesh(
      new THREE.RingGeometry(inner, outer, 96),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false }),
    );
    m.rotation.x = -Math.PI / 2;
    m.position.y = 0.14;
    pad.add(m);
  };
  ring(25.2, 26, 0xd9dee8, 0.75);
  ring(vehicle.pad_limit - 0.18, vehicle.pad_limit + 0.18, 0x7fb0ff, 0.9);
  for (const rot of [Math.PI / 4, -Math.PI / 4]) {
    const bar = new THREE.Mesh(
      new THREE.PlaneGeometry(30, 1.1),
      new THREE.MeshBasicMaterial({ color: 0xd9dee8, transparent: true, opacity: 0.5, depthWrite: false }),
    );
    bar.rotation.set(-Math.PI / 2, 0, rot);
    bar.position.y = 0.13;
    pad.add(bar);
  }
  scene.add(pad);

  const coneHeight = 1700;
  const coneRadius = coneHeight / Math.tan((vehicle.glide_slope_deg * Math.PI) / 180);
  const cone = new THREE.Group();
  const coneGeo = new THREE.ConeGeometry(coneRadius, coneHeight, 72, 1, true);
  coneGeo.rotateX(Math.PI);
  coneGeo.translate(0, coneHeight / 2, 0);
  cone.add(
    new THREE.Mesh(
      coneGeo,
      new THREE.MeshBasicMaterial({
        color: 0x5f8fe0, transparent: true, opacity: 0.005, side: THREE.DoubleSide, depthWrite: false,
      }),
    ),
  );
  const ringMat = new THREE.LineBasicMaterial({ color: 0x7fa6ee, transparent: true, opacity: 0.2, depthWrite: false });
  for (let h = 200; h <= coneHeight; h += 300) {
    const rr = h / Math.tan((vehicle.glide_slope_deg * Math.PI) / 180);
    const pts = [];
    for (let i = 0; i <= 96; i++) {
      const a = (i / 96) * Math.PI * 2;
      pts.push(new THREE.Vector3(rr * Math.cos(a), h, rr * Math.sin(a)));
    }
    cone.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ringMat));
  }
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    cone.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(0, 0, 0),
          new THREE.Vector3(coneRadius * Math.cos(a), coneHeight, coneRadius * Math.sin(a)),
        ]),
        ringMat,
      ),
    );
  }
  scene.add(cone);

  scene.add(new THREE.HemisphereLight(0xa3b6e0, 0x1b1f29, 1.15));
  const fill = new THREE.DirectionalLight(0x8fa8e8, 0.75);
  fill.position.set(-0.6, 0.35, -0.5);
  scene.add(fill);
  const sun = new THREE.DirectionalLight(0xfff0dc, 2.8);
  sun.castShadow = true;
  sun.shadow.mapSize.setScalar(shadowSize);
  const cam = sun.shadow.camera;
  cam.left = cam.bottom = -60;
  cam.right = cam.top = 60;
  cam.near = 1;
  cam.far = 6000;
  sun.shadow.bias = -0.0006;
  sun.shadow.normalBias = 0.08;
  scene.add(sun, sun.target);
  const sunDir = new THREE.Vector3(0.45, 0.78, 0.44).normalize();

  function followShadow(position) {
    sun.target.position.copy(position);
    sun.position.copy(position).addScaledVector(sunDir, 400);
  }

  const glowCanvas = document.createElement("canvas");
  glowCanvas.width = glowCanvas.height = 128;
  const ctx = glowCanvas.getContext("2d");
  const grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, "rgba(255,236,200,1)");
  grad.addColorStop(0.25, "rgba(255,170,80,0.55)");
  grad.addColorStop(1, "rgba(255,120,40,0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const splash = new THREE.Mesh(
    new THREE.PlaneGeometry(1, 1),
    new THREE.MeshBasicMaterial({
      map: new THREE.CanvasTexture(glowCanvas), transparent: true, blending: THREE.AdditiveBlending,
      depthWrite: false, opacity: 0,
    }),
  );
  splash.rotation.x = -Math.PI / 2;
  splash.position.y = 0.2;
  scene.add(splash);

  function setSplash(nozzle, throttle) {
    const near = Math.max(1 - nozzle.y / 45, 0);
    splash.material.opacity = 0.85 * throttle * near * near;
    splash.position.set(nozzle.x, 0.2, nozzle.z);
    const size = 14 + 30 * near;
    splash.scale.set(size, size, 1);
  }

  return { cone, sky, followShadow, setSplash };
}
