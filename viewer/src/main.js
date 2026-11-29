import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";

import data from "./flights.json";
import { CG_ABOVE_FEET, createRocket } from "./rocket.js";
import { createWorld } from "./world.js";

const HOLD_AFTER_TOUCHDOWN = 2.5;
const $ = (id) => document.getElementById(id);

const toThree = (x, y, z, out) => out.set(x, z + CG_ABOVE_FEET, -y);

const canvas = $("view");

// Phones and tablets get a lighter profile: lower pixel-ratio cap, smaller shadow map,
// half-resolution bloom, and a frame-time governor that steps resolution down if needed.
const COARSE = window.matchMedia("(pointer: coarse)").matches;
const LOW_POWER = COARSE || Math.min(window.screen.width, window.screen.height) < 700;
const AUTOMATED = navigator.webdriver === true;
const EMBEDDED = window.self !== window.top;
let pixelRatio = Math.min(window.devicePixelRatio, LOW_POWER ? 1.5 : 2);

// The scene is drawn through the composer, so canvas MSAA would be wasted; antialiasing
// comes from a multisampled composer target instead.
const renderer = new THREE.WebGLRenderer({
  canvas, antialias: false, powerPreference: LOW_POWER ? "default" : "high-performance",
  logarithmicDepthBuffer: true,
});
renderer.setPixelRatio(pixelRatio);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = LOW_POWER ? THREE.PCFShadowMap : THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 1, 30000);
const world = createWorld(scene, data.vehicle, { shadowSize: LOW_POWER ? 1024 : 2048 });
const rocket = createRocket(data.vehicle);
scene.add(rocket.root);

const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, {
  type: THREE.HalfFloatType, samples: !LOW_POWER && pixelRatio >= 2 ? 2 : 4,
}));
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.6, 0.55, 0.9);
if (LOW_POWER) {
  const setBloomSize = bloom.setSize.bind(bloom);
  bloom.setSize = (w, h) => setBloomSize(Math.round(w / 2), Math.round(h / 2));
}
composer.addPass(bloom);
composer.addPass(new OutputPass());

const orbit = new OrbitControls(camera, canvas);
orbit.enableDamping = true;
orbit.maxPolarAngle = Math.PI / 2 - 0.02;
orbit.minDistance = 30;
orbit.maxDistance = 6000;
orbit.enabled = false;
orbit.addEventListener("change", () => wake());

const SPEED_STOPS = [new THREE.Color(0x4cc9f0), new THREE.Color(0xf9c74f), new THREE.Color(0xf94144)];
function speedColor(u, out) {
  const s = Math.min(Math.max(u, 0), 1) * 2;
  const i = Math.min(Math.floor(s), 1);
  return out.copy(SPEED_STOPS[i]).lerp(SPEED_STOPS[i + 1], s - i);
}

let vmax = 0;
for (const f of data.flights) {
  for (let i = 0; i < f.t.length; i++) vmax = Math.max(vmax, Math.hypot(f.vel[3 * i], f.vel[3 * i + 1], f.vel[3 * i + 2]));
}
vmax = Math.ceil(vmax / 10) * 10;
$("vmax").textContent = `${vmax} m/s`;

const flightLayer = new THREE.Group();
scene.add(flightLayer);
const trailMaterial = new LineMaterial({ vertexColors: true, linewidth: 3.2, worldUnits: false });
let flight = null;
let trail = null;
let ghosts = [];

function loadFlight(index) {
  flight = data.flights[index];
  flightLayer.clear();
  ghosts = [];

  const n = flight.t.length;
  const positions = new Float32Array(3 * n);
  const colors = new Float32Array(3 * n);
  const p = new THREE.Vector3();
  const c = new THREE.Color();
  for (let i = 0; i < n; i++) {
    toThree(flight.pos[3 * i], flight.pos[3 * i + 1], flight.pos[3 * i + 2], p).toArray(positions, 3 * i);
    const speed = Math.hypot(flight.vel[3 * i], flight.vel[3 * i + 1], flight.vel[3 * i + 2]);
    speedColor(speed / vmax, c).toArray(colors, 3 * i);
  }
  const geo = new LineGeometry();
  geo.setPositions(positions);
  geo.setColors(colors);
  trail = new Line2(geo, trailMaterial);
  trail.frustumCulled = false;
  flightLayer.add(trail);

  for (const plan of flight.plans) {
    const pts = [];
    for (let i = 0; i < plan.pts.length; i += 3) {
      pts.push(toThree(plan.pts[i], plan.pts[i + 1], plan.pts[i + 2], new THREE.Vector3()));
    }
    const line = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0xbecdff, transparent: true, opacity: 0.5, depthWrite: false }),
    );
    line.userData.t0 = plan.t0;
    ghosts.push(line);
    flightLayer.add(line);
  }

  $("note").textContent = flight.note;
  $("mode").textContent = flight.mode === "reguide" ? "re-guidance + TVLQR" : "one-shot guidance + TVLQR";
  $("wind").textContent = `wind ${Math.hypot(flight.wind[0], flight.wind[1]).toFixed(1)} m/s`;
  $("replans").textContent = `${flight.replans} re-plans`;
  state.duration = flight.t[n - 1] + HOLD_AFTER_TOUCHDOWN;
  state.time = 0;
  cinematicAzimuth0 = Math.atan2(-flight.pos[1], flight.pos[0]) + 0.9;
  render();
}

const sample = {
  pos: new THREE.Vector3(),
  quat: new THREE.Quaternion(),
  speed: 0, throttle: 0, gx: 0, gy: 0, mass: 0, tilt: 0, index: 0, landed: false,
};
const qa = new THREE.Quaternion();
const qb = new THREE.Quaternion();
const pa = new THREE.Vector3();
const pb = new THREE.Vector3();

function sampleFlight(t) {
  const f = flight;
  const n = f.t.length;
  const tc = Math.min(Math.max(t, 0), f.t[n - 1]);
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (f.t[mid] <= tc) lo = mid;
    else hi = mid;
  }
  const u = hi === lo ? 0 : (tc - f.t[lo]) / (f.t[hi] - f.t[lo]);
  const lerp = (arr, stride, k) => arr[stride * lo + k] + u * (arr[stride * hi + k] - arr[stride * lo + k]);
  toThree(f.pos[3 * lo], f.pos[3 * lo + 1], f.pos[3 * lo + 2], pa);
  toThree(f.pos[3 * hi], f.pos[3 * hi + 1], f.pos[3 * hi + 2], pb);
  sample.pos.lerpVectors(pa, pb, u);
  qa.set(f.quat[4 * lo + 1], f.quat[4 * lo + 3], -f.quat[4 * lo + 2], f.quat[4 * lo]);
  qb.set(f.quat[4 * hi + 1], f.quat[4 * hi + 3], -f.quat[4 * hi + 2], f.quat[4 * hi]);
  sample.quat.slerpQuaternions(qa, qb, u);
  sample.speed = Math.hypot(lerp(f.vel, 3, 0), lerp(f.vel, 3, 1), lerp(f.vel, 3, 2));
  sample.landed = t >= f.t[n - 1];
  sample.throttle = sample.landed ? 0 : lerp(f.throttle, 1, 0);
  sample.gx = lerp(f.gimbal, 2, 0);
  sample.gy = lerp(f.gimbal, 2, 1);
  sample.mass = lerp(f.mass, 1, 0);
  const qx = lerp(f.quat, 4, 1);
  const qy = lerp(f.quat, 4, 2);
  sample.tilt = (Math.acos(Math.min(Math.max(1 - 2 * (qx * qx + qy * qy), -1), 1)) * 180) / Math.PI;
  sample.index = lo + u;
  return sample;
}

const state = { time: 0, duration: 1, playing: true, rate: 1, camera: "cinematic", showPlans: true };
let cinematicAzimuth0 = 0;
const target = new THREE.Vector3();
const lastRocket = new THREE.Vector3();
const padCam = new THREE.Vector3(34, 2.2, 48);

function updateCamera(s, snap) {
  const alt = s.pos.y - CG_ABOVE_FEET;
  if (state.camera === "cinematic") {
    const dist = 105 + 0.34 * alt;
    const az = cinematicAzimuth0 + 0.03 * state.time;
    const el = 0.1 + 0.1 * Math.min(alt / 1500, 1);
    target.set(s.pos.x, s.pos.y + 3 - 0.05 * alt, s.pos.z);
    camera.position.set(
      target.x + dist * Math.cos(el) * Math.cos(az),
      Math.max(target.y + dist * Math.sin(el), 2.5),
      target.z - dist * Math.cos(el) * Math.sin(az),
    );
    camera.fov = 30;
    camera.lookAt(target);
  } else if (state.camera === "chase") {
    const az = cinematicAzimuth0 - 0.5;
    camera.position.set(s.pos.x + 78 * Math.cos(az), Math.max(s.pos.y + 14, 4), s.pos.z - 78 * Math.sin(az));
    camera.fov = 42;
    camera.lookAt(s.pos.x, s.pos.y - 2, s.pos.z);
  } else if (state.camera === "pad") {
    camera.position.copy(padCam);
    const d = camera.position.distanceTo(s.pos);
    camera.fov = Math.min(Math.max((2 * Math.atan(55 / d) * 180) / Math.PI, 3.5), 48);
    camera.lookAt(s.pos.x, Math.max(s.pos.y - 4, 6), s.pos.z);
  } else {
    if (snap) {
      camera.position.set(s.pos.x + 150, s.pos.y + 60, s.pos.z + 170);
      orbit.target.copy(s.pos);
    } else {
      camera.position.add(target.subVectors(s.pos, lastRocket));
      orbit.target.copy(s.pos);
    }
    camera.fov = 42;
    orbit.update();
  }
  lastRocket.copy(s.pos);
  camera.updateProjectionMatrix();
}

const hud = {
  alt: $("h-alt"), spd: $("h-spd"), thr: $("h-thr"), tilt: $("h-tilt"), prop: $("h-prop"), tgo: $("h-tgo"),
  bar: $("h-thr-bar"), result: $("result"), head: $("r-head"), body: $("r-body"),
};

function updateHud(s) {
  const f = flight;
  const tTouch = f.t[f.t.length - 1];
  hud.alt.textContent = Math.max(s.pos.y - CG_ABOVE_FEET, 0).toFixed(s.pos.y - CG_ABOVE_FEET < 100 ? 1 : 0);
  hud.spd.textContent = (s.landed ? 0 : s.speed).toFixed(1);
  hud.thr.textContent = (100 * s.throttle).toFixed(0);
  hud.tilt.textContent = s.tilt.toFixed(1);
  hud.prop.textContent = Math.max(s.mass - data.vehicle.m_dry, 0).toFixed(0);
  hud.tgo.textContent = Math.max(tTouch - state.time, 0).toFixed(1);
  hud.bar.style.width = `${100 * s.throttle}%`;
  hud.result.hidden = !s.landed;
  if (s.landed) {
    const td = f.touchdown;
    hud.result.className = f.success ? "ok" : "fail";
    hud.head.textContent = f.success ? "TOUCHDOWN WITHIN LIMITS" : "TOUCHDOWN LIMITS EXCEEDED";
    hud.body.textContent = `miss ${td.miss.toFixed(2)} m · ${td.vz.toFixed(2)} m/s vertical · ${td.vlat.toFixed(2)} m/s lateral · tilt ${td.tilt.toFixed(2)}°`;
  }
  $("clock").textContent = `${Math.min(state.time, tTouch).toFixed(1)} s`;
  $("scrub").value = String(Math.round((1000 * state.time) / state.duration));
}

let snapCamera = true;

function render() {
  const s = sampleFlight(state.time);
  rocket.root.position.copy(s.pos);
  rocket.root.quaternion.copy(s.quat);
  world.setSplash(rocket.setEngine(s.throttle, s.gx, s.gy, state.time), s.throttle);
  world.followShadow(s.pos);

  trail.geometry.instanceCount = Math.max(Math.floor(s.index), 0);
  let active = -1;
  ghosts.forEach((g, i) => {
    if (state.time >= g.userData.t0) active = i;
  });
  ghosts.forEach((g, i) => {
    g.visible = state.showPlans && i <= active;
    g.material.opacity = i === active ? 0.8 : 0.22;
  });

  updateCamera(s, snapCamera);
  snapCamera = false;
  world.sky.position.copy(camera.position);
  updateHud(s);
  composer.render();
}

// Portrait phones stack the panels around the canvas, so size everything from the canvas
// box rather than the window.
const STACKED = window.matchMedia("(max-width: 640px)");
function resize() {
  const w = canvas.clientWidth || window.innerWidth;
  const h = canvas.clientHeight || window.innerHeight;
  renderer.setSize(w, h, false);
  composer.setSize(w, h);
  trailMaterial.resolution.set(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  $("touch-hint").style.top = STACKED.matches ? `${canvas.offsetTop + h - 26}px` : "";
  wake();
}

function setPixelRatio(pr) {
  pixelRatio = pr;
  renderer.setPixelRatio(pr);
  composer.setPixelRatio(pr);
  resize();
}

// Frame-time governor: after warm-up, average ~1.5 s of frames; below ~26 fps, drop the
// pixel ratio a notch (never below 1). Skipped under automation so captures stay fixed.
const perf = { warm: 0, sum: 0, n: 0 };
function govern(dt) {
  if (AUTOMATED || dt <= 0) return;
  if (perf.warm < 45) { perf.warm += 1; return; }
  perf.sum += dt;
  perf.n += 1;
  if (perf.n < 90) return;
  const avg = perf.sum / perf.n;
  perf.sum = 0;
  perf.n = 0;
  if (avg > 1 / 26 && pixelRatio > 1) setPixelRatio(Math.max(1, pixelRatio - 0.25));
}

// Render loop runs only while something moves: playback, orbit damping, or a short settle
// window after input. It stops entirely when paused, off screen, or in a hidden tab.
// rafId stays set for the whole tick, so a wake() fired from inside render() (orbit
// damping) only extends the settle window instead of double-scheduling.
let rafId = 0;
let settle = 0;
let onScreen = true;
let last = null;
function wake(frames = 45) {
  settle = Math.max(settle, frames);
  if (!rafId && onScreen && !document.hidden) {
    last = null;
    rafId = requestAnimationFrame(tick);
  }
}

function tick(now) {
  const dt = last === null ? 0 : Math.min((now - last) / 1000, 0.1);
  last = now;
  const playing = state.playing;
  if (playing) {
    state.time += dt * state.rate;
    if (state.time >= state.duration) state.time = 0;
  }
  render();
  if (playing) govern(dt);
  if (settle > 0) settle -= 1;
  rafId = onScreen && !document.hidden && (playing || settle > 0) ? requestAnimationFrame(tick) : 0;
}

if ("IntersectionObserver" in window) {
  new IntersectionObserver(([entry]) => {
    onScreen = entry.isIntersecting;
    if (onScreen) wake();
    else if (EMBEDDED && COARSE && !touchLocked) {
      touchLocked = true;
      applyTouchPolicy();
    }
  }).observe(canvas);
}
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) wake();
});

const select = $("flight");
data.flights.forEach((f, i) => select.add(new Option(f.name, String(i))));
select.addEventListener("change", () => {
  snapCamera = true;
  loadFlight(Number(select.value));
  wake();
});
$("play").addEventListener("click", () => setPlaying(!state.playing));
$("scrub").addEventListener("input", (e) => {
  state.time = (Number(e.target.value) / 1000) * state.duration;
  wake();
});
$("rate").addEventListener("change", (e) => {
  state.rate = Number(e.target.value);
});
document.querySelectorAll("[data-cam]").forEach((b) => b.addEventListener("click", () => setCamera(b.dataset.cam)));
$("t-cone").addEventListener("click", (e) => {
  world.cone.visible = !world.cone.visible;
  e.currentTarget.classList.toggle("on", world.cone.visible);
  wake();
});
$("t-plans").addEventListener("click", (e) => {
  state.showPlans = !state.showPlans;
  e.currentTarget.classList.toggle("on", state.showPlans);
  wake();
});
$("panels").addEventListener("click", (e) => {
  const hidden = document.body.classList.toggle("panels-hidden");
  e.currentTarget.setAttribute("aria-pressed", String(hidden));
  e.currentTarget.textContent = hidden ? "Show stats" : "Hide stats";
  resize();
});
const controlsBar = $("controls");
const syncBarHeight = () => document.documentElement.style.setProperty("--bar-h", `${controlsBar.offsetHeight}px`);
if ("ResizeObserver" in window) new ResizeObserver(syncBarHeight).observe(controlsBar);
syncBarHeight();
window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && e.target === document.body) {
    e.preventDefault();
    setPlaying(!state.playing);
  }
});
window.addEventListener("resize", resize);
if ("ResizeObserver" in window) new ResizeObserver(() => resize()).observe(canvas);

function setPlaying(on) {
  state.playing = on;
  $("play").textContent = on ? "Pause" : "Play";
  wake();
}

function setCamera(mode) {
  state.camera = mode;
  applyTouchPolicy();
  snapCamera = true;
  document.querySelectorAll("[data-cam]").forEach((b) => b.classList.toggle("on", b.dataset.cam === mode));
  wake();
}

// Embedded on a touch screen, a one-finger drag should scroll the host page, not spin the
// camera. Orbit stays locked until the viewer is tapped, and re-locks once scrolled away.
let touchLocked = EMBEDDED && COARSE;
function applyTouchPolicy() {
  const orbitMode = state.camera === "orbit";
  orbit.enabled = orbitMode && !touchLocked;
  canvas.style.touchAction = orbit.enabled ? "none" : "pan-y";
  $("touch-hint").hidden = !(orbitMode && touchLocked);
}
canvas.addEventListener("click", () => {
  if (!touchLocked) return;
  touchLocked = false;
  applyTouchPolicy();
});

window.viewer = {
  flights: data.flights.map((f) => f.name),
  duration: () => state.duration,
  touchdownTime: () => flight.t[flight.t.length - 1],
  setFlight(i) {
    select.value = String(i);
    snapCamera = true;
    loadFlight(i);
  },
  setCamera,
  setPlaying,
  setPixelRatio,
  setCapture(on) {
    document.body.classList.toggle("capture", on);
  },
  renderAt(t) {
    state.time = t;
    render();
  },
};

resize();
applyTouchPolicy();
loadFlight(0);
wake();
