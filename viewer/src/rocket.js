import * as THREE from "three";

export const CG_ABOVE_FEET = 12.5;

function strut(a, b, radius, material) {
  const dir = new THREE.Vector3().subVectors(b, a);
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, dir.length(), 10), material);
  mesh.position.copy(a).addScaledVector(dir, 0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  mesh.castShadow = true;
  return mesh;
}

export function createRocket(vehicle) {
  const r = vehicle.radius;
  const gimbalY = -vehicle.cg_above_gimbal;
  const tankLen = vehicle.length - 2.0;
  const root = new THREE.Group();

  const white = new THREE.MeshStandardMaterial({ color: 0xe9ebee, roughness: 0.42, metalness: 0.25 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x1b1e25, roughness: 0.55, metalness: 0.5 });
  const steel = new THREE.MeshStandardMaterial({ color: 0x5d6470, roughness: 0.55, metalness: 0.6 });

  const tank = new THREE.Mesh(new THREE.CylinderGeometry(r, r, tankLen, 48), white);
  tank.position.y = gimbalY + tankLen / 2;
  const nose = new THREE.Mesh(new THREE.SphereGeometry(r, 48, 20, 0, Math.PI * 2, 0, Math.PI / 2), white);
  nose.position.y = gimbalY + tankLen;
  nose.scale.y = 2.0 / r;
  const skirt = new THREE.Mesh(new THREE.CylinderGeometry(r * 1.005, r * 1.005, 3.2, 48), dark);
  skirt.position.y = gimbalY + 1.6;
  const band = new THREE.Mesh(new THREE.CylinderGeometry(r * 1.004, r * 1.004, 0.9, 48), dark);
  band.position.y = gimbalY + tankLen * 0.62;
  const base = new THREE.Mesh(new THREE.CircleGeometry(r, 48), dark);
  base.rotation.x = Math.PI / 2;
  base.position.y = gimbalY;
  for (const m of [tank, nose, skirt, band]) m.castShadow = true;
  root.add(tank, nose, skirt, band, base);

  for (let i = 0; i < 4; i++) {
    const az = Math.PI / 4 + (i * Math.PI) / 2;
    const c = Math.cos(az);
    const s = Math.sin(az);
    const foot = new THREE.Vector3(7.4 * c, -CG_ABOVE_FEET + 0.15, 7.4 * s);
    const hi = new THREE.Vector3(r * c, gimbalY + 6.5, r * s);
    const lo = new THREE.Vector3(r * c, gimbalY + 0.6, r * s);
    root.add(strut(hi, foot, 0.2, steel), strut(lo, foot, 0.14, steel));
    const pad = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.75, 0.3, 20), dark);
    pad.position.copy(foot);
    pad.castShadow = true;
    root.add(pad);
  }

  const gimbal = new THREE.Group();
  gimbal.position.y = gimbalY;
  const bell = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.95, 1.9, 32, 1, true), steel);
  bell.material.side = THREE.DoubleSide;
  bell.position.y = -0.95;
  bell.castShadow = true;
  gimbal.add(bell);

  const plume = new THREE.Group();
  plume.position.y = -1.9;
  const flame = (radius, color, opacity) => {
    const geo = new THREE.ConeGeometry(radius, 1, 32, 1, true);
    geo.rotateX(Math.PI);
    geo.translate(0, -0.5, 0);
    const mat = new THREE.MeshBasicMaterial({
      color, transparent: true, opacity, blending: THREE.AdditiveBlending, depthWrite: false,
      side: THREE.DoubleSide,
    });
    return new THREE.Mesh(geo, mat);
  };
  const outer = flame(1.15, 0xff8a2a, 0.5);
  const mid = flame(0.8, 0xffc46b, 0.7);
  const core = flame(0.45, 0xeaf4ff, 0.95);
  plume.add(outer, mid, core);
  gimbal.add(plume);
  root.add(gimbal);

  const glow = new THREE.PointLight(0xffa24d, 0, 380, 1.8);
  glow.position.y = gimbalY - 6;
  root.add(glow);

  const up = new THREE.Vector3(0, 1, 0);
  const dir = new THREE.Vector3();

  const nozzle = new THREE.Vector3();

  function setEngine(throttle, gx, gy, time) {
    const gz = Math.sqrt(Math.max(1 - gx * gx - gy * gy, 0));
    dir.set(gx, gz, -gy);
    gimbal.quaternion.setFromUnitVectors(up, dir);
    plume.visible = throttle > 0.01;
    const flicker = 1 + 0.05 * Math.sin(time * 61.0) + 0.03 * Math.sin(time * 97.3 + 1.3);
    root.updateMatrixWorld();
    plume.getWorldPosition(nozzle);
    const length = Math.min((6 + 30 * throttle) * flicker, Math.max(nozzle.y + 0.5, 1.5));
    outer.scale.set(1, length, 1);
    mid.scale.set(1, length * 0.72, 1);
    core.scale.set(1, length * 0.45, 1);
    outer.material.opacity = 0.18 + 0.42 * throttle;
    mid.material.opacity = 0.25 + 0.55 * throttle;
    core.material.opacity = 0.5 + 0.5 * throttle;
    glow.intensity = throttle > 0.01 ? 2200 * (0.3 + throttle) * flicker : 0;
    return nozzle;
  }

  return { root, setEngine };
}
