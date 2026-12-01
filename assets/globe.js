/* 迹界首页 · 三维粒子地球
 * 纯 Canvas 2D 实现：斐波那契球面采样 + 透视投影 + 深度衰减 + 加色混合，无外部依赖。
 */
"use strict";

window.JiqiGlobe = (function () {
  const stage = document.getElementById("globe-stage");
  const canvas = document.getElementById("globe-canvas");
  if (!stage || !canvas) return { setActive() {} };

  const context = canvas.getContext("2d");
  if (!context) return { setActive() {} };

  const TAU = Math.PI * 2;
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const COLORS = [
    [108, 224, 255], // 青蓝
    [64, 146, 255], // 亮蓝
    [32, 86, 214], // 深蓝
    [150, 132, 255], // 蓝紫
    [232, 248, 255], // 高光
  ];
  const COLOR_WEIGHTS = [0.33, 0.29, 0.18, 0.12, 0.08];
  const COLOR_STYLES = COLORS.map(([r, g, b]) => `rgb(${r}, ${g}, ${b})`);
  const LIGHT_STYLES = ["rgb(8, 111, 160)", "rgb(36, 102, 201)", "rgb(26, 65, 152)", "rgb(107, 75, 188)", "rgb(40, 115, 162)"];
  const isLight = () => document.documentElement.dataset.theme === "light";
  const pointColor = index => (isLight() ? LIGHT_STYLES : COLOR_STYLES)[index];
  const blendMode = () => isLight() ? "source-over" : "lighter";
  const GRID_STYLE = "rgba(104, 214, 255, 0.075)";
  const ALPHA_LEVELS = 6;
  const FOCAL = 3.2;
  const buckets = COLORS.map(() => Array.from({ length: ALPHA_LEVELS }, () => []));

  const globe = {
    width: 0,
    height: 0,
    radius: 0,
    particles: [],
    floaters: [],
    grid: [],
    links: [],
    rings: [],
    trail: [],
    projX: null,
    projY: null,
    projD: null,
    yaw: -0.48,
    pitch: -0.14,
    yawSpeed: 0,
    pitchSpeed: 0,
    followYaw: 0,
    followPitch: 0,
    targetFollowYaw: 0,
    targetFollowPitch: 0,
    dragging: false,
    lastX: 0,
    lastY: 0,
    active: false,
    running: false,
    frameId: 0,
    lastTime: 0,
  };

  function randomColorIndex() {
    let value = Math.random();
    for (let index = 0; index < COLOR_WEIGHTS.length; index += 1) {
      value -= COLOR_WEIGHTS[index];
      if (value <= 0) return index;
    }
    return 0;
  }

  // 球面均匀采样：z 均匀分布，保证粒子不向两极聚集。
  function spherePoint() {
    const z = Math.random() * 2 - 1;
    const angle = Math.random() * TAU;
    const ring = Math.sqrt(Math.max(0, 1 - z * z));
    return { x: Math.cos(angle) * ring, y: z, z: Math.sin(angle) * ring };
  }

  function buildParticles() {
    const earth = window.JiqiEarthPoints;
    if (!earth?.length) return;
    const shellCount = earth.length;
    const shell = [];
    for (let index = 0; index < shellCount; index += 1) {
      const [x, y, z, land] = earth[index];
      const point = { x, y, z };
      const scale = 1;
      shell.push({
        x: point.x * scale,
        y: point.y * scale,
        z: point.z * scale,
        // 幂次分布：多数细密小粒子 + 少量亮点，大小不再一致
        size: (land ? 1.0 + Math.pow(Math.random(), 2) * 1.15 : 0.3 + Math.random() * 0.25) * Math.max(0.65, Math.min(1.15, globe.width / 620)),
        alpha: land ? 0.68 + Math.random() * 0.32 : 0.12 + Math.random() * 0.12,
        phase: Math.random() * TAU,
        twinkle: 0.3 + Math.random() * 1.2,
        color: land ? (Math.random() < 0.78 ? 0 : Math.random() < 0.65 ? 4 : 1) : 2,
        node: false,
      });
    }
    // 少量呼吸节点
    for (let index = 0; index < 16; index += 1) {
      const target = Math.floor(Math.random() * shellCount);
      shell[target].node = true;
      shell[target].size += 0.6 + Math.random() * 0.7;
      shell[target].color = Math.random() < 0.62 ? 0 : 3;
      shell[target].twinkle = 0.35 + Math.random() * 0.45;
    }
    // 球体内部点状星云：半径越小越稀疏，亮度更低。
    const nebulaCount = 0;
    for (let index = 0; index < nebulaCount; index += 1) {
      const point = spherePoint();
      const depth = Math.pow(Math.random(), 1.5) * 0.88;
      shell.push({
        x: point.x * depth,
        y: point.y * depth,
        z: point.z * depth,
        size: 0.4 + Math.random() * 0.7,
        alpha: 0.06 + Math.random() * 0.2,
        phase: Math.random() * TAU,
        twinkle: 0.2 + Math.random() * 0.6,
        color: Math.random() < 0.45 ? 2 : 0,
      });
    }
    globe.particles = shell;
    globe.projX = new Float32Array(shell.length);
    globe.projY = new Float32Array(shell.length);
    globe.projD = new Float32Array(shell.length);
    buildLinks(shell, shellCount);

    const floaterCount = 12;
    globe.floaters = Array.from({ length: floaterCount }, () => {
      const point = spherePoint();
      return {
        x: point.x,
        y: point.y,
        z: point.z,
        radius: 1.08 + Math.random() * 0.18,
        size: 0.7 + Math.random() * 1.3,
        alpha: 0.28 + Math.random() * 0.52,
        phase: Math.random() * TAU,
        speed: 0.04 + Math.random() * 0.09,
        twinkle: 0.3 + Math.random() * 0.9,
        color: randomColorIndex(),
      };
    });
  }

  // 数据网络：预计算少量邻近粒子连线（拓扑固定，逐帧只做投影和透明度衰减）。
  function buildLinks(shell, shellCount) {
    const links = [];
    const seen = new Set();
    const maxSq = 0.03;
    const anchors = Math.min(36, shellCount);
    for (let step = 0; step < anchors; step += 1) {
      const a = Math.floor(Math.random() * shellCount);
      const pa = shell[a];
      let first = -1;
      let firstSq = maxSq;
      let second = -1;
      let secondSq = maxSq;
      for (let b = 0; b < shellCount; b += 1) {
        if (b === a) continue;
        const pb = shell[b];
        const dx = pa.x - pb.x;
        const dy = pa.y - pb.y;
        const dz = pa.z - pb.z;
        const distance = dx * dx + dy * dy + dz * dz;
        if (distance < firstSq) {
          second = first;
          secondSq = firstSq;
          first = b;
          firstSq = distance;
        } else if (distance < secondSq) {
          second = b;
          secondSq = distance;
        }
      }
      const addLink = (target) => {
        if (target < 0) return;
        const key = a < target ? `${a}:${target}` : `${target}:${a}`;
        if (seen.has(key)) return;
        seen.add(key);
        links.push({
          a,
          b: target,
          color: Math.random() < 0.3 ? 3 : 0,
          alpha: 0.12 + Math.random() * 0.16,
        });
      };
      addLink(first);
      addLink(second);
    }
    globe.links = links;
  }

  // 若隐若现的经纬网格（单位球，略微内收避免与粒子壳重叠）。
  function buildGrid() {
    const grid = [];
    for (let index = 0; index < 5; index += 1) {
      const lat = (-60 + index * 30) * (Math.PI / 180);
      const ring = Math.cos(lat);
      const y = Math.sin(lat);
      const points = [];
      for (let step = 0; step <= 44; step += 1) {
        const angle = (step / 44) * TAU;
        points.push({ x: Math.cos(angle) * ring, y, z: Math.sin(angle) * ring });
      }
      grid.push(points);
    }
    for (let index = 0; index < 6; index += 1) {
      const angle = (index / 6) * Math.PI;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      const points = [];
      for (let step = 0; step <= 30; step += 1) {
        const t = (step / 30) * TAU;
        points.push({ x: Math.sin(t) * cos, y: Math.cos(t), z: Math.sin(t) * sin });
      }
      grid.push(points);
    }
    globe.grid = grid;
  }

  // 两条不完整椭圆轨道：半径收在画布安全范围内，避免被裁切出直线缺口。
  function buildRings() {
    globe.rings = [
      { radius: 1.1, tiltX: 0.52, tiltZ: 0.3, start: 0.4, span: 4.3, speed: 0.055, color: 0, alpha: 0.5 },
      { radius: 1.05, tiltX: -0.44, tiltZ: -0.92, start: 2.1, span: 3.4, speed: -0.042, color: 3, alpha: 0.42 },
    ];
  }

  function resize() {
    const rect = stage.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    globe.width = rect.width;
    globe.height = rect.height;
    globe.radius = Math.min(rect.width, rect.height) * 0.405;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!globe.particles.length) {
      buildParticles();
      buildGrid();
      buildRings();
    }
  }

  function project(x, y, z, cosYaw, sinYaw, cosPitch, sinPitch, centerX, centerY, scale) {
    const rotatedX = x * cosYaw + z * sinYaw;
    const rotatedZ = -x * sinYaw + z * cosYaw;
    const rotatedY = y * cosPitch - rotatedZ * sinPitch;
    const depth = y * sinPitch + rotatedZ * cosPitch;
    const perspective = FOCAL / (FOCAL - depth);
    return {
      x: centerX + rotatedX * perspective * scale,
      y: centerY - rotatedY * perspective * scale,
      depth,
      perspective,
    };
  }

  function pushPoint(color, alpha, point, size) {
    if (point.x < -size || point.x > globe.width + size || point.y < -size || point.y > globe.height + size) return;
    const level = Math.min(ALPHA_LEVELS - 1, Math.max(0, Math.floor(alpha * ALPHA_LEVELS)));
    buckets[color][level].push(point.x, point.y, size);
  }

  function drawGlow(centerX, centerY) {
    const radius = globe.radius;
    const glow = context.createRadialGradient(centerX, centerY, radius * 0.15, centerX, centerY, radius * 1.54);
    glow.addColorStop(0, "rgba(38, 116, 224, 0.085)");
    glow.addColorStop(0.52, "rgba(28, 82, 190, 0.075)");
    glow.addColorStop(1, "rgba(10, 26, 66, 0)");
    context.fillStyle = glow;
    context.fillRect(0, 0, globe.width, globe.height);

    // 中心核光
    const core = context.createRadialGradient(centerX, centerY, 0, centerX, centerY, radius * 0.72);
    core.addColorStop(0, "rgba(96, 206, 255, 0.13)");
    core.addColorStop(0.45, "rgba(64, 140, 255, 0.055)");
    core.addColorStop(1, "rgba(30, 60, 160, 0)");
    context.fillStyle = core;
    context.fillRect(0, 0, globe.width, globe.height);

    // 球体边缘光晕
    const rim = context.createRadialGradient(centerX, centerY, radius * 0.78, centerX, centerY, radius * 1.22);
    rim.addColorStop(0, "rgba(88, 196, 255, 0)");
    rim.addColorStop(0.55, isLight() ? "rgba(32, 124, 210, 0.08)" : "rgba(96, 206, 255, 0.22)");
    rim.addColorStop(0.86, isLight() ? "rgba(32, 124, 210, 0.025)" : "rgba(120, 222, 255, 0.10)");
    rim.addColorStop(1, "rgba(60, 128, 255, 0)");
    context.fillStyle = rim;
    context.fillRect(0, 0, globe.width, globe.height);
  }

  // 经纬线：单条路径一次描边，成本很低。
  function drawGrid(cosYaw, sinYaw, cosPitch, sinPitch, centerX, centerY, scale) {
    context.globalCompositeOperation = blendMode();
    context.strokeStyle = isLight() ? "rgba(42, 102, 170, 0.13)" : GRID_STYLE;
    context.lineWidth = 0.7;
    context.beginPath();
    for (let line = 0; line < globe.grid.length; line += 1) {
      const points = globe.grid[line];
      for (let index = 0; index < points.length; index += 1) {
        const item = points[index];
        const point = project(item.x * 0.995, item.y * 0.995, item.z * 0.995, cosYaw, sinYaw, cosPitch, sinPitch, centerX, centerY, scale);
        if (index === 0) context.moveTo(point.x, point.y);
        else context.lineTo(point.x, point.y);
      }
    }
    context.stroke();
    context.globalCompositeOperation = "source-over";
  }

  // 粒子之间的网络连线：只画前半侧，越靠前越清晰。
  function drawLinks() {
    if (!globe.links.length) return;
    const xs = globe.projX;
    const ys = globe.projY;
    const ds = globe.projD;
    context.globalCompositeOperation = blendMode();
    context.lineWidth = 0.6;
    for (let index = 0; index < globe.links.length; index += 1) {
      const link = globe.links[index];
      const near = Math.min(ds[link.a], ds[link.b]);
      if (near < -0.3) continue;
      context.globalAlpha = link.alpha * Math.min(1, (near + 0.3) / 0.8);
      context.strokeStyle = pointColor(link.color);
      context.beginPath();
      context.moveTo(xs[link.a], ys[link.a]);
      context.lineTo(xs[link.b], ys[link.b]);
      context.stroke();
    }
    context.globalAlpha = 1;
    context.globalCompositeOperation = "source-over";
  }

  // 两条不完整椭圆轨道，逐段按深度淡入淡出。
  function drawRings(time, cosYaw, sinYaw, cosPitch, sinPitch, centerX, centerY, scale) {
    const segments = 34;
    context.globalCompositeOperation = blendMode();
    context.lineWidth = 1;
    for (let r = 0; r < globe.rings.length; r += 1) {
      const ring = globe.rings[r];
      const spin = ring.start + time * ring.speed;
      const cosTX = Math.cos(ring.tiltX);
      const sinTX = Math.sin(ring.tiltX);
      const cosTZ = Math.cos(ring.tiltZ);
      const sinTZ = Math.sin(ring.tiltZ);
      context.strokeStyle = pointColor(ring.color);
      let prevX = 0;
      let prevY = 0;
      let prevDepth = 0;
      for (let step = 0; step <= segments; step += 1) {
        const angle = spin + (ring.span * step) / segments;
        const baseX = Math.cos(angle) * ring.radius;
        const baseZ = Math.sin(angle) * ring.radius;
        const tiltedY = -baseZ * sinTX;
        const tiltedZ = baseZ * cosTX;
        const x = baseX * cosTZ - tiltedY * sinTZ;
        const y = baseX * sinTZ + tiltedY * cosTZ;
        const point = project(x, y, tiltedZ, cosYaw, sinYaw, cosPitch, sinPitch, centerX, centerY, scale);
        if (step > 0) {
          const depth = (prevDepth + point.depth) * 0.5;
          const front = Math.max(0, Math.min(1, (depth + 1) / 2));
          context.globalAlpha = ring.alpha * (0.12 + 0.88 * Math.pow(front, 1.8)) * 0.26;
          context.beginPath();
          context.moveTo(prevX, prevY);
          context.lineTo(point.x, point.y);
          context.stroke();
        }
        prevX = point.x;
        prevY = point.y;
        prevDepth = point.depth;
      }
    }
    context.globalAlpha = 1;
    context.globalCompositeOperation = "source-over";
  }

  // 拖动拖尾：按时间衰减，松手后自然消失。
  function drawTrail(time) {
    const trail = globe.trail;
    if (!trail.length) return;
    const LIFE = 0.55;
    while (trail.length && time - trail[0].t > LIFE) trail.shift();
    if (trail.length < 2) return;
    context.globalCompositeOperation = blendMode();
    context.lineWidth = 2;
    context.lineCap = "round";
    context.strokeStyle = pointColor(0);
    for (let index = 1; index < trail.length; index += 1) {
      const from = trail[index - 1];
      const to = trail[index];
      const fade = 1 - (time - to.t) / LIFE;
      if (fade <= 0) continue;
      context.globalAlpha = fade * 0.22 * (index / trail.length);
      context.beginPath();
      context.moveTo(from.x, from.y);
      context.lineTo(to.x, to.y);
      context.stroke();
    }
    context.globalAlpha = 1;
    context.lineCap = "butt";
    context.globalCompositeOperation = "source-over";
  }

  function render(time) {
    const centerX = globe.width / 2;
    const centerY = globe.height / 2;
    const scale = globe.radius;
    const yaw = globe.yaw + globe.followYaw;
    const pitch = globe.pitch + globe.followPitch;
    const cosYaw = Math.cos(yaw);
    const sinYaw = Math.sin(yaw);
    const cosPitch = Math.cos(pitch);
    const sinPitch = Math.sin(pitch);

    context.clearRect(0, 0, globe.width, globe.height);
    drawGlow(centerX, centerY);
    // A quiet ocean sphere anchors the land silhouette without obscuring dots.
    const ocean = context.createRadialGradient(centerX - scale * .3, centerY - scale * .35, scale * .1, centerX, centerY, scale * 1.05);
    ocean.addColorStop(0, isLight() ? "rgba(75,145,210,.035)" : "rgba(12,55,78,.12)");
    ocean.addColorStop(.92, isLight() ? "rgba(30,110,185,.045)" : "rgba(10,48,66,.24)");
    ocean.addColorStop(1, "rgba(40,130,180,0)");
    context.fillStyle = ocean;
    context.beginPath();
    context.arc(centerX, centerY, scale * 1.05, 0, TAU);
    context.fill();
    drawGrid(cosYaw, sinYaw, cosPitch, sinPitch, centerX, centerY, scale);

    for (let index = 0; index < globe.particles.length; index += 1) {
      const particle = globe.particles[index];
      const wave = Math.sin(time * particle.twinkle + particle.phase);
      // 轻微径向流动，与明暗呼吸共用同一个波形，避免额外三角函数开销
      const breathe = 1;
      const point = project(particle.x * breathe, particle.y * breathe, particle.z * breathe, cosYaw, sinYaw, cosPitch, sinPitch, centerX, centerY, scale);
      globe.projX[index] = point.x;
      globe.projY[index] = point.y;
      globe.projD[index] = point.depth;
      const depthRatio = Math.max(0, Math.min(1, (point.depth + 1.05) / 2.1));
      const depthAlpha = point.depth < 0 ? 0.025 : 0.2 + 0.8 * Math.pow(depthRatio, 1.3);
      const twinkle = reducedMotion ? 1 : 0.88 + 0.12 * wave;
      let size = particle.size * (0.68 + point.perspective * 0.38);
      if (particle.node) {
        const pulse = reducedMotion ? 0.5 : 0.5 + 0.5 * Math.sin(time * 0.9 + particle.phase);
        size = Math.min(size * (1.05 + pulse * 0.4), 4.8);
      }
      pushPoint(particle.color, particle.alpha * depthAlpha * twinkle * 0.9, point, Math.max(0.4, size));
    }

    for (let index = 0; index < globe.floaters.length; index += 1) {
      const floater = globe.floaters[index];
      const orbit = time * floater.speed + floater.phase;
      const cosOrbit = Math.cos(orbit);
      const sinOrbit = Math.sin(orbit);
      const x = (floater.x * cosOrbit + floater.z * sinOrbit) * floater.radius;
      const z = (-floater.x * sinOrbit + floater.z * cosOrbit) * floater.radius;
      const point = project(x, floater.y * floater.radius, z, cosYaw, sinYaw, cosPitch, sinPitch, centerX, centerY, scale);
      const twinkle = reducedMotion ? 1 : 0.7 + 0.3 * Math.sin(time * floater.twinkle + floater.phase);
      pushPoint(floater.color, floater.alpha * twinkle * 0.85, point, Math.max(0.5, floater.size * (0.8 + point.perspective * 0.35)));
    }

    context.globalCompositeOperation = blendMode();
    for (let color = 0; color < buckets.length; color += 1) {
      for (let level = 0; level < ALPHA_LEVELS; level += 1) {
        const points = buckets[color][level];
        if (!points.length) continue;
        context.globalAlpha = (level + 0.6) / ALPHA_LEVELS;
        context.fillStyle = pointColor(color);
        context.beginPath();
        for (let index = 0; index < points.length; index += 3) {
          const radius = points[index + 2];
          context.moveTo(points[index] + radius, points[index + 1]);
          context.arc(points[index], points[index + 1], radius, 0, TAU);
        }
        context.fill();
        points.length = 0;
      }
    }
    context.globalAlpha = 1;
    context.globalCompositeOperation = "source-over";
    drawLinks();
    drawRings(time, cosYaw, sinYaw, cosPitch, sinPitch, centerX, centerY, scale);
    drawTrail(time);
  }

  function step(now) {
    if (!globe.running) return;
    const delta = Math.min(0.05, Math.max(0.001, (now - globe.lastTime) / 1000));
    globe.lastTime = now;

    const followEase = 1 - Math.exp(-3.2 * delta);
    globe.followYaw += (globe.targetFollowYaw - globe.followYaw) * followEase;
    globe.followPitch += (globe.targetFollowPitch - globe.followPitch) * followEase;

    if (!globe.dragging) {
      globe.yaw += globe.yawSpeed * delta;
      globe.pitch += globe.pitchSpeed * delta;
      globe.yawSpeed *= Math.exp(-1.8 * delta);
      globe.pitchSpeed *= Math.exp(-2.2 * delta);
      if (Math.abs(globe.yawSpeed) < 0.0004) globe.yawSpeed = 0;
      if (Math.abs(globe.pitchSpeed) < 0.0004) globe.pitchSpeed = 0;
    }
    if (!reducedMotion) globe.yaw += 0.045 * delta;
    globe.pitch = Math.max(-0.68, Math.min(0.68, globe.pitch));

    render(now / 1000);
    globe.frameId = requestAnimationFrame(step);
  }

  function start() {
    if (globe.running || !globe.active || document.hidden) return;
    resize();
    globe.running = true;
    globe.lastTime = performance.now();
    globe.frameId = requestAnimationFrame(step);
  }

  function stop() {
    globe.running = false;
    cancelAnimationFrame(globe.frameId);
  }

  function setActive(value) {
    globe.active = Boolean(value);
    if (globe.active) start();
    else stop();
  }

  function pushTrailPoint(event) {
    const rect = stage.getBoundingClientRect();
    globe.trail.push({
      x: event.clientX - rect.left,
      y: event.clientY - rect.top,
      t: performance.now() / 1000,
    });
    if (globe.trail.length > 28) globe.trail.shift();
  }

  stage.addEventListener("pointerdown", (event) => {
    if (event.pointerType === "mouse" && event.button !== 0) return;
    globe.dragging = true;
    globe.lastX = event.clientX;
    globe.lastY = event.clientY;
    globe.yawSpeed = 0;
    globe.pitchSpeed = 0;
    globe.trail.length = 0;
    pushTrailPoint(event);
    if (stage.setPointerCapture) stage.setPointerCapture(event.pointerId);
  });

  stage.addEventListener("pointermove", (event) => {
    if (globe.dragging) {
      const deltaX = event.clientX - globe.lastX;
      const deltaY = event.clientY - globe.lastY;
      globe.lastX = event.clientX;
      globe.lastY = event.clientY;
      globe.yaw += deltaX * 0.0055;
      globe.pitch = Math.max(-0.68, Math.min(0.68, globe.pitch + deltaY * 0.0045));
      globe.yawSpeed = deltaX * 0.26;
      globe.pitchSpeed = deltaY * 0.18;
      pushTrailPoint(event);
      return;
    }
    const rect = stage.getBoundingClientRect();
    const normalizedX = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    const normalizedY = ((event.clientY - rect.top) / rect.height) * 2 - 1;
    globe.targetFollowYaw = Math.max(-1, Math.min(1, normalizedX)) * 0.17;
    globe.targetFollowPitch = Math.max(-1, Math.min(1, normalizedY)) * 0.1;
  });

  function endDrag(event) {
    if (!globe.dragging) return;
    globe.dragging = false;
    globe.targetFollowYaw = 0;
    globe.targetFollowPitch = 0;
    if (stage.releasePointerCapture && event.pointerId !== undefined && stage.hasPointerCapture?.(event.pointerId)) {
      stage.releasePointerCapture(event.pointerId);
    }
  }
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);
  stage.addEventListener("pointerleave", () => {
    if (globe.dragging) return;
    globe.targetFollowYaw = 0;
    globe.targetFollowPitch = 0;
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
    else start();
  });

  if (window.ResizeObserver) {
    new ResizeObserver(() => resize()).observe(stage);
  } else {
    window.addEventListener("resize", resize);
  }

  resize();
  return { setActive };
})();
