/* Beranda: kota dari titik jemput taksi dalam 3D, cerita yang mengikuti gulir, dan adu cepat. */

const FLEET = "4";
const LOOP_SECONDS = 26; // satu putaran perjalanan armada di layar
const RACE_SECONDS = 11;

/* ---------- WebGL ---------- */

// Malam: cahaya saling menambah di atas latar gelap. Siang: tinta di atas latar terang.
// uDay bergerak dari 0 ke 1, dan alfa 0 membuat pencampurannya kembali menjumlahkan cahaya.
const SKY = { night: [0.043, 0.051, 0.067], day: [0.933, 0.949, 0.969] }; // sama dengan --langit

const CAMERA = `
  uniform vec2 uTarget, uShift; uniform vec4 uView; uniform float uAspect;
  vec4 place(vec3 p) {
    vec2 d = p.xy - uTarget;
    float cb = cos(uView.x), sb = sin(uView.x), cp = cos(uView.y), sp = sin(uView.y);
    vec2 r = vec2(d.x * cb - d.y * sb, d.x * sb + d.y * cb);
    float w = uView.z - p.z * cp + r.y * sp;
    return vec4(vec2(r.x / uAspect, r.y * cp + p.z * sp) * uView.w + uShift * w, 0., w);
  }`;

const CITY = [`${CAMERA}
  attribute vec3 aAt; attribute float aSeed;
  uniform float uRise, uFlat, uTime, uPixel, uDim, uFog; varying float vLight;
  void main() {
    float up = clamp(uRise * 1.7 - aSeed * .7, 0., 1.);
    vec3 p = vec3(aAt.xy, aAt.z * uFlat * up * (2. - up));
    gl_Position = place(p);
    float near = uPixel / max(gl_Position.w, .1);
    gl_PointSize = clamp(near * .05, 1.3, 12.);
    float blink = .82 + .18 * sin(uTime * (.6 + aSeed) + aSeed * 40.);
    vLight = uDim * up * blink * (.42 + .58 * aSeed) * smoothstep(34., 9., gl_Position.w * uFog);
  }`, `
  precision mediump float; varying float vLight; uniform float uDay;
  void main() {
    float d = length(gl_PointCoord - .5) * 2.;
    vec3 night = mix(vec3(1., .62, .12), vec3(1., .9, .55), vLight) * vLight * smoothstep(1., .1, d);
    float ink = clamp(vLight * 1.15, 0., .92) * smoothstep(1., .55, d);
    vec3 day = mix(vec3(.47, .53, .62), vec3(.80, .47, .02), smoothstep(.25, .8, vLight));
    gl_FragColor = vec4(mix(night, day * ink, uDay), ink * uDay);
  }`];

const DOTS = [`${CAMERA}
  attribute vec3 aAt; attribute float aSeen; attribute vec3 aColor; attribute float aSize;
  uniform float uNow, uUntil, uBase, uTrail, uPixel; varying vec3 vColor; varying float vLight;
  void main() {
    gl_Position = place(aAt);
    float age = uNow - aSeen;
    vLight = (aSeen <= uUntil ? uBase : 0.) + (age >= 0. ? uTrail * exp(-age / 420.) : 0.);
    gl_PointSize = vLight > .01 ? clamp(uPixel / max(gl_Position.w, .1) * aSize, 1.5, 60.) : 0.;
    vColor = aColor;
  }`, `
  precision mediump float; varying vec3 vColor; varying float vLight; uniform float uCore, uDay;
  void main() {
    float d = length(gl_PointCoord - .5) * 2.;
    float glow = smoothstep(1., 0., d);
    float core = smoothstep(.45, .25, d);
    vec3 night = vColor * vLight * glow + vec3(uCore) * vLight * core;
    // Titik putih menjadi tinta gelap di siang hari, kendaraan tetap berwarna dengan inti putih.
    float white = step(2.99, vColor.r + vColor.g + vColor.b);
    float ink = clamp(vLight * mix(glow * 1.7, smoothstep(.62, .5, d) * 1.4, step(.01, uCore)), 0., 1.);
    vec3 day = mix(mix(vColor, vec3(1.), core * uCore), vec3(.08, .09, .11), white);
    gl_FragColor = vec4(mix(night, day * ink, uDay), ink * uDay);
  }`];

const WEB = [`${CAMERA}
  attribute vec3 aAt; attribute float aSeen; uniform float uNow; varying float vLight;
  void main() { gl_Position = place(aAt); vLight = smoothstep(aSeen, aSeen + .12, uNow); }`, `
  precision mediump float; varying float vLight; uniform float uBase, uDay;
  void main() {
    float ink = vLight * uBase * 1.5;
    gl_FragColor = vec4(mix(vec3(.62, .74, 1.) * vLight * uBase, vec3(.16, .3, .6) * ink, uDay), ink * uDay);
  }`];

function program(gl, [vertex, fragment]) {
  const made = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, type === gl.VERTEX_SHADER ? `precision highp float;${source}` : source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(made, shader);
  }
  gl.linkProgram(made);
  const uniforms = {};
  for (let i = 0; i < gl.getProgramParameter(made, gl.ACTIVE_UNIFORMS); i++) {
    const { name } = gl.getActiveUniform(made, i);
    uniforms[name] = gl.getUniformLocation(made, name);
  }
  return { made, uniforms };
}

function mesh(gl, shader, layout, values, usage) {
  const buffer = gl.createBuffer();
  const width = layout.reduce((sum, [, size]) => sum + size, 0);
  const item = { buffer, count: values.length / width, shader };
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(values), usage ?? gl.STATIC_DRAW);
  item.draw = (mode, uniforms, count = item.count) => {
    gl.useProgram(shader.made);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    let offset = 0;
    for (const [name, size] of layout) {
      const at = gl.getAttribLocation(shader.made, name);
      gl.enableVertexAttribArray(at);
      gl.vertexAttribPointer(at, size, gl.FLOAT, false, width * 4, offset * 4);
      offset += size;
    }
    for (const [name, value] of Object.entries(uniforms)) {
      const at = shader.uniforms[name];
      if (at === undefined) continue;
      if (Array.isArray(value)) gl[`uniform${value.length}f`](at, ...value);
      else gl.uniform1f(at, value);
    }
    gl.drawArrays(mode, 0, count);
  };
  return item;
}

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);

function buildScene(canvas, towers, data) {
  const gl = canvas.getContext("webgl", { alpha: false, antialias: false, powerPreference: "low-power" });
  if (!gl) throw new Error("WebGL tidak tersedia");
  const plan = data.armada[FLEET].perencana;
  const paths = plan.rute.map(timedPath);

  const city = [];
  for (let i = 0; i < towers.length; i += 3) {
    city.push(towers[i] / 1000, towers[i + 1] / 1000, towers[i + 2] / 1000, Math.random());
  }
  const trail = [];
  paths.forEach((path, i) => {
    const color = rgb(VEHICLES[plan.rute[i].kendaraan]);
    for (let k = 1; k < path.length; k++) {
      const [a, b] = [path[k - 1], path[k]];
      const steps = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 28));
      for (let j = 0; j < steps; j++) {
        const part = j / steps;
        trail.push(mix(a[0], b[0], part) / 1000, mix(a[1], b[1], part) / 1000, 0, mix(a[2], b[2], part), ...color, 0.13);
      }
    }
  });
  const places = [data.depot, ...data.titik].map(([x, y]) => [x / 1000, y / 1000]);
  const stops = places.flatMap(([x, y], i) => [x, y, 0.01, i / places.length, 1, 1, 1, i ? 0.34 : 0.6]);
  const web = [];
  places.forEach((a, i) => places.slice(i + 1).forEach((b) => {
    const seen = Math.random() * 0.85;
    web.push(...a, 0, seen, ...b, 0, seen);
  }));

  const dots = program(gl, DOTS);
  const dotLayout = [["aAt", 3], ["aSeen", 1], ["aColor", 3], ["aSize", 1]];
  return {
    gl,
    paths,
    finish: plan.selesai,
    colors: plan.rute.map((route) => rgb(VEHICLES[route.kendaraan])),
    city: mesh(gl, program(gl, CITY), [["aAt", 3], ["aSeed", 1]], city),
    trail: mesh(gl, dots, dotLayout, trail),
    stops: mesh(gl, dots, dotLayout, stops),
    cars: mesh(gl, dots, dotLayout, new Array(8 * paths.length).fill(0), gl.DYNAMIC_DRAW),
    web: mesh(gl, program(gl, WEB), [["aAt", 3], ["aSeen", 1]], web),
  };
}

// Sudut pandang tiap bab: sasaran (km), arah, kemiringan, jarak, tinggi menara, terang kota.
const SHOTS = [
  { x: -0.3, y: -0.3, turn: 0.86, tilt: 1.27, far: 9.4, flat: 0.62, dim: 1 },
  { x: 1.2, y: -0.8, turn: 0.5, tilt: 0.42, far: 21, flat: 0.12, dim: 0.42 },
  { x: 1.6, y: -1.2, turn: 0.42, tilt: 0.3, far: 20, flat: 0.03, dim: 0.22 },
  { x: 2.0, y: -1.6, turn: 0.36, tilt: 0.34, far: 20.5, flat: 0.03, dim: 0.26 },
  { x: -0.2, y: -0.2, turn: 0.86, tilt: 1.02, far: 12.5, flat: 0.4, dim: 0.6 },
];

function shotAt(shots, progress) {
  const from = Math.min(Math.floor(progress), shots.length - 2);
  const part = ease(clamp(progress - from));
  return Object.fromEntries(Object.keys(shots[0]).map((key) => [key, mix(shots[from][key], shots[from + 1][key], part)]));
}

const ZOOM = 1.9;

// Di layar tegak, kamera mundur dan berputar sampai seluruh rute muat di ruang kosong di atas kartu.
// `room` adalah bagian tinggi layar yang kosong. Angka 21,5 dan 18,5 adalah lebar dan tinggi rutenya (km).
function uprightShots(aspect, room) {
  const far = Math.max((21.5 * ZOOM) / 2 / aspect, (18.5 * ZOOM) / 2 / room);
  const whole = (turn) => ({ x: 6.8, y: -3, turn, tilt: 0.24, far });
  const own = [{ far: 14.1 }, whole(0.2), whole(0.12), whole(0.08), { x: 0.9, far: 20.5 }];
  return SHOTS.map((shot, i) => ({ ...shot, ...own[i] }));
}

// Sama dengan batas layar tegak di beranda.css.
const upright = (width, height) => width <= 860 && width / height <= 1.3;

function drawScene(scene, canvas, state, now) {
  const { gl } = scene;
  const { ratio, width, height } = fitCanvas(canvas, state.sharp);
  if (!width) return;
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(...SKY.night.map((value, i) => mix(value, SKY.day[i], state.day)), 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  const s = state.progress;
  const wide = !upright(width, height);
  const shot = shotAt(wide ? SHOTS : state.shots, s);
  const sway = calm.matches ? 0 : 1;
  const camera = {
    uTarget: [shot.x, shot.y],
    uView: [
      shot.turn + state.spin + sway * (Math.sin(now / 9000) * 0.05 + state.pointer[0] * 0.07 * state.lean),
      shot.tilt + sway * state.pointer[1] * 0.035 * state.lean,
      shot.far,
      ZOOM,
    ],
    uShift: wide ? [mix(0.42, 0.3, clamp(s)), mix(-0.3, 0.02, clamp(s))] : [0, mix(state.low, state.high, clamp(s))],
    uAspect: width / height,
    uDay: state.day,
    uPixel: height * ratio * ZOOM * 0.5,
    uFog: wide ? 1 : shotAt(SHOTS, s).far / shot.far, // kota tidak ikut memudar saat kameranya mundur
  };
  // Lingkaran waktu armada. Pada bab "dibagi", waktunya mengikuti gulir.
  const loop = calm.matches ? scene.finish : ((now - state.since) / 1000 / LOOP_SECONDS % 1.06) * scene.finish;
  const drawing = s > 2 && s < 3;
  const time = drawing ? (s - 2) * 1.1 * scene.finish : loop;
  state.time = Math.min(time, scene.finish);

  scene.city.draw(gl.POINTS, { ...camera, uRise: state.rise, uFlat: shot.flat, uDim: shot.dim, uTime: now / 1000 });
  const web = clamp((s - 1.1) * 2.2) * clamp((2.45 - s) * 2.4);
  if (web > 0) scene.web.draw(gl.LINES, { ...camera, uNow: clamp((s - 1.1) * 1.4) + 0.15, uBase: 0.085 * web });

  const ride = clamp(1 - s * 1.6) * 0.9 + clamp((s - 2) * 8) * 0.8;
  const base = clamp((s - 2) * 8) * mix(0.62, 0.3, clamp((s - 3) * 2));
  scene.trail.draw(gl.POINTS, {
    ...camera, uNow: time, uUntil: s >= 3 ? 1e9 : time, uBase: base, uTrail: ride * state.rise, uCore: 0,
  });
  const seen = clamp((s - 0.35) * 1.9) * 1.05;
  scene.stops.draw(gl.POINTS, {
    ...camera, uNow: -1, uUntil: seen, uBase: mix(0.75, 0.45, clamp((s - 3) * 2)) * (seen > 0 ? 1 : 0), uTrail: 0, uCore: 0.6,
  });
  if (ride > 0) {
    const cars = scene.paths.flatMap((path, i) => {
      const [x, y] = positionAt(path, time);
      return [x / 1000, y / 1000, 0.02, 0, ...scene.colors[i], 0.62];
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, scene.cars.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, new Float32Array(cars));
    scene.cars.draw(gl.POINTS, { ...camera, uNow: -1, uUntil: 1, uBase: ride, uTrail: 0, uCore: 0.9 });
  }
}

/* ---------- Adu cepat ---------- */

function drawRace(panel, data, plan, time) {
  const { canvas } = panel;
  const { ratio, width, height } = fitCanvas(canvas);
  if (!width) return;
  const pen = canvas.getContext("2d");
  // Peta diputar supaya Manhattan tegak, lalu dipaskan ke panel. Panel di HP sempit dan tinggi,
  // jadi rutenya direbahkan ke arah bandara supaya tampil hampir dua kali lebih besar.
  const angle = width < height * 0.8 ? -1.22 : 0.5;
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  const turn = ([x, y]) => [x * cos - y * sin, -(x * sin + y * cos)];
  const all = [data.depot, ...data.titik].map(turn);
  const [xs, ys] = [all.map((p) => p[0]), all.map((p) => p[1])];
  const [left, right, top, bottom] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const scale = Math.min((width - 48) / (right - left), (height - 48) / (bottom - top));
  const at = (point) => {
    const [x, y] = turn(point);
    return [width / 2 + (x - (left + right) / 2) * scale, height / 2 + (y - (top + bottom) / 2) * scale];
  };
  pen.setTransform(ratio, 0, 0, ratio, 0, 0);
  pen.clearRect(0, 0, width, height);
  pen.lineJoin = pen.lineCap = "round";
  const reached = new Map();
  plan.rute.forEach((route, i) => {
    const path = panel.paths[i];
    pen.strokeStyle = VEHICLES[route.kendaraan];
    for (const [alpha, thick, until] of [[0.2, 1.5, Infinity], [1, 2.6, time]]) {
      pen.globalAlpha = alpha;
      pen.lineWidth = thick;
      pen.beginPath();
      path.forEach((point, k) => {
        if (point[2] <= until) pen[k ? "lineTo" : "moveTo"](...at(point));
      });
      if (until < route.selesai) pen.lineTo(...at(positionAt(path, time)));
      pen.stroke();
    }
    route.titik.forEach((stop, k) => {
      if (route.ruas[k].sampai <= time) reached.set(stop, VEHICLES[route.kendaraan]);
    });
  });
  pen.globalAlpha = 1;
  const idle = isDay(canvas) ? "#7d8695" : "#aeb4be";
  data.titik.forEach((point, i) => {
    pen.beginPath();
    pen.arc(...at(point), reached.has(i) ? 3.4 : 2.6, 0, 7);
    pen.fillStyle = reached.get(i) ?? idle;
    pen.fill();
  });
  const [x, y] = at(data.depot);
  pen.fillStyle = "#f7c325";
  pen.fillRect(x - 5, y - 5, 10, 10);
  plan.rute.forEach((route, i) => {
    if (time >= route.selesai) return;
    pen.beginPath();
    pen.arc(...at(positionAt(panel.paths[i], time)), 6, 0, 7);
    pen.fillStyle = VEHICLES[route.kendaraan];
    pen.fill();
    pen.lineWidth = 2;
    pen.strokeStyle = "#fff";
    pen.stroke();
  });
}

function setupRace(root, data, signal) {
  const race = root.querySelector(".adu");
  const panels = ["manual", "perencana"].map((name) => {
    const box = race.querySelector(`[data-cara="${name}"]`);
    return { name, box, canvas: box.querySelector("canvas"), clock: box.querySelector("output"), bar: box.querySelector("i") };
  });
  const verdict = race.querySelector(".putusan");
  let plans;
  let time = 0;
  let last = 0;
  let started = false;

  const choose = (fleet) => {
    race.querySelectorAll("[data-armada]").forEach((button) => {
      button.setAttribute("aria-pressed", button.dataset.armada === fleet);
    });
    plans = data.armada[fleet];
    panels.forEach((panel) => {
      panel.paths = plans[panel.name].rute.map(timedPath);
    });
    const gap = plans.manual.selesai - plans.perencana.selesai;
    verdict.textContent = `Dengan ${fleet} kendaraan, perencana selesai ${durationText(gap)} lebih awal, `
      + `atau ${Math.round((100 * gap) / plans.manual.selesai)}% lebih cepat.`;
    restart();
  };
  const restart = () => {
    time = calm.matches ? plans.manual.selesai : 0;
    last = 0;
    if (calm.matches) paint();
  };
  const paint = () => {
    panels.forEach((panel) => {
      const plan = plans[panel.name];
      const done = time >= plan.selesai;
      drawRace(panel, data, plan, Math.min(time, plan.selesai));
      panel.clock.textContent = clockText(data.jam, Math.min(time, plan.selesai));
      panel.bar.style.transform = `scaleX(${clamp(time / plans.manual.selesai, 0, plan.selesai / plans.manual.selesai)})`;
      panel.box.classList.toggle("selesai", done);
    });
    verdict.classList.toggle("tampil", time >= plans.perencana.selesai);
  };
  race.querySelector(".pilihan").onclick = ({ target }) => target.dataset.armada && choose(target.dataset.armada);
  race.querySelector(".ulangi").onclick = restart;
  choose(FLEET);
  onFirstView(race.querySelector(".papan"), () => { started = true; });
  animateWhileVisible(race.querySelector(".papan"), (now) => {
    if (started && last && !calm.matches) {
      time = Math.min(time + (Math.min(now - last, 100) / 1000 / RACE_SECONDS) * plans.manual.selesai, plans.manual.selesai);
    }
    last = now;
    paint();
  }, signal);
}

/* ---------- Siklus hidup ---------- */

const isDay = (node) => getComputedStyle(node).colorScheme !== "dark";

function setupStory(root, scroller, scene, data, signal) {
  const story = root.querySelector(".cerita");
  const canvas = story.querySelector("canvas");
  const clock = story.querySelector(".jam-hidup");
  const state = { progress: 0, rise: calm.matches ? 1 : 0, pointer: [0, 0], since: performance.now(), sharp: 1.75, low: -0.42, high: 0.3, shots: SHOTS, spin: 0, lean: 1, day: isDay(root) ? 1 : 0 };
  const aim = [0, 0];
  let last = 0;
  let slow = 0;

  const target = () => {
    const step = story.querySelector(".panggung").clientHeight || 1;
    return clamp((scroller.getBoundingClientRect().top - story.getBoundingClientRect().top) / step, 0, SHOTS.length - 1);
  };
  story.addEventListener("pointermove", (event) => {
    if (event.pointerType !== "mouse") return;
    aim[0] = (event.clientX / innerWidth) * 2 - 1;
    aim[1] = (event.clientY / innerHeight) * 2 - 1;
  }, { signal });

  // Di HP, kota diputar dengan menggeser jari ke samping, lalu kembali sendiri setelah dilepas.
  // Gulir ke atas dan ke bawah tetap milik peramban, lihat `touch-action` di beranda.css.
  let grip = null;
  let spinTo = 0;
  story.addEventListener("pointerdown", (event) => {
    if (event.pointerType !== "mouse" && event.isPrimary) grip = { x: event.clientX, from: spinTo };
  }, { signal });
  story.addEventListener("pointermove", (event) => {
    if (grip && event.isPrimary) spinTo = grip.from + ((event.clientX - grip.x) / innerWidth) * 2.6;
  }, { signal });
  for (const end of ["pointerup", "pointercancel"]) addEventListener(end, () => { grip = null; }, { signal });

  // Memiringkan HP menggantikan gerakan mouse. Posisi memegangnya dianggap sebagai titik tengah.
  let rest = null;
  if (byTouch.matches) addEventListener("deviceorientation", ({ beta, gamma }) => {
    if (beta === null || gamma === null) return;
    const held = [gamma, beta];
    rest = (rest ?? held).map((value, i) => mix(value, held[i], 0.01));
    held.forEach((value, i) => { aim[i] = clamp((value - rest[i]) / 18, -1, 1); });
    state.lean = 3;
  }, { signal });
  canvas.addEventListener("webglcontextlost", () => story.classList.add("tanpa-3d"), { signal });

  // Di layar tegak, kota diletakkan di tengah ruang kosong di bawah tombol.
  const buttons = story.querySelector(".pembuka .tombol");
  const cards = [...story.querySelectorAll(".bab > div")];
  const place = () => {
    const tall = canvas.clientHeight || 1;
    const top = (buttons.offsetTop + buttons.offsetHeight) / tall;
    state.low = Math.max(-0.66, 1 - (top + 0.96));
    // Ruang kosong di antara menu atas dan kartu tertinggi.
    const bar = 60 / tall;
    const room = Math.max(0.3, 1 - bar - (Math.max(...cards.map((card) => card.offsetHeight)) + 32) / tall);
    state.high = 1 - 2 * (bar + room / 2);
    state.shots = uprightShots(canvas.clientWidth / tall, room);
  };
  const watcher = new ResizeObserver(place);
  watcher.observe(canvas);
  watcher.observe(buttons.parentElement);
  signal.addEventListener("abort", () => watcher.disconnect());
  place();

  state.progress = target();
  animateWhileVisible(canvas, (now) => {
    const gap = Math.min(now - (last || now), 100);
    // Perangkat yang lambat mendapat ketajaman lebih rendah supaya gerakannya tetap halus.
    slow = last && now - last > 45 ? slow + 1 : Math.max(0, slow - 1);
    if (slow > 24 && state.sharp > 0.8) [state.sharp, slow] = [state.sharp * 0.75, 0];
    last = now;
    const follow = calm.matches ? 1 : 1 - Math.exp(-gap / 140);
    const before = state.progress;
    state.progress = mix(state.progress, target(), follow);
    state.day = mix(state.day, isDay(root) ? 1 : 0, calm.matches ? 1 : 1 - Math.exp(-gap / 90));
    if (before < 3 && state.progress >= 3) state.since = now;
    state.rise = Math.min(1, state.rise + gap / 2600);
    if (!grip) spinTo *= Math.exp(-gap / 1500);
    state.spin = calm.matches ? spinTo : mix(state.spin, spinTo, 1 - Math.exp(-gap / 110));
    state.pointer = state.pointer.map((value, i) => mix(value, aim[i], follow * 0.4));
    drawScene(scene, canvas, state, now);
    clock.textContent = clockText(data.jam, state.time);
  }, signal);
}

function fillText(root, data) {
  const { manual, perencana } = data.armada[FLEET];
  const places = data.titik.length + 1;
  const values = {
    pasang: (places * (places - 1)).toLocaleString("id-ID"),
    selesai: clockText(data.jam, perencana.selesai),
    manual: clockText(data.jam, manual.selesai),
  };
  root.querySelectorAll("[data-isi]").forEach((node) => { node.textContent = values[node.dataset.isi]; });
}

const pages = new WeakMap();

export default function (component) {
  const { parentElement } = component;
  const root = parentElement.querySelector(".beranda");
  // Pindah halaman lewat Streamlit, supaya tidak memuat ulang seluruh aplikasi.
  root.onclick = (event) => {
    const link = event.target.closest("a[data-buka]");
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    component.setTriggerValue("buka", link.dataset.buka);
  };
  if (!pages.has(parentElement)) {
    const controller = new AbortController();
    const { signal } = controller;
    pages.set(parentElement, controller);
    const host = parentElement.host ?? parentElement;
    const scroller = host.closest('[data-testid="stMain"]') ?? document.documentElement;
    const measure = () => root.style.setProperty("--layar", `${scroller.clientHeight}px`);
    const observer = new ResizeObserver(measure);
    observer.observe(scroller);
    signal.addEventListener("abort", () => observer.disconnect());
    measure();
    root.classList.add("siap");

    const shown = new IntersectionObserver((entries) => entries.forEach((entry) => {
      if (entry.isIntersecting) entry.target.classList.add("terlihat");
    }), { threshold: 0.25 });
    root.querySelectorAll(".muncul").forEach((node) => shown.observe(node));
    signal.addEventListener("abort", () => shown.disconnect());

    const plans = asset("beranda.json").then((reply) => reply.json());
    plans.then((data) => {
      if (signal.aborted) return;
      fillText(root, data);
      setupRace(root, data, signal);
    }).catch((error) => {
      root.querySelector(".adu").hidden = true;
      console.warn(error.message);
    });
    Promise.all([plans, asset("kota.bin").then((reply) => reply.arrayBuffer())]).then(([data, towers]) => {
      if (signal.aborted) return;
      const scene = buildScene(root.querySelector(".panggung canvas"), new Int16Array(towers), data);
      signal.addEventListener("abort", () => scene.gl.getExtension("WEBGL_lose_context")?.loseContext());
      setupStory(root, scroller, scene, data, signal);
      root.querySelector(".cerita").classList.add("hidup");
    }).catch((error) => {
      root.querySelector(".cerita").classList.add("tanpa-3d");
      console.warn("Adegan kota tidak ditampilkan:", error.message);
    });
  }
  return () => {
    pages.get(parentElement)?.abort();
    pages.delete(parentElement);
  };
}
