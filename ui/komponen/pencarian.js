/* Memutar rekaman pencarian rute: dari pembagian manual sampai susunan terbaik. */

const STEP_MS = 330;
const made = new WeakMap();

function start(root, data, signal) {
  const canvas = root.querySelector("canvas");
  const [time, saved, button, slider] = [".waktu", ".hemat", "button", "input"].map((name) => root.querySelector(name));
  const steps = data.langkah;
  const [first, best] = [steps[0].selesai, steps[steps.length - 1].selesai];
  // Susunan baru digambar menebal sementara yang lama memudar.
  let at = calm.matches ? steps.length - 1 : 0;
  let playing = !calm.matches;
  let changed = 0;
  let drawn = 0;
  slider.max = steps.length - 1;

  const height = (value) => 6 + (78 * (first - value)) / (first - best);
  const curve = (until) => steps.slice(0, until + 1).map((step, i) =>
    `${i ? `H${((300 * i) / (steps.length - 1)).toFixed(1)}V` : "M0 "}${height(step.selesai).toFixed(1)}`).join("");
  root.querySelector(".semua").setAttribute("d", curve(steps.length - 1));

  const [cos, sin] = [Math.cos(0.5), Math.sin(0.5)];
  const spots = [data.depot, ...data.titik].map(([x, y]) => [x * cos - y * sin, -(x * sin + y * cos)]);
  const range = (axis) => [Math.min(...spots.map((spot) => spot[axis])), Math.max(...spots.map((spot) => spot[axis]))];
  const [[left, right], [top, bottom]] = [range(0), range(1)];

  const show = (step, now = performance.now()) => {
    at = step;
    changed = now;
    const { selesai } = steps[at];
    slider.value = at;
    slider.setAttribute("aria-valuetext", `Langkah ${at + 1} dari ${steps.length}, ${durationText(selesai)}`);
    time.textContent = durationText(selesai);
    saved.textContent = at
      ? `Langkah ${at + 1} dari ${steps.length}. Sudah ${durationText(first - selesai)} lebih cepat daripada susunan awal.`
      : "Susunan awal: dibagi menurut wilayah, lalu selalu ke titik terdekat.";
    root.querySelector(".lewat").setAttribute("d", curve(at));
  };
  const play = (value) => {
    playing = value;
    button.textContent = playing ? "Jeda" : "Putar";
  };
  button.onclick = () => {
    if (!playing && at === steps.length - 1) show(0);
    play(!playing);
  };
  slider.oninput = () => {
    play(false);
    show(Number(slider.value));
  };

  const draw = (now) => {
    if (now - drawn > 500) changed = now; // baru terlihat lagi: lanjutkan, jangan langsung melompat
    drawn = now;
    const wait = at === 0 || at === steps.length - 1 ? 2400 : STEP_MS;
    if (playing && now - changed > wait) show(at === steps.length - 1 ? 0 : at + 1, now);
    const { ratio, width, height: tall } = fitCanvas(canvas);
    if (!width) return;
    const pen = canvas.getContext("2d");
    const scale = Math.min((width - 56) / (right - left), (tall - 56) / (bottom - top));
    const place = ([x, y]) => [width / 2 + (x - (left + right) / 2) * scale, tall / 2 + (y - (top + bottom) / 2) * scale];
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.clearRect(0, 0, width, tall);
    pen.lineJoin = "round";
    const fresh = clamp((now - changed) / 260);
    for (const [step, alpha] of [[at - 1, 1 - fresh], [at, 0.25 + 0.75 * fresh]]) {
      if (!steps[step] || alpha <= 0) continue;
      steps[step].rute.forEach((route, i) => {
        pen.globalAlpha = alpha;
        pen.strokeStyle = VEHICLES[i];
        pen.lineWidth = 2.4;
        pen.beginPath();
        [0, ...route.map((stop) => stop + 1), 0].forEach((spot, k) => pen[k ? "lineTo" : "moveTo"](...place(spots[spot])));
        pen.stroke();
        pen.globalAlpha = 1;
        if (step === at) route.forEach((stop) => {
          pen.beginPath();
          pen.arc(...place(spots[stop + 1]), 3.6, 0, 7);
          pen.fillStyle = VEHICLES[i];
          pen.fill();
        });
      });
    }
    const [x, y] = place(spots[0]);
    pen.fillStyle = "#fff";
    pen.fillRect(x - 6, y - 6, 12, 12);
  };
  show(at);
  play(playing);
  animateWhileVisible(canvas, draw, signal);
}

export default function ({ parentElement }) {
  if (!made.has(parentElement)) {
    const controller = new AbortController();
    made.set(parentElement, controller);
    const root = parentElement.querySelector(".pencarian");
    asset("pencarian.json").then((reply) => reply.json()).then((data) => {
      if (!controller.signal.aborted) start(root, data, controller.signal);
    }).catch((error) => {
      root.hidden = true;
      console.warn(error.message);
    });
  }
  return () => {
    made.get(parentElement)?.abort();
    made.delete(parentElement);
  };
}
