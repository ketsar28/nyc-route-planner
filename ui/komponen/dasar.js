/* Dipakai bersama oleh beberapa komponen. Digabung di depan berkas komponen oleh ui/komponen/__init__.py. */

const VEHICLES = ["#338ced", "#e76624", "#00a888", "#e24d8b", "#d28e05", "#9887ef"];
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const byTouch = matchMedia("(hover: none) and (pointer: coarse)"); // HP dan tablet

const clamp = (value, low = 0, high = 1) => Math.min(high, Math.max(low, value));
const mix = (a, b, part) => a + (b - a) * part;
const ease = (part) => part * part * (3 - 2 * part);
const asset = (name) => fetch(new URL(`app/static/${name}`, document.baseURI)).then((reply) => {
  if (!reply.ok) throw new Error(`${name} tidak ditemukan`);
  return reply;
});

function clockText(startHour, seconds) {
  const minutes = (startHour * 60 + Math.round(seconds / 60)) % 1440;
  return `${String(Math.floor(minutes / 60)).padStart(2, "0")}.${String(minutes % 60).padStart(2, "0")}`;
}

function durationText(seconds) {
  const minutes = Math.round(seconds / 60);
  const [hours, rest] = [Math.floor(minutes / 60), minutes % 60];
  if (!hours) return `${rest} menit`;
  return rest ? `${hours} jam ${rest} menit` : `${hours} jam`;
}

// Animasi hanya berjalan saat elemennya terlihat, supaya baterai dan prosesor tidak terbuang.
function animateWhileVisible(element, draw, signal) {
  let frame = 0;
  let visible = false;
  const loop = (now) => {
    draw(now);
    frame = visible && !document.hidden ? requestAnimationFrame(loop) : 0;
  };
  const wake = () => {
    if (visible && !frame && !signal.aborted) frame = requestAnimationFrame(loop);
  };
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    wake();
  }, { rootMargin: "80px" });
  observer.observe(element);
  document.addEventListener("visibilitychange", wake, { signal });
  signal.addEventListener("abort", () => {
    visible = false;
    observer.disconnect();
    cancelAnimationFrame(frame);
  });
}

// Streamlit memanggil skrip komponen lagi setiap kali data atau tema berubah, tanpa membersihkan
// yang lama. Tanpa ini, satu klik akan diproses dua kali atau lebih.
const cleanups = new WeakMap();
function renew(root, cleanup) {
  cleanups.get(root)?.();
  cleanups.set(root, cleanup);
  return cleanup;
}

// Menunda gerakan pembuka sampai elemennya terlihat, supaya tidak terlewat di luar layar.
function onFirstView(element, run) {
  const observer = new IntersectionObserver((entries) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    observer.disconnect();
    run();
  }, { threshold: 0.25 });
  observer.observe(element);
}

function fitCanvas(canvas, limit = 2) {
  const ratio = Math.min(devicePixelRatio || 1, limit);
  const [width, height] = [canvas.clientWidth, canvas.clientHeight];
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  return { ratio, width, height };
}

/* Jalur kendaraan: titik demi titik beserta waktunya, supaya posisinya mudah dicari. */
function timedPath(route) {
  const points = [];
  for (const { dari, sampai, jalur } of route.ruas) {
    let length = 0;
    const part = [0];
    for (let i = 2; i < jalur.length; i += 2) {
      length += Math.hypot(jalur[i] - jalur[i - 2], jalur[i + 1] - jalur[i - 1]);
      part.push(length);
    }
    for (let i = 0; i < part.length; i++) {
      points.push([jalur[2 * i], jalur[2 * i + 1], mix(dari, sampai, length ? part[i] / length : 1)]);
    }
  }
  return points;
}

function positionAt(path, time) {
  let low = 0;
  let high = path.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (path[middle][2] < time) low = middle + 1;
    else high = middle;
  }
  if (!low || path[low][2] < time) return path[low];
  const [a, b] = [path[low - 1], path[low]];
  const part = clamp((time - a[2]) / (b[2] - a[2] || 1));
  return [mix(a[0], b[0], part), mix(a[1], b[1], part), time];
}
