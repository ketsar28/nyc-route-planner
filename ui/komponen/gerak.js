/* Setiap bagian halaman muncul dengan gerakannya sendiri saat pertama kali terlihat.
   Isinya tidak pernah disembunyikan lebih dulu, jadi tetap terbaca bila skrip ini gagal. */

const EASE = "cubic-bezier(0.2, 0.7, 0.2, 1)";
const rise = [{ opacity: 0, translate: "0 26px" }, {}];
const slide = [{ opacity: 0, translate: "-22px 0" }, {}];
const unveil = [{ clipPath: "inset(0 100% 0 0)", opacity: 0.2 }, { clipPath: "inset(0 0 0 0)", opacity: 1 }];
const lift = [{ opacity: 0, translate: "0 0.5em", clipPath: "inset(0 0 100% 0)" }, { opacity: 1, translate: "0 0", clipPath: "inset(-0.2em 0 -0.3em 0)" }];

// Urutannya penting: elemen memakai aturan pertama yang cocok.
const RULES = [
  [".jadwal tbody tr", slide, 420, 28],
  [".akurasi > div", rise, 650, 110],
  [".kode", unveil, 1100, 0],
  ["li", slide, 550, 90],
  ["h2, h3", lift, 700, 0],
  [".kaki", rise, 600, 0],
  ['[data-testid="stExpander"]', rise, 600, 0],
  ['[data-testid="stElementContainer"]', rise, 650, 45],
];
const SKIP = '.st-key-beranda, .st-key-bilah, .st-key-gerak, .kepala, [data-testid="stTooltipContent"]';
const TARGETS = RULES.map(([selector]) => selector).join(",");
const known = new WeakSet(); // bertahan saat halaman dihitung ulang, jadi gerakannya tidak berulang

// Pembungkus yang isinya sudah bergerak sendiri tidak ikut digerakkan.
const isWrapper = (node) => node.matches('[data-testid="stElementContainer"]')
  && node.querySelector("h1, h2, h3, li, .jadwal, .akurasi, .kode, .kaki, .kepala, style:only-child");

// "2,79 menit" dihitung naik dari nol dengan jumlah desimal yang sama.
function countUp(node) {
  const text = node.textContent;
  const [number] = text.match(/\d+(,\d+)?/) ?? [];
  if (!number) return;
  const digits = number.split(",")[1]?.length ?? 0;
  const goal = Number(number.replace(",", "."));
  const began = performance.now();
  const step = (now) => {
    const part = clamp((now - began) / 1200);
    const value = (goal * (1 - (1 - part) ** 3)).toFixed(digits).replace(".", ",");
    node.textContent = part < 1 ? text.replace(number, value) : text;
    if (part < 1 && node.isConnected) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

export default function ({ parentElement: root }) {
  if (calm.matches) return undefined;
  const page = document.querySelector('[data-testid="stMain"]');

  const watcher = new IntersectionObserver((entries) => {
    let order = 0;
    for (const { target, isIntersecting } of entries) {
      if (!isIntersecting) continue;
      watcher.unobserve(target);
      known.add(target);
      const [selector, frames, duration, gap] = RULES.find(([rule]) => target.matches(rule));
      target.animate(frames, { duration, delay: Math.min(order * gap, 500), easing: EASE, fill: "backwards" });
      if (selector === ".akurasi > div") countUp(target.querySelector("dd"));
      order += 1;
    }
  });

  const scan = () => {
    frame = 0;
    for (const node of page.querySelectorAll(TARGETS)) {
      if (known.has(node) || node.closest(SKIP)) continue;
      if (isWrapper(node)) known.add(node);
      else watcher.observe(node);
    }
  };
  let frame = requestAnimationFrame(scan);
  const changes = new MutationObserver(() => { frame ||= requestAnimationFrame(scan); });
  changes.observe(page, { childList: true, subtree: true });

  return renew(root, () => {
    changes.disconnect();
    watcher.disconnect();
    cancelAnimationFrame(frame);
  });
}
