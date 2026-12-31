/* Tombol tema di menu atas, dan menu HP yang menutup sendiri setelah halamannya dipilih. */

const PAGES = ["", "rute", "durasi", "cara-kerja"];
const app = () => document.querySelector('[data-testid="stApp"]');
const isDark = () => getComputedStyle(app()).colorScheme === "dark";
const nextFrame = () => new Promise(requestAnimationFrame);

// Streamlit belum menyediakan cara resmi untuk mengganti tema dari komponen. Pengaturnya
// dicari di pohon React, supaya tema berganti seketika dan isian di halaman tidak hilang.
function themeContext() {
  const start = app();
  const key = Object.keys(start).find((name) => name.startsWith("__reactFiber$"));
  for (let fiber = start[key]; fiber; fiber = fiber.return) {
    const value = fiber.memoizedProps?.value;
    if (value?.setTheme && value.availableThemes?.length) return value;
  }
  return null;
}

// Streamlit menyimpan tema per alamat halaman, jadi pilihannya disalin ke semua halaman.
function remember(name) {
  const saved = Object.keys(localStorage).find((key) => key.startsWith("stActiveTheme-"));
  const version = saved?.match(/-v\d+$/)?.[0] ?? "-v2";
  const base = location.pathname.replace(/[^/]*$/, "");
  for (const page of PAGES) localStorage.setItem(`stActiveTheme-${base}${page}${version}`, JSON.stringify(name));
}

async function apply(name) {
  const context = themeContext();
  const theme = context?.availableThemes.find((item) => item.name.endsWith(name));
  if (theme) context.setTheme(theme);
  remember(name);
  // Susunan dalam Streamlit berubah: muat ulang, temanya dibaca dari penyimpanan tadi.
  if (!theme) return location.reload();
  for (let i = 0; i < 60 && isDark() !== (name === "Dark"); i++) await nextFrame();
}

let goal = null; // tema yang sedang dituju, supaya klik beruntun tetap bergantian
let cover = null;

// Warna lama menutup layar selama tema berganti, lalu menyusut ke arah tombolnya. Transisi
// bawaan peramban (View Transitions) tidak dipakai: di beranda yang berisi adegan 3D ia
// lambat dan bisa membuat tab berhenti.
async function switchTheme(button) {
  const name = (goal ?? (isDark() ? "Dark" : "Light")) === "Dark" ? "Light" : "Dark";
  goal = name;
  cover?.remove();
  cover = null;
  if (calm.matches) return apply(name);

  const { left, top, width, height } = button.getBoundingClientRect();
  const [x, y] = [left + width / 2, top + height / 2];
  const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  const layer = document.createElement("div");
  layer.className = "tirai-tema";
  layer.setAttribute("aria-hidden", "true");
  layer.style.background = getComputedStyle(app()).backgroundColor;
  document.body.append(layer);
  cover = layer;
  try {
    await apply(name);
  } finally {
    layer.animate(
      { clipPath: [`circle(${radius}px at ${x}px ${y}px)`, `circle(0 at ${x}px ${y}px)`] },
      { duration: 560, easing: "cubic-bezier(0.5, 0, 0.2, 1)", fill: "forwards" },
    ).finished.catch(() => {}).then(() => layer.remove());
  }
}

// Dicoba lagi sampai benar-benar tertutup, karena HP yang lambat bisa melewatkan klik pertama.
async function closeSidebar() {
  const isOpen = () => document.querySelector('[data-testid="stSidebar"][data-collapsed="false"]');
  for (let i = 0; i < 12 && isOpen(); i++) {
    document.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click();
    await new Promise((done) => setTimeout(done, 250));
  }
}

export default function ({ parentElement: root }) {
  const controller = new AbortController();
  const { signal } = controller;
  const button = root.querySelector(".tema");

  const label = (dark) => {
    const text = dark ? "Mode terang" : "Mode gelap";
    button.querySelector("span").textContent = text;
    button.setAttribute("aria-label", text);
    button.classList.toggle("gelap", dark);
  };
  label(isDark());
  button.addEventListener("click", () => {
    const done = switchTheme(button);
    const asked = goal;
    label(asked === "Dark");
    done.finally(() => { if (goal === asked) goal = null; });
  }, { signal });
  // Tema juga bisa berubah dari pengaturan perangkat.
  const watcher = new MutationObserver(() => { if (!goal) label(isDark()); });
  watcher.observe(app(), { attributes: true, attributeFilter: ["class"] });

  document.addEventListener("click", (event) => {
    if (innerWidth >= 768 || !event.target.closest?.('[data-testid="stSidebarNavLink"]')) return;
    setTimeout(closeSidebar, 60);
  }, { signal });
  return renew(root, () => {
    watcher.disconnect();
    controller.abort();
  });
}
