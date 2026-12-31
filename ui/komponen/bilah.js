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

// Seperti fajar dan senja: terang naik dari bawah, gelap turun dari atas. Temanya berganti saat
// layar tertutup, jadi isinya tidak berkedip. Transisi bawaan peramban (View Transitions) tidak
// dipakai: bersama adegan 3D di beranda ia lambat dan bisa membuat tab berhenti.
async function switchTheme() {
  const name = (goal ?? (isDark() ? "Dark" : "Light")) === "Dark" ? "Light" : "Dark";
  goal = name;
  cover?.remove();
  const layer = document.createElement("div");
  cover = layer;
  if (!calm.matches) {
    layer.className = `tirai-tema ${name === "Dark" ? "senja" : "fajar"}`;
    layer.setAttribute("aria-hidden", "true");
    document.body.append(layer);
    const [from, to] = name === "Dark" ? ["-170vh", "100vh"] : ["100vh", "-170vh"];
    const move = (start, end, duration, easing) => {
      const translate = [`0 ${start}`, `0 ${end}`];
      const moved = layer.animate({ translate }, { duration, easing, fill: "forwards" }).finished.catch(() => {});
      return Promise.race([moved, new Promise((done) => setTimeout(done, duration + 200))]);
    };
    await move(from, "-35vh", 320, "cubic-bezier(0.45, 0, 0.75, 0.7)");
    if (cover !== layer) return; // sudah diklik lagi
    await apply(name);
    await nextFrame();
    move("-35vh", to, 520, "cubic-bezier(0.2, 0.45, 0.3, 1)").then(() => layer.remove());
  } else await apply(name);
  if (cover === layer) goal = null;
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
    switchTheme();
    label(goal === "Dark");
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
