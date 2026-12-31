/* Tombol tema di menu atas, dan menu HP yang menutup sendiri setelah halamannya dipilih. */

const PAGES = ["", "rute", "durasi", "cara-kerja"];
const isDark = () => getComputedStyle(document.querySelector('[data-testid="stApp"]')).colorScheme === "dark";
const waitFor = async (find) => {
  for (let i = 0; i < 40; i++) {
    const found = find();
    if (found) return found;
    await new Promise((done) => setTimeout(done, 25));
  }
  return null;
};

// Streamlit menyimpan tema per alamat halaman. Pilihannya disalin supaya berlaku di semua halaman.
function rememberEverywhere() {
  const saved = Object.keys(localStorage).find((key) => key.startsWith("stActiveTheme-"));
  if (!saved) return;
  const version = saved.match(/-v\d+$/)?.[0] ?? "";
  const choice = JSON.stringify(isDark() ? "Dark" : "Light");
  const base = location.pathname.replace(/[^/]*$/, "");
  for (const page of PAGES) localStorage.setItem(`stActiveTheme-${base}${page}${version}`, choice);
}

// Tema diganti lewat pilihan bawaan Streamlit, jadi isian di halaman tidak hilang.
async function switchTheme() {
  const goal = isDark() ? "Light" : "Dark";
  document.documentElement.classList.add("ganti-tema");
  try {
    document.querySelector('[data-testid="stMainMenuButton"], [data-testid="stMainMenu"] button')?.click();
    const choices = await waitFor(() => document.querySelector('[data-testid="stThemeSwitcher"]'));
    const choice = [...(choices?.querySelectorAll('button, [role="menuitemradio"], [role="radio"]') ?? [])]
      .find((item) => `${item.textContent} ${item.getAttribute("aria-label")}`.includes(goal));
    choice?.click();
    await waitFor(() => isDark() === (goal === "Dark"));
    rememberEverywhere();
    document.querySelector('[data-testid="stMainMenuList"]')
      ?.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  } finally {
    document.documentElement.classList.remove("ganti-tema");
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

  const label = () => {
    const text = isDark() ? "Mode terang" : "Mode gelap";
    button.querySelector("span").textContent = text;
    button.setAttribute("aria-label", text);
    button.classList.toggle("gelap", isDark());
  };
  label();
  button.addEventListener("click", async () => {
    await switchTheme();
    label();
    button.focus();
  }, { signal });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => setTimeout(label, 100), { signal });

  document.addEventListener("click", (event) => {
    if (innerWidth >= 768 || !event.target.closest?.('[data-testid="stSidebarNavLink"]')) return;
    setTimeout(closeSidebar, 60);
  }, { signal });
  return () => controller.abort();
}
