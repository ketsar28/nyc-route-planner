/* Di HP, menu menutup sendiri setelah halamannya dipilih. Streamlit membiarkannya terbuka. */

export default function () {
  const controller = new AbortController();
  document.addEventListener("click", (event) => {
    if (innerWidth >= 768 || !event.target.closest?.('[data-testid="stSidebarNavLink"]')) return;
    setTimeout(() => document.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click(), 60);
  }, { signal: controller.signal });
  return () => controller.abort();
}
