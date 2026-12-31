const SERVICE = "https://geosearch.planninglabs.nyc/v2/autocomplete";
const PAUSE = 250; // milidetik setelah ketikan terakhir
const cleanups = new WeakMap();

// Layanan menulis nama jalan dengan huruf besar semua.
const tidy = (label) => label.replace(/, USA$/, "").replace(/\b[A-Z]{3,}\b/g, (word) => word[0] + word.slice(1).toLowerCase());

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const input = parentElement.querySelector("input");
  const list = parentElement.querySelector("ul");
  const status = parentElement.querySelector("p");
  parentElement.querySelector("label").textContent = data.label;
  cleanups.get(parentElement)?.();

  let places = [];
  let active = -1;
  let timer = 0;
  let request = null;

  const say = (text) => {
    status.textContent = text;
    status.hidden = !text;
  };
  const close = () => {
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  };
  const mark = (index) => {
    active = index;
    [...list.children].forEach((item, i) => item.setAttribute("aria-selected", String(i === index)));
    if (index >= 0) input.setAttribute("aria-activedescendant", `saran-${index}`);
  };
  const pick = (place) => {
    if (!place) return;
    input.value = "";
    say(`Dipilih: ${place.label}`);
    close();
    setTriggerValue("picked", { ...place, id: Date.now() });
  };
  const show = () => {
    list.replaceChildren(...places.map((place, index) => {
      const item = document.createElement("li");
      item.id = `saran-${index}`;
      item.setAttribute("role", "option");
      item.textContent = place.label;
      // Pointerdown lebih dulu daripada blur, jadi daftarnya belum tertutup.
      item.onpointerdown = (event) => event.preventDefault();
      item.onclick = () => pick(place);
      return item;
    }));
    list.hidden = !places.length;
    input.setAttribute("aria-expanded", String(places.length > 0));
    mark(places.length ? 0 : -1);
    say(places.length ? "" : "Alamat tidak ditemukan di New York City.");
  };
  const search = async (text) => {
    request?.abort();
    request = new AbortController();
    const { signal } = request;
    try {
      const reply = await fetch(`${SERVICE}?size=5&text=${encodeURIComponent(text)}`, { signal });
      if (!reply.ok) throw new Error(reply.status);
      const { features } = await reply.json();
      if (signal.aborted) return;
      places = features.map(({ geometry, properties }) => ({
        label: tidy(properties.label),
        latitude: geometry.coordinates[1],
        longitude: geometry.coordinates[0],
      }));
      show();
    } catch (error) {
      if (error.name === "AbortError") return;
      close();
      say("Pencarian alamat sedang tidak bisa dihubungi. Coba lagi sebentar lagi.");
    }
  };

  input.oninput = () => {
    clearTimeout(timer);
    const text = input.value.trim();
    say("");
    if (text.length < 3) {
      request?.abort();
      return close();
    }
    timer = setTimeout(search, PAUSE, text);
  };
  input.onkeydown = (event) => {
    if (list.hidden) return;
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (step) mark((active + step + places.length) % places.length);
    else if (event.key === "Enter") pick(places[active]);
    else if (event.key === "Escape") close();
    else return;
    event.preventDefault();
  };
  input.onblur = close;

  const cleanup = () => {
    clearTimeout(timer);
    request?.abort();
  };
  cleanups.set(parentElement, cleanup);
  return cleanup;
}
