/* Grafik batang yang bergerak halus saat nilainya berubah. Dua bentuk: per jam dan per faktor. */

const two = (value) => String(value).padStart(2, "0");

function node(tag, className, text) {
  const made = document.createElement(tag);
  if (className) made.className = className;
  if (text !== undefined) made.textContent = text;
  return made;
}

function drawHours(root, { menit, dipilih }, component) {
  if (root.children.length !== menit.length) {
    root.replaceChildren(...menit.map((_, hour) => {
      const bar = node("button");
      bar.type = "button";
      bar.append(node("output"), node("i"), node("span", "", hour % 3 ? "" : two(hour)));
      bar.querySelector("i").style.transitionDelay = `${hour * 16}ms`;
      return bar;
    }));
    root.getBoundingClientRect();
  }
  const top = Math.max(...menit);
  [...root.children].forEach((bar, hour) => {
    const minutes = Math.round(menit[hour]);
    bar.setAttribute("aria-label", `Berangkat pukul ${two(hour)}.00, ${minutes} menit`);
    bar.setAttribute("aria-pressed", hour === dipilih);
    bar.querySelector("output").textContent = minutes;
    bar.style.setProperty("--tinggi", menit[hour] / top);
    bar.onclick = () => component.setTriggerValue("jam", hour);
  });
  slideOver(root, (hour) => component.setTriggerValue("jam", hour));
}

// Batang di HP lebih sempit daripada jari. Menggesernya menampilkan menit tiap jam,
// dan jam terakhir yang disentuh terpilih saat jarinya diangkat.
function slideOver(root, choose) {
  const hourAt = ({ clientX }) => {
    const { left, width } = root.getBoundingClientRect();
    return clamp(Math.floor(((clientX - left) / width) * root.children.length), 0, root.children.length - 1);
  };
  const mark = (hour) => {
    root.classList.toggle("digeser", hour !== null);
    [...root.children].forEach((bar, i) => bar.classList.toggle("disentuh", i === hour));
  };
  let first = null;
  root.onpointerdown = (event) => {
    if (event.pointerType === "mouse") return;
    first = hourAt(event);
    mark(first);
  };
  root.onpointermove = (event) => { if (first !== null) mark(hourAt(event)); };
  root.onpointerup = (event) => {
    if (first !== null && hourAt(event) !== first) choose(hourAt(event));
    first = null;
    mark(null);
  };
  root.onpointercancel = () => {
    first = null;
    mark(null);
  };
}

function drawFactors(root, { nilai }) {
  const low = Math.min(0, ...nilai.map(([, value]) => value));
  const high = Math.max(0, ...nilai.map(([, value]) => value));
  const span = high - low || 1;
  if (root.children.length !== nilai.length) {
    root.replaceChildren(...nilai.map(([name], i) => {
      const row = node("div");
      const track = node("div", "lintasan");
      track.append(node("i"), node("output"));
      track.style.setProperty("--tunda", `${i * 60}ms`);
      row.append(node("span", "", name), track);
      return row;
    }));
    root.getBoundingClientRect();
  }
  root.classList.toggle("dua-arah", low < 0);
  [...root.children].forEach((row, i) => {
    const [, value, text] = nilai[i];
    row.classList.toggle("turun", value < 0);
    row.style.setProperty("--nol", `${(-100 * low) / span}%`);
    row.style.setProperty("--panjang", Math.abs(value) / span);
    row.style.setProperty("--ujung", `${(100 * (Math.max(value, 0) - low)) / span}%`);
    row.querySelector("output").textContent = text;
  });
}

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".grafik");
  root.dataset.jenis = data.jenis;
  root.setAttribute("aria-label", data.keterangan);
  root.classList.toggle("satu-warna", Boolean(data.satuWarna));
  (data.jenis === "jam" ? drawHours : drawFactors)(root, data, component);
  // Batangnya baru tumbuh saat grafiknya terlihat.
  if (root.dataset.siap) return;
  root.dataset.siap = "ya";
  if (calm.matches) root.classList.add("tumbuh");
  else onFirstView(root, () => root.classList.add("tumbuh"));
}
