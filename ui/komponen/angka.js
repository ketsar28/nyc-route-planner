/* Angka bergulir seperti papan jadwal. Isi lengkapnya dibaca pembaca layar lewat aria-label. */

function spin(holder, text) {
  if (holder.dataset.teks === text) return;
  holder.dataset.teks = text;
  holder.setAttribute("aria-label", text);
  const chars = [...text];
  // Kotak yang jenisnya sama dipakai lagi dari kanan, supaya angkanya bergulir dari nilai lama.
  const kinds = chars.map((char) => (/\d/.test(char) ? "digit" : "huruf"));
  const old = [...holder.children];
  if (old.map((node) => node.className).join() !== kinds.join()) {
    holder.replaceChildren(...chars.map((char, i) => {
      const cell = document.createElement("span");
      cell.className = kinds[i];
      cell.setAttribute("aria-hidden", "true");
      if (kinds[i] === "digit") {
        const roll = document.createElement("span");
        roll.append(...Array.from({ length: 10 }, (_, digit) => Object.assign(document.createElement("i"), { textContent: digit })));
        cell.append(roll);
      }
      return cell;
    }));
    holder.getBoundingClientRect(); // supaya gulungan pertama berangkat dari nol
  }
  chars.forEach((char, i) => {
    const cell = holder.children[i];
    if (kinds[i] === "digit") {
      cell.firstChild.style.transitionDelay = `${i * 45}ms`;
      cell.firstChild.style.transform = `translateY(-${char}0%)`;
    } else cell.textContent = char;
  });
}

let jumped = 0;

export default function ({ data, parentElement }) {
  const root = parentElement.querySelector(".angka");
  root.dataset.gaya = data.gaya;
  // Ukuran huruf mengikuti angka terpanjang, supaya tidak ada yang terpotong di layar sempit.
  root.style.setProperty("--terpanjang", Math.max(...data.isi.map((item) => item.nilai.length)));
  while (root.children.length > data.isi.length) root.lastChild.remove();
  data.isi.forEach((item, i) => {
    let box = root.children[i];
    if (!box) {
      box = document.createElement("div");
      box.style.animationDelay = `${i * 80}ms`;
      box.innerHTML = '<span class="label"></span><strong role="text"></strong><small></small>';
      root.append(box);
    }
    box.querySelector(".label").textContent = item.label ?? "";
    box.querySelector("small").textContent = item.catatan ?? "";
    box.classList.toggle("baik", Boolean(item.baik));
    box.style.setProperty("--panjang", item.nilai.length);
    box.querySelector("strong").setAttribute("aria-label", item.nilai);
  });
  // Di HP hasilnya berada di bawah layar, jadi angkanya baru bergulir saat sudah terlihat.
  root.gulir = () => data.isi.forEach((item, i) => spin(root.children[i].querySelector("strong"), item.nilai));
  if (root.dataset.terlihat) root.gulir();
  else if (!root.dataset.siap) {
    root.dataset.siap = "ya";
    onFirstView(root, () => {
      root.dataset.terlihat = "ya";
      root.gulir();
    });
  }
  // Di HP hasilnya ada di bawah pengaturan, jadi layar dibawa ke sana setelah tombolnya ditekan.
  if (data.lompat && data.lompat !== jumped && root.getBoundingClientRect().top > innerHeight * 0.35) {
    const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
    root.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" });
  }
  if (data.lompat) jumped = data.lompat;
}
