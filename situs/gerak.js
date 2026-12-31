// Menggerakkan kendaraan di rute contoh menurut waktu sebenarnya. Tanpa skrip ini rutenya tetap tampil.
const plans = JSON.parse(document.getElementById("waktu").textContent);
const groups = Object.fromEntries([...document.querySelectorAll("svg g[data-rencana]")].map((g) => [g.dataset.rencana, g]));
const buttons = [...document.querySelectorAll("button[data-rencana]")];
const [toggle, output] = [document.querySelector(".putar"), document.querySelector("output")];
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const SPEED = 420; // detik di jalan untuk setiap detik animasi
const LONGEST = Math.max(...Object.values(plans).map((plan) => plan.selesai));
let [current, clock, last, playing, visible, frame] = ["perencana", 0, 0, !calm.matches, true, 0];

function place(group, plan) {
  group.querySelectorAll(".rute").forEach((path, index) => {
    const { waktu, bagian } = plan.rute[index];
    const next = waktu.findIndex((time) => time > clock);
    const i = next < 0 ? waktu.length - 1 : next;
    const part = next < 1 ? 1 : (clock - waktu[i - 1]) / (waktu[i] - waktu[i - 1] || 1);
    const share = next < 1 ? bagian[i] : bagian[i - 1] + (bagian[i] - bagian[i - 1]) * part;
    const point = path.getPointAtLength(path.getTotalLength() * share);
    const car = group.querySelectorAll(".mobil")[index];
    car.setAttribute("cx", point.x);
    car.setAttribute("cy", point.y);
  });
  group.querySelectorAll(".titik").forEach((dot) => dot.classList.toggle("selesai", clock >= Number(dot.dataset.tiba)));
}
function draw(now) {
  if (last) clock += ((now - last) / 1000) * SPEED;
  last = now;
  if (clock > LONGEST + SPEED * 2) clock = 0;
  place(groups[current], plans[current]);
  frame = playing && visible ? requestAnimationFrame(draw) : 0;
}
function wake() {
  last = 0;
  if (playing && visible && !frame) frame = requestAnimationFrame(draw);
}
buttons.forEach((button) => {
  button.onclick = () => {
    current = button.dataset.rencana;
    buttons.forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
    Object.entries(groups).forEach(([name, group]) => group.toggleAttribute("hidden", name !== current));
    output.textContent = plans[current].teks;
    clock = 0;
    place(groups[current], plans[current]);
  };
});
toggle.hidden = false;
const label = () => { toggle.textContent = playing ? toggle.dataset.jeda : toggle.dataset.putar; };
toggle.onclick = () => { playing = !playing; label(); wake(); };
label();
new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; wake(); }).observe(document.querySelector("figure svg"));
