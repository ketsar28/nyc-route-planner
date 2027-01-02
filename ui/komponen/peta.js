const STYLES = {
  light: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
  dark: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
};
// Dipakai bila peta dasar tidak terjangkau, supaya rute dan titiknya tetap tampil.
const PLAIN = { light: "#eceae4", dark: "#1b1e24" };
const CITY = [[-74.35, 40.42], [-73.6, 41.0]];
const ROAD_SERVICE = "https://router.project-osrm.org/route/v1/driving/";
const PLAY_SECONDS = 30;
const FOLLOW_SECONDS = 260; // lebih pelan saat kamera berada di tingkat jalan
const REVEAL_MS = 1500;
const STREET = { zoom: 16.3, pitch: 55 };
const LIGHT_SLOT = 3; // kuning butuh angka gelap

const TAXI = `<svg viewBox="0 0 120 56" width="46" aria-hidden="true"><path fill="#000" d="M18 2h12v52H18zM84 2h12v52H84z"/><path fill="#f7c325" stroke="#14161a" stroke-width="2" d="M14 7h82c14 0 21 9 21 21s-7 21-21 21H14C6 49 3 42 3 28S6 7 14 7z"/><path fill="#22262e" d="M74 12c9 0 13 6 13 16s-4 16-13 16l-6-5V17zM25 14l9 4v20l-9 4c-4-2-5-7-5-14s1-12 5-14z"/><path fill="#fff" d="M44 20h12v16H44z"/></svg>`;

const instances = new WeakMap();
const roadCache = new Map();

/* ---------- Memuat pustaka peta ---------- */

function loadLibrary() {
  if (window.maplibregl) return Promise.resolve(window.maplibregl);
  // Dipasang lewat blob, karena berkas .js di folder static bisa dikirim sebagai teks biasa.
  window.__petaPustaka ??= fetch(new URL("app/static/maplibre-gl.js", document.baseURI))
    .then((response) => {
      if (!response.ok) throw new Error("Pustaka peta tidak ditemukan");
      return response.text();
    })
    .then((code) => new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
      script.onload = () => resolve(window.maplibregl);
      script.onerror = () => reject(new Error("Pustaka peta gagal dijalankan"));
      document.head.append(script);
    }))
    .catch((error) => {
      window.__petaPustaka = undefined;
      throw error;
    });
  return window.__petaPustaka;
}

function currentTheme(element) {
  const probe = document.createElement("span");
  probe.style.color = "var(--st-background-color)";
  element.append(probe);
  const [r, g, b] = getComputedStyle(probe).color.match(/[\d.]+/g).map(Number);
  probe.remove();
  return 0.299 * r + 0.587 * g + 0.114 * b < 128 ? "dark" : "light";
}

const lngLat = ([lat, lon]) => [lon, lat];
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- Jalur dan posisi kendaraan ---------- */

function meters([lon1, lat1], [lon2, lat2]) {
  const x = (lon2 - lon1) * Math.cos(((lat1 + lat2) / 2) * (Math.PI / 180));
  return Math.hypot(x, lat2 - lat1) * 111200;
}

// Jalur menyimpan jarak tempuh di tiap belokan dan di akhir tiap ruas antar titik.
function buildTrack(coords, legLengths) {
  const travelled = [0];
  for (let i = 1; i < coords.length; i++) travelled.push(travelled[i - 1] + meters(coords[i - 1], coords[i]));
  const total = travelled[travelled.length - 1];
  const sum = legLengths.reduce((a, b) => a + b, 0) || 1;
  let done = 0;
  const legEnds = legLengths.map((length) => ((done += length) / sum) * total);
  return { coords, travelled, legEnds };
}

function straightTrack(stops) {
  const coords = stops.map(lngLat);
  return buildTrack(coords, coords.slice(1).map((point, i) => meters(coords[i], point)));
}

function pointAt(track, distance) {
  const { coords, travelled } = track;
  let low = 0;
  let high = travelled.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (travelled[middle] < distance) low = middle + 1;
    else high = middle;
  }
  if (low === 0) return coords[0];
  const gap = travelled[low] - travelled[low - 1] || 1;
  const part = Math.min(1, Math.max(0, (distance - travelled[low - 1]) / gap));
  const [a, b] = [coords[low - 1], coords[low]];
  return [a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part];
}

function vehiclePosition(route, track, time) {
  let leave = 0;
  for (let leg = 0; leg <= route.visits.length; leg++) {
    const visit = route.visits[leg];
    const arrive = visit ? visit.arrival : route.duration;
    const from = leg === 0 ? 0 : track.legEnds[leg - 1];
    if (time <= arrive) {
      const part = arrive > leave ? Math.max(0, time - leave) / (arrive - leave) : 1;
      return pointAt(track, from + (track.legEnds[leg] - from) * part);
    }
    if (visit && time <= visit.departure) return pointAt(track, track.legEnds[leg]);
    leave = visit ? visit.departure : arrive;
  }
  return track.coords[track.coords.length - 1];
}

async function roadTrack(stops, signal) {
  const path = stops.map(([lat, lon]) => `${lon.toFixed(5)},${lat.toFixed(5)}`).join(";");
  if (!roadCache.has(path)) {
    const response = await fetch(`${ROAD_SERVICE}${path}?overview=full&geometries=geojson`, { signal });
    if (!response.ok) throw new Error(`Layanan jalan menjawab ${response.status}`);
    const { routes } = await response.json();
    roadCache.set(path, buildTrack(routes[0].geometry.coordinates, routes[0].legs.map((leg) => leg.distance)));
  }
  return roadCache.get(path);
}

/* ---------- Penanda ---------- */

function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  if (tag === "button") node.type = "button";
  return node;
}

function popup(library, title, detail) {
  const body = document.createElement("div");
  body.append(element("b", "", title), document.createTextNode(detail));
  return new library.Popup({ offset: 16, closeButton: false, maxWidth: "260px" }).setDOMContent(body);
}

function addMarker(state, node, at, popupContent) {
  const marker = new state.library.Marker({ element: node }).setLngLat(at);
  if (popupContent) marker.setPopup(popupContent);
  marker.addTo(state.map);
  state.markers.push(marker);
  return marker;
}

function clearScene(state) {
  cancelAnimationFrame(state.frame);
  cancelAnimationFrame(state.intro);
  state.seen?.disconnect();
  if (state.following !== null) lighten(state, null);
  state.following = null;
  state.playing = false;
  state.abort?.abort();
  state.markers.forEach((marker) => marker.remove());
  state.markers = [];
}

function setSource(map, id, features) {
  const data = { type: "FeatureCollection", features };
  if (map.getSource(id)) map.getSource(id).setData(data);
  else map.addSource(id, { type: "geojson", data });
}

const thick = (far, near) => ["interpolate", ["linear"], ["zoom"], 12.5, far, 16, near];

const line = (coordinates, properties = {}) => ({
  type: "Feature",
  properties,
  geometry: { type: "LineString", coordinates },
});

/* Gedung 3D dari peta dasar. Baru terlihat saat peta diperbesar. */
function addBuildings(state) {
  const { map } = state;
  const flat = map.getStyle().layers.find((layer) => /^buildings?$/.test(layer["source-layer"] ?? "") && layer.type === "fill");
  if (!flat || map.getLayer("gedung")) return;
  const height = ["coalesce", ["get", "render_height"], ["get", "height"], 9];
  const [low, high] = state.theme === "dark" ? ["#1d222b", "#59657a"] : ["#e9e7e1", "#b9bfca"];
  map.addLayer({
    id: "gedung",
    type: "fill-extrusion",
    source: flat.source,
    "source-layer": flat["source-layer"],
    minzoom: 14,
    paint: {
      "fill-extrusion-height": height,
      "fill-extrusion-color": ["interpolate", ["linear"], height, 0, low, 260, high],
      "fill-extrusion-opacity": 0.82,
    },
  });
}

const whole = (state, duration) => {
  const { clientWidth, clientHeight } = state.map.getContainer();
  // Batas bawahnya menjaga label penanda tetap utuh di tepi layar kecil.
  const padding = Math.round(Math.max(44, Math.min(56, clientWidth * 0.09, clientHeight * 0.13)));
  return { padding, maxZoom: 14.5, pitch: 0, bearing: 0, duration };
};

function fit(state, points, duration = calm() ? 0 : 1400) {
  const bounds = new state.library.LngLatBounds();
  points.forEach((point) => bounds.extend(point));
  state.home = bounds;
  state.moved = false;
  if (duration !== null) state.map.fitBounds(bounds, whole(state, duration));
}

/* ---------- Mode perjalanan: pilih dua titik ---------- */

function drawTrip(state) {
  const { data, map, component } = state;
  const ends = { start: lngLat(data.start), end: lngLat(data.end) };
  const pick = (which, { lng, lat }) =>
    state.component.setTriggerValue("picked", { which, latitude: lat, longitude: lng });

  for (const [which, label, className] of [["start", "Jemput", "jemput"], ["end", "Tujuan", ""]]) {
    const node = element("div", `ujung ${className}`, label);
    const marker = new state.library.Marker({ element: node, draggable: true, anchor: "bottom", offset: [0, -8] })
      .setLngLat(ends[which])
      .addTo(map);
    marker.on("dragend", () => pick(which, marker.getLngLat()));
    state.markers.push(marker);
  }
  state.onMapClick = (event) => pick(state.data.active, event.lngLat);

  const arc = curve(ends.start, ends.end);
  driveTaxi(state, arc);
  if (!map.getLayer("trip")) {
    map.addLayer({
      id: "trip",
      type: "line",
      source: "trip",
      layout: { "line-cap": "round", "line-join": "round" },
      paint: { "line-width": 4 },
    });
  }
  map.setPaintProperty("trip", "line-color", state.theme === "dark" ? "#f7c325" : "#14161a");
  map.getCanvas().style.cursor = "crosshair";

  // Tampilan hanya digeser bila salah satu titik berada di luar layar.
  const view = map.getBounds();
  if (!state.fitted || !view.contains(ends.start) || !view.contains(ends.end)) {
    fit(state, [ends.start, ends.end, arc[arc.length >> 1]]);
    state.fitted = true;
  }
}

// Sengaja melengkung: ini gambaran asal dan tujuan, bukan jalan yang dilalui.
function curve(from, to) {
  const squeeze = Math.cos((from[1] * Math.PI) / 180);
  const [dx, dy] = [(to[0] - from[0]) * squeeze, to[1] - from[1]];
  const peak = [(from[0] + to[0]) / 2 - (dy * 0.24) / squeeze, (from[1] + to[1]) / 2 + dx * 0.24];
  return Array.from({ length: 65 }, (_, i) => {
    const t = i / 64;
    return [0, 1].map((k) => (1 - t) ** 2 * from[k] + 2 * t * (1 - t) * peak[k] + t * t * to[k]);
  });
}

function heading([lon1, lat1], [lon2, lat2]) {
  return (Math.atan2((lon2 - lon1) * Math.cos((lat1 * Math.PI) / 180), lat2 - lat1) * 180) / Math.PI;
}

/* Taksi berjalan dari titik jemput ke tujuan, garisnya ikut terbentuk di belakangnya. */
function driveTaxi(state, arc) {
  const { map } = state;
  setSource(map, "trip", [line(calm() ? arc : arc.slice(0, 2))]);
  if (calm()) return;
  const node = element("div", "taksi");
  node.innerHTML = TAXI;
  const taxi = new state.library.Marker({ element: node, rotationAlignment: "map", pitchAlignment: "map" }).setLngLat(arc[0]).addTo(map);
  state.markers.push(taxi);
  const begin = performance.now() + 500;
  const tick = (now) => {
    const lap = Math.max(0, now - begin) / 5200;
    const part = Math.min(1, (lap % 1) * 1.25);
    const eased = part * part * (3 - 2 * part);
    const at = eased * 64;
    const i = Math.min(63, Math.floor(at));
    const spot = [0, 1].map((k) => arc[i][k] + (arc[i + 1][k] - arc[i][k]) * (at - i));
    taxi.setLngLat(spot).setRotation(heading(arc[i], arc[i + 1]) - 90);
    if (lap < 1) setSource(map, "trip", [line([...arc.slice(0, i + 1), spot])]);
    else if (!state.arcDone) {
      state.arcDone = true;
      setSource(map, "trip", [line(arc)]);
    }
    state.intro = requestAnimationFrame(tick);
  };
  state.arcDone = false;
  state.intro = requestAnimationFrame(tick);
}

/* ---------- Mode rute: seluruh armada ---------- */

function drawRoutes(state) {
  const { data, map, library } = state;
  const colors = data.colors[state.theme];
  const colorOf = (route) => colors[route.vehicle % colors.length];
  const dark = (route) => (route.vehicle % colors.length === LIGHT_SLOT ? " gelap" : "");
  const pathOf = (route) => [data.depot.at, ...route.visits.map((visit) => visit.at), data.depot.at];

  state.tracks = data.routes.map((route) => straightTrack(pathOf(route)));
  state.shown = calm() ? 1 : 0;
  state.paint = () => setSource(map, "routes", data.routes.map((route, i) =>
    line(firstPart(state.tracks[i], state.shown), { color: colorOf(route) })));
  state.paint();
  if (!map.getLayer("routes")) {
    const layout = { "line-cap": "round", "line-join": "round" };
    map.addLayer({ id: "routes-edge", type: "line", source: "routes", layout, paint: { "line-width": thick(6, 15) } });
    map.addLayer({
      id: "routes",
      type: "line",
      source: "routes",
      layout,
      paint: { "line-width": thick(3.2, 9), "line-color": ["get", "color"] },
    });
  }
  map.setPaintProperty("routes-edge", "line-color", state.theme === "dark" ? "#101216" : "#ffffff");

  state.stops = [];
  data.routes.forEach((route, index) => route.visits.forEach((visit, i) => {
    const node = element("button", `titik${dark(route)}`, i + 1);
    node.style.setProperty("--warna", colorOf(route));
    node.style.animationDelay = `${Math.round((visit.arrival / data.finish) * REVEAL_MS)}ms`;
    node.setAttribute("aria-label", `${visit.name}, kendaraan ${route.vehicle + 1}, tiba ${visit.clock}`);
    const marker = addMarker(state, node, lngLat(visit.at), popup(library, visit.name, `Kendaraan ${route.vehicle + 1}, tiba ${visit.clock}`));
    state.stops.push({ node, marker, route: index, arrival: visit.arrival });
  }));
  data.skipped.forEach((stop) => {
    const node = element("button", "titik dilewati", "!");
    node.setAttribute("aria-label", `${stop.name}, tidak terlayani`);
    addMarker(state, node, lngLat(stop.at), popup(library, stop.name, "Tidak terlayani"));
  });
  const depot = element("button", "depot", "Depot");
  addMarker(state, depot, lngLat(data.depot.at), popup(library, "Depot", data.depot.name));

  state.vehicles = data.routes.map((route) => {
    const node = element("div", `kendaraan${dark(route)}`, route.vehicle + 1);
    node.style.setProperty("--warna", colorOf(route));
    node.style.display = "none";
    return addMarker(state, node, lngLat(data.depot.at));
  });

  fit(state, [...data.routes.flatMap(pathOf), ...data.skipped.map((stop) => stop.at), data.depot.at].map(lngLat), calm() ? 0 : null);
  buildTimeline(state, colorOf);
  setTime(state, 0);
  if (data.followRoads) followRoads(state, pathOf);
  if (!calm()) whenSeen(state, () => {
    if (state.following === null) state.map.fitBounds(state.home, whole(state, 1400));
    revealRoutes(state);
  });
}

// Di HP petanya berada di bawah pengaturan. Rute baru menggambar dirinya saat petanya terlihat,
// supaya pengguna HP melihat gerakan yang sama dengan pengguna laptop.
function whenSeen(state, run) {
  const root = state.bar.parentElement;
  root.classList.add("menunggu");
  state.seen = new IntersectionObserver((entries) => {
    if (!entries.some((entry) => entry.isIntersecting)) return;
    state.seen.disconnect();
    root.classList.remove("menunggu");
    run();
  }, { threshold: 0.35 });
  state.seen.observe(state.map.getContainer());
}

function firstPart(track, part) {
  if (part >= 1) return track.coords;
  const reach = track.travelled[track.travelled.length - 1] * part;
  return [...track.coords.filter((_, i) => track.travelled[i] < reach), pointAt(track, reach)];
}

// Rute menggambar dirinya sendiri, lalu perjalanannya langsung diputar.
function revealRoutes(state) {
  const begin = performance.now() + 300;
  const tick = (now) => {
    const part = Math.min(1, Math.max(0, (now - begin) / REVEAL_MS));
    state.shown = 1 - (1 - part) ** 2;
    state.paint();
    if (part < 1) state.intro = requestAnimationFrame(tick);
    else if (state.time === 0 && !state.touched) setPlaying(state, true);
  };
  state.intro = requestAnimationFrame(tick);
}

/* ---------- Linimasa ---------- */

function buildTimeline(state, colorOf) {
  const { data } = state;
  const percent = (seconds) => `${(100 * seconds) / data.finish}%`;
  state.names = data.routes.map((route, i) => {
    const name = element("button", "", `Kendaraan ${route.vehicle + 1}`);
    name.style.setProperty("--warna", colorOf(route));
    name.setAttribute("aria-pressed", "false");
    name.title = "Ikuti kendaraan ini di peta";
    name.onclick = () => follow(state, state.following === i ? null : i);
    return name;
  });
  const rows = data.routes.map((route) => {
    const row = element("div", "baris");
    row.style.setProperty("--warna", colorOf(route));
    let leave = 0;
    for (const { arrival, departure } of [...route.visits, { arrival: route.duration, departure: route.duration }]) {
      const drive = element("i", "");
      Object.assign(drive.style, { left: percent(leave), width: percent(arrival - leave) });
      row.append(drive);
      leave = departure;
    }
    return row;
  });
  const hours = element("div", "jam");
  const gap = data.finish > 6 * 3600 ? 2 : 1;
  for (let hour = 0; hour * 3600 <= data.finish; hour += gap) {
    const mark = element("span", "", `${String((data.startMinutes / 60 + hour) % 24).padStart(2, "0")}.00`);
    mark.style.left = percent(hour * 3600);
    hours.append(mark);
  }
  state.head = element("b", "jarum");
  state.line.querySelector(".nama").replaceChildren(...state.names);
  state.line.querySelector(".jalur").replaceChildren(...rows, state.head, state.slider);
  state.line.querySelector(".jalur").after(hours);
  state.line.querySelectorAll(".jam").forEach((node) => node !== hours && node.remove());
}

/* ---------- Mengikuti satu kendaraan ---------- */

// Saat kamera berputar, menata ulang nama jalan dan puluhan penanda adalah bagian terberat.
// Keduanya disembunyikan selama mengikuti kendaraan, kecuali titik milik kendaraan itu.
function lighten(state, index) {
  const { map } = state;
  const labels = state.labels ?? (map.getStyle()?.layers ?? [])
    .filter((layer) => layer.type === "symbol" && layer.layout?.visibility !== "none").map((layer) => layer.id);
  labels.filter((id) => map.getLayer(id)).forEach((id) => map.setLayoutProperty(id, "visibility", index === null ? "visible" : "none"));
  state.labels = index === null ? null : labels;
  state.stops.forEach((stop) => {
    const wanted = index === null || stop.route === index;
    if (wanted === !stop.away) return;
    stop.away = !wanted;
    stop.node.style.animationDelay = "0ms";
    if (wanted) stop.marker.addTo(map);
    else stop.marker.remove();
  });
  state.slow = 0;
  state.sharp = Math.min(devicePixelRatio, 2);
  map.setPixelRatio(state.sharp);
}

// Perangkat yang lambat mendapat gambar yang sedikit kurang tajam supaya tetap halus.
function easeLoad(state, gap) {
  state.slow = gap > 40 ? state.slow + 1 : Math.max(0, state.slow - 1);
  if (state.slow < 20 || state.sharp <= 0.7) return;
  state.sharp *= 0.75;
  state.slow = 0;
  state.map.setPixelRatio(state.sharp);
}

function follow(state, index) {
  state.touched = true;
  state.following = index;
  state.names.forEach((name, i) => name.setAttribute("aria-pressed", i === index));
  lighten(state, index);
  if (index === null) {
    state.map.fitBounds(state.home, whole(state, calm() ? 0 : 1600));
    return;
  }
  const { lng, lat } = state.map.getCenter();
  state.view = { lng, lat, zoom: state.map.getZoom(), pitch: state.map.getPitch(), bearing: state.map.getBearing() };
  if (state.time >= state.data.finish) setTime(state, 0);
  setPlaying(state, true);
  // Nama kendaraan ada di bawah peta. Di HP petanya bisa sudah tergulir ke atas.
  if (state.map.getContainer().getBoundingClientRect().top < 48) {
    state.bar.parentElement.scrollIntoView({ behavior: calm() ? "auto" : "smooth", block: "start" });
  }
}

function moveCamera(state, elapsed) {
  const { data, view, following } = state;
  const [route, track] = [data.routes[following], state.tracks[following]];
  const here = vehiclePosition(route, track, state.time);
  const ahead = vehiclePosition(route, track, state.time + 45);
  const part = calm() ? 1 : 1 - Math.exp(-elapsed / 420);
  if (meters(here, ahead) > 25) state.heading = heading(here, ahead);
  const turn = (((state.heading ?? 0) - view.bearing + 540) % 360) - 180;
  view.lng += (here[0] - view.lng) * Math.min(1, part * 2.2);
  view.lat += (here[1] - view.lat) * Math.min(1, part * 2.2);
  view.zoom += (STREET.zoom - view.zoom) * part;
  view.pitch += (STREET.pitch - view.pitch) * part;
  view.bearing += turn * part * 0.55;
  state.map.jumpTo({ center: [view.lng, view.lat], zoom: view.zoom, pitch: view.pitch, bearing: view.bearing });
}

// Garis lurus tampil lebih dulu, lalu diganti jalur jalan satu per satu. Layanannya
// gratis dan terbatas, jadi dipanggil bergantian. Bila gagal, garis lurus tetap dipakai.
async function followRoads(state, pathOf) {
  state.abort = new AbortController();
  const { signal } = state.abort;
  for (const [i, route] of state.data.routes.entries()) {
    try {
      const track = await roadTrack(pathOf(route), signal);
      if (signal.aborted) return;
      state.tracks[i] = track;
      state.paint();
      setTime(state, state.time);
    } catch (error) {
      if (!signal.aborted) console.warn("Jalur jalan tidak tersedia:", error.message);
      return;
    }
  }
}

/* ---------- Pemutar perjalanan ---------- */

function setTime(state, time) {
  const { data } = state;
  state.time = Math.min(Math.max(time, 0), data.finish);
  const started = state.time > 0;
  state.vehicles.forEach((marker, i) => {
    marker.getElement().style.display = started ? "" : "none";
    if (started) marker.setLngLat(vehiclePosition(data.routes[i], state.tracks[i], state.time));
  });
  state.stops.forEach(({ node, arrival }) => node.classList.toggle("belum", started && arrival > state.time));

  const minutes = (data.startMinutes + Math.round(state.time / 60)) % 1440;
  const text = `${String(Math.floor(minutes / 60)).padStart(2, "0")}.${String(minutes % 60).padStart(2, "0")}`;
  state.slider.value = state.time;
  state.head.style.left = `${(100 * state.time) / data.finish}%`;
  state.slider.setAttribute("aria-valuetext", `Pukul ${text}`);
  state.clock.textContent = text;
}

function setPlaying(state, playing) {
  state.playing = playing;
  state.button.textContent = playing ? "Jeda" : "Putar";
  cancelAnimationFrame(state.frame);
  if (!playing) return;
  if (state.time >= state.data.finish) setTime(state, 0);
  let last = performance.now();
  const tick = (now) => {
    const elapsed = Math.min(now - last, 100);
    if (state.following !== null) easeLoad(state, now - last);
    const seconds = state.following === null ? PLAY_SECONDS : FOLLOW_SECONDS;
    setTime(state, state.time + (elapsed / 1000) * (state.data.finish / seconds));
    if (state.following !== null) moveCamera(state, elapsed);
    last = now;
    if (state.time >= state.data.finish) setPlaying(state, false);
    else state.frame = requestAnimationFrame(tick);
  };
  state.frame = requestAnimationFrame(tick);
}

function buildControls(state, bar) {
  state.button = element("button", "", "Putar");
  state.slider = element("input", "");
  Object.assign(state.slider, { type: "range", min: 0, step: 1, value: 0 });
  state.slider.setAttribute("aria-label", "Waktu perjalanan armada");
  state.clock = element("output", "");
  state.button.onclick = () => {
    state.touched = true;
    setPlaying(state, !state.playing);
  };
  state.slider.oninput = () => {
    state.touched = true;
    setPlaying(state, false);
    setTime(state, Number(state.slider.value));
  };
  const verb = matchMedia("(hover: none)").matches ? "Ketuk" : "Klik";
  bar.replaceChildren(state.button, element("p", "", `${verb} nama kendaraan untuk mengikutinya di antara gedung.`), state.clock);
}

/* ---------- Siklus hidup komponen ---------- */

function draw(state) {
  clearScene(state);
  state.onMapClick = undefined;
  state.bar.hidden = state.line.hidden = state.data.mode !== "routes" || !state.data.finish;
  state.touched = false;
  addBuildings(state);
  if (state.data.mode === "trip") return drawTrip(state);
  state.slider.max = state.data.finish;
  state.button.textContent = "Putar";
  drawRoutes(state);
}

async function createState(root, component) {
  const canvas = root.querySelector(".kanvas");
  const state = { markers: [], component, bar: root.querySelector(".kendali"), line: root.querySelector(".linimasa"), time: 0, following: null };
  instances.set(component.parentElement, state);
  buildControls(state, state.bar);
  try {
    state.library = await loadLibrary();
    // Halaman sudah berganti sebelum pustakanya siap, jadi tidak ada lagi tempat untuk petanya.
    if (instances.get(component.parentElement) !== state) return;
    state.theme = currentTheme(root);
    state.map = new state.library.Map({
      container: canvas,
      style: STYLES[state.theme],
      center: [-73.97, 40.75],
      zoom: calm() ? 11 : 10.2,
      pitch: calm() ? 0 : 50,
      bearing: calm() ? 0 : -24,
      maxPitch: 70,
      maxBounds: CITY,
      dragRotate: false,
      pitchWithRotate: false,
      cooperativeGestures: true,
      fadeDuration: 0,
      attributionControl: { compact: true },
      locale: {
        "CooperativeGesturesHandler.WindowsHelpText": "Tahan Ctrl sambil menggulir untuk memperbesar peta",
        "CooperativeGesturesHandler.MacHelpText": "Tahan ⌘ sambil menggulir untuk memperbesar peta",
        "CooperativeGesturesHandler.MobileHelpText": "Pakai dua jari untuk menggeser peta",
        "NavigationControl.ZoomIn": "Perbesar",
        "NavigationControl.ZoomOut": "Perkecil",
      },
    });
  } catch (error) {
    canvas.replaceChildren(element("div", "pesan", "Peta tidak bisa ditampilkan di peramban ini. Jadwal lengkap tetap tersedia di bawah."));
    console.error(error);
    return;
  }
  state.map.addControl(new state.library.NavigationControl({ showCompass: false }), "top-right");
  state.map.on("click", (event) => state.onMapClick?.(event));
  // Ukuran layar berubah atau HP diputar: paskan lagi, kecuali petanya sudah digeser sendiri.
  state.map.on("movestart", ({ originalEvent }) => { state.moved ||= Boolean(originalEvent); });
  state.map.on("resize", () => {
    if (state.home && !state.moved && (state.following ?? null) === null) state.map.fitBounds(state.home, whole(state, 0));
  });
  state.map.on("error", ({ error }) => {
    console.warn("Peta:", error?.message);
    if (state.ready || state.plain) return;
    state.plain = true;
    const paint = { "background-color": PLAIN[state.theme] };
    state.map.setStyle({ version: 8, sources: {}, layers: [{ id: "latar", type: "background", paint }] });
  });
  // Terpanggil saat pertama dimuat dan setiap kali tema berganti.
  state.map.on("style.load", () => {
    state.ready = true;
    state.plain = false;
    draw(state);
  });
}

export default function (component) {
  const { data, parentElement } = component;
  const root = parentElement.querySelector(".peta");
  const signature = JSON.stringify(data);
  const state = instances.get(parentElement);

  if (!state) {
    createState(root, component);
    Object.assign(instances.get(parentElement), { data, signature });
  } else {
    state.component = component;
    const changed = state.signature !== signature;
    Object.assign(state, { data, signature });
    const theme = currentTheme(root);
    if (state.map && theme !== state.theme) {
      state.theme = theme;
      state.ready = false;
      state.map.setStyle(STYLES[theme]);
    } else if (changed && state.ready) {
      draw(state);
    }
  }

  return () => {
    const current = instances.get(parentElement);
    if (!current) return;
    clearScene(current);
    current.map?.remove();
    instances.delete(parentElement);
  };
}
