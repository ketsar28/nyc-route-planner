const STYLES = {
  light: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
  dark: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
};
// Dipakai bila peta dasar tidak terjangkau, supaya rute dan titiknya tetap tampil.
const PLAIN = { light: "#eceae4", dark: "#1b1e24" };
const CITY = [[-74.35, 40.42], [-73.6, 41.0]];
const ROAD_SERVICE = "https://router.project-osrm.org/route/v1/driving/";
const PLAY_SECONDS = 30;
const LIGHT_SLOT = 3; // kuning butuh angka gelap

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

const line = (coordinates, properties = {}) => ({
  type: "Feature",
  properties,
  geometry: { type: "LineString", coordinates },
});

function fit(state, points) {
  const bounds = new state.library.LngLatBounds();
  points.forEach((point) => bounds.extend(point));
  state.map.fitBounds(bounds, { padding: 56, maxZoom: 14.5, duration: 0 });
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

  setSource(map, "trip", [line([ends.start, ends.end])]);
  if (!map.getLayer("trip")) {
    map.addLayer({
      id: "trip",
      type: "line",
      source: "trip",
      layout: { "line-cap": "round" },
      paint: { "line-width": 3, "line-dasharray": [0.5, 2] },
    });
  }
  map.setPaintProperty("trip", "line-color", state.theme === "dark" ? "#f7c325" : "#14161a");
  map.getCanvas().style.cursor = "crosshair";

  // Tampilan hanya digeser bila salah satu titik berada di luar layar.
  const view = map.getBounds();
  if (!state.fitted || !view.contains(ends.start) || !view.contains(ends.end)) {
    fit(state, [ends.start, ends.end]);
    state.fitted = true;
  }
}

/* ---------- Mode rute: seluruh armada ---------- */

function drawRoutes(state) {
  const { data, map, library } = state;
  const colors = data.colors[state.theme];
  const colorOf = (route) => colors[route.vehicle % colors.length];
  const dark = (route) => (route.vehicle % colors.length === LIGHT_SLOT ? " gelap" : "");
  const pathOf = (route) => [data.depot.at, ...route.visits.map((visit) => visit.at), data.depot.at];

  state.tracks = data.routes.map((route) => straightTrack(pathOf(route)));
  state.paint = () => setSource(map, "routes", data.routes.map((route, i) =>
    line(state.tracks[i].coords, { color: colorOf(route) })));
  state.paint();
  if (!map.getLayer("routes")) {
    const layout = { "line-cap": "round", "line-join": "round" };
    map.addLayer({ id: "routes-edge", type: "line", source: "routes", layout, paint: { "line-width": 6 } });
    map.addLayer({
      id: "routes",
      type: "line",
      source: "routes",
      layout,
      paint: { "line-width": 3.2, "line-color": ["get", "color"] },
    });
  }
  map.setPaintProperty("routes-edge", "line-color", state.theme === "dark" ? "#101216" : "#ffffff");

  state.stops = [];
  data.routes.forEach((route) => route.visits.forEach((visit, i) => {
    const node = element("button", `titik${dark(route)}`, i + 1);
    node.style.setProperty("--warna", colorOf(route));
    node.setAttribute("aria-label", `${visit.name}, kendaraan ${route.vehicle + 1}, tiba ${visit.clock}`);
    addMarker(state, node, lngLat(visit.at), popup(library, visit.name, `Kendaraan ${route.vehicle + 1}, tiba ${visit.clock}`));
    state.stops.push({ node, arrival: visit.arrival });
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

  fit(state, [...data.routes.flatMap(pathOf), ...data.skipped.map((stop) => stop.at), data.depot.at].map(lngLat));
  setTime(state, 0);
  if (data.followRoads) followRoads(state, pathOf);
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
    setTime(state, state.time + ((now - last) / 1000) * (state.data.finish / PLAY_SECONDS));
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
  state.button.onclick = () => setPlaying(state, !state.playing);
  state.slider.oninput = () => {
    setPlaying(state, false);
    setTime(state, Number(state.slider.value));
  };
  bar.replaceChildren(state.button, state.slider, state.clock);
}

/* ---------- Siklus hidup komponen ---------- */

function draw(state) {
  clearScene(state);
  state.onMapClick = undefined;
  state.bar.hidden = state.data.mode !== "routes" || !state.data.finish;
  if (state.data.mode === "trip") return drawTrip(state);
  state.slider.max = state.data.finish;
  state.button.textContent = "Putar";
  drawRoutes(state);
}

async function createState(root, component) {
  const canvas = root.querySelector(".kanvas");
  const state = { markers: [], component, bar: root.querySelector(".kendali"), time: 0 };
  instances.set(component.parentElement, state);
  buildControls(state, state.bar);
  try {
    state.library = await loadLibrary();
    state.theme = currentTheme(root);
    state.map = new state.library.Map({
      container: canvas,
      style: STYLES[state.theme],
      center: [-73.97, 40.75],
      zoom: 11,
      maxBounds: CITY,
      dragRotate: false,
      pitchWithRotate: false,
      cooperativeGestures: true,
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
