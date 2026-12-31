const MAX_BYTES = 200_000;
const cleanups = new WeakMap();

function isTyping(event) {
  const target = event.composedPath()[0];
  return target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName);
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const box = parentElement.querySelector(".kotak");
  const input = box.querySelector("input");
  const error = box.querySelector(".galat");
  box.querySelector("b").textContent = data.title;

  const fail = (message) => {
    error.textContent = message;
    error.hidden = false;
  };
  const send = (name, content) => {
    error.hidden = true;
    // Nomor unik membuat isi yang sama tetap dianggap unggahan baru.
    setTriggerValue("loaded", { name, ...content, id: Date.now() });
  };
  const readFile = async (file) => {
    if (!file) return;
    if (!/\.(csv|tsv|txt|xlsx)$/i.test(file.name)) return fail("Pakai berkas Excel (.xlsx) atau CSV.");
    if (file.size > MAX_BYTES) return fail("Berkas terlalu besar. Batasnya 200 KB.");
    if (!/\.xlsx$/i.test(file.name)) return send(file.name, { text: await file.text() });
    const bytes = new Uint8Array(await file.arrayBuffer());
    send(file.name, { workbook: btoa(Array.from(bytes, (byte) => String.fromCharCode(byte)).join("")) });
  };

  input.onchange = () => {
    readFile(input.files[0]);
    input.value = "";
  };
  box.onkeydown = (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    input.click();
  };

  // Seret dan tempel berlaku untuk seluruh halaman, bukan hanya di kotak.
  cleanups.get(parentElement)?.();
  const controller = new AbortController();
  const options = { signal: controller.signal };
  const hasFile = (event) => event.dataTransfer?.types.includes("Files");
  document.addEventListener("dragover", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
    box.classList.add("seret");
  }, options);
  document.addEventListener("dragleave", (event) => {
    if (!event.relatedTarget) box.classList.remove("seret");
  }, options);
  document.addEventListener("drop", (event) => {
    if (!hasFile(event)) return;
    event.preventDefault();
    box.classList.remove("seret");
    readFile(event.dataTransfer.files[0]);
  }, options);
  document.addEventListener("paste", (event) => {
    if (isTyping(event)) return;
    const [file] = event.clipboardData.files;
    const text = event.clipboardData.getData("text/plain");
    if (text.trim()) {
      if (text.length > MAX_BYTES) fail("Teks terlalu panjang. Batasnya 200 KB.");
      else send("Tempelan", { text });
    } else if (file) readFile(file);
  }, options);

  const cleanup = () => controller.abort();
  cleanups.set(parentElement, cleanup);
  return cleanup;
}
