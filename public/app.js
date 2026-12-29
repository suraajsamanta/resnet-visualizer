"use strict";
const el = (id) => document.getElementById(id),
  ctx = el("photo").getContext("2d", { willReadFrequently: true });
const colors = [
  [11, 8, 34],
  [89, 35, 138],
  [200, 62, 113],
  [252, 135, 69],
  [255, 245, 172],
];
let result,
  original,
  offset = 0,
  version = 0;
function paint(canvas, data) {
  const size = Math.sqrt(data.length),
    max = Math.max(...data);
  canvas.width = canvas.height = size;
  const c = canvas.getContext("2d"),
    img = c.createImageData(size, size);
  data.forEach((x, i) => {
    const t = (4 * x) / (max || 1),
      j = Math.min(3, Math.floor(t));
    for (let k = 0; k < 3; k++)
      img.data[i * 4 + k] =
        colors[j][k] + (t - j) * (colors[j + 1][k] - colors[j][k]);
    img.data[i * 4 + 3] = 255;
  });
  c.putImageData(img, 0, 0);
  return max;
}
function showPhoto() {
  if (!original) return;
  ctx.putImageData(original, 0, 0);
  if (result && el("heat").checked) {
    const mask = document.createElement("canvas");
    paint(mask, result.cam.data);
    ctx.globalAlpha = 0.55;
    ctx.drawImage(mask, 0, 0, 224, 224);
    ctx.globalAlpha = 1;
    el("caption").textContent =
      "Bright areas support the top prediction. This overlay uses a 7 × 7 map.";
  } else
    el("caption").textContent =
      "Drop a photo anywhere. Images stay in this browser.";
}
const names = ["Stem", "1.1", "1.2", "2.1", "2.2", "3.1", "3.2", "4.1", "4.2"];
names.forEach((name, i) => {
  const btn = document.createElement("button");
  btn.textContent = name;
  btn.onclick = () => {
    el("layer").value = i;
    reset();
  };
  el("ticks").append(btn);
});
function reset() {
  offset = 0;
  render();
}
function render() {
  const n = +el("layer").value;
  Array.from(el("ticks").children).forEach((b, i) =>
    b.classList.toggle("on", i === n),
  );
  el("title").textContent = n
    ? "Stage " + Math.ceil(n / 2) + " · Block " + (n % 2 || 2)
    : "Stem · Conv1 + ReLU";
  el("description").textContent = [
    "The first 64 filters respond to local patterns such as edges, colors and textures.",
    "After max pooling, two convolutions refine the features in each block. The shortcut adds the block input back in.",
    "The first block halves the map width and height. More channels capture combinations of earlier features.",
    "Each cell now draws on a wider area of the photo. Look for channels that respond to distinct regions.",
    "The classifier averages each final channel into one number and combines all 512 values to score the image.",
  ][Math.ceil(n / 2)];
  if (!el("skip").checked)
    el("description").textContent =
      "All eight shortcuts are disabled. The stem is unchanged. The model was trained with shortcuts, so these predictions are experimental.";
  if (!result) return;
  const {
    data,
    dims: [, count, h, w],
  } = result["m" + n];
  el("shape").textContent = count + " channels · " + w + " × " + h;
  const maps = Array.from({ length: count }, (_, index) => {
    const values = data.subarray(index * w * h, (index + 1) * w * h);
    return {
      index,
      values,
      mean: values.reduce((s, x) => s + x, 0) / values.length,
    };
  });
  if (el("sort").value === "mean") maps.sort((a, b) => b.mean - a.mean);
  el("grid").replaceChildren();
  for (const { index, values, mean } of maps.slice(offset, offset + 24)) {
    const btn = document.createElement("button"),
      canvas = document.createElement("canvas"),
      tag = document.createElement("span");
    tag.textContent = "#" + index;
    paint(canvas, values);
    btn.append(canvas, tag);
    btn.onclick = () => {
      const max = paint(el("zoom"), values);
      el("stats").textContent =
        "Channel " +
        index +
        " · mean " +
        mean.toFixed(3) +
        " · max " +
        max.toFixed(3);
      el("detail").showModal();
    };
    el("grid").append(btn);
  }
  el("range").textContent =
    offset + 1 + "–" + Math.min(count, offset + 24) + " / " + count;
  el("prev").disabled = !offset;
  el("next").disabled = offset + 24 >= count;
}
el("layer").oninput = el("sort").onchange = reset;
el("heat").onchange = showPhoto;
el("prev").onclick = () => {
  offset -= 24;
  render();
};
el("next").onclick = () => {
  offset += 24;
  render();
};
el("close").onclick = () => el("detail").close();
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL(".", document.baseURI).href;
const ready = Promise.all([
  ort.InferenceSession.create("./network.onnx", {
    executionProviders: ["wasm"],
  }),
  fetch("./labels.json").then((r) => r.json()),
]).catch((e) => {
  console.error(e);
  return null;
});
async function run(file) {
  const id = ++version;
  try {
    if (file) {
      const img = new Image();
      img.src = typeof file === "string" ? file : URL.createObjectURL(file);
      try {
        await img.decode();
      } finally {
        if (typeof file !== "string") URL.revokeObjectURL(img.src);
      }
      if (id !== version) return;
      const w = img.naturalWidth,
        h = img.naturalHeight,
        s = (Math.min(w, h) * 224) / 256;
      ctx.fillStyle = "black";
      ctx.fillRect(0, 0, 224, 224);
      ctx.drawImage(img, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 224, 224);
      original = ctx.getImageData(0, 0, 224, 224);
    }
    if (!original) return;
    result = null;
    el("prev").disabled = el("next").disabled = true;
    showPhoto();
    el("grid").replaceChildren();
    el("pred").replaceChildren();
    el("notice").textContent = "Preparing ResNet-18 (60 MB on first visit)…";
    const engine = await ready;
    if (id !== version) return;
    if (!engine) {
      el("notice").textContent =
        "Model unavailable. Check your connection and reload in a WebAssembly-enabled browser.";
      return;
    }
    const [session, labels] = engine;
    const pixels = new Float32Array(3 * 224 * 224);
    for (let c = 0; c < 3; c++)
      for (let i = 0; i < 224 * 224; i++)
        pixels[c * 224 * 224 + i] =
          (original.data[i * 4 + c] / 255 - [0.485, 0.456, 0.406][c]) /
          [0.229, 0.224, 0.225][c];
    const out = await session.run({
      image: new ort.Tensor("float32", pixels, [1, 3, 224, 224]),
      skip: new ort.Tensor(
        "float32",
        Float32Array.of(+el("skip").checked),
        [1],
      ),
    });
    if (id !== version) return;
    result = out;
    const scores = out.scores.data,
      top = Math.max(...scores),
      exp = Array.from(scores, (x) => Math.exp(x - top)),
      sum = exp.reduce((a, b) => a + b);
    exp
      .map((v, i) => ({ label: labels[i], p: (100 * v) / sum }))
      .sort((a, b) => b.p - a.p)
      .slice(0, 5)
      .forEach(({ label, p }) => {
        const row = document.createElement("div"),
          bar = document.createElement("i"),
          value = document.createElement("small");
        row.className = "row";
        value.textContent = p.toFixed(1) + "%";
        row.append(label, value);
        bar.style.width = p + "%";
        el("pred").append(row, bar);
      });
    el("notice").textContent = "";
    showPhoto();
    reset();
  } catch (e) {
    console.error(e);
    if (id === version)
      el("notice").textContent =
        "Could not process this image. Try a JPEG, PNG or WebP.";
  }
}
el("upload").onclick = () => el("file").click();
el("file").onchange = (e) => {
  if (e.target.files.length) run(e.target.files[0]);
  e.target.value = "";
};
el("skip").onchange = () => run();
window.ondragover = (e) => {
  e.preventDefault();
  document.body.classList.add("drag");
};
window.ondragleave = () => document.body.classList.remove("drag");
window.ondrop = (e) => {
  e.preventDefault();
  window.ondragleave();
  if (e.dataTransfer.files.length) run(e.dataTransfer.files[0]);
};
el("prev").disabled = el("next").disabled = true;
render();
run("./chelsea.png");
