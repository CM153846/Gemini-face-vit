let runtime;
let scriptsLoaded = false;

const MODEL_CACHE = 'face-verify-models-v1';
const FACE_MODEL_BYTES = 76653813;
const FACE_MODEL_SHA = 'bf8da0e1e93c432d9a1d874a9ba0990f5859f970e8864b3990f2f33d11f9cdb3';
const YUNET_MODEL_SHA = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4';
const ARCFACE_DST = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

function download(path, label, report) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open('GET', path);
    request.responseType = 'arraybuffer';
    let timer;
    function resetTimer() {
      clearTimeout(timer);
      timer = setTimeout(() => request.abort(), 60000);
    }
    report('正在下载' + label);
    request.onprogress = event => {
      resetTimer();
      const mb = (event.loaded / 1048576).toFixed(1);
      report('正在下载' + label + '，已接收 ' + mb + ' MiB');
    };
    request.onloadend = () => clearTimeout(timer);
    request.onabort = () => reject(Error(label + '下载连续 60 秒没有进展，请切换网络后重试'));
    request.onerror = () => reject(Error(label + '下载失败，请检查网络后重试'));
    request.onload = () => {
      if (request.status !== 200) {
        reject(Error(label + '下载失败（HTTP ' + request.status + '）'));
        return;
      }
      const bytes = new Uint8Array(request.response || 0);
      if (!bytes.length) {
        reject(Error(label + '下载不完整，请重试'));
        return;
      }
      resolve(bytes);
    };
    resetTimer();
    request.send();
  });
}

async function loadCachedAsset(path, sha, expectedBytes, label, report) {
  const key = new URL(path + '?sha=' + sha, self.location.href).href;
  let cache;
  try {
    cache = await caches.open(MODEL_CACHE);
    const saved = await cache.match(key);
    if (saved) {
      const bytes = new Uint8Array(await saved.arrayBuffer());
      const validSize = expectedBytes ? bytes.length === expectedBytes : bytes.length > 0;
      if (validSize) {
        report('已读取此设备保存的' + label);
        return bytes;
      }
      await cache.delete(key);
    }
  } catch { /* Private browsing or insufficient storage can disable the cache. */ }
  const bytes = await download(path, label, report);
  if (expectedBytes && bytes.length !== expectedBytes) throw Error(label + '下载不完整，请重试');
  if (cache) {
    try { await cache.put(key, new Response(bytes)); } catch { report('设备存储不足，本次打开期间可复用模型'); }
  }
  return bytes;
}

async function init(report) {
  let cvlib = self.cv;
  if (!cvlib || !self.ort || !self.WebAssembly) throw Error('图像组件未加载，请在系统浏览器中刷新网页');
  if (cvlib && typeof cvlib.then === 'function' && !cvlib.Mat) {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('图像组件启动超时，请在系统浏览器中刷新网页')), 60000);
      cvlib.then(module => {
        clearTimeout(timer);
        cvlib = module;
        resolve();
      }, error => { clearTimeout(timer); reject(error); });
    });
  }
  if (!cvlib?.Mat) {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('图像组件加载超时，请刷新')), 30000);
      cvlib.onRuntimeInitialized = () => { clearTimeout(timer); resolve(); };
    });
  }
  const detectorBytes = await loadCachedAsset('assets/yunet.onnx', YUNET_MODEL_SHA, 0, '检测模型', report);
  const modelBytes = await loadCachedAsset('assets/face.onnx', FACE_MODEL_SHA, FACE_MODEL_BYTES, '人脸模型（约 77 MB）', report);
  report('正在启动本机计算引擎…');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('assets/', self.location.href).href;
  const detector = await ort.InferenceSession.create(detectorBytes, { executionProviders: ['wasm'] });
  let session;
  try {
    session = await ort.InferenceSession.create(modelBytes, { executionProviders: ['wasm'] });
  } catch (error) {
    await detector.release?.();
    throw error;
  }
  return { cvlib, detector, session };
}

function iou(a, b) {
  const w = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x));
  const h = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));
  const inter = w * h;
  const union = a.width * a.height + b.width * b.height - inter;
  return union > 0 ? inter / union : 0;
}

function nms(candidates, threshold = 0.3) {
  const kept = [];
  for (const box of candidates) {
    if (kept.every(existing => iou(existing, box) < threshold)) kept.push(box);
  }
  return kept;
}

// Detect faces and 5 facial landmarks with YuNet (OpenCV Zoo, March 2023).
async function detectFace(rgba, c, context, keep) {
  const net = context.detector, side = 640;
  const scale = Math.min(side / rgba.cols, side / rgba.rows);
  const width = Math.max(1, Math.round(rgba.cols * scale));
  const height = Math.max(1, Math.round(rgba.rows * scale));
  const resized = keep(new c.Mat());
  c.resize(rgba, resized, new c.Size(width, height));
  const plane = side * side, bgr = new Float32Array(3 * plane);
  const pixels = resized.data;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const target = y * side + x, source = (y * width + x) * 4;
    bgr[target] = pixels[source + 2];
    bgr[plane + target] = pixels[source + 1];
    bgr[2 * plane + target] = pixels[source];
  }
  const input = new ort.Tensor('float32', bgr, [1, 3, side, side]);
  let outputs;
  try {
    outputs = await net.run({ [net.inputNames[0]]: input });
    const candidates = [];
    for (const stride of [8, 16, 32]) {
      const cls = outputs['cls_' + stride].data;
      const obj = outputs['obj_' + stride].data;
      const box = outputs['bbox_' + stride].data;
      const kps = outputs['kps_' + stride]?.data;
      const columns = side / stride;
      for (let i = 0; i < cls.length; i++) {
        const score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
        if (score < 0.6) continue;
        const col = i % columns, row = Math.floor(i / columns);
        const cx = (col + box[i * 4]) * stride;
        const cy = (row + box[i * 4 + 1]) * stride;
        if (cx < 0 || cy < 0 || cx >= width || cy >= height) continue;
        const w = Math.exp(box[i * 4 + 2]) * stride;
        const h = Math.exp(box[i * 4 + 3]) * stride;
        const x = Math.max(0, Math.floor((cx - w / 2) / scale));
        const y = Math.max(0, Math.floor((cy - h / 2) / scale));
        const right = Math.min(rgba.cols, Math.ceil((cx + w / 2) / scale));
        const bottom = Math.min(rgba.rows, Math.ceil((cy + h / 2) / scale));
        if (right <= x || bottom <= y) continue;
        const landmarks = kps ? Array.from({ length: 5 }, (_, k) => [
          (col + kps[i * 10 + 2 * k]) * stride / scale,
          (row + kps[i * 10 + 2 * k + 1]) * stride / scale,
        ]) : null;
        candidates.push({ x, y, width: right - x, height: bottom - y, score, landmarks });
      }
    }
    candidates.sort((a, b) => b.score - a.score);
    const faces = nms(candidates, 0.3);
    if (!faces.length) throw Error('没有检测到清晰人脸，请选择正面照片');
    if (faces.length > 1) throw Error('检测到多张人脸，请裁剪出要比对的人');
    return faces[0];
  } finally {
    input.dispose?.();
    if (outputs) Object.values(outputs).forEach(t => t.dispose?.());
  }
}

function alignFace(rgba, face, c, keep) {
  const aligned = keep(new c.Mat());
  if (face.landmarks?.length === 5) {
    let xMean = 0, yMean = 0, uMean = 0, vMean = 0;
    for (let i = 0; i < 5; i++) {
      xMean += face.landmarks[i][0];
      yMean += face.landmarks[i][1];
      uMean += ARCFACE_DST[i][0];
      vMean += ARCFACE_DST[i][1];
    }
    xMean /= 5; yMean /= 5; uMean /= 5; vMean /= 5;
    let denom = 0, numA = 0, numB = 0;
    for (let i = 0; i < 5; i++) {
      const dx = face.landmarks[i][0] - xMean;
      const dy = face.landmarks[i][1] - yMean;
      const du = ARCFACE_DST[i][0] - uMean;
      const dv = ARCFACE_DST[i][1] - vMean;
      denom += dx * dx + dy * dy;
      numA += dx * du + dy * dv;
      numB += dx * dv - dy * du;
    }
    if (denom > 1e-6) {
      const a = numA / denom, b = numB / denom;
      const tx = uMean - (a * xMean - b * yMean);
      const ty = vMean - (b * xMean + a * yMean);
      const M = keep(c.matFromArray(2, 3, c.CV_64FC1, [a, -b, tx, b, a, ty]));
      c.warpAffine(rgba, aligned, M, new c.Size(112, 112), c.INTER_LINEAR, c.BORDER_REPLICATE, new c.Scalar());
      return aligned;
    }
  }
  const size = Math.max(face.width, face.height);
  const pad = Math.floor(size * 0.18);
  const side = size + pad * 2;
  const cx = face.x + face.width / 2, cy = face.y + face.height / 2;
  const x = Math.max(0, Math.floor(cx - side / 2));
  const y = Math.max(0, Math.floor(cy - side / 2));
  const w = Math.min(rgba.cols - x, Math.ceil(cx + side / 2) - x);
  const h = Math.min(rgba.rows - y, Math.ceil(cy + side / 2) - y);
  const roi = keep(rgba.roi(new c.Rect(x, y, Math.max(1, w), Math.max(1, h))));
  c.resize(roi, aligned, new c.Size(112, 112), 0, 0, c.INTER_LINEAR);
  return aligned;
}

async function embedding(photo, context) {
  const { cvlib: c, session } = context;
  const mats = [];
  function keep(m) { mats.push(m); return m; }
  try {
    const rgba = keep(c.matFromImageData(photo));
    const face = await detectFace(rgba, c, context, keep);
    const small = alignFace(rgba, face, c, keep);
    const count = 112 * 112, data = new Float32Array(count * 3);
    for (let ch = 0; ch < 3; ch++) for (let i = 0; i < count; i++) data[ch * count + i] = small.data[4 * i + ch] / 127.5 - 1;
    const input = new ort.Tensor('float32', data, [1, 3, 112, 112]);
    try {
      const outputs = await session.run({ [session.inputNames[0]]: input });
      try { return Float32Array.from(outputs[session.outputNames[0]].data); }
      finally { Object.values(outputs).forEach(t => t.dispose?.()); }
    } finally { input.dispose?.(); }
  } finally { mats.reverse().forEach(m => m.delete()); }
}

if (typeof document === 'undefined') {
  let queue = Promise.resolve();
  self.onmessage = ({ data }) => { queue = queue.then(() => run(data)); };
  async function run({ photos, threshold, id }) {
    const report = message => self.postMessage({ message, id });
    try {
      if (!runtime) {
        if (!scriptsLoaded) {
          report('正在加载图像与计算组件…');
          importScripts('assets/ort.min.js', 'assets/opencv.js');
          scriptsLoaded = true;
        }
        runtime = await init(report);
      }
      if (!photos) { self.postMessage({ ready: true, id }); return; }
      if (!Number.isFinite(threshold) || threshold < -1 || threshold > 1) throw Error('判定阈值须在 -1 到 1 之间');
      report('正在处理照片 A…');
      const a = await embedding(photos[0], runtime);
      report('正在处理照片 B…');
      const b = await embedding(photos[1], runtime);
      let dot = 0, aa = 0, bb = 0;
      for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i]; aa += a[i] ** 2; bb += b[i] ** 2;
      }
      const score = dot / Math.sqrt(aa * bb);
      if (!Number.isFinite(score)) throw Error('无法生成有效特征');
      self.postMessage({ id, result: (score >= threshold ? '可能为同一人' : '可能为不同人') + '　相似度 ' + score.toFixed(4) });
    } catch (err) {
      self.postMessage({ id, error: String(err.message || err) });
    }
  }
} else {
  const scriptURL = document.currentScript.src;
  const form = document.querySelector('form');
  const files = [...form.querySelectorAll('[type=file]')];
  const tauInput = form.querySelector('#tau');
  const out = document.querySelector('output');
  const submit = form.querySelector('[type=submit]');
  let worker, timer, version = 0;

  const engine = document.querySelector('#engine');
  let warmTimer;
  function warm() {
    worker = new Worker(scriptURL);
    const instance = worker;
    function watchWarm() {
      clearTimeout(warmTimer);
      if (submit.disabled) return;
      warmTimer = setTimeout(() => broken('模型准备超时，请点击开始比对重试'), 120000);
    }
    function broken(message) {
      if (worker !== instance) return;
      stop(true);
      engine.textContent = message;
      out.textContent = message;
    }
    worker.onerror = e => broken(e.message || '计算组件异常退出，请重试');
    worker.onmessageerror = () => broken('计算结果读取失败，请重试');
    worker.onmessage = ({ data }) => {
      if (worker !== instance) return;
      if (data.id === 0) {
        if (data.message) {
          engine.textContent = data.message;
          watchWarm();
          if (submit.disabled) progress('等待本机模型就绪…');
          return;
        }
        clearTimeout(warmTimer);
        if (data.error) { broken(data.error); return; }
        engine.textContent = '本机模型已就绪';
        return;
      }
      if (data.id !== version) return;
      if (data.message) { progress(data.message); return; }
      clearTimeout(timer);
      submit.disabled = false;
      out.textContent = data.error ? '比对未完成：' + data.error : data.result;
    };
    watchWarm();
    worker.postMessage({ id: 0 });
  }
  function stop(release = false) {
    version++;
    clearTimeout(timer);
    if (release) {
      clearTimeout(warmTimer);
      worker?.terminate();
      worker = null;
    }
    submit.disabled = false;
  }
  function progress(message) {
    out.textContent = message;
    clearTimeout(timer);
    timer = setTimeout(() => {
      stop(true);
      engine.textContent = '计算组件待重启';
      out.textContent = message + ' 超过两分钟没有进展，已停止。请重试，或用系统浏览器打开。';
    }, 120000);
  }
  function validate(file) {
    if (!file || !file.size) throw Error('请选择有效照片');
    if (file.size > 10485760) throw Error('每张照片最多 10 MiB');
    if (!['image/jpeg', 'image/png'].includes(file.type) &&
      (file.type || !/.(jpe?g|png)$/i.test(file.name))) throw Error('请选择 JPEG 或 PNG 照片');
  }
  function clearPreview(input) {
    const img = input.nextElementSibling;
    if (img.src) URL.revokeObjectURL(img.src);
    img.removeAttribute('src');
    img.hidden = true;
  }
  function invalidate() {
    if (submit.disabled) stop();
  }
  form.oninput = event => {
    const input = event.target;
    if (input === tauInput) {
      if (!submit.disabled) out.textContent = '阈值已调整，点击开始比对查看新判定';
      return;
    }
    if (!files.includes(input)) return;
    invalidate();
    out.textContent = '选择完成后，点击开始比对';
    clearPreview(input);
    if (!input.files.length) return;
    try {
      validate(input.files[0]);
      const img = input.nextElementSibling;
      img.src = URL.createObjectURL(input.files[0]);
      img.hidden = false;
    } catch (err) {
      input.value = '';
      out.textContent = err.message;
    }
  };
  form.onreset = () => {
    stop();
    files.forEach(clearPreview);
    out.textContent = '已清除';
  };
  async function pixels(input) {
    validate(input.files[0]);
    const img = input.nextElementSibling;
    try { await img.decode(); } catch { throw Error('照片无法解码，请重新选择 JPEG 或 PNG 图片'); }
    const scale = Math.min(1, 1024 / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
    try {
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      return ctx.getImageData(0, 0, canvas.width, canvas.height);
    } finally { canvas.width = canvas.height = 1; }
  }
  form.onsubmit = async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const threshold = tauInput.valueAsNumber;
    if (!Number.isFinite(threshold) || threshold < -1 || threshold > 1) {
      out.textContent = '比对未完成：判定阈值须在 -1 到 1 之间';
      return;
    }
    const current = ++version;
    submit.disabled = true;
    clearTimeout(warmTimer);
    function fail(message) {
      if (current !== version) return;
      stop();
      out.textContent = '比对未完成：' + message;
    }
    try {
      progress('正在读取照片…');
      const photos = [];
      for (const input of files) {
        photos.push(await pixels(input));
        if (current !== version) return;
      }
      if (!worker) warm();
      progress('等待本机计算…');
      worker.postMessage({ id: current, photos, threshold }, photos.map(photo => photo.data.buffer));
    } catch (err) { fail(err.message || String(err)); }
  };
  try { warm(); } catch (err) { engine.textContent = '模型准备失败：' + err.message; }
}
