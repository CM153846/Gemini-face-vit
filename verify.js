let runtime;
let detectorFileReady = false;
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
    request.onload = () => request.status === 200 ? resolve(new Uint8Array(request.response)) : reject(Error(label + '下载失败（HTTP ' + request.status + '）'));
    resetTimer();
    request.send();
  });
}
async function loadModel(report) {
  const key = new URL('assets/face.onnx?sha=bf8da0e1e93c432d9a1d874a9ba0990f5859f970e8864b3990f2f33d11f9cdb3', self.location.href).href;
  let cache;
  try {
    cache = await caches.open('face-verify-models-v1');
    const saved = await cache.match(key);
    if (saved) {
      const bytes = new Uint8Array(await saved.arrayBuffer());
      if (bytes.length === 76653813) {
        report('已读取此设备保存的模型');
        return bytes;
      }
      await cache.delete(key);
    }
  } catch { /* Private browsing or insufficient storage can disable the cache. */ }
  const bytes = await download('assets/face.onnx', '人脸模型（约 77 MB）', report);
  if (bytes.length !== 76653813) throw Error('模型下载不完整，请重试');
  if (cache) {
    try { await cache.put(key, new Response(bytes)) } catch { report('设备存储不足，本次打开期间可复用模型') }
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
      }, error => { clearTimeout(timer); reject(error) });
    });
  }
  if (!cvlib?.Mat) {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('图像组件加载超时，请刷新')), 30000);
      cvlib.onRuntimeInitialized = () => {clearTimeout(timer); resolve()};
    });
  }
  const xml = await download('assets/face.xml', '检测组件', report);
  const model = await loadModel(report);
  report('正在启动本机计算引擎…');
  if (!detectorFileReady) {
    cvlib.FS_createDataFile('/', 'face.xml', xml, true, false, false);
    detectorFileReady = true;
  }
  const detector = new cvlib.CascadeClassifier();
  if (!detector.load('face.xml')) { detector.delete(); throw Error('人脸检测器无法加载'); }
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('assets/',self.location.href).href;
  let session;
  try {
    session = await ort.InferenceSession.create(model,{executionProviders:['wasm']});
  } catch (error) {
    detector.delete();
    throw error;
  }
  return {cvlib, detector, session};
}
// Recheck ambiguous cascade detections with YuNet (OpenCV Zoo, March 2023).
async function confirmFace(rgba, c, context, keep) {
  context.confirmDetector ??= await ort.InferenceSession.create('assets/yunet.onnx', {executionProviders:['wasm']});
  const net = context.confirmDetector, side = 640;
  const scale = Math.min(side / rgba.cols, side / rgba.rows);
  const width = Math.max(1, Math.round(rgba.cols * scale)), height = Math.max(1, Math.round(rgba.rows * scale));
  const resized = keep(new c.Mat());
  c.resize(rgba, resized, new c.Size(width,height));
  const plane = side * side, bgr = new Float32Array(3 * plane);
  const pixels = resized.data;
  for (let y=0; y<height; y++) for (let x=0; x<width; x++) {
    const target=y*side+x, source=(y*width+x)*4;
    bgr[target]=pixels[source+2]; bgr[plane+target]=pixels[source+1]; bgr[2*plane+target]=pixels[source];
  }
  const input = new ort.Tensor('float32', bgr, [1,3,side,side]);
  let outputs;
  try {
    outputs = await net.run({[net.inputNames[0]]:input});
    const candidates = [];
    for (const stride of [8,16,32]) {
      const cls = outputs['cls_'+stride].data, obj = outputs['obj_'+stride].data, box = outputs['bbox_'+stride].data;
      const columns = side / stride;
      for (let i=0; i<cls.length; i++) {
        const score=Math.sqrt(Math.min(1,Math.max(0,cls[i]))*Math.min(1,Math.max(0,obj[i])));
        if (score < 0.85) continue;
        const cx=(i%columns+box[i*4])*stride, cy=(Math.floor(i/columns)+box[i*4+1])*stride;
        if (cx>=width || cy>=height) continue;
        const w=Math.exp(box[i*4+2])*stride, h=Math.exp(box[i*4+3])*stride;
        const x=Math.max(0,Math.floor((cx-w/2)/scale)), y=Math.max(0,Math.floor((cy-h/2)/scale));
        const right=Math.min(rgba.cols,Math.ceil((cx+w/2)/scale)), bottom=Math.min(rgba.rows,Math.ceil((cy+h/2)/scale));
        if (right>x && bottom>y) candidates.push({x,y,width:right-x,height:bottom-y,score});
      }
    }
    candidates.sort((a,b)=>b.score-a.score);
    const best=candidates[0];
    if (!best) throw Error('没有确认到清晰人脸，请选择正面照片');
    for (const box of candidates.slice(1)) {
      const w=Math.max(0,Math.min(best.x+best.width,box.x+box.width)-Math.max(best.x,box.x));
      const h=Math.max(0,Math.min(best.y+best.height,box.y+box.height)-Math.max(best.y,box.y));
      const overlap=w*h/(box.width*box.height+best.width*best.height-w*h);
      if (overlap<0.3) throw Error('确认有多张人脸，请裁剪出要比对的人');
    }
    return best;
  } finally {
    input.dispose?.();
    if (outputs) Object.values(outputs).forEach(t=>t.dispose?.());
  }
}
async function embedding(photo,context) {
  const {cvlib:c, detector, session}=context;
  const mats=[];
  function keep(m){mats.push(m);return m}
  try {
    const rgba=keep(c.matFromImageData(photo)),gray=keep(new c.Mat()),boxes=keep(new c.RectVector());
    c.cvtColor(rgba,gray,c.COLOR_RGBA2GRAY);
    detector.detectMultiScale(gray,boxes,1.1,5,0,new c.Size(40,40),new c.Size(0,0));
    const r=boxes.size()===1 ? boxes.get(0) : await confirmFace(rgba,c,context,keep);
    const pad=Math.floor(Math.max(r.width,r.height)*.18);
    const x=Math.max(0,r.x-pad), y=Math.max(0,r.y-pad);
    const roi=keep(rgba.roi(new c.Rect(x,y,Math.min(rgba.cols,r.x+r.width+pad)-x,Math.min(rgba.rows,r.y+r.height+pad)-y)));
    const small=keep(new c.Mat());c.resize(roi,small,new c.Size(112,112),0,0,c.INTER_LINEAR);
    const count=112*112,data=new Float32Array(count*3);
    for(let ch=0;ch<3;ch++)for(let i=0;i<count;i++)data[ch*count+i]=small.data[4*i+ch]/127.5-1;
    const input=new ort.Tensor('float32',data,[1,3,112,112]);
    try {
      const outputs=await session.run({[session.inputNames[0]]:input});
      try{return Float32Array.from(outputs[session.outputNames[0]].data)}
      finally{Object.values(outputs).forEach(t=>t.dispose?.())}
    }finally{input.dispose?.()}
  }finally{mats.reverse().forEach(m=>m.delete())}
}

if (typeof document === 'undefined') {
  let queue = Promise.resolve();
  self.onmessage = ({data}) => { queue = queue.then(() => run(data)); };
  async function run({photos, threshold, id}) {
    const report = message => self.postMessage({message,id});
    try {
      if (!runtime) {
        report('正在加载图像与计算组件…');
        importScripts('assets/ort.min.js', 'assets/opencv.js');
        runtime = await init(report);
      }
      if (!photos) { self.postMessage({ready:true,id}); return; }
      report('正在处理照片 A…');
      const a = await embedding(photos[0], runtime);
      report('正在处理照片 B…');
      const b = await embedding(photos[1], runtime);
      let dot = 0, aa = 0, bb = 0;
      for (let i = 0; i < a.length; i++) {
        dot += a[i]*b[i]; aa += a[i]**2; bb += b[i]**2;
      }
      const score = dot / Math.sqrt(aa*bb);
      if (!Number.isFinite(score)) throw Error('无法生成有效特征');
      self.postMessage({id,result: (score >= threshold ? '可能为同一人' : '可能为不同人') + '　相似度 ' + score.toFixed(4)});
    } catch (err) {
      self.postMessage({id,error: String(err.message || err)});
    }
  };
} else {
  const scriptURL = document.currentScript.src;
  const form = document.querySelector('form');
  const files = [...form.querySelectorAll('[type=file]')];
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
      warmTimer=setTimeout(()=>broken('模型准备超时，请点击开始比对重试'),120000);
    }
    function broken(message) {
      if (worker !== instance) return;
      stop(true);
      engine.textContent = message;
      out.textContent = message;
    }
    worker.onerror = e => broken(e.message || '计算组件异常退出，请重试');
    worker.onmessageerror = () => broken('计算结果读取失败，请重试');
    worker.onmessage = ({data}) => {
      if (worker !== instance) return;
      if (data.id === 0) {
        if (data.message) { engine.textContent = data.message; watchWarm(); if (submit.disabled) progress('等待本机模型就绪…'); return; }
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
    worker.postMessage({id:0});
  }
  function stop(release=false) {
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
    if (!['image/jpeg','image/png'].includes(file.type) &&
        (file.type || !/\.(jpe?g|png)$/i.test(file.name))) throw Error('请选择 JPEG 或 PNG 照片');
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
    invalidate();
    out.textContent = '选择完成后，点击开始比对';
    const input = event.target;
    if (!files.includes(input)) return;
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
    try { await img.decode() } catch { throw Error('照片无法解码，请重新选择 JPEG 或 PNG 图片') }
    const scale = Math.min(1, 1024 / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(img.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(img.naturalHeight * scale));
    try {
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      return ctx.getImageData(0, 0, canvas.width, canvas.height);
    } finally { canvas.width = canvas.height = 1 }
  }
  form.onsubmit = async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const current = ++version;
    submit.disabled = true;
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
      worker.postMessage({id:current,photos, threshold: form.querySelector('#tau').valueAsNumber}, photos.map(photo => photo.data.buffer));
    } catch (err) { fail(err.message || String(err)) }
  };
  try { warm() } catch (err) { engine.textContent = '模型准备失败：' + err.message }
}
