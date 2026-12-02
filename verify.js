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
  const model = await download('assets/face.onnx', '人脸模型（约 77 MB）', report);
  report('模型已下载，正在手机或电脑上启动计算引擎…');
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
async function embedding(photo,{cvlib:c, detector, session}) {
  const mats=[];
  function keep(m){mats.push(m);return m}
  try {
    const rgba=keep(c.matFromImageData(photo)),gray=keep(new c.Mat()),boxes=keep(new c.RectVector());
    c.cvtColor(rgba,gray,c.COLOR_RGBA2GRAY);
    detector.detectMultiScale(gray,boxes,1.1,5,0,new c.Size(40,40),new c.Size(0,0));
    if(boxes.size()!==1) throw Error(boxes.size()?'检测到多张人脸，请选择单人照片':'没有检测到人脸，请选择清晰正面照');
    const r=boxes.get(0), pad=Math.floor(Math.max(r.width,r.height)*.18);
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
  self.onmessage = async ({data: {photos, threshold}}) => {
    const report = message => self.postMessage({message});
    try {
      if (!runtime) {
        report('正在加载图像与计算组件…');
        importScripts('assets/ort.min.js', 'assets/opencv.js');
        runtime = await init(report);
      }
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
      self.postMessage({result: (score >= threshold ? '可能为同一人' : '可能为不同人') + '　相似度 ' + score.toFixed(4)});
    } catch (err) {
      self.postMessage({error: String(err.message || err)});
    }
  };
} else {
  const scriptURL = document.currentScript.src;
  const form = document.querySelector('form');
  const files = [...form.querySelectorAll('[type=file]')];
  const out = document.querySelector('output');
  const submit = form.querySelector('[type=submit]');
  let worker, timer, version = 0;

  function stop() {
    version++;
    clearTimeout(timer);
    worker?.terminate();
    worker = null;
    submit.disabled = false;
  }
  function progress(message) {
    out.textContent = message;
    clearTimeout(timer);
    timer = setTimeout(() => {
      stop();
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
      worker ??= new Worker(scriptURL);
      worker.onmessage = ({data}) => {
        if (current !== version) return;
        if (data.error) return fail(data.error);
        if (data.message) return progress(data.message);
        clearTimeout(timer);
        submit.disabled = false;
        out.textContent = data.result;
      };
      worker.onerror = event => fail(event.message || '计算组件异常退出，请重新比对');
      worker.onmessageerror = () => fail('浏览器未能读取计算结果，请重试');
      progress('正在启动后台计算…');
      worker.postMessage({photos, threshold: form.querySelector('#tau').valueAsNumber}, photos.map(photo => photo.data.buffer));
    } catch (err) { fail(err.message || String(err)) }
  };
}
