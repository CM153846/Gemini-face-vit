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
  let cvlib = window.cv;
  if (!cvlib || !window.ort || !window.WebAssembly) throw Error('图像组件未加载，请在系统浏览器中刷新网页');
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
  if (!detector.load('face.xml')) throw Error('人脸检测器无法加载');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('assets/',document.baseURI).href;
  let session;
  try {
    session = await ort.InferenceSession.create(model,{executionProviders:['wasm']});
  } catch (error) {
    detector.delete();
    throw error;
  }
  return {cvlib, detector, session};
}
async function embedding(file,{cvlib:c, detector, session}) {
  if (!['image/jpeg','image/png'].includes(file.type) || file.size>10485760) throw Error('请选择10 MiB以内的JPEG或PNG照片');
  const bmp = await createImageBitmap(file);
  const mats=[];
  function keep(m){mats.push(m);return m}
  try {
    const scale=Math.min(1,1024/Math.max(bmp.width,bmp.height));
    const canvas=document.createElement('canvas');canvas.width=Math.max(1,Math.round(bmp.width*scale));canvas.height=Math.max(1,Math.round(bmp.height*scale));
    canvas.getContext('2d').drawImage(bmp,0,0,canvas.width,canvas.height);
    const rgba=keep(c.imread(canvas)),gray=keep(new c.Mat()),boxes=keep(new c.RectVector());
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
  }finally{mats.reverse().forEach(m=>m.delete());bmp.close()}
}
form.onsubmit=async e=>{
  e.preventDefault();
  const n=++version, button=form.querySelector('[type=submit]'), selected=files.map(i=>i.files[0]),tau=Number(document.querySelector('#tau').value);
  button.disabled=true;
  try{
    const report = message => { if (n === version) out.textContent = message };
    report('正在准备图像组件…');
    const ctx=await (runtime??=init(report).catch(error => {runtime=undefined; throw error}));
    const processPhoto = async (file, label) => {
      report('正在处理照片 ' + label + '，请保持页面打开…');
      await new Promise(resolve => setTimeout(resolve, 50));
      return embedding(file,ctx);
    };
    const a=await processPhoto(selected[0],'A'), b=await processPhoto(selected[1],'B');
    let dot=0,aa=0,bb=0;
    for(let i=0;i<a.length;i++){dot+=a[i]*b[i];aa+=a[i]**2;bb+=b[i]**2}
    const score=dot/Math.sqrt(aa*bb);
    if(!Number.isFinite(score))throw Error('无法生成有效特征');
    if(n===version)out.textContent=(score>=tau?'可能为同一人':'可能为不同人')+'　相似度 '+score.toFixed(4);
  }catch(err){if(n===version)out.textContent='比对未完成：'+err.message}
  finally{button.disabled=false}
};
