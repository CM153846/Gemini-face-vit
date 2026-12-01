let runtime;
async function init() {
  let cvlib = window.cv;
  if (cvlib && typeof cvlib.then === 'function' && !cvlib.Mat) {
    await new Promise((resolve, reject) => cvlib.then(module => {
      cvlib = module;
      resolve();
    }, reject));
  }
  if (!cvlib?.Mat) {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('图像组件加载超时，请刷新')), 30000);
      cvlib.onRuntimeInitialized = () => {clearTimeout(timer); resolve()};
    });
  }
  const resp = await fetch('assets/face.xml');
  if (!resp.ok) throw Error('人脸检测组件下载失败');
  cvlib.FS_createDataFile('/', 'face.xml', new Uint8Array(await resp.arrayBuffer()), true, false, false);
  const detector = new cvlib.CascadeClassifier();
  if (!detector.load('face.xml')) throw Error('人脸检测器无法加载');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('assets/',document.baseURI).href;
  const session = await ort.InferenceSession.create('assets/face.onnx',{executionProviders:['wasm']});
  return {cvlib, detector, session};
}
async function embedding(file,{cvlib:c, detector, session}) {
  if (!['image/jpeg','image/png'].includes(file.type) || file.size>10485760) throw Error('请选择10 MiB以内的JPEG或PNG照片');
  const bmp = await createImageBitmap(file);
  const mats=[];
  function keep(m){mats.push(m);return m}
  try {
    if(bmp.width*bmp.height>12000000) throw Error('请选择1200万像素以内的照片');
    const canvas=document.createElement('canvas');canvas.width=bmp.width;canvas.height=bmp.height;
    canvas.getContext('2d').drawImage(bmp,0,0);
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
    out.textContent='正在加载模型并比对…';
    const ctx=await (runtime??=init());
    const [a,b]=[await embedding(selected[0],ctx),await embedding(selected[1],ctx)];
    let dot=0,aa=0,bb=0;
    for(let i=0;i<a.length;i++){dot+=a[i]*b[i];aa+=a[i]**2;bb+=b[i]**2}
    const score=dot/Math.sqrt(aa*bb);
    if(!Number.isFinite(score))throw Error('无法生成有效特征');
    if(n===version)out.textContent=(score>=tau?'可能为同一人':'可能为不同人')+'　相似度 '+score.toFixed(4);
  }catch(err){if(n===version)out.textContent='比对未完成：'+err.message}
  finally{button.disabled=false}
};
