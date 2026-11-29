const {JSDOM,VirtualConsole}=require('jsdom'),fs=require('fs'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,'../index.html'),'utf8').replace(/<script src="[^"]+"><\/script>/,'');
const errs=[],vc=new VirtualConsole();vc.on('jsdomError',e=>{if(!/scrollTo/.test(e.message))errs.push(e.message.slice(0,220))});
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,url:'https://example.org/'}),w=dom.window,ev=s=>w.eval(s),sl=ms=>new Promise(r=>setTimeout(r,ms));
const ok=(c,m)=>{console.log(c?'ok  ':'FAIL',m);if(!c)process.exitCode=1};
const V=JSON.parse(fs.readFileSync(path.join(__dirname,'vectors_orig.json'),'utf8'));
(async()=>{await sl(400);
 ok(ev('ARCH')=='orig'&&ev('AN.tg')=='TimeGrad'&&ev('AN.cs')=='CSDI','architecture fidèle active par défaut');
 w.V=V;
 // --- passes avant JS = JAX (vecteurs de test) ---
 const r=ev(`(()=>{setArch('orig',true);const nt=nets(),V=window.V,B=3,P=M.P,K=5,L=M.L,Dm=L*K,out={};
  const ctx=Float32Array.from(V.tg.ctx),h=gruEnc(nt.tg,ctx,B);const dh=Math.max(...h.map((v,i)=>Math.abs(v-V.tg.h[i])));let de=0;
  for(let b=0;b<B;b++){const e=tgEpsG(nt.tg,Float32Array.from(V.tg.xt.slice(b*K,(b+1)*K)),h.slice(b*48,(b+1)*48),V.t[b],1);for(let k=0;k<K;k++)de=Math.max(de,Math.abs(e[k]-V.tg.eps[b*K+k]))}
  let dc=0;for(let b=0;b<B;b++){const x0=Float32Array.from(V.csdi.x0.slice(b*Dm,(b+1)*Dm)),xt=Float32Array.from(V.csdi.xt.slice(b*Dm,(b+1)*Dm)),hd=Float32Array.from(V.csdi.hide.slice(b*Dm,(b+1)*Dm));const e=attnEps(nt.csdi,x0,xt,hd,V.t[b],1);for(let i=0;i<Dm;i++)dc=Math.max(dc,Math.abs(e[i]-V.csdi.eps[b*Dm+i]))}
  return{dh,de,dc,mag:[Math.max(...V.tg.eps.map(Math.abs)),Math.max(...V.csdi.eps.map(Math.abs))]}})()`);
 ok(r.dh<1e-5,`GRU : état caché JS = JAX (écart max ${r.dh.toExponential(1)})`);ok(r.de<1e-5,`réseau de bruit TimeGrad JS = JAX (écart max ${r.de.toExponential(1)}, amplitude ${r.mag[0].toFixed(2)})`);ok(r.dc<1e-4,`CSDI (attention) JS = JAX (écart max ${r.dc.toExponential(1)}, amplitude ${r.mag[1].toFixed(2)})`);
 // --- vitesse et cohérence avec Python (architecture fidèle) ---
 ev(`setArch('orig',true)`);const t0=Date.now();const imp=await ev(`(async()=>{const r=await expRun(.3,'random',0,20,0,3,null);return{ms:r.ms,met:r.met.map(m=>[m.model,+m.ncrps.toFixed(3)])}})()`);console.log('     3 fenêtres, 20 échantillons :',imp.ms,'ms |',JSON.stringify(imp.met));
 const csd=imp.met.find(m=>m[0]=='csdi')[1],knn=imp.met.find(m=>m[0]=='knn_cal')[1];ok(csd<knn,`CSDI (attention) meilleur que le KNN calibré sur cette expérience (${csd} contre ${knn})`);
 const full=await ev(`(async()=>{const nW=testX().X.length/M.L,r=await expRun(.3,'random',0,20,0,nW,null);return{ms:r.ms,csdi:r.met.find(m=>m.model=='csdi').ncrps,knn:r.met.find(m=>m.model=='knn_cal').ncrps}})()`);
 const py=ev(`(()=>{const A=bmAgg('random','ncrps','ALL');return A[.3].csdi.m})()`);ok(Math.abs(full.csdi-py)<.06,`expérience complète JS (${full.csdi.toFixed(3)}, ${full.ms} ms) proche du benchmark Python enregistré (${py.toFixed(3)}, 5 graines)`);
 const fcR=await ev(`(async()=>{fc.t='AAPL';fc.h=5;fc.n=100;fc.src='dm';fc.o=null;const t=Date.now();await runFc();return{ms:Date.now()-t,stat:fcCalc().stat,paths:fcCalc().paths.length}})()`);ok(fcR.paths==100&&isFinite(fcR.stat.md),`prévision GRU : 100 scénarios à J+5 en ${fcR.ms} ms`);
 process.exit()})().catch(e=>{console.log('TEST FAIL',e.stack.slice(0,600));process.exit(1)});
