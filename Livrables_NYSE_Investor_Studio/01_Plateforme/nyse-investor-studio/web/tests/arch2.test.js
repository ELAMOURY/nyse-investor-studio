const {JSDOM,VirtualConsole}=require('jsdom'),fs=require('fs'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,'../index.html'),'utf8').replace(/<script src="[^"]+"><\/script>/,'');
const errs=[],vc=new VirtualConsole();vc.on('jsdomError',e=>{if(!/scrollTo/.test(e.message))errs.push(e.message.slice(0,220))});
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,url:'https://example.org/'}),w=dom.window,ev=s=>w.eval(s),sl=ms=>new Promise(r=>setTimeout(r,ms));
const ok=(c,m)=>{console.log(c?'ok  ':'FAIL',m);if(!c)process.exitCode=1},bad=h=>/NaN|undefined|\[object/.test(h);
(async()=>{await sl(400);const part=process.argv[2]||'a';w.location.hash='#forecasting';await sl(150);
 if(part=='a'){
 // --- sélecteur d'architecture ---
 ev(`ai.sub='fc';render()`);ok(/architectures fidèles/.test(ev(`$('#panel').textContent`))&&/Variantes MLP/.test(ev(`$('#panel').textContent`)),'sélecteur d’architecture affiché');
 ok(/TimeGrad/.test(ev(`$('#panel').textContent`))&&/GRU/.test(ev(`$('#panel').textContent`))&&!/(TimeGrad|CSDI) simplifié/.test(ev(`$('#panel').textContent`)),'mode fidèle : libellés TimeGrad / GRU, plus de « TimeGrad simplifié » ni « CSDI simplifié »');
 const f1=ev(`MODELS.fc['1d'].timegrad_lite.ncrps`);ev(`setArch('mlp')`);ok(ev('ARCH')=='mlp'&&ev(`MODELS.fc['1d'].timegrad_lite.ncrps`)>f1&&/simplifié/.test(ev(`$('#panel').textContent`)),`bascule vers MLP : scores et libellés suivent (${ev(`MODELS.fc['1d'].timegrad_lite.ncrps`).toFixed(3)} contre ${f1.toFixed(3)})`);ev(`setArch('orig')`);ok(ev('ARCH')=='orig'&&ev(`localStorage.getItem('nis-arch')`)=='orig','retour au mode fidèle, choix mémorisé');
 for(const s of ['fc','imp','dz','bm','md']){ev(`ai.sub='${s}';render()`);ok(!bad(ev(`$('#panel').innerHTML`)),'page IA « '+s+' » propre en mode fidèle')}
 for(const s of ['proc','rev','diag','etud','cond']){ev(`ai.sub='dz';dz.sec='${s}';render()`);ok(!bad(ev(`$('#panel').innerHTML`)),'atelier « '+s+' » propre en mode fidèle')}
 ok(/Meilleur nCRPS que toutes les références dans les 8 configurations/.test(ev(`csdiVerdict()`)),'verdict CSDI calculé : '+ev(`csdiVerdict()`));ok(/1 jour/.test(ev(`tgVerdict()`)),'verdict TimeGrad calculé : '+ev(`tgVerdict()`).slice(0,150));
 ev(`ai.sub='md';render()`);ok(/convolutions dilatées/.test(ev(`$('#panel').textContent`))&&/attention temporelle/.test(ev(`$('#panel').textContent`))&&/21[  ]?526|21526/.test(ev(`$('#panel').textContent`).replace(/\s/g,'')),'cartes des modèles : architecture et nombre de paramètres');
 // --- débruitage pas à pas avec attention et GRU ---
 ev(`ai.sub='dz';dz.sec='rev';dz.mode='imp';dz.a='AAPL';dz.w=3;im.rate=.3;im.kind='random';im.seed=0;dz.steps=50;render()`);let t=Date.now();await ev(`dzRunRev()`);const tr=ev(`(()=>{const R=dz.rev,Dm=M.L*5,s0=R.traj[0],sl=R.traj[R.traj.length-1];let a=[],b=[];R.hd.forEach((rw,i)=>rw.forEach((hv,j)=>{if(!hv)return;const col=i*5+j,g=x=>{const v=[];for(let q=0;q<R.n;q++)v.push(x.xt[q*Dm+col]);const m=v.reduce((p,c)=>p+c)/v.length;return Math.sqrt(v.reduce((p,c)=>p+(c-m)**2,0)/(v.length-1))};a.push(g(s0));b.push(g(sl))}));return{len:R.traj.length,s0:a.reduce((p,c)=>p+c)/a.length,s1:b.reduce((p,c)=>p+c)/b.length}})()`);
 ok(tr.len==51&&tr.s0>.8&&tr.s0<1.25&&tr.s1<tr.s0,`CSDI attention : trajectoire de 50 étapes, dispersion ${tr.s0.toFixed(2)} → ${tr.s1.toFixed(2)} σ (${Date.now()-t} ms)`);ok(ev(`document.querySelectorAll('#d3 circle').length`)>20,'graphique du débruitage (attention)');
 ev(`dz.mode='fc';dz.rev=null;dz.step=0`);t=Date.now();await ev(`dzRunRev()`);const fr=ev(`(()=>{const R=dz.rev,K=5,k=R.k,sdv=x=>{const v=[];for(let q=0;q<R.n;q++)v.push(x.xt[q*K+k]);const m=v.reduce((a,b)=>a+b)/v.length;return Math.sqrt(v.reduce((a,b)=>a+(b-m)**2,0)/(v.length-1))};return[sdv(R.traj[0]),sdv(R.traj[R.traj.length-1])]})()`);ok(fr[0]>.85&&fr[0]<1.15&&fr[1]>.4&&fr[1]<1.5,`TimeGrad GRU : dispersion ${fr[0].toFixed(2)} → ${fr[1].toFixed(2)} σ (${Date.now()-t} ms)`);
 // --- échantillonnage accéléré avec attention ---
 const st=await ev(`(async()=>{const o={};for(const K of [50,10]){const r=await expRun(.3,'random',0,20,0,3,null,{steps:K});o[K]={ms:r.ms,n:r.met.find(m=>m.model=='csdi').ncrps}}return o})()`);
 ok(isFinite(st[10].n)&&st[10].n<1.2&&st[10].ms<st[50].ms/2,`10 étapes : nCRPS ${st[10].n.toFixed(3)} (50 étapes : ${st[50].n.toFixed(3)}), ${st[10].ms} ms contre ${st[50].ms} ms`);
 // --- prévision : calibration conforme et conditionnement (GRU) ---
 await ev(`(async()=>{ai.sub='fc';fc.t='AAPL';fc.h=5;fc.n=50;fc.src='dm';fc.cal=1;fc.o=null;await runFc()})()`);
 const cal=ev(`(()=>{const a=fcCalc();fc.cal=0;const b=fcCalc();fc.cal=1;return{f:Math.exp(MODELS.calib.delta[4][0]),r:a.qp.hi[5]/b.qp.hi[5],cov:MODELS.calib.cov_raw[0]}})()`);ok(Math.abs(cal.r-cal.f)<1e-9&&cal.cov>.8&&cal.cov<.9,`calibration conforme du GRU : bande élargie de exp(δ) = ${cal.f.toFixed(4)} ; couverture brute ${cal.cov}`);
 const idn=await ev(`(async()=>{const t=D.dates.length-1,a=await dzGen(t,3,40,11,null),b=await dzGen(t,3,40,11,{k:0,v:RA()[t-1][0]}),c=await dzGen(t,3,40,11,{k:0,v:RA()[t-1][0]+.05});let s=true,d=false;for(let i=0;i<a.length;i++){if(a[i]!==b[i])s=false;if(a[i]!==c[i])d=true}return{s,d}})()`);ok(idn.s&&idn.d,'conditionnement du GRU : contexte réel = mêmes scénarios, contexte modifié = scénarios différents');
 // --- assistant ---
 await ev(`asToggle()`);await ev(`asSend('Quels modèles sont utilisés ?')`);ok(/TimeGrad/.test(ev(`AS.msgs[AS.msgs.length-1].t`))&&/GRU/.test(ev(`AS.msgs[AS.msgs.length-1].t`)),'assistant : décrit l’architecture active (GRU)');ok(/TimeGrad et CSDI \(architectures fidèles\)|architectures fidèles/.test(ev(`ctx()`)),'contexte de l’assistant : architecture active');
 }
 if(part=='b'){
 // --- diagnostics (attention + GRU) ---
 ev(`ai.sub='dz';dz.sec='diag';im.n=20;im.steps=50;render()`);let t=Date.now();await ev(`dzDiagImp()`);const di=ev(`(()=>{const p=dz.diag.imp.pit;return{n:p.csdi.length,c9:pcov(p.csdi,.9),k9:pcov(p.knn_cal,.9),ok:p.csdi.every(v=>v>=0&&v<=1)}})()`);
 console.log('     diagnostic d’imputation :',Date.now()-t,'ms');ok(di.ok&&di.n>400&&di.c9>.65&&di.c9<.97&&di.k9>.78&&di.k9<.97,`PIT imputation : ${di.n} valeurs, couverture 90 % CSDI ${di.c9.toFixed(2)}, KNN calibré ${di.k9.toFixed(2)}`);ok(ev(`document.querySelectorAll('#d4a svg,#d4b svg,#d4c svg,#d5 svg').length`)==4,'graphiques PIT d’imputation');
 t=Date.now();await ev(`dzDiagFc()`);const df=ev(`JSON.parse(JSON.stringify({or:dz.diag.fc.or,n:dz.diag.fc.pit.dm.length,cd:pcov(dz.diag.fc.pit.dm,.9),cb:pcov(dz.diag.fc.pit.bs,.9),nd:dz.diag.fc.crps.dm.reduce((a,b)=>a+b)/dz.diag.fc.crps.dm.length}))`);
 console.log('     diagnostic de prévision :',Date.now()-t,'ms');ok(df.n==df.or*5&&df.cd>.7&&df.cd<.95,`PIT prévision (GRU) : couverture 90 % ${df.cd.toFixed(2)} (Python : 0,83), nCRPS ${df.nd.toFixed(2)} (Python : 0,75)`);ok(df.nd>.6&&df.nd<.95,'nCRPS du GRU cohérent avec Python');
 // --- étude étapes et échantillons ---
 ev(`dz.sec='etud';render()`);t=Date.now();await ev(`dzRunStudy()`);const e=ev(`JSON.parse(JSON.stringify(dz.etud))`);console.log('     étude :',Date.now()-t,'ms |',e.steps.map(s=>s.K+':'+s.ncrps.toFixed(3)).join(' '),'|',e.ns.map(s=>s.n+':'+s.ncrps.toFixed(3)).join(' '));
 ok(e.nS==20&&e.ns.length==4&&e.steps.every(s=>isFinite(s.ncrps)),'étude : tailles adaptées à l’attention (20 échantillons, 4 tailles)');ok(e.steps[0].ms>e.steps[3].ms*2,`moins d’étapes = plus rapide (${e.steps[0].ms} ms → ${e.steps[3].ms} ms)`);const e5=e.steps.filter(s=>s.K>=5);ok(e5.every(s=>s.ncrps<1.2),'échantillonnage accéléré stable de 50 à 5 étapes (attention)');
 }
 ok(errs.length==0,'aucune erreur JS '+errs.slice(0,3));process.exit()})().catch(e=>{console.log('TEST FAIL',e.stack.slice(0,700));process.exit(1)});
