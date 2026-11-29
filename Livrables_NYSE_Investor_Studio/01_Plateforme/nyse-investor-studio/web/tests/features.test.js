const {JSDOM,VirtualConsole}=require('jsdom'),fs=require('fs'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,'../index.html'),'utf8').replace(/<script src="[^"]+"><\/script>/,'');
const errs=[],vc=new VirtualConsole();vc.on('jsdomError',e=>{if(!/scrollTo/.test(e.message))errs.push(e.message.slice(0,200))});
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,url:'https://example.org/',beforeParse(w){try{w.localStorage.setItem('nis-arch','mlp')}catch(e){}}}),w=dom.window,ev=s=>w.eval(s),sl=ms=>new Promise(r=>setTimeout(r,ms));
let EXPECT_P=0.51485,EXP0=0,EXP100=0;const ok=(c,m)=>{console.log(c?'ok  ':'FAIL',m);if(!c)process.exitCode=1},near=(a,b,t=1e-6)=>Math.abs(a-b)<=t;
(async()=>{await sl(400);
 // ---- données et marchés ----
 ok(ev('D.T.length')==41&&ev('K5.length')==5,'41 titres, modèles toujours sur 5');ok(ev("SEC.XOM")=='Énergie'&&ev("NAME.GOOG").startsWith('Alphabet'),'secteurs et noms réels');
 w.location.hash='#markets';await sl(150);ok(ev(`document.querySelectorAll('#mkb tr').length`)==41,'41 lignes de marché');
 ev(`mk.q='apple';mkRows()`);ok(ev(`document.querySelectorAll('#mkb tr').length`)==1,'recherche "apple"');ev(`mk.q='';mk.sec='Santé';render()`);const sante=ev(`document.querySelectorAll('#mkb tr').length`);ok(sante>=4&&sante<41,'filtre secteur Santé : '+sante);ev(`mk.sec='';render()`);
 ok(near(ev(`rsi(Array.from({length:40},(_,i)=>100+i))[39]`),100,1e-9),'RSI = 100 sur série strictement croissante');ok(ev(`rsi(D.px.AAPL).filter(x=>x!=null).every(x=>x>=0&&x<=100)`),'RSI dans [0,100]');
 ok(ev(`macd(Array(60).fill(50)).m.every(x=>Math.abs(x)<1e-12)`),'MACD nul sur série constante');
 ok(ev(`(()=>{const c=D.px.MSFT.slice(0,60),b=boll(c);const i=40;return near(b.up[i]-b.mid[i],b.mid[i]-b.lo[i],1e-9)&&b.up[i]>b.lo[i]})()`.replace('near','((a,b,t)=>Math.abs(a-b)<=t)')),'Bollinger symétriques');
 ev(`mk.t='AAPL';mk.type='c';mk.bb=1;mk.m20=1;mk.rsi=1;mk.mcd=1;mk.cmp='MSFT';render()`);
 ok(ev(`document.querySelectorAll('#c2 path').length`)>=3,'chandeliers + MM20 + Bollinger');ok(ev(`document.querySelectorAll('#c11 svg').length&&document.querySelectorAll('#c12 svg').length&&document.querySelectorAll('#c13 svg').length`)>0,'panneaux RSI, MACD, comparaison');ok(/Corrélation/.test(ev(`$('#cmps').textContent`)),'statistiques de comparaison');
 ok(ev(`document.querySelectorAll('.ch .leg button').length`)>=8&&/Expliquer/.test(ev(`document.querySelector('.ch .leg').innerHTML`)),'boutons Expliquer et PNG');
 // ---- bouton Expliquer -> assistant ----
 await ev(`explain(document.querySelector('#c2 .leg button'))`);await sl(50);ok(ev('AS.open')&&/Explique-moi le graphique/.test(ev(`AS.msgs.map(m=>m.t).join(' ')`)),'« Expliquer » ouvre l’assistant avec la question');ev('asToggle()');
 // ---- backtest ----
 w.location.hash='#risk';await sl(150);ev(`rkSub='bt';render()`);ok(/Lancer le backtest/.test(ev(`$('#panel').textContent`)),'sous-page backtest');
 ev(`bt.cost=0;bt.freq=63;runBt()`);const r=ev(`JSON.parse(JSON.stringify({n:bt.res.S_.length,T:bt.res.T,i0:bt.res.i0,fin:bt.res.S_.map(s=>s.m.final),costs:bt.res.S_.map(s=>s.m.costs),turn:bt.res.S_.map(s=>s.m.turn),mdd:bt.res.S_.map(s=>s.m.mdd),L:bt.res.S_.map(s=>[s.r.vals.length,s.m.dd.length]),dates:bt.res.dates.length}))`);
 ok(r.n==4&&r.L.every(([a,b])=>a==r.dates&&b==r.dates),'4 stratégies, séries alignées sur les dates');
 const exp=ev(`(()=>{const T=bt.res.T,i0=bt.res.i0,i1=D.dates.length-1;return 10000*T.reduce((s,t)=>s+D.px[t][i1]/D.px[t][i0],0)/T.length})()`);ok(near(r.fin[0],exp,1e-6*exp),`acheter-conserver = calcul indépendant (${r.fin[0].toFixed(0)} $)`);
 ok(r.costs.every(c=>c==0)&&r.turn[0]==0,'coûts nuls quand coûts = 0 pb, rotation nulle pour acheter-conserver');ok(r.mdd.every(x=>x<=0&&x>-1),'drawdowns dans ]-100 %, 0]');
 ev(`bt.cost=50;runBt()`);const c50=ev(`bt.res.S_.map(s=>s.m.costs)`);ok(c50[0]==0&&c50[1]>0&&c50[3]>0,'coûts payés > 0 avec 50 pb (rééquilibrage), 0 sans rééquilibrage');
 ev(`bt.cap=.15;runBt()`);ok(/Plafond trop bas/.test(ev(`$('#toast').textContent`)),'plafond infaisable refusé avec message clair');ev(`bt.cap=1;runBt();render()`);ok(ev(`document.querySelectorAll('#c14 svg').length&&document.querySelectorAll('#c15 svg').length`)>0,'graphiques valeur et drawdown');
 ok(ev(`bt.res.S_[3].r.vals.every(v=>v>0)`),'variance minimale glissante : valeurs positives');
 // ---- risque avancé ----
 ev(`rkSub='adv';render()`);const rc=ev(`riskContrib().reduce((s,x)=>s+x.rc,0)`);ok(near(rc,1,1e-9),'parts de risque = 100 %');
 ev(`opt.cap=.4;advK='';frontier('#c16')`);const fr=ev(`JSON.parse(JSON.stringify({n:advF.pts.length,sums:advF.pts.map(p=>p.w.reduce((a,b)=>a+b)),mx:Math.max(...advF.pts.flatMap(p=>p.w)),sorted:advF.pts.every((p,i,a)=>!i||a[i-1].v<=p.v),r0:advF.pts[0].r,r1:advF.pts[23].r,mv:advF.sp[2].v,minv:Math.min(...advF.pts.map(p=>p.v))}))`);
 ok(fr.n==24&&fr.sums.every(s=>near(s,1,1e-6)),'frontière : 24 portefeuilles, poids = 100 %');ok(fr.mx<=.4+1e-6,'plafond de 40 % respecté (max '+fr.mx.toFixed(3)+')');ok(fr.sorted&&fr.r1>=fr.r0,'rendement croissant avec le risque');ok(fr.mv<=fr.minv+1e-3,'variance minimale ≤ risque de tous les points');
 ev(`opt.cap=1;adv.mcn=500;adv.mch=63;runMC();`);const mc=ev(`JSON.parse(JSON.stringify({ok:adv.mc.q.lo.every((x,i)=>x<=adv.mc.q.md[i]&&adv.mc.q.md[i]<=adv.mc.q.hi[i]),p0:adv.mc.paths[0][0]==adv.mc.V0,L:adv.mc.paths[0].length,s:adv.mc.stat}))`);
 ok(mc.ok&&mc.p0&&mc.L==64,'Monte Carlo : quantiles ordonnés, départ = valeur actuelle, 64 points');ok(mc.s.pneg>=0&&mc.s.pneg<=1&&mc.s.es<=mc.s.q05,'Monte Carlo : P(perte) valide, CVaR ≤ VaR');ok(ev(`document.querySelectorAll('#c17 svg').length&&document.querySelectorAll('#c18 svg').length`)>0,'graphiques Monte Carlo');
 const mc2=ev(`(()=>{const a=JSON.stringify(adv.mc.q.md.slice(0,5));adv.mc=null;runMC();return a==JSON.stringify(adv.mc.q.md.slice(0,5))})()`);ok(mc2,'Monte Carlo reproductible (graine fixe)');
 ok(near(ev('erfc(0)'),1,1e-6)&&near(ev('erfc(1.959964/Math.sqrt(2))'),.05,1e-4),'erfc exact (p = 5 % à 1,96 σ)');
 const vb=ev(`JSON.parse(JSON.stringify(varBt()?{N:varBt().N,x:varBt().x,rate:varBt().rate,p:varBt().p}:null))`);ok(vb&&vb.p>=0&&vb.p<=1&&vb.rate<.2&&vb.N>1000,`test de la VaR : ${vb.x}/${vb.N}, taux ${(vb.rate*100).toFixed(1)} %, p = ${vb.p.toFixed(3)}`);
 ok(vb.N==1509&&vb.x==70&&Math.abs(vb.p-EXPECT_P)<2e-3,'valeur p de Kupiec = scipy chi2.sf (indépendant) : '+vb.p.toFixed(4));
 ok(ev(`(()=>{const f=(N,x)=>{const ll=(k,q)=>(k?k*Math.log(q):0)+((N-k)?(N-k)*Math.log(1-q):0);return Math.min(1,erfc(Math.sqrt(Math.max(0,-2*(ll(x,.05)-ll(x,x/N)))/2)))};return [f(1000,0),f(1000,50),f(1000,100)]})()`).every((v,i)=>Math.abs(v-[EXP0,1,EXP100][i])<2e-3),'Kupiec : cas limites (0, attendu, 2× attendu)');ok(ev(`document.querySelectorAll('#c19 svg').length`)>0,'graphique du test de la VaR');
 // ---- calibration conforme ----
 w.location.hash='#forecasting';await sl(150);await ev(`(async()=>{ai.sub='fc';fc.t='AAPL';fc.h=5;fc.n=50;fc.src='dm';fc.cal=1;await runFc()})()`);
 const cal=ev(`(()=>{const a=fcCalc();fc.cal=0;const b=fcCalc();fc.cal=1;return {hiC:a.qp.hi[5],hiR:b.qp.hi[5],loC:a.qp.lo[5],loR:b.qp.lo[5],f:Math.exp(MODELS.calib.delta[4][0]),mdSame:a.qp.md[5]==b.qp.md[5],flag:!!a.cal}})()`);
 ok(cal.flag&&near(cal.hiC/cal.hiR,cal.f,1e-9)&&near(cal.loR/cal.loC,cal.f,1e-9),'bande élargie exactement de exp(δ) (J+5)');ok(cal.hiC>cal.hiR&&cal.loC<cal.loR&&cal.mdSame,'bande plus large, médiane inchangée');
 ok(ev(`MODELS.calib.cov_cal.every((c,i)=>c>MODELS.calib.cov_raw[i])&&MODELS.calib.cov_cal.every(c=>c<.9)`),'couverture améliorée mais < 90 % (affichée telle quelle)');ok(/calibrée \(conforme\)/.test(ev(`$('#panel').textContent`)),'bascule de calibration affichée');
 ev(`fc.t='PORT';fc.res=null;render()`);ev(`fc.t='AAPL'`);ev(`ai.sub='md';render()`);ok(/Calibration conforme des intervalles/.test(ev(`$('#panel').textContent`)),'tableau de calibration dans Modèles');
 // ---- portefeuilles modèles + hub ----
 w.location.hash='#portfolio';await sl(150);const n0=ev('Object.keys(S.port).length');ev(`preset('prudent')`);const pr=ev(`JSON.parse(JSON.stringify(H.map(h=>({t:h.t,v:h.q*last(D.px[h.t]),c:h.q*h.a}))))`),tv=pr.reduce((s,x)=>s+x.v,0),cost=pr.reduce((s,x)=>s+x.c,0);
 ok(ev('Object.keys(S.port).length')==n0+1&&pr.length>=6&&near(cost,10000,5),'portefeuille modèle prudent créé (capital investi ≈ 10 000 $)');ok(Math.max(...pr.map(x=>x.v/tv))<=.31,'poids ≤ 30 % (max '+(Math.max(...pr.map(x=>x.v/tv))*100).toFixed(1)+' %)');
 ev(`preset('dynamique')`);ok(ev('H.length')==9,'portefeuille modèle dynamique (9 titres)');ev(`wl('ZZ')`);ok(ev(`$('#panel').textContent`).includes('Portefeuilles modèles'),'barre des portefeuilles modèles');
 w.location.hash='#hub';await sl(150);ok(/41 titres/.test(ev(`$('#v-hub').textContent`))&&/Monte Carlo/.test(ev(`$('#v-hub').textContent`)),'page Espaces mise à jour');
 // ---- exports et PDF ----
 w.jspdf=require('jspdf');for(const k of ['bt','mc']){try{await ev(`ex('${k}')`);console.log('ok   export',k,'sans erreur')}catch(e){ok(false,'export '+k+' '+e)}}
 try{await ev(`pdf('bt')`);console.log('ok   pdf backtest généré sans erreur')}catch(e){ok(false,'pdf bt '+e)}
 ok(errs.length==0,'aucune erreur JS '+errs.slice(0,3));process.exit()})().catch(e=>{console.log('TEST FAIL',e.stack.slice(0,600));process.exit(1)});
