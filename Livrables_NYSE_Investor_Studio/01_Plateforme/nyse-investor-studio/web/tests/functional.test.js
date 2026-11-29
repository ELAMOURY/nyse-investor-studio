const {JSDOM,VirtualConsole}=require('jsdom'),fs=require('fs');
const html=fs.readFileSync(require('path').join(__dirname,'../index.html'),'utf8').replace(/<script src="[^"]+"><\/script>/,'');
const errs=[],vc=new VirtualConsole();vc.on('jsdomError',e=>errs.push('JSDOM '+(e.detail&&e.detail.stack||e.message).slice(0,300)));vc.on('error',e=>errs.push('console.error '+String(e).slice(0,200)));
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,url:'https://example.org/',beforeParse(w){try{w.localStorage.setItem('nis-arch','mlp')}catch(e){}}});
const w=dom.window,ev=s=>w.eval(s);
(async()=>{
 await new Promise(r=>setTimeout(r,300));
 console.log('boot errors:',errs.length,errs.slice(0,3));
 for(const t of ['pf','mk','ai','rk','rp']){ev(`tab='${t}';render()`);const h=ev(`$('#panel').innerHTML`);console.log(t,h.length,/undefined|NaN|\[object/.test(h)?'BAD '+(h.match(/.{30}(undefined|NaN|\[object).{30}/)||[''])[0]:'ok')}
 for(const s of ['fc','imp','bm','md']){ev(`tab='ai';ai.sub='${s}';render()`);const h=ev(`$('#panel').innerHTML`);console.log('ai.'+s,h.length,/undefined|NaN|\[object/.test(h)?'BAD '+(h.match(/.{40}(undefined|NaN|\[object).{40}/)||[''])[0]:'ok')}
 // chart presence
 console.log('svg in md:',ev(`document.querySelectorAll('#panel svg').length`));
 // forward check vs numpy
 const x=ev(`(()=>{const nt=nets().csdi,x=new Float32Array(376).fill(0.1);return Array.from(fwd(nt,x,1).slice(0,5))})()`);console.log('csdi fwd',x.map(v=>+v.toFixed(5)));
 const y=ev(`(()=>{const nt=nets().tg,x=new Float32Array(121).fill(0.1);return Array.from(fwd(nt,x,1))})()`);console.log('tg fwd',y.map(v=>+v.toFixed(5)));
 // forecast
 console.time('fc');await ev(`(async()=>{fc.t='AAPL';fc.h=5;fc.n=100;fc.src='dm';await runFc()})()`);console.timeEnd('fc');
 console.log('fc stat',JSON.stringify(ev(`fcCalc().stat`)),'busy',ev('fc.busy'));
 ev(`tab='ai';ai.sub='fc';render()`);console.log('fan svg',ev(`document.querySelectorAll('#c4 svg').length`),ev(`document.querySelectorAll('#c5 svg').length`));
 await ev(`(async()=>{fc.t='PORT';fc.src='bs';fc.o=${w.eval('M.i_va')}+20;await runFc()})()`);console.log('port bs stat',JSON.stringify(ev(`fcCalc().stat`)),'act',ev(`!!fcCalc().act`));
 ev(`fc.rev=1;render()`);console.log('reveal ok',ev(`document.querySelectorAll('#c4 path[stroke-dasharray]').length`));
 // imputation lab + full experiment vs python
 console.time('imp');await ev(`(async()=>{im.rate=.3;im.kind='random';im.seed=0;im.n=50;await runIm()})()`);console.timeEnd('imp');
 console.log('imp met',JSON.stringify(ev(`im.res.met.map(m=>[m.model,+m.ncrps.toFixed(3)])`)));
 ev(`tab='ai';ai.sub='imp';render()`);console.log('imp chart',ev(`document.querySelectorAll('#c6 svg').length`),ev(`document.querySelectorAll('#c6 circle').length`));
 console.time('full');await ev(`(async()=>{im.rate=.3;im.kind='random';im.seed=0;im.n=30;await runFull()})()`);console.timeEnd('full');
 console.log('full met',JSON.stringify(ev(`im.full.met.map(m=>[m.model,+m.ncrps.toFixed(3)])`)));
 ev(`render()`);console.log('bm charts',ev(`document.querySelectorAll('#c7 rect').length`),ev(`document.querySelectorAll('#c8 path').length`));
 // optimisation cap
 ev(`tab='rk';opt.m='mv0';opt.cap=.3;render()`);const o=ev(`$('#panel').textContent.match(/Poids cible[\\s\\S]{0,400}/)[0]`);console.log(o.replace(/\s+/g,' ').slice(0,260));
 ev(`opt.cap=.1;render()`);console.log('cap infeasible:',/Plafond trop bas/.test(ev(`$('#panel').innerHTML`)));
 // portfolios
 ev(`tab='pf';$('#pn')&&0;render()`);ev(`document.querySelector('#pn').value='Test';newP()`);console.log('ports',ev(`Object.keys(S.port)`),'H',ev(`H.length`));
 await new Promise(r=>setTimeout(r,900));console.log('saved local',!!w.localStorage.getItem('nis'));
 w.jspdf=require('jspdf');ev(`fc.res&&0`);for(const k of ['pf','rk','fc','imp','bm']){try{await ev(`pdf('${k}')`);console.log('pdf',k,'ok')}catch(e){console.log('pdf',k,'FAIL',String(e.stack).slice(0,300))}}
 console.log('toast:',ev(`$('#toast')&&$('#toast').textContent`));
 console.log('final errors',errs.length,errs.slice(0,4));process.exit(0)})().catch(e=>{console.log('TEST FAIL',e.stack.slice(0,600));process.exit(1)});
