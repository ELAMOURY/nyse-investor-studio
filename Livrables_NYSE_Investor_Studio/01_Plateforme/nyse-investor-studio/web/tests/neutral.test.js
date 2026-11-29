const {JSDOM,VirtualConsole}=require('jsdom'),fs=require('fs'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,'../dist/index.html'),'utf8').replace(/<script src="[^"]+"><\/script>/,'');
const errs=[],vc=new VirtualConsole();vc.on('jsdomError',e=>{if(!/scrollTo/.test(e.message))errs.push(e.message.slice(0,200))});
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,url:'https://example.org/'}),w=dom.window,ev=s=>w.eval(s),sl=ms=>new Promise(r=>setTimeout(r,ms));
const ok=(c,m)=>{console.log(c?'ok  ':'FAIL',m);if(!c)process.exitCode=1};
const vis=()=>{const c=w.document.body.cloneNode(true);c.querySelectorAll('script,style').forEach(e=>e.remove());return c.textContent+' '+[...w.document.querySelectorAll('[title],[aria-label],[placeholder]')].map(e=>(e.title||'')+(e.getAttribute('aria-label')||'')+(e.placeholder||'')).join(' ')};
(async()=>{await sl(400);let all=vis(),n=0;
 for(const r of ['home','hub','portfolio','markets','forecasting','risk','reports']){w.location.hash='#'+r;await sl(150);all+=vis();n++}
 for(const s of ['fc','imp','dz','bm','md']){ev(`tab='ai';ai.sub='${s}';render()`);all+=vis()}
 for(const s of ['proc','rev','diag','etud','cond']){ev(`ai.sub='dz';dz.sec='${s}';render()`);all+=vis()}
 for(const k of ['ov','bt','adv']){ev(`tab='rk';rkSub='${k}';render()`);all+=vis()}
 ev(`tab='rp';render()`);all+=vis();
 await ev(`asToggle()`);for(const q of ['Résume mon portefeuille','Comment sont sauvegardées mes données ?','Quels modèles sont utilisés ?','Explique la VaR','blabla xyz','Ouvre la page marchés']){await ev(`asSend(${JSON.stringify(q)})`);all+=vis()}
 ok(!/claude/i.test(all),`aucune mention de « claude » dans le texte affiché (${n+13} vues et 6 questions à l’assistant)`);
 ok(!/claude\.ai/i.test(html.replace(/<script[\s\S]*?<\/script>/g,'')),'aucune mention hors scripts');
 ok(ev(`typeof claude`)=='undefined'&&ev(`ARCH`)=='orig'&&ev(`D.T.length`)==41,'fonctionne en mode autonome (41 titres, architectures fidèles)');
 ok(/stockage local/.test(vis())||/ce navigateur/.test(vis()),'texte de sauvegarde neutre présent');ok(errs.length==0,'aucune erreur JS '+errs.slice(0,2));process.exit()})().catch(e=>{console.log('TEST FAIL',e.stack.slice(0,400));process.exit(1)});
