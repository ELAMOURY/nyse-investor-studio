const {JSDOM,VirtualConsole}=require('jsdom'),fs=require('fs'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,'../index.html'),'utf8').replace(/<script src="[^"]+"><\/script>/,'');
const sl=ms=>new Promise(r=>setTimeout(r,ms)),ok=(c,m)=>{console.log(c?'ok  ':'FAIL',m);if(!c)process.exitCode=1};
function mk(claude){const errs=[],vc=new VirtualConsole();vc.on('jsdomError',e=>{if(!/scrollTo/.test(e.message))errs.push(e.message)});
 const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,url:'https://example.org/',beforeParse(w){try{w.localStorage.setItem('nis-arch','mlp')}catch(e){}if(claude)w.claude=claude(w)}});return{w:dom.window,errs,ev:s=>dom.window.eval(s)}}
const last=w=>[...w.document.querySelectorAll('#as-m .as-b')].pop().textContent;
(async()=>{
 // A. hors claude.ai : réponses prédéfinies
 let t=mk(null);await sl(300);await t.ev('asToggle()');await sl(50);
 ok(!t.w.document.getElementById('as-p').hidden,'panneau ouvert');ok(/hors connexion/.test(t.w.document.getElementById('as-sub').textContent),'mode hors connexion annoncé');
 ok(t.w.document.querySelectorAll('#as-sg button').length==4,'suggestions affichées');
 await t.ev(`asSend('Résume mon portefeuille')`);ok(/Portefeuille « Portefeuille 1 » : 5 position/.test(last(t.w)),'résumé du portefeuille : '+last(t.w).slice(0,70));
 await t.ev(`asSend('Explique la VaR et la CVaR')`);ok(/VaR 1 j/.test(last(t.w)),'explication VaR + chiffres réels');
 await t.ev(`asSend('Pourquoi TimeGrad est expérimental ?')`);ok(/0,79/.test(last(t.w))&&/0,72/.test(last(t.w)),'honnêteté sur le modèle de prévision');
 await t.ev(`asSend('Ouvre la page risque')`);ok(t.w.location.hash=='#risk','navigation par le chat');
 await t.ev(`asSend('blabla')`);ok(/questions fréquentes/.test(last(t.w)),'repli sur question inconnue');
 await t.ev(`asSend('<img src=x onerror=alert(1)>')`);ok(!t.w.document.querySelector('#as-m img'),'entrée utilisateur échappée (pas de HTML injecté)');
 // B. avec Claude simulé
 const calls=[];let mode='ok';
 t=mk(w=>({use:async n=>n=='sample'?Object.assign(async(input,o)=>{calls.push({input,o});
   if(mode=='denied')throw{code:'not_granted',message:'x'};
   if(mode=='rate')throw{code:'rate_limited',message:'x'};
   if(mode=='abort')return new Promise((res,rej)=>o.signal.addEventListener('abort',()=>rej({code:'cancelled',message:'x'})));
   const st=o.tools.find(x=>x.name=='stress_test'),pm=o.tools.find(x=>x.name=='portfolio_metrics'),as=o.tools.find(x=>x.name=='asset_stats'),nv=o.tools.find(x=>x.name=='navigate');
   calls.tool={st:st.execute({broad_pct:-10}),pm:pm.execute({}),as:as.execute({ticker:'aapl'}),nv:nv.execute({page:'markets'})};let err=null;try{as.execute({ticker:'ZZZ'})}catch(e){err=e.message}calls.toolErr=err;
   o.onText({text:'Voici **la réponse**\n- point un\n- point deux',delta:''});return{text:'Voici **la réponse**\n- point un\n- point deux',truncated:false}},{json:async()=>({})}):null}));
 await sl(300);await t.ev('asToggle()');await sl(50);
 ok(/connecté/.test(t.w.document.getElementById('as-sub').textContent),'mode connecté détecté');
 await t.ev(`asSend('Que se passe-t-il si le marché baisse de 10 % ?')`);await sl(30);
 const c=calls[0];ok(c.input[0].role=='user'&&/assistant Studio/.test(c.input[0].content),'consignes envoyées en premier tour');
 ok(c.input[c.input.length-1].role=='user'&&/<contexte_actuel>/.test(c.input[c.input.length-1].content)&&/Page actuelle/.test(c.input[c.input.length-1].content),'contexte frais joint à la question');
 ok(c.input.every((x,i)=>i==0||x.role!=c.input[i-1].role),'rôles alternés');ok(c.o.cache===false&&c.o.modelTier=='quick','options : pas de cache, niveau rapide');
 ok(/Portefeuille « Portefeuille 1 »/.test(c.input[c.input.length-1].content),'portefeuille dans le contexte');
 ok(calls.tool.st.variation_pct<-9.9&&calls.tool.st.variation_pct>-10.1,'outil stress_test : '+calls.tool.st.variation_pct+' %');ok(calls.tool.pm.valeur>0,'outil portfolio_metrics');ok(calls.tool.as.titre=='AAPL','outil asset_stats');ok(/inconnu/.test(calls.toolErr),'outil : erreur claire sur titre inconnu');ok(t.w.location.hash=='#markets','outil navigate');
 const lb=[...t.w.document.querySelectorAll('#as-m .as-b')].pop();ok(lb.querySelectorAll('ul li').length==2&&/<b>la réponse<\/b>/.test(lb.innerHTML),'rendu liste et gras');
 await t.ev(`asSend('Et pour le titre AAPL seul ?')`);const c2=calls[1];ok(c2.input.length==5&&c2.input[3].role=='assistant'&&/la réponse/.test(c2.input[3].content)&&!/<contexte_actuel>/.test(c2.input[2].content),'historique conservé (sans contexte périmé) sur le 2e tour');
 mode='rate';await t.ev(`asSend('encore')`);ok(/Trop de requêtes/.test(last(t.w)),'rate_limited géré');
 mode='abort';const p=t.ev(`asSend('long')`);await sl(30);ok(t.w.document.getElementById('as-go').textContent=='Stop','bouton Stop pendant la réponse');await t.ev(`asSend()`);await p;await sl(20);ok(/interrompue/.test(last(t.w)),'annulation gérée');
 mode='denied';await t.ev(`asSend('Résume mon portefeuille')`);ok(/pas autorisé/.test(last(t.w))&&/Portefeuille « Portefeuille 1 »/.test(last(t.w)),'refus de consentement -> repli prédéfini');
 await t.ev('asToggle()');ok(t.w.document.getElementById('as-p').hidden,'fermeture');ok(t.errs.length==0,'aucune erreur JS '+t.errs.slice(0,2));process.exit()})().catch(e=>{console.log('TEST FAIL',e.stack.slice(0,500));process.exit(1)});
