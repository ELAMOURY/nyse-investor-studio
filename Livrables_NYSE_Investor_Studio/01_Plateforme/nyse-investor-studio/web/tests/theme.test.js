const {JSDOM,VirtualConsole}=require('jsdom'),fs=require('fs'),path=require('path');
const html=fs.readFileSync(path.join(__dirname,'../index.html'),'utf8').replace(/<script src="[^"]+"><\/script>/,'');
const errs=[],vc=new VirtualConsole();vc.on('jsdomError',e=>{if(!/scrollTo/.test(e.message))errs.push(e.message)});
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,url:'https://example.org/',beforeParse(w){try{w.localStorage.setItem('nis-arch','mlp')}catch(e){}}});const w=dom.window,r=document=>w.document;
const th=()=>w.document.documentElement.dataset.theme||'(système)',ok=(c,m)=>{console.log(c?'ok  ':'FAIL',m);if(!c)process.exitCode=1};
setTimeout(()=>{ok(!!w.document.getElementById('thm'),'bouton présent');ok(w.document.getElementById('thm').getAttribute('aria-pressed')=='true','état initial : sombre');
 w.document.getElementById('thm').click();ok(th()=='light','clic -> clair');ok(w.localStorage.getItem('nis-theme')=='light','choix mémorisé');ok(w.document.getElementById('thm').getAttribute('aria-pressed')=='false','aria-pressed mis à jour');
 w.document.getElementById('thm').click();ok(th()=='dark','clic -> sombre');
 w.location.hash='#risk';setTimeout(()=>{w.document.getElementById('thm').click();ok(th()=='light','bascule aussi sur une page interne');ok(errs.length==0,'aucune erreur JS '+errs.slice(0,2));process.exit()},250)},400);
