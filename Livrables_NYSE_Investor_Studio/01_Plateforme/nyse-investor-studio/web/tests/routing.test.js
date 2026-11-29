const {JSDOM,VirtualConsole}=require('jsdom'),fs=require('fs');
const html=fs.readFileSync(require('path').join(__dirname,'../index.html'),'utf8').replace(/<script src="[^"]+"><\/script>/,'');
const errs=[],vc=new VirtualConsole();vc.on('jsdomError',e=>errs.push(String(e.detail&&e.detail.stack||e.message).slice(0,300)));
const dom=new JSDOM(html,{runScripts:'dangerously',pretendToBeVisual:true,virtualConsole:vc,url:'https://example.org/',beforeParse(w){try{w.localStorage.setItem('nis-arch','mlp')}catch(e){}}});const w=dom.window,ev=s=>w.eval(s),sl=ms=>new Promise(r=>setTimeout(r,ms));
const vis=()=>ev(`[...document.querySelectorAll('.view')].filter(e=>!e.hidden).map(e=>e.id).join()`);
(async()=>{await sl(400);console.log('errors at boot',errs.length,errs.slice(0,2));
 console.log('home visible:',vis(),'| prev:',ev(`$('#h-prev').textContent.slice(0,110)`));
 console.log('stats:',ev(`$('#h-stats').textContent`));
 console.log('bento cards',ev(`document.querySelectorAll('#h-bento .bt').length`),'diff frames',ev(`document.querySelectorAll('#h-diff figure').length`),'proof bars',ev(`document.querySelectorAll('#h-proof .pbar').length`));
 const bad=ev(`document.getElementById('v-home').innerHTML`);console.log('home NaN/undefined:',/NaN|undefined|\[object/.test(bad));
 for(const r of ['hub','portfolio','markets','forecasting','risk','reports']){w.location.hash='#'+r;await sl(250);const t=ev(`$('#v-hub').hidden?($('#v-app').hidden?'':$('#a-head').textContent.replace(/\\s+/g,' ').slice(0,60)):$('#v-hub').textContent.replace(/\\s+/g,' ').slice(0,90)`);const h=ev(`(!$('#v-hub').hidden?$('#v-hub'):$('#v-app')).innerHTML`);console.log(r.padEnd(12),'view',vis(),'|',t,'| bad:',/NaN|undefined|\[object/.test(h),'| nav cta:',ev(`$('#ncta').textContent`),'| title:',ev('document.title'))}
 w.location.hash='#forecasting';await sl(200);ev(`ai.sub='md';render()`);console.log('md charts',ev(`document.querySelectorAll('#panel svg').length`));
 w.location.hash='#home';await sl(200);console.log('back home',vis());
 console.log('final errors',errs.length,errs.slice(0,3));process.exit(0)})();
