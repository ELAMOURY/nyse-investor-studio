/* ===== architectures : TimeGrad (GRU + convolutions dilatées) et CSDI (attention), ou variantes MLP ===== */
const ARCHS={mlp:{csdi:MODELS.csdi,tg:MODELS.tg,imp_rows:MODELS.imp_rows,fc:MODELS.fc,calib:MODELS.calib,logs:MODELS.logs,steps:Object.assign({},M.steps)},orig:MODELS.orig?{csdi:MODELS.orig.csdi,tg:MODELS.orig.tg,imp_rows:MODELS.orig.imp_rows,fc:MODELS.orig.fc,calib:MODELS.orig.calib,logs:MODELS.orig.logs,steps:MODELS.orig.steps}:null};
let ARCH='mlp',AN={};
const ANS={orig:{tg:'TimeGrad',cs:'CSDI',tgd:'encodeur récurrent GRU et réseau de bruit résiduel à convolutions dilatées',csd:'transformeur à attention temporelle puis inter-séries',tag:'des architectures fidèles à TimeGrad et CSDI, en taille réduite,',
  tgl:`Encodeur GRU (1 couche, 48 unités) sur ${M.P} jours, réseau de bruit résiduel à 4 couches de convolutions dilatées conditionné sur l’état du GRU et génération autorégressive, comme dans TimeGrad.`,csl:`Deux couches résiduelles avec transformeur d’attention temporelle puis d’attention entre séries (2 têtes), information annexe (temps, série, masque) et activation à porte, comme dans CSDI, sur fenêtres ${M.L} × 5.`,
  note:'Architectures fidèles à TimeGrad et CSDI, en taille réduite (16 canaux, peu de couches) : réimplémentées et entraînées ici, pas le code ni les poids des auteurs. Les variantes MLP simplifiées restent disponibles pour comparaison.',short:'architectures fidèles'},
 mlp:{tg:'TimeGrad simplifié',cs:'CSDI simplifié',tgd:'encodeur MLP à la place du RNN',csd:'débruiteur MLP, sans attention',tag:'des variantes simplifiées',
  tgl:`Encodeur MLP sur ${M.P} jours à la place du RNN de TimeGrad.`,csl:`Débruiteur MLP sur fenêtres ${M.L} × 5, sans attention temporelle ni inter-séries.`,
  note:'Ces modèles sont des variantes simplifiées (débruiteurs MLP), pas les architectures des articles TimeGrad et CSDI.',short:'variantes MLP'}};
function archInit(){let a=null;try{a=localStorage.getItem('nis-arch')}catch(e){}return a&&ARCHS[a]?a:(ARCHS.orig?'orig':'mlp')}
function setArch(a,keep){if(!ARCHS[a])return;ARCH=a;const A=ARCHS[a];MODELS.csdi=A.csdi;MODELS.tg=A.tg;MODELS.imp_rows=A.imp_rows;MODELS.fc=A.fc;MODELS.calib=A.calib;MODELS.logs=A.logs;M.steps=A.steps;AN=ANS[a];MN.csdi[0]=AN.cs;NETS=null;
 im.n=a=='orig'?20:50;if(!keep){fc.res=null;im.res=null;im.full=null;if(typeof dz!=='undefined'){dzStop();dz.rev=null;dz.diag={imp:null,fc:null};dz.etud=null;dz.cond.res=null}try{localStorage.setItem('nis-arch',a)}catch(e){}if(typeof render==='function'&&$('#panel'))render()}}
function archBar(){if(!ARCHS.orig)return '';const b=(k,n)=>`<button aria-pressed="${ARCH==k}" onclick="setArch('${k}')">${n}</button>`;return `<div class="card"><div class="pills"><span class="mut" style="align-self:center">Architecture des modèles :</span>${b('orig','TimeGrad et CSDI (architectures fidèles)')}${b('mlp','Variantes MLP simplifiées')}</div><p class="note">${AN.note} Les résultats, scores et diagnostics affichés suivent l’architecture choisie.</p></div>`}
function csdiVerdict(){const rows=[];for(const kind of ['random','block']){const A=bmAgg(kind,'ncrps','ALL');for(const r of [.1,.2,.3,.5]){const o=A[r];if(!o)continue;const best=Math.min(...['linear','linear_cal','knn','knn_cal'].map(k=>o[k].m));rows.push(best-o.csdi.m)}}const mn=Math.min(...rows),w=rows.filter(x=>x>0).length;
 return w==rows.length?`Meilleur nCRPS que toutes les références dans les ${rows.length} configurations moyennées sur les graines (écart minimal : ${fmt(mn,2)}).`:`Meilleur nCRPS que les références dans ${w} configurations sur ${rows.length}.`}
/* ---- moteurs d'inférence JAX -> JS ---- */
function mkParams(m){const P={};for(const k in m.params)P[k]=f32(m.params[k].data);return{kind:m.kind,cfg:m.cfg,P}}
const buildNet=m=>(m.kind=='attn'||m.kind=='gru')?mkParams(m):mkNet(m);
const _s=v=>1/(1+Math.exp(-v)),_silu=v=>v*_s(v),_lk=v=>v>0?v:.4*v,_gelu=v=>.5*v*(1+Math.tanh(.7978845608028654*(v+.044715*v*v*v)));
function mm(x,xo,S,din,W,b,dout,o,oo){const d4=din&~3;for(let s=0;s<S;s++){const xi=xo+s*din,oi=oo+s*dout;if(b)for(let j=0;j<dout;j++)o[oi+j]=b[j];else for(let j=0;j<dout;j++)o[oi+j]=0;let i=0;for(;i<d4;i+=4){const v0=x[xi+i],v1=x[xi+i+1],v2=x[xi+i+2],v3=x[xi+i+3],w0=i*dout,w1=w0+dout,w2=w1+dout,w3=w2+dout;for(let j=0;j<dout;j++)o[oi+j]+=v0*W[w0+j]+v1*W[w1+j]+v2*W[w2+j]+v3*W[w3+j]}for(;i<din;i++){const v=x[xi+i],wi=i*dout;for(let j=0;j<dout;j++)o[oi+j]+=v*W[wi+j]}}}
function lnorm(x,xo,S,C,g,b){for(let s=0;s<S;s++){const o=xo+s*C;let m=0;for(let c=0;c<C;c++)m+=x[o+c];m/=C;let v=0;for(let c=0;c<C;c++)v+=(x[o+c]-m)**2;v/=C;const r=1/Math.sqrt(v+1e-5);for(let c=0;c<C;c++)x[o+c]=(x[o+c]-m)*r*g[c]+b[c]}}
function transAll(P,q,y,n,mode,c){const L=M.L,K=5,C=c.C,nh=c.NH,FF=c.FF,dh=C/nh,Tn=n*L*K,S=mode=='t'?L:K,nSeq=mode=='t'?n*K:n*L,is=1/Math.sqrt(dh),qkv=new Float32Array(Tn*3*C),ao=new Float32Array(Tn*C),att=new Float32Array(S),f=new Float32Array(Tn*C),tok=new Int32Array(S);
 mm(y,0,Tn,C,P[q+'qkv_W'],P[q+'qkv_b'],3*C,qkv,0);
 for(let s=0;s<nSeq;s++){if(mode=='t'){const b=(s/K)|0,k=s%K;for(let j=0;j<S;j++)tok[j]=((b*L+j)*K+k)}else for(let j=0;j<S;j++)tok[j]=s*K+j;
  for(let h=0;h<nh;h++)for(let a=0;a<S;a++){const qo=tok[a]*3*C+h*dh;let mx=-1e30;for(let b2=0;b2<S;b2++){const ko=tok[b2]*3*C+C+h*dh;let v=0;for(let d=0;d<dh;d++)v+=qkv[qo+d]*qkv[ko+d];v*=is;att[b2]=v;if(v>mx)mx=v}let z=0;for(let b2=0;b2<S;b2++){att[b2]=Math.exp(att[b2]-mx);z+=att[b2]}
   const oo=tok[a]*C+h*dh;for(let d=0;d<dh;d++){let v=0;for(let b2=0;b2<S;b2++)v+=att[b2]*qkv[tok[b2]*3*C+2*C+h*dh+d];ao[oo+d]=v/z}}}
 mm(ao,0,Tn,C,P[q+'o_W'],P[q+'o_b'],C,f,0);for(let i=0;i<Tn*C;i++)y[i]+=f[i];lnorm(y,0,Tn,C,P[q+'n1g'],P[q+'n1b']);
 const f1=new Float32Array(Tn*FF);mm(y,0,Tn,C,P[q+'f1_W'],P[q+'f1_b'],FF,f1,0);for(let i=0;i<f1.length;i++)f1[i]=_gelu(f1[i]);mm(f1,0,Tn,FF,P[q+'f2_W'],P[q+'f2_b'],C,f,0);for(let i=0;i<Tn*C;i++)y[i]+=f[i];lnorm(y,0,Tn,C,P[q+'n2g'],P[q+'n2b'])}
let PEc=null;const timePE=L=>{if(PEc&&PEc.L==L)return PEc.v;const v=new Float32Array(L*16);for(let l=0;l<L;l++)for(let i=0;i<8;i++){const a=l/Math.pow(10000,2*i/16);v[l*16+2*i]=Math.sin(a);v[l*16+2*i+1]=Math.cos(a)}PEc={L,v};return v};
function attnEps(nt,x0,xt,hd,t,n){const P=nt.P,c=nt.cfg,L=M.L,K=5,C=c.C,E=c.E,NL=c.NL,FE=c.FE,Tn=n*L*K,te=temb(t),e1=new Float32Array(E),e2=new Float32Array(E),pe=timePE(L);
 mm(te,0,1,16,P.de_W1,P.de_b1,E,e1,0);for(let i=0;i<E;i++)e1[i]=_silu(e1[i]);mm(e1,0,1,E,P.de_W2,P.de_b2,E,e2,0);for(let i=0;i<E;i++)e2[i]=_silu(e2[i]);
 const h=new Float32Array(Tn*C),y=new Float32Array(Tn*C),skip=new Float32Array(Tn*C),m2=new Float32Array(Tn*2*C),z=new Float32Array(Tn*C),o2=new Float32Array(Tn*2*C),dp=new Float32Array(C),side=new Float32Array(L*K*2*C);
 for(let b=0;b<n;b++)for(let l=0;l<L;l++)for(let k=0;k<K;k++){const di=l*K+k,tok=((b*L+l)*K+k)*C,a=x0[di]*(1-hd[di]),bb=xt[b*L*K+di]*hd[di];for(let ch=0;ch<C;ch++){const v=a*P.in_W[ch]+bb*P.in_W[C+ch]+P.in_b[ch];h[tok+ch]=v>0?v:0}}
 for(let i=0;i<NL;i++){mm(e2,0,1,E,P[`l${i}_dW`],P[`l${i}_db`],C,dp,0);for(let q=0;q<Tn;q++)for(let ch=0;ch<C;ch++)y[q*C+ch]=h[q*C+ch]+dp[ch];
  transAll(P,`l${i}_t_`,y,n,'t',c);transAll(P,`l${i}_f_`,y,n,'f',c);
  const sW=P[`l${i}_sW`],sb=P[`l${i}_sb`];for(let l=0;l<L;l++)for(let k=0;k<K;k++){const o=(l*K+k)*2*C,obs=1-hd[l*K+k];for(let j=0;j<2*C;j++){let a=sb[j]+obs*sW[24*2*C+j];for(let d=0;d<16;d++)a+=pe[l*16+d]*sW[d*2*C+j];for(let d=0;d<FE;d++)a+=P.feat_emb[k*FE+d]*sW[(16+d)*2*C+j];side[o+j]=a}}
  mm(y,0,Tn,C,P[`l${i}_mW`],P[`l${i}_mb`],2*C,m2,0);
  for(let q=0;q<Tn;q++){const so=(q%(L*K))*2*C,mo=q*2*C,zo=q*C;for(let ch=0;ch<C;ch++)z[zo+ch]=_s(m2[mo+ch]+side[so+ch])*Math.tanh(m2[mo+C+ch]+side[so+C+ch])}
  mm(z,0,Tn,C,P[`l${i}_oW`],P[`l${i}_ob`],2*C,o2,0);
  for(let q=0;q<Tn;q++){const oo=q*2*C,s=q*C;for(let ch=0;ch<C;ch++){h[s+ch]=(h[s+ch]+o2[oo+ch])*Math.SQRT1_2;skip[s+ch]+=o2[oo+C+ch]}}}
 const is=1/Math.sqrt(NL),o1=new Float32Array(Tn*C),out=new Float32Array(Tn);for(let i=0;i<Tn*C;i++)skip[i]*=is;mm(skip,0,Tn,C,P.o1_W,P.o1_b,C,o1,0);
 for(let q=0;q<Tn;q++){let a=P.o2_b[0];for(let ch=0;ch<C;ch++){const v=o1[q*C+ch];a+=(v>0?v:0)*P.o2_W[ch]}out[q]=a}return out}
function gruEnc(nt,ctx,n){const P=nt.P,H=nt.cfg.H,K=5,Pn=M.P,out=new Float32Array(n*H),gx=new Float32Array(3*H),gh=new Float32Array(3*H);
 for(let s=0;s<n;s++){const h=out.subarray(s*H,(s+1)*H);for(let p=0;p<Pn;p++){const xo=(s*Pn+p)*K;mm(ctx,xo,1,K,P.gru_Wx,P.gru_bx,3*H,gx,0);mm(h,0,1,H,P.gru_Wh,P.gru_bh,3*H,gh,0);for(let u=0;u<H;u++){const r=_s(gx[u]+gh[u]),z=_s(gx[H+u]+gh[H+u]),nn=Math.tanh(gx[2*H+u]+r*gh[2*H+u]);h[u]=(1-z)*nn+z*h[u]}}}return out}
function tgEpsG(nt,x,h,t,n){const P=nt.P,c=nt.cfg,K=5,H=c.H,C=c.C,E=c.E,NL=c.NL,CU=c.CU,te=temb(t),e1=new Float32Array(E),e2=new Float32Array(E),out=new Float32Array(n*K);
 mm(te,0,1,16,P.de_W1,P.de_b1,E,e1,0);for(let i=0;i<E;i++)e1[i]=_silu(e1[i]);mm(e1,0,1,E,P.de_W2,P.de_b2,E,e2,0);for(let i=0;i<E;i++)e2[i]=_silu(e2[i]);
 const dps=[];for(let i=0;i<NL;i++){const d=new Float32Array(C);mm(e2,0,1,E,P[`l${i}_dW`],P[`l${i}_db`],C,d,0);dps.push(d)}
 const c1=new Float32Array(CU),cc=new Float32Array(K),xs=new Float32Array(K*C),ys=new Float32Array(K*C),yp=new Float32Array((K+4)*C),cv=new Float32Array(2*C),z=new Float32Array(C),oo=new Float32Array(2*C),skip=new Float32Array(K*C);
 for(let s=0;s<n;s++){mm(h,s*H,1,H,P.cu_W1,P.cu_b1,CU,c1,0);for(let i=0;i<CU;i++)c1[i]=_lk(c1[i]);mm(c1,0,1,CU,P.cu_W2,P.cu_b2,K,cc,0);for(let i=0;i<K;i++)cc[i]=_lk(cc[i]);
  for(let k=0;k<K;k++)for(let ch=0;ch<C;ch++)xs[k*C+ch]=_lk(x[s*K+k]*P.in_W[ch]+P.in_b[ch]);skip.fill(0);
  for(let i=0;i<NL;i++){const d=c.dil[i],kW=P[`l${i}_kW`],kb=P[`l${i}_kb`],cW=P[`l${i}_cW`],cb=P[`l${i}_cb`];for(let k=0;k<K;k++)for(let ch=0;ch<C;ch++)ys[k*C+ch]=xs[k*C+ch]+dps[i][ch];
   yp.fill(0);for(let k=0;k<K;k++)for(let ch=0;ch<C;ch++)yp[(k+d)*C+ch]=ys[k*C+ch];
   for(let k=0;k<K;k++){for(let j=0;j<2*C;j++)cv[j]=kb[j]+cc[k]*cW[j]+cb[j];for(let tp=0;tp<3;tp++){const po=(k+tp*d)*C;for(let a=0;a<C;a++){const v=yp[po+a];if(v===0)continue;const wo=(tp*C+a)*2*C;for(let j=0;j<2*C;j++)cv[j]+=v*kW[wo+j]}}
    for(let ch=0;ch<C;ch++)z[ch]=_s(cv[ch])*Math.tanh(cv[C+ch]);mm(z,0,1,C,P[`l${i}_oW`],P[`l${i}_ob`],2*C,oo,0);for(let ch=0;ch<C;ch++){xs[k*C+ch]=(xs[k*C+ch]+oo[ch])*Math.SQRT1_2;skip[k*C+ch]+=oo[C+ch]}}}
  for(let k=0;k<K;k++){for(let ch=0;ch<C;ch++)z[ch]=skip[k*C+ch]/Math.sqrt(NL);mm(z,0,1,C,P.sk_W,P.sk_b,C,cv,0);let a=P.out_b[0];for(let ch=0;ch<C;ch++)a+=_lk(cv[ch])*P.out_W[ch];out[s*K+k]=a}}return out}
function csdiModel(x0,h,n){const nt=nets().csdi;if(nt.kind=='attn')return{run:(x,t)=>attnEps(nt,x0,x,h,t,n)};const L=M.L,K=5,Dm=L*K,din=3*Dm+16;return{run:(x,t)=>{const inp=new Float32Array(n*din),te=temb(t);for(let s=0;s<n;s++){const o=s*din;for(let d=0;d<Dm;d++){inp[o+d]=x[s*Dm+d]*h[d];inp[o+Dm+d]=x0[d]*(1-h[d]);inp[o+2*Dm+d]=1-h[d]}inp.set(te,o+3*Dm)}return fwd(nt,inp,n)}}}
function tgModel(ctx,n){const nt=nets().tg;if(nt.kind=='gru'){const h=gruEnc(nt,ctx,n);return{run:(x,t)=>tgEpsG(nt,x,h,t,n)}}const K=5,P=M.P,din=K+P*K+16;return{run:(x,t)=>{const inp=new Float32Array(n*din),te=temb(t);for(let s=0;s<n;s++){const o=s*din;for(let k=0;k<K;k++)inp[o+k]=x[s*K+k];inp.set(ctx.subarray(s*P*K,(s+1)*P*K),o+K);inp.set(te,o+K+P*K)}return fwd(nt,inp,n)}}}

function tgVerdict(){const e=MODELS.fc,f=h=>{const a=e[h],m=a.timegrad_lite.ncrps,b=Math.min(a.bootstrap.ncrps,a.ewma_gaussian.ncrps),se=Math.max(a.timegrad_lite.se,a.bootstrap.se),d=m-b;return{m,b,txt:Math.abs(d)<=se?'à égalité statistique':d<0?'meilleur':'moins bon'}},a=f('1d'),b=f('5d');
 return `À 1 jour, nCRPS ${fmt(a.m,3)} contre ${fmt(a.b,3)} pour la meilleure des deux références simples (${a.txt}) ; à 5 jours, ${fmt(b.m,3)} contre ${fmt(b.b,3)} (${b.txt}). Couverture des intervalles à 90 % : ${pct(e.coverage90_1d.timegrad_lite,0)}.`}
