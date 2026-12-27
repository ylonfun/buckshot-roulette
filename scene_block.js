/* ============================================================
   像素赌桌 · 原生 Canvas 场景
   思路借自 Phaser / PixiJS 的 2D 游戏惯例（整数像素网格、逐帧动画、
   屏幕震动、粒子），但不引入任何框架与外部素材：全部程序化绘制。
   ============================================================ */
const Scene=(()=>{
  const cv=document.getElementById("scene");
  const ctx=cv?cv.getContext("2d"):null;
  if(!ctx) return {sync(){},shot(){},boot(){}};

  const CLR={human:"#8fd6b4",gen4:"#e2a44e",gen0:"#b98ae0",heu:"#86b8dc",rand:"#9aa0a8",ext:"#5fd0a8"};
  const BREAK=[3,4,5,6,2,1,0];   /* 先断四肢，再破躯干，最后爆头 */

  let W=0,H=0,U=5,dpr=1,VW=0,VH=0,cx=0,cy=0,rx=0,ry=0;
  let g=null,seatKinds=[],seatXY=[],names=[],hitAt=null,hitKick=[];
  let hover=-1,floats=[];
  let gun={x:0,y:0,tx:0,ty:0,dir:1};
  let dmgN=[],lastTurn=-1;
  let flash=0,tracer=null,sparks=[],decals=[],shake=0,winFx=0;
  let T=0,raf=0;

  const px=(x,y,w,h,c)=>{ctx.fillStyle=c;ctx.fillRect(Math.round(x),Math.round(y),Math.max(1,Math.round(w)),Math.max(1,Math.round(h)));};
  const txt=(s,x,y,size,col,align)=>{ctx.fillStyle=col;ctx.font=size+'px "JetBrains Mono","Noto Sans SC",monospace';
    ctx.textAlign=align||"center";ctx.textBaseline="alphabetic";ctx.fillText(s,x,y);};

  /* ---------- 尺寸 ---------- */
  function layout(){
    if(!cv.parentElement) return;
    const r=cv.parentElement.getBoundingClientRect();
    W=Math.max(300,r.width|0); H=Math.max(200,r.height|0);
    dpr=Math.min(2,window.devicePixelRatio||1);
    cv.width=Math.round(W*dpr); cv.height=Math.round(H*dpr);
    cv.style.width=W+"px"; cv.style.height=H+"px";
    /* 以高度定基准：竖屏时横向裁切，保证人物大小不缩水 */
    U=Math.max(2,Math.round(H/129.2));
    VH=H/U; VW=W/U;
    cx=VW*0.5; cy=VH*0.460; rx=VW*0.200; ry=VH*0.128;
    place();
  }
  function place(){
    const n=Math.max(2,seatKinds.length||2);
    seatXY=[];
    for(let i=0;i<n;i++){
      const a=Math.PI/2+i*Math.PI*2/n;
      const sa=Math.sin(a),ca=Math.cos(a);
      const k=VH<140?0.55+0.10*sa:0.735+0.115*sa;
      seatXY.push({
        x:cx+ca*(rx+20),
        y:cy+sa*ry+Math.max(0,sa)*16,
        a,k
      });
    }
    if(g&&g.turn>=0&&seatXY[g.turn]){gun.tx=seatXY[g.turn].x;gun.ty=seatXY[g.turn].y;}
  }

  /* ---------- 同步 ---------- */
  function sync(gm){
    if(!gm) return;
    g=gm;
    if(seatKinds.length!==g.n){
      seatKinds=seats.slice(0,g.n);
      names=seatKinds.map((k,i)=>showName(i));
      layout();
      gun.x=gun.tx;gun.y=gun.ty;
    }
    for(let i=0;i<g.n;i++){
      const dn=MAX_HP-g.hp[i];
      if(dmgN[i]===undefined) dmgN[i]=dn;
      dmgN[i]=dn;
    }
    if(g.turn!==lastTurn){
      lastTurn=g.turn;
      const s=seatXY[g.turn];
      if(s){gun.tx=s.x;gun.ty=s.y;}
      if(seatKinds[g.turn]==="human"&&!g.done) float(g.turn,"轮 到 你 了","#ffd68c",4.4);
    }
    if(g.done&&g.winner!==null){if(!winFx) winFx=performance.now();}else winFx=0;
  }

  /* ---------- 指针拾取 ---------- */
  const pick=function(px,py){
    if(!seatXY.length) return -1;
    const ux=px/U, uy=py/U;
    let best=-1,bd=1e9;
    for(let i=0;i<seatXY.length;i++){
      const s=seatXY[i],k=s.k;
      if(g&&g.hp&&g.hp[i]<=0) continue;
      const w=13.5*k, top=s.y-29.5*k, bot=s.y+3.5*k;
      if(ux>=s.x-w&&ux<=s.x+w&&uy>=top&&uy<=bot){
        const d=Math.abs(uy-(top+bot)/2);
        if(d<bd){bd=d;best=i;}
      }
    }
    return best;
  };
  const setHover=function(i){ hover=(i===undefined||i===null)?-1:i; };
  const float=function(p,str,col,size){
    const s=seatXY[p]; if(!s) return;
    floats.push({x:s.x,y:s.y-29*s.k,t:performance.now(),txt:str,col:col||"#ff7a52",size:size||5.4});
  };

  /* ---------- 开枪 ---------- */
  const isNear=s=>s&&s.a!==undefined&&Math.sin(s.a)>0.45;
  const spotOf=(s,t)=>t===undefined
    ? {x:s.x+(cx-s.x)*0.42,y:s.y+(cy-s.y)*0.42}
    : {x:s.x+(cx-s.x)*t,y:s.y+(cy-s.y)*t};
  const gunAnchor=p=>{
    const s=seatXY[p]||{x:cx,y:cy};
    const a=s.a-Math.PI/2;
    return {x:s.x+Math.cos(a)*24, y:s.y+(cy-s.y)*0.55};
  };

  function shot(ev){
    const p=ev.p==null?0:ev.p,t=ev.tgt==null?p:ev.tgt;
    const a=seatXY[p],b=seatXY[t];
    if(!a||!b) return;
    const ga=gunAnchor(p);
    const dir=b.x>=a.x?1:-1;
    const mx=ga.x+dir*7,my=ga.y-3;
    flash=performance.now();
    tracer={x1:mx,y1:my,x2:b.x,y2:b.y-10,dir,t:performance.now()};
    shake=performance.now();
    if(ev.dmg>0){
      const by=b.y-14*(b.k||0.7);
      hitAt={p:t,x:b.x,y:by,t:performance.now()};
      hitKick[t]=performance.now();
      for(let i=0;i<26;i++){
        const ang=Math.random()*Math.PI*2,sp=0.4+Math.random()*2.4;
        sparks.push({x:b.x+(Math.random()-0.5)*3,y:by+(Math.random()-0.5)*3,vx:Math.cos(ang)*sp,vy:Math.sin(ang)*sp-1.4,life:1,c:Math.random()<0.35?"#e8503a":"#8d1a12"});
      }
      const dx=b.x+(cx-b.x)*0.42,dy=b.y+(cy-b.y)*0.42;
      for(let i=0;i<5;i++) decals.push({x:dx+(Math.random()-0.5)*12,y:dy+(Math.random()-0.5)*6,r:0.8+Math.random()*1.8});
      if(decals.length>90) decals.splice(0,decals.length-90);
    }
  }

  /* ---------- 场景 ---------- */
  function drawRoom(){
    const horizon=cy-ry*1.55;
    px(0,0,VW,horizon,"#0f0907");
    for(let y=0;y<horizon;y+=7){
      const off=(y/7%2)*7;
      for(let x=-14;x<VW+14;x+=14){
        px(x+off,y,13,6,((x/14+y/7)%3<1)?"#170e0a":"#130b08");
      }
    }
    /* 墙裙 */
    px(0,horizon-6,VW,6,"#1b110c");
    px(0,horizon-6,VW,1,"#312014");
    /* 地面 */
    px(0,horizon,VW,VH-horizon,"#0b0605");
    for(let y=horizon;y<VH;y+=6) px(0,y,VW,1,"#100a07");
    /* 地毯 */
    ctx.fillStyle="#150b08";
    ctx.beginPath();ctx.ellipse(cx,cy+ry*1.55,rx*2.3,ry*1.7,0,0,7);ctx.fill();
    ctx.strokeStyle="rgba(190,140,64,.12)";ctx.lineWidth=1;
    ctx.beginPath();ctx.ellipse(cx,cy+ry*1.55,rx*2.12,ry*1.52,0,0,7);ctx.stroke();
    ctx.beginPath();ctx.ellipse(cx,cy+ry*1.55,rx*1.9,ry*1.3,0,0,7);ctx.stroke();
    /* 灯池 */
    const lg=ctx.createRadialGradient(cx,cy-ry*0.5,3,cx,cy+ry*0.3,Math.max(VW,VH)*0.46);
    lg.addColorStop(0,"rgba(255,186,104,.26)");
    lg.addColorStop(0.4,"rgba(226,150,70,.09)");
    lg.addColorStop(1,"rgba(0,0,0,0)");
    ctx.fillStyle=lg;ctx.fillRect(0,0,VW,VH);
    /* 灯锥 */
    ctx.fillStyle="rgba(255,190,110,.045)";
    const lpx=cx-rx*0.62;
    ctx.beginPath();ctx.moveTo(lpx-7,14);ctx.lineTo(lpx+7,14);ctx.lineTo(cx+ry*2.3,cy+ry*0.95);ctx.lineTo(cx-ry*2.3,cy+ry*0.95);ctx.closePath();ctx.fill();
    /* 吊灯 */
    const lx=cx-rx*0.62;
    px(lx-1,0,2,7,"#2a1e14");
    ctx.fillStyle="#3a2a1a";
    ctx.beginPath();ctx.moveTo(lx-3,7);ctx.lineTo(lx+3,7);ctx.lineTo(lx+7,14);ctx.lineTo(lx-7,14);ctx.closePath();ctx.fill();
    ctx.fillStyle="#5a4326";
    ctx.beginPath();ctx.moveTo(lx-3,7);ctx.lineTo(lx+3,7);ctx.lineTo(lx+4,9);ctx.lineTo(lx-4,9);ctx.closePath();ctx.fill();
    px(lx-6,13,13,1,"#ffdca6");
    px(lx-4,14,9,1,"rgba(255,210,150,.55)");
    /* 酒瓶架（两侧空墙） */
    const rack=(rxx,ryy)=>{
      px(rxx,ryy,26,2,"#31200f");
      for(let q=0;q<5;q++){
        const bw=3,bh=8-q%2*2;
        px(rxx+2+q*5,ryy-bh,bw,bh,"#20180f");
        px(rxx+2+q*5,ryy-bh+2,3,3,q%2?"#3d5544":"#4a3a22");
        px(rxx+2+q*5,ryy-bh,3,1,"#5a4a34");
      }
    };
    rack(cx-rx*1.9,horizon-10);
    rack(cx+rx*1.55,horizon-10);
    /* 地面杂物 */
    px(cx-rx*1.35,cy+ry*1.9,7,10,"#1a1512");px(cx-rx*1.35,cy+ry*1.9,7,1,"#2a201a");
    px(cx-rx*1.35+1,cy+ry*1.9+3,5,4,"#2f4a3c");
    px(cx+rx*1.42,cy+ry*1.72,10,7,"#20140d");px(cx+rx*1.42,cy+ry*1.72,10,1,"#34241a");
  }

  function drawChair(i){
    const s=seatXY[i];if(!s)return;
    const k=s.k;
    px(s.x-9*k,s.y-5*k,18*k,7*k,"#180f0b");
    px(s.x-9*k,s.y-5*k,18*k,1,"#33241a");
    px(s.x-9*k,s.y-5*k,1,13*k,"#241a14");px(s.x+8*k,s.y-5*k,1,13*k,"#241a14");
    /* 靠背（远端才有，遮挡感更对） */
    if(Math.sin(s.a)<0.9){
      const w=16*k;
      px(s.x-w/2,s.y-30*k,w,3*k,"#2a1c14");
      px(s.x-w/2,s.y-30*k,w,1,"#3d2a1c");
      px(s.x-w/2,s.y-30*k,2*k,10*k,"#241a14");
      px(s.x+w/2-2*k,s.y-30*k,2*k,10*k,"#241a14");
    }
  }

  function drawChar(i){
    const s=seatXY[i];if(!s)return;
    const k=s.k;
    const front=Math.sin(s.a)<0.55;
    const d=dmgN[i]||0;
    const dead=g&&g.hp[i]<=0;
    const acc=CLR[seatKinds[i]]||"#caa15a";
    const sk="#d6a97c",sk2="#b9875d",jk="#39404d",jk2="#2b313c",ha="#241f1c",tr="#232733";
    const kick=hitKick[i]?Math.max(0,1-(T-hitKick[i])/240):0;
    const bob=Math.round(Math.sin(T/620+i*1.7)*0.7)-Math.round(kick*5);
    const X=v=>s.x+v*k, Y=v=>s.y+(v+bob)*k, S=v=>Math.max(1,v*k);
    const has=p=>!(d>0&&BREAK.slice(0,Math.min(7,d)).includes(p));

    if(dead){
      px(s.x-9*k,s.y-6*k,S(19),S(6),"#2a1512");
      px(s.x-11*k,s.y-2*k,S(23),S(3),"#5e120d");
      px(s.x-3*k,s.y-8*k,S(7),S(4),"#3a1410");
      px(s.x-8*k,s.y-9*k,S(3),S(2),"#7e1d14");
      return;
    }
    /* 躯干 */
    if(has(1)||has(2)){
      const top=has(1)?Y(-19):Y(-12);
      const h=has(1)&&has(2)?18:(has(1)?9:6);
      px(X(-7),top,S(14),S(h),has(1)?jk:jk2);
      px(X(-7),top,S(14),1,acc);
      px(X(-7),top,S(1),S(h),"#4b5361");
      px(X(6),top,S(1),S(h),"#242a33");
      if(has(1)&&has(2)) px(X(-7),top+S(8),S(14),1,"#191d24");
      /* 领口 */
      px(X(-2),top,4,2,"#1e232b");
    } else {
      px(X(-4),Y(-9),S(8),S(5),"#5c1511");
      px(X(-3),Y(-4),1,S(4),"#6f1a13");
    }
    /* 手臂 */
    if(has(3)){px(X(-11),Y(-16),S(3),S(11),jk);px(X(-11),Y(-6),S(3),S(3),sk);}
    else {px(X(-9),Y(-14),S(2),S(3),"#5c1511");}
    if(has(4)){px(X(8),Y(-16),S(3),S(11),jk);px(X(8),Y(-6),S(3),S(3),sk);}
    else {px(X(8),Y(-14),S(2),S(3),"#5c1511");}
    /* 腿 */
    if(has(5)) px(X(-6),Y(-3),S(3),S(4),tr);
    if(has(6)) px(X(3),Y(-3),S(3),S(4),tr);
    /* 头 */
    if(has(0)){
      px(X(-5),Y(-26),S(10),S(9),sk);
      px(X(-6),Y(-25),S(12),S(2),ha);
      px(X(-5),Y(-26),S(10),S(2),ha);
      if(front){
        px(X(-3),Y(-20),S(2),S(2),"#1b1512");
        px(X(1),Y(-20),S(2),S(2),"#1b1512");
        if(d>=4) px(X(-2),Y(-17),S(5),1,"#7d2419");
      }else{
        px(X(-5),Y(-21),S(10),1,"#1b1512");
      }
    }
    /* 伤口滴血 */
    if(d>0){
      const f=Math.sin(T/240+i)*0.5+0.5;
      const bx=has(3)?X(-11):has(4)?X(9):X(-1);
      px(bx,Y(-12+f*4),1,S(2),"#8c1a12");
    }
  }

  function drawTable(){
    const eg=(a,b,c,d)=>ctx.fillStyle&&(ctx.beginPath(),ctx.ellipse(a,b,c,d,0,0,7),ctx.fill());
    /* 投影 */
    ctx.fillStyle="rgba(0,0,0,.55)";eg(cx,cy+3,rx*1.06,ry*1.12);
    /* 桌沿 */
    ctx.fillStyle="#1d1209";eg(cx,cy,rx,ry);
    ctx.fillStyle="#33200f";eg(cx,cy,rx*0.985,ry*0.985);
    /* 木纹 */
    ctx.save();ctx.beginPath();ctx.ellipse(cx,cy,rx-1,ry-1,0,0,7);ctx.clip();
    for(let i=-ry;i<ry;i+=3) px(cx-rx,cy+i,rx*2,1,i%9===0?"#472e18":"#3a2614");
    ctx.restore();
    /* 铜边 */
    ctx.strokeStyle="#8a6a2e";ctx.lineWidth=1;
    ctx.beginPath();ctx.ellipse(cx,cy,rx-0.4,ry-0.4,0,0,7);ctx.stroke();
    ctx.strokeStyle="rgba(230,190,110,.35)";
    ctx.beginPath();ctx.ellipse(cx,cy+0.6,rx-0.4,ry-0.4,0,0,7);ctx.stroke();
    /* 绿毡 */
    ctx.fillStyle="#12201a";eg(cx,cy,rx*0.80,ry*0.78);
    ctx.fillStyle="#18291f";eg(cx,cy,rx*0.765,ry*0.745);
    /* 毡面斜纹 */
    ctx.save();ctx.beginPath();ctx.ellipse(cx,cy,rx*0.76,ry*0.74,0,0,7);ctx.clip();
    for(let x=cx-rx;x<cx+rx;x+=4) px(x,cy-ry*0.8,1,ry*1.6,"rgba(255,255,255,.012)");
    ctx.restore();
    ctx.strokeStyle="rgba(210,170,90,.22)";ctx.lineWidth=1;
    ctx.beginPath();ctx.ellipse(cx,cy,rx*0.80,ry*0.78,0,0,7);ctx.stroke();
    /* 血渍 */
    decals.forEach(dc=>{
      ctx.fillStyle="rgba(120,16,10,.6)";
      ctx.beginPath();ctx.ellipse(dc.x,dc.y,dc.r,dc.r*0.62,0,0,7);ctx.fill();
      ctx.fillStyle="rgba(74,8,6,.5)";
      ctx.beginPath();ctx.ellipse(dc.x+dc.r*0.4,dc.y+dc.r*0.3,dc.r*0.5,dc.r*0.3,0,0,7);ctx.fill();
    });
  }

  function drawIcon(t,x,y){
    switch(t){
      case I_SAW: px(x,y+1,6,2,"#b9c0c9");px(x,y+3,6,1,"#88909b");px(x-1,y,2,4,"#7a4a24");break;
      case I_GLASS: px(x,y,4,4,"#cfe3ea");px(x+1,y+1,2,2,"#7fb7c9");px(x+4,y+4,2,2,"#7a4a24");break;
      case I_CIG: px(x,y+2,5,2,"#e8e2d4");px(x+4,y+2,2,2,"#d4552f");px(x,y-2,1,2,"#6a6a6a");px(x+2,y-3,1,2,"#6a6a6a");break;
      case I_BEER: px(x,y,4,6,"#c9ced6");px(x+1,y,1,3,"#8f959e");px(x+1,y+4,2,1,"#6f7580");break;
      case I_CUFF: px(x,y,3,3,"#9aa4b2");px(x+1,y+1,1,1,"#0f0c0a");px(x+3,y+1,3,3,"#9aa4b2");px(x+4,y+2,1,1,"#0f0c0a");break;
      case I_PHONE: px(x,y,4,6,"#2a2f38");px(x+1,y+1,2,3,"#6fd0e0");break;
      case I_INV: px(x,y,5,5,"#3a4048");px(x+2,y+1,1,2,"#e8c451");px(x+1,y+3,1,1,"#e8c451");px(x+3,y+2,1,2,"#e8c451");break;
      case I_PILL: px(x,y,4,5,"#8a6a3a");px(x+1,y+1,2,3,"#d8cfa8");px(x+1,y+2,2,1,"#b03325");break;
      case I_ADR: px(x,y+2,5,2,"#cfe0e8");px(x+5,y+2,2,1,"#9aa4b2");px(x+1,y+2,2,2,"#a12a1e");break;
      default: px(x,y,4,4,"#8a8f98");
    }
  }

  function drawItems(i){
    const s=seatXY[i];if(!s||!g)return;
    const arr=[];g.items[i].forEach((n,k)=>{for(let q=0;q<n;q++)arr.push(k);});
    if(!arr.length)return;
    const m=Math.min(arr.length,4);
    const sp=9, w=8, h=7;
    const frx=rx*0.76, fry=ry*0.74;
    const dx=Math.cos(s.a), dy=Math.sin(s.a);
    let ax=cx+dx*frx*0.60-Math.sin(s.a)*15;
    let ay=cy+dy*fry*0.62+Math.cos(s.a)*15*0.0;
    const half=m*sp/2+1;
    const hw=frx*Math.sqrt(Math.max(0.04,1-Math.pow((ay-cy)/fry,2)))-half;
    ax=Math.max(cx-hw,Math.min(cx+hw,ax));
    const x0=Math.round(ax-(m-1)*sp/2), y0=Math.round(ay-3);
    for(let q=0;q<m;q++){
      const x=x0+q*sp;
      px(x,y0,w,h,"rgba(6,4,3,.66)");
      px(x,y0,w,1,"#4b3a2a");
      px(x,y0+h-1,w,1,"rgba(0,0,0,.55)");
      ctx.save();ctx.translate(x+1.1,y0+0.6);ctx.scale(0.98,0.98);drawIcon(arr[q],0,0);ctx.restore();
    }
  }

  function drawGun(){
    if(!g||!seatXY.length)return;
    const p=g.turn>=0?g.turn:0;
    const rec=gunAnchor(p);
    gun.x+=(gun.tx-gun.x)*0.2; gun.y+=(gun.ty-gun.y)*0.2;
    const moving=Math.abs(gun.tx-gun.x)+Math.abs(gun.ty-gun.y)>0.8;
    const hop=moving?Math.abs(Math.sin(T/90))*3.2:Math.sin(T/520)*0.5;
    const x=Math.round(rec.x),y=Math.round(rec.y-hop);
    const dir=(cx-x)>=0?1:-1;
    const gl=ctx.createRadialGradient(x,y,1,x,y,13);
    gl.addColorStop(0,"rgba(255,196,120,.13)");gl.addColorStop(1,"rgba(255,196,120,0)");
    ctx.fillStyle=gl;ctx.beginPath();ctx.arc(x,y,13,0,7);ctx.fill();
    const L=19, x0=Math.round(x-L/2);
    const P=(dx,dy,w,h,c)=>px(dir>0?x0+dx:x0+L-dx-w,y+dy,w,h,c);
    P(0,0,4,4,"#3b2416");
    P(1,1,3,1,"#5a3a22");
    P(4,-1,4,5,"#8a5a30");
    P(5,0,2,2,"#c9a06a");
    P(8,-1,9,2,"#aab2be");
    P(8,0,9,1,"#6f7784");
    P(17,-1,1,2,"#7d848f");
    P(3,3,2,2,"#6b4425");
    P(12,-2,1,1,"#c2cad6");
    if(g.saw){P(12,-4,3,1,"#e2e8f0");P(12,-3,1,2,"#e2e8f0");}
    if(performance.now()-flash<110){
      const f=1-(performance.now()-flash)/110;
      const fx2=dir>0?x0+L+1:x0-1;
      ctx.fillStyle="rgba(255,206,120,"+(0.85*f)+")";
      ctx.beginPath();ctx.arc(fx2,y,f*6+3,0,7);ctx.fill();
      ctx.fillStyle="rgba(255,246,214,"+(0.95*f)+")";
      ctx.beginPath();ctx.arc(fx2,y,f*3+1.8,0,7);ctx.fill();
      px(dir>0?x0+L:fx2-4,y-1.5,4,3,"#fff8dc");
      if(f>0.4){px(dir>0?fx2+1:fx2-7,y-0.5,6,1,"rgba(255,236,190,.8)");}
    }
  }

  function drawFx(now){
    if(tracer&&now-tracer.t<240){
      const a=1-(now-tracer.t)/240;
      ctx.strokeStyle="rgba(255,214,140,"+(0.5*a)+")";ctx.lineWidth=1.5;
      ctx.beginPath();ctx.moveTo(tracer.x1,tracer.y1);ctx.lineTo(tracer.x2,tracer.y2);ctx.stroke();
      ctx.strokeStyle="rgba(255,248,220,"+(0.95*a)+")";ctx.lineWidth=0.9;
      ctx.beginPath();ctx.moveTo(tracer.x1,tracer.y1);ctx.lineTo(tracer.x2,tracer.y2);ctx.stroke();
    }
    /* 命中闪白 */
    if(hitAt&&now-hitAt.t<110){
      const f=1-(now-hitAt.t)/110;
      const g2=ctx.createRadialGradient(hitAt.x,hitAt.y,1,hitAt.x,hitAt.y,11);
      g2.addColorStop(0,"rgba(255,240,220,"+(0.75*f)+")");
      g2.addColorStop(0.5,"rgba(255,120,80,"+(0.35*f)+")");
      g2.addColorStop(1,"rgba(255,80,40,0)");
      ctx.fillStyle=g2;ctx.beginPath();ctx.arc(hitAt.x,hitAt.y,11,0,7);ctx.fill();
    }
    for(let i=sparks.length-1;i>=0;i--){
      const s=sparks[i];
      s.x+=s.vx;s.y+=s.vy;s.vy+=0.13;s.life-=0.035;
      if(s.life<=0){sparks.splice(i,1);continue;}
      ctx.globalAlpha=Math.max(0,s.life);
      px(s.x,s.y,1,1,s.c);
      ctx.globalAlpha=1;
    }
  }

  function drawHover(){
    if(hover<0||!seatXY[hover]||!g||g.done) return;
    const s=seatXY[hover],k=s.k;
    const w=9.6*k, top=s.y-19.5*k, bot=s.y+4.8*k;
    const pul=0.5+0.5*Math.sin(T/170);
    ctx.save();
    ctx.shadowColor="rgba(255,72,40,.9)";ctx.shadowBlur=9;
    ctx.strokeStyle="rgba(255,104,64,"+(0.62+0.32*pul)+")";ctx.lineWidth=1.6;
    const c=4.4;
    [[s.x-w,top,1,1],[s.x+w,top,-1,1],[s.x-w,bot,1,-1],[s.x+w,bot,-1,-1]].forEach(([x,y,sx,sy])=>{
      ctx.beginPath();ctx.moveTo(x+sx*c,y);ctx.lineTo(x,y);ctx.lineTo(x,y+sy*c);ctx.stroke();
    });
    ctx.shadowBlur=6;
    const ccx=s.x, ccy=s.y-7.2*k, r=2.2*k;
    ctx.strokeStyle="rgba(255,150,108,"+(0.45+0.35*pul)+")";ctx.lineWidth=1;
    ctx.beginPath();ctx.arc(ccx,ccy,r,0,7);ctx.stroke();
    const g0=1.2*k, g1=2.9*k;
    [[-1,0],[1,0],[0,-1],[0,1]].forEach(([dx,dy])=>{
      ctx.beginPath();
      ctx.moveTo(ccx+dx*(r+g0)-(dx?0:0), ccy+dy*(r+g0));
      ctx.lineTo(ccx+dx*(r+g1), ccy+dy*(r+g1));
      ctx.stroke();
    });
    ctx.beginPath();ctx.arc(ccx,ccy,0.9,0,7);ctx.fillStyle="rgba(255,120,80,"+(0.55+0.4*pul)+")";ctx.fill();
    ctx.restore();
  }

  function drawFloats(now){
    for(let i=floats.length-1;i>=0;i--){
      const f=floats[i];
      const age=(now-f.t)/950;
      if(age>=1){floats.splice(i,1);continue;}
      ctx.globalAlpha=Math.max(0,1-age*age);
      txt(f.txt,f.x,f.y-age*13,f.size*(1+0.3*Math.max(0,1-age*4)),f.col);
      ctx.globalAlpha=1;
    }
  }

  function drawHud(i){
    const s=seatXY[i];if(!s||!g)return;
    const k=s.k;
    const active=g.turn===i&&!g.done;
    const dead=g.hp[i]<=0;
    const d=dmgN[i]||0;
    const parts=[0,1,2,3,4,5,6].map(q=>!(d>0&&BREAK.slice(0,Math.min(7,d)).includes(q)));
    const headTop=s.y-27*k;
    const nr=isNear(s);
    const nm=names[i]||("P"+(i+1));
    const nc=dead?"#5b4a3d":(active?"#ffe9c4":"#c9b6a1");
    const tight=(headTop-13)<6;
    if(nr){ /* 近端：名牌贴在头侧 */ }
    else if(tight) txt(nm,s.x+16,headTop+2,4.6,nc,"left");
    else txt(nm,s.x,headTop-13,4.6,nc);
    const n=7,w=3,gap=1,total=n*w+(n-1)*gap;
    const bx=Math.round(nr?(s.x-total/2):(tight?(s.x+16):(s.x-total/2))),by=Math.round(nr?headTop-4:(tight?headTop+6:headTop-9));
    for(let q=0;q<n;q++) px(bx+q*(w+gap),by,w,2,parts[q]?(q===0?"#ff8b5e":"#d8452f"):"#3a1a16");
    if(active){
      const p=Math.sin(T/220)*0.5+0.5;
      ctx.strokeStyle="rgba(255,214,150,"+(0.22+p*0.3)+")";ctx.lineWidth=1;
      ctx.beginPath();ctx.ellipse(s.x,s.y+1,13*k,4*k,0,0,7);ctx.stroke();
      if(!nr){
        px(s.x-1,headTop-20,3,2,"#ffd68c");
        px(s.x-3,headTop-18,7,1,"#ffd68c");
        px(s.x-1,headTop-17,3,1,"#ffd68c");
      }
    }
    if(active&&seatKinds[i]!=="human"&&!g.done){
      const ph=Math.floor(T/240)%4;
      for(let q=0;q<3;q++){
        px(s.x-4.5+q*4.2,headTop-6,2,2,q<ph?"#e8c451":"rgba(255,255,255,.14)");
      }
    }
    if(g.cuffed[i]){
      px(s.x+11*k,s.y-22*k,4,2,"#9aa4b2");
      px(s.x+11*k,s.y-20*k,2,2,"#9aa4b2");
    }
    if(dead) txt("✕",s.x,s.y-10,8,"#7d2419");
  }

  function draw(now){
    ctx.setTransform(dpr*U,0,0,dpr*U,0,0);
    ctx.imageSmoothingEnabled=false;
    let ox=0,oy=0;
    if(now-shake<240){const f=1-(now-shake)/240;ox=(Math.random()-0.5)*3*f;oy=(Math.random()-0.5)*2*f;}
    ctx.translate(ox,oy);
    ctx.clearRect(-4,-4,VW+8,VH+8);
    drawRoom();
    const n=seatKinds.length;
    const far=[],near=[];
    for(let i=0;i<n;i++){
      if(!seatXY[i]) continue;
      (Math.sin(seatXY[i].a)<-0.05?far:near).push(i);
    }
    for(let i=0;i<n;i++) drawChair(i);
    far.forEach(drawChar);
    drawTable();
    near.forEach(drawChar);
    for(let i=0;i<n;i++) drawItems(i);
    drawGun();
    drawFx(now);
    drawHover();
    for(let i=0;i<n;i++) drawHud(i);
    drawFloats(now);
    const vg=ctx.createRadialGradient(cx,cy,Math.min(VW,VH)*0.35,cx,cy,Math.max(VW,VH)*0.62);
    vg.addColorStop(0,"rgba(0,0,0,0)");vg.addColorStop(1,"rgba(0,0,0,.55)");
    ctx.fillStyle=vg;ctx.fillRect(0,0,VW,VH);
    if(g&&g.done){
      ctx.fillStyle="rgba(4,2,2,.5)";ctx.fillRect(0,VH*0.33,VW,VH*0.17);
      txt("✦ "+(g.winner!=null?names[g.winner]:"")+" 活着离开 ✦",cx,VH*0.435,7,"#e8c451");
    }
  }

  function loop(t){
    raf=requestAnimationFrame(loop);
    T=t; draw(t);
  }

  layout();
  if(window.ResizeObserver) new ResizeObserver(()=>layout()).observe(cv.parentElement);
  window.addEventListener("resize",layout);
  cancelAnimationFrame(raf);
  raf=requestAnimationFrame(loop);

  return {sync,shot,layout,pick,setHover,float,dbg:()=>({U,VW,VH,cx,cy,rx,ry,seat:seatXY,hover})};
})();
