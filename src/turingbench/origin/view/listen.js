"use strict";
(() => {
  const el=id=>document.getElementById(id);
  const meta=JSON.parse(el("meta").textContent);
  const panels={bach:"历史曲谱",ks:"KS_Chorus · 首批",extension:"KS_Chorus · 扩展",coco:"Coconet"};
  const groupTags={string:"弦乐",brass:"铜管",woodwind:"木管",random:"随机配器"};
  const partNames=["女高","女低","男高","男低"], colors=["#0b7168","#32579b","#91559e","#a14c18"];
  const SAMPLE_RATE=24000, UNIT=.125, DURATION=12;
  const state={rows:[],by:{},order:{},page:1,samples:[],guess:null,index:0,active:null,inspect:null,
    own:false,loaded:false,voices:[true,true,true,true],flag:0,cursor:0,request:0};
  const pct=p=>(p*100).toFixed(1)+"%";
  const signed=x=>(x>0?"+":"")+x.toFixed(3);
  const show=(id,on)=>{el(id).hidden=!on;};
  const press=(id,on)=>el(id).setAttribute("aria-pressed",String(on));
  const label=(id,s)=>{el(id).textContent=s;};
  function message(s) {label("status",s);show("status",Boolean(s));}
  function item(tag,text,cls,parent) {
    const element=document.createElement(tag);
    if(text!==null) element.textContent=text;
    if(cls) element.className=cls;
    if(parent) parent.append(element);
    return element;
  }
  function seeded(seed) {
    let v=seed|0;
    return () => {
      v=(Math.imul(v,1664525)+1013904223)>>>0;
      return v/4294967296;
    };
  }
  function order(rows,rng) {
    const group=rows.slice();
    for(let i=group.length-1;i>0;i--) {
      const k=Math.floor(rng()*(i+1)); [group[k],group[i]]=[group[i],group[k]];
    }
    return group;
  }
  async function unpack() {
    if(typeof DecompressionStream==="undefined") throw new Error("请用支持 gzip 解压的新版浏览器打开。");
    const raw=Uint8Array.from(atob(el("archive").textContent),x=>x.charCodeAt(0));
    const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
    const text=await new Response(stream).text();
    state.rows=text.trim().split("\n").map(s=>JSON.parse(s));
    if(state.rows.length!==meta.size) throw new Error("曲库大小不符，请重新下载原文件。");
    const rng=seeded(374905);
    for(const key of meta.panels) {
      state.by[key]=order(state.rows.filter(r=>r[0].startsWith(key+"-")),rng);
      state.order[key]=state.by[key].map(()=>rng()<.5);
    }
    state.loaded=true;
  }

  // Fixed envelope and timbre for every voice and both origins. One sustained note per run.
  const waveCache=new Map();
  function oscillator(pitch) {
    if(!waveCache.has(pitch)) {
      const period=440*Math.pow(2,(pitch-69)/12)/SAMPLE_RATE;
      const size=4096, shape=new Float32Array(size);
      for(let i=0;i<size;i++) {
        const a=2*Math.PI*i/size;
        shape[i]=Math.sin(a)+.28*Math.sin(2*a)+.15*Math.sin(3*a)+.055*Math.sin(4*a);
      }
      waveCache.set(pitch,{shape,period:period*size});
    }
    return waveCache.get(pitch);
  }
  function render(voices,enabled) {
    const data=new Float32Array(SAMPLE_RATE*DURATION);
    for(let k=0;k<4;k++) if(enabled[k]) {
      const notes=voices[k];
      for(let t=0;t<96;) {
        const pitch=notes[t], start=t;
        while(t<96 && notes[t]===pitch)t++;
        const {shape,period}=oscillator(pitch);
        const offset=start*UNIT*SAMPLE_RATE, count=(t-start)*UNIT*SAMPLE_RATE;
        let pos=0;
        for(let i=0;i<count;i++) {
          const env=Math.min(1,i/264,(count-1-i)/600);
          data[offset+i]+=.145*env*(.65+.35/(1+i/5200))*shape[(pos|0)&4095];
          pos+=period;
        }
      }
    }
    return data;
  }
  let audio=null, sound=null, animation=0, token=0;
  function now() {
    if(!sound)return state.cursor;
    return Math.max(sound.start,Math.min(sound.end,sound.start+audio.currentTime-sound.started));
  }
  function point(id,value) {el(id).style.left=(Math.max(0,Math.min(1,value/DURATION))*100)+"%";}
  function showClock(t) {
    point("needle",t);
    el("seek").value=String(Math.min(95,Math.floor(t/UNIT)));
    label("clock",t.toFixed(1)+" / 12.0 秒");
  }
  function tick() {
    if(!sound)return;
    const t=now();
    if(sound.detail)showClock(t);
    else point("line-"+sound.which,t);
    animation=requestAnimationFrame(tick);
  }
  function stop(pause=false) {
    token++;
    cancelAnimationFrame(animation);
    if(!sound)return;
    const {detail,which,source}=sound;
    if(detail) {
      state.cursor=pause?now():0;
      showClock(state.cursor);
      label("play",pause?"继续播放":"播放");
    } else {
      if(el("track-"+which)) {
        label("track-"+which,"▶ 播放 "+(which?"B":"A"));
        point("line-"+which,0);
      }
    }
    source.onended=null;
    try{source.stop();}catch{}
    source.disconnect();
    sound=null;
  }
  async function play(which,detail,start=0,end=DURATION,force=false) {
    if(!force && sound && sound.which===which && sound.detail===detail){stop(true);return;}
    stop();
    const ownToken=token;
    try {
      if(!audio) audio=new AudioContext();
      if(audio.state!=="running") await audio.resume();
      if(ownToken!==token)return;
      const music=detail?state.inspect:state.samples[which];
      const data=detail?render(music.voices,state.voices):music.audio;
      const buffer=audio.createBuffer(1,data.length,SAMPLE_RATE);
      buffer.copyToChannel(data,0);
      const source=audio.createBufferSource();
      source.buffer=buffer;
      const volume=audio.createGain();
      source.connect(volume).connect(audio.destination);
      const started=audio.currentTime+.025;
      const fade=Math.min(.012,(end-start)/4);
      volume.gain.setValueAtTime(0,started);
      volume.gain.linearRampToValueAtTime(1,started+fade);
      volume.gain.setValueAtTime(1,started+end-start-fade);
      volume.gain.linearRampToValueAtTime(0,started+end-start);
      sound={source,detail,which,start,end,started};
      source.onended=()=>{if(ownToken===token)stop();};
      source.start(started,start,end-start);
      if(detail)label("play","暂停");else label("track-"+which,"■ 停止");
      tick();
    } catch {stop();message("此浏览器未能播放。请检查媒体权限，仍可查看谱面与读数。");}
  }
  function wave(canvas,points,ink) {
    const g=canvas.getContext("2d"),w=canvas.width,h=canvas.height;
    g.clearRect(0,0,w,h);
    g.fillStyle="#e2e9e4";
    for(let k=1;k<6;k++)g.fillRect(w*k/6,0,2,h);
    g.fillStyle=ink;
    const step=6;
    for(let x=0;x<w;x+=step) {
      const stop=Math.floor((x+step)/w*points.length);
      let peak=0;
      for(let i=Math.floor(x/w*points.length);i<stop;i++)peak=Math.max(peak,Math.abs(points[i]));
      const radius=Math.max(2,.85*peak*h);
      g.fillRect(x,h/2-radius,3.5,radius*2);
    }
  }
  function drawPiano() {
    const voices=state.inspect.voices, flags=state.active.flags;
    const canvas=el("piano"), g=canvas.getContext("2d");
    const w=canvas.width,h=canvas.height;
    const low=Math.min(...voices.map(v=>Math.min(...v)))-2, high=Math.max(...voices.map(v=>Math.max(...v)))+2;
    const dx=w/96,dy=h/(high-low+1);
    const y=p=>(high-p)*dy;
    g.clearRect(0,0,w,h);
    for(let p=low;p<=high;p++) {
      if([1,3,6,8,10].includes(p%12)) {g.fillStyle="#e8ebe54d";g.fillRect(0,y(p),w,dy);}
      if(p%12===0){g.fillStyle="#d3dad3";g.fillRect(0,y(p)+dy, w,1.4);}
    }
    for(let t=0;t<96;t+=4) {
      g.fillStyle=t%16?"#dbe1db":"#acbbb0";
      g.fillRect(t*dx,0,t%16?1:2,h);
    }
    flags.forEach(([t],i)=>{g.fillStyle=i===state.flag?"#e29c5561":"#d784462b";g.fillRect((t-1)*dx,0,2*dx,h);});
    voices.forEach((track,i)=>{
      g.fillStyle=colors[i];
      g.globalAlpha=state.voices[i]?.94:.11;
      for(let t=0;t<96;) {
        const p=track[t],first=t;
        while(t<96 && p===track[t])t++;
        g.fillRect(first*dx+1,y(p)+.5,(t-first)*dx-2,Math.max(3.5,dy-.8));
      }
      g.globalAlpha=1;
    });
    if(flags.length) {
      const [t,i,j]=flags[state.flag];
      g.strokeStyle="#a44823";g.lineWidth=3;
      for(const k of [i,j])for(const slot of [t-1,t]) g.strokeRect(slot*dx-1,y(voices[k][slot])-2,dx+2,dy+4);
    }
  }

  function motionInfo() {
    const flags=state.active.flags;
    show("back",flags.length>1);show("forward",flags.length>1);show("sample",flags.length>0);
    if(flags.length) {
      const [time,i,j,interval]=flags[state.flag];
      const first=state.inspect.voices[i], second=state.inspect.voices[j];
      const desc=k=>partNames[k]+" "+state.inspect.voices[k][time-1]+" → "+state.inspect.voices[k][time];
      const motion=interval ? "平行五度类" : "平行同度或八度类";
      label("motion","第 "+(state.flag+1)+" / "+flags.length+" 处　"+motion+" · "+(time*UNIT).toFixed(3)+" 秒");
      const annotation=meta.markings.find(m=>m.id===state.inspect.key && time===m.slot);
      const note=annotation?.fermata ? " 核对原谱可见，这里紧接四声部共同延长记号"+(annotation.section?"，还跨过段落边界":"")+"。请连同前一句听。" : "";
      label("notes",desc(i)+"，"+desc(j)+"。相隔 "+Math.abs(first[time]-second[time])+" 半音。高亮框标出移动前后。"+note);
    } else {
      label("motion","本片段未标出同向平移的纯五度、同度或八度");
      label("notes","这项线索单独出现或缺失都不足以判断来源。");
    }
    drawPiano();
  }
  function updatePart() {
    const controls=el("voices");controls.replaceChildren();
    state.voices.forEach((on,i)=>{
      const b=item("button",partNames[i],null,controls);
      b.style.setProperty("--voice",colors[i]);
      b.setAttribute("aria-pressed",String(on));
      b.setAttribute("aria-label","播放"+partNames[i]);
      b.onclick=()=>{
        if (state.voices.filter(Boolean).length===1 && state.voices[i]) return;
        const resume=sound?.detail && sound.end===DURATION;
        stop(true);
        state.voices[i]=!state.voices[i];
        b.setAttribute("aria-pressed",String(state.voices[i]));
        drawPiano();
        if(resume)play(state.index,true,Math.min(state.cursor,DURATION-UNIT));
      };
    });
  }
  function valueOf(i) {
    const [n,d]=state.active.counts[i];
    if(i===6)return n+" 半音";
    return d ? (100*n/d).toFixed(2)+"%" : "无机会";
  }
  function showModel(parent,name,result,i) {
    const card=item("div",null,"model",parent);
    const heading=item("div",null,"line",card);
    item("span",name+" 对照","name",heading);
    item("strong",pct(result.score),null,heading);
    const bar=item("div",null,"trackline",card);item("i",null,null,bar).style.left=100*result.score+"%";
    for(const sign of [1,-1]) {
      const p=item("p",null,null,card);
      item("b",sign===1?"推向生成侧　":"推向历史侧　",sign===1?"plus":null,p);
      const order=result.terms.map((n,i)=>[n,i]).filter(([n])=>sign*n>0).sort((a,b)=>Math.abs(b[0])-Math.abs(a[0]));
      if(!order.length){p.append("未找到该方向的贡献。");continue;}
      const [weight,j]=order[0];
      const train=state.active.folds.length ? [meta.models[meta.trained[i]][state.active.folds[0]]] : meta.models[meta.trained[i]];
      const average=train.reduce((a,m)=>a+m.mean[j],0)/train.length;
      const text=j===6 ? average.toFixed(1)+" 半音" : (average*100).toFixed(2)+"%";
      p.append(meta.labels[j]+" "+valueOf(j)+"，训练均值 "+text+"，贡献 "+signed(weight)+"。");
    }
  }
  function sourceNote(music) {
    if (!music.key) return "本机 MIDI";
    const source=music.key.split("-")[0];
    const panel=panels[source];
    return (source==="bach"?panel:"生成曲 · "+panel)+"　"+music.key;
  }
  function detail(which) {
    stop();
    state.index=which;
    state.cursor=0;state.flag=0;state.voices=[true,true,true,true];
    const score=state.inspect=state.samples[which];
    const info=state.active=FourParts.describe(score,meta,state.rows);
    show("detail",true);show("which",!state.own);
    label("score-title",state.own?"本机谱面复核":(which===0?"A":"B")+" 段 · 谱面复核");
    label("title",score.key?sourceNote(score):score.file);
    press("first",which===0);press("second",which===1);
    label("play","播放");
    const timing="截取位置从全曲第 "+(score.start/4+1)+" 拍起，共 24 拍。";
    const votes=score.votes;
    const context=votes?"原试验中有 "+votes[1]+" / "+votes[0]+" 票认出整首为生成曲。":
      score.section?"原档案配器为"+groupTags[score.section]+"。此处统一使用合成音。":"可切换不同声部，分别听它们怎样移动。";
    label("description",timing+context);
    updatePart();motionInfo();showClock(0);
    const parent=el("models");parent.replaceChildren();
    info.comparisons.forEach((result,i)=>showModel(parent,meta.names[i],result,i));
    const total=info.counts[0];
    label("judgment",info.label+"。片段中共有 "+total[1]+" 次双声部同时换音，标出 "+total[0]+" 处平行进行。");
    const provenance=!info.comparisons.length ? "已停用两套分数。" :
      info.folds.length===1 ? "采用第 "+(info.folds[0]+1)+" 折的留出评分器。" : "这段旋律未匹配到已知组，使用五折参数计算平均对数几率。";
    const auc=key=>meta.ranking[key].toFixed(3);
    label("validation",provenance+" Coconet 对照在同来源留出集的 AUC 为 "+auc("coco-coco")+"，换到首批 KS_Chorus 后为 "+auc("coco-ks")+"。");
    const body=el("numbers");body.replaceChildren();
    const format=values=>values.length?values.map(signed):["—","—"];
    for(let i=0;i<=8;i++) {
      const line=item("tr",null,null,body);
      const counts=i===8||i===6?"—":info.counts[i].join(" / ");
      const cells=[i<8?meta.labels[i]:"截距",counts,i<8?valueOf(i):"—",...format(info.comparisons.map(r=>i===8?r.intercept:r.terms[i]))];
      cells.forEach(x=>item("td",x,null,line));
    }
  }
  function reveal(guess,focus) {
    state.guess=guess;
    const correct=state.samples.findIndex(s=>!s.key.startsWith("bach-"));
    const answer=correct?"B":"A";
    const mark=guess===null?"已揭晓。":guess===correct?"选对了。":"这次选中了历史曲。";
    label("result",mark+answer+" 来自 "+panels[el("source").value]+"。另一段来自历史曲谱。");
    state.samples.forEach((sample,i)=>label("badge-"+i,sample.key.startsWith("bach-")?"历史曲谱":"生成曲"));
    show("answer",false);show("result",true);
    detail(focus===undefined?correct:focus);
  }
  function quiz(number) {
    if(!state.loaded)return;
    state.request++;
    message("");stop();state.own=false;
    show("upload",false);show("detail",false);show("quiz",true);show("result",false);show("answer",true);show("lookup",true);
    press("library",true);press("own",false);
    label("intro","两段中只有一段出自历史曲谱。听过以后，选出你认为由模型创作的一段。");
    const key=el("source").value, choices=state.by[key], len=choices.length;
    const n=((number-1)%len+len)%len;
    state.page=n+1;
    el("number").max=String(len);el("number").value=String(n+1);
    label("total","/ "+len.toLocaleString("zh-CN"));
    const human=state.by.bach[n%state.by.bach.length];
    const entries=state.order[key][n]?[choices[n],human]:[human,choices[n]];
    const tracks=el("tracks");tracks.replaceChildren();
    state.samples=entries.map(FourParts.open);
    state.samples.forEach((sample,i)=>{
      sample.audio=render(sample.voices,[true,true,true,true]);
      const card=item("div",null,"track",tracks), letter=i?"B":"A";
      const header=item("div",null,"line",card);
      const badge=item("div",null,"badge",header);
      item("strong",letter,null,badge);item("span","待揭晓",null,badge).id="badge-"+i;
      const button=item("button","▶ 播放 "+letter,null,header);button.id="track-"+i;
      button.onclick=()=>play(i,false);
      const frame=item("div",null,"plot",card);
      const canvas=item("canvas",null,null,frame);
      canvas.width=1080;canvas.height=200;canvas.setAttribute("aria-label",letter+" 段波形");
      item("span",null,"needle",frame).id="line-"+i;
      wave(canvas,sample.audio,i?"#3c638f":"#177870");
    });
  }
  function byKey(key) {
    const id=key.trim().toLowerCase();
    const collection=id.split("-")[0];
    if(!Object.hasOwn(panels,collection)){message("未找到编号。可以试试 bach-364 或 ks-011。");return;}
    const n=state.by[collection].findIndex(s=>s[0]===id);
    if(n<0){message("该曲目未入选或编号有误。");return;}
    el("source").value=collection==="bach"?"ks":collection;
    quiz(n+1);
    reveal(null,state.samples.findIndex(s=>s.key===id));
    el("detail").scrollIntoView({block:"start"});
  }
  async function loadFile(file) {
    if(!file||!state.own||!state.loaded)return;
    stop();
    const id=++state.request;
    show("detail",false);message("");
    label("filename",file.name);
    try {
      if(file.size>2000000)throw new Error("文件大于 2 MB，未读取。");
      const input=new Uint8Array(await file.arrayBuffer());
      if(id!==state.request)return;
      const music=FourParts.parse(input);music.file=file.name;
      state.samples=[music];detail(0);
    } catch(err) {if(id===state.request)message(err.message);}
  }
  function own() {
    if(!state.loaded)return;
    stop();state.own=true;message("");state.request++;
    press("library",false);press("own",true);
    show("quiz",false);show("upload",true);show("detail",false);show("lookup",false);
    label("intro","用四轨乐谱检查声部进行，并比较两套来源估计。文件在本机处理。");
    label("filename","文件只在本页读取，最大 2 MB。");
    el("file").value="";
  }
  function locate() {
    const n=el("number");
    if(!n.value||!n.checkValidity()){message("请输入有效题号。");return;}
    quiz(n.valueAsNumber);
  }
  function jump(delta) {
    stop();
    const marks=state.active.flags;
    state.flag=(state.flag+delta+marks.length)%marks.length;
    state.cursor=Math.max(0,marks[state.flag][0]*UNIT-1);
    showClock(state.cursor);
    motionInfo();
  }
  function save() {
    const music=state.inspect;
    const data={marking:meta.markings.find(m=>m.id===music.key)||null,study:"Origin24 · 四声部合唱曲",sample:music.key||"local",start:music.start,
      grid:"十六分音符，0 起算，24 拍。flags 依次为到达格、两个声部编号和半音距离模十二，声部按女高至男低从零起。",
      variables:meta.variables,labels:meta.labels,sources:meta.names,original_votes:music.votes||null,
      conditions:"历史和生成训练权重相等。未经外部校准。仅限调性四声部合唱曲，勿作作者认定。",
      archive:"https://github.com/Prism-Shadow/TuringBench/tree/work/three-stage-pipeline/research/origin24/music",
      ...state.active};
    const blob=new Blob([JSON.stringify(data,null,2)],{type:"application/json"});
    const url=URL.createObjectURL(blob);
    const a=document.createElement("a");a.href=url;a.download="origin24-"+(music.key||"local")+"-evidence.json";a.click();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  }
  function bind() {
    el("source").onchange=()=>quiz(1);
    el("number").onkeydown=e=>{if(e.key==="Enter")locate();};
    el("go").onclick=locate;
    el("previous").onclick=()=>quiz(state.page-1);
    el("next").onclick=()=>quiz(state.page+1);
    el("random").onclick=()=>quiz(state.page+1+Math.floor(Math.random()*(state.by[el("source").value].length-1)));
    el("library").onclick=()=>quiz(state.page);
    el("own").onclick=own;
    el("file").onchange=e=>loadFile(e.target.files[0]);
    el("a").onclick=()=>reveal(0);
    el("b").onclick=()=>reveal(1);
    el("show").onclick=()=>reveal(null);
    el("first").onclick=()=>detail(0);
    el("second").onclick=()=>detail(1);
    el("play").onclick=()=>play(state.index,true,state.cursor);
    el("rewind").onclick=()=>{stop();state.cursor=0;showClock(0);label("play","播放");};
    el("seek").oninput=e=>{
      const pos=e.target.valueAsNumber*UNIT;
      stop();state.cursor=pos;showClock(pos);label("play","播放");
    };
    el("piano").onclick=e=>{
      const b=el("piano").getBoundingClientRect();
      const slot=Math.max(0,Math.min(95,Math.floor((e.clientX-b.left)*96/b.width)));
      stop();state.cursor=slot*UNIT;showClock(state.cursor);label("play","播放");
    };
    el("back").onclick=()=>jump(-1);
    el("forward").onclick=()=>jump(1);
    el("sample").onclick=()=>{
      const when=state.active.flags[state.flag][0]*UNIT;
      play(state.index,true,Math.max(0,when-1.125),Math.min(DURATION,when+1),true);
    };
    el("example").onclick=()=>byKey("bach-364");
    el("key").onkeydown=e=>{if(e.key==="Enter")byKey(e.target.value);};
    el("find").onclick=()=>byKey(el("key").value);
    el("save").onclick=save;
    window.addEventListener("pagehide",()=>stop());
  }
  function fromAddress() {
    const key=location.hash.slice(1);
    if(/^(?:bach|ks|extension|coco)-\d+$/.test(key))byKey(key);
    else quiz(1);
  }
  unpack().then(()=>{bind();fromAddress();window.addEventListener("hashchange",fromAddress);})
    .catch(e=>message("曲库未能打开。"+e.message));
})();
