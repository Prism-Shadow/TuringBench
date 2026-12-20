(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const node = (tag, txt, css) => {
    const item = document.createElement(tag);
    if (txt !== undefined) item.textContent = String(txt);
    if (css) item.className = css;
    return item;
  };
  const key = location.hash.slice(1);
  history.replaceState(null,"",location.pathname);
  const families = {all:"所有领域",behavior:"操作行为",social:"社交互动",visual:"视觉产物",writing:"深度文字",extension:"其他六域",genres:"英文补充文类"};
  const splits = {test:"留出测试",external:"外部检验",train:"训练",dev:"开发",cal:"校准"};
  const byId = Object.fromEntries(library.domains.map(d=>[d.id,d]));
  const count = x=>Number(x).toLocaleString("zh-CN");
  const chance=p=>p<.001?"＜0.1%":p>.999?"＞99.9%":frac(p);
  const frac = p=>(p*100).toFixed(1)+"%";
  const format = n=>Number.isInteger(n)?String(n):String(Number(n.toPrecision(5)));
  const total = d=>Object.values(d.counts).reduce((a,b)=>a+b,0);
  let family="all", current=null, busy=false;
  el("domains").textContent=library.domains.length;
  el("total").textContent=count(library.domains.reduce((n,d)=>n+total(d),0));

  function message(txt="",error=false){
    el("status").className=error?"error":"";
    el("status").textContent=txt;
  }
  function reset(){
    current=null;
    for(const a of document.querySelectorAll("audio"))a.pause();
    for(const id of ["sides","context","result"])el(id).replaceChildren();
    el("paper").hidden=true;
    el("guide").hidden=false;
    message();
  }
  function buildOptions(next){
    const prev=el("domain").value||"fiction";
    family=next;
    el("groups").replaceChildren();
    for(const [v,name] of Object.entries(families)){
      if(v==="genres"&&!library.domains.some(d=>d.family===v))continue;
      const btn=node("button",name);
      btn.setAttribute("aria-pressed",family===v);
      btn.onclick=()=>{if(!busy)buildOptions(v)};
      el("groups").append(btn);
    }
    const select=el("domain");
    const domains=library.domains.filter(d=>next==="all"||d.family===next);
    select.replaceChildren(...domains.map(d=>new Option(d.label+" · "+count(total(d))+" 对",d.id)));
    if(domains.find(d=>d.id===prev))select.value=prev;
    choose();
  }
  function choose(){
    const d=byId[el("domain").value];
    el("split").replaceChildren(...library.splits.filter(s=>d.counts[s]).map(s=>new Option(splits[s],s)));
    const task=el("task");
    task.replaceChildren(node("b",d.label));
    if(d.description)task.append(document.createTextNode(d.description));
    task.append(node("small",d.warning));
    el("case").value="";
    selectSplit(1);
  }
  function selectSplit(n){
    reset();
    const max=byId[el("domain").value].counts[el("split").value];
    el("ordinal").max=max;
    el("ordinal").value=n;
    el("of").textContent="/ "+count(max);
  }
  function controls(wait){
    busy=wait;
    for(const item of document.querySelectorAll(".panel button,.panel input,.panel select"))item.disabled=wait;
  }
  async function fetchOne(index,caseId=null,setting=null){
    if(busy)return;
    if(!key)return message("请重新打开本次启动时显示的本机地址。",true);
    const max=Number(el("ordinal").max);
    if(caseId===null&&(!Number.isInteger(index)||index<1||index>max))return message("请输入 1 到 "+max+" 之间的整数。",true);
    const input={domain:el("domain").value,split:el("split").value,number:caseId?1:index};
    if(caseId)input.case=caseId;
    if(setting!==null)input.setting=setting;
    reset();
    controls(true);
    message("正在读取原件并核对两侧测量值。视频与语音可能需要几秒钟…");
    try{
      const response=await fetch("/pair",{method:"POST",headers:{"Content-Type":"application/octet-stream","X-Origin24":"local","X-Reader":key},body:JSON.stringify(input),cache:"no-store",credentials:"omit"});
      const data=await response.json();
      if(!response.ok)return message(data.error,true);
      el("split").value=data.split;
      selectSplit(data.number);
      current=data;
      el("case").value=data.case;
      el("jump").open=false;
      show(data);
      if(setting!==null)reveal(2);
    }catch(e){
      reset();
      message("无法读取。请确认本机服务仍在运行，并使用本次启动的网址。",true);
    }finally{controls(false)}
  }

  function sequencePlot(v){
    const map=!!v.points, points=map?v.points:v.ms;
    const w=map?340:520,h=map?340:160;
    const c=node("canvas",undefined,"plot"),g=c.getContext("2d");
    c.width=w*2;c.height=h*2;c.style.width=w+"px";g.scale(2,2);
    c.setAttribute("aria-label",map?"选点轨迹，红点为终点":"从左至右为连续按键间隔");
    if(map){
      g.fillStyle="#d4e2db";
      for(let i=0;i<11;i++)for(let j=0;j<11;j++){g.beginPath();g.arc(20+30*i,20+30*j,3,0,Math.PI*2);g.fill()}
      g.lineWidth=2;
      for(let i=1;i<points.length;i++){
        g.beginPath();g.strokeStyle="rgba(4,102,84,"+(.2+.7*i/points.length)+")";
        g.moveTo(20+30*points[i-1][0],20+30*points[i-1][1]);
        g.lineTo(20+30*points[i][0],20+30*points[i][1]);g.stroke();
      }
      points.forEach(([x,y],i)=>{
        g.fillStyle=i===points.length-1?"#cf552f":"#086455";
        g.beginPath();g.arc(20+x*30,20+y*30,i===0||i===points.length-1?7:4,0,Math.PI*2);g.fill()
      });
    }else{
      const top=Math.max(...points,1),width=w/points.length;
      points.forEach((p,i)=>{
        g.fillStyle=v.kind[i]===2?"#c65028":v.kind[i]?"#84988e":"#096456";
        g.fillRect(width*i,h-p/top*(h-8),Math.max(1,width-3),p/top*(h-8));
      });
    }
    return c;
  }
  function events(box,v){
    const trail=node("div",undefined,"trail");
    const add=(x,cls)=>trail.append(node("span",x,cls));
    let desc="";
    if(v.ops){
      for (const a of v.ops)add(({"+":"正确","x":"错配","-":"退格"})[a],a==="x"?"hot":a==="-"?"quiet":"");
      desc="从第一次出错的下一步开始。";
    }else if(v.hops){
      add("起点 "+v.initial,"quiet");
      for(const [n,back,seen] of v.hops)add((back?"↶ ":"")+n,seen?"hot":"");
      desc="数字为到目标的距离。箭头表示返回，红色表示重复页面。";
    }else if(v.actions){
      v.actions.forEach(a=>add(a?"接话":"未接",a?"":"quiet"));
      desc="按历史顺序显示每个机会后的行动。";
    }else if(v.apps){
      const names=new Map();
      v.apps.forEach(a=>{if(!names.has(a))names.set(a,names.size+1);add("应用 "+names.get(a))});
      desc="同一份记录内按首次出现的顺序编号。";
    }else if(v.events){
      const arrows={U:"↑",D:"↓",L:"←",R:"→",W:"·",I:"取"};
      v.events.forEach(([a,b,near,blocked,still])=>add(arrows[a]+"/"+arrows[b],still?"hot":a==="W"?"quiet":""));
      desc="每格为自身 / 同伴。点为等待，取为交互，红色为方向输入后位置朝向均未改变。";
    }else if(v.points||v.ms){
      box.append(sequencePlot(v));
      desc=v.points?"轨迹从浅至深，橙点为终点。":"按键间隔，橙色为退格。最高柱为 "+Math.max(...v.ms)+" 毫秒，每份按自身最大值绘制。";
    }
    const info=node("details");
    info.append(node("summary","查看完整事件 JSON"),node("pre",JSON.stringify(v,null,2)));
    box.append(trail,node("small",desc),info);
  }
  function panels(box,items){
    const strip=node("div",undefined,"strip");
    items.forEach((item,i)=>{
      const figure=node("figure");
      if(item.src){
        const pic=node("img");pic.src=item.src;pic.alt="分镜 "+(i+1);figure.append(pic);
      }else{
        const c=node("canvas");c.width=item.width;c.height=item.height;
        const ctx=c.getContext("2d"),rgb=atob(item.raw),out=ctx.createImageData(c.width,c.height);
        for(let a=0,b=0;a<rgb.length;a+=3,b+=4){
          out.data[b]=rgb.charCodeAt(a);out.data[b+1]=rgb.charCodeAt(a+1);out.data[b+2]=rgb.charCodeAt(a+2);out.data[b+3]=255;
        }
        ctx.putImageData(out,0,0);figure.append(c);
      }
      const note=[String(i+1).padStart(2,"0")];
      if(item.seconds!=null)note.push(item.seconds+" 秒");
      if(item.db!=null)note.push(item.db+" dB");
      figure.append(node("figcaption",note.join(" · ")));
      strip.append(figure);
    });
    box.append(strip,node("small","按实际顺序展示每个镜头的代表帧。有音轨时标记段内平均响度。模型在相同镜头间选择次序。"));
  }
  function card(entry,i){
    const box=node("article",undefined,"card");
    const top=node("div",undefined,"card-head");
    top.append(node("span",i?"B":"A","seal"),node("small","来源待揭晓"));
    box.append(top);
    if(entry.kind==="events")events(box,entry.body);
    else if(entry.kind==="image"){
      const button=node("button",undefined,"picture"),pic=node("img");
      pic.src=entry.src;pic.alt="材料 "+(i?"B":"A")+"，点击放大";
      if(current.domain==="photo-32")pic.className="pixel";
      button.append(pic);
      button.onclick=()=>{el("big").src=entry.src;el("zoom").showModal()};
      box.append(button,node("small",current.domain==="photo-32"?"按整数倍放大 32 × 32 原图。":"点击图片可查看大图。"));
    }else if(entry.kind==="audio"){
      const a=node("audio");a.src=entry.src;a.controls=true;a.preload="metadata";
      a.onplay=()=>document.querySelectorAll("audio").forEach(other=>{if(a!==other)other.pause()});
      box.append(a,node("small","按说话人编号和近似时长配对，台词可能不同。"));
    }else if(entry.kind==="sequence")panels(box,entry.frames);
    else box.append(node(entry.kind==="code"?"pre":"div",entry.body,"text"));
    return box;
  }
  function show(data){
    el("heading").textContent=byId[data.domain].label+" · "+splits[data.split]+" "+count(data.number);
    el("prev").disabled=data.number<=1;el("next").disabled=data.number>=Number(el("ordinal").max);
    el("prompt").hidden=!data.context;el("prompt").open=false;
    if(data.context)el("context").textContent=typeof data.context==="string"?data.context:JSON.stringify(data.context);
    el("sides").replaceChildren(...data.items.map(card));
    el("ballot").hidden=false;el("guide").hidden=true;el("paper").hidden=false;el("result").hidden=true;
    el("paper").scrollIntoView({block:"start"});
  }
  function compare(title,rows){
    const details=node("details"),table=node("table"),head=node("tr");
    head.append(...["测量项","A","B"].map(t=>node("th",t)));
    table.append(head);
    for(const [label,a,b] of rows){
      const r=node("tr");r.append(...[label,format(a),format(b)].map(t=>node("td",t)));table.append(r)
    }
    details.append(node("summary",title+" · "+rows.length+" 项"),table);
    return details;
  }
  function reading(report,i){
    const out=node("div",undefined,"reading"),line=node("div",undefined,"row");
    line.append(node("h4",(i?"B":"A")+" · "+report.conclusion),node("strong",chance(report.probability)));
    out.append(line);
    if(report.flags.length)out.append(node("small",report.flags.join("、")));
    if(report.lines){
      for(const v of report.lines)out.append(node("p",v));
      out.append(node("small",report.audit));
      return out;
    }
    for(const [which,label] of [["for_model","支持模型来源"],["against_model","相反线索"]]){
      const list=node("ul");out.append(node("h4",label));
      for(const r of report.evidence[which]){
        const item=node("li",r.measurement+"　"+format(r.value));
        if(r.ablation)item.append(node("small","移除后 "+chance(r.ablation.without)+"。"+r.ablation.description+"。"));
        list.append(item);
      }
      out.append(list.childElementCount?list:node("small","未选出可报告线索"));
    }
    return out;
  }

  function versions(box){
    const options=current.alternatives;
    if(!options?.length)return;
    const group=node("section",undefined,"same-question");
    const head=node("h4","更换同题模型稿");
    const line=node("div",undefined,"switcher"), pick=node("select"), retry=node("button","换稿对照","solid");
    const selected=options.find(q=>q.index===current.setting);
    pick.setAttribute("aria-label","该题可用的模型与生成设置");
    for(const q of options){
      const label=(q.primary?"主对照 · ":"")+q.label+" · 重复 "+frac(q.repeat);
      pick.append(new Option(label,String(q.index),false,q.index===current.setting));
    }
    const update=()=>{retry.disabled=Number(pick.value)===current.setting};
    pick.onchange=update;
    retry.onclick=()=>fetchOne(current.number,current.case,Number(pick.value));
    update();
    line.append(pick,retry);
    const note=node("p","同题共有 "+options.length+" 个可用设置。当前历史片段的四元组重复率为 "+frac(current.repeat)+"，模型为 "+frac(selected.repeat)+"。");
    const chart=node("div",undefined,"version-plot");
    const values=[{title:"历史",repeat:current.repeat,source:"human",name:"历史对照"},
                  ...options.map(o=>({title:String(o.index+1),repeat:o.repeat,source:o.index===current.setting?"picked":"",name:o.label}))];
    for(const v of values){
      const b=node("i",undefined,v.source);
      b.style.height=(4+96*v.repeat)+"%";
      b.title=v.name+"　"+frac(v.repeat);
      chart.append(b);
    }
    chart.setAttribute("aria-hidden","true");
    group.append(head,note,chart,line,node("small","第一个深绿柱是历史对照，橙柱为当前模型，灰柱为其他配置。柱底留出零值刻度。每份均有 80 个单元和 77 个四元组位置。更换版本后直接显示来源。"));
    box.append(group);
  }
  function reveal(side){
    if(!current||el("ballot").hidden)return;
    const ok=current.correct, left=ok?"B":"A", right=ok?"A":"B", box=el("result");
    document.querySelectorAll(".card-head").forEach((head,i)=>{
      head.lastChild.replaceWith(node("mark",i===ok?"历史对照":"模型产物",i===ok?"":"ai"));
    });
    el("ballot").hidden=true;
    box.append(node("h3",(side===2?"":side===ok?"选对了。":"这次选中的是模型产物。")+left+" 是历史对照，"+right+" 来自模型。"));
    box.append(node("p","历史参照年份 "+current.year+" · 来源 "+current.source+" · 生成器 "+current.model+" · 编号 "+current.case));
    versions(box);
    if(current.predictions.length){
      const row=node("div",undefined,"duo");row.append(...current.predictions.map(reading));
      box.append(node("h4",current.alternatives?"中文计数模型的保存判断":"跨域微调模型当时怎样判断"),row,
        node("p",current.alternatives?"分数是两类各半条件下的来源估计。隐藏提示表中的一行后，核对分差是否同方向变化。重复率并不直接决定结论。":"这里重放测试时的跨域判断。分数是两类各半时的模型来源条件估计。移除单项后，模型会重新选择依据和评分。证据不足时请保留拒判。"));
    }else box.append(node("p","仅在留出测试中展示可复查的模型预测。"));
    if(current.checks.length)box.append(compare("同题对照指标",current.checks));
    box.append(compare("单份材料可见的测量值",current.statistics),
      node("small","两份材料均已重新提取测量值并与发布版本核对。活动记录、短文和多媒体可能只是一段节选。"));
    box.hidden=false;box.scrollIntoView({block:"nearest"});
  }
  el("domain").onchange=choose;
  el("split").onchange=()=>selectSplit(1);
  el("open").onclick=()=>fetchOne(Number(el("ordinal").value));
  el("prev").onclick=()=>fetchOne(current.number-1);
  el("next").onclick=()=>fetchOne(current.number+1);
  el("random").onclick=()=>fetchOne(1+Math.floor(Math.random()*Number(el("ordinal").max)));
  el("ordinal").onkeydown=e=>{if(e.key==="Enter")el("open").click()};
  el("case").onkeydown=e=>{if(e.key==="Enter")el("find").click()};
  el("find").onclick=()=>{
    const id=el("case").value.trim().toLowerCase();
    if(!/^[a-f0-9]{24}$/.test(id))return message("请输入 24 位样本编号。",true);
    fetchOne(1,id);
  };
  document.querySelectorAll("[data-side]").forEach(btn=>btn.onclick=()=>reveal(+btn.dataset.side));
  el("close").onclick=()=>el("zoom").close();
  el("zoom").onclose=()=>el("big").removeAttribute("src");
  buildOptions("all");
  if(!key)message("请使用本次启动时的地址打开样本库。",true);
})();
