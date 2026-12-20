"use strict";
/* Same scalar calibration, conservative tail ranking and omissions as counts_reader.py.
   Given a frozen single-item margin, the decision does not see a source label, year, or matched item. */
function makeReader(spec) {
  const tails=(xs,z,right)=>{
    let lo=0,hi=xs.length;
    while(lo<hi){ const j=(lo+hi)>>>1; if(xs[j]<z||(right&&xs[j]===z))lo=j+1;else hi=j; }
    return lo;
  };
  function probability(z,cal,prior) {
    if(!Number.isFinite(z)||!(prior>0&&prior<1))throw Error("估计需要有效分差与占比");
    const score=cal.offset+cal.slope*z+(Math.log(prior)-Math.log1p(-prior));
    return 1/(1+Math.exp(-Math.max(-50,Math.min(50,score))));
  }
  function conditions(d, omission) {
    const c=d.cal;
    if(!omission)return c;
    const n=c.n-omission.human.length,groups=c.groups-omission.groups;
    const gates=[];
    if(n<30)gates.push("small");
    if(groups<5)gates.push("groups");
    if(c.dev_auc===null||c.dev_auc<.6)gates.push("weak");
    if(omission.slope<=0)gates.push("flat");
    return {n,groups,gates,slope:omission.slope,offset:omission.offset};
  }
  function decide(d,r,prior,omission=null){
    const [z,minusM,minusH]=r,c=d.cal,k=conditions(d,omission);
    const p=probability(z,k,prior);
    const lower=tails(c.human,z,false)-(omission?tails(omission.human,z,false):0);
    const upper=tails(c.model,z,true)-(omission?tails(omission.model,z,true):0);
    const tail={model:(k.n-lower+1)/(k.n+1),human:(upper+1)/(k.n+1)};
    const reasons=k.gates.slice();
    const suggested=p>=spec.decisive?"model":p<=.2?"human":"uncertain";
    const checked={};
    if(minusM!==null)checked.model=z-minusM>=spec.effect;
    if(minusH!==null)checked.human=minusH-z>=spec.effect;
    if(suggested==="uncertain")reasons.push("probability");
    else {
      if(tail[suggested]>spec.tail)reasons.push("tail");
      if(!(suggested in checked))reasons.push("evidence");
      else if(!checked[suggested])reasons.push("effect");
    }
    return {p,tail,checked,reasons,blocked:!!k.gates.length,direction:reasons.length?"uncertain":suggested};
  }
  function spread(d,r,prior,q){
    const results=d.cal.omissions.map(o=>decide(d,r,prior,o));
    const values=results.map(a=>a.p);
    return {
      low:Math.min(...values),high:Math.max(...values),n:results.length,
      changed:results.filter(a=>a.direction!==q.direction).length,
      blocked:results.filter(a=>a.blocked).length,
      max_change:Math.max(...values.map(v=>Math.abs(v-q.p))),
      results:results.map((a,i)=>({remaining:d.cal.n-d.cal.omissions[i].human.length,p:a.p,direction:a.direction,reasons:a.reasons}))
    };
  }
  function showTable(d,r,prior,q){
    const rows=r[6].map(([j,k,value,rounded],i)=>{
      const roll=d.terms[j], [m,h,groups,priority]=roll.cells[k];
      const side=m>h?"model":"human";
      return {cell:j+"."+k,slot:"ABCDEF"[i],key:d.columns[j],label:d.labels[j],side,value,rounded,model:m,human:h,groups,priority,
        within:value>=roll.span[0]&&value<=roll.span[1],lower:roll.cuts[k-1]??null,upper:roll.cuts[k]??null};
    });
    const leaders={};
    for(const v of rows)if(!leaders[v.side]||leaders[v.side].priority<v.priority)leaders[v.side]=v;
    for(const [key,row] of Object.entries(leaders)){
      const removed=key==="model"?r[1]:r[2];
      if(removed===null)throw Error("缺少可复核的删行读数");
      row.change=r[0]-removed;
      row.confirmed=q.checked[key];
      row.without=probability(removed,d.cal,prior);
    }
    const sentence=(side,name)=>{
      const v=leaders[side];
      return "偏向"+name+"　"+(v?`${v.slot} ${v.label}为 ${v.rounded}。仅模型稿落入该档的有 ${v.model} 对，仅人类稿落入的有 ${v.human} 对。`:spec.empty);
    };
    const explanation=sentence("model","模型")+"\n"+sentence("human","人类");
    return {rows,leaders,explanation};
  }
  function replicate(d,observation,fold){
    const r=d.replication;
    if(!r||!Number.isInteger(fold)||fold<0||fold>4)throw Error("分组索引不一致");
    const [n,g]=r.denominators[fold];
    const [key,tags,values]=r.bins[observation.cell][fold];
    const ratings=values.map(([model,human,mg,hg,tg],i)=>({
      label:r.labels[i],model,human,model_groups:mg,human_groups:hg,tied_groups:tg,
      status:tags[i],direction:spec.statuses[tags[i]]
    }));
    const comparison=r.comparison==="processing"?"改变处理方式":"更换模型或策略";
    const status=spec.replication[key];
    const description=`${comparison}，排除同组后剩 ${n} 个共同题，${g} 组。原组在内 ${tags.length} 个设置，${tags.filter(k=>k==="same").length} 个同向，${tags.filter(k=>k==="opposite").length} 个反向。`;
    return {comparison:r.comparison,pairs:n,groups:g,excluded:true,label:status,status:key,ratings,description};
  }
  function population(d,prior){
    const counts=[{human:0,uncertain:0,model:0},{human:0,uncertain:0,model:0}];
    const items=[];
    for(let i=0;i<d.samples.length;i++)for(let side=0;side<2;side++){
      const row=d.samples[i][4+side],q=decide(d,row,prior),balanced=probability(row[0],d.cal,.5);
      counts[side][q.direction]++;
      items.push({i,side,balanced,q,band:Math.min(9,Math.floor(balanced*10))});
    }
    const n=d.samples.length, [h,m]=counts;
    const coverage=1-(h.uncertain+m.uncertain)/(2*n), fpr=h.model/n, tpr=m.model/n;
    const fp=fpr*(1-prior)*1000,tp=tpr*prior*1000;
    return {counts,items,coverage,fpr,tpr,fp,tp,precision:fp+tp?tp/(fp+tp):null};
  }
  function verify(d,pop,prior){
    const expected=d.priors[String(prior)];
    if(!expected)return true;
    for(const [i,key] of ["human","model"].entries())for(const v of ["model","human","uncertain"])
      if(pop.counts[i][v]!== (expected.counts[key][v]||0))throw Error("与已发表的判定数量不一致，请核对版本");
    if(Math.abs(expected.per_thousand_false-pop.fp)>1e-8||Math.abs(expected.per_thousand_true-pop.tp)>1e-8)throw Error("分母不一致");
    return true;
  }
  function alertStream(d,prior,direction){
    if(direction!=="human"&&direction!=="model")return null;
    const k=Math.round(prior*100);
    if(k/100!==prior)return null;
    return d.alerts?.[k]?.[direction]??null;
  }
  return {probability,decide,spread,showTable,population,verify,replicate,alertStream};
}
if(typeof module!=="undefined"&&module.exports) module.exports={makeReader};
if(typeof document!=="undefined") (function(){
  const $=id=>document.getElementById(id), data=JSON.parse($("records").textContent);
  $("records").remove();
  $("preview").hidden=data.version!=="TEMPORARY-FIXTURE";
  const reader=makeReader(data);
  const escape=x=>String(x).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
  const number=x=>x.toLocaleString("en-US"), pct=(p,k=1)=>p===null?"—":(100*p).toFixed(k)+"%";
  const chance=(p,k=1)=>p<10**(-k-2)?"＜"+(10**(-k)).toFixed(k)+"%":p>1-10**(-k-2)?"＞"+(100-10**(-k)).toFixed(k)+"%":pct(p,k);
  const endpoints=v=>chance(v.low)===chance(v.high)?"显示为 "+chance(v.low):"为 "+chance(v.low)+" 至 "+chance(v.high);
  const decimal=(x,k=3)=>x==null?"—":Number(x).toFixed(k),sign=x=>(x>0?"+":"")+decimal(x);
  const kind=["历史样本","模型稿"],keys=["human","uncertain","model"];
  const short={human:"偏人类",uncertain:"证据不足",model:"偏模型"};
  const modes={all:"全部材料",error:"两种判错", "0-model":"人类误报","1-human":"模型判成人类",
    abstain:"证据不足", "0-uncertain":"暂缓 · 人类", "1-uncertain":"暂缓 · 模型",
    "0-human":"正确 · 人类","1-model":"正确 · 模型", corrected:"说明有校正",readable:"可阅读的同题原文"};
  const range=i=>`${10*i}% 至 ${10*i+10}%`;
  for(let i=0;i<10;i++)modes["b"+i]="分数段 · "+range(i);
  const report=(id,html)=>{$(id).innerHTML=html;};
  let d,pop,prior=.5,filtered=[],cursor=0,peer=false,selected=null;
  function init(){
    const groups=Object.entries(data.families).map(([f,label])=>
      `<optgroup label="${escape(label)}">${data.domains.filter(v=>v.family===f).map(v=>
        `<option value="${v.id}">${escape(v.label)} · ${number(v.samples.length)} 对</option>`).join("")}</optgroup>`);
    report("domain",groups.join(""));
    report("mode",Object.entries(modes).map(([v,t])=>`<option value="${v}">${t}</option>`).join(""));
    const values=[[data.domains.length,"个领域"],[number(data.domains.reduce((s,x)=>s+x.samples.length,0)),"对测试材料"],
      [number(Object.keys(data.excerpts).length),"对可读原文"]];
    report("main-stat",values.map(([n,l])=>`<div><b>${n}</b>${l}</div>`).join(""));
    $("stamp").textContent="数据版本 "+data.version+" · 模型增量 SHA-256 "+data.adapter+" · 评估 SHA-256 "+data.study;
    report("notices",Object.entries(data.notices).map(([key,value])=>`<details><summary>${escape(key)} · 许可说明</summary><pre>${escape(value)}</pre></details>`).join(""));
    $("domain").onchange=()=>load($("domain").value);
    $("mode").onchange=()=>filter($("mode").value);
    $("prior").oninput=()=>refresh(Number($("prior").value)/100);
    document.querySelectorAll("[data-prior]").forEach(b=>b.onclick=()=>refresh(Number(b.dataset.prior)/100));
    $("reset").onclick=()=>filter("all");
    $("prev").onclick=()=>move(-1);
    $("next").onclick=()=>move(1);
    $("jump").onsubmit=jump;
    $("human").onclick=()=>switchSide(0);
    $("machine").onclick=()=>switchSide(1);
    $("show-pair").onclick=()=>switchSide(1-selected.side);
    $("download-json").onclick=()=>save(record(),"json");
    $("download-txt").onclick=()=>save(record(),"txt");
    $("download-csv").onclick=csv;
    load("architecture",true);
  }
  function load(id,first=false){
    d=data.domains.find(v=>v.id===id);
    $("domain").value=id;
    $("alert-study").open=$("stream").open=$("shift").open=false;
    $("settings").open=$("full").open=$("calibration").open=$("readable").open=false;
    $("query").value="";
    const available=d.samples.some(r=>r[0] in data.excerpts);
    $("mode").querySelector('option[value="readable"]').disabled=!available;
    $("mode").value=first&&available?"readable":"all";
    selected=null;
    $("size").textContent=`${number(d.samples.length)} 对 · ${number(d.test.groups)} 组`;
    const t=d.test;
    $("quality").textContent=`排序 AUC ${decimal(t.auc)}，95% 区间 ${t.auc_interval.map(v=>decimal(v)).join(" 至 ")}。`;
    let note=[
      `训练参照 ${number(d.train)} 对。校准 ${number(d.cal.n)} 对，${number(d.cal.groups)} 个来源组。开发 AUC ${decimal(d.cal.dev_auc)}。`,
      d.cal.gates.length?"此领域暂缓给出明确方向。"+d.cal.gates.map(k=>data.reasons[k]).join("、")+"。":null,
      `在两类各半时，Brier 误差 ${decimal(t.brier)}。本表的简易加总 AUC ${decimal(t.simple_auc)}。全部说明无需校正的比例为 ${pct(t.evidence_exact)}。`,
      d.family==="genres"?"只研究英文 80 个字词单元。此类材料未用于更新语言模型参数。":null,
      d.note,
    ];
    report("domain-notes",note.filter(Boolean).map(v=>`<p>${escape(v)}</p>`).join(""));
    refresh(prior);
  }
  function refresh(value){
    prior=value;
    $("prior").value=Math.round(100*prior);
    $("prior-label").textContent=pct(prior,0);
    document.querySelectorAll("[data-prior]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.prior)===Math.round(100*prior)));
    pop=reader.population(d,prior);
    reader.verify(d,pop,prior);
    const prev=selected;
    filter($("mode").value,prev);
  }
  function showPopulation(mode){
    const cells=kind.map((name,i)=>`<span class="row">${name}</span>`+keys.map(k=>{
      const n=pop.counts[i][k],m=i+"-"+k,cl=k==="uncertain"?"":k===["human","model"][i]?"hit":"miss";
      return `<button type="button" class="count ${cl}" data-mode="${m}" aria-pressed="${mode===m}" aria-label="${modes[m]}，${n} 件">${number(n)}</button>`;
    }).join("")).join("");
    report("matrix","<span>来源 ↓</span>"+keys.map(k=>`<span>${short[k]}</span>`).join("")+cells);
    const stat=(label,n)=>`<div>${label}<b>${n}</b></div>`;
    report("operating",stat("明确判定",pct(pop.coverage))+stat("人类误报",pct(pop.fpr,2))+stat("模型检出",pct(pop.tpr)));
    report("mix",`<div class="forecasts">${stat("正确提醒",decimal(pop.tp,2))}${stat("错误提醒",decimal(pop.fp,2))}${stat("提醒中为真",pct(pop.precision))}</div>`);
    const z=reader.alertStream(d,prior,"model");
    report("alert-note",z?alertNote(z):
      "<p>这项验证只计算了 1%、5%、10%、20%、50% 五种先验。选择上方任一预设即可查看。</p>");
    const peak=Math.max(...d.bands.map(v=>v?.n||0));
    report("bands",d.bands.map((v,i)=>{
      const n=v?.n||0, label=range(i)+"，"+number(n)+" 件";
      return `<button class="bin" title="${label}" aria-label="${label}" aria-pressed="${mode==="b"+i}" data-mode="b${i}" data-bin="${i}">
              <i class="m" style="height:${100*(v?.model||0)/peak}%"></i><i class="h" style="height:${100*(v?.human||0)/peak}%"></i></button>`;
    }).join(""));
    document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>filter(b.dataset.mode));
  }
  function alertNote(z){
    return "<p><b>"+short[z.side]+"方向</b>　"+escape(z.note)+"</p>"+
      (z.joint?"<p>同时考虑全部 36 个领域，保守区间为 "+z.joint.map(v=>pct(v,2)).join(" 至 ")+"。换成陌生写法后仍可能失准。</p>":"");
  }
  function showBand(i){
    const shift=i===null?null:d.shifts?.[i];
    $("shift").hidden=!shift;
    report("shift-info",shift?`<p>${escape(shift.description)}</p>
      <table><thead><tr><th>生成器</th><th>历史稿</th><th>模型稿</th><th>模型占比</th></tr></thead>
      <tbody>${shift.rows.map(r=>`<tr><td>${escape(r.label)}</td><td>${number(r.human)}</td><td>${number(r.model)}</td><td>${r.eligible?pct(r.rate):"—"}</td></tr>`).join("")}</tbody></table>
      <p>历史稿一列固定。每行分别与它配对。横线表示分组或一侧来源数不足。档位包含下界，只有末档包含上界。</p>`:"");
    document.querySelectorAll("[data-bin]").forEach(b=>b.classList.toggle("active",Number(b.dataset.bin)===i));
    if(i===null){$("band-info").textContent="选择一段查看样本构成。";return;}
    const v=d.bands[i];
    $("band-info").textContent=range(i)+"。"+(v?
      `历史样本 ${number(v.human)} 件，模型稿 ${number(v.model)} 件，涉及 ${number(v.groups)} 组。实测模型稿占 ${pct(v.rate)}。`+
      (v.interval?`组重抽区间 ${v.interval.map(t=>pct(t)).join(" 至 ")}，只描述本段样本构成。`:"组数或一侧来源太少，省略区间。"):"这一段没有材料。");
  }

  function filter(mode,keep=null){
    $("mode").value=mode;
    showPopulation(mode);
    filtered=pop.items.filter(t=>{
      const key=t.side+"-"+t.q.direction;
      if(mode==="all")return true;
      if(mode==="error")return key==="1-human"||key==="0-model";
      if(mode==="abstain")return t.q.direction==="uncertain";
      if(mode==="corrected")return d.samples[t.i][4+t.side][4]>0;
      if(mode==="readable")return d.samples[t.i][0] in data.excerpts;
      if(mode.startsWith("b"))return t.band===Number(mode.slice(1));
      return key===mode;
    });
    const previous=keep?filtered.findIndex(t=>t.i===keep.i&&t.side===keep.side):-1;
    cursor=Math.max(0,previous);
    peer=false;
    display();
    if(keep&&previous<0&&filtered.length)message("原材料已不符合筛选条件，已显示新的第一件。");
  }
  function message(msg){
    $("message").hidden=!msg;
    $("message").textContent=msg||"";
  }
  function move(n){
    if(!filtered.length)return;
    cursor=(cursor+n+filtered.length)%filtered.length;
    peer=false;
    display();
  }
  function switchSide(side){
    const from=filtered[cursor];
    const index=filtered.findIndex(t=>t.i===from.i&&t.side===side);
    peer=index<0;
    if(!peer)cursor=index;
    display();
  }
  function jump(evt){
    evt.preventDefault();
    const s=$("query").value.trim().toLowerCase();
    let n=-1;
    if(/^\d{1,5}$/.test(s))n=Number(s)-1;
    else if(/^[0-9a-f]{4,24}$/.test(s)){
      const found=d.samples.map(([key],i)=>key.startsWith(s)?i:-1).filter(i=>i>=0);
      if(found.length>1){message("匹配多个编号，请再输入几位。");return;}
      n=found[0]??-1;
    }
    if(n<0||n>=d.samples.length){
      message(`请输入 1 至 ${d.samples.length} 之间的题号，或本领域至少四位的编号。`);return;
    }
    const keep=pop.items[n*2+(selected?.side??0)];
    filter("all",keep);
    $("query").value="";
  }
  function record(){
    const {i,side,balanced,q,band}=selected;
    const [key,year,group,lang]=d.samples[i],r=d.samples[i][side+4];
    const audit=reader.showTable(d,r,prior,q),calibration=reader.spread(d,r,prior,q);
    for(const v of Object.values(audit.leaders))v.transfer=reader.replicate(d,v,d.samples[i][6]);
    const command=`python -m turingbench.origin --engine counts --sample ${d.id} --index ${i} --side ${side?"ai":"human"} --prior ${prior} --replay --brief`;
    return {
      version:data.version,adapter:data.adapter,study:data.study,domain:d.id,label:d.label,
      case:key,index:i,group,historical_anchor:year,lang,side,known_source:kind[side],replayed:true,
      prior,probability:q.p,balanced_probability:balanced,conclusion:data.labels[q.direction],
      decision:q.direction,reasons:q.reasons.map(k=>data.reasons[k]),opposite_tails:q.tail,
      raw:r[0],tokens:r[3],corrections:r[4],simple_probability:reader.probability(r[5],d.simple,prior),
      reference_pairs:d.train,calibration_pairs:d.cal.n,calibration,score_band:d.bands[band],
      alert_stream:reader.alertStream(d,prior,q.direction),generator_shift:d.shifts?.[band]??null,
      transfer:d.note,ranking_reversed:d.reversal,
      ...audit,command,caution:"仅描述本次对照。不能据此判断作者身份或认定作弊。"
    };
  }
  function replication(z){
    const rows=z.ratings.map(q=>`<tr><td>${escape(q.label)}</td><td>${q.model}</td><td>${q.human}</td><td>${q.direction}</td></tr>`).join("");
    return `<details><summary>同档复查 · ${escape(z.label)}</summary><p>${escape(z.description)}</p>
      <table><thead><tr><th>设置</th><th>仅模型</th><th>仅人类</th><th>方向</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="muted">对数和组数的多数都与训练时相同才记同向。均相反为反向。单侧落入的题不足 8 或涉及组不足 4 则单列。核对不改变本次模型读数。</p></details>`;
  }
  function measurementTrace(t){
    if(!t)return "";
    const examples=t.locations.map(v=>`<div class="trace-hit"><span>第 ${v.start}${v.start===v.end?"":" 至 "+v.end} 位${v.truncated?" · 节选":""}</span><p><bdi>${escape(v.before)}<mark>${escape(v.excerpt)}</mark>${escape(v.after)}</bdi></p></div>`).join("");
    return `<details class="local-trace"><summary>核对原文与计数</summary>
      <p>${escape(t.calculation)}</p>
      ${examples}
      <p class="trace-note">${escape(t.qualification)}</p>
      ${examples?'<p class="trace-note">最多显示三处。位置按规范化正文从 1 开始，数字和汉字按字符计。空白和标点可能有调整。</p>':""}
    </details>`;
  }
  function computation(key,record){
    if(data.excerpts[record.case]?.traces?.[record.side]?.[key])return "";
    const spec=data.readings[d.id]||{methods:data.text_methods,note:"当前只持有匿名测量值。文本先统一空白和部分标点，语言、篇幅和题材都会影响比较。"};
    if(!spec?.methods[key])return "";
    return `<details class="local-trace"><summary>核对计算方法</summary>
      <p>${escape(spec.methods[key])}</p>
      <p class="trace-note">${escape(spec.note)}</p>
    </details>`;
  }
  function imageMeasure(key){
    if(!data.images.includes(d.id))return "";
    const m=data.metrics[key];
    if(!m)return "";
    return `<details class="local-trace image-trace"><summary>图像读数的算法</summary>
      <p>${escape(m.calculation)}</p>
      <p class="trace-note">${escape(m.qualification)}</p>
      <p class="trace-note">只保存了测量值。无法据此定位原图中可能经过生成的部分。</p>
    </details>`;
  }
  function rationale(record,side){
    const v=record.leaders[side],heading=side==="model"?"偏模型":"偏人类";
    const title=`<div class="side">${heading}${v?" · "+v.slot:""}</div>`;
    if(!v)return `<article class="reason">${title}<h4>符合条件的指标不足</h4><p class="muted">未找到达到配对数、组数和方向要求的线索。</p></article>`;
    const range=v.lower===null?"低于 "+v.upper:v.upper===null?"至少 "+v.lower:"从 "+v.lower+" 至 "+v.upper+"，不含上界";
    const width=100*v.model/(v.human+v.model);
    return `<article class="reason">
      ${title}<h4>${escape(v.label)}　${escape(v.rounded)}</h4>
      <p class="muted">同档值${range}。涉及 ${number(v.groups)} 组。${v.within?"":"输入超出训练范围。"}</p>
      <div class="split" aria-hidden="true"><i class="m" style="width:${width}%"></i><i class="h" style="width:${100-width}%"></i></div>
      <div class="wide-row"><span>仅模型 ${number(v.model)} 对</span><span>仅人类 ${number(v.human)} 对</span></div>
      <p>隐藏后估计 <b>${chance(v.without)}</b>。保留时原始分差相对隐藏时为 ${sign(v.change)}，${v.confirmed?"通过":"未通过"}方向复核。</p>
      ${measurementTrace(data.excerpts[record.case]?.traces?.[record.side]?.[v.key])}
      ${imageMeasure(v.key)}${computation(v.key,record)}
      ${replication(v.transfer)}
    </article>`;
  }
  function article(key,side){
    const entry=data.excerpts[key];
    $("readable").hidden=!entry;
    report("text","");
    if(!entry)return;
    const sections=entry.text.map((v,y)=>`<div class="pair ${y===side?"active":""}"><strong>${kind[y]}${y===side?" · 当前查看":""}</strong><p>${escape(v)}</p></div>`).join("");
    report("text",`${sections}<small>出处　<a target="_blank" rel="noopener noreferrer" href="${escape(entry.url)}">${escape(entry.title)}</a> · ${escape(entry.credit)} · ${escape(entry.license)}${entry.notice?"，许可说明见页末 "+escape(entry.notice):""}。生成组 ${escape(entry.generator)}。</small>`);
  }
  function ledger(item){
    const {tokens,corrections,opposite_tails:t,calibration:h}=item;
    const rows=item.rows.map(v=>`<tr><td>${v.slot}　${escape(v.label)}</td><td>${escape(v.rounded)}</td><td>${v.model}</td><td>${v.human}</td><td>${v.priority}</td></tr>`);
    report("explanation",`<p>${escape(data.prompt)}</p>
      ${rows.length?`<table><thead><tr><th>指标</th><th>当前值</th><th>仅模型</th><th>仅人类</th><th>优先级</th></tr></thead><tbody>${rows.join("")}</tbody></table>`:`<p>${escape(data.empty)}</p>`}
      <p class="muted">优先级由两侧计数差的绝对值除以计数和加 12，再乘 1,000 取整。不同指标可能相关，行数不能视为独立证据数量。</p>
      <pre>${escape(item.explanation)}</pre>
      <p>在给定前面已核实文字时，逐一核对 ${tokens} 个词元，其中 ${corrections} 处需要校正。以上为核实后的依据。</p>
      <p>隐藏一行后仍保留表中其他行，重新核实说明并读取分差。同方向变化至少 0.08 才通过。使用同表计数比简易加总，另校准得到 ${chance(item.simple_probability)}。</p>`);
    const results=h.results.map((q,i)=>`<tr><td>${i+1}</td><td>${number(q.remaining)}</td><td>${chance(q.p,2)}</td><td>${short[q.direction]}</td></tr>`).join("");
    report("refits",`<p>原始分差 ${sign(item.raw)}。按两类各半，校准对数几率 = ${decimal(d.cal.offset,5)} + ${decimal(d.cal.slope,5)} × 原始分差。改变先验时另加先验对数几率。</p>
      <p>校准集两侧各 ${number(d.cal.n)} 件。历史样本分数不低于当前值的加一尾部比例为 ${pct(t.model,2)}。模型稿分数不高于当前值的对应比例为 ${pct(t.human,2)}。给出明确方向时只用相反来源的比例。</p>
      <p>依次去掉一块校准组重算，${h.blocked} 次最低数量、斜率或开发条件未达标。下表中的变化只表示这些试算，不能当成置信区间。</p>
      <table><thead><tr><th>移除块</th><th>剩余对数</th><th>模型估计</th><th>结论</th></tr></thead><tbody>${results}</tbody></table>`);
  }
  function display(){
    message(null);
    const empty=!filtered.length;
    $("empty").hidden=!empty;
    $("item").hidden=empty;
    $("prev").disabled=$("next").disabled=filtered.length<2;
    $("where").textContent=number(empty?0:cursor+1)+" / "+number(filtered.length)+" 件";
    if(empty){
      selected=null;
      const mode=$("mode").value;
      showBand(mode.startsWith("b")?Number(mode.slice(1)):null);
      return;
    }
    const current=filtered[cursor];
    selected=peer?pop.items[2*current.i+1-current.side]:current;
    const {side,i,q,balanced,band}=selected;
    if(peer)message("正在查看筛选范围外的同题另一件。上一件和下一件仍按原条件浏览。");
    const v=record(),trial=v.calibration;
    $("human").setAttribute("aria-pressed",side===0);
    $("machine").setAttribute("aria-pressed",side===1);
    report("position",`<b>题号 ${i+1}</b>历史依据 ${v.historical_anchor} 年`);
    let kindText=q.direction==="uncertain"?"暂缓判断":(side===1)===(q.direction==="model")?"判定符合已知来源":side?"模型稿被判成人类":"历史样本被误报";
    $("verdict").className="verdict "+q.direction;
    report("verdict",`<div class="wide-row"><b class="status">${escape(v.conclusion)}</b><b class="big">${chance(q.p)}</b></div>
      <div class="ruler"><i style="left:${q.p*100}%"></i></div><div class="axis"><span>偏人类</span><span>模型来源条件估计</span><span>偏模型</span></div>
      <p><b>${kindText}。</b>模型先验 ${pct(prior,0)}，两类各半时估计为 ${chance(balanced)}。</p>
      ${v.reasons.length?`<p>${v.reasons.map(escape).join("、")}。</p>`:""}
      <p class="muted">依次留出一块校准组，${trial.n} 次估计${endpoints(trial)}，结论有 ${trial.changed} 次与原判不同，含暂缓。</p>`);
    $("risk-flag").hidden=!v.ranking_reversed;
    $("risk-flag").textContent=v.ranking_reversed?v.transfer:"";
    $("stream").hidden=!v.alert_stream;
    report("stream-text",v.alert_stream?alertNote(v.alert_stream):"");
    article(v.case,side);
    $("support").textContent="训练参照 "+number(d.train)+" 对";
    report("reasons",rationale(v,"model")+rationale(v,"human"));
    ledger(v);
    report("repro",`编号 ${escape(v.case)} · 命令行从 0 编号<code>${escape(v.command)}</code>`);
    showBand(band);
  }
  function file(text,type,filename){
    const blob=new Blob([text],{type:type+";charset=utf-8"});
    const url=URL.createObjectURL(blob);
    const a=document.createElement("a");
    a.href=url;a.download=filename;
    document.body.appendChild(a);a.click();a.remove();
    window.setTimeout(()=>URL.revokeObjectURL(url),8000);
  }
  function save(v,kind){
    const key=`Origin24-${v.domain}-${v.index+1}-${v.side?"model":"human"}-${Math.round(100*v.prior)}pct.${kind}`;
    if(kind==="json")file(JSON.stringify(v,null,2),"application/json",key);
    else{
      const lines=[
        `Origin24　${v.label}　第 ${v.index+1} 题 · ${v.known_source}`,
        `编号 ${v.case} · 历史依据 ${v.historical_anchor} 年 · 留出测试重放`,
        v.conclusion+"　模型来源条件估计 "+chance(v.probability,2),
        `模型先验 ${pct(v.prior,0)}，两类各半时估计为 ${chance(v.balanced_probability,2)}。`,
        ...(v.reasons.length?[v.reasons.join("、")+"。"]:[]),"",
        `已核对的简短依据 · 训练参照 ${number(v.reference_pairs)} 对`, v.explanation,
        "同档计数忽略两边均落入或均未落入该档的训练对。",
        ...Object.values(v.leaders).map(f=>`隐藏 ${f.slot} 后估计为 ${chance(f.without,2)}。保留时分差相对隐藏时为 ${sign(f.change)}，${f.confirmed?"通过":"未通过"}方向复核。`),
        ...Object.values(v.leaders).map(f=>f.slot+" · "+f.transfer.label+"。"+f.transfer.description),
        `逐词元核对 ${v.tokens} 处，校正 ${v.corrections} 处。`,
        `依次移除校准组后，${v.calibration.n} 次试算${endpoints(v.calibration)}，其中 ${v.calibration.changed} 次结论有变。`,
        ...(v.alert_stream?[v.alert_stream.note]:[]),
        ...(v.generator_shift?[v.generator_shift.description]:[]),
        ...(v.transfer?[v.transfer]:[]),
        "",v.command,v.caution
      ];
      file(lines.join("\r\n"),"text/plain",key);
    }
  }
  function csv(){
    const rows=[["领域","题号","样本编号","历史依据年份","已知来源","先验","疑似概率","各半时估计","结论","限制","偏模型线索","偏人类线索","说明校正词元数"]];
    for(const t of pop.items){
      const pair=d.samples[t.i],r=pair[t.side+4],q=t.q;
      const {leaders}=reader.showTable(d,r,prior,q);
      rows.push([d.label,t.i+1,"id-"+pair[0],pair[1],kind[t.side],prior,q.p,t.balanced,
        data.labels[q.direction],q.reasons.map(k=>data.reasons[k]).join("、"),
        leaders.model?.label||"",leaders.human?.label||"",r[4]]);
    }
    const encode=v=>'"'+String(v).replace(/^[=+@\-\t\r]/,"'"+String(v)[0]).replace(/"/g,'""')+'"';
    file("\ufeff"+rows.map(row=>row.map(encode).join(",")).join("\r\n")+"\r\n","text/csv","Origin24-"+d.id+"-"+Math.round(100*prior)+"pct.csv");
  }
  try{init();}catch(error){$("fatal").hidden=false;$("fatal").textContent="读取受阻。"+error.message;throw error;}
})();
