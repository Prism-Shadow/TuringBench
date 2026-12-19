function setupEdits(){
  const points=data.edits;
  if(!points?.length)return;
  $("edits").hidden=false;
  const cohort=$("edit-cohort"),engine=$("edit-engine"),step=$("edit-step");
  const graph=$("edit-graph"),axis=$("edit-axis");
  const names={"gemini-2.5-flash":"Gemini 2.5 Flash","gpt-5.4":"GPT-5.4","gpt-5.4-nano":"GPT-5.4 nano","qwen3-8b":"Qwen3 8B"};
  const verbs={none:"历史原稿",polish:"润色",paraphrase:"改述",style:"调整风格",compress:"压缩",expand:"扩写"};
  const label=p=>p.step?`第 ${p.step} 次 · ${verbs[p.operation]}`:verbs.none;
  const xPos=j=>(j+.5)/9*100;
  const yPos=p=>(1-p)*100;
  const value=(p,k)=>pct(p[k],2);
  let rows=[];
  function models(){
    const options=Object.keys(names).filter(k=>points.some(t=>t.model===k&&t.cohort===cohort.value));
    engine.innerHTML=options.map(k=>opt(k,names[k],engine.value===k)).join("");
    series();
  }
  function series(){
    const chosen=step.value===""?4:Number(step.value);
    rows=points.filter(p=>p.model===engine.value&&p.cohort===cohort.value).sort((a,b)=>a.step-b.step);
    step.innerHTML=rows.map(p=>opt(p.step,label(p),p.step===chosen)).join("");
    const path=(k)=>rows.map(p=>xPos(p.step)+","+yPos(p[k])).join(" ");
    graph.innerHTML=[0,25,50,75,100].map(n=>`<span class="e-grid" style="top:${100-n}%"><small>${n}%</small></span>`).join("")+
      '<div class="e-marker"></div>'+
      `<svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none"><polyline points="${path("ratio")}" class="e-dash"/><polyline points="${path("probability")}"/></svg>`+
      rows.map(p=>`<i class="e-dot" style="left:${xPos(p.step)}%;top:${yPos(p.probability)}%"></i><i class="e-dot e-square" style="left:${xPos(p.step)}%;top:${yPos(p.ratio)}%"></i>`).join("");
    graph.setAttribute("role","img");
    graph.setAttribute("aria-label","各版本平均来源分数和编辑覆盖率。请用图下的版本按钮查看读数。");
    axis.innerHTML=rows.map(p=>`<button type="button" aria-label="${label(p)}" title="${label(p)}">${p.step||"原"}</button>`).join("");
    for(const [j,b] of Array.from(axis.children).entries())b.onclick=()=>choose(j);
    draw();
  }
  function choose(j){
    step.value=String(Math.max(0,Math.min(rows.length-1,j)));
    draw();
  }
  axis.onkeydown=e=>{
    if(!["ArrowLeft","ArrowRight","Home","End"].includes(e.key))return;
    e.preventDefault();
    const index=Array.from(axis.children).indexOf(e.target);
    choose(e.key==="Home"?0:e.key==="End"?8:index+(e.key==="ArrowRight"?1:-1));
    axis.children[Number(step.value)].focus();
  };
  graph.onclick=e=>{
    const box=graph.getBoundingClientRect();
    choose(Math.floor(9*(e.clientX-box.left)/box.width));
  };
  function draw(){
    const i=Number(step.value),p=rows[i],prev=rows[i-1],c=p.counts;
    graph.querySelector(".e-marker").style.left=xPos(i)+"%";
    graph.querySelectorAll(".e-dot").forEach((v,j)=>v.classList.toggle("picked",Math.floor(j/2)===i));
    Array.from(axis.children).forEach((b,j)=>b.setAttribute("aria-pressed",String(j===i)));
    const move=(a,b)=>Math.abs(a-b)<.00005?"基本不变":(a>b?"上升 ":"下降 ")+Math.abs((a-b)*100).toFixed(2)+" 个百分点";
    const shift=prev?`与上一版相比，平均分${move(p.probability,prev.probability)}，编辑覆盖率${move(p.ratio,prev.ratio)}。`:"这是未经本轮操作的原稿。来源分数可能高于零。";
    const detail=prev&&c.up?`其中 ${number(c.up)} 篇覆盖率增加，有 ${number(c.fall_if_up)} 篇的分数反而下降。`:"";
    $("edit-foot").textContent=`${p.n} 篇摘要，${p.groups} 个第一作者组。图中为各版本的均值。`+
      (cohort.value==="all"?"不同编辑模型覆盖的论文不同。":"三款模型共用同一批原稿。");
    $("edit-info").innerHTML=`<div class="row"><h3>${label(p)}</h3><small>${p.n} 篇</small></div>
      <div class="e-stats">${metric("平均来源分数",value(p,"probability"))}${metric("编辑覆盖率",value(p,"ratio"))}</div>
      <p>${shift}${detail}</p>
      <div class="e-counts"><span>提示模型 <b>${c.review_alert}</b></span><span>证据不足 <b>${c.uncertain}</b></span><span>提示人类 <b>${p.n-c.review_alert-c.uncertain}</b></span></div>
      <div class="e-segments" aria-hidden="true"><i style="width:${pct(p.review_alert,3)}"></i><i style="width:${pct(p.uncertain,3)}"></i><i></i></div>
      <p class="hint">证据不足占 ${value(p,"uncertain")}。原文模型在 ${c.truncation} 篇中只读了开头。平均分的 95% 区间为 ${pct(p.interval[0])} 至 ${pct(p.interval[1])}。</p>`;
    $("edit-rows").innerHTML=table(["版本","平均分","编辑覆盖","提示模型","证据不足","提示人类","只读开头"],
      rows.map(q=>tr([label(q),value(q,"probability"),value(q,"ratio"),value(q,"review_alert"),value(q,"uncertain"),pct(1-q.review_alert-q.uncertain,2),number(q.counts.truncation)],q.step===i)));
  }
  cohort.onchange=models;engine.onchange=series;step.onchange=draw;
  models();
}
