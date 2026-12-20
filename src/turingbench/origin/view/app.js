"use strict";
  const $ = id=>document.getElementById(id);
  const data=JSON.parse($("study").textContent);
  const domains=data.domains;
  const domainsById=Object.fromEntries(domains.map(d=>[d.id,d]));
  const families={all:"全部",behavior:"行为",social:"社交",visual:"视觉",writing:"写作",extension:"扩展"};
  let genreOptions={};
  const method={counts:"中文计数说明",constant:"固定 50%",scale:"单一规模",reference:"统计对照",lora:"微调模型",direct:"原文模型",archive:"历史版原文",review:"联合复核",passages:"逐段复算",agreement:"两种读法核对"};
  const labelText=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const chance=p=>p<.001?"＜0.1%":p>.999?"＞99.9%":pct(p);
  const pct=(v,n=1)=>Number.isFinite(v)?(100*v).toFixed(n)+"%":"—";
  const fmt=(v,n=3)=>Number.isFinite(v)?v.toFixed(n):"—";
  const number=v=>Number.isFinite(v)?v.toLocaleString("en-US"):"—";
  const small=v=>!Number.isFinite(v)?"—":Math.abs(v)<1e-8?"0":Number(v.toPrecision(4)).toString();
  const signed=(v,n=3)=>Number.isFinite(v)?(v>0?"+":"")+fmt(v,n):"—";
  const interval=v=>v?`${fmt(v[0])} – ${fmt(v[1])}`:"样本分组不足";
  const ci=(r,k)=>interval(r?.interval?.[k]);
  const main=(d,e=data.engine)=>d.scores.find(r=>r.engine===e&&r.split==="test"&&r.kind==="main");
  const opt=(a,b,s=false)=>`<option value="${labelText(a)}"${s?" selected":""}>${labelText(b)}</option>`;
  const avg=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
  const notice=s=>`<div class="notice">${s}</div>`;
  const table=(headers,rows)=>`<div class="overflow"><table><thead><tr>${headers.map(a=>`<th scope="col">${a}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
  const tr=(cells,active=false)=>`<tr${active?' class="active"':""}>${cells.map(v=>`<td>${v}</td>`).join("")}</tr>`;
  const metric=(title,v)=>`<div><small>${title}</small><b>${v}</b></div>`;
  const macro=data.macro[data.engine];
  let chosen=domainsById.poster||domains[0];
  let family="all", live=false, liveEngine=null, inputMode="demo", side=0;
  const views=["overview","domains","gallery","analyze"];
  const firstDomain=()=>domainsById.fiction||domains[0];
  /*__LAYOUT__*/
  /*__GALLERY__*/
  /*__ALERTS__*/
  /*__MATCHED__*/
  /*__EDITS__*/
  /*__CINEMA__*/
  for (const tag of document.querySelectorAll(".engine-name"))tag.textContent=method[data.engine];
  function overviewChart(){
    const base=Object.keys(families).slice(1,-1);
    const rows=base.map(f=>[f,domains.filter(q=>q.family===f)]).filter(([,r])=>r.length);
    const dataMin=Math.min(.4,...rows.flatMap(([,r])=>r.map(q=>main(q).auc)));
    const left=Math.floor(dataMin*5)/5,x=v=>100+(v-left)/(1-left)*332;
    const h=rows.length*44+44;
    let grid="";
    for(let i=Math.round(left*10);i<=10;i++){
      const value=i/10;
      if(i%2!==0&&i!==5)continue;
      grid+=`<line x1="${x(value)}" x2="${x(value)}" y1="12" y2="${h-30}" stroke="${i===5?"#a6c6b6":"#38665c"}" stroke-dasharray="${i===5?"3 4":"0"}"/>
        <text x="${x(value)}" y="${h-9}" fill="#c1d7cd" text-anchor="middle" font-size="13">${value.toFixed(1)}</text>`;
    }
    let dots="";
    rows.forEach(([f,items],i)=>{
      const y=30+44*i;
      const mean=avg(items.map(d=>main(d).auc));
      dots+=`<text x="0" y="${y+5}" fill="#f2f8ec" font-size="15">${families[f]}</text>
      <line x1="65" x2="${x(1)}" y1="${y}" y2="${y}" stroke="#528076" stroke-width="1"/>
      <text x="514" y="${y+5}" font-size="16" fill="#fff4e3" text-anchor="end">${fmt(mean)}</text>`;
      const offsets=[];
      for(const d of items.slice().sort((a,b)=>main(a).auc-main(b).auc)){
        const v=main(d).auc;
        const dx=x(v);
        const dy=[0,-10,10,-17,17].find(b=>offsets.every(([t,u])=>Math.hypot(dx-t,b-u)>10))??0;
        offsets.push([dx,dy]);
        dots+=`<a href="#domains/${d.id}" aria-label="${d.label} AUC ${fmt(v)}">
          <circle cx="${dx}" cy="${y+dy}" r="5.5" fill="#8ddab9" stroke="#103f38" stroke-width="1.3"><title>${d.label} · ${fmt(v)}</title></circle>
          </a>`;
      }
      dots+=`<path d="M${x(mean)},${y-10}v20" stroke-width="3.5" stroke-linecap="round" stroke="#ff946d" pointer-events="none"/>`;
    });
    $("hero-chart").innerHTML=`<div class="row"><strong>${method[data.engine]} · 核心领域 AUC</strong><div class="score">${fmt(macro.auc)}</div></div>
      <div class="row hint"><span>● 各领域　<span style="color:#ffa782">┃</span> 大类均值</span><span>95% 区间 ${ci(macro,"auc")}</span></div>
      <svg viewBox="0 0 522 ${h}" role="group" aria-label="各领域 AUC 分布。选择圆点查看领域数据。">${grid}${dots}</svg>
      <p class="hint">AUC 衡量区分来源的能力。0.5 接近随机排序，越接近 1 区分越好。它不衡量作品好坏。</p>`;
  }
  function drawFindings(){
    const bar=(a,v,f,limit,o)=>`<div class="barrow ${o?"other":""}"><span>${a}</span><i><i style="width:${pct(Math.max(0,Math.min(1,v/limit)),2)}"></i></i><b>${f(v)}</b></div>`;
    const entry=(id,topic,title,r,limit,f,note,delta)=>{
      if(!r)return "";
      const low=r.lower??r.interval?.[0],high=r.upper??r.interval?.[1];
      const key=delta||((v)=>(v>0?"+":"")+f(v));
      const ciText=Number.isFinite(low)?`95% 区间 ${key(low)} 至 ${key(high)}`:"区间不足";
      return `<article class="finding"><span class="topic">${topic}　·　${number(r.n)} ${id==="fiction"?"题":id==="desktop-workflow"?"次":"对"} / ${r.groups} 组</span>
        <h3>${title}</h3><p>${note}</p>${bar("人类",r.human,f,limit,false)}${bar("模型",r.ai,f,limit,true)}
        <div class="tail"><span class="hint">差 ${key(r.diff)}　${ciText}</span>${domainsById[id]?`<a href="#domains/${id}">来源识别 ↗</a>`:""}</div></article>`;
    };
    const gap=v=>`${signed(v*100,2)} 个百分点`;
    const score=v=>fmt(v,2);
    const anchor=(d,k)=>domainsById[d]?.checks.find(r=>r.key===k);
    let cards=[];
    cards.push(entry("poster","文字重排","海报上与背景亮度过近的字迹",anchor("poster","weak_ink"),.12,v=>pct(v,2),
      "固定图片、文案和字形，仅调整文字位置。亮度差很小可能影响阅读，这里没有测量读者的实际阅读速度。",gap));
    cards.push(entry("desktop-workflow","保存时机 · 补充实验","随后关闭文件时，同一文件的保存率",(()=>{
      const r=data.saves.find(q=>q.endpoint==="close"&&q.policy==="tree");
      if(!r)return null;
      return {...r,human:1-r.human,ai:1-r.ai,diff:-r.diff,interval:r.interval.map(v=>-v).reverse()};
    })(),1,pct,"模型只能看到编辑时的历史。随后发生的关闭由真实日志定义。低估保存概率不等于丢失文档。",gap));
    cards.push(entry("fiction","历史读者评分 · 2018 年材料","故事与题目的关联程度",data.ratings.find(r=>r.measure==="Relevance"),5,score,
      "按同一题目比较 10 个早期系统与原作的读者评分，满分 5 分。评分来自 HANNA，单篇评分分歧较大。"));
    cards.push(entry("localization","独立专家标注 · 中译英","译文被标注为有错译的比例",data.ratings.find(r=>r.dataset==="mqm_newstest2020_zhen"&&r.measure==="mistranslation"),1,pct,
      "按文档重采样。WMT 2020 专业评审中，先按评审者、再按片段内的系统平均。主研究的翻译方向是英译中。",gap));
    cards.push(entry("game-exploration","空间探索 · 补充实验","以平均收益为目标时的表现",data.grid.find(r=>r.policy==="spatial"&&r.target==="mean"&&r.cluster==="group"),100,score,
      "同地图、起点和步数，每个测试任务重跑 32 次。按人计算区间包含零，小样本不足以确定稳定差距。"));
    cards.push(entry("slide-aesthetics","文字重排","幻灯片上与背景亮度过近的字迹",anchor("slide-aesthetics","weak_ink"),.12,v=>pct(v,2),
      "同样的排版策略在幻灯片上结果有所不同。单页文字对比度不足以评价整份演示稿的美感或叙事。",gap));
    $("findings").innerHTML=cards.join("");
    $("totals").innerHTML=[
      [number(data.counts.pairs),"主要配对数，含扩展和外部集"],
      [number(data.counts.groups),"按来源识别的分组数"],
      [number(data.counts.test_pairs),"留出测试配对数，含扩展领域"],
      [pct(macro.coverage),"核心领域平均判定率"]
    ].map(([v,k])=>`<div><b>${v}</b><span>${k}</span></div>`).join("");
    $("methods").innerHTML=[
      ["配对和分组怎样计算","每条主要记录包含一份历史人类材料和一份模型产物。按作者、原作、参与者、会话、任务或采集日分组。补充变体、同题重复评分与单类压力测试不重复计入。历史收录时间只能证明材料已存在，无法排除早期自动化或多人协作。"],
      ["怎样读区间、误报率和拒判率",`每次重抽一个完整分组，保留组内配对。来源主表按领域做 ${number(data.draws)} 次重采样，以 2.5% 和 97.5% 分位点为界。误报率是在真人材料中判为模型的比例。主阈值只按校准集选取。实际输出还要求有足够数据支持，证据弱则暂不判定。`],
      ["为什么不能根据几条线索认定作者","表面特征可能反映年代、体裁、长度和采集流程。微调模型从单份材料的分箱统计中选择支持和相反线索，候选贡献由统计模型估计。它没有访问作者、历史版本或配对答案。概率适用于同类参照分布，不代表对制作过程的核实。"],
      ["如何理解人机协写的分数","历史协写档案 CoAuthor 中，有 109 篇创意写作同时包含低、高两档机器插入片段。即使高档中至少一半字符由接口插入，原文模型的平均分也只有 0.197。来源分数不能换算成机器写作占比。"],
      ["人类评分和自动评审分别能证明什么","HANNA、USR 和 WMT 的评分只适用于各自的材料和历史系统。本轮模型盲评按两种顺序比较同题作品。用两份完全相同的文字复核时，一位评审在 576 题中没有一次稳定判平。不能把机器偏好当作读者偏好。"]
    ].map(([title,body])=>`<details><summary>${title}</summary><p>${body}</p></details>`).join("");
  }
  function scenario(){
    const prior=+$("rate").value/100;
    $("rateout").textContent=pct(prior,0);
    const hit=1000*prior*macro.issued_tpr,fp=1000*(1-prior)*macro.issued_fpr;
    const share=fp+hit>0?fp/(fp+hit):null;
    $("scenario").innerHTML=`<div class="row"><strong>提示中的人类材料占比</strong><b>${pct(share)}</b></div>
      <div class="strip"><i style="width:${pct(share??0,2)}"></i></div>
      <p>每 1,000 份材料，预计 <strong class="negative">${fmt(fp,1)} 份人类材料被误报</strong>，<strong class="positive">${fmt(hit,1)} 份模型产物被检出</strong>。这里固定检测规则，包含拒判。</p>`;
  }
  const variants={unseen:"排除训练中出现过的内容",similar_length:"长度差异较小",unclipped:"排除截断",no_self_report:"排除自报来源",
    both_pass:"两份代码均通过",stripped:"去标点和大小写",equal:"取等长开头",plain:"格式规整",jpeg:"JPEG 重编码",narrow:"降低采样率",
    paraphrase:"改写版本",synonym:"近义替换",active:"只保留非等待操作",no_op:"统一无效移动",phi:"Phi-4 mini","q4-qa":"Qwen3-4B","human-human":"双真人协作",all:"全部"};
  function buttons(root,key,value){
    for(const item of root.querySelectorAll("button"))item.setAttribute("aria-pressed",item.dataset[key]===String(value)?"true":"false");
  }
  function domainRows(reset=false){
    const rows=domains.filter(r=>family==="all"||family===r.family);
    const order=$("sort").value;
    if(order!=="default")rows.sort((a,b)=>order==="n"?main(b).real-main(a).real:main(b)[order]-main(a)[order]);
    if(!rows.includes(chosen))chosen=rows[0];
    buttons($("families"),"family",family);
    $("domainrows").innerHTML=rows.map(d=>{
      const v=main(d),base=main(d,"scale");
      const ap=v.interval?.auc;
      const band=ap?`<i class="ci" style="left:${pct(ap[0],2)};width:${pct(ap[1]-ap[0],2)}"></i>`:"";
      return `<button type="button" class="drow" data-domain="${d.id}" aria-pressed="${chosen===d}" aria-label="${d.label}，AUC ${fmt(v.auc)}，误报率 ${pct(v.fpr)}" title="95% 区间 ${ci(v,"auc")}">
        <span>${d.label}</span>
        <span class="plot">${band}<i class="diamond" style="left:${pct(base.auc,2)}"></i><i class="circle" style="left:${pct(v.auc,2)}"></i></span>
        <span>${fmt(v.auc)}</span><span>${pct(v.fpr)}</span></button>`;
    }).join("");
    if(reset)$("domainrows").scrollTop=0;
    const selected=$("domainrows").querySelector("[aria-pressed=true]");
    if(selected){
      const area=$("domainrows"),a=selected.getBoundingClientRect(),rect=area.getBoundingClientRect();
      if(a.bottom>rect.bottom||a.top<rect.top)area.scrollTop+=a.top-rect.top-rect.height/2+a.height/2;
    }
    detail();
  }
  function detailsTable(d){
    const other=d.scores.filter(r=>r.engine===data.engine&&r.split!=="dev"&&r.split!=="cal"&&(r.kind!=="main"||r.split==="external"));
    if(!other.length)return "";
    const names={main:"外部资料",lang:"语言",model:"生成器",other:"其他生成器",stress:"扰动",subset:"子集",collection:"补充",original_mixture:"原始混合"};
    const rows=other.map(r=>tr([labelText((r.split==="external"&&r.kind!=="main"?"外部 · ":"")+(names[r.kind]||r.kind)+" / "+(variants[r.name]||r.name)),
      `${r.real} / ${r.synthetic}`,fmt(r.auc),pct(r.fpr),pct(r.tpr)]));
    return `<details><summary>换来源、换生成器或改变素材后</summary>
      <p class="hint">“—” 表示缺少对应类别。相同人类对照会重复用于不同模型，子集之间有重合。</p>
      ${table(["比较条件","人类 / 模型","AUC","误报","检出"],rows)}</details>`;
  }
  function guideNumbers(g){
    if(!g)return "";
    const cards=g.comparison.map(e=>`<div class="guide-stat">
      <strong>${labelText(e.name)}</strong><p>${labelText(e.values)}</p>
      <small>${number(e.n)} 对 / ${number(e.groups)} 组　q ${labelText(e.adjusted)}</small>
    </div>`).join("");
    return `<p class="hint">历史人类 → 主任务模型 · 从已公布的 197 项比较中选两项说明，q 已按全部比较校正。</p>
      <div class="guide-grid">${cards}</div><p><strong>自己核对</strong>　${labelText(g.review)}</p>`;
  }
  function detail(){
    const d=chosen,r=main(d);
    const all=["constant","scale","reference","lora"].map(k=>main(d,k)).filter(Boolean);
    const bars=all.map(x=>tr([method[x.engine],fmt(x.auc),fmt(x.brier),pct(x.ece),pct(x.fpr),pct(x.tpr)],x.engine===data.engine));
    const checks=d.checks.map(item=>`<div class="measure">
      <div class="row"><strong>${labelText(item.measure)}</strong><b>Δ ${signed(item.diff)}</b></div>
      <p>人类 ${small(item.human)}　模型 ${small(item.ai)}　·　${item.n} 对 / ${item.groups} 组</p>
      <p>差值 95% 区间 ${Number.isFinite(item.lower)?`${small(item.lower)} 至 ${small(item.upper)}`:"分组不足"}　<span class="${item.q!=null&&item.q<.05?"positive":""}">q ${small(item.q)}</span></p></div>`).join("");
    const sets=[["train","训练"],["dev","开发"],["cal","校准"],["test","测试"],["external","外部"]].filter(([k])=>d.counts[k]);
    const sizes=table(["划分",...sets.map(x=>x[1])],[tr(["配对数",...sets.map(([k])=>number(d.counts[k]))]),tr(["分组数",...sets.map(([k])=>number(d.groups[k]))])]);
    const warnings=d.blockers.length?notice("门槛未通过，单份材料暂不判定。"+d.blockers.join("、")+"。"):"";
    const blind=d.judges;
    const auto=d.automatic;
    const coverage=d.scope?`<p class="guide-summary">${labelText(d.guide.summary)}</p><details class="scope"><summary>领域清单第 ${d.scope.row} 行 · 测了什么</summary>
      <p><strong>原问题</strong>　${labelText(d.scope.question)}</p><p><strong>实测</strong>　${labelText(d.scope.measured)}</p>
      <p><strong>边界</strong>　${labelText(d.scope.limit)}</p>${guideNumbers(d.guide)}</details>`:"";
    const headline=`<div class="row"><span class="pill">${families[d.family]}</span><span class="id">${d.id}</span></div>
      <h2>${d.label}</h2><p class="hint">${d.limits.join(" ")}</p>${coverage}${warnings}
      <div class="measure-grid">${metric("测试配对",number(r.real))}${metric("测试分组",number(r.groups))}${metric("判定率",pct(r.coverage))}</div>
      <div class="row"><strong>${method[data.engine]} AUC　${fmt(r.auc)}</strong><small>95% 区间 ${ci(r,"auc")}</small></div>
      <p class="hint">人类对照记录年份 ${d.years[0]}–${d.years[1]}。年份可能指档案收录或早期版本。</p>
      <h3>同一测试集上的方法对比</h3>${table(["方法","AUC","Brier","ECE","误报","检出"],bars)}
      <p class="hint">Brier 和 ECE 越低越好。前者是概率的平均平方误差，后者按十分档比较预测与实际比例。误报和检出按校准阈值统计。</p>
      <p class="hint">应用全部拒判条件，${method[data.engine]}误报 ${pct(r.issued_fpr)}，检出 ${pct(r.issued_tpr)}。在给出方向的材料中，错误比例 ${pct(r.selective_error)}。</p>
      ${auto?`<h3>不知道领域时</h3><p class="hint">自动选对领域 ${pct(auto.route_accuracy)}。包含分错的材料，AUC ${fmt(auto.auc)}，可判定 ${pct(auto.coverage)}，误报 ${pct(auto.issued_fpr)}，检出 ${pct(auto.issued_tpr)}。</p>`:""}
      <details><summary>查看样本划分与校准</summary>${sizes}
      ${table(["概率档","材料数","平均预测","实际模型比例"],(r.calibration_curve||[]).map(t=>tr([`${t.bin*10}–${t.bin*10+10}%`,number(t.n),pct(t.pred),pct(t.rate)])))}</details>
      ${detailsTable(d)}
      <div class="ctas"><a class="secondary" href="#analyze/${d.id}">回放一对材料 <span>↗</span></a></div>`;
    const vote=blind?`<details><summary>两位模型评审交换顺序后的意见</summary>
      <p>对 ${blind.n} 对材料，两位评审在两种顺序下都选择人类版本 ${blind.human_wins} 对，都选择模型版本 ${blind.model_wins} 对，其余 ${blind.unresolved} 对无法一致判定。</p>
      <p>四次输出均符合格式且一致选择人类 ${blind.strict_human} 对，选择模型 ${blind.strict_model} 对。模型偏好有位置和家族偏差，不能视为读者意见。</p></details>`:"";
    $("detail").innerHTML=headline+vote+`<h3>同题对照的实测差异</h3>
      <p class="hint">Δ 表示模型减人类，正负号只表示数值方向。q 为多重比较校正后的值。把比例乘 100 可换算为百分数。</p>${checks}`;
  }
  function setupFilters(){
    $("families").innerHTML=Object.entries(families).filter(([k])=>k==="all"||domains.some(d=>d.family===k)).map(([k,v])=>`<button type="button" data-family="${k}">${v}</button>`).join("");
    $("families").onclick=e=>{
      const btn=e.target.closest("[data-family]");
      if(!btn)return;
      family=btn.dataset.family;
      domainRows(true);
      history.replaceState(null,"",`#domains/${chosen.id}`);
    };
    $("sort").onchange=()=>domainRows(true);
    $("domainrows").onclick=e=>{
      const btn=e.target.closest("[data-domain]");
      if(!btn)return;
      chosen=domainsById[btn.dataset.domain];
      buttons($("domainrows"),"domain",chosen.id);
      history.replaceState(null,"",`#domains/${chosen.id}`);
      detail();
      if(innerWidth<=860)$("detail").scrollIntoView({block:"start"});
    };
  }
  function reasonCard(e){
    if(Number.isFinite(e.neutral)){
      const changes=e.perturbations||[];
      const peak=changes.slice().sort((a,b)=>Math.abs(b.probability_change)-Math.abs(a.probability_change))[0];
      return `<div class="reason"><div class="row"><strong>片段 ${number(e.index)} · ${number(e.units)} 字词</strong><b>${signed(100*e.probability_change,2)} 个百分点</b></div>
        <p class="excerpt">${labelText(e.excerpt)}</p>
        <p>该段贡献归零后为 ${chance(e.neutral)}。对数几率贡献 ${signed(e.effect)}。</p>
        ${peak?`<p>本段试删三处，变动最大的一处为「${labelText(peak.excerpt)}」。删去后为 ${chance(peak.without)}。</p>`:""}</div>`;
    }
    if(e.fragment){
      const message=e.confirmed?"初选获支持":"删段复核发现";
      return `<div class="reason"><div class="row"><strong>片段 ${labelText(e.fragment)} · ${message}</strong><b>${signed(100*e.probability_change,2)} 个百分点</b></div>
        <p class="excerpt">${labelText(e.excerpt)}</p><p>删除这一段后，模型来源估计为 ${chance(e.without)}。差值按完整值减去删段值计算。</p></div>`;
    }
    const [lo,hi]=e.training_bin;
    const limits=`[${lo===null?"−∞":small(lo)}, ${hi===null?"∞":small(hi)})`;
    const examples=e.examples?.length?`<p>材料中的匹配　${e.examples.map(labelText).join("、")}</p>`:"";
    const ablated=e.ablation?`<p class="ablation ${e.ablation.status==="consistent"?"":"caution"}">移除此项后为 ${chance(e.ablation.without)}。${labelText(e.ablation.description)}。</p>`:"";
    return `<div class="reason">
      <div class="row"><strong>${labelText(e.measurement)}　${small(e.value)}</strong>
      <b class="${e.effect>0?"negative":"positive"}">${signed(e.effect)}</b></div>
      <p>在训练集中，落入 ${limits} 这一档的模型产物占 ${pct(e.model_frequency)}，人类材料占 ${pct(e.human_frequency)}。</p>${e.peers?`<p>${labelText(e.peers.note)}</p>`:""}${examples}${ablated}${measurementTrace(e.trace)}${imageTrace(e.image_measure)}${computation(e.computation)}</div>`;
  }
  function addChecks(r) {
    const photo=r.photo_review;
    const extra=[visualGrid(r.visual)];
    if(r.ledger){
      const a=r.ledger,rank=r.group_check;
      extra.push(`<section class="check-panel"><h3>复算整篇估计</h3>
        <p>已读 ${number(a.retained)} / ${number(a.units)} 个字词。${labelText(a.note)}</p>
        ${table(["段号","分差","权重","贡献","贡献归零后"],a.items.map(item=>tr([number(item.index),signed(item.margin,2),pct(item.weight),signed(item.effect),chance(item.neutral)])))}
        <p>含先验截距 ${signed(a.intercept)}，斜率 ${fmt(a.slope)}。合计 ${signed(a.log_odds)}，换算为 ${chance(a.probability)}。</p>
        <details><summary>每段原文与试删结果</summary>
        ${a.items.map(it=>`<article class="reason"><strong>片段 ${number(it.index)}</strong>
          <p class="excerpt">${labelText(it.excerpt)}</p><p>实际读入　${labelText(it.normalized)}</p>
          ${it.perturbations.map(x=>`<p>试删「${labelText(x.excerpt)}」后为 ${chance(x.without)}，原估计减去试删后估计为 ${signed(100*x.probability_change,2)} 个百分点。</p>`).join("")}</article>`).join("")}</details>
        <p>按 ${number(rank.groups)} 个校准组复核，人类高分尾部排名 ${pct(rank.human_tail,2)}，模型低分尾部排名 ${pct(rank.model_tail,2)}。排名不超过 5% 时排除相应来源。还需满足其他判定条件。</p>
        <p class="hint">同域测试中 ${number(r.test.groups_affected)} / ${number(r.test.groups)} 个组出现过误报。分组可能是原作、作者或题目。</p>
        </section>`);
    }
    if(photo){
      extra.push(`<div class="check-panel"><h3>照片复核</h3><p>对模型来源的估计采用两种视觉编码器。大字显示跨领域模型的估计，给出方向时需要通过两边的检查。分数档和 AUC 按跨领域模型统计，判定率和最终误报率按联合复核统计。</p>
        ${table(["图像版本","视觉模型估计"],photo.views.map(v=>tr([labelText(v.description),chance(v.probability)])))}</div>`);
    }
    if(r.archive_check){
      const hist=r.archive_check;
      extra.push(`<section class="check-panel"><h3>在旧照片中有多罕见</h3>
        <p>取当前文件及两种重存版本中最低的视觉分数，按两类各半估计为 ${pct(hist.score,2)}。每张参照照片则取三种加工历史中最容易引发误报的一次。</p>
        ${table(["参照档案","原片数","上尾排名"],hist.by_source.map(v=>tr([labelText(v.source),number(v.n),pct(v.rank,2)])))}
        <p>${labelText(hist.note)}</p>
        ${r.photo_history?.external?`<details><summary>换一批老照片，误报有多少</summary>
          <p>按照片张数记录。各行是同一批历史照片在不同处理下被提示为模型来源的张数。</p>
          ${table(["档案","总数","原版","缩小","再压缩","再压缩并查排名"],r.photo_history.external.map(u=>tr([labelText(u.source),number(u.n),number(u.original),number(u.small),number(u.twice),number(u.stricter)])))}
          <p>末列另要求三个档案的上尾排名都不高于 5%。这会把许多模型方向改为证据不足。照片可能本来就经过处理。</p></details>`:""}
        <p class="hint">原判定不变。排名越小，达到这一分数的旧照片越少。已有三组档案不能涵盖新格式、设备或图片主题。</p></section>`);
    }
    if(r.surface_reference){
      const ev=r.surface_reference;
      extra.push(`<details class="check-panel"><summary>${r.engine==="archive"?"历史对照与全文统计":"篇幅校准与全文统计"}</summary>
        <p>全文共 ${number(r.observed_units)} 个字词单元。${r.engine==="archive"?"本版使用同领域的单一校准。":`沿用原来的校准参数时，模型来源估计为 ${pct(r.unadjusted_length_probability)}。本次按字词数与标点情况选择校准参数。`}</p>
        <p>${labelText(r.surface_note)}</p>
          ${r.peers?`<p>${labelText(r.peers.summary)}</p>`:""}
        ${["for_model","against_model"].map(k=>`<h3>${k==="for_model"?"统计模型中提高分数的线索":"统计模型中降低分数的线索"}</h3>${ev[k].length?ev[k].map(reasonCard).join(""):"未检出"}`).join("")}
        </details>`);
    }
    if(r.ablations?.length){
      extra.push(`<details><summary>逐段复核 · ${r.ablations.length} 段</summary>
        <p>正差值表示移除该段后模型来源估计降低。即使概率接近 0 或 1，未校准的原始分数也可能明显改变。</p>
        ${r.ablations.map(it=>`<div class="reason"><div class="row"><strong>片段 ${labelText(it.fragment)}</strong><b>${signed(it.probability_change*100,2)} 个百分点</b></div>
          <p class="excerpt">${labelText(it.excerpt)}</p>
          <p>原始分差变化 ${signed(it.effect)}，删除后估计为 ${chance(it.without)}。</p></div>`).join("")}
        </details>`);
    }
    return extra.join("");
  }
  function measuredPlacement(t) {
    if(!t)return "";
    if(t.reason)return `<details class="check-panel"><summary>本页无法检查三块文字的位置</summary><p>${labelText(t.reason)}</p></details>`;
    const geom=t.geometry;
    const scale=row=>row.map(v=>Math.round(v*1e6));
    const wire={aspect:geom.aspect,fixed:geom.fixed.map(scale),pictures:geom.figures.map(scale),
      blocks:geom.original.map(v=>scale(v.slice(2))),
      settings:[geom.original,geom.snapped].map(rows=>({xy:rows.map(v=>scale(v.slice(0,2))) }))};
    const sorted=t.features.slice().sort((a,b)=>Math.abs(b.contribution)-Math.abs(a.contribution));
    const lead=sorted[0];
    const explain=v=>`<strong>${labelText(v.label)}</strong> 的对数几率贡献为 ${signed(v.contribution)}。将这一项单独改回拟合均值，估计变为 ${chance(v.neutral)}。`;
    return `<section class="independent-layout" id="pdf-layout">
      <div class="kicker">独立检查 <b></b> 三块文字的位置</div>
      <h3>${labelText(t.warning)}</h3>
      <p>${labelText(t.note)}</p>
      <div class="layout-figures">
        ${["页面原位","计分位置 · 网格吸附"].map((v,k)=>`<div class="sample"><strong>${v}</strong>${planImage(wire,k,v)}</div>`).join("")}
      </div>
      <p class="hint">数字标出三块文字。灰色为固定文字，虚线为图像。点击线框可放大。吸附本身可能制造相交。</p>
      <p>重排任务的条件估计为 <strong>${chance(t.probability)}</strong>。${explain(lead)}</p>
      <details class="check-panel"><summary>查看十项读数和提示门槛</summary>
        <p>三块文字按字号和面积选择。高度和宽度以页面尺寸为单位。相交面积按三块总面积折算，再加一取自然对数。中心距页顶越大就越靠下。</p>
        ${table(["测量","当前值","拟合均值","贡献","改回均值后"],sorted.map(e=>tr([labelText(e.label),fmt(e.value),fmt(e.center),signed(e.contribution),chance(e.neutral)])))}
        <p>各项贡献加上截距 ${signed(t.intercept)}，得到对数几率 ${signed(t.score)}。相关读数不能视为独立证据。</p>
        <p>以 ${t.reference_authors} 个校准作者组各自最高的人类分数为参照。加一后的历史组高分尾部比例为 ${pct(t.tail,2)}。要求至少 19 组，尾部比例不高于 5%，且计分至少 80% 才提示。没有提示也无法确认作者。</p>
      </details>
    </section>`;
  }
  function distancePanel(t){
    if(!t)return "";
    const far=t.state==="far";
    const labels={far:"这份素材与两类参照都相距较远",insufficient:"参照的来源组较少",ordinary:"与两类训练材料的距离"};
    const row=(key,name)=>{
      const q=t[key];
      return tr([name,number(q.no_closer)+" / "+number(t.groups),pct(q.rank,2),fmt(q.squared)]);
    };
    const impact=(k,name)=>{
      const q=t[k];
      return '<p>与'+name+'参照比较，去掉「'+labelText(q.description)+'」使距离平方下降最多，减少 '+fmt(q.drop)+'。</p>';
    };
    return (far?notice(labelText(t.message)):"")+`<details class="check-panel" id="distance-check">
      <summary>${labels[t.state]}</summary>
      ${far?"":"<p>"+labelText(t.message)+"</p>"}
      <p>用同领域 ${number(t.training)} 对训练材料比较整件素材的测量组合。每一类单独从远到近排，每个校准组只取一道题。</p>
      ${table(["参照","至少同样远 / 组数","加一尾部比例","距离平方"],[row("human","人类"),row("model","模型")])}
      <p>分子、分母各加一得出尾部比例。两边都不高于 5% 时提示核对。比例越小，距离越不寻常。这里无法确认出处，这个比例也不能换算成来源概率。</p>
      ${far?impact("human","人类")+impact("model","模型"):""}
      <p>上述距离没有参与分数计算。即便没有触发提示，也不能排除换领域、编辑或换生成器造成的误判。</p>
    </details>`;
  }
  function shiftPanel(t){
    if(!t)return "";
    const dataset=rows=>table(["生成组","人类稿","模型稿","来源组","均分","档内模型占比"],rows.map(v=>tr([labelText(v.label),number(v.human),number(v.model),number(v.groups),pct(v.score),v.eligible?pct(v.rate):"样本少"])));
    const outside=t.external.map(q=>`<details><summary>外部对照 · ${labelText(q.label)}</summary>
      <p>另取 ${number(q.pairs)} 道题，${number(q.groups)} 个组。每行同一批外部历史稿，分别配三款模型。与原测试题不配对。</p>
      ${dataset(q.rows)}
    </details>`).join("");
    const ranks=t.rows.map(v=>tr([labelText(v.label),pct(v.one_per_group.share),v.one_per_group.interval.map(q=>pct(q)).join(" – ")]));
    return `<section class="shift-panel">
      <h3>换生成器，分数的含义会变吗</h3>
      <p class="hint">${labelText(t.description)}</p>
      <details><summary>查看四组同题计数</summary>
        ${dataset(t.rows)}
        <p>每行共用同一批历史稿。均分以落入这档的全部材料计算。只比较四组都有读数的题目，已排除 ${number(t.excluded)} 题。样本少指该段不足 20 组、10 个有效组，或任一来源涉及不足 5 组。</p>
        <details><summary>另按每个来源组只选一题核对</summary>
          <p>先从 ${number(t.groups)} 组各选一题，再计算各来源进入该档的比例。按两类各半换算。与上表的题目构成不同。</p>
          ${table(["生成组","档内模型占比","保守范围"],ranks)}
          <p>计数界限在本次档案与引擎内对五种来源、十个分数段同时校正，假设组间独立可比。两侧都无落段时省略点估计。这里的范围只说明当时样本的统计不确定性。</p>
        </details>
      </details>
      ${outside}
    </section>`;
  }
  function bandContext(data){
    if(!data)return "";
    const {all:b,script_only:v}=data,auto=data.routing==="auto";
    const scale=pct(data.low,0)+" 至 "+pct(data.high,0);
    if(!b)return notice("在同领域的主测试中，按两类各半计算，"+scale+" 这一档没有可比较的材料。")+shiftPanel(data.shift);
    const script=v&&v.n<b.n&&["en","zh"].includes(data.script)
      ?`在相同文字系统的样本中，人类 ${number(v.human)} 份，模型 ${number(v.model)} 份。`:"";
    return `<section class="band" aria-label="主测试同档分数">
      <div class="row"><b>相同分数段的测试样本</b><b>${scale}</b></div>
      <div class="frequency" aria-hidden="true"><i style="width:${pct(b.human/b.n,4)}"></i></div>
      <div class="row"><span class="positive">人类 ${number(b.human)} 份</span><span class="negative">模型 ${number(b.model)} 份</span></div>
      <p class="hint">按两类各半时的估计分档，包含证据不足的材料。${auto?"自动选入此领域，其中 "+number(b.wrong_domain)+" 份选错。":"人工指定领域。"}共 ${number(b.groups)} 个来源组。${script}</p>
      <details><summary>查看分组与不确定性</summary>
      <p>这档的平均估计为 ${pct(b.mean_score)}，实测模型占比为 ${pct(b.rate)}。对每组给相同权重时，占比为 ${pct(b.equal_group)}。有效组数为 ${fmt(b.effective_groups,1)}。</p>
      <p>${b.interval?"按组重采样的 95% 区间为 "+pct(b.interval[0])+" 至 "+pct(b.interval[1])+"。区间只描述测试样本的构成。":"独立组或某一类来源的样本组不足，不估计区间。" }这些数字不能替代对当前材料的来源核查。</p>
      </details>${shiftPanel(data.shift)}</section>`;
  }

  function saveAnalysis(report,mode){
    const plain=mode==="txt";
    const blob=new Blob([plain?report.brief.text+"\n":JSON.stringify(report,null,2)+"\n"],
      {type:plain?"text/plain;charset=utf-8":"application/json;charset=utf-8"});
    const url=URL.createObjectURL(blob);
    const link=document.createElement("a");
    link.href=url;
    link.download=`Origin24-${report.domain}${report.replayed?"-sample":""}.${mode}`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),30000);
  }
  function endingComparison(report){
    const check=(report.engine==="agreement"?report.readers.review:report).ending_check;
    if(!check)return "";
    const ref=check.reference;
    const op=check.action==="add"?"补上":"去掉";
    const amount=n=>(n>0?"+":"")+(100*n).toFixed(2)+" 个百分点";
    const change=op+"句末的「"+labelText(check.mark)+"」";
    return (check.alert?notice(labelText(check.message)):"")+
      '<details id="ending-check" class="check-panel"><summary>句尾敏感性 · '+change+
      '，估计变化 '+amount(check.delta)+'</summary>'+
      '<p>文字复核原稿 '+pct(check.original,2)+'。'+change+' 后为 '+pct(check.counterfactual,2)+'，'+labelText(check.conclusion)+'。</p>'+
      (check.alert?"":'<p>'+labelText(check.message)+'</p>')+
      '<p>把两种切换顺序取平均，原文读数贡献 '+amount(check.reader)+'，校准贡献 '+amount(check.calibration)+'。</p>'+
      '<p>另测同领域 '+number(ref.pairs)+' 对至多 48 个字词单元的片段。历史侧有 '+pct(ref.human.changed,2)+'、生成侧有 '+
      pct(ref.ai.changed,2)+' 改变判定，包括转入或离开证据不足。</p>'+
      '<p class="hint">'+labelText(check.note)+'</p></details>';
  }
  function formatComparison(report){
    const t=(report.readers?.review||report).format_check;
    if(!t)return "";
    const list=t.terms.map(x=>tr([labelText(x.pattern),number(x.count),signed(x.contribution,4)]));
    list.push(tr(["其余模式合计",number(t.active-t.terms.length)+" 种",signed(t.remainder,4)]));
    return `<details class="check-panel" id="format-check">
      <summary>遮掉具体文字，只看格式会怎样？</summary>
      <p>${labelText(t.note)}</p>
      <p class="hint">□ 汉字　A / a 英文大写 / 小写　0 数字　␣ 空白　◇ 其他字母　○ 其他符号。保留常用标点。</p>
      <div class="format-mask">${labelText(t.preview)}${t.characters>96?"…":""}</div>
      <p class="hint">共 ${number(t.characters)} 个字符${t.characters>96?"，预览前 96 个":""}${t.clipped?"。与读文版一样只取开头":""}。</p>
      <p>先验 ${pct(t.prior,1)} 下，格式对照的模型来源条件估计为 <strong>${chance(t.probability)}</strong>。这一项不下结论。</p>
      ${t.warning?notice(labelText(t.warning)):""}
      ${table(["连续字符模式","出现次数","对数几率贡献"],list)}
      <p class="hint">正值推高格式分，负值降低。两边各列至多三项。加上含先验的截距 ${signed(t.intercept,4)}，再用逻辑函数换算为概率。模式之间有重叠。</p>
      <p>已知领域的原测试共 ${number(t.n)} 对、${number(t.groups)} 组。单看格式的 AUC 为 ${fmt(t.auc)}，95% 区间 ${interval(t.interval)}。</p>
    </details>`;
  }
  function wordComparison(report){
    const check=(report.engine==="agreement"?report.readers.review:report).word_check;
    if(!check)return "";
    const tests=check.tests,passed=tests.filter(x=>x.passed).length;
    const kept=tests.filter(t=>t.highlight).length;
    const figure=(label,value,text="")=>`<div><span>${label}</span><strong>${pct(value)}</strong>${text?`<q>${labelText(text)}</q>`:""}</div>`;
    const range=(name,count,n)=>`<div class="word-freq">
      <span>${name}</span><i><b style="width:${pct(count/n,3)}"></b></i>
      <span>${number(count)} / ${number(n)}</span>
    </div>`;
    const panel=t=>{
      const c=t.cohort, v=t.changes,side=t.direction==="model"?"模型":"人类";
      return `<article class="word-trial">
        <div class="row"><strong>片段 ${labelText(t.fragment)} · ${labelText(t.title)}</strong>
        <span class="${t.highlight?"positive":"muted"}">${t.passed?(t.stable?"通过核对":"重读有变化"):"未通过"}</span></div>
        <p>在 ${number(c.groups)} 组相近训练稿中，${side}一侧更常出现这类表达。</p>
        ${range("模型",c.model,c.pairs)}${range("人类",c.human,c.pairs)}
        <div class="word-readings">${figure("重读原稿",check.base)}
          ${figure("试删目标",t.without,t.target)}${figure("另删对照",t.placebo,t.control)}</div>
        <p class="hint">两处各 ${number(t.units)} 个字词单元。按训练差异方向换算，试删目标的原分变化为 ${signed(v.target)}，减去对照变化后为 ${signed(v.control)}，整段试删变化为 ${signed(v.fragment)}，按首次读数复核取较小值 ${signed(v.replay)}。未删文字时两次原分相差 ${fmt(Math.abs(t.repeated_difference))}。</p>
        ${t.highlight?"":`<p class="word-miss">${labelText(t.status)}。</p>`}
      </article>`;
    };
    return `<details class="word-panel" ${passed?"open":""}>
      <summary>词句与同段对照 · ${passed} / ${tests.length} 通过</summary>
      <p>${kept?`有 ${kept} 项同时通过删改核对和原稿重读检查，列入主要线索。`:"没有同时通过删改核对和原稿重读检查的词句。下列读数仅供复查。"}</p>
      <p class="hint">百分数为模型来源估计。试删前先选词。删掉支持某方的词，预期分数会偏向另一方。下列四项原分变化按此方向计为正值，每项须达到 ${fmt(check.threshold,2)}。</p>
      ${tests.map(panel).join("")}<p class="hint">${labelText(check.note)}</p>
    </details>`;
  }
  function reviewStep(r){
    const advice=r.brief?.review_step;
    if(!advice)return "";
    return `<aside class="review-step"><strong>人工复核建议</strong>　<small>未参与评分</small>
      <p>${labelText(advice)}</p></aside>`;
  }
  function summarySheet(r){
    if(!r.brief)return "";
    return `<div class="summary-sheet">
      <h3>主要线索</h3>
      ${r.brief.highlights.map(item=>`<p>${labelText(item)}</p>`).join("")}
      <details><summary>保存本次分析</summary>
        <div class="save-line"><button type="button" id="save-brief">保存摘要 · TXT</button><small>不含素材原文和文件名，保留数值与限制。</small></div>
        <div class="save-line"><button type="button" id="save-data">保存详情 · JSON</button><small>可能含输入的原文片段，分享前请检查。</small></div>
      </details>
    </div>`;
  }
  function scriptContext(t){
    const ctx=t.script_context;
    if(!ctx)return "";
    const title=labelText(ctx.label);
    const row=(label,d)=>tr([label,number(d.n),number(d.groups),number(d.decisions.model||0),number(d.decisions.uncertain||0),number(d.decisions.human||0)]);
    const rows=ctx.rows;
    return `<details class="script-sample">
      <summary>相同文字的测试结果 · ${title}</summary>
      <p>${labelText(ctx.summary)}</p>
      ${rows.human?table(["来源","份数","组数","判模型","不确定","判人类"],[row("人类",rows.human),row("模型",rows.model)]):""}
      ${ctx.warning?`<p><strong>${labelText(ctx.warning)}</strong></p>`:""}
      ${ctx.coursework?`<p>${labelText(ctx.coursework)}</p>`:""}
      <p class="hint">包含各分数段，按两类各半的先验判定。字母与汉字的比例只用于粗分，夹杂多种语言时可能分错。</p>
    </details>`;
  }
  function transferPanel(report){
    const extra=report.transfer;
    if(!extra)return "";
    const rows=extra.archives.map(a=>`<h3>${labelText(a.label)}</h3>${table(
      ["生成器","对 / 组","排序 AUC","模型检出","人类误报","模型判成人类"],
      a.rows.map(v=>tr([labelText(v.generator),number(v.n)+" / "+number(v.groups),
        fmt(v.auc, a.key==="opinion" ? 4 : 3),pct(v.issued_tpr),pct(v.issued_fpr),pct(v.model_as_human)]))
    )}`).join("");
    return `<details id="transfer-cohorts"><summary>换模型和材料来源，表现如何？</summary>
      <p>${labelText(extra.summary)}</p>${rows}
      <p class="hint">${labelText(extra.condition)} AUC 低于 0.5 表示在这批样本中，给模型产物的分数反而偏低。误报和检出以各自来源的全部材料为分母。</p></details>`;
  }
  function jointResult(r){
    const title={review:"默认文字复核",passages:"逐段估计"};
    const readers=[r.readers.review,r.readers.passages];
    const s=r.test;
    const pair=t=>`<article>
      <div class="row"><strong>${title[t.engine]}</strong><b>${chance(t.probability)}</b></div>
      <p>${labelText(t.conclusion)}</p>
      ${t.flags.length?`<p class="hint">${labelText(t.flags.join("、"))}</p>`:""}
      <p class="hint">先验各半时为 ${chance(t.balanced_probability)}。</p>
    </article>`;
    const examine=t=>{
      const show=(label,key)=>`<h3>${label}</h3>${t.evidence[key].length?t.evidence[key].map(reasonCard).join(""):'<p class="hint">没有对应线索。</p>'}`;
      return `<details class="joint-reader">
        <summary>${title[t.engine]} · 查看依据和试删结果</summary>
        <p>${labelText(t.evidence_note)}</p>
        ${show("支持模型来源的线索","for_model")}${show("相反线索","against_model")}
        ${addChecks(t)}${bandContext(t.score_band)}${scriptContext(t)}
        <p>本领域单独使用这种读法，AUC 为 ${fmt(t.test.auc)}，判定率 ${pct(t.test.coverage)}，人类误报 ${pct(t.test.issued_fpr)}，模型检出 ${pct(t.test.issued_tpr)}。</p>
        ${t.limits.map(v=>`<p class="hint">${labelText(v)}</p>`).join("")}
      </details>`;
    };
    $("result").innerHTML=`<section class="verdict">
      <div class="kicker">${labelText(r.domain_zh)} <b></b> 两种读法核对</div>
      <h2>${labelText(r.conclusion)}</h2>
      ${r.flags.length?notice(labelText(r.flags.join("、"))+"。请先核对材料来源。"):""}
      <p class="hint">模型来源条件估计 · 设定先验 ${pct(r.prior,0)}</p>
      <div class="joint-grid">${readers.map(pair).join("")}</div>
      <p>${labelText(r.note)}</p>
      ${r.limits.map(note=>`<p class="hint">${labelText(note)}</p>`).join("")}
      ${r.readers.review.transfer?.warning?notice(labelText(r.readers.review.transfer.warning)):""}
      ${r.candidates?.length?`<div class="candidates">候选领域 ${r.candidates.map(v=>`<button type="button" data-rerun="${labelText(v.domain)}">${labelText(domainsById[v.domain]?.label||v.domain)} ${pct(v.probability,0)}</button>`).join("")}</div>`:""}
      </section>
      ${endingComparison(r)}
      ${distancePanel(r.typicality)}
      ${summarySheet(r)}
      ${reviewStep(r)}
      ${wordComparison(r)}
      ${formatComparison(r)}
      ${readers.map(examine).join("")}
      <h3>两种读法共同判定的表现</h3>
      <div class="measure-grid">${metric("判定率",pct(s.coverage))}${metric("人类误报",pct(s.issued_fpr,2))}${metric("模型检出",pct(s.issued_tpr))}</div>
      <p class="hint">${labelText(r.history)} 人类误报涉及 ${number(s.groups_affected)} / ${number(s.groups)} 组。两种读法给出相反方向的有 ${number(s.opposite)} 份。</p>
      <div class="safety">${labelText(r.caution)}</div>`;
    $("save-brief").onclick=()=>saveAnalysis(r,"txt");
    $("save-data").onclick=()=>saveAnalysis(r,"json");
  }
  function offerBoth(){
    const domain=$("domain").value;
    const files=pickFiles();
    const text=inputMode==="text"||inputMode==="file"&&files.length===1&&/\.(txt|md|rst|csv)$/i.test(files[0].name);
    const show=live&&liveEngine==="review"&&text&&(domain==="auto"||data.direct_domains.includes(domain));
    $("both-option").hidden=!show;
    if(!show)$("both-readers").checked=false;
  }

  function computation(t){
    if(!t)return "";
    return `<details class="local-trace"><summary>核对计算过程</summary>
      <p>${labelText(t.calculation)}</p><p>${labelText(t.details)}</p>
      <p class="trace-note">${labelText(t.qualification)}</p></details>`;
  }
  function imageTrace(t){
    if(!t)return "";
    return `<details class="local-trace image-trace"><summary>核对图像读数</summary>
      <p>${labelText(t.calculation)}</p><p>${labelText(t.details)}</p>
      <p class="trace-note">${labelText(t.qualification)}</p></details>`;
  }
  function visualGrid(v){
    if(!v)return "";
    return `<section class="check-panel visual-panel">
      <h3>图像测量范围</h3>
      <p>${labelText(v.description)}</p>
      <div class="visual-controls" role="group" aria-label="网格读数">
        <button type="button" data-plane="edges" aria-pressed="true">强边缘占比</button>
        <button type="button" data-plane="tone" aria-pressed="false">平均亮度</button>
      </div>
      <div class="visual-stack">
        <div class="visual-grid" role="group" aria-label="画面分为 12 行 12 列，可用方向键移动"></div>
        <div class="cell-info">
          <div class="tile-key"><span>0%</span><i></i><span>100%</span></div>
          <div aria-live="polite" aria-atomic="true" class="tile-readout"></div>
          <p class="hint">每边等分成 12 份，用方格排列。点选或用方向键查看读数。平均灰度除以 255 后显示为百分比。</p>
        </div>
      </div>
      <p class="hint">${labelText(v.note)}</p>
    </section>`;
  }
  function bindGrid(v){
    if(!v)return;
    const panel=$("result").querySelector(".visual-panel");
    const grid=panel.querySelector(".visual-grid");
    const readout=panel.querySelector(".tile-readout"), buttons=panel.querySelectorAll("[data-plane]");
    const columns=v.grid_width;
    const coord=i=>`第 ${1+Math.floor(i/columns)} 行 · 第 ${1+i%columns} 列`;
    const values=i=>`强边缘 ${pct(v.edges[i],2)}，亮度 ${pct(v.tone[i],2)}`;
    let current=0;
    const tiles=v.edges.map((_,i)=>{
      const t=document.createElement("button");
      t.type="button";
      t.title=coord(i)+"，"+values(i);
      t.setAttribute("aria-label",t.title);
      t.tabIndex=-1;
      t.onclick=t.onfocus=()=>choose(i);
      t.onkeydown=e=>{
        const step={ArrowUp:-columns,ArrowDown:columns,ArrowLeft:-1,ArrowRight:1,Home:-i,End:v.edges.length-i-1}[e.key];
        if(step===undefined||e.metaKey||e.altKey||e.ctrlKey)return;
        e.preventDefault();
        if((e.key==="ArrowLeft"&&i%columns===0)||(e.key==="ArrowRight"&&i%columns===columns-1))return;
        tiles[i+step]?.focus();
      };
      grid.appendChild(t);
      return t;
    });
    function choose(i){
      tiles[current].tabIndex=-1;
      tiles[current].removeAttribute("aria-current");
      current=i;
      tiles[current].tabIndex=0;
      tiles[current].setAttribute("aria-current","true");
      readout.innerHTML=`<strong>${coord(i)}</strong><div><span>强边缘占比</span><b>${pct(v.edges[i],2)}</b></div><div><span>平均亮度</span><b>${pct(v.tone[i],2)}</b></div>`;
    }
    function paint(k){
      buttons.forEach(b=>b.setAttribute("aria-pressed",String(k===b.dataset.plane)));
      panel.dataset.plane=k;
      const lo=k==="edges"?[235,243,236]:[28,35,46];
      const hi=k==="edges"?[9,65,64]:[255,255,255];
      tiles.forEach((btn,i)=>{
        const color=lo.map((l,j)=>Math.round(l+(hi[j]-l)*v[k][i]));
        btn.style.backgroundColor="rgb("+color.join(",")+")";
      });
    }
    buttons.forEach(b=>b.onclick=()=>paint(b.dataset.plane));
    paint("edges");
    choose(0);
  }
  function measurementTrace(t){
    if(!t)return "";
    const examples=t.locations.map(v=>`<div class="trace-hit"><span>第 ${v.start}${v.start===v.end?"":" 至 "+v.end} 位${v.truncated?" · 节选":""}</span><p><bdi>${labelText(v.before)}<mark>${labelText(v.excerpt)}</mark>${labelText(v.after)}</bdi></p></div>`).join("");
    return `<details class="local-trace"><summary>核对原文与计数</summary>
      <p>${labelText(t.calculation)}</p>
      ${examples}
      <p class="trace-note">${labelText(t.qualification)}</p>
      ${examples?'<p class="trace-note">最多显示三处。位置按规范化正文从 1 开始，数字和汉字按字符计。空白和标点可能有调整。</p>':""}
    </details>`;
  }
  function countsResult(r){
    const s=r.test, plain=r.simple;
    const bound=x=>x===null?"":String(x);
    const card=(name,heading)=>{
      const v=r.evidence[name];
      if(!v)return `<article><h3>${heading}</h3><p class="hint">没有符合条件的指标。</p></article>`;
      const count=v.human+v.model;
      const span=v.lower===null?"小于 "+bound(v.upper):v.upper===null?"不低于 "+bound(v.lower):"从 "+bound(v.lower)+" 到 "+bound(v.upper)+"，不含上界";
      return `<article>
        <div class="row"><strong>${heading} · ${labelText(v.slot)}</strong><small>${v.confirmed?"方向已复核":"未通过方向复核"}</small></div>
        <h3>${labelText(v.label)}　${labelText(v.rounded)}</h3>
        <p class="hint">同档范围${labelText(span)}。涉及 ${number(v.groups)} 个来源组。</p>
        <div class="matched-bar" aria-hidden="true"><i style="width:${pct(v.model/count,3)}"></i></div>
        <div class="row split-label"><span>仅模型 ${number(v.model)} 对</span><span>仅人类 ${number(v.human)} 对</span></div>
        <p>隐藏此行后估计为 <strong>${chance(v.without)}</strong>。保留与隐藏的原始分差相差 ${signed(v.change)}。</p>
        ${v.within?"":notice("该数值超出了训练样本的已知范围。")}
        ${measurementTrace(v.trace)}${imageTrace(v.image_measure)}${computation(v.computation)}
        ${v.transfer?`<details class="check-panel"><summary>同档复查 · ${labelText(v.transfer.label)}</summary>
          <p>${labelText(v.transfer.description)}</p>
          ${table(["设置","仅模型","仅人类","方向"],v.transfer.ratings.map(t=>tr([labelText(t.label),number(t.model),number(t.human),labelText(t.direction)])))}
          <p class="hint">同时检查配对和组的多数。配对少于 8 或涉及的组不足 4 时单列。只供核对，没有用测试答案改判。</p>
        </details>`:""}
      </article>`;
    };
    $("result").innerHTML=`<section class="verdict">
      <div class="kicker">${labelText(r.domain_zh)} <b></b> 中文计数说明</div>
      <div class="row"><h2>${labelText(r.conclusion)}</h2><strong class="big">${chance(r.probability)}</strong></div>
      <div class="bar"><i style="left:${pct(r.probability,2)}"></i></div>
      <div class="scale"><span>接近人类</span><span>模型来源条件估计</span><span>接近模型</span></div>
      <p class="hint">已设模型先验 ${pct(r.prior,0)}。两类各半时估计为 ${chance(r.balanced_probability)}。</p>
      ${r.flags.length?notice(labelText(r.flags.join("、"))+"。请仅作研究参考。"):""}
      ${r.sensitivity?`<p class="hint" id="count-stability">${labelText(r.sensitivity.description)}</p>`:""}
      ${r.candidates.length?`<div class="candidates">候选领域 ${r.candidates.map(v=>`<button type="button" data-rerun="${labelText(v.domain)}">${labelText(domainsById[v.domain]?.label||v.domain)} ${pct(v.probability,0)}</button>`).join("")}</div>`:""}
    </section>
    ${distancePanel(r.typicality)}
    ${measuredPlacement(r.placement)}
    <h3>主要依据与相反线索</h3>
    <p class="hint">参照同领域 ${number(r.reference_pairs)} 个训练对。两种颜色分别表示只有模型稿或只有人类稿落在同一档的对数。</p>
    <div class="joint-grid matched">${card("model","偏模型")}${card("human","偏人类")}</div>
    <p class="hint">${labelText(r.evidence_note)}</p>
    ${visualGrid(r.visual)}
    ${reviewStep(r)}
    <details class="check-panel" id="count-source"><summary>核对中文说明与输入表</summary>
      <p>${labelText(r.audit.note)}</p>
      <h3>逐项核实后的说明</h3><pre>${labelText(r.explanation)}</pre>
      <h3>模型收到的测量表</h3><pre>${labelText(r.prompt)}</pre>
      <p>以同表的平滑计数比作简易估计，得到 ${chance(plain.probability)}，${labelText(plain.conclusion)}。</p>
      <p>校准材料 ${number(r.calibration_pairs)} 对。历史稿的高分尾部为 ${pct(r.tail.model,2)}，模型稿的低分尾部为 ${pct(r.tail.human,2)}，均含加一校正。给方向结论还要看相反来源的尾部是否不超过 5%。</p>
    </details>
    <div class="summary-sheet"><details><summary>保存本次分析</summary>
      <div class="save-line"><button type="button" id="save-brief">保存摘要 · TXT</button><small>判定、计数与使用限制。</small></div>
      <div class="save-line"><button type="button" id="save-data">保存详情 · JSON</button><small>含测量提示、核对结果和删行分数。文字输入可能含原文节选。</small></div>
    </details></div>
    <h3>同领域留出测试</h3>
    <div class="measure-grid">${metric("判定率",pct(s.coverage))}${metric("人类误报",pct(s.issued_fpr,2))}${metric("模型检出",pct(s.issued_tpr))}</div>
    <p class="hint">已知领域 ${number(s.real)} 对、${number(s.groups)} 个分组，排序 AUC 为 ${fmt(s.auc)}，区间 ${interval(s.auc_interval)}。同表加总的 AUC 为 ${fmt(s.simple_auc)}。整段说明无需校正的比例为 ${pct(s.evidence_exact)}。</p>
    ${bandContext(r.score_band)}
    ${r.limits.map(note=>`<p class="hint">${labelText(note)}</p>`).join("")}
    <div class="safety">${labelText(r.caution)}</div>`;
    $("save-brief").onclick=()=>saveAnalysis(r,"txt");
    $("save-data").onclick=()=>saveAnalysis(r,"json");
    bindGrid(r.visual);
  }
  function selectionPanel(a){
    if(!a)return "";
    return `<details id="selection-risk"><summary>换生成器后，这个方向的提示有多可靠？</summary>
      <p>${labelText(a.description)}</p>
      ${a.rows.map(v=>`<h4>${labelText(v.title)}</h4><p>${labelText(v.text)}</p>`).join("")}
      <p class="hint">${labelText(a.caution)}</p></details>`;
  }
  function result(r,truth=null){
    if(r.engine==="counts")return countsResult(r);
    if(r.engine==="agreement")return jointResult(r);
    const confidence=r.probability, warn=r.decision==="uncertain", m=r.test;
    const title=r.replayed?"已保存的测试预测":method[r.engine];
    const choose=r.candidates?.length?`<div class="candidates">候选领域 ${r.candidates.map(v=>`<button type="button" data-rerun="${labelText(v.domain)}">${labelText(domainsById[v.domain]?.label||v.domain)} ${pct(v.probability,0)}</button>`).join("")}</div>`:"";
    const explain=(heading,key)=>`<h3>${heading}</h3>${r.evidence[key].length?r.evidence[key].map(reasonCard).join(""):'<p class="hint">没有对应线索。</p>'}`;
    $("result").innerHTML=`<div class="verdict">
      <div class="kicker">${labelText(r.domain_zh)} <b></b> ${title}</div>
      <div class="row"><h2>${labelText(r.conclusion)}</h2><strong class="big ${warn?"":r.decision==="model"?"negative":"positive"}">${chance(confidence)}</strong></div>
      <div class="bar"><i style="left:${pct(confidence,2)}"></i></div><div class="scale"><span>接近人类</span><span>模型来源条件估计</span><span>接近模型</span></div>
      <p class="hint">先验 ${pct(r.prior,0)}。同类材料中模型和人类各半时，模型来源估计为 ${chance(r.balanced_probability)}。分数不能换算成机器创作占比。</p>
      ${r.transfer?.warning?notice(labelText(r.transfer.warning)):""}
      ${r.peers?.warning?notice(labelText(r.peers.warning)):""}
      ${r.photo_history?notice(labelText(r.photo_history.note)):""}
      ${r.ledger&&r.ledger.units>r.ledger.retained?notice("长文等距抽取了 "+number(r.ledger.retained)+" 个字词，仅评估已读取的部分。"):""}
      ${r.clipped?notice("原文判别只检查开头约 300 个词元。"):""}
      ${warn?notice(labelText(r.flags.join("、"))+"。请仅把数值当作研究参考。"):""}${choose}
      ${truth!==null?'<button type="button" class="link" id="reveal">查看该份材料的来源标签</button>':""}
      </div>
      ${endingComparison(r)}
      ${distancePanel(r.typicality)}
      ${measuredPlacement(r.placement)}
      ${summarySheet(r)}
      ${reviewStep(r)}
      ${wordComparison(r)}
      ${formatComparison(r)}
      ${explain("支持模型来源的线索","for_model")}
      ${explain("相反线索","against_model")}
      <p class="hint">${labelText(r.evidence_note)}</p>
      ${addChecks(r)}
      ${bandContext(r.score_band)}
      ${scriptContext(r)}
      ${transferPanel(r)}
      ${selectionPanel(r.selection_risk)}
      ${r.group_risk?`<details id="group-risk"><summary>反复检查同一组，误报波及多少组？</summary><p>${labelText(r.group_risk.note)}</p></details>`:""}
      <details><summary>这个领域的测试表现</summary>
      <div class="measure-grid">${metric("AUC",fmt(m.auc))}${metric("判定率",pct(m.coverage))}${metric("人类误报",pct(m.issued_fpr))}</div>
      <p>已知领域的测试集包含 ${number(m.real)} 对材料，来自 ${number(m.groups)} 个分组。${m.auc_interval?"AUC 的 95% 区间为 "+interval(m.auc_interval)+"。":""}上方人类误报以全部人类材料为分母。仅使用校准阈值时，误报率 ${pct(m.fpr)}，检出率 ${pct(m.tpr)}。</p>
      <a class="link" href="#domains/${r.domain}">查看本领域对照数据 ↗</a></details>
      <h3>使用限制</h3>${r.limits.filter(note=>note!==r.photo_history?.note&&note!==r.archive_check?.note).map(note=>`<p class="hint">${labelText(note)}</p>`).join("")}
      <div class="safety">${labelText(r.caution)}</div>`;
    bindGrid(r.visual);
    if(r.brief){
      $("save-brief").onclick=()=>saveAnalysis(r,"txt");
      $("save-data").onclick=()=>saveAnalysis(r,"json");
    }
    if(truth!==null){
      $("reveal").onclick=()=>{
        const p=document.createElement("p");
        p.className="truth";
        p.textContent="档案中的来源为"+(truth===1?"模型产物":"历史人类材料")+"。";
        $("reveal").replaceWith(p);
      };
    }
  }
  function showDemo(){
    const d=domainsById[$("domain").value];
    buttons($("sides"),"side",side);
    result(d.examples[side],d.truth[side]);
  }
  function blank(){
    $("result").innerHTML=`<div class="blank"><h2>等待材料</h2>
      <p>${live?"本机服务已就绪。输入材料后，将显示条件概率、支持和相反线索、适用边界。":"请启动本机服务，或切回测试记录查看真实留出样本的结果。"}</p></div>`;
    $("error").hidden=true;
  }
  function input(type,d=null){
    inputMode=type;
    const demo=type==="demo";
    buttons($("input-modes"),"input",type);
    $("live-tips").hidden=live||demo;
    $("analysis-form").hidden=!live&&!demo;
    $("submitarea").hidden=demo;
    $("prior-control").hidden=demo;
    $("pdf-page").disabled=type!=="file";
    $("error").hidden=true;
    for(const k of ["demo","text","file"])$(k+"-input").hidden=type!==k;
    let choices=domains;
    if(type==="text")choices=domains.filter(t=>t.family!=="visual"&&!["speech","photo","photo-32"].includes(t.id));
    if(["direct","passages","agreement","archive"].includes(liveEngine)&&!demo)choices=domains.filter(t=>data.direct_domains.includes(t.id));
    $("domain").innerHTML=(demo?"":opt("auto",liveEngine==="archive"?"请指定文字领域":"自动建议领域"))+choices.map(t=>opt(t.id,`${t.label}　·　${families[t.family]}`)).join("");
    if(!demo&&liveEngine==="counts"){
      $("domain").options[0].textContent="自动建议 · 不含新增英文文类";
      $("domain").insertAdjacentHTML("beforeend",'<optgroup label="新增英文写作 · 80 单元">'+Object.entries(genreOptions).map(([key,label])=>opt(key,label)).join("")+'</optgroup>');
    }
    if(d&&choices.includes(d))$("domain").value=d.id;
    offerBoth();
    if(demo)showDemo();else blank();
  }
  function pickFiles(){
    return Array.from($("upload").files).sort((a,b)=>a.name.localeCompare(b.name,"zh-CN",{numeric:true}));
  }
  async function bodyForUpload(){
    const files=pickFiles();
    if(!files.length)throw new Error("请先选择文件");
    if(files.reduce((n,f)=>n+f.size+4,0)>64*1024*1024)throw new Error("材料总量超过 64 MiB");
    if(files.length===1){
      if(!files[0].name.includes("."))throw new Error("请保留文件扩展名");
      return ["."+files[0].name.split(".").pop().toLowerCase(),files[0]];
    }
    if(files.length<6||files.length>8)throw new Error("可以选择一份材料，或 6 到 8 张分镜图片");
    const content=[];
    for(const f of files){
      const n=new ArrayBuffer(4);
      new DataView(n).setUint32(0,f.size,false);
      content.push(n,f);
    }
    return ["panels",new Blob(content)];
  }
  let pending=false;
  async function run(){
    if(!live||pending||inputMode==="demo")return;
    pending=true;
    const disabled=Array.from(document.querySelectorAll(".form button,.form input,.form textarea,.form select"));
    const wasDisabled=disabled.map(t=>t.disabled);
    disabled.forEach(t=>t.disabled=true);
    $("submit").textContent="正在本机分析…";
    $("error").hidden=true;
    $("result").innerHTML='<div class="blank"><h2>正在提取线索</h2><p>大文件可能需要一些时间。</p></div>';
    try{
      const [kind,body]=inputMode==="text"?["text",$("material").value]:await bodyForUpload();
      if(typeof body==="string"&&!body.trim())throw new Error("请输入材料");
      const params=new URLSearchParams({kind,prior:String(+$("prior").value/100),domain:$("domain").value});
      if(!$("both-option").hidden&&$("both-readers").checked)params.set("both","1");
      if(kind===".pdf"){
        if(!["poster","slide-aesthetics"].includes($("domain").value))throw new Error("PDF 需要选择海报或幻灯片领域");
        const pageNum=$("pdf-page").valueAsNumber;
        if(!Number.isInteger(pageNum)||pageNum<1)throw new Error("页码须为正整数");
        params.set("page",String(pageNum));
      }
      const response=await fetch("/api/analyze?"+params,{
        method:"POST",headers:{"X-Origin24":"local","Content-Type":"application/octet-stream"},body
      });
      const obj=await response.json();
      if(!response.ok)throw new Error(obj.error||"本机服务未完成分析");
      result(obj);
      if(innerWidth<861)$("result").scrollIntoView({block:"start"});
    }catch(e){
      blank();
      $("error").hidden=false;
      $("error").textContent=e instanceof TypeError?"请检查本机服务是否仍在运行。":e.message;
    }finally{
      pending=false;
      disabled.forEach((t,i)=>t.disabled=wasDisabled[i]);
      $("submit").innerHTML="开始分析 <span>→</span>";
    }
  }
  function setupInput(){
    $("input-modes").onclick=e=>{if(e.target.dataset.input)input(e.target.dataset.input)};
    $("sides").onclick=e=>{if(e.target.dataset.side!==undefined){side=+e.target.dataset.side;showDemo()}};
    $("both-readers").onchange=blank;
    $("domain").onchange=()=>{
      offerBoth();
      if(inputMode==="demo"){
        history.replaceState(null,"",`#analyze/${$("domain").value}`);
        showDemo();
      }else blank();
    };
    $("material").oninput=()=>{$("count").textContent=number($("material").value.length)+" / 20,000";blank()};
    $("upload").onchange=()=>{
      offerBoth();
      const files=pickFiles();
      $("filenames").textContent=files.map(f=>f.name).join(" → ");
      $("page-pick").hidden=!(files.length===1&&/\.pdf$/i.test(files[0].name));
      $("pdf-page").value=1;
      blank();
    };
    $("pdf-page").oninput=blank;
    $("prior").oninput=()=>{$("priorout").textContent=$("prior").value+"%";blank()};
    $("analysis-form").onsubmit=e=>{e.preventDefault();run()};
    $("result").addEventListener("click",e=>{
      if(e.target.dataset.rerun){$("domain").value=e.target.dataset.rerun;offerBoth();run()}
    });
  }
  function page(){
    let [view,d]=location.hash.slice(1).split("/");
    if(!views.includes(view))view=live?"analyze":"overview";
    for(const k of views)$(k).hidden=k!==view;
    for(const a of document.querySelectorAll("nav a")){
      if(a.hash==="#"+view)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");
    }
    if(view==="domains"){
      if(domainsById[d]){chosen=domainsById[d];family="all"}
      domainRows();
    }else if(view==="gallery"){
      choosePool(d&&!pool.some(r=>r.case===d)?"all":category,d);
    }else if(view==="analyze"&&!pending){
      side=0;
      if(domainsById[d])input("demo",domainsById[d]);
      else input(live?"text":"demo",live?null:firstDomain());
    }
    document.title=`${({overview:"研究概览",domains:"领域对比",gallery:"同题盲看",analyze:"素材分析"})[view]} · TuringBench`;
    window.scrollTo(0,0);
    if(view==="overview"&&d==="matched"&&openMatch)openMatch(location.hash.split("/").slice(2));
    if(view==="overview"&&["matched","edits","cinema"].includes(d)&&!$(d).hidden)$(d).scrollIntoView({block:"start"});
    if(view==="domains"&&domainsById[d]&&innerWidth<=860)$("detail").scrollIntoView({block:"start"});
  }
  async function start(){
    overviewChart();drawFindings();scenario();setupAlerts();setupMatched();setupEdits();setupCinema();setupFilters();setupInput();setupGallery();
    $("rate").oninput=scenario;
    window.addEventListener("hashchange",page);
    if(location.protocol==="http:"&&["127.0.0.1","localhost"].includes(location.hostname)){
      try{
        const res=await fetch("/api/status",{cache:"no-store"});
        const meta=await res.json();
        if(res.ok&&["lora","reference","direct","review","passages","agreement","archive","counts"].includes(meta.engine)){
          live=true;liveEngine=meta.engine;
          if(liveEngine==="counts"){
            genreOptions=meta.genres;
            $("material").placeholder="原领域可自动建议。新增六类英文写作须手选，并提供至少 80 个字词单元。";
          }
          if(["direct","passages","agreement","archive"].includes(liveEngine)){
            document.querySelector("label[for=material]").textContent="中英文文字";
            $("material").placeholder=liveEngine==="agreement"?"请输入中英文文字，分别查看默认复核与逐段估计":liveEngine==="passages"?"请输入中英文文字，逐段评分后可查看每段对全文的影响":"请放入一段中英文文字，最多使用开头约 300 个词元";
            document.querySelector("label[for=upload]").textContent="选择一个本机 UTF-8 文本文件";
            $("upload").multiple=false;
          }
          $("mode").innerHTML="<i></i> 本机 · "+method[liveEngine];
        }
      }catch{}
    }
    page();
  }
  start();
