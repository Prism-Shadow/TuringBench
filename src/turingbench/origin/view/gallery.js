// This is a self-contained demonstration. Use an opaque case ID in the hash
  // so that a link can be opened on the same item without revealing its label.
  const book=data.gallery;
  const letters=["A","B"];
  const played=new Map();
  const pairFilters=[
    ["all","全部",()=>true],
    ["zh","中文小说",r=>r.lang==="zh"&&r.domain==="fiction"],
    ["en","英文小说",r=>r.lang==="en"&&r.domain==="fiction"],
    ...["architecture","technical-blog","data-viz","slide-aesthetics","poster"].map(id=>[id,domainsById[id].label,r=>r.domain===id])
  ];
  let pool=book.rows,at=0,category="all";
  function passage(text, lang){
    return `<p class="passage" lang="${lang==="zh"?"zh":"en"}">${labelText(text)}</p>`;
  }
  function pairStats(){
    let answered=0,judged=0,correct=0;
    for(const [key,c] of played){
      const r=book.rows.find(row=>row.case===key);
      if(c<3)answered++;
      if(c<2&&!r.identical){
        judged++;
        if(c===r.modelSide)correct++;
      }
    }
    $("pair-played").textContent=`本次已回答 ${answered} 组，排除完全相同的图像后，做出方向选择 ${judged} 次，选对 ${correct} 次。`;
  }
  function choosePool(name, key){
    const f=pairFilters.find(([id])=>id===name)||pairFilters[0];
    category=f[0];
    pool=book.rows.filter(f[2]);
    buttons($("pair-filter"),"filter",category);
    $("pair-index").max=pool.length;
    $("pair-total").textContent=` / ${pool.length} 组`;
    goPair(Math.max(0,pool.findIndex(r=>r.case===key)),false);
  }
  function goPair(i,scroll=true){
    at=(i+pool.length)%pool.length;
    const r=pool[at];
    const chart=r.domain==="data-viz";
    $("pair-index").value=at+1;
    history.replaceState(null,"",`#gallery/${r.case}`);
    if(r.layout)showLayout(r);
    else{
    $("pair-title").innerHTML=`<div class="kicker">PAIR <b></b> ${labelText(domainsById[r.domain].label)}</div>
      <span class="hint">${chart?"独立来源 · 相同数据与坐标字段":"测试集 · "+(r.lang==="zh"?"中文":"英文")+"续写"}</span>`;
    $("pair-task").innerHTML=chart?
      "<h2>哪张图表采用了模型给出的设计？</h2><p>两份设计都经过简化，用统一的工具绘制。点击图表可放大。</p>":
      "<h3>共同上文</h3>"+passage(r.context,r.lang);
    $("pair-items").innerHTML=r.items.map((it,j)=>`
      <article class="sample">
        <div class="row"><span class="letter">${letters[j]}</span><strong></strong></div>
        ${chart?`<button class="expand" type="button" data-enlarge="${j}" aria-label="放大图表 ${letters[j]}"><img src="data:image/png;base64,${book.images[it.image]}" alt="待比较图表 ${letters[j]}"></button>`:passage(it.text,r.lang)}
      </article>`).join("");
    }
    $("pair-ballot").hidden=false;
    $("pair-answer").replaceChildren();
    if(played.has(r.case))revealPair(played.get(r.case),false);
    if(scroll){
      $("pair").focus({preventScroll:true});
      $("gallery").querySelector(".filters").scrollIntoView({block:"start"});
    }
  }
  function miniPrediction(it,j){
    const s=it.result;
    const e=s.evidence;
    function why(title,records){
      return records.length?`<details><summary>${title} · ${records.length}</summary>${records.map(reasonCard).join("")}</details>`:`<p class="hint">${title} · 未检出</p>`;
    }
    return `<div class="sample">
      <div class="row"><strong>${letters[j]} · ${labelText(s.conclusion)}</strong><b class="score">${pct(s.probability)}</b></div>
      ${s.flags.length?`<p class="hint">${labelText(s.flags.join("、"))}</p>`:""}
      ${why("支持模型来源",e.for_model)}${why("相反线索",e.against_model)}
      ${it.style?`<details><summary>绘图参数</summary><code>${labelText(JSON.stringify(it.style))}</code></details>`:""}
      </div>`;
  }
  function pieceCard(item,j,lang){
    const q=item.ledger,chars=Array.from(item.text);
    const total=q.parts.reduce((n,p)=>n+p.n,0);
    const checks=q.parts.map((p,i)=>{
      const words=chars.slice(p.start,p.end).join("");
      const sign=p.effect>0?"拉高":p.effect<0?"拉低":"持平";
      return `<label class="piece">
        <input type="checkbox" checked autocomplete="off" aria-label="计入 ${letters[j]} 第 ${i+1} 段的贡献">
        <span>
          <span class="piece-top"><b>第 ${i+1} 段</b><small>${p.n} / ${total} 字词</small>
            <strong class="${p.effect>0?"increase":"decrease"}">${sign}　${signed(p.effect,4)}</strong></span>
          <span class="piece-words" lang="${lang==="zh"?"zh":"en"}">${labelText(words)}</span>
          <small>标签分差 ${signed(p.margin)}${Math.abs(p.margin)>8?"，按 "+signed(Math.sign(p.margin)*8,0)+" 计算":""}</small>
        </span></label>`;
    }).join("");
    return `<article class="sample piece-card">
      <div class="row"><strong>${letters[j]} · ${labelText(q.conclusion)}</strong><b class="score">${pct(q.probability,2)}</b></div>
      ${q.flags.length?`<p class="hint">${labelText(q.flags.join("、"))}</p>`:""}
      <div class="piece-set">${checks}</div>
      <div class="piece-adjust">
        <div class="row"><span class="hint">计入的对数几率</span><button type="button" class="link" aria-label="恢复 ${letters[j]} 的所有贡献">全部恢复</button></div>
        <code></code>
        <div class="piece-meter" aria-hidden="true"><span></span><b style="left:${pct(q.probability,5)}"></b></div>
        <output aria-live="polite"></output>
      </div>
    </article>`;
  }
  function pieceExercise(row){
    return `<details class="piece-exercise">
      <summary>逐段复算 · 试着去掉一段的影响</summary>
      <p>换用独立的逐段模型。勾选的段落才计入下面的试算。橙色表示拉高模型来源的估计，绿色表示拉低。原文片段保留了阅读所需的大小写和标点。</p>
      <p class="hint">每段单独读入，数字统一为 0，忽略大小写和标点。标签分差限制在 ±8 内，再按字词占比与校准斜率换算为贡献。式中首项是领域截距。以两类各半为先验，把合计值 z 换成 1 / (1 + exp(−z))。显示值有舍入。</p>
      <div class="twin">${row.items.map((it,j)=>pieceCard(it,j,row.lang)).join("")}</div>
      <p class="hint">归零只改变试算，其他权重保持不变。全部取消时仍有领域截距。黑线标记原估计。此处没有重读改动后的文本，也不改变原结论。段落的贡献无法证明作者身份。</p>
    </details>`;
  }
  function bindPieces(row){
    const cards=$("pair-answer").querySelectorAll(".piece-card");
    cards.forEach((card,j)=>{
      const q=row.items[j].ledger;
      const boxes=Array.from(card.querySelectorAll("input"));
      function recalc(){
        const effects=q.parts.map((p,i)=>boxes[i].checked?p.effect:0);
        const z=effects.reduce((v,w)=>v+w,q.bias);
        const estimate=1/(1+Math.exp(-z));
        const n=boxes.filter(el=>el.checked).length;
        card.querySelector("code").textContent=`${fmt(q.bias,4)} ${effects.map(v=>(v<0?"− ":"+ ")+fmt(Math.abs(v),4)).join(" ")} = ${fmt(z,4)}`;
        card.querySelector(".piece-meter span").style.width=pct(estimate,5);
        const change=(estimate-q.probability)*100;
        const note=n===boxes.length?"原估计":`试算 · ${n} 段计入`;
        card.querySelector("output").textContent=`${note}　${pct(estimate,2)}`+
          (n===boxes.length?"":`（${Math.abs(change)<.005?"约 0":signed(change,2)} 个百分点）`);
      }
      for(const box of boxes)box.onchange=recalc;
      card.querySelector("button").onclick=()=>{for(const box of boxes)box.checked=true;recalc()};
      recalc();
    });
  }
  const proofLabels={model:"疑似模型生成",human:"更接近历史人类样本",uncertain:"证据不足"};
  const digitCue=i=>"ABCDEF"[i];
  const numberedCues=s=>Array.from(s).map(a=>"ABCDEF".indexOf(a)+1).join("、")||"无";
  function compareCard(item,j,lang){
    const q=item.comparison,a=q.direct,b=q.archive,lettersSide=letters[j];
    const intro=q.first===null?(a.decision===b.decision?"两版都没有给出明确方向。":"两版结论有变化。"):
      q.first?"两版明确同向，首位依据相同。":"两版明确同向，首位依据不同。";
    const flips=q.flipped.length?"第 "+q.flipped.map(i=>i+1).join("、")+" 段在两版中的影响方向相反。":"";
    const controls=q.lengths.map((n,i)=>`<button type="button" data-part="${i}" aria-pressed="false" aria-label="${lettersSide}，试删第 ${i+1} 段${q.flipped.includes(i)?"，两版方向相反":""}" class="${q.flipped.includes(i)?"has-flip":""}">${i+1}</button>`).join("");
    return `<article class="sample omit-card">
      <strong>${lettersSide}　${intro}</strong>
      ${flips?'<p class="flip-note">'+flips+'</p>':""}
      <div class="omit-keys" role="group" aria-label="${lettersSide} 选择要试删的片段">${controls}</div>
      <div class="omit-content" aria-live="polite" aria-atomic="true"></div>
    </article>`;
  }
  function comparePanel(row){
    const cases=[
      ["reason","明确同向，首位不同",q=>q.first===false],
      ["sign","同段影响反向",q=>q.flipped.length>0],
      ["decision","结论有变化",q=>q.direct.decision!==q.archive.decision]
    ];
    const links=cases.map(([key,label,matches])=>{
      const i=pool.findIndex((r,i)=>i>at&&r.items?.some(it=>it.comparison&&matches(it.comparison)));
      const next=i>=0?i:pool.findIndex((r,i)=>i!==at&&r.items?.some(it=>it.comparison&&matches(it.comparison)));
      return next<0?"":`<button class="link" type="button" data-contrast="${next}">${label} ↗</button>`;
    }).join("");
    return `<details class="piece-exercise compare-exercise">
      <summary>两次微调对照 · 试删同一段</summary>
      <p>两版从同一个基座分别微调。历史版重新核对了对照材料与商品原稿，并独立校准。两版按相同片段读取，每次只删一段，其余片段保留编号，再完整重算。选择编号即可查看保存的结果。</p>
      <p class="hint">先验各半。每一条横线从原估计连到删后估计。若完整值更高，该片段会推高模型来源分数。用原始分差的完整值减去删后值，若两版的变化幅度都达到 0.08 且方向相反，编号下方会有橙色标记。</p>
      <div class="twin">${row.items.map((it,j)=>compareCard(it,j,row.lang)).join("")}</div>
      <p class="hint">删段会改变篇幅和语义。变化只描述模型如何响应，不能推测写作意图。两版结论指完整输入，试删后的估计未重新执行拒判。</p>
      ${links?'<div class="omit-jump"><span>在当前类别换一组，直接揭晓</span>'+links+'</div>':""}
    </details>`;
  }
  function bindCompare(row){
    const content=$("pair-answer");
    for(const link of content.querySelectorAll("[data-contrast]"))link.onclick=()=>{
      goPair(Number(link.dataset.contrast),false);
      if(!played.has(pool[at].case))revealPair(3,false);
      const target=content.querySelector(".compare-exercise");
      target.open=true;
      target.querySelector("summary").focus({preventScroll:true});
      target.scrollIntoView({block:"start"});
    };
    content.querySelectorAll(".omit-card").forEach((card,j)=>{
      const q=row.items[j].comparison;
      const chars=Array.from(row.items[j].text);
      const parts=[];
      let a=0;
      for(const n of q.lengths){
        parts.push(chars.slice(a,a+n).join(""));
        a+=n;
      }
      const buttons=Array.from(card.querySelectorAll("[data-part]"));
      function display(i){
        for(const [k,b] of buttons.entries())b.setAttribute("aria-pressed",String(k===i));
        const id=digitCue(i);
        function evidence(r,label){
          const initial=r.proposed.slice(0,2).includes(id)?"偏模型":r.proposed.slice(2).includes(id)?"偏人类":"未选";
          const picked=r.model.includes(id)?"列为偏模型":r.human.includes(id)?"列为偏人类":"未列出";
          const drop=r.delta[i],after=r.without[i];
          const effect=(r.p-after)*100;
          const word=Math.abs(drop)<.08?"未到复核门槛":drop>0?"该段推高模型分数":"该段拉低模型分数";
          const change=Math.abs(effect)<.005?"小于 0.005":fmt(Math.abs(effect),2);
          const hue=drop>=.08?"increase":drop<=-.08?"decrease":"";
          const impact=effect===0?"概率不变":"删后"+(effect>0?"降低":"升高")+" "+change+" 个百分点";
          return `<section class="omit-reader">
            <div class="row"><strong>${label}</strong><span>${proofLabels[r.decision]}</span></div>
            <div class="omit-bar ${hue}" aria-hidden="true"><i style="left:${pct(Math.min(r.p,after),5)};width:${pct(Math.abs(r.p-after),5)}"></i><b style="left:${pct(r.p,5)}"></b><em style="left:${pct(after,5)}"></em></div>
            <div class="omit-score">${pct(r.p,2)} → ${pct(after,2)}</div>
            <div>${impact}</div>
            <div class="${hue}">${word}，原始分差变化 ${signed(drop)}。</div>
            <p>${initial==="未选"?"初选未包含这段":"该段初选为「"+initial+"」"}，复核后${picked}。<br>最终列出 · 偏模型 ${numberedCues(r.model)} ／ 偏人类 ${numberedCues(r.human)}</p>
          </section>`;
        }
        card.querySelector(".omit-content").innerHTML=`<div class="omit-words"><small>试删第 ${i+1} 段</small><div lang="${row.lang==="zh"?"zh":"en"}">${labelText(parts[i])}</div></div>${evidence(q.direct,"原文版")}${evidence(q.archive,"历史版")}`;
      }
      for(const [i,b] of buttons.entries())b.onclick=()=>display(i);
      const key=q.first===false?q.direct[q.direct.decision][0]:null;
      const start=key?"ABCDEF".indexOf(key):(q.flipped[0]??q.direct.delta.map(Math.abs).indexOf(Math.max(...q.direct.delta.map(Math.abs))));
      display(start);
    });
  }
  function revealPair(choice,scroll=true){
    const r=pool[at],chart=r.domain==="data-viz";
    const same=r.identical;
    const picked=["选择了 A","选择了 B","选择了无法区分","直接查看答案"][choice];
    if(!played.has(r.case))played.set(r.case,choice);
    if(r.layout){
      layoutAnswer(r,choice,picked);
      afterAnswer(scroll);
      return;
    }
    const verdict=same?"两张图像完全相同":choice<2?(choice===r.modelSide?"你选对了":"你选中了历史材料"):"本组来源";
    const label=j=>j===r.modelSide?"模型产物":"历史材料";
    for(const [j,el] of Array.from($("pair-items").querySelectorAll("strong")).entries())el.textContent=label(j);
    const head=same?"两张 PNG 的字节相同。档案仍记录了两份设计的来源，但从这两张图像本身无法区分。本组不计对错。":
      `${letters[r.modelSide]} 来自 ${labelText(r.model)}，${letters[1-r.modelSide]} 取自历史${chart?"图表设计":"原文"}。`;
    const rights=r.notice?`<details><summary>授权声明</summary><pre>${labelText(book.notices[r.notice])}</pre></details>`:"";
    const adapt=chart?"依据同一份数据按简化的规范重绘。只比较设计选择。":"人类段落截选后统一了格式，可能移除标记、链接和排版。模型续写与上文分开保存。";
    const reader=chart?"跨领域模型":"原文模型";
    const about=chart?"图表在开发集的区分度未达门槛，系统会保留分数并拒判。":"只读取续写，不把上文或另一份答案交给检测模型。删段会改变长度和语义，分数变动只说明模型对该处敏感。";
    $("pair-ballot").hidden=true;
    $("pair-answer").innerHTML=`
      <div class="answerline row">
        <div><p class="hint">你${picked}</p><h2>${verdict}</h2><p>${head}</p></div>
        <button class="primary" type="button" id="more-pairs">下一组 <span>→</span></button>
      </div>
      <h3>${reader}怎样判断</h3>
      <p class="hint">以下为保存的独立预测，先验均为 50%。${about}</p>
      <div class="twin">${r.items.map(miniPrediction).join("")}</div>
      ${chart?"":comparePanel(r)+pieceExercise(r)}
      <div class="attribution">
        <h3>材料出处</h3>
        <p>历史材料　<a target="_blank" rel="noreferrer" href="${labelText(r.url)}">${labelText(r.title)} ↗</a>　收录或存档于 ${labelText(r.year)} 年</p>
        <p>${labelText(r.credit)} · ${labelText(r.license)}</p>
        <p>生成模型　${labelText(r.model)}${r.clipped?" · 生成结果达到长度上限":""}</p>
        <p>${adapt}</p>
        <details><summary>模型收到的任务</summary><pre>${labelText(r.prompt)}</pre></details>
        ${rights}
        <div class="row"><code>${labelText(r.case)}</code><a href="#domains/${r.domain}">查看该领域结果 ↗</a></div>
      </div>`;
    if(!chart){bindPieces(r);bindCompare(r);}
    afterAnswer(scroll);
  }
  function afterAnswer(scroll){
    $("more-pairs").onclick=()=>goPair(at+1);
    if(scroll){
      $("pair-answer").focus({preventScroll:true});
      $("pair-answer").scrollIntoView({block:"start"});
    }
    pairStats();
  }
  function setupGallery(){
    $("pair-filter").innerHTML=pairFilters.map(([id,label,pred])=>`<button type="button" data-filter="${id}">${labelText(label)} <small>${book.rows.filter(pred).length}</small></button>`).join("");
    $("pair-filter").onclick=e=>{
      const key=e.target.closest("button")?.dataset.filter;
      if(key)choosePool(key);
    };
    $("pair-next").onclick=()=>goPair(at+1);
    $("pair-prev").onclick=()=>goPair(at-1);
    $("pair-index").onchange=e=>{
      const v=e.target.valueAsNumber;
      if(!Number.isInteger(v)||v<1||v>pool.length)e.target.value=at+1;
      else goPair(v-1);
    };
    $("pair-index").onkeydown=e=>{if(e.key==="Enter")e.target.blur()};
    $("pair-ballot").onclick=e=>{
      const c=e.target.closest("button")?.dataset.choice;
      if(c!==undefined)revealPair(Number(c));
    };
    for(const host of [$("pair"),$("result")])host.addEventListener("click",e=>{
      const el=e.target.closest(".expand");
      if(!el)return;
      const box=document.createElement("dialog");
      box.setAttribute("aria-label",el.getAttribute("aria-label"));
      const close=document.createElement("button");
      close.textContent="关闭 ×";
      close.className="secondary";
      box.append(close,el.querySelector("img").cloneNode(true));
      document.body.appendChild(box);
      box.onclose=()=>box.remove();
      box.onclick=()=>box.close();
      box.showModal();
    });
    const n=book.counts["data-viz"];
    const pages=book.counts["slide-aesthetics"]+book.counts.poster;
    $("pair-scope").textContent=`共 ${book.rows.length-n-pages} 对测试续写、${n} 对独立图表和 ${pages} 对会议版面，顺序固定打乱。版面对照在同一套网格上摆放三块文字，揭晓后可查看原位。展示子集不能代表所有领域或真实的来源比例。`;
    pairStats();
  }
