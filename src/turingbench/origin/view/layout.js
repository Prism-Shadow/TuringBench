// All pages are anonymous spatial schematics. The two blind versions share the 9 × 9 grid.
  const layoutNames=[
    "历史原位","历史位置吸附至网格","优先减小重叠的搜索",
    "Qwen3-VL 4B · 顺序一","Qwen3-VL 4B · 逆序","Ministral 3B · 顺序一","Ministral 3B · 逆序"
  ];
  const layoutColors=["#00695f","#a45413","#5445a1"];
  function planImage(q,k,caption){
    const variant=q.settings[k];
    const w=1080,h=Math.round(w/q.aspect);
    const X=x=>x*w/1e6,Y=y=>y*h/1e6;
    const rect=([x,y,a,b],style)=>`<rect x="${X(x)}" y="${Y(y)}" width="${X(a)}" height="${Y(b)}" ${style}/>`;
    const blocks=variant.xy.map((v,i)=>v.concat(q.blocks[i]));
    const points=[];
    const fields=blocks.map(([x,y,a,b],i)=>{
      const cx=X(x+a/2),cy=Y(y+b/2);
      let px,py;
      for(const [sx,sy] of [[0,0],[75,0],[0,75],[-75,0],[0,-75],[75,75],[-75,-75],[75,-75],[-75,75]]){
        px=Math.min(w-31,Math.max(31,cx+sx));
        py=Math.min(h-31,Math.max(31,cy+sy));
        if(points.every(p=>Math.hypot(p[0]-px,p[1]-py)>57))break;
      }
      points.push([px,py]);
      return `<line x1="${cx}" y1="${cy}" x2="${px}" y2="${py}" stroke="${layoutColors[i]}" stroke-width="4"/>
        <circle cx="${px}" cy="${py}" r="26" stroke="white" stroke-width="4" fill="${layoutColors[i]}"/>
        <text x="${px}" y="${py+12}" font-family="Arial,sans-serif" font-weight="bold" font-size="33" text-anchor="middle" fill="white">${i+1}</text>`;
    }).join("");
    const svg=`<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
      <rect width="100%" height="100%" fill="#fff"/>
      ${q.pictures.map(box=>rect(box,'stroke="#91a99e" stroke-width="3" stroke-dasharray="12 8" fill="#eff5ef"')).join("")}
      ${q.fixed.map(box=>rect(box,'stroke="#8d9f9c" stroke-width="1.5" fill="#cad4d2"')).join("")}
      ${blocks.map((box,i)=>rect(box,`stroke="${layoutColors[i]}" stroke-width="5" fill="${layoutColors[i]}" fill-opacity=".28"`)).join("")}
      ${fields}</svg>`;
    return `<button class="expand wire" type="button" aria-label="放大版面 ${labelText(caption)}">
      <img alt="${labelText(caption)} 线框" src="data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}"></button>`;
  }
  function showLayout(r){
    const q=r.layout;
    $("pair-title").innerHTML=`<div class="kicker">LAYOUT <b></b> ${labelText(domainsById[r.domain].label)}</div>
      <span class="hint">会议材料 · 同页放回三个文字块</span>`;
    $("pair-task").innerHTML=`<h2>哪一页的三个色块由模型摆放？</h2>
      <p>灰色为固定文字，虚线是图像。两边都按同一网格定位。注意字号较大的块在哪里，与其他文字有没有间距。点击可放大。</p>
      <div class="size-key"><span>最大字号占页高</span>${q.font.map((v,i)=>`<span><b>${i+1}</b> ${pct(v/1e6,2)}</span>`).join("")}</div>`;
    $("pair-items").innerHTML=r.items.map((k,j)=>`<article class="sample">
      <div class="row"><span class="letter">${letters[j]}</span><strong></strong></div>
      ${planImage(q,k,letters[j])}</article>`).join("");
  }
  function placed(q,k,title){
    const g=q.settings[k];
    const row=(name,v)=>`<div><dt>${name}</dt><dd>${v}</dd></div>`;
    return `<article class="sample placed"><h3>${labelText(title)}</h3>${planImage(q,k,title)}
      <dl>${row("字符中心冲突",`${g.hits[0]} / ${q.total} · ${pct(g.hits[0]/q.total)}`)}
      ${row("与其他文字有间距",`${g.clear} / 3 块`)}
      ${row("大字块位置更高",g.first===null?"字号差较小":(g.first?"是":"否"))}
      ${row("容纳空白方框",pct(g.space/10201))}
      ${g.placement?row("三块重排估计",chance(g.placement[0])+(g.placement[1]?" · 提示":" · 保留疑问")):""}</dl></article>`;
  }
  function layoutAnswer(r,choice,picked){
    const q=r.layout;
    const verdict=r.identical?"这两套位置相同":choice<2?(choice===r.modelSide?"你选对了":"你选中了历史位置"):"放置方式";
    const name=k=>layoutNames[k]+(k===1||k===q.pick?`（${letters[r.items.indexOf(k)]}）`:"");
    for(const [i,el] of Array.from($("pair-items").querySelectorAll("strong")).entries()){
      el.textContent=i===r.modelSide?"模型放置":"历史位置 · 网格吸附";
    }
    $("pair-ballot").hidden=true;
    $("pair-answer").innerHTML=`
      <div class="answerline row">
        <div><p class="hint">你${picked}</p><h2>${verdict}</h2>
          <p>${letters[r.modelSide]} 由 ${layoutNames[q.pick]} 放置，${letters[1-r.modelSide]} 由历史原位吸附到最近的可用格点。</p></div>
        <button class="primary" type="button" id="more-pairs">下一组 <span>→</span></button>
      </div>
      <div class="row placement-head"><h2>回到原位置比较</h2>
        <label>对照方式 <select id="placement-select">${layoutNames.map((_,i)=>i?opt(i,name(i),i===q.pick):"").join("")}</select></label>
      </div>
      <p class="hint">试选网格吸附，查看只受位置精度影响的变化。顺序一与逆序调整的是给模型看三个色块的先后。</p>
      <div class="twin">${placed(q,0,name(0))}<div id="placement-view" aria-live="polite"></div></div>
      ${q.settings[0].placement?'<p class="hint">本页属于未参与拟合的作者组。另按位置估计三块文字的重排可能性，原位也先吸附至网格。只对照两款指定模型，不能判断作者。单靠减少重叠的搜索也会被漏掉。</p>':'<p class="hint">本页所在的作者组参与过版面模型拟合或校准，省略该模型对这页的估计。</p>'}
      ${q.duplicate?notice("这页有完全重合的文字框，PDF 的重复绘制可能夸大位置冲突。"):""}
      <details><summary>位置测量能说明什么</summary>
        <p>只算三块移位文字。一个字符的中心落入另一个文字块内非空白字符框的中央区域（宽高各取 60%），就算一次冲突。白色、透明或重复绘制的内容也可能被计入。没有测实际笔画重叠。</p>
        <p>间距要求与其他所有文字框至少隔开 1% 页宽或页高。最大字号比第二块大至少 20% 时，才检查其中心是否比另两块都高出至少 1% 页高。字号大的块不一定是标题。</p>
        <p>容纳空白方框是 10% 页宽、10% 页高的小框在 10,201 个位置不碰到已提取文字或图像框的比例。文字挤在一起也会增加空白。线框只比较空间安排，不能判断整页审美、阅读效果或文件作者。</p>
      </details>
      <div class="attribution"><h3>原始材料</h3>
        <p><a target="_blank" rel="noreferrer" href="https://aclanthology.org/${encodeURIComponent(q.article)}/">ACL Anthology · ${labelText(q.article)} ↗</a>
        　${r.year} 年，附件第 ${q.page} 页。图中只显示位置与尺寸。作者和题名见原页面。</p>
        <div class="row"><code>${labelText(r.case)}</code><a href="#domains/${r.domain}">查看该领域结果 ↗</a></div>
      </div>`;
    const select=$("placement-select");
    select.onchange=()=>{
      const k=Number(select.value);
      $("placement-view").innerHTML=placed(q,k,name(k));
    };
    select.onchange();
  }
