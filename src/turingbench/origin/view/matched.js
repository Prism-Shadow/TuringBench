let openMatch;
  function setupMatched(){
    const source=data.matched;
    if(!source||!source.review)return;
    const engine=$("mx-engine"),section=$("mx-topic"),view=$("mx-view"),filter=$("mx-filter");
    const engines={review:"默认读文复核",counts:"中文计数说明"};
    const trials={native:"原长 · 全部题",matched:"原长 · 共同题",equal:"等长 · 共同题"};
    const names={human:"历史人类稿",ai:"原配对模型",qwen9:"Qwen3.5 9B",glm9:"GLM-4 9B",ministral14:"Ministral 3 14B"};
    const notices={h:"偏向人类",m:"疑似模型",u:"证据不足"};
    const extra={crosswoz:"中文问询 · CrossWOZ","d2l-zh":"中文教材 · D2L","d2l-en":"英文教材 · D2L",wp2018:"英语故事 · WritingPrompts"};
    const ranks={low:"人类稿最低",mix:"高低都有",high:"人类稿最高",ties:"边界平分"};
    const kinds={all:"所有题目",...ranks,full:"全部明确判对",pending:"至少一份证据不足",miss:"历史人类稿被误报",opposite:"模型稿判成相反方向",open:"可盲看的原配对"};
    const readable=new Set((data.gallery?.rows||[]).map(t=>t.case));
    const selected=(k,opts,back)=>Object.hasOwn(opts,k)?k:back;
    let block,rows=[],items=[],index=0;
    const hit=(r,k)=>k==="all"||r.rank===k||r[k]===true;
    const nOf=(k)=>rows.filter(r=>hit(r,k)).length;
    function point(t){
      const q=t[view.value==="equal"?"equal":"native"];
      const [h,...rest]=q.p,lo=Math.min(...rest),hi=Math.max(...rest),a=q.choices.slice(1);
      const rank=h<lo?"low":h>hi?"high":lo<h&&h<hi?"mix":"ties";
      return {id:t.case,p:q.p,d:q.choices,rank,open:readable.has(t.case),
        full:q.choices==="h"+"m".repeat(a.length),pending:q.choices.includes("u"),
        miss:q.choices[0]==="m",opposite:a.includes("m")&&a.includes("h")};
    }
    function addr(){
      if(location.hash.startsWith("#overview")||!location.hash){
        const ref=items[index]?.id||"";
        const tag=["#overview","matched",engine.value,section.value,view.value,filter.value,ref].join("/");
        if(location.hash!==tag)history.replaceState(null,"",tag);
      }
    }
    function render(write){
      const row=items[index];
      $("mx-back").disabled=$("mx-next").disabled=items.length<2;
      $("mx-download").disabled=!row;
      $("mx-count").textContent= row?"第 "+number(index+1)+" / "+number(items.length)+" 题":"没有符合条件的题目";
      const example=$("mx-example");
      example.hidden=!row?.open;
      if(row?.open)example.href="#gallery/"+row.id;else example.removeAttribute("href");
      if(write)addr();
      if(!row){
        $("mx-case").innerHTML='<p class="hint">换一种筛选方式可看其他题。这里观察到零次，仍无法排除新材料出现这种情形。</p>';
        return;
      }
      const line=(v,i)=>{
        const verdict=row.d[i],human=i===0,kind=human?"ref":verdict;
        const exact=pct(v,5);
        return `<div class="mx-line mx-${kind}">
          <span>${labelText(names[block.sources[i]])}</span>
          <div class="mx-scale" aria-hidden="true"><b style="left:${pct(row.p[0],5)}"></b><i style="left:${exact}"></i></div>
          <strong title="${exact}">${pct(v,1)}</strong>
          <span class="mx-call v-${verdict}">${notices[verdict]}</span></div>`;
      };
      $("mx-case").innerHTML=`<div class="mx-line mx-axis"><span>已知来源</span>
          <div class="mx-range"><span>0</span><span>50</span><span>100%</span></div><span>分数</span><span>判定</span></div>
        ${row.p.map(line).join("")}
        <p class="mx-note"><strong>${ranks[row.rank]}</strong> · ${row.full?"每份都明确判对":row.pending?"至少一份证据不足":"有明确误判"}。竖线标出历史稿的分数。</p>
        <code class="mx-id">${labelText(row.id)}</code>`;
    }
    function choose(id="",write=true){
      items=rows.filter(r=>hit(r,filter.value));
      index=Math.max(0,items.findIndex(r=>r.id===id));
      for(const b of $("mx-ranks").querySelectorAll("button"))b.setAttribute("aria-pressed",String(b.dataset.k===filter.value));
      render(write);
    }
    function move(delta){
      if(!items.length)return;
      index=(index+items.length+delta)%items.length;
      render(true);
    }
    function display(key="all",id="",write=true){
      rows=block.items.filter(t=>view.value==="native"||t.equal).map(point);
      const n=rows.length,meta=block.panels[view.value];
      const interval=field=>meta.groups<20?"组数较少，仅列观察值":("95% 区间　"+meta.intervals[field].map(v=>pct(v)).join(" – "));
      $("mx-change").hidden=true;
      $("mx-caption").textContent=number(n)+" 道题 · "+number(meta.groups)+" 个来源组 · 每题一份历史稿和"+(block.sources.length-1)+"份模型稿。"+
        (view.value==="native"?"按原始篇幅判断。":view.value==="matched"?"只看能截到同样长度的原稿。":"各题截成相同字词数，最多 48 个单元。")+
        (engine.value==="counts"?"计数说明使用年代加严的对照，只测原长。不同方法的分母可能不同。":"");
      $("mx-n").textContent=number(n)+" 题";
      $("mx-bars").innerHTML=Object.keys(ranks).map(k=>`<span class="mx-${k}" style="width:${pct(nOf(k)/n,6)}"></span>`).join("");
      $("mx-ranks").innerHTML=Object.keys(ranks).map(k=>`<button type="button" class="mx-rank" data-k="${k}" aria-pressed="false">
          <i class="mx-${k}"></i><span>${ranks[k]}</span><span>${number(nOf(k))} 题</span><strong>${pct(nOf(k)/n)}</strong></button>`).join("");
      $("mx-decision").innerHTML=`<div class="hint">人类稿最低 · ${interval("all_above")}</div>
        <div class="mx-best"><span>全部明确判对</span><strong>${pct(nOf("full")/n)}</strong></div>
        <div>${number(nOf("full"))} / ${number(n)} 题</div><p class="hint">${interval("complete")}</p>`;
      filter.innerHTML=Object.entries(kinds).map(([k,v])=>opt(k,v+" · "+number(nOf(k)),k===key)).join("");
      choose(id,write);
    }
    function changeView(goal,kind,id,write){
      block=source[engine.value][section.value];
      const current=selected(goal,block.panels,"native");
      view.innerHTML=Object.keys(trials).filter(k=>block.panels[k]).map(k=>opt(k,trials[k],k===current)).join("");
      view.disabled=Object.keys(block.panels).length===1;
      display(kind,id,write);
    }
    function revise(topic,goal,kind,id,write){
      const parts=source[engine.value],keys=Object.keys(parts);
      const key=selected(topic,parts,"held-context-recall");
      const option=k=>opt(k,extra[k]||domainsById[parts[k].domain].label,k===key);
      const out=keys.filter(k=>extra[k]);
      section.innerHTML='<optgroup label="留出测试">'+keys.filter(k=>!extra[k]).map(option).join("")+'</optgroup>'+
        (out.length?'<optgroup label="外部档案">'+out.map(option).join("")+'</optgroup>':"");
      changeView(goal,kind,id,write);
    }
    function csv(){
      if(!items.length)return;
      const lines=[["判读方法","材料来源","篇幅","题号","分数排序","原始来源","模型来源条件估计","判定"]];
      for(const r of items){
        r.p.forEach((v,j)=>lines.push([engines[engine.value],section.selectedOptions[0].textContent,
            trials[view.value],r.id,ranks[r.rank],names[block.sources[j]],v,notices[r.d[j]]]));
      }
      const text=lines.map(r=>r.map(v=>'"'+String(v).replace(/"/g,'""')+'"').join(",")).join("\r\n");
      const a=document.createElement("a"),url=URL.createObjectURL(new Blob(["\uFEFF"+text+"\r\n"],{type:"text/csv;charset=utf-8"}));
      a.href=url;
      a.download=["Origin24",engine.value,section.value,view.value,filter.value].join("-")+".csv";
      document.body.append(a);a.click();a.remove();
      setTimeout(()=>URL.revokeObjectURL(url),2000);
    }
    const base="held-context-recall";
    engine.innerHTML=Object.keys(engines).filter(k=>source[k]).map(k=>opt(k,engines[k],k==="review")).join("");
    engine.onchange=()=>{
      const topic=section.value,id=items[index]?.id,notice=$("mx-change"),to=source[engine.value];
      const fallback=topic!==""&&!Object.hasOwn(to,topic);
      const target=fallback?"held-"+block.domain:topic;
      revise(target,view.value,"all",id,true);
      if(fallback){
        notice.textContent=extra[topic]+"没有这一版的判读结果。已切换到"+section.selectedOptions[0].textContent+"的域内留出材料，题目和分母均已改变。";
      }else if(id&&items[index]?.id!==id){
        notice.textContent="原题未进入这版测试，已显示该领域第一题。";
      }else return;
      notice.hidden=false;
    };
    section.onchange=()=>changeView(view.value,"all","",true);
    view.onchange=()=>display("all",items[index]?.id,true);
    filter.onchange=()=>choose();
    $("mx-ranks").onclick=e=>{
      const b=e.target.closest("[data-k]");
      if(b){filter.value=filter.value===b.dataset.k?"all":b.dataset.k;choose()}
    };
    $("mx-back").onclick=()=>move(-1);
    $("mx-next").onclick=()=>move(1);
    $("mx-download").onclick=csv;
    openMatch=([e,topic,goal,kind,id])=>{
      engine.value=selected(e,source,"review");
      revise(topic||base,goal,selected(kind,kinds,"all"),id,false);
    };
    $("matched").hidden=false;
    openMatch([]);
  }
