function setupAlerts(){
  const all=data.alerts;
  if(!all||!Object.keys(all).length)return;
  const forecast=$("alert-summary"),archive=$("alert-archive"),engine=$("alert-engine"),
    rate=$("alert-rate"),side=$("alert-side");
  const names={qwen9:"Qwen3.5 9B",glm9:"GLM-4 9B",ministral14:"Ministral 3 14B",ai:"原配对模型"};
  const extra={crosswoz:"中文问询 · CrossWOZ","d2l-zh":"中文教材 · D2L","d2l-en":"英文教材 · D2L",wp2018:"英语故事 · WritingPrompts"};
  const option=key=>opt(key,extra[key]||domainsById[all[key].domain].label,key==="held-fiction");
  const keys=Object.keys(all);
  archive.innerHTML=`<optgroup label="留出测试">${keys.filter(k=>!extra[k]).map(option).join("")}</optgroup>
    <optgroup label="外部档案">${keys.filter(k=>extra[k]).map(option).join("")}</optgroup>`;
  rate.innerHTML=[1,5,10,20,50].map(n=>opt(n,n+"%",n===10)).join("");
  function changeArchive(){
    const models=new Set(all[archive.value].scenarios.map(r=>r.source));
    engine.innerHTML=Object.keys(names).filter(m=>models.has(m)).map(m=>opt(m,names[m],m===engine.value)).join("");
    draw();
  }
  function draw(){
    const row=all[archive.value],basis=Number(rate.value),kind=side.value;
    const target=kind==="model"?"疑似模型生成":"偏向人类材料";
    const results=row.scenarios.filter(r=>r.source===engine.value&&r.prevalence===basis)
      .sort((a,b)=>b.setting-a.setting);
    const stats=r=>{
      const v=r[kind],correct=v.correct_per_1000,wrong=v.false_per_1000,total=correct+wrong;
      const desc=v.interval?`保守 95% 区间　${pct(v.interval[0])} 至 ${pct(v.interval[1])}`:"没有此类提示，无法估计比例";
      const width=Number.isFinite(v.precision)?pct(v.precision,3):"0%";
      return `<article class="alert-result">
        <h3>${r.setting===50?"默认":"按场景调整"} · 先验 ${r.setting}%</h3>
        <div class="alert-top">提示中方向正确的比例 <strong>${pct(v.precision)}</strong></div>
        <div class="alert-meter${total?"":" empty"}" aria-hidden="true"><i style="width:${width}"></i></div>
        <p class="hint">${desc}</p>
        <dl>
          <div><dt>每千份中发出此提示</dt><dd>${fmt(total,1)}</dd></div>
          <div><dt>其中方向正确</dt><dd>${fmt(correct,1)}</dd></div>
          <div><dt>其中方向错误</dt><dd>${fmt(wrong,1)}</dd></div>
          <div><dt>每千份中证据不足</dt><dd>${fmt(r.uncertain_per_1000,1)}</dd></div>
        </dl></article>`;
    };
    forecast.innerHTML=`<p class="hint">${row.excluded?`排除 ${number(row.excluded)} 道未答齐题目。`:""}${number(row.common)} 道共同题中按组抽取 ${number(row.groups)} 道，在“${labelText(domainsById[row.domain].label)}”领域看“${target}”提示。${basis===50?"场景比例和默认设置相同。":""}</p>
      <div class="alert-grid">${results.map(stats).join("")}</div>
      <p class="hint">方向错误指${kind==="model"?"历史人类材料被提示为模型生成":"生成文本被提示为人类材料"}。各项分别四舍五入，另一方向的提示可切换查看。</p>`;
  }
  archive.addEventListener("change",changeArchive);
  for(const field of [engine,rate,side])field.addEventListener("change",draw);
  $("alerts").hidden=false;
  changeArchive();
}
