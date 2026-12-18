function cinemaMetric(line,timing){
  let count=0;
  const marked=new Set();
  const n=timing?7:5;
  for(let i=0;i<n;i++){
    const hit=timing?Math.abs(+line[i]-line[i+1])>=3:
      line[i]===line[i+2]&&line[i+1]===line[i+3]&&line[i]!==line[i+1];
    if(hit){
      count++;
      for(let j=0;j<(timing?2:4);j++)marked.add(i+j);
    }
  }
  return {count,n,marked,ratio:count/n};
}
function cinemaOrders(line,model,tag,order){
  const shift=tag==="distance"?1:0;
  const size=model[0].length;
  const timing=tag==="duration";
  const totals=new Array(10).fill(0);
  for(const c of line.slice(1,-1))totals[+c]++;
  const all=[];
  function build(s){
    if(s.length===7){
      if(!timing&&s[6]===line[7])return;
      s+=line[7];
      const a=Array.from(s,c=>+c-shift);
      let score=model[0][a[0]];
      for(let i=1;i<8;i++){
        const pair=a[i-1]*size+a[i];
        score+=i===1||order==="one"?model[1][pair]:model[2][a[i-2]*size*size+pair];
      }
      const ratio=cinemaMetric(s,timing).ratio;
      all.push({s,score,ratio});
      return;
    }
    for(let j=0;j<totals.length;j++){
      if(!totals[j]||(!timing&&+s[s.length-1]===j))continue;
      totals[j]--;
      build(s+j);
      totals[j]++;
    }
  }
  build(line[0]);
  const highest=Math.max(...all.map(r=>r.score));
  let total=0,sampled=0;
  for(const r of all){
    r.weight=Math.exp(r.score-highest);
    r.top=highest-r.score<=1e-10;
    total+=r.weight;
    sampled+=r.ratio*r.weight;
  }
  for(const r of all)r.p=r.weight/total;
  all.sort((a,b)=>a.top&&b.top?(a.s<b.s?-1:a.s>b.s?1:0):b.score-a.score);
  const ties=all.filter(r=>r.top);
  return {all,expected:sampled/total,best:avg(ties.map(r=>r.ratio)),ties:ties.length};
}
function setupCinema(){
  if(!data.cinema?.scale)return;
  $("cinema").hidden=false;
  const track=$("cin-track"),choice=$("cin-film"),indices=$("cin-window");
  const model=$("cin-model"),rank=$("cin-option");
  const demos={scale:["6d7b222e0c0cb3edbc3d4162",41],duration:["2b3ebe2e56ee55f99f271903",50]};
  let panel,film,raw,est,timing;
  function archive(){
    panel=data.cinema[track.value];
    timing=track.value==="duration";
    const demo=demos[track.value];
    choice.innerHTML=panel.rows.map((r,j)=>opt(j,r[1]+" · "+r[0].slice(0,6),demo&&demo[0]===r[0])).join("");
    windows(demo?.[1]||0);
  }
  function windows(start){
    film=panel.rows[+choice.value];
    const count=film[3].length/8;
    indices.innerHTML=Array.from({length:count},(_,i)=>opt(i,(i+1)+" / "+count,i===start)).join("");
    arrange();
  }
  function arrange(){
    const start=+indices.value*8;
    raw=film[3].slice(start,start+8);
    est=cinemaOrders(raw,panel.models[film[2]],track.value,model.value);
    rank.innerHTML=est.all.map((s,j)=>opt(j,`${j+1} / ${est.all.length} · ${pct(s.p,2)}${s.top?" · 首选":""}${s.s===raw?" · 原序":""}`)).join("");
    $("cin-task").textContent=timing?"相邻时长跨三档或更多":"连续四段按 A–B–A–B 轮换";
    $("cin-key").textContent=`归档编号 ${film[0]}，第 ${+indices.value+1} 组。${timing?"按年份留出 "+film[2]+" 年的影片。":"这次拟合未使用导演 "+film[2]+" 的影片。"} 原序代码 ${raw}。`;
    $("cin-human").innerHTML=band("历史原序",raw);
    const group=panel.reference;
    const rows=[
      ["历史原序",group.human],["随机排列",group.random],
      ["按概率采样",group[model.value+"_sample"]],["只选最高分",group[model.value+"_best"]]
    ];
    const maximum=Math.max(...rows.map(r=>r[1]));
    $("cin-avg").innerHTML=`<h3>全部影片中的${timing?"大幅变化":"四段轮换"}</h3>
      <div class="cin-count">${panel.rows.length} 部影片 · ${number(panel.n)} 组 · 影片等权</div>`+
      rows.map(([name,value])=>`<div class="cin-bar"><span>${name}</span><i aria-hidden="true"><em style="width:${100*value/maximum}%"></em></i><b>${pct(value,2)}</b></div>`).join("")+
      `<p class="hint">每组有 ${timing?7:5} 次机会。计数除以机会数后再求平均。采样栏为所有方案按模型概率加权的结果。</p>`;
    draw();
  }
  function band(title,line){
    const score=cinemaMetric(line,timing);
    const scales=["前景","极特写","特写","近景","中景","中远","远景","极远","插入"];
    const lengths=["最短","较短","中等","较长","最长"];
    const tiles=Array.from(line,(c,i)=>{
      const ink=timing?"tempo":c==="0"||c==="8"?"other":"scale";
      const label=(timing?lengths:scales)[+c];
      const high=timing?12+21*(+c):ink==="scale"?98-(+c-1)*13:60;
      return `<div class="cin-unit ${score.marked.has(i)?"cin-mark":""}"><i class="${ink}" aria-hidden="true"><em style="height:${high}%"></em></i><span>${label}</span></div>`;
    }).join("");
    return `<div class="cin-result"><strong>${title}</strong><b>${score.count} / ${score.n} 次</b></div><div class="cin-strip">${tiles}</div>`;
  }
  function draw(){
    const r=est.all[+rank.value];
    const title=r.s===raw?(r.top?"首选与原序一致":"选到原序"):r.top?"模型首选":"备选顺序";
    $("cin-order").innerHTML=band(title,r.s);
    const extra=est.ties>1?`有 ${est.ties} 种并列首选。`:"";
    $("cin-note").textContent=`底线标出符合条件的位置。${timing?"柱高表示片内时长档。":track.value==="distance"?"柱越高景别越近。":"柱越高景别越近，灰纹表示前景或插入。"}本组共有 ${est.all.length} 种排法。${extra}按概率采样的预期比例为 ${pct(est.expected,2)}，只选最高分为 ${pct(est.best,2)}。`;
  }
  function move(step){
    const n=indices.options.length;
    indices.value=String((+indices.value+n+step)%n);
    arrange();
  }
  track.onchange=archive;
  choice.onchange=()=>windows(0);
  indices.onchange=arrange;
  model.onchange=arrange;
  rank.onchange=draw;
  $("cin-prev").onclick=()=>move(-1);
  $("cin-next").onclick=()=>move(1);
  archive();
}
