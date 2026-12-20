"use strict";
function makeVerse(data){
  const hp=[...data.reader.tails.human],mp=[...data.reader.tails.model];
  const matches=c=>data.letters[c]||[];
  const known=new Map(data.rows.map(r=>[r.lines[0],r]));
  const adapt=s=>Array.from(s,c=>data.characters[c]||c).join("");
  function parse(text){
    const lines=text.trim().normalize("NFKC").split(/[\s，。；？！、,.!?;…]+/u).filter(Boolean);
    if(lines.length!==4||!lines.every(line=>/^[\u3400-\u9fff\u{20000}-\u{2a6df}\u{2a700}-\u{2ebef}]{7}$/u.test(line)))
      throw new Error("请输入四句，每句恰好七个汉字。句间用标点或换行隔开，不要写标题。");
    return lines.map(adapt);
  }
  function rhyme(lines){
    const last=t=>Array.from(t).at(-1),i=last(lines[1]),j=last(lines[3]),f=matches(last(lines[0]));
    const target=f.length===1?f[0]:null,left=matches(i),right=matches(j);
    const shared=left.filter(x=>right.includes(x));
    const pass=i!==j&&(target?shared.includes(target):shared.length>0);
    const pair=[i,j].map(c=>c+"（"+(matches(c).join("、")||"平声未收") +"）").join("　");
    const reason=i===j?"两句末字相同":!left.length||!right.length?"有字查不到平声韵部":
      !shared.length?"未查到共同的平声韵部":!pass?"与起句指定的部不符":"按本题规则达标";
    return {target,left,right,i,j,shared,pass,pair,reason};
  }
  function features(lines){
    const row=lines.map(s=>Array.from(s)),tail=row.slice(1),first=row[0];
    const grams=n=>tail.flatMap(line=>line.slice(0,8-n).map((_,i)=>line.slice(i,i+n).join("")));
    const units=grams(1),bi=grams(2),lex=data.reader.lexicon;
    const x=[];
    for(const tokens of [units,bi,grams(3)]){
      let a=0,b=0,c=0;
      for(const t of tokens){
        const [h,m]=lex.counts[t]||[0,0],r=m/lex.repeats;
        a+=Math.log((r+.5)/(h+.5));b+=Number(h+m===0);c+=Math.log1p(h+r);
      }
      x.push(a/tokens.length,b/tokens.length,c/tokens.length);
    }
    let column=0,adjacent=0,repeat=0,toggle=0;
    for(let k=0;k<7;k++)column+=4-new Set(row.map(v=>v[k])).size;
    tail.forEach((line,i)=>{
      adjacent+=line.slice(1).filter((c,k)=>c===line[k]).length;
      repeat+=7-new Set(line).size;
      for(const k of [1,3,5])toggle+=Number(!!matches(line[k]).length!==!!matches(row[i][k]).length);
    });
    const r=rhyme(lines);
    x.push(
      21-new Set(units).size,18-new Set(bi).size,units.filter(c=>first.includes(c)).length,
      column,adjacent,repeat,Number(r.pass),Number(r.i===r.j),
      [r.left,r.right].filter(v=>!v.length).length,[r.left,r.right].filter(v=>v.length>1).length,
      units.filter(c=>matches(c).length>0).length,Number(matches(tail[1][6]).length>0),toggle
    );
    if(x.length!==data.features.length||!x.every(Number.isFinite))throw new Error("无法核实测量值。");
    return x;
  }
  function predict(lines){
    const x=features(lines),model=data.reader,fit=model.fit;
    const terms=x.map((v,i)=>(v-fit.center[i])*fit.weight[i]);
    const raw=terms.reduce((a,b)=>a+b,fit.offset);
    const z=raw*model.calibration.slope+model.calibration.offset,probability=1/(1+Math.exp(-z));
    const human_tail=(1+hp.filter(t=>t>=raw-1e-12).length)/(1+hp.length);
    const model_tail=(1+mp.filter(t=>t<=raw+1e-12).length)/(1+mp.length);
    let direction="uncertain";
    if(model.tails.usable){
      if(probability>=.8&&human_tail<=.05)direction="model";
      if(probability<=.2&&model_tail<=.05)direction="human";
    }
    return {x,terms,raw,probability,human_tail,model_tail,direction};
  }
  function inspect(input){
    const lines=parse(input),match=known.get(lines[0]);
    const allowed=!match||match.split==="test";
    return {lines,rhyme:rhyme(lines),match,prediction:allowed?predict(lines):null};
  }
  return {parse,rhyme,features,predict,inspect};
}
if(typeof module!=="undefined"&&module.exports)module.exports={makeVerse};
if(typeof document!=="undefined")(function(){
  const $=id=>document.getElementById(id);
  const names={historical:"历史稿",glm9:"GLM-4",ministral14:"Ministral 3",qwen9:"Qwen3.5"};
  const labels={human:"更像历史续句",model:"疑似模型续写",uncertain:"证据不足"};
  const decimals=(n,d=3)=>Number(n).toFixed(d);
  const count=n=>Number(n).toLocaleString("en-US");
  const pct=(n,d=1)=>decimals(n*100,d)+"%";
  function estimate(n){
    return n<0.0001?"低于 0.01%":n>0.9999?"高于 99.99%":pct(n,2);
  }
  function reading(k,v,digits=3){
    if([15,16,20].includes(k))return v?"是":"否";
    if([1,4,7].includes(k))return pct(v,2);
    return k>=9?String(v):decimals(v,digits);
  }
  const sign=v=>v===0?"0":(v>0?"+":"−")+(Math.abs(v)<0.0005?Math.abs(v).toExponential(1):decimals(Math.abs(v)));
  const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
  const html=(key,s)=>{$(key).innerHTML=s;};
  const text=(key,s)=>{$(key).textContent=s;};
  const row=cells=>"<tr>"+cells.map(x=>"<td>"+esc(x)+"</td>").join("")+"</tr>";
  function table(labels,body){
    return "<table><thead><tr>"+labels.map(x=>"<th>"+esc(x)+"</th>").join("")+"</tr></thead><tbody>"+body.map(row).join("")+"</tbody></table>";
  }
  let data,lib,subset=[],index=0,side=0,selected,code,visible=false;
  let inspected=null;
  function menu(view){
    $("blind").hidden=view==="single";$("single").hidden=view!=="single";
    $("compare").setAttribute("aria-pressed",view==="blind");
    $("inspect").setAttribute("aria-pressed",view==="single");
    window.scrollTo(0,0);
  }
  function allValid(r){
    return ["glm9","qwen9","ministral14"].every(m=>!!r.answers[m]);
  }
  function refresh(){
    code=$("model").value+$("mode").value;
    const scope=$("scope").value;
    subset=data.rows.filter(r=>{
      const v=r.answers[code];
      if(!v)return false;
      if(scope==="test")return r.split==="test"&&allValid(r)&&(!$("mode").value||Object.values(r.answers).every(Boolean));
      if(scope==="all")return true;
      if(scope==="copy")return v.some(line=>r.lines.slice(1).includes(line));
      return lib.rhyme(r.lines).pass!==lib.rhyme([r.lines[0],...v]).pass;
    });
    index=0;
    load();
  }
  function load(){
    visible=false;
    $("show").hidden=false;
    $("outcome").hidden=true;
    $("outcome").replaceChildren();
    $("reading").hidden=!subset.length;
    $("empty").hidden=!!subset.length;
    $("next").disabled=$("previous").disabled=$("again").disabled=subset.length<2;
    text("position",subset.length?count(index+1)+" / "+count(subset.length):"0 / 0");
    if(!subset.length){selected=null;return;}
    selected=subset[index];
    side=Math.floor(Math.random()*2);
    text("first",selected.lines[0]);
    const target=selected.target?"指定"+selected.target:"同一平声韵部";
    text("request","第二、四句末字不同 · "+target+($("mode").value?" · 备选字 "+selected.options:""));
    text("sample-note","只显示严格符合三句七字的回答。未通过格式检查的样本保留在下方统计。");
    cards();
  }
  function versions(){
    const pair=[selected.lines,[selected.lines[0],...selected.answers[code]]];
    return side?pair.reverse():pair;
  }
  function cards(){
    versions().forEach((lines,i)=>{
      const box=i?"right":"left",orig=i===side,key=orig?"历史稿":names[$("model").value]+" 续写";
      const probe=lib.rhyme(lines),letter=i?"乙":"甲";
      const sign=letter+(visible?"　"+key:" 稿");
      const verse=lines.slice(1).map((l,j)=>{
        const chars=Array.from(l);
        if(visible&&j!==1){
          const last=chars.pop();
          return "<div>"+esc(chars.join(""))+'<mark class="'+(probe.pass?"ok":"")+'">'+esc(last)+"</mark></div>";
        }
        return "<div>"+esc(l)+"</div>";
      }).join("");
      const p=visible?'<div class="post"><p>'+esc(probe.pair)+"</p><p>"+esc(probe.reason)+'</p><button data-use="'+i+'">核对'+letter+'稿</button></div>':
        '<button data-vote="'+i+'">我选'+letter+'稿为历史稿</button>';
      $(box).className=visible?(orig?"historical":"generated"):"";
      html(box,'<span class="tag">'+esc(sign)+'</span><div class="poem">'+verse+"</div>"+p);
    });
    document.querySelectorAll("[data-vote]").forEach(b=>b.onclick=()=>reveal(Number(b.dataset.vote)));
    document.querySelectorAll("[data-use]").forEach(b=>b.onclick=()=>use(versions()[Number(b.dataset.use)]));
  }
  function reveal(choice){
    if(visible||!selected)return;
    visible=true;
    $("show").hidden=true;
    cards();
    const r=selected,same=r.lines.slice(1).every((l,j)=>l===r.answers[code][j]);
    const common=r.answers[code].filter(l=>r.lines.slice(1).includes(l)).length;
    const picked=choice===null?"":choice===side?"你选中了档案原作。":"你选到的是模型返回的版本。";
    const result=same?"这两份文字逐字相同。从内容无法区分。":picked+(side?"乙":"甲")+"稿见于历史档案。";
    const mark=r.split==="test"?"留出题":"此起句曾用于拟合、选版或校准，仅供阅读。";
    html("outcome","<strong>"+esc(result)+"</strong><p>"+esc(r.author)+"《"+esc(r.title)+"》</p><p>"+esc(r.text.join("　"))+
      '</p><p class="minor">'+esc(r.file)+" 第 "+r.index+" 条　·　"+common+" 句见于本题原作　·　"+esc(mark)+"</p>");
    $("outcome").hidden=false;
  }
  function use(lines){
    menu("single");
    $("input").value=lines.join("\n");
    display();
  }
  function display(){
    try{
      inspected=lib.inspect($("input").value);
      const {lines,rhyme:r,match,prediction:p}=inspected;
      let body="<h2>"+esc(r.reason)+"</h2><p>"+esc(r.pair)+"</p><p class='minor'>"+esc(r.target?"按起句指定"+r.target:"起句未指定韵部")+"。多音字可能对应多个部，需结合语义核实。</p>";
      if(match){
        const exact=match.lines.every((v,j)=>v===lines[j]);
        const found=Object.values(match.answers).filter(z=>z&&z.every((v,j)=>v===lines[j+1])).length;
        body+="<p>"+esc(exact?"全文与本次收录的历史稿一致。":"起句见于本次历史档案。")+esc(match.author)+"《"+esc(match.title)+"》"+
          (found?"　另有 "+found+" 份模型返回的三句与本次输入完全一致。":"")+"</p>";
        if(exact&&found){
          body+='<div class="signal model"><b>同一份文字有两次来源记录</b>古籍和模型回答里的文字相同。仅凭这四句，无法判断是从哪里取得的。</div>';
        }else if(exact&&p?.direction==="model"){
          body+='<div class="signal model"><b>这是一次历史稿误报</b>以下估计只依据用字和形式。这首诗已见于 2021 年的档案，不能据此推断它是模型原创。</div>';
        }
      }
      if(!p){
        html("report",body+"<h3>暂不估计来源</h3><p>起句见于训练、开发或校准。可以查韵，不能将它当作留出题。</p>");return;
      }
      body+='<h3>本题条件下的续写估计</h3><div class="mini-stat"><strong class="estimate">'+estimate(p.probability)+"</strong><b>"+esc(labels[p.direction])+"</b></div>"+
        '<p class="minor">两类先验各半。历史组的高分尾部占 '+pct(p.human_tail,2)+"，模型组的低分尾部占 "+pct(p.model_tail,2)+"。用字容易带出年代差异。未测试当代人按同一题续写的情况。</p>";
      for(const [dir,title,mul]of [["model","偏模型",1],["human","偏历史",-1]]){
        const order=p.terms.map((v,j)=>[v*mul,j]).filter(([v])=>v>0).sort((a,b)=>b[0]-a[0]).slice(0,2);
        body+='<div class="signal '+dir+'"><b>'+title+"</b>"+(order.length?order.map(([v,j])=>"<p>"+esc(data.features[j])+" · "+reading(j,p.x[j])+"，贡献 "+sign(p.terms[j])+"</p>").join(""):"<p>无同向贡献。</p>")+"</div>";
      }
      body+='<p class="minor">贡献按训练均值居中，正值增加原分，负值降低原分。次数比是平滑后模型频次除以历史频次。仅作统计对照。</p>';
      body+="<details><summary>全部 "+data.features.length+" 项和计算方式</summary>"+table(["指标","本次值","分差贡献"],data.features.map((v,j)=>[v,reading(j,p.x[j],4),sign(p.terms[j])]))+
        "<p>截距 "+decimals(data.reader.fit.offset,4)+" 加全部贡献，得到原分 "+decimals(p.raw,4)+"。乘 "+decimals(data.reader.calibration.slope,4)+"，再加 "+decimals(data.reader.calibration.offset,4)+"，最后取逻辑函数。展示有舍入。</p></details>";
      html("report",body);
    }catch(err){
      text("report",err.message);
      inspected=null;
    }
  }
  function numbers(){
    const p=data.results;
    html("stats","<b>"+count(data.rows.length)+"</b>历史起句 · "+count(p.all.groups)+" 个署名组");
    function side(title,z,hint){
      const view=Object.keys(names).map(k=>{
        const q=z.sources[k+(hint&&k!=="historical"?"/hint":"")];
        return [names[k],count(q.strict),count(q.passed),pct(q.passed/z.n)];
      });
      return "<div><h3>"+title+" · "+count(z.n)+" 题</h3>"+table(["版本","格式合格","达标","达标率"],view)+"</div>";
    }
    html("performance",'<div class="table-pair">'+side("全部起句",p.all,false)+side("只看指定韵部，附字表",p.named,true)+"</div>"+
      "<details><summary>同一批指定韵部的题，字表带来多大变化</summary>"+
      table(["生成器","无字表","附字表","变化（百分点）"],Object.keys(names).slice(1).map(n=>{
        const x=p.named.sources[n].passed/p.named.n,y=p.named.sources[n+"/hint"].passed/p.named.n;
        return [names[n],pct(x),pct(y),decimals(100*(y-x),2)];
      }))+"<p>起句、生成器和采样种子相同。改变提示可能连带改变句意和具体措辞。不能拿上表全体和有指定韵部的子集直接相减。</p></details>");
    html("eval","<p>用 "+count(data.test.pairs)+" 个三款普通续写均符合格式的留出题，涉及 "+count(data.test.groups)+" 个署名组。统计参照只按定长正文取特征。分数是给定开头后的续写比较，不用于鉴定古籍。</p>"+
      table(["生成器","排序 AUC","未见该模型 AUC","历史误报"],Object.keys(names).slice(1).map(n=>[names[n],decimals(data.study[n].all.auc,4),decimals(data.transfer[n].all.auc,4),pct(data.study[n].all.fpr,2)]))+
      "<p>AUC 是随机抽两份不同来源作品，模型稿排得更高的比例，同分计一半。第三列把相应生成器排除在训练、选版、校准之外。最后一列是普通统计参照，用同一批历史原稿，三行分母相同。</p>"+
      "<p>署名分组，训练时用五折取得字、二字串和三字串计数。22 个指标送入逻辑回归，再按独立校准组调整。给出方向还须估计达到 80% 或不超过 20%，相应尾部比例不大于 5%。这里的统计参照单独拟合，未使用主研究的微调模型。</p>");
  }
  function init(){
    data=JSON.parse($("archive").textContent);$("archive").remove();
    lib=makeVerse(data);
    numbers();
    text("license",data.license);
    text("fingerprint","续写记录 SHA-256 · "+data.answers);
    for(const key of ["model","scope","mode"])$(key).onchange=refresh;
    $("previous").onclick=()=>{index=(index+subset.length-1)%subset.length;load();};
    $("next").onclick=()=>{index=(index+1)%subset.length;load();};
    $("again").onclick=()=>{index=(index+1+Math.floor(Math.random()*(subset.length-1)))%subset.length;load();};
    $("show").onclick=()=>reveal(null);
    $("run").onclick=display;
    $("input").oninput=()=>{if(inspected){inspected=null;text("report","正文有变动，请重新核对。");}};
    $("example").onclick=()=>use(data.rows.find(r=>r.split==="test"&&allValid(r)).lines);
    const test=data.rows.filter(r=>r.split==="test"&&allValid(r));
    function examples(id,rows){
      let cursor=0;
      const button=$(id);
      button.hidden=!rows.length;
      button.onclick=()=>{
        use(rows[cursor].lines);
        cursor=(cursor+1)%rows.length;
        $("report").focus({preventScroll:true});
        if(window.innerWidth<760)$("report").scrollIntoView({block:"start"});
      };
    }
    examples("false-positive",test.filter(r=>lib.predict(r.lines).direction==="model"));
    examples("verbatim",data.rows.filter(r=>Object.values(r.answers).some(
      z=>z&&z.every((line,j)=>line===r.lines[j+1])
    )));
    $("compare").onclick=()=>menu("blind");
    $("inspect").onclick=()=>menu("single");
    refresh();
  }
  try{init();}catch(err){$("error").hidden=false;text("error","载入失败。"+err.message);throw err;}
})();
