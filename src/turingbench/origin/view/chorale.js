"use strict";
// A closed, local reader for quantized, single-note SATB tracks. File metadata never becomes markup.
const FourParts = (() => {
  const SIZE = 96;
  const requireValue = (ok, why) => { if (!ok) throw new Error(why); };
  function parse(bytes) {
    requireValue(bytes.length <= 2000000, "文件大于 2 MB。");
    let i = 0, limit = bytes.length;
    function next() {
      requireValue(i < limit, "文件在音轨或事件中间结束。");
      return bytes[i++];
    }
    function uint(n) {
      let value = 0;
      while (n--) value = value * 256 + next();
      return value;
    }
    function variable() {
      let value = 0;
      for (let k = 0; k < 4; k++) {
        const b = next();
        value = (value * 128) + (b & 127);
        if (b < 128) return value;
      }
      throw new Error("时间字段过长。");
    }
    requireValue(uint(4)===0x4d546864 && uint(4)===6 && uint(2)===1, "请使用标准 MIDI 类型 1，每个声部单独一轨。");
    const tracks = uint(2), resolution = uint(2);
    requireValue(tracks >= 4 && tracks <= 20 && resolution > 0 && resolution < 32768,"音轨数或时间单位超出支持范围。");
    const parts = [];
    let meter = false;
    for (let tr = 0; tr < tracks; tr++) {
      requireValue(uint(4)===0x4d54726b,"音轨块不完整。");
      const length = uint(4);
      limit = i + length;
      requireValue(limit <= bytes.length,"音轨长度越界。");
      let clock = 0, running = 0, sounding = 0;
      const part = [];
      while (true) {
        clock += variable();
        const op = next();
        if (op===255) {
          const kind=next(), count=variable();
          requireValue(i+count<=limit,"事件长度越界。");
          running=0;
          if (kind===0x58) {
            requireValue(count>=2 && bytes[i]===4 && bytes[i+1]===2, "这里只比较全程四四拍的曲子。");
            meter=true;
          }
          i+=count;
          if (kind===47) {
            requireValue(count===0 && i===limit && !sounding, "结尾有未释放的音符或不完整事件。");
            break;
          }
          continue;
        }
        requireValue(op<240,"不支持专用系统消息。");
        if (op>=128) running=op;
        requireValue(running,"通道信息缺失。");
        const pitch=op>=128 ? next() : op, kind=running>>4;
        const value=kind===12 || kind===13 ? 0 : next();
        requireValue(pitch<128 && value<128,"音符数据超出范围。");
        if (kind!==8 && kind!==9) {
          requireValue(kind!==14 || (value===64 && pitch===0),"请先去掉弯音。");
          requireValue(kind!==11 || pitch!==64 || value<64,"请先去掉延音踏板。");
          continue;
        }
        requireValue(running%16!==9 && pitch!==0,"不支持打击乐轨和 MIDI 音高零。");
        const slot=4*clock/resolution;
        requireValue(Number.isInteger(slot) && slot<=8192,"请按十六分音符量化，长度上限为 512 小节。");
        requireValue(!(part.length===slot && sounding),"存在零时长音符。");
        while (part.length<slot) part.push(sounding);
        if (kind===9 && value) {
          requireValue(!sounding,"同轨同时出现多个音，请拆分为四个单声部。");
          sounding=pitch;
        } else {
          requireValue(sounding===pitch,"松键事件与按键不匹配。");
          sounding=0;
        }
      }
      if (part.length) parts.push(part);
      limit=bytes.length;
    }
    requireValue(i===limit && parts.length===4 && meter,"需要四四拍拍号，按女高、女低、男高、男低顺序放置四个发声轨。");
    const max=Math.max(...parts.map(p=>p.length));
    const positions=[];
    for(let s=0;s<=max-SIZE;s+=4) positions.push(s);
    positions.sort((a,b)=>Math.abs(2*a+SIZE-max)-Math.abs(2*b+SIZE-max) || a-b);
    for(const start of positions) {
      const voices=parts.map(p=>p.slice(start,start+SIZE));
      if (voices.every(p=>p.length===SIZE && p.every(n=>n>0))) return {voices,start};
    }
    throw new Error("没有连续 24 拍的四声部齐全片段，未做推断。");
  }

  function observe(v) {
    requireValue(v.length===4 && v.every(a=>a.length===SIZE && a.every(n=>n>0 && n<128)), "音高网格不完整。");
    const flags=[], high=v[0];
    const range=Math.max(...high)-Math.min(...high);
    let changes=0, joint=0, cross=0, spread=0, leaps=0, upper=0, outer=0, contrary=0, tutti=0;
    for(let t=0;t<SIZE;t++) {
      const [s,a,m,b]=v.map(track=>track[t]);
      if (s<a || a<m || m<b) cross++;
      if (Math.max(Math.abs(s-a),Math.abs(a-m))>12) spread++;
      if (!t) continue;
      const moved=[];
      for(let i=0;i<4;i++) {
        const diff=v[i][t]-v[i][t-1];
        if (!diff) continue;
        moved.push(i);
        if (i<3) {
          upper++;
          if(Math.abs(diff)>=7) leaps++;
        }
      }
      if(!moved.length) continue;
      changes++;
      if (moved.length===4) tutti++;
      if (moved[0]===0 && moved.at(-1)===3) {
        outer++;
        if((s-v[0][t-1])*(b-v[3][t-1])<0) contrary++;
      }
      for(const i of moved) for(const j of moved) if(i<j) {
        joint++;
        const before=v[i][t-1]-v[j][t-1], after=v[i][t]-v[j][t];
        const interval=Math.abs(after)%12;
        if(before===after && (interval===0 || interval===7)) flags.push([t,i,j,interval]);
      }
    }
    const counts=[[flags.length,joint],[cross,SIZE],[spread,SIZE],[leaps,upper],[contrary,outer],[changes,SIZE-1],[range,1],[tutti,changes]];
    return {flags,counts,x:counts.map(([n,d])=>d?n/d:0)};
  }

  function predict(refs,folds,x) {
    requireValue(folds.length<=1,"旋律跨多个分折。");
    const selected=folds.length ? [refs[folds[0]]] : refs;
    let intercept=0;
    const terms=x.map(()=>0);
    for(const {beta,mean,sd} of selected) {
      intercept+=beta[0]/selected.length;
      terms.forEach((_,i)=>terms[i]+=beta[i+1]*(x[i]-mean[i])/sd[i]/selected.length);
    }
    const sum=terms.reduce((a,b)=>a+b,intercept);
    return {score:1/(1+Math.exp(-sum)),intercept,terms};
  }

  function phrases(voice,check) {
    let pattern="";
    for(let j=1;j<SIZE;j++) {
      if (voice[j]===voice[j-1]) continue;
      pattern+=String.fromCharCode(128+voice[j]-voice[j-1]);
      if (pattern.length>=12 && check(pattern.slice(-12))) return true;
    }
    return pattern.length<12 && check(pattern);
  }

  function open(row) {
    const flat=Uint8Array.from(atob(row[5]),c=>c.charCodeAt(0));
    const voices=[0,1,2,3].map(i=>flat.subarray(i*SIZE,(i+1)*SIZE));
    return {key:row[0],fold:row[1],start:row[2],section:row[3],votes:row[4],voices};
  }

  function overlaps(voice,rows) {
    const patterns=new Set(), matches=new Set();
    phrases(voice,p=>{patterns.add(p);return false;});
    for(const row of rows) {
      if(matches.has(row[1]))continue;
      const upper=Uint8Array.from(atob(row[5].slice(0,128)),c=>c.charCodeAt(0));
      if(phrases(upper,p=>patterns.has(p))) matches.add(row[1]);
    }
    return [...matches].sort((a,b)=>a-b);
  }

  function describe({voices,fold},archive,rows) {
    const info=observe(voices);
    info.folds=fold===undefined ? overlaps(voices[0],rows) : [fold];
    info.comparisons=[];
    if(fold===undefined && !info.counts[0][1]) {
      info.label="没有可供比较的双声部同时换音，保留意见";
      return info;
    }
    if(info.folds.length>1) {
      info.label="旋律同时匹配多个分折，没有独立比较，保留意见";
      return info;
    }
    info.comparisons=archive.trained.map(tag=>predict(archive.models[tag],info.folds,info.x));
    const p=info.comparisons.map(s=>s.score);
    info.label=Math.min(...p)>=.8 ? "两个比较均偏向生成侧" :
      Math.max(...p)<=.2 ? "两个比较均偏向历史侧" :
      Math.min(...p)<=.2 && Math.max(...p)>=.8 ? "两个比较方向相反，保留意见" : "证据不足，保留意见";
    return info;
  }
  return {parse,observe,predict,open,overlaps,describe};
})();
if(typeof module!=="undefined" && module.exports) module.exports=FourParts;
