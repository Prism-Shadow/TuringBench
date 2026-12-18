"use strict";
// Independently compare every local browser computation with its tabulated Python outcome.
// Run with Node 20 or later. All imports and input files are local.
const fs = require("node:fs");
const path = require("node:path");
const zlib = require("node:zlib");
const assert = require("node:assert/strict");
const FourParts = require("../../src/turingbench/origin/view/chorale.js");
const folder = path.join(__dirname,"music");
const load = name => fs.readFileSync(path.join(folder,name),"utf8");
let html = load("listen.html");
const content = id => html.split('id="'+id+'">')[1].split("</script>")[0];
const meta = JSON.parse(content("meta"));
const raw = zlib.gunzipSync(Buffer.from(content("archive"),"base64")).toString("utf8");
for(const script of ["chorale.js","listen.js"]) {
  const source=fs.readFileSync(path.join(__dirname,"../../src/turingbench/origin/view",script),"utf8");
  assert(html.includes("<script>"+source+"</script>"));
}
html=null;
// Columns in these two exports have only ASCII labels, numbers and missing values.
const measures = load("measurements.csv").trimEnd().split("\n");
const predictions = load("predictions.csv").trimEnd().split("\n");
const positions = new Map();
const headings=measures[0].split(",");
for(let i=1;i<measures.length;i++) positions.set(measures[i].split(",",1)[0],i);
const rows=raw.trimEnd().split("\n").map(row=>JSON.parse(row));
assert.equal(rows.length,meta.size);
assert.equal(positions.size,meta.size);
assert.equal(predictions.length,meta.size+1);
let largest=0,flags=0;
for(const row of rows) {
  const item=FourParts.open(row);
  const d=FourParts.describe(item,meta,rows);
  const i=positions.get(item.key);
  const facts=measures[i].split(",");
  const [key,fold,p,q]=predictions[i].split(",");
  assert.equal(key,item.key);
  assert.equal(+fold,item.fold);
  assert.equal(facts[0],key);
  assert.equal(+facts[3],+fold);
  for (const [j,name] of meta.variables.entries()) {
    assert.deepEqual(d.counts[j],[+facts[headings.indexOf(name+"_n")],+facts[headings.indexOf(name+"_of")]]);
  }
  assert.equal(d.flags.filter(x=>x[3]===7).length,+facts[headings.indexOf("fifth")]);
  assert.equal(d.flags.filter(x=>x[3]===0).length,+facts[headings.indexOf("octave")]);
  flags+=d.flags.length;
  if(item.votes) assert.deepEqual(item.votes,[+facts[headings.indexOf("heard")],+facts[headings.indexOf("recognized")]]);
  largest=Math.max(largest,Math.abs(d.comparisons[0].score-p),Math.abs(d.comparisons[1].score-q));
  positions.delete(key);
}
assert.equal(positions.size,0);
assert(largest<5.01e-11,"Different source estimate");
const example=FourParts.open(rows.find(r=>r[0]==="bach-364"));
const restored=FourParts.describe({voices:example.voices},meta,rows);
assert.deepEqual(restored.folds,[example.fold]);
assert(restored.label.includes("相反"));
assert.throws(()=>FourParts.parse(new Uint8Array(9)));
console.log(JSON.stringify({excerpts:rows.length,flags,measurements:rows.length*8,scores:rows.length*2,largest}));
