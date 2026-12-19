'use strict';
const $ = id => document.getElementById(id);
const sources = ['Manual', 'GPT-4o · audio only', 'GPT-4o · context', 'Whisper', 'Parakeet', 'Qwen3-ASR'];
const grades = ['0 · Incorrect', '1 · Partial credit', '2 · Correct'];
const explanations = [
  'Compare both GPT-4o versions. With context, “flood” survives and the grader gives partial credit.',
  'Try Qwen3-ASR. The GEPA prompt restores full credit even with the apostrophe.',
  'Try GPT-4o with context. The baseline matches the human grade, but GEPA gives too much credit.',
  'The answer names a time. None of these systems preserved it, and Parakeet returned an empty transcript.'
];
function choices(id, labels, active, change) {
  const buttons = labels.map((label, i) => {
    const button = document.createElement('button');
    button.textContent = label;
    button.setAttribute('aria-pressed', i === active);
    button.onclick = () => {
      buttons.forEach((b, j) => b.setAttribute('aria-pressed', i === j));
      change(i);
    };
    return button;
  });
  $(id).replaceChildren(...buttons);
}

// Align words with unit-cost substitutions, insertions and deletions.
function align(original, heard) {
  const split = s => s.trim() ? s.trim().split(/\s+/) : [];
  const norm = w => w.toLowerCase().replace(/[^a-z0-9]/g, '');
  const a = split(original), b = split(heard);
  const cost = (i,j) => Number(norm(a[i-1]) !== norm(b[j-1]));
  const d = Array.from({length:a.length+1}, (_,i) => [i]);
  d[0] = Array.from({length:b.length+1}, (_,j) => j);
  for (let i=1;i<=a.length;i++) {
    for (let j=1;j<=b.length;j++) {
      d[i][j] = Math.min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+cost(i,j));
    }
  }
  let i=a.length, j=b.length;
  const edits = d[i][j], left = new Set(), right = new Set();
  while (i || j) {
    if (i && j && d[i][j] === d[i-1][j-1]+cost(i,j)) {
      if (cost(i,j)) { left.add(i-1); right.add(j-1); }
      i--; j--;
    } else if (i && d[i][j] === d[i-1][j]+1) left.add(--i);
    else right.add(--j);
  }
  function show(id, words, changed) {
    $(id).replaceChildren();
    if (!words.length) $(id).textContent='(Empty transcript)';
    words.forEach((word,k) => {
      const part = document.createElement(changed.has(k) ? 'mark' : 'span');
      part.textContent = word;
      $(id).append(part,' ');
    });
  }
  show('original',a,left);
  show('transcript',b,right);
  $('edits').textContent = edits+' word edit'+(edits===1?'':'s')+' · '+(100*edits/a.length).toFixed(1)+'% WER';
}
let example=0, source=1;
function showAnswer() {
  const [question, target, texts, predictions]=results.examples[example];
  const grade=predictions[source][Number($('opt').checked)];
  $('counter').textContent='Answer '+(example+1)+' of '+results.examples.length;
  $('question').textContent=question;
  $('heard').textContent=sources[source];
  align(texts[0], texts[source]);
  $('human').textContent='Human  /  '+grades[target];
  $('machine').textContent=($('opt').checked?'GEPA':'Zero-shot')+'  /  '+grades[grade];
  $('machine').className=target===grade?'match':'miss';
  $('lesson').textContent=explanations[example];
}
choices('sources', sources.slice(1),0,i=>{source=i+1;showAnswer()});
$('opt').onchange=showAnswer;
$('next').onclick=()=>{example=(example+1)%results.examples.length;showAnswer()};
showAnswer();

function compare(id, base, run, name, n=341) {
  const delta = run[0]-base[0];
  const row = (label, values) => '<div class="row"><span>'+label+'</span><b>'+values[0].toFixed(4)+'</b><b>'+(100*values[1]).toFixed(1)+'%</b><div class="track"><div style="width:'+100*values[0]+'%"></div></div></div>';
  $(id).innerHTML='<div class="row head"><span>'+n+' answers</span><span>QWK</span><span>Accuracy</span></div>'+
    row('Zero-shot',base)+(name ? row(name,run) : '')+
    '<strong class="delta">'+(name ? (delta>0?'+':'')+delta.toFixed(4)+' QWK vs. zero-shot' : 'Baseline · original grading instructions')+'</strong>';
}
function prompts(id, entries) {
  const parts=[];
  for (const [title, text] of entries) {
    const heading=document.createElement('h4'), pre=document.createElement('pre');
    heading.textContent=title;
    pre.textContent=text;
    pre.tabIndex=0;
    parts.push(heading,pre);
  }
  $(id).replaceChildren(...parts);
}
function showOverall() {
  const row=results.matrix[$('input').selectedIndex], index=$('strategy').selectedIndex;
  compare('overall',row[0],row[index],index?'GEPA':'',row[index][2]);
  const items=[['Original prompt',results.prompts[0]]];
  if(index) items.push(['Optimized on '+sources[index-1],results.prompts[index]]);
  prompts('instructions',items);
}
sources.forEach(name=>$('input').add(new Option(name)));
$('strategy').add(new Option('Zero-shot'));
sources.forEach(name=>$('strategy').add(new Option('GEPA · trained on '+name)));
$('input').selectedIndex=2;
$('strategy').selectedIndex=1;
$('input').onchange=$('strategy').onchange=showOverall;
showOverall();

function showStage(stage) {
  const labels=stage ? ['Native','Detailed','Light ASR','Detailed ASR'] : ['3','5','10','20'];
  const data=results.follow[stage];
  $('hint').textContent=stage ? 'Choose a reflection template. Every run here used ten examples per step.' : 'Choose examples per reflection step. Each run used the native template.';
  $('finding').textContent=stage ? 'The native template led on QWK. Light ASR guidance had the highest accuracy, matching 86.8% of grades.' : 'Batches of 3 and 5 matched the same number of grades. Their QWK scores differ because the pattern of errors matters.';
  function update(i) {
    const run=data[i+1];
    compare('external',data[0],run,stage?labels[i]:'Batch of '+labels[i]);
    prompts('templates',[['Reflection template · guides the optimizer',run[2]],['Resulting instructions · guide the grader',run[3]]]);
  }
  const start=stage?0:1;
  choices('variant',labels,start,update);
  update(start);
}
choices('stage',['Batch size','Reflection prompt'],0,showStage);
showStage(0);

// ROARS Final_Run_Summary, version 0. Counts exclude unavailable outputs.
const speechRuns = [
  ['GPT-4o · context',[3.49,981],[2.89,981]],
  ['GPT-4o · audio only',[4.15,980],[3.30,981]],
  ['Whisper',[4.35,981],[3.99,980]],
  ['Qwen3-ASR FT',[4.91,981],[4.83,981]],
  ['Parakeet FT',[10.06,979],[16.84,981]]
];
function showVoice(i) {
  $('clips').innerHTML='<div class="row head"><span>System</span><span>WER</span><span>Clips</span></div>'+
    speechRuns.map(row=>{
      const [wer,n]=row[i+1];
      return '<div class="row"><span>'+row[0]+'</span><b>'+wer.toFixed(2)+'%</b><span>'+n+'</span></div>';
    }).join('');
}
choices('voice',['Qwen3-TTS','StyleTTS2'],0,showVoice);
showVoice(0);
