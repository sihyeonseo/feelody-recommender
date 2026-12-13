'use strict';
const $=id=>document.getElementById(id), put=(id,s)=>$(id).textContent=s;
const examples=[
 '내일 좋아하는 사람을 만나기로 했다. 옷장을 몇 번이나 열어 봤다. 생각만 해도 설레서 잠이 안 온다.',
 '계속 틀리던 문제를 혼자 힘으로 풀었다. 작은 한 걸음이지만 오늘은 정말 뿌듯하고 기쁘다.',
 '하루 종일 남들 눈치를 보느라 지쳤다. 오늘만큼은 모든 걱정을 내려놓고 내 속도로 쉬고 싶다.',
 '오랜만에 걸었던 바닷가에서 헤어진 친구가 생각났다. 다시 보고 싶고 조금 쓸쓸하다.',
 '창밖으로 내리는 비를 보며 조용히 따뜻한 차를 마셨다. 마음이 한결 편안해졌다.',
 '처음 해 보는 일이라 무섭지만 어제보다 용기가 생겼다. 내일은 꼭 도전하겠다.'
];
const labels={queued:'대기',running:'추론 중',done:'완료',failed:'오류',expired:'대기 만료',timeout:'시간 초과',sending:'전송',cancelled:'취소',error:'연결 오류',missing:'기록 만료',encode:'일기 임베딩',dense:'벡터 검색',lexical:'키워드 검색',rerank:'재순위화'};
const pending=r=>['queued','running','sending'].includes(r.state);
let jobs=[],seq=0,current=null,s=null,busy=false;
const fmt=m=>m==null?'–':m<1000?Math.round(m)+' ms':(m/1000).toFixed(1)+'초';
function tab(single){
 $('single').hidden=!single;$('load').hidden=single;
 $('one').classList.toggle('sel',single);$('many').classList.toggle('sel',!single);
}
$('one').onclick=()=>tab(true);$('many').onclick=()=>tab(false);
function controls(){
 const ready=s?.status==='ready';
 $('submit').disabled=!ready||!$('diary').value.trim()||!!(current&&pending(current));
 $('burst').disabled=!ready||jobs.some(r=>r.batch&&pending(r));
 $('fastbox').hidden=s?.mode!=='hybrid';
 $('quick').disabled=!$('diary').value.trim()||!!(current&&pending(current))||!s;
 $('clear').disabled=!!(current&&pending(current));
 put('count',$('diary').value.length.toLocaleString()+' / 2,000');
}
$('diary').oninput=controls;
document.querySelectorAll('.examples button').forEach((b,i)=>b.onclick=()=>{$('diary').value=examples[i];controls()});
$('clear').onclick=()=>{
 const r=current; current=null;
 if(r?.job)fetch('/jobs/'+r.job,{method:'DELETE'}).catch(()=>{});
 if(r)jobs=jobs.filter(x=>x!==r);
 $('diary').value='';put('feedback','');draw();
};
function elem(t,content,cls=''){const n=document.createElement(t);n.textContent=content;n.className=cls;return n}
function draw(){
 controls();
 $('rows').replaceChildren();$('empty').hidden=jobs.length>0;
 for(const r of jobs){
  const row=elem('div','','row'),stage=r.hint||(r.state==='queued'?r.position+'번째':r.state==='done'?(r.result?.pool||0)+'개 후보':labels[r.stage]||'–');
  row.append(elem('span',(r.batch?'테스트 ':'일기 ')+String(r.n).padStart(2,'0')),
   elem('span',r.code||labels[r.state]||r.state,'tag '+(pending(r)?'':r.state==='done'?'done':'bad')),elem('span',stage),elem('span',fmt(r.wait_ms)),elem('span',fmt(r.run_ms)));
  $('rows').append(row);
 }
 const r=current;
 $('disc').classList.toggle('spin',r?.state==='running');$('cancel').hidden=r?.state!=='queued';$('steps').replaceChildren();
 let title='어떤 노래가 어울릴까요?',artist='일기를 입력하거나 예시를 골라 보세요.',detail='추천 대기 중';
 if(r?.state==='done'){
  const out=r.result;
  title=out.song?.title||'일치하는 단어가 없어요';artist=out.song?.artist||'조금 더 길게 적어 보세요.';
  detail=(r.mode==='bm25'?'빠른 검색 · ':'')+out.pool+'개 후보 · '+(out.source||'BM25')+' · '+fmt(r.run_ms);
  for(const [k,v] of Object.entries(out.stages_ms))$('steps').append(elem('span',labels[k]+' '+fmt(v)));
 }else if(r&&pending(r)){
  title=r.state==='queued'?'앞선 요청을 기다리고 있어요':r.state==='sending'?'요청을 보내고 있어요':'오늘의 한 곡을 찾고 있어요';
  artist=r.state==='queued'?'대기 순서 '+r.position+'번째':labels[r.stage]||'준비 중';
  detail='대기 '+fmt(r.wait_ms)+' · 실행 '+fmt(r.run_ms);
 }else if(r){title=r.code?'잠시 후 다시 시도해 주세요':labels[r.state]||'요청 종료';artist=r.hint||'다시 요청할 수 있어요.';detail=r.code||'요청 종료'}
 put('title',title);put('artist',artist);put('detail',detail);
}
async function send(text,batch=false,fast=false){
 const r={n:++seq,state:'sending',batch};
 if(!batch){current=r;put('feedback','')}
 jobs.unshift(r);draw();
 try{
  const res=await fetch(fast?'/quick':'/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({diary:text})});
  if(res.ok)Object.assign(r,await res.json());
  else{
   const hint=res.headers.get('retry-after');
   r.state='error';r.code='HTTP '+res.status;
   r.hint=hint?hint+'초 후 재시도':res.status===422?'일기 내용을 확인해 주세요.':'요청 확인 필요';
  }
 }catch{r.state='error';r.hint='서버 연결 확인'}
 draw()
}
$('quick').onclick=()=>send($('diary').value.trim(),false,true);
$('submit').onclick=()=>send($('diary').value.trim());
$('burst').onclick=()=>Promise.all(examples.map(t=>send(t,true)));
$('reset').onclick=()=>{jobs=jobs.filter(pending);draw()};
$('cancel').onclick=async()=>{
 const r=current;if(!r?.job)return;
 try{
  const res=await fetch('/jobs/'+r.job,{method:'DELETE'});
  if(res.ok){r.state='cancelled';r.stage='cancelled';draw()}
  else put('feedback','이미 추론이 시작됐거나 대기가 만료됐어요.');
 }catch{put('feedback','서버 연결을 확인해 주세요.')}
};
async function tick(){
 if(busy)return;busy=true;
 try{
  const res=await fetch('/stats');
  if(!res.ok)throw Error();
  s=await res.json();
  const hybrid=s.mode==='hybrid';
  put('state',({ready:hybrid?'Hybrid':'BM25',starting:'모델 준비 중',offline:'초기화 실패',restarting:'복구 중'})[s.status]||'확인 중');
  $('state').className='badge '+(s.status==='ready'?'ok':s.status==='offline'?'err':'');
  $('setup').hidden=s.status==='ready'||!s.last_error;
  put('setup','서버 상태 · '+s.last_error+'  /  실행 창과 모델 파일을 확인해 주세요.');
  put('path',(s.device||'…').toUpperCase()+'   /   '+(hybrid?'E5 상위 30 + BM25 1위 → KURE':'BM25 단독 검색 · 경량 모드')+'   /   '+(s.groups?s.groups.toLocaleString()+'개 가사 그룹':'준비 중'));
  put('perf',s.samples?'기본 검색 최근 '+s.samples+'건 실행 중앙값 '+fmt(s.p50_ms)+' · p95 '+fmt(s.p95_ms):'아직 완료된 요청이 없어요.');
  put('active',s.active+' / 1');put('waiting',s.waiting+' / '+s.max_waiting);put('complete',(s.counts.done||0)+(s.counts.quick_done||0));
  put('rejected',['full','rate_limited','capacity','unavailable','quick_busy','quick_limited'].reduce((v,k)=>v+(s.counts[k]||0),0));
  put('slo','대기 제한 '+s.wait_limit_s+'초 · 추론 제한 '+s.run_limit_s+'초 · 서버당 분당 '+s.rate_per_min+'건 접수 · 워커 재시작 '+(s.counts.restarts||0)+'회');
  put('desc',hybrid?'예시 일기 6건으로 대기와 초과 요청 처리를 확인합니다. 추론에 수 분이 걸릴 수 있어요.':'경량 모드로 예시 일기 6건을 요청합니다. 처리 속도에 따라 대기가 짧을 수 있어요.');
  const all=new Set(jobs);if(current)all.add(current);
  await Promise.all([...all].filter(r=>r.job&&pending(r)).map(async r=>{
    const reply=await fetch('/jobs/'+r.job);
    if(reply.ok){const update=await reply.json();if(pending(r))Object.assign(r,update)}
    else if(reply.status===404&&pending(r))r.state='missing';
  }));
 }catch{s=null;put('state','연결 확인');$('state').className='badge err'}
 finally{busy=false;draw()}
}
tick();setInterval(tick,650);
