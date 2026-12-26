const $=id=>document.getElementById(id);
const input=$('question'), form=$('search'), mode=$('mode'), state=$('status'), view=$('view');
const node=(tag,text,cls='')=>{let e=document.createElement(tag);e.className=cls;e.textContent=text;return e};
const key='techrag.history';
const filterKeys=['source','category','company','year','tag'];
const sourceNames={habr:'Хабр', doka:'Дока', javascript:'Учебник JavaScript',python:'Python 3.11',pandas:'pandas'};
let reference=false;
const sourceRoots=['https://habr.com/','https://doka.guide/','https://learn.javascript.ru/','https://docs.python.org/','https://pandas.pydata.org/'];
function filterSummary(){
 const labels=filterKeys.filter(k=>$(k).value.trim()).map(k=>k==='source'?sourceNames[$(k).value]:$(k).value.trim());
 $('filterLabel').textContent=labels.length?'Фильтры · '+labels.join(' / '):'Фильтры';
}
$('resetFilters').onclick=()=>{filterKeys.forEach(k=>$(k).value='');filterSummary()};
$('filters').oninput=filterSummary;
function historyItems(){
 try{
  const items=JSON.parse(localStorage.getItem(key)||'[]');
  return Array.isArray(items)?items.filter(q=>typeof q==='string').slice(0,12):[];
 }catch{return []}
}
function remember(q){try{localStorage.setItem(key,JSON.stringify([q,...historyItems().filter(x=>x!==q)].slice(0,12)))}catch{}}
function submit(q){if(!$('send').disabled){input.value=q;form.requestSubmit()}}
$('searchLink').onclick=event=>{
 event.preventDefault();
 history.replaceState(null,'','#search-area');
 highlight();
 $('search-area').scrollIntoView({block:'nearest'});
 input.focus({preventScroll:true});
};
$('openHistory').onclick=()=>$('historyBtn').click();
$('historyBtn').onclick=()=>{
 const items=historyItems();$('recent').replaceChildren();$('clear').hidden=!items.length;
 if(!items.length)$('recent').textContent='Здесь появятся вопросы с этого устройства.';
 for(const item of items){const b=node('button',item);b.onclick=()=>{$('history').close();submit(item)};$('recent').append(b)}
 $('history').showModal()
};
$('close').onclick=()=>$('history').close();
$('clear').onclick=()=>{try{localStorage.removeItem(key)}catch{}$('history').close()};
document.querySelectorAll('#examples button').forEach(b=>b.onclick=()=>submit(b.textContent));
input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}};
let fast, deep, bgeOnCpu=false;
const expert=()=>$('expert').checked;
const current=()=>expert()?mode.value:$('speed').value==='deep'&&deep?deep:fast;
const reranks=name=>['rerank','rerank_ru','bge_rerank'].includes(name);
const duration=ms=>ms<1000?Math.round(ms)+' мс':(ms/1000).toFixed(2)+' с';
const nameOf=name=>[...mode.options].find(o=>o.value===name)?.textContent;
function updateButton(){
 const advanced=expert();
 $('advanced').hidden=!advanced;
 $('simple').hidden=advanced;
 const compare=$('compare');
 for(const item of compare.options) item.disabled=item.value===mode.value;
 if(compare.value===mode.value)compare.value='';
 const comparing=advanced&&Boolean(compare.value);
 view.disabled=comparing;
 $('poolLabel').hidden=!reranks(mode.value)&&!reranks(compare.value);
 for(const item of $('pool').options)item.disabled=!!item.value&&Number(item.value)<Number($('limit').value);
 if($('pool').selectedOptions[0].disabled)$('pool').value='';
 const ai=advanced?view.value==='answer':$('ai').checked;
 $('send').textContent=comparing?'Сравнить ↵':ai?'Спросить ↵':'Найти ↵';
 if(!advanced){
  if(reference){
   $('methodHint').textContent='Введите название функции или вопрос по-русски. Цитаты из документации показаны на английском.';
   return;
  }
  $('methodHint').textContent=current()===deep
    ?'Повторно проверим найденные статьи. Это займёт больше времени.'
    :fast?.startsWith('bm25')?'Ищем по словам. Введите название технологии или вопрос с ключевыми словами.'
    :'Ищем по смыслу. Задайте вопрос своими словами.';
  return;
 }
 if(comparing){
  $('methodHint').textContent='Сравнение показывает фрагменты без генерации. Оценки разных методов имеют разные шкалы.';
  return;
 }
 if(bgeOnCpu&&mode.value==='bge_rerank'){
  $('methodHint').textContent='BGE работает на процессоре. Проверка может занять несколько минут. Для ускорения уменьшите число кандидатов.';
  return;
 }
 if(reference&&mode.value!=='dense'){
  $('methodHint').textContent='Ищем по имени функции и русским терминам. Для остальных запросов используем выбранный метод.';
  return;
 }
 $('methodHint').textContent={
  dual:'E5 выбирает лучший фрагмент каждой статьи, а BGE-M3 оценивает заголовок и начало текста.',
  bge_rerank:'Модель проверяет начало статьи и лучший фрагмент. По умолчанию отбираются 32 статьи.',
  unique_ru:'Гибридный поиск по смыслу и основам слов. В результатах по одному фрагменту каждой статьи.',
  hybrid_ru:'E5 ищет по смыслу, BM25 учитывает русские окончания. Результаты объединяются по рангам.',
  rerank_ru:'MiniLM сравнит вопрос с кандидатами (по умолчанию 20). В выдаче останется по одному фрагменту на статью.',
  bm25_ru:'Поиск по основам русских слов. Например, «генератор» и «генераторами» найдут одну статью.',
  bm25:'Поиск по точным словам в заголовке и тексте.',
  dense:'Модель E5 ищет близкие по смыслу фрагменты.',
  hybrid:'Исходный вариант объединяет E5 и поиск по точным словам.',
  rerank:'MiniLM пересортирует фрагменты исходного гибридного поиска.'
 }[mode.value];
}
for(const id of ['expert','speed','ai','view','mode','limit','compare','pool']) $(id).onchange=updateButton;
function card(s,i,fragment,linked=false){
 const el=node('article','');
 if(linked)el.id='source-'+(i+1);
 el.tabIndex=-1;
 const date=s.date?s.date.split('-').reverse().join('.'):'';
 const row=node('div','','row');
 row.append(node('span',i+1,'num'),node('span',[sourceNames[s.source]||s.source,date,expert()?'Фрагмент '+s.part:''].filter(Boolean).join(' · '),'meta'));
 const link=node('a',s.title+' ↗');
 if(sourceRoots.some(origin=>s.url.startsWith(origin)))link.href=s.url;
 link.target='_blank';link.rel='noopener noreferrer';
 el.append(row,link);
 const byline=[s.category!==s.source?s.category:null,s.company,s.author].filter(Boolean).join(' · ');
 if(byline)el.append(node('div',byline,'byline'));
 for(const quote of new Set(s.evidence||[]))el.append(node('blockquote',quote));
 if(expert()&&$('scores').checked){
  const change=s.hybrid_rank?' · Позиция '+s.hybrid_rank+' → '+(s.rank||i+1):'';
  const reason={identifier:'Совпадение имени',terms:'Совпадение терминов',module:'Совпадение модуля'}[s.match];
  el.append(node('div',reason||'Оценка '+s.score.toFixed(4)+change,'rank'));
 }
 if(fragment)el.append(node('p',s.excerpt,'preview'));
 const prompt=fragment?'Показать полностью':'Показать фрагмент';
 const details=node('details','');
 details.append(node('summary',prompt),node('p',s.body||s.context||s.quote||s.excerpt));
 details.ontoggle=()=>details.firstChild.textContent=details.open?'Скрыть фрагмент':prompt;
 el.append(details);
 return el;
}
function render(data){
 const refs=$('refs'), more=$('more');
 refs.replaceChildren();more.replaceChildren();$('answer').replaceChildren();
 const fragments=data.kind==='fragments', comparison=!!data.columns;
 refs.classList.toggle('compare',comparison);
 $('heading').textContent=comparison?'Сравнение методов':fragments?'Результаты поиска':data.kind==='qwen'?'Ответ ИИ · Qwen3':data.kind==='empty'?'Нет точного ответа':reference?'Цитаты из документации':'Цитаты из статей';
 $('answerLink').textContent=fragments?'Результаты':'Ответ';
 const timings=fragments?duration(data.elapsed_ms):'поиск '+duration(data.search_ms)+'  ·  ответ '+duration(data.answer_ms);
 const hint={busy:'ИИ ещё занят предыдущим вопросом. Показаны результаты поиска.',answered:'Проверьте ответ по цитатам.',invalid:'Ответ ИИ не прошёл проверку ссылок.',error:'Ошибка генерации.',rejected:'При проверке модель отклонила ответ.',unavailable:'Модель недоступна.'}[data.generation_status];
 $('timing').textContent=[expert()&&!comparison?nameOf(data.mode):'',expert()&&$('times').checked&&!comparison?timings:'',hint].filter(Boolean).join('  ·  ');
 $('timing').hidden=!$('timing').textContent;
 if(comparison){
  for(const column of data.columns){
   const box=node('div','');
   box.append(node('h3',nameOf(column.mode)+($('times').checked?' · '+duration(column.elapsed_ms):'')));
   if(!column.sources.length)box.append(node('p','Совпадений нет.'));
   column.sources.forEach((s,i)=>box.append(card(s,i,true)));
   refs.append(box);
  }
 }else{
  const cited=new Set([...data.answer.matchAll(/\[(\d+)\]/g)].map(m=>Number(m[1])));
  const shown=new Set();
  data.sources.forEach((s,i)=>{
   if(data.kind==='qwen'&&!cited.has(i+1))return;
   shown.add(s.url);
   refs.append(card(s,i,fragments,true));
  });
  const target=refs.childElementCount?more:refs;
  for(const hit of data.results||[]){
   if(shown.has(hit.url))continue;
   shown.add(hit.url);
   target.append(card(hit,target.childElementCount,true));
  }
 }
 $('related').hidden=!more.childElementCount;
 $('sources').hidden=!refs.childElementCount;
 $('sourcesLink').textContent=$('sources').querySelector('h2').textContent=comparison?'Две выдачи':fragments?'Фрагменты':data.sources.length?'Источники':'Найденные статьи';
 for(let piece of data.answer.split(/(\[\d+\])/)){
  let n=Number(piece.slice(1,-1));
  if(/^\[\d+\]$/.test(piece)&&data.sources[n-1]&&$('source-'+n)){
   let link=node('a',n);link.href='#source-'+n;link.onclick=()=>{$('source-'+n).querySelector('details').open=true};
   $('answer').append(link)
  }else $('answer').append(piece)
 }
 $('output').hidden=false;
 $('answerLink').hidden=false;
 $('sourcesLink').hidden=$('sources').hidden
}
async function readAnswer(response, showPreview){
 const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
 let buffer='';
 try{
  while(true){
   const {value,done}=await reader.read();
   if(done)throw Error('Missing final answer');
   buffer+=value;
   let end;
   while((end=buffer.indexOf('\n'))!==-1){
    const event=JSON.parse(buffer.slice(0,end));
    buffer=buffer.slice(end+1);
    if(event.final)return event.final;
    if(event.preview)showPreview(event.preview);
   }
  }
 }finally{reader.releaseLock()}
}
async function retrieve(query,name,fragments,signal,showPreview){
 const params=new URLSearchParams(query);
 params.set('mode',name);
 const count=expert()?$('limit').value:5;
 if(expert()&&reranks(name)&&$('pool').value)params.set('candidates',$('pool').value);
 if(fragments){
  params.set('full','true');
  params.set('k',count);
 }else{
  params.set('result_count',count);
  params.set('generate_answer',expert()?view.value==='answer':$('ai').checked);
 }
 if(params.get('generate_answer')==='true')params.set('stream','true');
 const start=performance.now();
 const r=await fetch((fragments?'/search?':'/ask?')+params,{signal});
 if(!r.ok)throw Error();
 if(r.headers.get('content-type')?.includes('application/x-ndjson'))return readAnswer(r,showPreview);
 const data=await r.json();
 if(!fragments)return data;
 return {kind:'fragments',mode:name,sources:data,elapsed_ms:performance.now()-start,
  answer:data.length?'Оценки сопоставимы только внутри одной выдачи.':'Совпадений нет. Попробуйте снять фильтры или изменить вопрос.'};
}
form.onsubmit=async e=>{
 e.preventDefault();
 const q=input.value.trim();
 if(!q||$('send').disabled)return;
 const compare=expert()&&$('compare').value;
 const fragments=Boolean(compare)||(expert()&&view.value==='fragments');
 const controls=[...form.querySelectorAll('input,select,button'),$('openHistory'),$('historyBtn')].filter(el=>!el.disabled&&el.id!=='cancel');
 controls.forEach(el=>el.disabled=true);
 input.readOnly=true;
 document.body.classList.add('active');$('output').hidden=true;
 $('answerLink').hidden=$('sourcesLink').hidden=true;
 window.scrollTo(0,0);
 state.hidden=false;state.className='busy';
 state.textContent=compare?'Сравниваю методы…':reranks(current())?'Проверяю фрагменты. Первый запрос может занять больше времени…':reference?'Ищу в документации…':'Ищу в статьях…';
 const request=new AbortController();
 let timedOut=false,preview=false,timer;
 const deadline=(method)=>{
  clearTimeout(timer);
  const slow=bgeOnCpu&&method==='bge_rerank';
  if(slow)state.textContent='BGE проверяет фрагменты на процессоре. Это может занять несколько минут…';
  timer=setTimeout(()=>{timedOut=true;request.abort()},slow?300000:60000);
 };
 const showPreview=data=>{
  preview=true;
  render(data);
  state.textContent='Материалы найдены. Qwen готовит и проверяет ответ…';
  deadline();
 };
 $('cancel').hidden=false;
 $('cancel').onclick=()=>request.abort();
 deadline(current());
 try{
  const query=new URLSearchParams({q});
  filterKeys.forEach(k=>{if($(k).value.trim())query.set(k,$(k).value.trim())});
  const url=new URLSearchParams(query);
  for(const id of expert()?['mode','view','compare','limit','pool']:['speed'])if($(id).value)url.set(id,$(id).value);
  if(!expert()&&$('ai').checked)url.set('ai','1');
  history.replaceState(null,'','/?'+url);highlight();
  const data=await retrieve(query,current(),fragments,request.signal,showPreview);
  if(compare){
   deadline(compare);
   const other=await retrieve(query,compare,true,request.signal,showPreview);
   render({kind:'fragments',columns:[data,other],sources:[],answer:'Оценки разных методов напрямую не сравниваются. Обратите внимание на порядок статей.'});
  }else render(data);
  remember(q);state.hidden=true;
 }catch{
  const message=timedOut?'Истекло время ожидания.':request.signal.aborted?'Ожидание прервано.':'Сервер не ответил.';
  state.textContent=message+(preview?' Найденные материалы остались ниже.':' Попробуйте быстрый поиск без ИИ или проверьте запуск сервера.');
 }finally{
  clearTimeout(timer);
  $('cancel').hidden=true;
  $('cancel').onclick=null;
  state.className='';input.readOnly=false;controls.forEach(el=>el.disabled=false);updateButton()}
};
const navLinks = document.querySelectorAll('nav a[href^="#"]');
function highlight(){
 const hash=location.hash.startsWith('#source-')?'#sources':location.hash;
 navLinks.forEach(link=>link.classList.toggle('current',link.hash===(hash||'#search-area')));
}
window.addEventListener('hashchange',highlight);
highlight();
async function init(){
 const info=await (await fetch('/health',{signal:AbortSignal.timeout(15000)})).json();
 $('counts').textContent='v'+info.version+'   ·   Статей: '+info.articles.toLocaleString('ru')+'   ·   Фрагментов: '+info.chunks.toLocaleString('ru');
 $('engine').textContent=info.generation?'Qwen3 4B · Локально':'Локальный поиск · Цитаты';
 if(info.demo){
  document.querySelector('.tagline').textContent='Демо на коротких пересказах со ссылками на оригиналы';
  $('counts').textContent='v'+info.version+'   ·   Карточек: '+info.articles;
 }
 const params=new URLSearchParams(location.search);
 reference=info.reference;
 for(const [id,manual] of Object.entries(info.manuals||{})){
  sourceNames[id]=[manual.label||id,manual.version].filter(Boolean).join(' ');
  if(manual.base?.startsWith('https://'))sourceRoots.push(manual.base);
 }
 const opts=await (await fetch('/filters',{signal:AbortSignal.timeout(15000)})).json();
 for(const [key,values] of Object.entries(opts)){
  for(const [value,count] of Object.entries(values)){
   const label=key==='source'?sourceNames[value]||value:value;
   $(key).add(new Option(label+' ('+count+')',value));
  }
  if(!Object.keys(values).length)$(key).hidden=true;
 }
 if(info.demo||!Object.keys(opts.category).length)$('tag').hidden=true;
 if(reference){
  document.title='TechRAG · Python и pandas';
  document.querySelector('.tagline').textContent='Документация '+sourceNames.python+' и '+sourceNames.pandas;
  $('counts').textContent='v'+info.version+'   ·   Разделов: '+info.articles.toLocaleString('ru')+'   ·   Фрагментов: '+info.chunks.toLocaleString('ru');
  input.placeholder='Например, как заполнить пропуски в pandas?';
  $('category').options[0].textContent='Все разделы';
  $('tag').placeholder='Имя, например read_csv';
  if(info.manuals?.sklearn){
   document.title='TechRAG · Python и машинное обучение';
   document.querySelector('.tagline').textContent='Документация Python и библиотек для машинного обучения';
   if(!info.manuals.torch?.listed)document.querySelector('.tagline').textContent+=' · Выборка';
   $('source').options[0].textContent='Все источники ('+Object.keys(opts.source).length+')';
   $('filters').open=true;
   input.placeholder='Например, как разделить данные на обучение и тест?';
   $('tag').placeholder='Имя, например StandardScaler';
  }
  document.querySelector('a[href="/quality"]').hidden=true;
 }
 if(reference||(!info.demo&&info.articles<10000)){
  if(!reference)document.querySelector('.tagline').textContent='Локальный поиск по техническим статьям';
  const examples=await (await fetch('/examples',{signal:AbortSignal.timeout(15000)})).json();
  document.querySelectorAll('.example').forEach(b=>b.remove());
  for(const q of examples){
   const b=node('button',q,'example');b.onclick=()=>submit(q);$('examples').append(b);
  }
  $('examples').hidden=!examples.length;
 }
 filterKeys.forEach(k=>{if(params.has(k))$(k).value=params.get(k)});
 filterSummary();
 for(const option of mode.options){
  const name=option.value;
  if(name==='dual'||name==='bge_rerank'){
   option.disabled=!info[name];
   if(name==='bge_rerank'&&info[name])option.textContent+=' · '+(info.bge_gpu?'GPU':'CPU, медленно');
   continue;
  }
  option.disabled=(name.endsWith('_ru')&&!info.russian)||(name.startsWith('rerank')&&!info.reranker)||(!name.startsWith('bm25')&&!info.vectors);
 }
 const available=[...mode.options].filter(o=>!o.disabled);
 const find=names=>names.find(n=>available.some(o=>o.value===n));
 fast=reference?'bm25':find(['dual','unique_ru','hybrid','bm25_ru','bm25']);
 bgeOnCpu=info.bge_rerank&&!info.bge_gpu;
 deep=find(bgeOnCpu?['rerank_ru','rerank']:['bge_rerank','rerank_ru','rerank']);
 $('speed').hidden=!deep;
 if(deep&&params.get('speed')==='deep')$('speed').value='deep';
 $('aiLabel').hidden=!info.generation;
 $('ai').checked=info.generation&&params.get('ai')==='1';
 $('expert').checked=params.has('mode')||params.has('view');
 for(const item of available)$('compare').add(new Option(item.textContent,item.value));
 mode.value=find([params.get('mode')])||fast;
 if(!info.generation)view.value='quotes';
 for(const id of ['view','limit','pool','compare']){
  if([...$(id).options].some(o=>o.value===params.get(id)&&!o.hidden))$(id).value=params.get(id);
 }
 if(!info.generation){
  view.querySelector('[value="answer"]').hidden=true;
  if(view.value==='answer')view.value='quotes';
 }
 $('send').disabled=false;
 updateButton();
 if(params.get('q'))submit(params.get('q').slice(0,300))
}
init().catch(()=>{$('engine').textContent='Сервер недоступен. Обновите страницу.'});
