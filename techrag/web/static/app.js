const $=id=>document.getElementById(id);
const input=$('question'), form=$('search'), mode=$('mode'), state=$('status'), view=$('view');
const node=(tag,text,cls='')=>{let e=document.createElement(tag);e.className=cls;e.textContent=text;return e};
const key='techrag.history';
const filterKeys=['source','category','company','year','tag'];
const sourceNames={habr:'Хабр', doka:'Дока', javascript:'Учебник JavaScript',python:'Python 3.11',pandas:'pandas'};
let reference=false, scope='all', combined=false;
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
$('clear').onclick=()=>{
 try{localStorage.removeItem(key)}catch{}
 const url=new URL(location.href);
 url.searchParams.delete('q');
 history.replaceState(null,'',url);
 $('history').close()
};
document.querySelectorAll('#examples button').forEach(b=>b.onclick=()=>submit(b.textContent));
input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();form.requestSubmit()}};
let fast, deep, bgeOnCpu=false, docsGpu=false;
const expert=()=>$('expert').checked;
const automatic=()=>!expert()&&$('speed').value==='auto'&&!$('deepDocsLabel').hidden&&docsGpu;
const deepDocs=()=>!$('deepDocsLabel').hidden&&(expert()?$('deepDocs').checked:$('speed').value==='deep');
const current=()=>expert()?mode.value:$('speed').value==='deep'&&deep?deep:fast;
const reranks=name=>['rerank','rerank_ru','bge_rerank'].includes(name);
const duration=ms=>ms<1000?Math.round(ms)+' мс':(ms/1000).toFixed(2)+' с';
const nameOf=name=>[...mode.options].find(o=>o.value===name)?.textContent;
function methodName(data){
 const base=nameOf(data.mode);
 if(!data.deep_docs&&!data.sources.some(hit=>hit.mode==='docs_bge'))return base;
 const learned=[...data.sources,...(data.results||[])].some(hit=>hit.ranker==='catboost');
 const docs='Документация · BGE-M3 и повторная оценка'+(learned?' · CatBoost':'');
 return reference?docs:base+'  ·  '+docs;
}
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
 const bilingual=!$('expandLabel').hidden&&$('expand').checked&&!comparing;
 $('catboostLabel').hidden=!(advanced&&deepDocs()&&bilingual);
 if(automatic()){
  $('methodHint').textContent='Для точных имён используем быстрый поиск. Для вопросов своими словами при необходимости проверим документацию глубже.';
  return;
 }
 if(deepDocs()){
  $('methodHint').textContent=(bilingual?'Qwen уточнит названия и переведёт вопрос. Ищем по обеим формулировкам. ':'Повторно проверяем подходящие разделы документации. ')+
    (docsGpu?'При первом запросе загружаются модели.':'На процессоре это может занять несколько минут.');
  return;
 }
 if(!advanced){
  if(reference){
   $('methodHint').textContent='Введите название функции или вопрос по-русски. Цитаты из документации показаны на английском.';
   return;
  }
  if(combined&&scope==='all'){
   $('methodHint').textContent=$('speed').value==='deep'&&deep
    ?'Ищем в документации и повторно проверяем подходящие статьи.'
    :'Ищем в обеих коллекциях. Для функций и методов сначала показываем документацию.';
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
for(const id of ['expert','speed','ai','view','mode','limit','compare','pool','expand','deepDocs']) $(id).onchange=updateButton;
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
  const reason={identifier:'Совпадение имени',terms:'Совпадение терминов',module:'Совпадение модуля',definition:'Определение в тексте',suggestion:'Имя из подсказки Qwen',semantic:'Близость по смыслу · E5',bge:'Близость по смыслу · BGE-M3'}[s.match];
  const label=s.match==='consensus'?'Совпадение после повторной оценки':reason;
  el.append(node('div',label||'Оценка '+s.score.toFixed(4)+change,'rank'));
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
 $('heading').textContent=data.clarifications?'Какую тему вы имели в виду?':comparison?'Сравнение методов':fragments?'Результаты поиска':data.kind==='qwen'?'Ответ ИИ · Qwen3':data.kind==='empty'?'Нет точного ответа':(data.collection==='docs'||reference)?'Цитаты из документации':'Цитаты из статей';
 $('answerLink').textContent=fragments?'Результаты':'Ответ';
 const timings=fragments?duration(data.elapsed_ms):'поиск '+duration(data.search_ms)+'  ·  ответ '+duration(data.answer_ms);
 const hint={busy:'ИИ ещё занят предыдущим вопросом. Показаны результаты поиска.',answered:'Проверьте ответ по цитатам.',invalid:'Ответ ИИ не прошёл проверку ссылок.',error:'Ошибка генерации.',rejected:'При проверке модель отклонила ответ.',unavailable:'Модель недоступна.'}[data.generation_status];
 const strength={high:'высокая',medium:'средняя',low:'низкая'}[data.confidence];
 const correction=data.corrected_query||data.sources[0]?.corrected_query;
 const translated=expert()&&(data.translated_query||data.sources.find(h=>h.translated_query)?.translated_query);
 const confidence=strength?'Уверенность поиска — '+strength+'. '+data.confidence_reason+'.':'';
 const selected=automatic()?(data.deep_docs?'Глубокий поиск по документации':'Быстрый поиск'):'';
 $('timing').textContent=[selected,correction?'Искали «'+correction+'»':'',translated?'Перевод «'+translated+'»':'',confidence,expert()&&!comparison?methodName(data):'',expert()&&$('times').checked&&!comparison?timings:'',hint].filter(Boolean).join('  ·  ');
 $('timing').hidden=!$('timing').textContent;
 if(comparison){
  for(const column of data.columns){
   const box=node('div','');
   box.append(node('h3',methodName(column)+($('times').checked?' · '+duration(column.elapsed_ms):'')));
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
 $('sourcesLink').textContent=$('sources').querySelector('h2').textContent=comparison?'Две выдачи':fragments?'Фрагменты':data.sources.length?'Источники':'Найденные материалы';
 for(let piece of data.answer.split(/(\[\d+\])/)){
  let n=Number(piece.slice(1,-1));
  if(/^\[\d+\]$/.test(piece)&&data.sources[n-1]&&$('source-'+n)){
   let link=node('a',n);link.href='#source-'+n;link.onclick=()=>{$('source-'+n).querySelector('details').open=true};
   $('answer').append(link)
  }else $('answer').append(piece)
 }
 if(data.clarifications){
  const choices=node('div','','controls topics');
  for(const {label,query} of data.clarifications){
   const button=node('button',label);
   button.type='button';
   button.title=query;
   button.onclick=()=>submit(query);
   choices.append(button);
  }
  $('answer').append(choices);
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
 if(!r.ok)throw Error(params.has('deep_docs')&&r.status===503?'deep_docs':'');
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
 state.textContent=compare?'Сравниваю методы…':deepDocs()||reranks(current())?'Проверяю фрагменты. Первый запрос может занять больше времени…':reference?'Ищу в документации…':combined&&scope==='all'?'Ищу в статьях и документации…':'Ищу в статьях…';
 const request=new AbortController();
 let timedOut=false,preview=false,timer;
 const deadline=(method)=>{
  clearTimeout(timer);
  const slow=(bgeOnCpu&&method==='bge_rerank')||(!docsGpu&&deepDocs()&&!preview);
  if(slow)state.textContent='BGE проверяет фрагменты на процессоре. Это может занять несколько минут…';
  // After the preview allow for generation (120 s) and verification (60 s).
  const withHints=!$('expandLabel').hidden&&$('expand').checked&&!compare;
  const firstResults=slow?300000:(deepDocs()||automatic()||withHints)?90000:60000;
  const timeout=preview?190000:firstResults;
  timer=setTimeout(()=>{timedOut=true;request.abort()},timeout);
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
  if(automatic())query.set('auto_docs','true');
  if(deepDocs())query.set('deep_docs','true');
  if(!$('catboostLabel').hidden&&$('catboost').checked)query.set('catboost','true');
  if(combined)query.set('scope',scope);
  if(!$('expandLabel').hidden)query.set('expand',String($('expand').checked&&!compare));
  filterKeys.forEach(k=>{if($(k).value.trim())query.set(k,$(k).value.trim())});
  const url=new URLSearchParams(query);
  for(const id of expert()?['mode','view','compare','limit','pool']:['speed'])if($(id).value)url.set(id,$(id).value);
  if(!expert()&&$('ai').checked)url.set('ai','1');
  history.replaceState(null,'','/?'+url);highlight();
  if(query.get('expand')==='true')state.textContent=deepDocs()?'Qwen уточняет запрос. Проверяю документацию…':'Ищу материалы. Qwen может уточнить названия функций…';
  const data=await retrieve(query,current(),fragments,request.signal,showPreview);
  if(compare){
   deadline(compare);
   const other=await retrieve(query,compare,true,request.signal,showPreview);
   render({kind:'fragments',columns:[data,other],sources:[],answer:'Оценки разных методов напрямую не сравниваются. Обратите внимание на порядок статей.'});
  }else render(data);
  remember(q);state.hidden=true;
 }catch(error){
  const message=timedOut?'Истекло время ожидания.':request.signal.aborted?'Ожидание прервано.':error.message==='deep_docs'?'Глубокий поиск недоступен.':'Сервер не ответил.';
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
 let speedPreference=params.get('speed')||'auto';
 $('speed').addEventListener('change',()=>{speedPreference=$('speed').value});
 combined=info.scopes.length===2;
 docsGpu=info.docs_bge_gpu;
 if(info.warning){
  $('libraryNote').hidden=false;
  $('libraryNote').textContent=info.warning;
 }
 $('scopes').hidden=!combined;
 for(const [id,manual] of Object.entries(info.manuals||{})){
  sourceNames[id]=[manual.label||id,manual.version].filter(Boolean).join(' ');
  if(manual.base?.startsWith('https://'))sourceRoots.push(manual.base);
 }
 const savedExamples=[...document.querySelectorAll('#examples button')].map(b=>b.textContent);
 const scopes=combined?['all','articles','docs']:['all'];
 const settings={};
 async function load(path){
  const res=await fetch(path,{signal:AbortSignal.timeout(15000)});
  if(!res.ok)throw Error('Settings');
  return res.json()
 }
 await Promise.all(scopes.map(async name=>{
  const useDefault=!info.reference&&name!=='docs'&&(!combined||name==='articles')&&(info.demo||info.articles>=10000);
  const [filters,samples]=await Promise.all([
   load('/filters?scope='+name),useDefault?savedExamples:load('/examples?scope='+name)
  ]);
  settings[name]={filters,samples};
 }));
 if(combined){
  document.title='TechRAG · Статьи и документация';
  document.querySelector('.tagline').textContent='Поиск по статьям и документации Python и библиотек для ML';
  $('counts').textContent='v'+info.version+' · Статей: '+info.articles.toLocaleString('ru')+
    ' · Разделов: '+info.sections.toLocaleString('ru')+' · Справочников: '+Object.keys(info.manuals).length;
 }else if(info.reference){
  document.title='TechRAG · Документация Python и библиотек';
  document.querySelector('.tagline').textContent=info.manuals?.sklearn?'Документация Python и библиотек для машинного обучения':'Документация Python и pandas';
  $('counts').textContent='v'+info.version+'   ·   Разделов: '+info.sections.toLocaleString('ru')+'   ·   Фрагментов: '+info.doc_chunks.toLocaleString('ru');
  document.querySelector('a[href="/quality"]').hidden=true;
 }else if(!info.demo){
  if(info.articles<10000)document.querySelector('.tagline').textContent='Локальный поиск по техническим статьям';
  $('libraryNote').hidden=false;
  $('libraryNote').textContent=info.warning||'Подключены только статьи. Как добавить документацию — см. docs/setup.md.';
 }
 if(info.library==='ml')document.querySelector('.tagline').textContent+=' · Выборка документации';
 if(info.bge_rerank)mode.querySelector('[value="bge_rerank"]').textContent+=' · '+(info.bge_gpu?'GPU':'CPU, медленно');
 function changeScope(next,initial=false){
  scope=next;
  reference=info.reference||scope==='docs';
  $('deepDocsLabel').hidden=!info.docs_bge||scope==='articles';
  $('expandLabel').hidden=!info.generation||!(reference||(combined&&scope==='all'));
  for(const button of $('scopes').children)button.setAttribute('aria-pressed',String(button.dataset.scope===scope));
  const {filters,samples}=settings[scope];
  for(const [key,values] of Object.entries(filters)){
   const select=$(key);
   select.options.length=1;
   for(const [value,count] of Object.entries(values)){
    const label=key==='source'?sourceNames[value]||value:value;
    select.add(new Option(label+' ('+count+')',value));
   }
   select.hidden=!Object.keys(values).length;
  }
  $('source').options[0].textContent='Все источники ('+Object.keys(filters.source).length+')';
  $('category').options[0].textContent=reference?'Все разделы':'Все категории';
  $('tag').hidden=info.demo||!Object.keys(filters.category).length;
  $('tag').placeholder=reference?'Имя, например read_csv':'Точный тег, например python';
  $('filters').open=reference&&Boolean(info.manuals?.sklearn);
  input.placeholder=reference?'Введите функцию или вопрос по документации…':scope==='all'&&combined?'Например, как удалить дубликаты в pandas?':'Задайте вопрос о технологиях…';
  document.querySelectorAll('#examples button').forEach(b=>b.remove());
  for(const q of samples){
   const b=node('button',q,'example');b.onclick=()=>submit(q);$('examples').append(b);
  }
  $('examples').hidden=!samples.length;
  for(const k of filterKeys)$(k).value=initial&&params.has(k)?params.get(k):'';
  filterSummary();
  for(const option of mode.options){
   const name=option.value;
   if(reference&&combined)option.disabled=name!=='bm25';
   else if(name==='dual'||name==='bge_rerank')option.disabled=!info[name];
   else option.disabled=(name.endsWith('_ru')&&!info.russian)||(name.startsWith('rerank')&&!info.reranker)||(!name.startsWith('bm25')&&!info.vectors);
  }
  const available=[...mode.options].filter(o=>!o.disabled);
  const find=names=>names.find(n=>available.some(o=>o.value===n));
  fast=reference?'bm25':find(['dual','unique_ru','hybrid','bm25_ru','bm25']);
  bgeOnCpu=info.bge_rerank&&!info.bge_gpu;
  const articleDeep=find(bgeOnCpu?['rerank_ru','rerank']:['bge_rerank','rerank_ru','rerank']);
  deep=$('deepDocsLabel').hidden?articleDeep:reference?fast:articleDeep||fast;
  const autoAvailable=docsGpu&&!$('deepDocsLabel').hidden;
  const autoOption=$('speed').querySelector('[value="auto"]');
  autoOption.hidden=autoOption.disabled=!autoAvailable;
  $('speed').value=autoAvailable&&speedPreference==='auto'?'auto':deep&&speedPreference==='deep'?'deep':'fast';
  $('speed').hidden=!deep;
  $('compare').options.length=1;
  for(const item of available)$('compare').add(new Option(item.textContent,item.value));
  $('compare').parentElement.hidden=available.length<2;
  mode.value=initial&&find([params.get('mode')])||fast;
  if(!initial){
   $('pool').value='';
   updateButton();
   if(input.value.trim()&&document.body.classList.contains('active'))submit(input.value);
   else{
    document.body.classList.remove('active');
    $('answerLink').hidden=$('sourcesLink').hidden=$('output').hidden=state.hidden=true;
    history.replaceState(null,'','/?scope='+scope);
   }
  }
 }
 for(const button of $('scopes').children)button.onclick=()=>{
  if(button.dataset.scope!==scope)changeScope(button.dataset.scope)
 };
 changeScope(scopes.includes(params.get('scope'))?params.get('scope'):'all',true);
 $('deepDocs').checked=params.get('deep_docs')==='true';
 $('catboost').checked=params.get('catboost')==='true';
 $('aiLabel').hidden=!info.generation;
 $('expand').checked=info.generation&&params.get('expand')!=='false';
 $('ai').checked=info.generation&&params.get('ai')==='1';
 $('expert').checked=params.has('mode')||params.has('view');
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
