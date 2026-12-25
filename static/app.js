import {readPhotoZip} from './photo-zip.js';
import {installGuide} from './photo-guide.js';
import {rigDesk} from './rig-ui.js';
import {eyeDesk} from './eye-ui.js';
import {assign,assignPortrait,dirs,faceDirs,drawSet,drawPortrait} from './combined.js';
import {installReview} from './inspector.js';
import {R} from './review-text.js';
import {icons} from './icons.js';
import {createViewport} from './viewport/index.js';

const {t,bind,current,setLanguage,renderShell}=window.GNM_LANG;
const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
const key=$('meta[name=studio]').content;
const icon=n=>'<svg viewBox="0 0 24 24" aria-hidden="true">'+(icons[n]||icons.Box)+'</svg>';
function drawIcons(element=document){element.querySelectorAll('[data-i]').forEach(i=>i.innerHTML=icon(i.dataset.i))}
drawIcons();
installGuide();
let mode='combined', files=[], item=null, demo=false, earWanted=true, legacyFace=false, selected='model', look='clay', busy='', polling, token=0, spin=false, focused=false;
let checkingZip=false, exampleRead=null;
const exampleKey='tensora.example-c.dismissed.v1';
function dismissExample(){
 try{localStorage.setItem(exampleKey,'1')}catch{}
}
function wantsExample(){
 try{return localStorage.getItem(exampleKey)!=='1'}catch{return true}
}
let urls=[],modalUrls=[],timer,slot=0,history=[],samples={},viewer=null;
const viewNames=['정면','왼쪽 45°','왼쪽 90°','왼쪽 135°','후면','오른쪽 135°','오른쪽 90°','오른쪽 45°'];
let reviewTools;
const fmt=n=>Number(n).toLocaleString(current());
const titles={face:'얼굴',body:'전신',combined:'전신+얼굴'};
const defaultIdentityHint='0%는 T자 기본 얼굴을 유지합니다. 100%는 GNM 추적점 729개를 이용해 얼굴을 사진에 최대한 맞춥니다. 가려진 점은 적게 반영합니다.';
const defaultEarHint='반영률과 별개로 기준 측면의 귀 굴곡을 양쪽에 대칭으로 적용합니다. 귀 텍스처는 각 방향 사진을 그대로 사용합니다.';
let currentNote='',lastStage='',lastToast='',cancelLabel='생성 취소';
function toast(text,ms=3900){clearTimeout(timer);lastToast=text;$('#toast').textContent=t(text);$('#toast').hidden=false;timer=setTimeout(()=>$('#toast').hidden=true,ms)}
function note(msg){currentNote=msg;$('#message').textContent=t(msg);$('#message').hidden=!msg}
function error(e){toast(e.message||String(e),6000)}
const safe=fn=>async(...a)=>{try{return await fn(...a)}catch(e){error(e)}};
function on(id,fn){$('#'+id).addEventListener('click',safe(fn))}
async function req(url,{headers={},...opt}={}){
 let r;
 try{r=await fetch('/api/'+url,{...opt,headers:{...headers,'X-Studio-Key':key},cache:'no-store'})}
 catch{offline();throw Error('로컬 실행기 연결을 확인한 후 다시 열어 주세요.')}
 if(!r.ok){if(r.status===403)offline();throw Error((await r.json().catch(()=>({}))).error||'로컬 파일을 열 수 없습니다.')}
 return r;
}
function offline(){$('#conn').classList.add('down');$('#connected').textContent=t('연결 끊김')}
async function sync(){
 const state=await (await req('state')).json();history=state.jobs;samples=state.demos||{};
 $('#conn').classList.remove('down');$('#connected').textContent=t('로컬 연결됨');
 $('#hCount').textContent=history.length;$('#hCount').hidden=!history.length;
 return state;
}
const get=(id,name)=>req('file/'+id+'/'+name);
const picture=async(record,i)=>{
 const name=i>=8?'head'+dirs[i]+'.png':i===0?'front.png':record.side&&i===2?'side.png':'view'+i+'.png';
 return (await get(record.id,name)).blob();
};
const viewIds=['front','left45','left','left135','back','right135','right','right45'];
function showDirection(i){
 const name=viewIds[i];viewer?.toggleSpin(false);viewer?.view(name);activate('[data-view]','view',name)
}
function clearURLs(list){for(const u of list)URL.revokeObjectURL(u);list.length=0}
function photo(f,list=urls){const u=URL.createObjectURL(f);list.push(u);return u}
function activate(sel,attr,v,cls='selected'){
 for(const b of all(sel)){const yes=b.dataset[attr]===v;b.classList.toggle(cls,yes);b.setAttribute('aria-pressed',String(yes))}
}
let combinedChest=100;
function restoreShape(nextMode,record,reset=false){
 if(mode==='combined')combinedChest=$('#chestRange').valueAsNumber;
 mode=nextMode;
 if(mode==='combined'){
  if(reset)combinedChest=100;
  else if(record)combinedChest=record.chest??0;
  $('#chestRange').value=combinedChest;
 }
 const shape=record?.combined||record?.portrait;
 legacyFace=mode==='face'&&!!record&&!shape;
 $('#identityRange').value=shape?(record.identity??0):100;
 earWanted=!shape||(record.portrait&&![2,6].every(i=>record.views?.includes(i)))||record.earDetail===true;
 $('#profileSide').value=shape?(record.profileSide??'auto'):'auto';
}
$('#earCheck').addEventListener('change',()=>{earWanted=$('#earCheck').checked});
function shapeInputs(face){
 const profile=$('#profileSide'),ear=$('#earCheck');
 const available=i=>!face||!!files[i];
 for(const i of [2,6])profile.querySelector('[value="'+i+'"]').disabled=!available(i);
 if(profile.selectedOptions[0]?.disabled)profile.value='auto';
 profile.disabled=!!busy||(!available(2)&&!available(6));
 const both=available(2)&&available(6);
 ear.checked=both&&earWanted;ear.disabled=!!busy||!both;
 $('#identityRange').disabled=!!busy;
 $('#identityHint').textContent=t(face?'0%는 T자 기본 얼굴입니다. 100%는 추적점 729개로 사진에 최대한 맞추며, 가려진 점은 적게 반영합니다.':defaultIdentityHint);
 $('#earHint').textContent=t(both?defaultEarHint:'좌측 02와 우측 06을 모두 넣으면 귀 굴곡과 양쪽 귀 텍스처를 보정할 수 있습니다.');
}
function bodyHistory(){
 const grid=$('#bodyPhotos');grid.replaceChildren();
 files.forEach((f,i)=>{
  if(!f)return;
  const b=document.createElement('button'),img=document.createElement('img');
  img.src=photo(f);img.alt=t(viewNames[i]);b.className='photoSlot';b.title=t('{0} 시점',img.alt);
  b.disabled=!item||!!busy;b.onclick=()=>showDirection(i);b.append(img);grid.append(b)
 });
}
function inputs(){
 clearURLs(urls);activate('[data-mode]','mode',mode,'active');
 const dual=mode==='combined',face=mode==='face',archived=mode==='body';
 $('.fields').classList.toggle('dual',dual);
 $('#modeHeading').textContent=t(face?'얼굴 모델링':dual?'전신 모델링':'저장된 모델');
 $('#addPhotos').hidden=archived||!!busy;
 $('#addZip').hidden=!dual||!!busy;
 $('#addPhotos span').textContent=t(dual?'폴더 선택':'사진 선택');
 const hint=dual&&demo
  ? '예시 C가 준비됐습니다. 메시 생성을 누르세요.'
  : dual
  ? (dirs.every((_,i)=>files[i])?'사진 12장이 준비됐습니다. 방향을 확인한 뒤 메시를 생성하세요.':'전신 8장과 얼굴 4장을 넣고 메시를 생성하세요.')
  : (files[0]?'메시 생성을 눌러 모델을 확인하세요.':'정면 사진 한 장으로 시작할 수 있습니다.');
 $('#emptyHint').textContent=t(busy?'메시를 만드는 동안 잠시 기다려 주세요.':hint);
 $('#portrait').hidden=!face;$('#combined').hidden=!dual;$('#bodyHistory').hidden=!archived;
 $('#reset').hidden=$('#identityOptions').hidden=archived;
 $('#chestOption').hidden=$('#skinOption').hidden=!dual;
 $('#chestRange').disabled=$('#skinCheck').disabled=!!busy||!dual;
 $('#reset').disabled=$('#demo').disabled=!!busy;
 $('#demo').hidden=!samples.face;
 all('.modes button').forEach(b=>b.disabled=!!busy);
 $('#create').hidden=!!busy||archived;
 $('#autoCheck').closest('label').hidden=archived;
 $('#combined').replaceChildren();$('#faceSlots').replaceChildren();$('#bodyPhotos').replaceChildren();
 if(archived)bodyHistory();
 else{
  shapeInputs(face);
  const options={files,photo,choose,bindDrop,busy,icon,remove:i=>{if(!busy){files[i]=null;demo=false;dirty()}}};
  if(dual)drawSet({...options,root:$('#combined'),demo,example:safe(chooseExample)});
  else{
   $('#faceCount').textContent=faceDirs.filter(i=>files[i]).length+'/4'+(demo?' · '+t('예시'):'');
   $('#faceLegacy').hidden=!legacyFace;
   drawPortrait({...options,root:$('#faceSlots')})
  }
 }
 zipControls();
 reviewTools?.update();
}
// The level belongs to this browser's interactive texture view only.
const shadowKey='gnm-studio.shadow-relief.v1';
let reliefLevel=0,lastRelief=53;
try{
 const state=JSON.parse(localStorage.getItem(shadowKey));
 if(Number.isInteger(state?.amount)&&state.amount>=1&&state.amount<=100){
  lastRelief=state.amount;
  if(state.enabled===true)reliefLevel=lastRelief;
 }
}catch{}
function shadowPanel(open){
 $('#shadowPanel').hidden=!open;
 $('#shadowOptions').setAttribute('aria-expanded',String(open));
}
function showRelief(){
 const active=look==='texture'&&!!item;
 $('#relief').hidden=!active;
 if(!active)shadowPanel(false);
 $('#shadowToggle').setAttribute('aria-pressed',String(reliefLevel>0));
 $('#shadowToggle').title=t(reliefLevel?'그림자 완화 끄기':'그림자 완화 켜기 · {0}%',lastRelief);
 $('#shadowOptions span').textContent=reliefLevel?reliefLevel+'%':'';
 $('#shadowRange').value=String(reliefLevel);
 $('#shadowRange').setAttribute('aria-valuetext',reliefLevel+'%');
 $('#shadowValue').value=reliefLevel+'%';
 viewer?.setShadowRelief(reliefLevel/100);
}
function adjustRelief(n){
 reliefLevel=n;if(n)lastRelief=n;
 showRelief();
 try{localStorage.setItem(shadowKey,JSON.stringify({amount:lastRelief,enabled:n>0}))}catch{}
}
on('shadowToggle',()=>adjustRelief(reliefLevel?0:lastRelief));
on('shadowOptions',()=>{
 const open=$('#shadowPanel').hidden;
 shadowPanel(open);
 if(open)$('#shadowRange').focus({preventScroll:true});
});
$('#shadowRange').oninput=e=>adjustRelief(e.target.valueAsNumber);
on('shadowPreset',()=>adjustRelief(53));
document.addEventListener('click',e=>{if(!e.target.closest('#relief'))shadowPanel(false)});
$('#relief').addEventListener('focusout',e=>{
 if(e.relatedTarget&&!$('#relief').contains(e.relatedTarget))shadowPanel(false);
});
const comparesShape=r=>r?.portrait&&r.compare&&!r.autoReport;
function resultLabel(r,base){
 if(r?.editInfo)return R(base?'previousMesh':'updatedMesh');
 if(comparesShape(r))return t(base?'기본 두상':'반영 결과');
 return t(base?'보정 전':'보정 결과')
}
// Only a committed scene can supply a delivery or review target. OBJ and
// review operate on the saved result, never its base or a local rig pose.
function displayed(){return !busy&&!desk.loading&&item?.status==='done'?item:null}
function reviewTarget(){return selected==='model'&&!desk.posed?displayed():null}
function canExport(ext){
 if(!displayed())return false;
 if(ext==='rig')return true;
 return !desk.posed&&(ext==='glb'||(ext==='obj'&&selected==='model'));
}
function syncActions(){
 $('#save').disabled=!displayed();
 $('#rigSave').disabled=!displayed()||!desk.attached;
 for(const b of all('[data-export]'))b.disabled=!canExport(b.dataset.export);
 if(!displayed())menu(false);
 if(!reviewTarget())for(const b of all('[data-grant]'))b.disabled=true;
}
function artState(){
 shadowPanel(false);showRelief();
 reviewTools?.update();
 $('[data-compare=base]').textContent=item?.editInfo||item?.autoReport||comparesShape(item)?resultLabel(item,true):t('정면 기준');
 $('[data-compare=model]').textContent=item?.autoReport?t('자동 보정 후'):resultLabel(item,false);
 syncActions();$('#empty').hidden=!!item;
 $('#titleplate').hidden=!item;$('#compareBox').hidden=!item?.compare;
 $('#downloads').hidden=true;$('#save').setAttribute('aria-expanded','false');
 $('#canvas').style.visibility=item?'visible':'hidden';
 $('#scene').querySelectorAll('[data-look],.tools button,.directions button').forEach(b=>b.disabled=!item);
 if(!item)return;
 $('#kind').textContent=item.editInfo?R('edited',Number(item.editInfo.revision)):t(item.id===mode?'예시':'완료');
 if(mode==='body')$('#bodySettings').textContent=t('가슴 입체 보정')+' '+Number(item.chest??0)+'% · '+t('자동 보정')+' '+t(item.auto?'켬':'끔')+' · '+t('피부 채우기')+' '+t(item.skinFill?'켬':'끔');
 const label=resultLabel(item,selected==='base');
 $('.popover [data-export=glb] small').textContent=(item.compare?label:t('메시와 재질'))+' · '+t('텍스처 포함');
 $('.popover [data-export=obj] small').textContent=(item.compare?resultLabel(item,false):t('편집용 메시'))+' · '+t('형상만');
 $('.popover [data-export=rig] small').textContent=comparesShape(item)?label+' · '+t('포즈 · 표정 · 주름 리깅 포함'):t(mode==='face'?'포즈 · 표정 · 주름 리깅 포함':'포즈 · 표정 · 스키닝 포함');
 $('#modelTitle').textContent=t(titles[mode])+' · '+(comparesShape(item)?label:t(item.compare&&selected==='model'?'보정 메시':'메시'));
 $('#dimensions').textContent=t('정점 {0}   ·   삼각형 {1}',fmt(item.stats.vertices),fmt(item.stats.triangles));
 $('#titleplate').title=t(item.stats.note||'');
 activate('[data-compare]','compare',selected);
}
function resetView(){viewer?.home();activate('[data-view]','view','three')}
function clearResult(){
 ++token;item=null;selected='model';desk.close();eyes?.close();artState();note('');
}
function dirty(){
 legacyFace=false;clearResult();inputs();
}
function viewport(){
 if(!viewer) viewer=createViewport($('#canvas'),{
   onChange:s=>{spin=s.spin;$('#scale').textContent=s.zoom+'%';$('#spin').classList.toggle('selected',spin);$('#spin').setAttribute('aria-pressed',String(spin))},
   onError:msg=>{clearResult();note(msg)}
 });
 return viewer
}
async function show(record,which='model',preserve=false){
 clearResult();const stamp=token;
 const valid=()=>stamp===token;
 note('메시 불러오는 중');
 try{
  const buf=await (await get(record.id,which+'.glb')).arrayBuffer();
  if(!valid())return false;
  const loaded=await viewport().load(buf,record.mode,{preserveView:preserve,isCurrent:valid});
  if(!valid())return false;
  if(!loaded)throw Error('3D 모델을 열 수 없습니다. 결과 파일을 확인해 주세요.');
  if((record.combined||record.portrait)&&!preserve){look='texture';activate('[data-look]','look',look)}
  viewer.setMode(look);
  item=record;selected=which;artState();if(!preserve)inputs();
  desk.enable(!busy);eyes?.enable(!busy);if(!preserve)eyes?.sync();if(!preserve)activate('[data-view]','view','three');note('');
  return true;
 }catch(e){
  if(valid()){clearResult();note(e.message||'3D 모델을 열 수 없습니다. 결과 파일을 확인해 주세요.')}
  return false;
 }
}
async function loadRecord(record,example=false){
 if(!record)return;
 clearResult();const seq=token;const photos=[];const m=record.combined?'combined':record.mode;
 const ids=record.combined?dirs.map((_,i)=>i):m==='face'?
  faceDirs.filter(i=>i===0||((!example||record.portrait)&&record.views?.includes(i))):[0,...(record.side?[2]:record.views||[])];
 note('메시 불러오는 중');
 try{await Promise.all(ids.map(async i=>photos[i]=await picture(record,i)))}
 catch(err){
  if(seq!==token)return;
  note('');throw err;
 }
 if(seq!==token)return;
 note('');restoreShape(m,example&&!record.portrait?null:record);files=photos;demo=example;
 $('#autoCheck').checked=record.auto??true;$('#skinCheck').checked=m==='combined'&&record.skinFill===true;

 $('.fields').scrollTop=0;inputs();
 if(record.status==='done')await show(record);
 else if(record.status!=='running')toast(record.message);
}
function blank(m,reset=false){
 if(busy)return;
 files=[];demo=false;$('#autoCheck').checked=true;$('#skinCheck').checked=false;
 restoreShape(m,null,reset);$('.fields').scrollTop=0;dirty()
}
async function sample(m){
 if(busy)return;
 if(m==='face'&&samples.face)await loadRecord(samples.face,true);
 else blank(m)
}
on('reset',()=>{
 if(mode==='combined')dismissExample();
 blank(mode,true)
});
on('createExample',()=>{if(demo&&mode==='combined')$('#create').click()});
on('addZip',()=>{if(!busy&&!checkingZip&&mode==='combined')$('#zipInput').click()});
on('addPhotos',()=>{if(!busy){if(mode==='combined')$('#folderPick')?.click();else choose(0)}});
on('demo',()=>sample('face'));
all('[data-mode]').forEach(b=>b.onclick=safe(()=>{if(mode!==b.dataset.mode)return sample(b.dataset.mode)}));
function validate(f){
 if(!f||!['image/jpeg','image/png','image/webp'].includes(f.type))throw Error('JPG, PNG 또는 WebP 사진을 선택해 주세요.');
 if(f.size>16*1024*1024)throw Error('사진 한 장은 최대 16MB까지 가능합니다.');
}
function choose(i){slot=i;$('#picker').value='';$('#picker').click()}
const zipErrors={
 format:'사진 ZIP 형식을 확인하세요. 일반 ZIP만 지원합니다.',
 layout:'ZIP에 Body 00~07과 Head 00·02·04·06 사진을 한 장씩만 넣어 주세요.',
 size:'ZIP 용량 또는 사진 크기 한도를 초과했습니다. 사진은 장당 최대 16MB, 2,600만 화소입니다.',
 image:'ZIP 안의 사진을 확인하세요. 각 변이 192~10,000px인 JPG, PNG, WebP 정지 사진만 지원합니다.',
 unsupported:'ZIP을 열 수 없습니다. 암호 없이 일반 ZIP으로 저장하거나 폴더를 선택하세요.',
 damaged:'ZIP을 읽지 못했습니다. 파일을 다시 받거나 폴더를 선택하세요.'
};
// Example C uses the same ZIP checks and camera ordering as a user import.
async function chooseExample(){
 if(busy||checkingZip||mode!=='combined'||exampleRead)return;
 if(demo){dismissExample();blank('combined',true);return}
 if(files.some(Boolean)&&!confirm(t('현재 입력을 예시 C로 바꿀까요? 저장된 작업은 유지됩니다.')))return;
 const epoch=token, previous=files, read={};
 const current=()=>exampleRead===read&&token===epoch&&files===previous&&mode==='combined'&&!busy&&!checkingZip;
 exampleRead=read;
 zipControls();
 try{
  const archive=await (await req('example-c.zip')).blob();
  if(!current())return;
  const photos=await readPhotoZip(archive);
  if(!current())return;
  const next=assign([],photos,-1,validate);
  restoreShape('combined',{combined:true,identity:100,earDetail:true,chest:0});
  $('#autoCheck').checked=true;$('#skinCheck').checked=false;
  files=next;demo=true;
  dirty();
 }catch(e){
  if(current())toast('예시 사진을 열 수 없습니다. 내 사진이나 ZIP을 선택하세요.',6000);
 }finally{
  if(exampleRead===read)exampleRead=null;
  zipControls();
 }
}
function zipControls(){
 const pending=checkingZip&&mode==='combined';
 $('#create').disabled=!!busy||pending||mode==='body'||!files[0]||(mode==='combined'&&!dirs.every((_,i)=>files[i]));
 $('#addZip').disabled=!!busy||pending;
 $('#createExample').hidden=mode!=='combined'||!demo||!!busy;
 $('#createExample').disabled=$('#create').disabled;
 const example=$('#examplePick');
 if(example){
  example.disabled=!!busy||pending||!!exampleRead;
  example.textContent=t(exampleRead?'예시 준비 중…':demo?'예시 비우기':'예시 C 불러오기');
 }
 const btn=$('#zipPick');
 if(btn){
  btn.disabled=!!busy||pending;
  btn.textContent=t(pending?'ZIP 확인 중…':'ZIP 불러오기');
 }
 $('#combined').setAttribute('aria-busy',String(pending));
}
async function importZip(file){
 if(busy||checkingZip||mode!=='combined'||document.querySelector('dialog[open],aside.editing'))return;
 const epoch=token, previous=files;
 const current=()=>epoch===token&&previous===files&&mode==='combined'&&!busy;
 exampleRead=null;
 checkingZip=true;
 zipControls();
 try{
  const photos=await readPhotoZip(file);
  // Any new selection, reset or history navigation supersedes this read.
  if(!current())return;
  const next=assign([],photos,-1,validate);
  if(demo)restoreShape('combined',null,true);
  files=next;
  demo=false;
  dirty();
  toast('ZIP에서 전신 8장과 얼굴 4장을 불러왔습니다.');
 }catch(e){
  if(current())toast(zipErrors[e.code]||zipErrors.damaged,6000);
 }finally{
  checkingZip=false;
  zipControls();
 }
}
const isZip=f=>/\.zip$/i.test(f.name)||['application/zip','application/x-zip-compressed'].includes(f.type);
$('#zipInput').onchange=safe(e=>{
 const file=e.target.files[0];
 e.target.value='';
 if(file)return importZip(file);
});
function putFiles(i,list){
 if(busy||!list.length||mode==='body')return;
 if(i!==-1&&Array.from(list).some(isZip)){
  if(mode!=='combined')throw Error('사진 ZIP은 전신+얼굴에서 불러오세요.');
  if(list.length!==1)throw Error('사진 ZIP 한 개만 선택하세요.');
  return importZip(list[0]);
 }
 const next=mode==='combined'?assign(demo?[]:files,list,i,validate,i===-1):assignPortrait(demo?[]:files,list,i,validate);
 if(mode==='combined'&&demo)restoreShape('combined',null,true);
 files=next;
 demo=false;dirty()
}
$('#folderInput').onchange=safe(e=>{try{if(mode==='combined')putFiles(-1,e.target.files)}finally{e.target.value=''}});
$('#picker').onchange=safe(()=>putFiles(slot,$('#picker').files));
function bindDrop(el,i){
 el.ondragover=e=>{e.preventDefault();if(!busy)el.classList.add('over')};
 el.ondragleave=()=>el.classList.remove('over');
 el.ondrop=safe(e=>{e.preventDefault();e.stopPropagation();el.classList.remove('over');return putFiles(i,e.dataTransfer.files)})
}
window.addEventListener('dragover',e=>e.preventDefault());
window.addEventListener('drop',safe(e=>{
 e.preventDefault();
 if(document.querySelector('dialog[open]')||$('.editing')||!e.dataTransfer)return;
 const list=e.dataTransfer.files;
 if(Array.from(list).some(isZip))return putFiles(0,list);
}));
function modal(title,content){
 $('#dialogTitle').textContent=title;$('#dialogBody').innerHTML=content;drawIcons($('#dialogBody'));
 if(!$('#modal').open)$('#modal').showModal();
 $('#modal').scrollTop=0
}
function studioDialog(title,content){
 modal(t(title),content);
 return bind($('#dialogBody'));
}
function closeModal(){$('#modal').close()}
on('dismiss',closeModal);
$('#modal').onclose=()=>{if($('#modal').open)return;clearURLs(modalUrls);$('#dialogBody').replaceChildren()};
$('#modal').onclick=e=>{if(e.target===$('#modal')){const b=e.target.getBoundingClientRect();if(e.clientX<b.x||e.clientX>b.right||e.clientY<b.y||e.clientY>b.bottom)closeModal()}};
function waiting(on){
 desk.enable(!on&&!!displayed());eyes?.enable(!on&&!!displayed());syncActions();
 $('#progress').hidden=$('#cancel').hidden=!on;$('#create').hidden=on;$('#modelTag').hidden=on;
 $('#cancel').disabled=false;$('#cancel').textContent=t(cancelLabel='생성 취소');inputs()
}
function stage(job){
 lastStage=job.message;$('#progressLabel').textContent=t(lastStage);$('#percent').textContent=job.progress+'%';$('progress').value=job.progress
}
async function poll(){
 clearTimeout(polling);
 if(!busy)return;
 const id=busy;
 try{
 const r=await (await req('jobs/'+id)).json();
 if(id!==busy)return;stage(r);
 if(r.status==='running'){polling=setTimeout(poll,750);return}
 busy='';waiting(false);const stamp=token;await sync();
 if(stamp!==token||busy)return;
 if(r.status==='done'){
  if(await show(r))toast(t('생성 완료 · {0}초',r.elapsed)+(r.reused?' · '+t('정면 피팅 재사용'):''));
 }else{note('');toast(r.message,6500)}
 }catch(e){error(e);if(busy)polling=setTimeout(poll,4000)}
}
on('create',async()=>{
 const dual=mode==='combined';
 if(busy||(dual&&checkingZip)||mode==='body'||!files[0]||(dual&&!dirs.every((_,i)=>files[i])))return;
 const parts=[files[0]],headers={
  'Content-Type':'application/octet-stream','X-Front-Size':String(files[0].size),
  'X-Studio-Mode':dual?'combined':'portrait','X-Studio-Auto':$('#autoCheck').checked?'1':'0',
  'X-Studio-Identity':$('#identityRange').value,'X-Studio-Ears':$('#earCheck').checked?'1':'0',
  'X-Studio-Profile':$('#profileSide').value
 };
 if(dual){
  if($('#skinCheck').checked)headers['X-Studio-Skin-Fill']='1';
  headers['X-Studio-Chest']=$('#chestRange').value;
 }
 const ids=dual?dirs.map((_,i)=>i).slice(1):faceDirs.slice(1);
 headers['X-Studio-Views']=ids.map(i=>files[i]?.size||0).join(',');
 for(const i of ids)if(files[i])parts.push(files[i]);
 let body=new Blob(parts);
 clearResult();busy='send';waiting(true);stage({message:'사진 전달 중',progress:1});$('#cancel').disabled=true;
 try{
 const r=await (await req('jobs',{method:'POST',body,headers})).json();busy=r.id;$('#cancel').disabled=false;stage(r);
 if(!item)note('메시 생성 중입니다. 이 창을 다시 열어도 작업은 계속됩니다.');
 poll()
 }catch(e){busy='';waiting(false);throw e}
});
on('cancel',async()=>{if(busy&&busy!=='send'){
 $('#cancel').disabled=true;$('#cancel').textContent=t(cancelLabel='중지하는 중');
 try{await req('jobs/'+busy+'/cancel',{method:'POST',body:''})}catch(e){$('#cancel').disabled=false;throw e}
}});
on('past',async()=>{
 await sync();
 studioDialog('작업 기록',history.length?'<p class="sub">이 PC에 저장된 작업입니다. 항목을 선택하면 입력 사진과 설정을 불러옵니다.</p><div id="records"></div>':'<p class="sub">아직 작업이 없습니다. 메시를 생성하면 이곳에 기록됩니다.</p>');
 for(const r of history){
  const b=document.createElement('button');b.className='historyLine';b.disabled=!!busy;
  const when=new Date(r.created*1000).toLocaleString(current(),{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'});
  const used=r.stats?.profileUsed;
  const profile=t(used===0?'측면 보정 생략':r.profileSide==='auto'&&used===2?'자동 · 좌측 02':r.profileSide==='auto'&&used===6?'자동 · 우측 06':r.profileSide==='2'?'좌측 02':r.profileSide==='6'?'우측 06':r.profileSide==='auto'?'자동(한쪽만)':'이전 방식 · 재생성 시 자동');
  const chest=r.mode==='body'?'<small>'+t('가슴 입체 보정')+' '+Number(r.chest??0)+'%'+(r.stats?.chestApplied===false?' · '+t('기본 형태 유지'):'')+'</small>':'';
  const shape=chest+((r.combined||r.portrait)?'<small>'+t('얼굴 형상')+' '+Number(r.identity??0)+'% · '+t('귀 정밀 보정')+' '+t(r.earDetail?'켬':'끔')+'<br>'+t('형상 기준 측면')+' · '+profile+'</small>':'');
  const views=r.combined?'':' · '+(r.views?.length?t('{0}방향',1+r.views.length):t(r.side?'정면과 옆면':'정면'));
  const name=(r.editInfo?R('edited',Number(r.editInfo.revision))+' · ':'')+t(r.combined?'전신 8 + 얼굴 4':titles[r.mode])+views+(r.auto?' · '+t('자동 보정'):'')+(r.skinFill?' · '+t('피부 채우기'):'');
  const status=t(({done:'완료',failed:'실패',running:'생성 중',cancelled:'취소됨'})[r.status]);
  b.innerHTML='<img alt=""><div>'+name+shape+'<small>'+when+'  ·  '+status+'</small></div><i data-i="ChevronRight"></i>';
  drawIcons(b);b.onclick=safe(async()=>{if(busy)return;closeModal();await loadRecord(r)});$('#records').append(b);
  get(r.id,'front.png').then(res=>res.blob()).then(blob=>{if(b.isConnected)b.querySelector('img').src=photo(blob,modalUrls)}).catch(()=>{});
 }
});
const makerLinks=`<p class="sub studioCredit">TENSORA 3D Studio는 CHIEFLEE가 만든 비공식 도구로 Google과 제휴 관계가 없습니다.</p>
<p class="studioRepo"><b>GitHub</b><a href="https://github.com/DOGMA-Js/tensora-3d-studio" target="_blank" rel="noopener noreferrer" referrerpolicy="no-referrer">github.com/DOGMA-Js/tensora-3d-studio</a></p>
<p class="studioSupport"><b>CHIEFLEE 후원하기</b><a href="https://buymeacoffee.com/dogmajs" target="_blank" rel="noopener noreferrer" referrerpolicy="no-referrer">Buy Me a Coffee <span aria-hidden="true">↗</span></a></p>`;
on('help',()=>studioDialog('사용 가이드',`
<h3>얼굴 · 1~4장</h3>
<p class="sub">한 사람의 얼굴이 선명하게 나온 정면 00이 필요합니다. 좌측 02, 후면 04, 우측 06은 있는 사진만 추가하세요. 파일 이름 앞에 00·02·04·06을 붙이면 한 번에 선택할 수 있습니다. 이전 8방향 작업을 다시 생성할 때도 이 네 방향만 사용하며 원본은 작업 기록에 남습니다.</p>
<h3>전신+얼굴 · 12장</h3>
<p class="sub">같은 사람의 전신 T자세 8장과 얼굴 근접 4장을 넣습니다. Body에는 00~07, Head에는 00·02·04·06을 넣고 두 폴더가 든 ZIP을 그대로 불러오세요. 상위 폴더를 선택해도 됩니다. 팔을 수평으로 펴고 발을 살짝 벌려 양손과 발끝까지 나오게 촬영하세요. 전신 사선은 가려진 형상만 보완하고 색상에 사용하지 않습니다. 이전 전신 단독 기록은 열람·리깅·내보내기가 가능합니다.</p>
<h3>얼굴 형상 반영률</h3>
<p class="sub">0%는 기본 얼굴을 유지합니다. 100%는 사진에서 추정한 얼굴 형상을 최대한 반영합니다. 전신+얼굴에서는 T자 기본 얼굴을 바탕으로 전신 비율에 맞춥니다. 가려진 부분은 추정하며 사진과 완전히 같아지지는 않습니다.</p>
<p class="sub">얼굴에서 자동 보정을 끄면 같은 텍스처로 기본 두상(형상 0%, 귀 보정 전)과 반영 결과를 비교합니다. 자동 보정을 켜면 자동 보정 직전과 이후를 비교합니다.</p>
<h3>형상 기준 측면</h3>
<p class="sub">정면과 한쪽 옆모습으로 좌우 형상을 대칭으로 맞춥니다. 자동은 추적이 더 안정적인 쪽을 고릅니다. 직접 고르려면 코가 화면 왼쪽을 향하는 좌측 02 또는 오른쪽을 향하는 우측 06을 넣으세요. 선택한 측면에서 추적이 어려우면 정면을 중심으로 맞춥니다. 좌우 텍스처에는 각 방향 사진을 사용합니다.</p>
<h3>귀 정밀 보정</h3>
<p class="sub">좌측 02와 우측 06이 모두 있으면 얼굴 형상 반영률이 0%여도 귀를 따로 보정할 수 있습니다. 기준 측면의 귀 굴곡은 양쪽에 대칭으로 반영하고, 고해상도 귀 텍스처에는 각각의 측면 사진을 사용합니다.</p>
<h3>가슴 입체 보정 · 전신+얼굴</h3>
<p class="sub">정면과 옆면에서 보이는 가슴의 폭과 깊이, 중앙과 아래쪽 곡선을 반영합니다. 가려진 부분은 추정하고 단서가 부족하면 기본 형태를 유지합니다. 0%는 기본 형태를 유지하고, 100%는 확인한 형태를 최대한 반영합니다. 새 작업은 100%로 시작하고 설정이 없는 이전 기록은 0%로 열립니다. 자동 보정이나 피부 채우기와 별개로 적용됩니다.</p>
<h3>사진과 출력</h3>
<p class="sub">JPG · PNG · WebP, 각 16MB와 2,600만 화소 이하, 한 변 192~10,000px을 지원합니다. GLB는 텍스처를, OBJ는 형상을 담습니다. 관절과 표정까지 보존하려면 리깅 GLB를 선택하세요. 머리카락과 의상은 별도 메시로 분리되지 않으며 보이지 않는 부분과 실제 치수는 추정합니다.</p>
<h3>부위 · 리깅</h3>
<p class="sub">모델을 클릭하거나 부위 목록에서 선택해 확대하고, 관절을 돌리거나 표정과 형태 키를 조절합니다. 선택만 보기는 화면에만 적용됩니다. 모델을 바꾸기 전 리깅 GLB로 저장하세요.</p>
<h3>3D 보기</h3>
<p class="sub">상단의 달·해 버튼으로 화면 모드를 전환합니다. 이 브라우저에 선택이 저장되며 모델의 조명과 내보내기에는 영향을 주지 않습니다.</p>
<p class="sub">드래그로 회전하고 휠이나 두 손가락으로 확대합니다. F 키로 화면을 맞춥니다. 생성 후 다른 사진을 넣어도 기존 결과는 작업 기록에 남습니다.</p>
${makerLinks}`));
on('conn',()=>{
 const render=studioDialog('설정',`
  <div class="languageChoice"><label for="language"><i data-i="Globe"></i>언어</label>
   <select id="language" data-no-i18n>
    <option lang="ko" value="ko">한국어</option>
    <option lang="en" value="en">English</option>
    <option lang="ja" value="ja">日本語</option>
    <option lang="zh-CN" value="zh-CN">简体中文</option>
   </select>
  </div>
  <p class="sub" id="langNotice" role="status">선택한 언어는 이 브라우저에 저장됩니다.</p>
  <h3><span>로컬 실행기</span> · TENSORA 3D Studio 1.0</h3>
  <p class="sub">사진과 결과는 이 컴퓨터에 보관됩니다. 창을 닫아도 실행기는 유지됩니다. 종료 후에는 시작 파일을 다시 실행하세요.</p>
  ${makerLinks}
  <div class="actionRow"><button class="cancelDim" id="end"><i data-i="Power"></i>실행기 종료</button><button class="primary" id="done">확인</button></div>`);
 const select=$('#language');
 select.value=current();
 select.onchange=()=>{
  const saved=setLanguage(select.value);
  $('#dialogTitle').textContent=t('설정');render();
  $('#langNotice').textContent=t(saved?'선택한 언어는 이 브라우저에 저장됩니다.':'이 브라우저에서는 언어를 저장할 수 없습니다.');
 };
 on('done',closeModal);
 $('#end').disabled=!!busy;
 on('end',async()=>{await req('exit',{method:'POST',body:''});closeModal();offline();$('#create').disabled=true;note('실행기를 종료했습니다. 시작 파일로 다시 열어 주세요.')})
});
on('studio',()=>{if(focused)$('#expand').click();else resetView()});
all('[data-look]').forEach(b=>b.onclick=()=>{look=b.dataset.look;viewer?.setMode(look);showRelief();activate('[data-look]','look',look)});
all('[data-view]').forEach(b=>b.onclick=()=>{viewer?.toggleSpin(false);viewer?.view(b.dataset.view);activate('[data-view]','view',b.dataset.view)});
all('[data-compare]').forEach(b=>b.onclick=safe(()=>{if(b.dataset.compare!==selected&&item)return show(item,b.dataset.compare,true)}));
$('#canvas').onpointerdown=()=>activate('[data-view]','view','none');
on('fit',resetView);on('scale',resetView);on('plus',()=>viewer?.zoom(1.2));on('minus',()=>viewer?.zoom(1/1.2));on('spin',()=>{viewer?.toggleSpin(!spin);activate('[data-view]','view','none')});
on('expand',()=>{focused=!focused;document.body.classList.toggle('wide',focused);$('#expand i').innerHTML=icon(focused?'Minimize2':'Maximize2');$('#expand').title=t(focused?'작업실로 돌아가기':'화면 넓히기')});
function menu(on){$('#downloads').hidden=!on;$('#save').setAttribute('aria-expanded',String(on))}
on('save',()=>menu(!!displayed()&&$('#downloads').hidden));
document.addEventListener('click',e=>{if(!e.target.closest('#save,#downloads'))menu(false)});
document.addEventListener('keydown',e=>{if(document.querySelector('dialog[open]'))return;if(e.key==='Escape'){if(!$('#shadowPanel').hidden){shadowPanel(false);$('#shadowOptions').focus();return}if(!$('#downloads').hidden)menu(false);else if(focused)$('#expand').click()}if(!e.target.matches('input,textarea,select')&&e.key.toLowerCase()==='f'&&!e.ctrlKey&&!e.metaKey)resetView()});
const desk=rigDesk({req,viewport,safe,onChange:()=>{++token;syncActions()},onFailure:clearResult});
const rigURL=()=>'rig/'+item.id+'/'+selected+'/';
const eyes=eyeDesk({
 req,viewport,safe,toast,
 currentItem:()=>displayed(),
 reloadModel:(rec,which,preserve)=>show(rec,which,preserve),
 openRigForEye:async(blink,squint)=>{
  if(!displayed())return;
  if(!desk.attached){await desk.open(rigURL());$('#rigPane').hidden=true;$('#eyePane').hidden=false;document.querySelector('aside').classList.add('editing');}
  if(blink>0.01){$('#rigPreset').value='blink';$('#rigStrength').value=String(Math.round(blink*100));$('#rigStrength').dispatchEvent(new Event('input'));}
  else if(squint>0.01){$('#rigPreset').value='squint';$('#rigStrength').value=String(Math.round(squint*100));$('#rigStrength').dispatchEvent(new Event('input'));}
  else{$('#rigPreset').value='neutral';$('#rigPreset').dispatchEvent(new Event('change'));}
 },
 onPanelChange:open=>{if(open){if(desk.attached){$('#rigPane').hidden=true;}}}
});
on('rigToggle',()=>{if(displayed()){eyes.close();return desk.open(rigURL())}});
$('#meshTab').addEventListener('click',()=>{eyes.close()});
on('rigSave',()=>{if(desk.attached&&canExport('rig'))$('[data-export=rig]').click()});
all('[data-export]').forEach(b=>b.onclick=safe(async()=>{
 const ext=b.dataset.export;
 if(!canExport(ext))return;
 menu(false);const target=item,stamp=token;
 const variant=ext==='glb'&&selected==='base'&&target.compare?'base':ext;
 const rig=ext==='rig',path=rig?rigURL():null;
 const faceRig=rig&&(target.mode==='face'||target.id==='face');
 const options={method:'POST',body:rig?desk.state():'',headers:rig?{'Content-Type':'application/json'}:{}};
 if(rig)toast(faceRig?'리깅과 Blender 얼굴 주름 시스템을 저장하고 있습니다…':'리깅과 블렌드셰이프를 저장하고 있습니다…',faceRig?180000:3200);
 const result=await (await req(rig?path+'export':'export/'+target.id+'/'+variant,options)).json();
 if(stamp!==token||displayed()!==target)return;
 if(rig)$('#toast').hidden=true;
 studioDialog('내보내기 완료','<p class="sub" id="signed"></p><div class="code" id="destination"></div><div class="actionRow"><button id="openFolder" class="cancelDim"><i data-i="FolderOpen"></i>폴더 열기</button><button id="ok" class="primary">확인</button></div>');
 $('#signed').textContent=(rig?t('리깅 GLB'):ext.toUpperCase())+' · '+(result.bytes/1048576).toFixed(2)+' MB · '+t(rig?(result.wrinkleRig?.file?'관절 · 블렌드셰이프 · Blender 주름 리깅 포함':'관절과 블렌드셰이프 포함'):ext==='glb'?'재질과 텍스처 포함':'형상만 저장')+(target.compare?' · '+resultLabel(target,rig?path.includes('/base/'):variant==='base'):'');
 $('#destination').textContent=result.path;
 if(rig&&result.bundle?.file){
  const zip=document.createElement('div');
  zip.textContent='ZIP · '+result.bundle.file;
  $('#destination').append(zip);
 }
 if(rig&&result.wrinkleRig?.file){
  const blend=document.createElement('div');
  blend.textContent='Blender · '+result.wrinkleRig.path+' ('+(result.wrinkleRig.bytes/1048576).toFixed(1)+' MB)';
  $('#destination').append(blend);
  if(result.wrinkleRig.bundle?.file){
   const wzip=document.createElement('div');
   wzip.textContent='Wrinkle ZIP · '+result.wrinkleRig.bundle.file;
   $('#destination').append(wzip);
  }
 }
 on('openFolder',()=>req(rig?path+'reveal':'reveal/'+target.id+'/'+variant,options));
 on('ok',closeModal);
}));
async function start(){
 artState();inputs();
 const stamp=token,state=await sync();if(stamp!==token||busy)return;
 const running=history.find(r=>r.id===state.active);
 if(running){busy=running.id;await loadRecord(running);waiting(true);stage(running);poll()}
 else if(history.some(r=>r.status==='done'))await loadRecord(history.find(r=>r.status==='done'));
 else{
  blank('combined');
  if(!state.active&&!history.length&&wantsExample())await chooseExample();
 }
}
window.addEventListener('gnm:language',()=>{
 renderShell();
 $('#connected').textContent=t($('#conn').classList.contains('down')?'연결 끊김':'로컬 연결됨');
 $('#expand').title=t(focused?'작업실로 돌아가기':'화면 넓히기');
 $('#cancel').textContent=t(cancelLabel);
 $('#progressLabel').textContent=t(lastStage);
 $('#toast').textContent=t(lastToast);
 note(currentNote);
 artState();inputs();
});
async function showRevision(record,previous){
 const seq=token;
 await sync();
 if(reviewTarget()?.id===previous&&seq===token)await show(record,'model',true);
 toast(R('newVersion'))
}
reviewTools=installReview({req,modal,closeModal,toast,createViewport,current:()=>item,reviewTarget,epoch:()=>token,busy:()=>Boolean(busy),showRevision});
start().catch(e=>{error(e);note('시작 파일로 스튜디오를 다시 열어 주세요.')});
