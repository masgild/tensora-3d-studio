import * as T from 'three';
import {attachRig} from './rig.js';
import {decode,release,framing,angles} from './model.js';
import {display} from './finish.js';
import {PupilDynamics,GazeBehavior,BlinkScheduler,solveBinocularGaze} from './eyes.js';

const limit = (v,a,b)=>Math.min(b,Math.max(a,v));
const angleDistance = d=>Math.atan2(Math.sin(d),Math.cos(d));
const failLoad = '3D 모델을 열 수 없습니다. 결과 파일을 확인해 주세요.';
const failGPU = 'WebGL 2를 시작할 수 없습니다. 브라우저에서 하드웨어 가속을 확인해 주세요.';

export function createViewport(container,{onChange=()=>{},onError=()=>{}}={}){
  const canvas=document.createElement('canvas');
  canvas.style.width='100%'; canvas.style.height='100%'; canvas.style.display='block';
  canvas.style.touchAction='none'; canvas.style.cursor='grab'; canvas.style.userSelect='none';
  const context=canvas.getContext('webgl2',{antialias:true,alpha:true,premultipliedAlpha:true});
  if(!context) {onError(failGPU);throw new Error(failGPU)}
  const renderer=new T.WebGLRenderer({canvas,context,alpha:true,antialias:true});
  renderer.setClearColor(0x000000,0);
  container.append(canvas);
  const scene = new T.Scene(), camera=new T.OrthographicCamera(-1,1,1,-1,.1,9);
  camera.position.z=4;
  const rot=new T.Matrix4();
  const shadow = new T.Mesh(new T.PlaneGeometry(1,1),new T.ShaderMaterial({
    transparent:true,depthWrite:false,uniforms:{strength:{value:.1}},
    vertexShader:`varying vec2 st;
    void main(){st=uv*2.-1.;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,
    fragmentShader:`varying vec2 st; uniform float strength;
    void main(){
      float r = dot(st,st);
      float a = (.74*exp(-4.9*r)+.26*exp(-18.*r))*strength;
      gl_FragColor=vec4(.042,.032,.026,a);
      #include <colorspace_fragment>
    }`
  }));
  shadow.visible=false;scene.add(shadow);
  const reduced=window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  const points=new Map(), listeners=new AbortController();
  let rig=null;
  let model=null,mode='clay',spin=false,travel=null,disposed=false,lost=false,generation=0;
  let yaw=0,pitch=0,magnify=1,moveX=0,moveY=0,width=0,height=0;
  let raf=0,previous=0,inFrame=true;
  const pupilSim=new PupilDynamics();
  const gazeSim=new GazeBehavior();
  const blinkSim=new BlinkScheduler();
  const eyeState={
    autoPupil:false,
    pupilLeftMm:3.6,
    pupilRightMm:3.6,
    illumination:0.5,
    arousal:0.0,
    corneaReflect:1.0,
    corneaRefract:1.0,
    corneaIOR:1.376,
    lightAzimuthDeg:-44,
    lightElevDeg:38,
    gazeYawDeg:0,
    gazePitchDeg:0,
    focusDistance:2.5,
    binocularFixation:true,
    liveSaccades:false,
    liveAnim:false,
    blinkLeft:0.0,
    blinkRight:0.0,
    squint:0.0,
    gazeLidFollow:true,
    gazeFollowStrength:1.0,
    autoBlink:false,
  };
  function triggerBlink(kind='spontaneous'){
    blinkSim.trigger(kind);
    schedule();
  }
  function computeLightDir(){
    const az=eyeState.lightAzimuthDeg*Math.PI/180, el=eyeState.lightElevDeg*Math.PI/180;
    const ce=Math.cos(el);
    return new T.Vector3(Math.sin(az)*ce, Math.sin(el), Math.cos(az)*ce).normalize();
  }
  function applyEyeUniforms(dtSec){
    if(!model) return;
    const meta=model.eyeMeta;
    const nL=meta?.pupilMeta?.left?.neutral_pupil_diameter_mm ?? 3.6;
    const nR=meta?.pupilMeta?.right?.neutral_pupil_diameter_mm ?? 3.6;
    const [curL,curR]=pupilSim.step(dtSec,eyeState);
    const ratioL=curL/Math.max(nL,1.0), ratioR=curR/Math.max(nR,1.0);
    const ldir=computeLightDir();
    for(const item of model.items){
      for(const mat of [item.clay,item.texture]){
        if(!mat?.uniforms) continue;
        if(mat.uniforms.lightDir) mat.uniforms.lightDir.value.copy(ldir);
        if(mat.uniforms.sceneLum) mat.uniforms.sceneLum.value=eyeState.illumination;
        if(mat.uniforms.corneaReflect) mat.uniforms.corneaReflect.value=eyeState.corneaReflect;
        if(mat.uniforms.corneaRefract) mat.uniforms.corneaRefract.value=eyeState.corneaRefract;
        if(mat.uniforms.corneaIOR) mat.uniforms.corneaIOR.value=eyeState.corneaIOR;
        if(mat.uniforms.pupilRatioL) mat.uniforms.pupilRatioL.value=ratioL;
        if(mat.uniforms.pupilRatioR) mat.uniforms.pupilRatioR.value=ratioR;
      }
    }
    if(rig){
      let dirty=false;
      // Drive supplementary pupil morph targets in sync with shader when attached
      if(rig.pupilStart>=0 && meta?.pupilMeta){
        const pm=meta.pupilMeta;
        const setP=(cur,info,idxD,idxC)=>{
          const wD=cur>=info.neutral_pupil_diameter_mm?limit((cur-info.neutral_pupil_diameter_mm)/Math.max(info.max_pupil_diameter_mm-info.neutral_pupil_diameter_mm,0.1),0,1):0;
          const wC=cur<info.neutral_pupil_diameter_mm?limit((info.neutral_pupil_diameter_mm-cur)/Math.max(info.neutral_pupil_diameter_mm-info.min_pupil_diameter_mm,0.1),0,1):0;
          if(Math.abs(rig.weights[idxD]-wD)>1e-4||Math.abs(rig.weights[idxC]-wC)>1e-4){
            rig.weights[idxD]=wD;rig.weights[idxC]=wC;dirty=true;
          }
        };
        setP(curL,pm.left,rig.pupilStart,rig.pupilStart+1);
        setP(curR,pm.right,rig.pupilStart+2,rig.pupilStart+3);
      }
      if(eyeState.liveAnim || eyeState.liveSaccades || eyeState.autoBlink || eyeState.blinkLeft>0 || eyeState.blinkRight>0 || eyeState.squint>0){
        const [gy,gp]=gazeSim.step(dtSec,eyeState.gazeYawDeg,eyeState.gazePitchDeg,eyeState.liveSaccades);
        const [abL,abR]=blinkSim.step(dtSec,eyeState.autoBlink);
        const curBlinkL=limit(Math.max(eyeState.blinkLeft,abL),0,1);
        const curBlinkR=limit(Math.max(eyeState.blinkRight,abR),0,1);
        const li=rig.joints.indexOf('left_eye'), ri=rig.joints.indexOf('right_eye');
        let avgPitch=gp;
        if(li>=0&&ri>=0){
          const lc=meta?.left?.rotation_center_mm?.map(x=>x/1000)||[0.031,0.303,0.099];
          const rc=meta?.right?.rotation_center_mm?.map(x=>x/1000)||[-0.031,0.303,0.099];
          const mid=[(lc[0]+rc[0])*0.5,(lc[1]+rc[1])*0.5,(lc[2]+rc[2])*0.5];
          const d=Math.max(0.22,eyeState.focusDistance);
          const yr=gy*Math.PI/180, pr=gp*Math.PI/180;
          const tgt=[mid[0]+Math.sin(yr)*Math.cos(pr)*d, mid[1]-Math.sin(pr)*d, mid[2]+Math.cos(yr)*Math.cos(pr)*d];
          const sol=eyeState.binocularFixation?solveBinocularGaze(tgt,lc,rc):{left:{pitch:gp,yaw:gy},right:{pitch:gp,yaw:gy}};
          rig.angles[li][0]=sol.left.pitch;rig.angles[li][1]=sol.left.yaw;
          rig.angles[ri][0]=sol.right.pitch;rig.angles[ri][1]=sol.right.yaw;
          avgPitch=0.5*(sol.left.pitch+sol.right.pitch);
          dirty=true;
        }
        // Drive curved spherical eyelid morph targets + mid-arc corrective + gaze follow + combination correctives!
        if(rig.eyelidStart>=0 && rig.eyelidNames?.length){
          const setNamed=(name,val)=>{
            const off=rig.eyelidNames.indexOf(name);
            if(off<0)return;
            const idx=rig.eyelidStart+off;
            if(Math.abs(rig.weights[idx]-val)>1e-4){rig.weights[idx]=val;dirty=true;}
          };
          const follow=eyeState.gazeLidFollow?limit(eyeState.gazeFollowStrength,0,1.4):0;
          const gUp=follow*limit(-avgPitch/20,0,1);
          const gDn=follow*limit(avgPitch/22,0,1);
          setNamed('eyelidBlinkUpperLeft',curBlinkL);
          setNamed('eyelidBlinkLowerLeft',curBlinkL);
          setNamed('eyelidBlinkArcLeft',4*curBlinkL*(1-curBlinkL));
          setNamed('eyelidBlinkUpperRight',curBlinkR);
          setNamed('eyelidBlinkLowerRight',curBlinkR);
          setNamed('eyelidBlinkArcRight',4*curBlinkR*(1-curBlinkR));
          setNamed('eyelidGazeUpLeft',gUp*(1-curBlinkL));
          setNamed('eyelidGazeUpRight',gUp*(1-curBlinkR));
          setNamed('eyelidGazeDownLeft',gDn*(1-curBlinkL));
          setNamed('eyelidGazeDownRight',gDn*(1-curBlinkR));
          setNamed('eyelidSquintTightenLeft',eyeState.squint);
          setNamed('eyelidSquintTightenRight',eyeState.squint);
          const avgBlink=0.5*(curBlinkL+curBlinkR);
          setNamed('corrBlinkUpGaze',avgBlink*gUp);
          setNamed('corrBlinkDownGaze',avgBlink*gDn);
          setNamed('corrSquintLateralGaze',eyeState.squint*limit(Math.abs(gy)/24,0,1));
        }
      }
      if(dirty) rig.deform();
    }
  }
  function setEyeState(patch){
    Object.assign(eyeState,patch);
    if(model?.eyeMeta?.pupilMeta){
      const pm=model.eyeMeta.pupilMeta;
      pupilSim.neutralMm=pm.left.neutral_pupil_diameter_mm;
      pupilSim.minMm=pm.left.min_pupil_diameter_mm;
      pupilSim.maxMm=pm.left.max_pupil_diameter_mm;
    }
    applyEyeUniforms(0.016);
    schedule();
  }
  function getEyeState(){return {...eyeState,currentPupilLeftMm:+pupilSim.leftMm.toFixed(2),currentPupilRightMm:+pupilSim.rightMm.toFixed(2)}}
  function getEyeMeta(){return model?.eyeMeta||null}
  function active(){return !disposed && !lost && !document.hidden && inFrame && width>0 && height>0}
  function schedule(){if(!raf && active() && model) raf=requestAnimationFrame(draw)}
  // Reserve the controls' margins when framing, but render to every pixel when zoomed.
  function fitZoom(){
    const h=Math.max(1,height), crop=Math.max(1,h-Math.min(75,h*.19));
    return framing(model,width/crop)*crop/h;
  }
  function notify(){onChange({zoom:Math.round(magnify*100),spin})}
  function draw(now) {
    raf=0;
    if(!model || !active()){previous=0;return}
    if(travel){
      const t=limit((now-travel.start)/350,0,1),k=t*t*(3-2*t);
      yaw=travel.yaw+travel.turn*k;
      pitch=travel.pitch+(travel.toPitch-travel.pitch)*k;
      if(t>=1) travel=null;
    }
    const dtSec=previous?limit((now-previous)*.001,.001,.05):.016;
    if(spin) yaw+=dtSec*.45;
    applyEyeUniforms(dtSec);
    previous=now;
    const aspect=width/height;
    camera.left=-aspect/2;camera.right=aspect/2;camera.top=.5;camera.bottom=-.5;
    camera.zoom=fitZoom()*magnify;
    camera.position.x=-moveX; camera.position.y=-moveY;
    camera.updateProjectionMatrix();
    model.root.rotation.set(pitch,yaw,0,'XYZ');
    model.rotation.setFromMatrix4(rot.makeRotationFromEuler(model.root.rotation));
    const body=model.body;
    shadow.visible=Math.abs(pitch)<.38;
    shadow.scale.set(body?.49:.82,body?.036:.069,1);
    shadow.position.set(0,body?-.502:-.513,-.8);
    shadow.material.uniforms.strength.value=(body?.18:.126)*Math.max(0,1-Math.abs(pitch)/.38);
    renderer.render(scene,camera);
    const blinkActive=(blinkSim.time-blinkSim.activeStart)<1.2;
    const eyeNeedsTick=Boolean(model?.eyeMeta&&(eyeState.autoPupil||eyeState.liveSaccades||eyeState.autoBlink||blinkActive));
    if(travel || spin || eyeNeedsTick) schedule();
    else previous=0;
  }
  function size(){
    width=container.clientWidth;height=container.clientHeight;
    if(disposed || !width || !height) return;
    const ratio=Math.min(2,Math.max(1.25,window.devicePixelRatio||1),Math.sqrt(3100000/(width*height)));
    renderer.setSize(Math.round(width*ratio),Math.round(height*ratio),false);
    schedule();
  }
  const resize=new ResizeObserver(size);resize.observe(container);size();
  const visible=new IntersectionObserver(entries=>{
    inFrame=entries[entries.length-1].isIntersecting;previous=0;schedule();
  });
  visible.observe(container);
  function listen(el,event,fn,options={}){el.addEventListener(event,fn,{...options,signal:listeners.signal})}
  listen(document,'visibilitychange',()=>{previous=0;schedule()});
  listen(canvas,'webglcontextlost',e=>{e.preventDefault();lost=true;onError('그래픽 연결이 끊겼습니다. 연결을 복구하고 있습니다.')});
  listen(canvas,'webglcontextrestored',()=>{lost=false;size()});
  function cancel(){
    travel=null;
    if(spin){spin=false;notify()}
  }
  function home(){
    spin=false;travel=null;previous=0;
    yaw=model?.body?.255:angles.three; pitch=model?.body?0:.013;
    magnify=1;moveX=moveY=0;
    notify();schedule();
  }
  function view(name){
    if(!model || !Object.hasOwn(angles,name))return;
    cancel();
    const dest=angles[name],toPitch=name==='three'?.013:0;
    if(reduced){yaw=dest;pitch=toPitch}
    else travel={start:performance.now(),yaw,pitch,turn:angleDistance(dest-yaw),toPitch};
    schedule();
  }
  let shadowRelief=0;
  function setShadowRelief(value) {
    if (!Number.isFinite(value)) return;
    shadowRelief=limit(value,0,1);
    if (!model || disposed) return;
    for (const item of model.items) {
      if (!item.cornea) item.texture.uniforms.shadowRelief.value=shadowRelief;
    }
    schedule();
  }
  function setMode(name){
    if(!['clay','texture','wire'].includes(name)) return;
    mode=name;
    if(model) for(const item of model.items) display(item,mode);
    schedule();
  }
  function toggleSpin(value){
    if(!model) return;
    travel=null;
    spin=value===undefined?!spin:Boolean(value);
    previous=0;notify();schedule();
  }
  function projected(){
    return Math.max(1,height*fitZoom()*magnify);
  }
  function shift(x,y){
    moveX=limit(moveX+x,-1.3,1.3);
    moveY=limit(moveY+y,-1.3,1.3);
  }
  function zoom(factor,atX=0,atY=0){
    if(!model || !Number.isFinite(factor) || factor<=0) return;
    const before=1/projected();
    magnify=limit(magnify*factor,.3,rig?18:6);
    const amount=1/projected()-before;
    shift(amount*atX,-amount*atY);
    notify();schedule();
  }
  function focus(clientX,clientY){
    const rect=canvas.getBoundingClientRect();
    return [clientX-rect.left-rect.width/2,clientY-rect.top-rect.height/2];
  }
  listen(canvas,'contextmenu',e=>e.preventDefault());
  listen(canvas,'pointerdown',e=>{
    if(!model || points.size>=2 || e.button>2) return;
    e.preventDefault();cancel();
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor='grabbing';
    points.set(e.pointerId,{x:e.clientX,y:e.clientY,pan:e.button!==0 || e.shiftKey || e.ctrlKey});
  });
  listen(canvas,'pointermove',e=>{
    const p=points.get(e.pointerId);
    if(!p || !model)return;
    const dx=e.clientX-p.x,dy=e.clientY-p.y, distance=projected();
    if(points.size===2) {
      const [a,b]=points.values(),q=a===p?b:a;
      const old=Math.hypot(p.x-q.x,p.y-q.y),next=Math.hypot(e.clientX-q.x,e.clientY-q.y);
      if(old>4 && next>4) zoom(next/old,...focus((p.x+q.x)/2,(p.y+q.y)/2));
      shift(dx*.5/projected(),-dy*.5/projected());
    } else if(p.pan || e.shiftKey) shift(dx/distance,-dy/distance);
    else {
      const gain=3.8/Math.max(210,Math.min(width,height));
      yaw+=dx*gain;pitch=limit(pitch+dy*gain,-1.55,1.55);
    }
    p.x=e.clientX;p.y=e.clientY;
    schedule();
  });
  function untrack(e){
    points.delete(e.pointerId);
    if(!points.size) canvas.style.cursor='grab';
  }
  for(const name of ['pointerup','pointercancel','lostpointercapture']) listen(canvas,name,untrack);
  listen(canvas,'wheel',e=>{
    if(!model)return;
    e.preventDefault();
    const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?height:1);
    zoom(Math.exp(limit(-delta*(e.ctrlKey?.008:.0014),-.55,.55)),...focus(e.clientX,e.clientY));
  },{passive:false});
  listen(canvas,'dblclick',home);
  async function load(buffer,kind,{preserveView=false,isCurrent=()=>true}={}) {
    if(disposed)throw new Error('Disposed');
    const id=++generation;
    const reference=preserveView && model?.body===(kind==='body') ? model?.frame : null;
    let candidate;
    try {
      candidate=await decode(buffer,kind,Math.min(8,renderer.capabilities.getMaxAnisotropy()),reference);
    } catch {
      if(id!==generation||!isCurrent())return false;
      onError(failLoad);throw new Error(failLoad);
    }
    // A newer selection invalidates this decode even before its bytes arrive.
    if(id!==generation||disposed||!isCurrent()){release(candidate);return false}
    if(lost){release(candidate);throw new Error(failGPU)}
    closeRig();
    if(model){scene.remove(model.root);release(model)}
    model=candidate;
    points.clear();canvas.style.cursor='grab';
    scene.add(model.root);
    if(model.eyeMeta?.config){
      const c=model.eyeMeta.config;
      eyeState.pupilLeftMm=c.pupil_left_mm??model.eyeMeta.pupilMeta?.left?.neutral_pupil_diameter_mm??3.6;
      eyeState.pupilRightMm=c.pupil_right_mm??model.eyeMeta.pupilMeta?.right?.neutral_pupil_diameter_mm??3.6;
      eyeState.illumination=c.scene_illumination??0.5;
      eyeState.corneaReflect=c.cornea_reflection??1.0;
      eyeState.corneaRefract=c.cornea_refraction??1.0;
      eyeState.corneaIOR=c.cornea_ior??1.376;
      pupilSim.leftMm=eyeState.pupilLeftMm;pupilSim.rightMm=eyeState.pupilRightMm;
    }
    setShadowRelief(shadowRelief);
    setMode(mode);
    if(reference) notify();
    else home();
    size();
    if(raf){cancelAnimationFrame(raf);raf=0}
    draw(performance.now());
    return true;
  }
  function dispose(){
    if(disposed) return;
    disposed=true;generation++;
    listeners.abort();points.clear();
    if(raf) cancelAnimationFrame(raf);
    resize.disconnect();visible.disconnect();
    closeRig();release(model);model=null;
    shadow.geometry.dispose();shadow.material.dispose();
    renderer.dispose();canvas.remove();
  }
  // Run only on a temporary isolated review viewport, detached from mouse controls.
  function capture(sheetMode){
    if(!model || disposed || lost || document.hidden)throw Error('검수 이미지를 만들려면 작업실을 화면에 표시해 주세요.');
    const full=model.body,side=full?512:448,cols=full?2:4;
    const ids=full?['front','left','back','right']:['front','left45','left90','left135','back','right135','right90','right45'];
    const labels=full?['Front','L 90','Back','R 90']:['Front','L 45','L 90','L 135','Back','R 135','R 90','R 45'];
    const out=document.createElement('canvas');out.width=cols*side;out.height=side*2;
    const ctx=out.getContext('2d',{alpha:false});
    ctx.fillStyle='#e9ebee';ctx.fillRect(0,0,out.width,out.height);
    home();setMode(sheetMode);if(raf)cancelAnimationFrame(raf);raf=0;
    width=height=side;renderer.setSize(side*1.5,side*1.5,false);inFrame=true;
    pitch=0;magnify=full?1.16:1.305;moveY=.022;
    for(const [i,id] of ids.entries()){
      yaw=angles[id];draw(performance.now());
      const x=(i%cols)*side,y=Math.floor(i/cols)*side;
      ctx.drawImage(canvas,x,y,side,side);
      ctx.fillStyle='#363c43';ctx.font='bold 15px Arial';ctx.fillText(labels[i],x+14,y+side-12);
      ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.strokeRect(x,y,side,side);
    }
    return out.toDataURL('image/jpeg',.93).split(',')[1]
  }
  function closeRig(){rig?.dispose();rig=null}
  function openRig(data,onPick){
    closeRig();
    rig=attachRig(model,data,camera,canvas,schedule,onPick,point=>{
      cancel();model.root.updateMatrixWorld(true);
      const place=model.root.children[0].localToWorld(point.center.clone());
      magnify=limit(.65/(Math.max(.02,point.radius)*model.root.scale.x*2*fitZoom()),1,16);
      moveX=-place.x;moveY=-place.y;notify();schedule();
    });
    return rig;
  }
  return {load,home,view,setMode,setShadowRelief,toggleSpin,zoom,dispose,capture,openRig,closeRig,setEyeState,getEyeState,getEyeMeta,triggerBlink};
}
