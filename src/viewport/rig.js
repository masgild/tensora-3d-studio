import * as T from 'three';
// Decode only active morph deltas. Allocating all 735 targets on the GPU would exceed
// the WebGL texture array limit on many devices.
export function attachRig(model,data,camera,canvas,schedule,onPick,frame){
 const size=new DataView(data).getUint32(12,true);
 const doc=JSON.parse(new TextDecoder().decode(new Uint8Array(data,20,size)));
 const m=doc.extras.gnm, n=m.nativeCount, count=m.controlCount;
 const block=(i,C=Float32Array)=>{const v=doc.bufferViews[i];return new C(data,28+size+(v.byteOffset||0),v.byteLength/C.BYTES_PER_ELEMENT)};
 const attr=(i,C)=>block(doc.accessors[i].bufferView,C);
 const joints=doc.skins[0].joints.map(i=>doc.nodes[i]), names=doc.meshes[0].extras.targetNames;
 const angles=Array.from({length:count},()=>[0,0,0]),weights=Array(names.length).fill(0);
 const ctrl=block(m.controlWeights),groups=block(m.groups),dom=new Uint8Array(n);
 for(let k=1;k<count;k++)for(let i=0;i<n;i++)if(ctrl[k*n+i]>ctrl[dom[i]*n+i])dom[i]=k;
 const ranges=model.body?{torso:[0,3],neck:[4,4],right_arm:[8,10],right_palm:[11,31],left_arm:[32,34],left_palm:[35,55],right_leg:[56,57],right_foot:[58,59],left_leg:[60,61],left_foot:[62,63]}:{neck:[0,0],head:[1,3]};
 const has=(key,i)=>{
  const r=ranges[key];if(r)return dom[i]>=r[0]&&dom[i]<=r[1];
  if(key==='mouth')return ['upper_lip','lower_lip','teeth','tongue','mouth_sock','gums'].some(k=>has(k,i));
  return groups[m.groupNames.indexOf(key)*n+i]>.001;
 };
 const parts=[...new Set(['head','neck','eyes','left_eye','right_eye','nose_region','ears','mouth','upper_lip','lower_lip','teeth','tongue',...Object.keys(ranges),...m.groupNames])];
 const prims=doc.meshes.flatMap(x=>x.primitives),packs=new Map(),items=[];
 if(prims.length!==model.items.length)throw Error('모델이 변경되었습니다.');
 model.items.forEach(({mesh},i)=>{
  const g=mesh.geometry,p=prims[i],a=p.attributes,key=a.POSITION;
  if(!packs.has(key)){
   const mapBv=m.maps[key];
   const vcount=g.attributes.position.count;
   const ids=mapBv!=null?block(mapBv,Uint16Array):null;
   const slots=[0,1].filter(k=>a['JOINTS_'+k]!=null).map(k=>[attr(a['JOINTS_'+k],Uint8Array),attr(a['WEIGHTS_'+k])]);
   packs.set(key,{ids,slots,base:g.attributes.position.array.slice(),norm:g.attributes.normal.array.slice(),targets:p.targets,
    color:new T.BufferAttribute(new Float32Array(vcount),1),geoms:new Set()});
  }
  const pack=packs.get(key);
  if(pack.ids&&pack.ids.length!==g.attributes.position.count)throw Error('정점 순서가 일치하지 않습니다.');
  pack.geoms.add(g);items.push({mesh,g,pack,index:g.index});
 });
 for(const {g,pack} of items)g.setAttribute('rigHighlight',pack.color);
 const scene=model.root.children[0],lines=new T.BufferGeometry(),dots=new T.BufferGeometry();
 const sticks=new T.LineSegments(lines,new T.LineBasicMaterial({color:0x0586b5,depthTest:false,transparent:true,depthWrite:false}));
 const pivots=new T.Points(dots,new T.PointsMaterial({size:5,color:0x054362,depthTest:false,transparent:true,depthWrite:false}));
 for(const [i,o] of [sticks,pivots].entries()){o.visible=false;o.frustumCulled=false;o.renderOrder=10+i;scene.add(o)}
 let displayBones=false;const bones=(v)=>{displayBones=v;sticks.visible=pivots.visible=v&&!solo;schedule()};
 const baseBind=m.centers.map(v=>new T.Vector3(...v)),axes=m.axes.map(v=>new T.Vector3(...v).normalize());
 let rotation,translation,selected='',solo=false;
 function solve(){
  const local=angles.map(v=>new T.Quaternion().setFromEuler(new T.Euler(...v.map(T.MathUtils.degToRad))));
  const bind=baseBind.map(v=>v.clone()),direction=block(m.fittedJointIdentity);
  const idEnd=m.pupilTargetStart??weights.length;
  for(let j=m.expressionCount;j<idEnd;j++)if(weights[j]){
   for(let i=0;i<count;i++){
    const k=((j-m.expressionCount)*count+i)*3;
    bind[i].addScaledVector(new T.Vector3().fromArray(direction,k),weights[j]);
   }
  }
  const world=[],pos=[],points=[],edges=[];
  for(let i=0;i<count;i++){
   const p=m.parents[i];
   world[i]=local[i].clone();pos[i]=p<0?bind[i].clone():bind[i].clone().sub(bind[p]);
   if(p>=0){world[i].premultiply(world[p]);pos[i].applyQuaternion(world[p]).add(pos[p]);edges.push(...pos[p].toArray(),...pos[i].toArray())}
   points.push(...pos[i].toArray());
  }
  for(const [g,raw] of [[lines,edges],[dots,points]]){
   if(!g.attributes.position)g.setAttribute('position',new T.Float32BufferAttribute(raw,3));
   else {g.attributes.position.array.set(raw);g.attributes.position.needsUpdate=true}
  }
  const dq=m.control.map((c,d)=>{
   const q=world[c].clone(),k=m.driver[d];
   if(k>=0){
    const a=axes[c],b=local[k],dot=b.x*a.x+b.y*a.y+b.z*a.z;
    const rad=2*Math.atan2(dot,b.w),t=Math.atan2(Math.sin(rad),Math.cos(rad));
    q.multiply(new T.Quaternion().setFromAxisAngle(a,t*(m.fraction[d]-(k===c?1:0))));
   }
   return q.normalize();
  });
  rotation=dq.map((q,i)=>{const p=m.parents[i];return (p<0?q:dq[p].clone().invert().multiply(q)).toArray()});
  translation=m.control.map((c,i)=>{const p=m.parents[i];return (p<0?pos[c]:pos[c].clone().sub(pos[m.control[p]]).applyQuaternion(dq[p].clone().invert())).toArray()});
  return dq.map((q,i)=>{
   const c=m.control[i],off=pos[c].clone().sub(bind[c].clone().applyQuaternion(q));
   return new T.Matrix4().makeRotationFromQuaternion(q).setPosition(off).elements;
  });
 }
 function deform(){
  const mats=solve();
  for(const p of packs.values()){
   const base=p.base.slice(),normal=p.norm,xyz=new Float32Array(base.length),out=new Float32Array(normal.length);
   weights.forEach((v,i)=>{
    if(!v)return;
    const a=doc.accessors[p.targets[i].POSITION],s=a.sparse;
    if(s){
     const ids=block(s.indices.bufferView,Uint16Array),values=block(s.values.bufferView);
     for(let k=0;k<ids.length;k++)for(let j=0;j<3;j++)base[ids[k]*3+j]+=v*values[k*3+j];
    }else{const values=block(a.bufferView);for(let j=0;j<base.length;j++)base[j]+=v*values[j]}
   });
   for(const [ji,wt] of p.slots)for(let j=0;j<ji.length;j++){
    const v=wt[j];if(!v)continue;
    const b=mats[ji[j]],i=(j>>2)*3;
    for(let k=0;k<3;k++){
     xyz[i+k]+=v*(base[i]*b[k]+base[i+1]*b[k+4]+base[i+2]*b[k+8]+b[k+12]);
     out[i+k]+=v*(normal[i]*b[k]+normal[i+1]*b[k+4]+normal[i+2]*b[k+8]);
    }
   }
   for(const g of p.geoms){
    const a=g.attributes;
    a.position.array.set(xyz);a.normal.array.set(out);a.position.needsUpdate=a.normal.needsUpdate=true;
    g.boundingSphere=g.boundingBox=null;
   }
  }
  schedule();
 }
 function select(key='',only=false){
  selected=key;solo=only&&!!key;bones(displayBones);
  for(const p of packs.values()){
   if(!p.ids){p.color.array.fill(0);p.color.needsUpdate=true;continue}
   for(let j=0;j<p.ids.length;j++)p.color.array[j]=key&&has(key,p.ids[j])?1:0;
   p.color.needsUpdate=true;
  }
  for(const {g,index,pack} of items){
   if(!solo){g.setIndex(index);g.setDrawRange(0,Infinity);continue}
   const a=index.array,c=pack.color.array,out=[];
   for(let j=0;j<a.length;j+=3)if(c[a[j]]+c[a[j+1]]+c[a[j+2]]>=2)out.push(a[j],a[j+1],a[j+2]);
   if(!g.userData.rigIndex)g.userData.rigIndex=new T.BufferAttribute(new a.constructor(a.length),1);
   const scratch=g.userData.rigIndex;scratch.array.set(out);scratch.needsUpdate=true;
   g.setIndex(scratch);g.setDrawRange(0,out.length);
  }
  if(solo)for(const p of packs.values()){p.color.array.fill(0);p.color.needsUpdate=true}
  schedule();
 }
 function focus(){
  const box=new T.Box3(),point=new T.Vector3();
  for(const p of packs.values()){
   if(!p.ids)continue;
   const a=p.geoms.values().next().value.attributes.position;
   for(let i=0;i<p.ids.length;i++)if(!selected||has(selected,p.ids[i]))box.expandByPoint(point.fromBufferAttribute(a,i));
  }
  if(!box.isEmpty())frame(box.getBoundingSphere(new T.Sphere()));
 }
 const abort=new AbortController(),listen=(ev,fn)=>canvas.addEventListener(ev,fn,{signal:abort.signal});
 let start;
 listen('pointerdown',e=>{start=e.isPrimary&&e.button===0&&!e.shiftKey&&!e.ctrlKey?[e.clientX,e.clientY]:null});
 listen('pointercancel',()=>start=null);
 listen('pointermove',e=>{if(start&&Math.hypot(e.clientX-start[0],e.clientY-start[1])>4)start=null});
 listen('pointerup',e=>{
  if(!start||!e.isPrimary)return;start=null;
  const r=canvas.getBoundingClientRect(),cast=new T.Raycaster();
  cast.setFromCamera({x:2*(e.clientX-r.left)/r.width-1,y:1-2*(e.clientY-r.top)/r.height},camera);
  const hit=cast.intersectObjects(items.filter(t=>t.pack.ids).map(t=>t.mesh).filter(x=>x.visible),false)[0];
  if(!hit)return;
  const idx=items.find(t=>t.mesh===hit.object).pack.ids[hit.face.a],joint=dom[idx];
  const key=['left_eye','right_eye','upper_lip','lower_lip','tongue','teeth','ears','nose_region','chin_region','mouth','head'].find(k=>has(k,idx))||
   Object.keys(ranges).find(k=>has(k,idx))||'skin';
  onPick(key,joint);
 });
 solve();
 return {parts,names,joints:joints.slice(0,count).map(x=>x.name),jointCount:joints.length,exprCount:m.expressionCount,
  pupilStart:m.pupilTargetStart??-1,pupilNames:m.pupilTargetNames??[],
  eyelidStart:m.eyelidTargetStart??-1,eyelidNames:m.eyelidTargetNames??[],angles,weights,select,focus,bones,deform,
  state:()=>({rotation,translation,weights}),dispose(){
   abort.abort();select();
   for(const p of packs.values())for(const g of p.geoms){
    g.attributes.position.array.set(p.base);g.attributes.normal.array.set(p.norm);g.attributes.position.needsUpdate=g.attributes.normal.needsUpdate=true;
    g.boundingSphere=g.boundingBox=null;
   }
   for(const o of [sticks,pivots]){scene.remove(o);o.geometry.dispose();o.material.dispose()}
  }};
}