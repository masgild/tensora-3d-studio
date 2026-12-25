import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { bakeAmbient } from './ambient.js';
import { describe, prepare, display } from './finish.js';

export const angles=Object.freeze({front:0,three:.505,left:-Math.PI/2,right:Math.PI/2,back:Math.PI,
  left45:-Math.PI/4,left90:-Math.PI/2,left135:-Math.PI*.75,
  right45:Math.PI/4,right90:Math.PI/2,right135:Math.PI*.75});
export const framing=(shape,aspect)=>Math.min(shape.body?.84:.76,.895*aspect/shape.extent);
export function release(model){
  if(!model) return;
  const resources = new Set(), images = new Set();
  for(const item of model.items) {
    resources.add(item.mesh.geometry);
    for(const m of [item.original,item.clay,item.texture,item.wire?.material]) {
      if(!m) continue;
      resources.add(m);
      for(const value of Object.values(m)) if(value?.isTexture) {
        resources.add(value); images.add(value.image);
      }
    }
  }
  for(const r of resources) r.dispose();
  for(const img of images) img?.close?.();
}
export async function decode(buffer,mode,anisotropy=1,reference=null) {
  const manager = new T.LoadingManager();
  manager.setURLModifier(url=>{
    if(!url.startsWith('blob:')) throw Error('External resources disabled');
    return url;
  });
  // GNM jobs only produce GLB 2.0 with a single embedded BIN payload.
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength<28) throw Error('Invalid model');
  const d=new DataView(buffer);
  if (d.getUint32(0,true)!==0x46546c67 || d.getUint32(4,true)!==2 ||
      d.getUint32(8,true)!==buffer.byteLength || d.getUint32(16,true)!==0x4e4f534a) throw Error('Invalid GLB');
  const json=JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,20,d.getUint32(12,true))));
  if ([...(json.images||[]),...(json.buffers||[])].some(r=>'uri' in r)) throw Error('Packed GLB required');
  const {scene}=await new GLTFLoader(manager).parseAsync(buffer,'');
  const items=[];
  scene.traverse(o=>{if(o.isMesh) items.push(describe(o))});
  const body=mode==='body', root=new T.Group(), rotation=new T.Matrix3();
  const model={root,items,rotation,body,eyeMeta:json.extras?.eyeRefinement||null};
  try {
    const box=new T.Box3().setFromObject(scene,true), size=box.getSize(new T.Vector3());
    if (!items.length || !Number.isFinite(size.y) || size.y<=0) throw Error('Model has no surface');
    // A/B comparisons must share the original registration as well as the camera.
    // Re-centering each nose or jaw correction would introduce spurious movement.
    model.frame = reference?.body===body ? reference : {
      body, center:box.getCenter(new T.Vector3()), height:size.y,
      extent:Math.max(size.x,size.z) / size.y
    };
    model.extent=model.frame.extent;
    root.add(scene);
    scene.position.sub(model.frame.center);
    root.scale.setScalar(1/model.frame.height);
    root.updateMatrixWorld(true);
    bakeAmbient(items.filter(i=>!i.cornea&&!i.tear&&!i.eyelash),body);
    for(const item of items) {
      prepare(item,rotation,anisotropy);
      display(item,'clay');
    }
    return model;
  } catch(err) {
    release(model);
    throw err;
  }
}
