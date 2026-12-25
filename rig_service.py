"""Local-only rig package. Rebuild disposable assets from completed meshes, never change the source job."""
import json, tempfile, threading, shutil, struct
from engine import rig_delivery
from pathlib import Path
import pipeline as pipe

lock=threading.Lock()
cache=None

def materialize(key,variant):
    global cache
    src=pipe.file_for(key,variant+'.glb')
    if src is None:return None
    mode=key if key in ('face','body') else pipe.records[key]['mode']
    stamp=(key,variant,src.stat().st_size,src.stat().st_mtime_ns)
    if cache and cache[0]==stamp:return cache[2]
    from engine.rig import build
    tmp=pipe.ROOT/'tmp'
    if not pipe.plain_local(tmp,directory=True):raise pipe.InputError('내보내기 위치를 확인해 주세요.')
    if shutil.disk_usage(tmp).free < 600*1024**2:raise pipe.InputError('리깅 저장에 600MB 이상의 여유 공간이 필요합니다.')
    folder=tempfile.TemporaryDirectory(prefix='rig-',dir=tmp)
    try:
        path=Path(folder.name)/'rig.glb'
        build(src,path,mode,include_wrinkles=False)
    except Exception:
        folder.cleanup()
        raise
    if cache:cache[1].cleanup()
    cache=(stamp,folder,path)
    return path

def materialize_wrinkle_rig(src_rig_glb):
    wrinkle_dir=src_rig_glb.parent/'wrinkle_rig'
    blend_path=wrinkle_dir/'head_wrinkle_rig.blend'
    manifest_path=wrinkle_dir/'manifest.json'
    if blend_path.is_file() and manifest_path.is_file():
        return wrinkle_dir
    tmp=pipe.ROOT/'tmp'
    if shutil.disk_usage(tmp).free < 600*1024**2:
        raise pipe.InputError('주름 리깅 저장에 600MB 이상의 여유 공간이 필요합니다.')
    from engine.rig import build_face_wrinkle_rig
    try:
        build_face_wrinkle_rig(src_rig_glb, wrinkle_dir)
    except RuntimeError as exc:
        raise pipe.InputError(f'Blender 얼굴 주름 리깅 생성에 실패했습니다: {exc}') from exc
    return wrinkle_dir

def package(handler,key,variant,action,body):
    if not lock.acquire(blocking=False):raise pipe.Busy('리깅 준비 중입니다. 잠시 후 다시 시도해 주세요.')
    try:
        if action=='preview' and body:return handler.error(400)
        src=materialize(key,variant)
        if not src:return handler.error(404)
        if action=='preview':return handler.file(src)
        with src.open('rb') as fp:
            doc, origin = rig_delivery.read_header(fp)
            changed = None
            if body:
                try:
                    state=json.loads(body)
                    allowed=lambda a,k,is_q: (type(a)==list and len(a)==k and all(type(x) in (float,int) and -4<=x<=4 for x in a)
                       and (not is_q or abs(sum(x*x for x in a)-1)<1e-4))
                    q=state['rotation'];v=state['weights'];joints=doc['skins'][0]['joints']
                    if not (type(q)==list and len(q)==len(joints) and all(allowed(row,4,True) for row in q)
                            and allowed(v,len(doc['meshes'][0]['weights']),False)):raise ValueError
                except (ValueError,KeyError,TypeError,OverflowError,RecursionError):
                    return handler.error(400,'포즈 또는 표정 값이 잘못되었습니다.')
                t=state.get('translation')
                if t is not None:
                    if type(t)!=list or len(t)!=len(joints) or not all(allowed(row,3,False) for row in t):return handler.error(400)
                    for node,tr in zip(joints,t):doc['nodes'][node]['translation']=tr
                for node,quat in zip(joints,q):doc['nodes'][node]['rotation']=quat
                for mesh in doc['meshes']:mesh['weights']=v
                md=doc['extras']['gnm']
                id_end=md.get('pupilTargetStart',len(v))
                shape=v[md['expressionCount']:id_end]
                if any(shape):
                    import numpy as np
                    basis_id = md['jointIdentity'] if md['mode']=='face' else md['fittedJointIdentity']
                    buf=doc['bufferViews'][basis_id]
                    fp.seek(origin+buf['byteOffset'])
                    basis=np.frombuffer(fp.read(buf['byteLength']),'<f4').reshape(len(shape),-1)
                    delta=(np.asarray(shape)@basis).reshape(-1,3)
                    centers=np.array(md['centers'])+delta
                    inv=np.tile(np.eye(4,dtype='<f4'),(len(joints),1,1))
                    inv[:,3,:3]=-centers[md['control']]
                    changed=inv.tobytes()
            mode = doc['extras']['gnm']['mode']
            chunks = rig_delivery.portable_chunks(fp, doc, origin, changed)
            result = rig_delivery.deliver(key, variant, action, mode, chunks)
            if result is None:return handler.error(404)
            if mode=='face':
                blend_dest, wrinkle_zip = rig_delivery.wrinkle_targets(result)
                wrinkle_dir = None
                if action=='export' and not (blend_dest.exists() and wrinkle_zip.exists()):
                    wrinkle_dir = materialize_wrinkle_rig(src)
                wrinkle_info = rig_delivery.deliver_wrinkle_rig(result, wrinkle_dir, action)
                if wrinkle_info is None:return handler.error(404)
                result['wrinkleRig'] = wrinkle_info
            if action=='reveal':handler.server.reveal_exports()
            return handler.reply(200,result)
    except (KeyError, IndexError, struct.error, ValueError) as exc:
        if isinstance(exc, pipe.InputError):
            raise
        raise pipe.InputError('리깅 파일의 구조를 확인해 주세요.') from exc
    finally:lock.release()
