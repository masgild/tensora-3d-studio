"""One bounded local job at a time. Work directories never come from a URL."""
import hashlib
import stat
import math
from contextlib import ExitStack
import os, io, json, time, re, uuid, sys, subprocess, threading, struct, signal, shutil
from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError

from engine.runtime import ROOT, GNM_HOME, MODELS, BODY, HEAD, GLR, GMR
JOBS = ROOT / "jobs"
SAMPLES = ROOT / "samples"
LOCK = threading.RLock()
LIMIT = 16 * 1024**2
VALID_ID = re.compile(r"[0-9a-f]{32}")
ALLOWED = ("front.png","side.png","model.glb","model.obj","base.glb","eye-before.glb","eye-config.json","eye-report.json","eye-refinement.npz")+tuple(f"view{i}.png" for i in range(1,8))
HEAD_SLOTS = (0,2,4,6)
PROFILE_SIDES = ('auto','2','6')
ALLOWED += tuple(f"head{i}.png" for i in HEAD_SLOTS)
DEFAULTS = {"views":[100,65,80,40,45,40,80,65],"nose":60,"jaw":50,"back":50,"texture":80}
def check_settings(options):
    if not isinstance(options,dict) or set(options)!=set(DEFAULTS) or not isinstance(options['views'],list) or len(options['views'])!=8 or options['views'][0]!=100:
        raise InputError("방향별 가중치를 확인해 주세요.")
    if not all(type(i) is int and 0<=i<=100 for i in [*options['views'],options['nose'],options['jaw'],options['back'],options['texture']]):
        raise InputError("가중치는 0~100 범위에서 설정해 주세요.")
    return options

active = None
process = None
records = {}
class InputError(ValueError): pass
class Busy(RuntimeError): pass

def normalize(blob):
    if not (0 < len(blob) <= LIMIT): raise InputError("사진 한 장의 용량은 16MB 이하여야 합니다.")
    try:
        with Image.open(io.BytesIO(blob),formats=("JPEG","PNG","WEBP")) as pic:
            w,h = pic.size
            if min(w,h)<192 or max(w,h)>10000 or w*h>26000000 or getattr(pic,"n_frames",1)>1:
                raise InputError("한 변이 192px 이상인 2,600만 화소 이하의 정지 사진을 사용해 주세요.")
            pic = ImageOps.exif_transpose(pic)
            pic.thumbnail((4096,4096),Image.Resampling.LANCZOS)
            if pic.has_transparency_data:
                layer=pic.convert('RGBA')
                white=Image.new('RGB',pic.size,'white')
                white.paste(layer,mask=layer.getchannel('A'))
                pic=white
            else: pic=pic.convert("RGB")
            pic.info.clear()
            return pic
    except InputError: raise
    except (OSError, SyntaxError, ValueError, EOFError, Image.DecompressionBombError, OverflowError,UnidentifiedImageError) as e:
        raise InputError("사진을 읽을 수 없습니다. JPG, PNG, WebP 파일을 확인해 주세요.") from e

def env(folder):
    tmp=folder/'tmp'
    tmp.mkdir(exist_ok=True)
    env={k:v for k,v in os.environ.items() if k.upper() in ('PATH','SYSTEMROOT','WINDIR','PROGRAMFILES','PROGRAMFILES(X86)','PROGRAMW6432','SYSTEMDRIVE','COMSPEC','USERPROFILE','HOMEDRIVE','HOMEPATH','LOCALAPPDATA','APPDATA','NUMBER_OF_PROCESSORS','PROCESSOR_ARCHITECTURE','PATHEXT','ALLUSERSPROFILE','PROGRAMDATA','LANG','LC_ALL')}
    env.update(TMP=str(tmp),TEMP=str(tmp),TMPDIR=str(tmp),GNM_HOME=str(GNM_HOME),
       GNM_CACHE_DIR=str(MODELS),GNM_PREDICTION_CACHE_DIR=str(MODELS/'prediction'),
       MPLCONFIGDIR=str(tmp/'mpl'),XDG_CACHE_HOME=str(tmp/'cache'),HF_HOME=str(tmp/'hf'),
       PYTHONUTF8='1',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',
       JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='6',
       OPENBLAS_NUM_THREADS='4',TF_CPP_MIN_LOG_LEVEL='2')
    return env

def _local(path, *, directory=False):
    """Only plain files and directories under the exact job or sample ID."""
    try:
        parts=path.relative_to(ROOT).parts
        if not parts or parts[0] not in ("jobs","samples") or ".." in parts:return False
        if len(parts)>1:
            if parts[0]=="jobs" and not VALID_ID.fullmatch(parts[1]):return False
            if parts[0]=="samples" and parts[1] not in ("face","body"):return False
        return plain_local(path,directory=directory)
    except (OSError,ValueError,RuntimeError):
        return False

def plain_local(path, *, directory=False):
    """Reject linked files and redirected components below the trusted Studio root."""
    try:
        parts=path.relative_to(ROOT).parts
        if not parts or ".." in parts:return False
        current=ROOT
        for i,part in enumerate(parts):
            current=current/part
            info=current.lstat()
            # Windows junctions and other reparse points can look like directories.
            if stat.S_ISLNK(info.st_mode) or getattr(info,"st_file_attributes",0)&stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return False
            if i<len(parts)-1 or directory:
                if not stat.S_ISDIR(info.st_mode):return False
            elif not stat.S_ISREG(info.st_mode) or info.st_nlink!=1:return False
        return current.resolve(strict=True)==path
    except (OSError,ValueError,RuntimeError):
        return False

def _checked_file(path):
    if not _local(path):raise ValueError("Invalid local file")
    return path

def persist(r):
    base=JOBS/r["id"]
    if not _local(base,directory=True):raise ValueError("Invalid job directory")
    target=base/"state.json"
    if os.path.lexists(target):_checked_file(target)
    # Use exclusive creation so a pre-existing link cannot receive a state write.
    tmp=base/("state-"+uuid.uuid4().hex+".tmp")
    with tmp.open("x",encoding="utf-8") as stream:
        json.dump(r,stream,ensure_ascii=False)
    tmp.replace(target)

def validate(base):
    stats=json.loads(_checked_file(base/"stats.json").read_text(encoding="utf-8-sig"))
    with _checked_file(base/'model.glb').open("rb") as stream:
        magic,v,n=struct.unpack("<4sII",stream.read(12))
        if magic!=b"glTF" or v!=2 or n!=os.fstat(stream.fileno()).st_size:raise ValueError("GLB invalid")
        ln,typ=struct.unpack("<II",stream.read(8))
        if typ!=0x4e4f534a or ln>8000000: raise ValueError("GLB header")
        doc=json.loads(stream.read(ln))
        if any("uri" in a for k in ("buffers","images") for a in doc.get(k,[])):raise ValueError("External data URI")
        if not doc.get("meshes"):raise ValueError("No mesh")
    if _checked_file(base/"model.obj").stat().st_size<100 or any(int(stats[k])<=0 for k in ("triangles","vertices")):raise ValueError("Missing mesh")
    result=dict(vertices=int(stats["vertices"]),triangles=int(stats["triangles"]),textured=bool(stats.get("textured")),note=str(stats.get("note") or "")[:200])
    if type(stats.get('chestApplied')) is bool:
        result['chestApplied']=stats['chestApplied']
    return result

def restore():
    JOBS.mkdir(exist_ok=True)
    if not _local(JOBS,directory=True):raise ValueError("Invalid jobs directory")
    for base in JOBS.iterdir():
        if not VALID_ID.fullmatch(base.name):continue
        try:
            state=_checked_file(base/"state.json")
            r=json.loads(state.read_text(encoding="utf-8"))
            if not isinstance(r,dict) or r.get("id")!=base.name or r.get("mode") not in ("face","body"):continue
            created=r.get("created")
            if type(created) not in (int,float) or not 0<=created<253402300800 or not math.isfinite(created):continue
            if r.get("status") not in ("running","done","failed","cancelled"):continue
            if r["status"]=="done":
                # Preserve the input history without offering a missing model for export.
                try:
                    stats=validate(base)
                    if not isinstance(r.get("stats"),dict):r["stats"]={}
                    r["stats"].update(stats)
                    r["compare"]=_local(base/"base.glb")
                except (OSError,ValueError,KeyError,TypeError,struct.error,AttributeError,RecursionError,OverflowError):
                    r.update(status="failed",compare=False,message="저장된 메시 파일을 확인할 수 없습니다. 다시 생성해 주세요.")
            if r["status"]=="running":
                r.update(status="failed",message="실행기가 종료되어 작업이 중단됐습니다. 다시 생성해 주세요.")
                persist(r)
            records[r['id']]=r
        except (ValueError,KeyError,OSError,RecursionError):pass

def demos():
    out={}
    for mode in ("face","body"):
        base=SAMPLES/mode
        try: out[mode]={"views":[i for i in range(1,8) if _local(base/f"view{i}.png")],"id":mode,"mode":mode,"status":"done","side":_local(base/'side.png'),"stats":validate(base)}
        except (ValueError,KeyError,OSError,struct.error):continue
        if mode=='face' and {2,4,6}.issubset(out[mode]['views']):
            info=json.loads(_checked_file(base/'stats.json').read_text(encoding='utf-8-sig'))
            if info.get('portrait') is True:
                out[mode].update(portrait=True,views=[2,4,6],identity=100,earDetail=True,profileSide='auto',auto=True)
                out[mode]['stats']['profileUsed']=info.get('profileUsed')
    return out

def snapshot():
    with LOCK:
        history=[v.copy() for v in sorted(records.values(),key=lambda x:x["created"],reverse=True)]
        return dict(jobs=history,active=active,demos=demos())

def file_for(key,name):
    if name not in ALLOWED or not isinstance(key,str):return
    with LOCK:
        if key in ("face","body"):
            if name.startswith("head"):return
            path=SAMPLES/key/name
        elif VALID_ID.fullmatch(key) and key in records:
            record=records[key]
            if record.get("id",key)!=key:return
            if (name.startswith("model.") or name=="base.glb") and record["status"]!="done":return
            path=JOBS/key/name
            if name.startswith("head"):
                if not record.get("combined"):return
                path=JOBS/key/"head"/("front.png" if name=="head0.png" else "view"+name[4:])
        else:return
        if _local(path):return path

def _reuse_fit(source,head,signature):
    # An older job may have been moved or replaced since restore().
    names=("fit.json","manifest.json","geometry.npz","source.png")
    try:
        if not all(_local(source/"fit"/k) for k in names):return False
        front=_checked_file(source/"front.png")
        if hashlib.sha256(front.read_bytes()).digest()!=signature:return False
        dest=head/"fit"
        dest.mkdir(exist_ok=True)
        if not _local(dest,directory=True):return False
        for k in names:
            with _checked_file(source/"fit"/k).open("rb") as src,(dest/k).open("xb") as out:
                shutil.copyfileobj(src,out)
        return True
    except (OSError,ValueError):return False

def create(mode,front,side,views=(),settings=None,auto=False,skin_fill=False,identity=None,ear_detail=False,profile_side=None,chest=None):
    global active
    portrait=mode=='portrait'
    if identity is None:identity=100 if portrait else 0
    if type(skin_fill) is not bool or (skin_fill and mode in ('face','portrait')):raise InputError('전신 피부 채우기 설정을 확인해 주세요.')
    combined=mode=="combined"
    if chest is not None and (mode not in ('body','combined') or type(chest) is not int or not 0<=chest<=100):
        raise InputError('전신의 가슴 입체 보정률은 0~100 사이의 정수로 설정해 주세요.')
    if profile_side is not None and (not (combined or portrait) or profile_side not in PROFILE_SIDES):
        raise InputError('전신+얼굴의 형상 기준 측면을 확인해 주세요.')
    if (type(identity) is not int or not 0<=identity<=100 or type(ear_detail) is not bool
            or (not (combined or portrait) and (identity or ear_detail))):
        raise InputError('전신+얼굴의 형상 반영률과 귀 설정을 확인해 주세요.')
    if portrait:
        if side or settings is not None or len(views) not in (0,3):
            raise InputError('정면과 선택한 얼굴 방향을 확인해 주세요.')
        lateral,back,right=views or (None,None,None)
        if ear_detail and not (lateral and right):
            raise InputError('귀 정밀 보정에는 양쪽 측면 사진이 필요합니다.')
        if (profile_side=='2' and not lateral) or (profile_side=='6' and not right):
            raise InputError('선택한 기준 측면 사진이 없습니다.')
        views=(None,lateral,None,back,None,right,None)
        mode='face'
    heads={}
    if combined:
        if side or settings is not None or len(views)!=11 or not all(views):
            raise InputError("전신 8장과 얼굴 4장을 모두 넣어 주세요.")
        for i,blob in zip(HEAD_SLOTS,views[7:]):
            frame=normalize(blob)
            if i:frame.thumbnail((2048,2048),Image.Resampling.LANCZOS)
            heads[i]=frame
        views=views[:7]
        mode="body"
    if mode not in ("face","body") or not front or (side and mode!="body"):raise InputError("입력 사진과 유형을 확인해 주세요.")
    with LOCK:
        if active:raise Busy("진행 중인 작업이 끝나면 다시 시도해 주세요.")
    if views and (side or len(views)!=7):raise InputError('사진 방향을 다시 확인해 주세요.')
    if mode=='body' and settings is not None:raise InputError('전신은 얼굴 가중치 설정을 사용하지 않습니다.')
    if not combined and len(front)+len(side or b'')+sum(len(blob) for blob in views if blob)>4*LIMIT:
        raise InputError('사진은 합계 64MB 이내로 넣어 주세요.')
    if settings is not None:check_settings(settings)
    required=[BODY] if mode=="body" or portrait else []
    if mode=="face" or combined:
        required.append(HEAD)
        for checkpoint in (GLR/'edge_xxs', GLR/'vit_large', GMR):
            required.extend([checkpoint/'metadata.json', checkpoint/'model.tflite'])
    if not all(p.is_file() for p in required):
        raise InputError("Missing local GNM models. Run python setup_models.py and restart Studio.")
    img=normalize(front)
    other=normalize(side) if side else None
    extras={}
    for i,blob in enumerate(views,1):
        if blob:
            frame=normalize(blob)
            frame.thumbnail((2048,2048),Image.Resampling.LANCZOS)
            extras[i]=frame
    with LOCK, ExitStack() as preparation:
        if active:raise Busy("진행 중인 작업이 끝나면 다시 시도해 주세요.")
        if not _local(JOBS,directory=True):raise InputError("Invalid jobs directory")
        if shutil.disk_usage(JOBS).free < 2*1024**3:raise InputError("결과 드라이브에 2GB 이상 여유 공간이 필요합니다.")
        key=uuid.uuid4().hex
        folder=JOBS/key
        folder.mkdir()
        # Only this new, unpublished job is eligible for rollback.
        directory_stat=folder.stat()
        def discard_unpublished():
            if _local(folder,directory=True) and os.path.samestat(directory_stat,folder.stat()):
                shutil.rmtree(folder)
        preparation.callback(discard_unpublished)
        img.save(folder/"front.png",compress_level=2)
        if other:other.save(folder/"side.png",compress_level=2)
        r={'id':key,'mode':mode,'status':'running','side':bool(other),'created':time.time(),'progress':2,'message':'입력 사진 준비 중'}
        if combined:
            (folder/'head').mkdir()
            for i,frame in heads.items():
                frame.save(folder/'head'/('front.png' if i==0 else f'view{i}.png'),compress_level=2)
            r.update(combined=True,headViews=list(HEAD_SLOTS))
        if combined or portrait:
            options=dict(identity=identity,earDetail=ear_detail,profileSide='auto' if profile_side is None else profile_side)
            if portrait:r['portrait']=True
            r.update(options)
            (folder/'portrait.json').write_text(json.dumps(options),encoding='utf-8')
            # Only the frontal solve is invariant under ear/shape changes. The
            # worker validates the cache manifest again before using the fit.
            head=folder/'head' if combined else folder
            signature=hashlib.sha256((head/'front.png').read_bytes()).digest()
            for prev in reversed(list(records.values())):
                if (not (prev.get('combined') or prev.get('portrait') or prev['mode']=='face')
                        or prev['status']!='done' or not VALID_ID.fullmatch(prev['id'])):continue
                old=JOBS/prev['id']
                if prev.get('combined'):old=old/'head'
                if _reuse_fit(old,head,signature):
                    if portrait:r['reused']=True
                    break
        if mode=='body':
            r['chest']=0 if chest is None else chest
            (folder/'chest.json').write_text(json.dumps({'percent':r['chest']}),encoding='utf-8')
            r['skinFill']=skin_fill
            if skin_fill:
                (folder/'skin-fill.json').write_text(json.dumps({'enabled':True}),encoding='utf-8')
        r['auto']=auto
        if auto:
            (folder/'auto.json').write_text(json.dumps({'enabled':True}),encoding='utf-8')
        if views:
            for i,frame in extras.items():frame.save(folder/f"view{i}.png",compress_level=2)
            r['views']=list(extras)
        if mode=="face" and not portrait:
            if extras:
                settings=check_settings(settings or DEFAULTS)
                (folder/'settings.json').write_text(json.dumps(settings),encoding='utf-8')
                r['settings']=settings
            key_input=hashlib.sha256((folder/'front.png').read_bytes()).digest()
            for prev in [*reversed(list(records.values())),{'mode':'face','status':'done','id':'face'}]:
                if prev['mode']!='face' or prev['status']!='done':continue
                base=(SAMPLES if prev['id']=='face' else JOBS)/prev['id']
                if _reuse_fit(base,folder,key_input):
                    r['reused']=True
                    break
        persist(r)
        records[key]=r
        active=key
        try:
            threading.Thread(target=run,args=(key,),daemon=True).start()
        except Exception:
            active=None
            records.pop(key,None)
            raise
        preparation.pop_all()
        return r.copy()

def stop_tree(p):
    if not p or p.poll() is not None:return
    if os.name=='nt':
        try:
            subprocess.run([str(Path(os.environ['SYSTEMROOT'])/'System32/taskkill.exe'),'/T','/F','/PID',str(p.pid)],
              timeout=10,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        except (OSError,subprocess.TimeoutExpired):pass
    else:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    if p.poll() is None:p.kill()

def cancel(key,timeout=False):
    with LOCK:
        if not active or key!=active:raise Busy("이미 종료된 작업입니다.")
        r=records[key]
        r.update(cancelled=True,message="작업 시간 초과" if timeout else "작업을 중지하는 중",timeout=timeout)
        p=process
    stop_tree(p)

def run(key):
    global active,process
    r=records[key];base=JOBS/key
    err="메시를 만들지 못했습니다. 사진의 구도와 배경을 확인해 주세요."
    success=False
    def expiry():
        try:cancel(key,True)
        except Busy:pass
    timer=threading.Timer(1200,expiry);timer.daemon=True
    try:
        with LOCK:
            if r.get('cancelled'):return
            if not _local(base,directory=True):raise ValueError('Invalid job directory')
            script=ROOT/'engine'/('combined.py' if r.get('combined') else 'portrait.py' if r.get('portrait') else r['mode']+'.py')
            opts=({'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {'start_new_session':True})
            process=subprocess.Popen([sys.executable,'-u',str(script),str(base)],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace',env=env(base),**opts)
            proc=process
        timer.start()
        with (base/'engine.log').open('x',encoding='utf-8') as log:
            for line in proc.stdout:
                # Do not store backend diagnostics, local paths, or tracebacks.
                if any(t in line for t in ('Traceback','/','\\')):continue
                if line.startswith(('PROGRESS ', 'ERROR ')) or re.fullmatch(r'[A-Za-z]+(?:Error|Exception)',line.strip()):
                    log.write(line[:240]);log.flush()
                msg=re.fullmatch(r'PROGRESS\s+(\d+)\s+(.+)',line.strip())
                if msg:
                    with LOCK:
                        if not r.get('cancelled'):
                            r.update(progress=min(99,max(r['progress'],int(msg[1]))),message=msg[2][:110])
                if line.startswith('ERROR '):err=line[6:].strip()[:160]
        if proc.wait()==0 and not r.get('cancelled'):
            data=validate(base)
            if (r.get('combined') or r.get('portrait')) and (r.get('identity') or r.get('earDetail')):
                report='portrait-report.json' if r.get('portrait') else 'body-views.json'
                shape=json.loads(_checked_file(base/report).read_bytes())['portraitShape']
                selected=shape['profile']['selected']
                if selected not in (None,2,6):raise ValueError('Invalid profile selection')
                data['profileUsed']=selected or 0
            r['compare']=_local(base/'base.glb')
            if r.get("auto"):
                from review import ratings
                r['autoReport']=ratings(json.loads(_checked_file(base/'auto-report.json').read_text('utf-8-sig')))
                if not r['compare'] or not r['autoReport']:raise ValueError("Missing auto report")
            success=True
    except Exception as exc:
        stop_tree(process)
        if _local(base,directory=True):
            try:
                with (base/'diagnostic.txt').open('x',encoding='utf-8') as stream:
                    stream.write(type(exc).__name__)
            except OSError:pass
    finally:
        timer.cancel()
        with LOCK:
            r.update(elapsed=round(time.time()-r['created'],1))
            if r.get("cancelled"):r.update(status='failed' if r.get("timeout") else 'cancelled',message="20분이 지나 작업을 중단했습니다." if r.get("timeout") else "생성을 취소했습니다.")
            elif success:r.update(status='done',progress=100,stats=data,message="메시 생성 완료")
            else:r.update(status='failed',message=err)
            active=process=None
            persist(r)
