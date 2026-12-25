"""GNM 4 native-index transfer to a fitted Studio GLB. No position matching."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import numpy as np

if __package__:
    from .runtime import SHAPES as MODELS
else:
    from runtime import SHAPES as MODELS

DEFAULT_BLENDER_BIN = Path(
    "/home/acoin/Desktop/project/fdwh-2/firstdatewithher/godot-mercer/.bin/blender-4.3.2-linux-x64/blender"
)


def _blender_version(binary: Path) -> tuple[int, int, int] | None:
    try:
        out = subprocess.check_output(
            [str(binary), "--version"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"Blender\s+(\d+)\.(\d+)\.(\d+)", out)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def find_blender_bin(blender_bin: Path | str | None = None) -> Path:
    """Discover a Blender >= 4.3.0 executable.

    Search order: explicit ``blender_bin`` -> ``BLENDER_BIN`` env ->
    ``shutil.which("blender")`` (verifying version >= (4, 3, 0)) ->
    ``DEFAULT_BLENDER_BIN``.
    """
    candidates: list[tuple[str, Path]] = []
    if blender_bin is not None:
        candidates.append(("explicit blender_bin", Path(blender_bin)))
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin:
        candidates.append(("BLENDER_BIN", Path(env_bin)))
    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(("PATH blender", Path(which_bin)))
    candidates.append(("default Blender 4.3.2", DEFAULT_BLENDER_BIN))

    rejected: list[str] = []
    for label, cand in candidates:
        if not cand.exists():
            rejected.append(f"{label}: {cand} (not found)")
            continue
        ver = _blender_version(cand)
        if ver is not None and ver >= (4, 3, 0):
            return cand
        rejected.append(f"{label}: {cand} (version={ver})")
    raise RuntimeError(
        "No Blender >= 4.3.0 executable found; checked: " + "; ".join(rejected)
    )

def require(test,msg='GNM topology mismatch'):
    if not test:raise ValueError(msg)

class Pack:
    def __init__(self,src):
        raw=src.read_bytes()
        magic,version,length,size,kind=struct.unpack_from('<4sIII4s',raw)
        require(magic==b'glTF' and version==2 and length==len(raw) and kind==b'JSON')
        self.doc=json.loads(raw[20:20+size])
        self.data=bytearray(raw[size+28:])
        require(len(self.doc['buffers'])==1 and not any('uri' in x for k in ['images','buffers'] for x in self.doc.get(k,[])))
    def read(self,i):
        a=self.doc['accessors'][i]
        v=self.doc['bufferViews'][a['bufferView']]
        require(not v.get('byteStride'))
        off=v.get('byteOffset',0)+a.get('byteOffset',0)
        n=3 if a['type']=='VEC3' else 1
        return np.frombuffer(self.data,{5126:'<f4',5125:'<u4',5123:'<u2'}[a['componentType']],a['count']*n,off).copy().reshape(-1,n)
    def block(self,a,target=None):
        data=self.data
        data.extend(bytes(-len(data)%4))
        v=dict(buffer=0,byteOffset=len(data),byteLength=a.nbytes)
        if target:v['target']=target
        self.doc['bufferViews'].append(v)
        data.extend(a.tobytes())
        return len(self.doc['bufferViews'])-1
    def attr(self,a,kind,comp=5126,vertex=True,morph=False):
        desc=dict(type=kind,componentType=comp,count=len(a))
        if morph:
            used=np.flatnonzero(a.any(1))
            desc.update(min=a.min(0).tolist(),max=a.max(0).tolist())
            if not len(used):
                # glTF initializes a missing view with zeroes. Blender also accepts a single zero entry.
                used=np.array([0])
            if len(used)*14 < a.nbytes:
                desc['sparse']=dict(count=len(used),
                    indices=dict(bufferView=self.block(used.astype('<u2')),componentType=5123),
                    values=dict(bufferView=self.block(a[used])))
        if 'sparse' not in desc:desc['bufferView']=self.block(a,34962 if vertex else None)
        self.doc['accessors'].append(desc)
        return len(self.doc['accessors'])-1
    def save(self,dst):
        self.data.extend(bytes(-len(self.data)%4))
        self.doc['buffers'][0]['byteLength']=len(self.data)
        h=json.dumps(self.doc,separators=(',',':'),allow_nan=False).encode()
        h+=b' '*(-len(h)%4)
        with dst.open('xb') as f:
            f.write(struct.pack('<4sIII4s',b'glTF',2,len(h)+28+len(self.data),len(h),b'JSON'))
            f.write(h);f.write(struct.pack('<I4s',len(self.data),b'BIN\0'));f.write(self.data)

def sections(mode,tri,g):
    if mode=='body':
        zones=np.zeros(len(tri),int)
        for i,k in enumerate(['eye_interiors','irises','pupils','lip','eye_exteriors'],1):
            mask=(g['upper_lip']|g['lower_lip']) if k=='lip' else g[k]
            zones[mask[tri].sum(1)>=2]=i
        return [tri[zones==i] for i in range(6)]
    a,b,c=[g[k][tri].all(1) for k in ('skin','eye_interiors','eye_exteriors')]
    return [tri[k] for k in [a,b,c,~(a|b|c)]]

def _is_ocular_aux(mesh):
    return bool(mesh.get('extras', {}).get('ocularAuxiliary'))

def correspondence(pack,mode,ref,groups):
    primitives=[p for m in pack.doc['meshes'] if not _is_ocular_aux(m) for p in m['primitives']]
    parts=sections(mode,ref['triangles'],groups)
    require(len(primitives)==len(parts))
    maps={}
    full=np.full_like(ref['template_vertex_positions'],np.nan)
    for prim,native in zip(primitives,parts):
        key=prim['attributes']['POSITION']
        pos=pack.read(key)
        ids=pack.read(prim['indices']).reshape(-1,3)
        require(ids.shape==native.shape)
        remap=maps.setdefault(key,np.full(len(pos),-1,np.int32))
        remap[ids]=native
        full[native]=pos[ids]
    require(np.isfinite(full).all())
    for prim,native in zip(primitives,parts):
        key=prim['attributes']['POSITION']
        remap=maps[key]
        require(np.all(remap>=0) and len(remap)<65536)
        require(np.array_equal(remap[pack.read(prim['indices']).reshape(-1,3)],native))
        require(np.allclose(full[remap],pack.read(key),atol=1e-6))
    return full,maps

def skeleton(pack,ref,vertices,mode,eye_centers=None):
    doc=pack.doc
    weights=ref['skinning_weights']
    joints=ref['template_joint_positions']
    template=ref['template_vertex_positions']
    parents=ref['joint_parent_indices']
    names=ref['joint_names'].tolist()
    count=len(names)
    if mode=='body':
        names,skin,control,driver,frac=[ref['deformation_rig/'+k] for k in ('joint_names','skinning_weights','control_joint_indices','twist_driver_indices','twist_fractions')]
        names=names.tolist()
    else:
        skin=weights;control=np.arange(count);driver=np.full(count,-1);frac=np.zeros(count)
    require(np.array_equal(control[:count],np.arange(count)) and np.allclose(skin.sum(0),1,atol=1e-5))
    # GNM joint regression with a local rigid residual for the A -> T change of basis.
    reg=ref['joint_regressor']
    centers=reg@vertices
    residual=joints-reg@template
    rotations=[]
    for i,w in enumerate(weights):
        keep=w>.025
        if keep.sum()<4:rotations.append(rotations[parents[i]] if parents[i]>=0 else np.eye(3));continue
        a,b=template[keep],vertices[keep];wt=w[keep,None]
        a=a-(a*wt).sum(0)/wt.sum();b=b-(b*wt).sum(0)/wt.sum()
        u,_,vt=np.linalg.svd((b*wt).T@a)
        rotations.append(u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt)
    rotations=np.array(rotations,dtype='f')
    centers+=np.einsum('ijk,ik->ij',rotations,residual)
    if eye_centers:
        jnames_ctrl=ref['joint_names'].tolist()
        for ename,pos_m in eye_centers.items():
            if ename in jnames_ctrl:
                centers[jnames_ctrl.index(ename)]=np.asarray(pos_m,dtype=np.float64)
    require(np.isfinite(centers).all())
    orientations=rotations@ref['bone_aligned_template_joint_orientations']
    jointpos=centers[control]
    par=[int(p) for p in parents]+control[count:].tolist()
    nodes=doc['nodes'];base=len(nodes)
    for node in nodes:
        if 'mesh' in node:node['skin']=0
    for i,(name,parent) in enumerate(zip(names,par)):
        local=jointpos[i]-(jointpos[parent] if parent>=0 else 0.)
        nodes.append(dict(name=name,translation=local.tolist()))
        if parent>=0:nodes[base+parent].setdefault('children',[]).append(base+i)
        else:doc['scenes'][doc.get('scene',0)]['nodes'].append(base+i)
    inv=np.tile(np.eye(4,dtype='<f4'),(len(names),1,1))
    inv[:,3,:3]=-jointpos
    doc['skins']=[dict(name='GNM v4',joints=list(range(base,len(nodes))),skeleton=base,inverseBindMatrices=pack.attr(inv,'MAT4',vertex=False))]
    meta=dict(version=1,mode=mode,controlCount=count,parents=par,control=control.tolist(),driver=driver.tolist(),fraction=frac.tolist(),
              centers=centers.tolist(),axes=orientations[:,:,2].tolist(),orientation=orientations.tolist(),
              controlWeights=pack.block(weights.astype('<f4')),jointIdentity=pack.block(ref['joint_identity_basis'].astype('<f4')))
    if 'pose_correctives_regressor' in ref:meta['poseCorrectives']=pack.block(ref['pose_correctives_regressor'].astype('<f4'))
    return meta,skin,rotations

def build_face_wrinkle_rig(
    rig_glb: Path | str,
    out_dir: Path | str,
    *,
    blender_bin: Path | str | None = None,
    render_validation: bool = False,
) -> dict:
    """Build the production Blender 4.3.2 wrinkle rig bundle from a rigged face GLB."""
    rig_path = Path(rig_glb)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    blender = find_blender_bin(blender_bin)

    if __package__:
        from . import arkit_rig
        from . import face_wrinkles
        from . import blender_wrinkle_rig
    else:
        import arkit_rig
        import face_wrinkles
        import blender_wrinkle_rig

    arkit_deltas, psd_deltas, anat_info = arkit_rig.solve_anatomical_arkit_and_psd(
        rig_glb=rig_path,
        cache_path=out_path / "arkit_pca_weights.npz",
    )
    arkit_bundle = arkit_rig.save_arkit_bundle(
        out_path / "arkit_bundle.npz",
        arkit_deltas,
        rig_glb=rig_path,
        psd_deltas=psd_deltas,
    )
    bundle_info = face_wrinkles.generate_wrinkle_bundle(
        rig_path,
        out_path,
        arkit_deltas=arkit_deltas,
        psd_deltas=psd_deltas,
        nasolabial_trajectories=anat_info["nasolabial"],
    )
    blend_path = blender_wrinkle_rig.build_blend_asset(
        rig_path,
        out_path,
        out_path / "head_wrinkle_rig.blend",
        blender_bin=blender,
    )
    result = {
        "rig_glb": str(rig_path),
        "out_dir": str(out_path),
        "arkit_bundle": str(arkit_bundle),
        "blend_path": str(blend_path),
        "blender_bin": str(blender),
        "bundle": bundle_info,
    }
    if render_validation:
        result["validation"] = blender_wrinkle_rig.render_validation_suite(
            blend_path,
            out_path,
            blender_bin=blender,
        )
    return result


def build(
    src,
    dst,
    mode,
    *,
    wrinkle_out=None,
    include_wrinkles=None,
    render_validation=False,
    blender_bin=None,
):
    require(mode in ('face','body'))
    if wrinkle_out is not None:
        require(mode=='face', 'Wrinkle rig is supported for face mode only')
        require(include_wrinkles is not False, 'Cannot specify wrinkle_out when include_wrinkles=False')
        include_wrinkles=True
    elif include_wrinkles is None:
        include_wrinkles=(mode=='face')
    elif include_wrinkles:
        require(mode=='face', 'Wrinkle rig is supported for face mode only')
    src=Path(src)
    dst=Path(dst)
    pack=Pack(src)
    eye_ref_path = src.parent / 'eye-refinement.npz'
    eye_ref = np.load(eye_ref_path, allow_pickle=False) if (mode == 'face' and eye_ref_path.is_file() and src.name == 'model.glb') else None
    try:
      with np.load(MODELS/('gnm_'+('head' if mode=='face' else mode)+'.npz'),allow_pickle=False) as ref:
        group_names=ref['vertex_group_names'].tolist()
        group=ref['vertex_groups'].astype('<f4')
        g=dict(zip(group_names,group>.5))
        full,maps=correspondence(pack,mode,ref,g)
        eye_centers=None
        if eye_ref is not None and 'left_eye_center_m' in eye_ref and 'right_eye_center_m' in eye_ref:
            eye_centers={'left_eye':eye_ref['left_eye_center_m'],'right_eye':eye_ref['right_eye_center_m']}
        meta,skin,rot=skeleton(pack,ref,full,mode,eye_centers=eye_centers)
        expr=ref['expression_names'].tolist()
        names=expr+ref['identity_names'].tolist()
        pupil_names=[]
        pupil_deltas=[]
        eyelid_names=[]
        eyelid_deltas=[]
        if eye_ref is not None:
            for pname in ('eyePupilDilateLeft','eyePupilConstrictLeft','eyePupilDilateRight','eyePupilConstrictRight'):
                k='pupil_'+pname
                if k in eye_ref:
                    pupil_names.append(pname)
                    pupil_deltas.append(eye_ref[k].astype('<f4'))
            if 'eyelid_target_names' in eye_ref:
                for ename in eye_ref['eyelid_target_names'].tolist():
                    k='eyelid_'+str(ename)
                    if k in eye_ref:
                        eyelid_names.append(str(ename))
                        eyelid_deltas.append(eye_ref[k].astype('<f4'))
        if pupil_names:
            meta['pupilTargetStart']=len(names)
            meta['pupilTargetNames']=list(pupil_names)
            names=names+pupil_names
        if eyelid_names:
            meta['eyelidTargetStart']=len(names)
            meta['eyelidTargetNames']=list(eyelid_names)
            names=names+eyelid_names
        require(len(set(names))==len(names))
        meta.update(groupNames=group_names,groups=pack.block(group),nativeCount=len(full),expressionCount=len(expr),
                    parts=ref['mesh_component_names'].tolist(),maps={})
        sets={}
        for key,remap in maps.items():
            meta['maps'][key]=pack.block(remap.astype('<u2'))
            w=skin[:,remap].T
            ix=np.argsort(-w,axis=1,kind='stable')
            require(np.all(np.take_along_axis(w,ix[:,8:],axis=1)==0))
            attrs={};targets=[]
            for a in range(0,8,4):
                if a>=w.shape[1] or not np.any(np.take_along_axis(w,ix[:,a:a+4],axis=1)):break
                ji=ix[:,a:a+4]
                values=np.take_along_axis(w,ji,axis=1)
                attrs['JOINTS_'+str(a//4)]=pack.attr(np.where(values>0,ji,0).astype('u1'),'VEC4',5121)
                attrs['WEIGHTS_'+str(a//4)]=pack.attr(values.astype('<f4'),'VEC4')
            sets[key]=attrs,targets
        # Auxiliary ocular meshes (Eyelashes, TearMeniscus): skin to head joint & bind barycentrically
        aux_sets={}
        aux_mesh_indices=[]
        head_joint_idx=ref['joint_names'].tolist().index('head')
        head_tris=ref['triangles']
        for mi,m in enumerate(pack.doc['meshes']):
            aux_name=m.get('extras',{}).get('ocularAuxiliary')
            if not aux_name:continue
            aux_mesh_indices.append(mi)
            p0=m['primitives'][0]
            pos_key=p0['attributes']['POSITION']
            vcount=pack.doc['accessors'][pos_key]['count']
            pt_k=f'aux_{aux_name}_parent_tris'
            bc_k=f'aux_{aux_name}_bary_coords'
            if eye_ref is not None and pt_k in eye_ref and bc_k in eye_ref and len(eye_ref[pt_k])==vcount:
                p_tris=head_tris[eye_ref[pt_k].astype(np.int32)]
                b_w=eye_ref[bc_k].astype(np.float32)
                # Transfer exact barycentric skinning weights from supporting eyelid triangle!
                w_tri=(b_w[:,0:1]*skin[:,p_tris[:,0]].T+b_w[:,1:2]*skin[:,p_tris[:,1]].T+b_w[:,2:3]*skin[:,p_tris[:,2]].T)
                w_sum=np.maximum(w_tri.sum(axis=1,keepdims=True),1e-8)
                w_tri=w_tri/w_sum
                ix_a=np.argsort(-w_tri,axis=1,kind='stable')[:,:4]
                wt_a=np.take_along_axis(w_tri,ix_a,axis=1).astype('<f4')
                ji_a=np.where(wt_a>0,ix_a,0).astype('u1')
                a_attrs={'JOINTS_0':pack.attr(ji_a,'VEC4',5121),'WEIGHTS_0':pack.attr(wt_a,'VEC4')}
            else:
                p_tris=None;b_w=None
                ji=np.zeros((vcount,4),dtype='u1');ji[:,0]=head_joint_idx
                wt=np.zeros((vcount,4),dtype='<f4');wt[:,0]=1.0
                a_attrs={'JOINTS_0':pack.attr(ji,'VEC4',5121),'WEIGHTS_0':pack.attr(wt,'VEC4')}
            aux_sets[pos_key]=(a_attrs,[],vcount,p_tris,b_w,aux_name)
        if aux_mesh_indices:
            meta['auxMeshIndices']=aux_mesh_indices
        # Keep every expression delta and transport arm/hand shape directions to T-pose.
        pose=(ref['skinning_weights'].T@rot.reshape(-1,9)).reshape(-1,3,3)
        # Transport identity around each pivot, then propagate changed bone lengths
        # along the fitted tree. A global shoulder shift must not rotate with the wrist.
        raw=ref['joint_identity_basis']
        fitted=raw.copy()
        if mode=='body':
            for i,parent in enumerate(ref['joint_parent_indices']):
                if parent>=0:
                    fitted[:,i]=fitted[:,parent]+(raw[:,i]-raw[:,parent])@rot[parent].T
            meta['skeletalPcaMapping']=pack.block(ref['skeletal_pca_mapping'].astype('<f4'))
        meta['fittedJointIdentity']=pack.block(fitted.astype('<f4'))
        pivot_delta=fitted-np.einsum('jab,ijb->ija',rot,raw)
        blend=ref['skinning_weights'].T
        for field in ('expression_basis','vertex_identity_basis'):
            for row,v in enumerate(ref[field]):
                if field=='vertex_identity_basis' and mode=='body':
                    v=np.einsum('nij,nj->ni',pose,v)+np.einsum('nj,jk->nk',blend,pivot_delta[row])
                for key,remap in maps.items():
                    ai=pack.attr(v[remap].astype('<f4'),'VEC3',morph=True)
                    sets[key][1].append({'POSITION':ai})
                for pos_key,(_,a_targets,vcount,p_tris,b_w,_) in aux_sets.items():
                    if p_tris is not None:
                        dv=(b_w[:,0:1]*v[p_tris[:,0]]+b_w[:,1:2]*v[p_tris[:,1]]+b_w[:,2:3]*v[p_tris[:,2]]).astype('<f4')
                    else:
                        dv=np.zeros((vcount,3),dtype='<f4')
                    a_targets.append({'POSITION':pack.attr(dv,'VEC3',morph=True)})
        for pv in pupil_deltas:
            for key,remap in maps.items():
                ai=pack.attr(pv[remap].astype('<f4'),'VEC3',morph=True)
                sets[key][1].append({'POSITION':ai})
            for pos_key,(_,a_targets,vcount,_,_,_) in aux_sets.items():
                a_targets.append({'POSITION':pack.attr(np.zeros((vcount,3),dtype='<f4'),'VEC3',morph=True)})
        for ename,ev in zip(eyelid_names,eyelid_deltas):
            for key,remap in maps.items():
                ai=pack.attr(ev[remap].astype('<f4'),'VEC3',morph=True)
                sets[key][1].append({'POSITION':ai})
            for pos_key,(_,a_targets,vcount,p_tris,b_w,aux_name) in aux_sets.items():
                pre_k=f'aux_{aux_name}_eyelid_{ename}'
                if eye_ref is not None and pre_k in eye_ref and len(eye_ref[pre_k])==vcount:
                    # Use rotation-transported, length-preserving, collision-solved lash morph delta!
                    dv=eye_ref[pre_k].astype('<f4')
                elif p_tris is not None:
                    dv=(b_w[:,0:1]*ev[p_tris[:,0]]+b_w[:,1:2]*ev[p_tris[:,1]]+b_w[:,2:3]*ev[p_tris[:,2]]).astype('<f4')
                else:
                    dv=np.zeros((vcount,3),dtype='<f4')
                a_targets.append({'POSITION':pack.attr(dv,'VEC3',morph=True)})
        for m in pack.doc['meshes']:
            m.setdefault('extras',{})['targetNames']=names
            m['weights']=[0]*len(names)
            for p in m['primitives']:
                pk=p['attributes']['POSITION']
                if pk in sets:
                    extra,targets=sets[pk]
                else:
                    extra,targets=aux_sets[pk][0],aux_sets[pk][1]
                p['attributes'].update(extra)
                p['targets']=targets
        pack.doc.setdefault('extras',{})['gnm']=meta
        pack.save(dst)
    finally:
        if eye_ref is not None:
            eye_ref.close()
    if include_wrinkles:
        target_wrinkle_out = (
            Path(wrinkle_out)
            if wrinkle_out is not None
            else dst.parent / f"{dst.stem}_wrinkle_rig"
        )
        return build_face_wrinkle_rig(
            dst,
            target_wrinkle_out,
            blender_bin=blender_bin,
            render_validation=render_validation,
        )
    return None


def _main(argv=None):
    parser=argparse.ArgumentParser(description='Transfer GNM v4 rig to a fitted Studio GLB.')
    parser.add_argument('src', type=Path)
    parser.add_argument('dst', type=Path)
    parser.add_argument('mode', choices=('face','body'))
    parser.add_argument('--wrinkle-out', type=Path, default=None)
    parser.add_argument(
        '--no-wrinkles',
        action='store_true',
        help='Skip building the default Blender 4.3.2 facial wrinkle rig in face mode.',
    )
    parser.add_argument('--render-validation', action='store_true')
    parser.add_argument('--blender-bin', type=Path, default=None)
    args=parser.parse_args(argv)
    build(
        args.src,
        args.dst,
        args.mode,
        wrinkle_out=args.wrinkle_out,
        include_wrinkles=False if args.no_wrinkles else None,
        render_validation=args.render_validation,
        blender_bin=args.blender_bin,
    )


if __name__=='__main__':
    _main()
