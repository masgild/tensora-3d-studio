"""Local T-pose deformations measured at corresponding GNM head landmarks."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

if __package__:
    from .runtime import GLR as MODELS
else:
    from runtime import GLR as MODELS



def indices(preset='vit_large'):
    doc = json.loads((MODELS/preset/'metadata.json').read_bytes())
    task = doc['signatures'][0]['tasks'][0]['landmarks']
    return np.asarray(task['landmark_indices'], dtype=np.int32)


def ramp(x, a, b):
    w = np.clip((x-a)/(b-a), 0., 1.)
    return w*w*(3.-2.*w)


def front_camera(body, template, groups, ids, xy, obs):
    # The chin is a measurement, never a calibration point.
    eyes = groups['eyes'][ids]
    left, right = [obs[eyes & (sign*template[ids,0] > 0)].mean(0) for sign in (-1,1)]
    u = right-left
    if u[0] < 5 or abs(u[1]) > .30*u[0]:
        raise ValueError('얼굴 정면 사진의 기울기를 확인해 주세요.')
    u /= np.linalg.norm(u)
    rot = np.array([u,[-u[1],u[0]]])
    center = (left+right)/2.
    eye = body[ids[eyes]].mean(0)
    upper = groups['skin_exterior'] & ~groups['ears'] & (template[:,1] > 292.)
    q = (xy-center)@rot.T
    sy = -q[upper,1].min()/(body[upper,1].max()-eye[1])
    sx = np.ptp(q[upper,0])/np.ptp(body[upper,0])
    scale = .55*sy+.45*sx
    if not (.72 < sy/sx < 1.34 and scale > .05):
        raise ValueError('이마와 눈이 모두 잘 보이는 정면 사진을 사용해 주세요.')
    mat = np.array([[1.,0.],[0.,-1.],[0.,0.]]) @ rot * scale
    return mat,center-eye@mat


def side_camera(body, template, groups, ids, points, slot, photo):
    # Use the visible brow, orbit, forehead and temporal area to solve a weak
    # perspective camera. Keep mouth, nose and chin out of this estimate.
    sign = 1 if slot==2 else -1
    prefix='left_' if slot==2 else 'right_'
    x,y,z=template[ids].T
    mask=(groups['forehead_region'] | groups[prefix+'temple_region'] |
          groups[prefix+'orbital_region'] | groups[prefix+'brow_region'] |
          groups[prefix+'eye'] | groups[prefix+'zygomatic_region'])[ids] & (sign*x>=-4)
    eye=groups[prefix+'eye'][ids]
    center=points[eye].mean(0)
    anchor=body[ids[eye]].mean(0)
    p=body[ids[mask]]-anchor
    measured=points[mask]-center
    first=np.flatnonzero(photo[1].any(1))[0]
    scale=(center[1]-first)/(body[:,1].max()-anchor[1])
    if scale < .1 or not np.isfinite(scale):
        return None
    def matrix(v):
        az,pitch,roll,ratio=v[:4]
        u=np.array([np.sin(az),0,-sign*np.cos(az)])
        rem=np.array([sign*np.cos(az),0,np.sin(az)])
        down=rem*np.sin(pitch)+[0,-np.cos(pitch),0]
        a,b=np.cos(roll),np.sin(roll)
        return np.column_stack([u,down]) @ [[a,b],[-b,a]] * (ratio*scale)
    # The lateral view has its own crop and pose. Fit the back of the skull
    # as well as the near-side orbital points, without anchoring to the chin.
    skull = groups['skin_exterior'] & ~groups['ears']
    local = body[skull]-anchor
    heights=body[:,1].max()-body[skull,1]
    rear = np.array([np.argmin(np.where(abs(heights-h)<3.,local[:,2],np.inf))
                     for h in np.arange(17.,146.,4.)])
    rear = local[rear]
    mask2 = photo[1]
    boundary = (mask2.shape[1]-1-mask2[:,::-1].argmax(1)) if sign>0 else mask2.argmax(1)
    def loss(v):
        e=(p@matrix(v)-measured)/scale + v[4:]
        q=rear@matrix(v)+center+v[4:]*scale
        side=(q[:,0]-np.interp(q[:,1],np.arange(len(boundary)),boundary))/scale
        return np.r_[e.ravel(),side*.48,v[:3]*[38.,60.,48.],(v[3]-1.)*95.,v[4:]*3.]
    v=least_squares(loss,[.07,0.,0.,1.,0.,0.],loss='soft_l1',f_scale=2.,
        bounds=([-.18,-.21,-.22,.88,-5.,-5.],[.45,.21,.22,1.12,5.,5.])).x
    mat=matrix(v)
    offset=center+v[4:]*scale-anchor@mat
    if np.median(np.linalg.norm(loss(v)[:2*len(p)].reshape(-1,2),axis=1))>5.:
        return None
    return mat,offset

def region_sets(groups):
    areas = {k:groups[k+'_region'] for k in ('forehead','nose','chin','middle_brow')}
    for key in ('orbital','brow','zygomatic','cheek','parotid','temple','infraorbital'):
        areas[key]=groups['left_'+key+'_region']|groups['right_'+key+'_region']
    areas['brow'] |= areas.pop('middle_brow')
    areas['lips']=groups['upper_lip']|groups['lower_lip']
    areas['mouth']=groups['upper_lip_region']|groups['lower_lip_region']
    return areas


def diffuse(body, template, groups, tri, ids, residual, trust):
    # Solve for displacements on the existing T mesh. A graph bending term
    # propagates landmark shifts, without averaging away the T-pose details.
    x,y,z=template.T
    # Include the inner wall of each nostril. A skin-exterior-only solve
    # pulls the alar rim away from its inner surface.
    nasal_wall=groups['skin'] & (abs(x)<25.) & (y>246.) & (y<302.) & (z>100.)
    surface=groups['skin_exterior'] | nasal_wall
    chart=tri[surface[tri].all(1)]
    edges=np.sort(np.stack((chart.ravel(),chart[:,[1,2,0]].ravel()),1))
    edge,count=np.unique(edges,axis=0,return_counts=True)
    # The head mesh ends at the body seam. Fix its boundary, not a flat
    # horizontal slice of the throat. No GNM landmark is on that seam.
    seam=np.unique(edge[count==1])
    seam=seam[y[seam]<148.]
    live=surface.copy()
    live[seam]=False
    if not live[ids[groups['skin'][ids]]].all():
        raise ValueError('피부 기준점이 메시 연결 범위를 벗어났습니다.')
    a,b=edge.T
    length=np.linalg.norm(body[a]-body[b],axis=1)
    w=1./np.clip(length,.65,6.)
    adj=coo_matrix((w,(a,b)),shape=(len(body),)*2).tocsr()
    adj=adj+adj.T
    L=diags(adj.sum(1).A1)-adj
    normalized=diags(1./np.maximum(adj.sum(1).A1,.01))@L
    regularizer=(2.6*(normalized.T@normalized)+.045*L).tocsr()[live][:,live]
    output=np.zeros_like(body)
    for k in range(3):
        pin=np.zeros(len(body))
        rhs=np.zeros(len(body))
        pin[ids]=trust[:,k]
        rhs[ids]=trust[:,k]*residual[:,k]
        output[live,k]=spsolve(regularizer+diags(.003+pin[live]),rhs[live])
    fade=ramp(cKDTree(template[seam]).query(template)[0],0.,14.)
    output*=fade[:,None]
    return output


# Rows in the canonical GNM head ordering, from the submental surface to
# the lower anterior neck. Row 336 lies on the collar and is often cropped.
NECK_ROWS=np.array([102,107,282,342,341,345])


def profile_border(mask, slot):
    """Trace the connected outside edge, including the undercut below the jaw."""
    import cv2
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:return np.empty((0,2))
    contour=max(contours,key=cv2.contourArea)[:,0,:]
    h,w=mask.shape
    x,y=contour.T
    # Discard crop lines and the occipital side of the silhouette.
    mid=(mask.argmax(1)+w-1-mask[:,::-1].argmax(1))*.5
    ok=(x>1)&(x<w-2)&(y>1)&(y<h-2)&((x-mid[y])*(1 if slot==6 else -1)>0.)
    # Keep the continuous profile as one polyline, even if it crosses index 0.
    if not ok.any():return np.empty((0,2))
    split=int(np.argmin(ok))
    run=np.roll(ok,-split)
    a,b=np.flatnonzero(np.diff(np.r_[False,run,False])).reshape(-1,2).T
    longest=np.argmax(b-a)
    return np.roll(contour,-split,axis=0)[a[longest]:b[longest]].astype(float)


def fit_neck(body, template, groups, ids, delta, cameras, photos, side_points, length_error):
    """Fit the chain of actual throat observations, protecting chin length and collar."""
    if not cameras:
        return dict(applied=False, reason='no-profile')
    chain=ids[NECK_ROWS]
    q=(body+delta)[chain]
    moves=[]; weights=[]
    for slot,mat,off in cameras:
        mask=photos[slot][1]
        h,w=mask.shape
        border=profile_border(mask,slot)
        if len(border)<12:return dict(applied=False, reason='no-profile')
        uv=side_points[slot][NECK_ROWS]
        px=np.linalg.norm(mat[:,1])
        # GNM provides correspondence. Silhouette samples are supplemental,
        # never presented as detector landmarks. Avoid tangential sliding.
        dist,nearest=cKDTree(border).query(uv)
        normal_gap=(border[nearest]-uv)
        target=uv+.46*normal_gap
        displacement=(target-q@mat-off)@np.linalg.pinv(mat[1:])
        inside=((uv>[2.,2.])&(uv<[w-3.,h-3.])).all(1)
        weight=inside*ramp(dist/px,8.,3.)*ramp(np.linalg.norm(displacement,axis=1),23.,12.)
        moves.append(displacement)
        weights.append(weight)
    # One selected view defines the submental line. Reduce influence at
    # the lower neck where posture, not identity, often explains the offset.
    weight=weights[0]
    agree=weight[:,None]*np.array([[1.,.9],[1.,.9],[1.,.9],[.85,.8],[.55,.55],[.3,.3]])
    if np.count_nonzero(weight[:4]>.15)<3:
        return dict(applied=False,reason='occluded-or-cropped')
    shift=moves[0]*agree
    shift=np.clip(shift,[-6.5,-6.],[8.5,6.])
    # Local interpolation in template space. End support at the unchanged
    # shoulder junction, throat sides and jaw tip, independent of head pose.
    x,y,z=template.T
    a=template[chain,1:]
    distance=np.linalg.norm(template[:,None,1:]-a[None,:,:],axis=2)
    blend=np.exp(-.5*(distance/8.5)**2)
    field=(blend@shift)/np.maximum(blend.sum(1,keepdims=True),1.e-8)
    skin=groups['skin_exterior'] & ~groups['ears']
    fade=(skin*ramp(abs(x),46.,12.)*ramp(y,111.,141.)*ramp(y,205.,184.)*
          ramp(z,25.,50.)*ramp(z,115.,90.)*ramp(distance.min(1),31.,14.))
    delta[:,1:]+=field*fade[:,None]
    tip=np.clip(.85*length_error,-.95,.95)
    delta[:,1]+=tip*skin*ramp(abs(x),46.,11.)*ramp(y,166.,180.)*ramp(z,79.,105.)*ramp(y,208.,189.)
    return dict(applied=True, rows=NECK_ROWS.tolist(), strength=agree.round(3).tolist(),
                chinLiftMm=float(tip), shiftsMm=(delta[chain,1:]).round(3).tolist())


def all_observations(body,template,groups,ids,xy,observed,front_cam,front_size,
                     cameras,photos,side_points,side_sigma):
    """Triangulate the full ordered set, including rigid internal structures.

    Per landmark solve normalized weighted reprojection residuals. Obscured
    surfaces and in-mouth landmarks are estimates, not observed anatomy.
    Downweight those views continuously; do not replace one eye by the other.
    """
    x,y,z=template[ids].T
    n=len(ids)
    lhs=np.zeros((n,3,3))
    rhs=np.zeros((n,3))
    weights={}
    estimates={}
    for slot,p,b in [(0,*front_cam),*cameras]:
        uv=side_points[slot] if slot else observed
        px=np.linalg.norm(p[:,0])
        proj=p/px
        error=(uv-body[ids]@p-b)/px
        if slot:
            near=ramp(x*(1 if slot==2 else -1),-18.,9.)
            sigma=side_sigma.get(slot,np.zeros(n))/px
            w=(.045+.955*near)/(1.+(sigma/3.)**2)
            bounds=photos[slot][1].shape[::-1]
        else:
            w=(.07+.93*ramp(z,-8.,68.))/(1.+(np.linalg.norm(uv-xy[ids],axis=1)/(px*5.))**2)
            bounds=front_size
        # Do not interpret a cropped estimate as a location on the image edge.
        w/=1.+np.sum(error**2,axis=1)/100.
        estimates[str(slot)]=(w.copy(),proj,error)
        if bounds is not None:w*=((uv>=0)&(uv<bounds)).all(1)
        lhs+=w[:,None,None]*(proj@proj.T)
        rhs+=w[:,None]*(error@proj.T)
        weights[str(slot)]=w
    # Some crops omit the collar in every photograph. Use only a weak,
    # bounded GNM prediction there. Keep it distinct from in-frame evidence.
    inferred=np.trace(lhs,axis1=1,axis2=2)==0.
    if inferred.any():
        zsum=np.sum([e[0][inferred] for e in estimates.values()],axis=0)
        for key,(w,proj,error) in estimates.items():
            prior=.055*w[inferred]/np.maximum(zsum,1.e-12)
            step=np.clip(error[inferred],-4.,4.)
            lhs[inferred]+=prior[:,None,None]*(proj@proj.T)
            rhs[inferred]+=prior[:,None]*(step@proj.T)
            weights[key][inferred]=prior
    v=np.linalg.solve(lhs+.075*np.eye(3),rhs[...,None])[...,0]
    return v,np.diagonal(lhs,axis1=1,axis2=2),weights,np.flatnonzero(inferred)


def solve(body,template,groups,tri,xy,observed,photos,side_points,side_sigma=None,front_size=None):
    ids=indices()
    if (ids.shape!=(729,) or not np.array_equal(ids,indices('edge_xxs')) or
        observed.shape!=(len(ids),2) or not np.isfinite(observed).all()):
        raise ValueError('GNM 기준점의 대응 정보를 확인해 주세요.')
    regions=region_sets(groups)
    keep=np.logical_or.reduce(list(regions.values()))[ids] & groups['skin_exterior'][ids]
    x,y,z=template[ids].T
    keep &= (z>20.) & (y>158.)
    m,t=front_camera(body,template,groups,ids,xy,observed)
    scale=np.linalg.norm(m[:,0])
    front=(observed-body[ids]@m-t)@np.linalg.pinv(m)
    quality=ramp(np.linalg.norm(observed-xy[ids],axis=1)/scale,7.,1.8)
    valid=keep & (quality>.01)
    if valid.sum()<160:
        raise ValueError('정면에서 신뢰할 수 있는 얼굴 기준점이 부족합니다.')
    strength=quality*keep*ramp(z,20.,64.)
    limb=regions['parotid'][ids] | regions['temple'][ids]
    strength[limb]*=.72
    front[:,2]=0.
    strength[regions['lips'][ids]]*=1.4
    strength[regions['chin'][ids]]*=3.
    report=dict(method='T-local-729',frontCount=int(valid.sum()),frontScale=float(scale),
                views={},regions={})
    trust=np.column_stack([strength,strength,np.zeros_like(strength)])
    # Exactly one measured profile refines depth. Mirror the selected
    # surface later, using GNM vertex pairs instead of image coordinates.
    if sum(v is not None for v in side_points.values())>1:
        raise ValueError('형상에는 기준 측면 하나만 사용할 수 있습니다.')
    shifts=[];weights=[];vertical=[];cameras=[]
    for slot in (2,6):
        pts=side_points.get(slot)
        if pts is None:continue
        cam=side_camera(body,template,groups,ids,pts,slot,photos[slot])
        if cam is None:continue
        p,b=cam
        sign=1. if slot==2 else -1.
        vis=keep & (sign*x>=-3.) & (z>56.)
        error=pts-body[ids]@p-b
        change=(error-front[:,:2]@p[:2])@p[2]/np.dot(p[2],p[2])
        height=(error-front[:,0:1]*p[0]-change[:,None]*p[2])@p[1]/np.dot(p[1],p[1])
        w=vis*ramp(abs(change),14.,6.)*ramp(abs(height-front[:,1]),15.,6.)
        report['views'][str(slot)]=dict(used=int(np.count_nonzero(w)),scale=float(np.linalg.norm(p[:,0])))
        cameras.append((slot,p,b))
        shifts.append(change);weights.append(w);vertical.append(height)
    if weights:
        total=np.sum(weights,axis=0)
        shift=np.sum(np.array(weights)*shifts,axis=0)/np.maximum(total,1.e-8)
        height=np.sum(np.array(weights)*vertical,axis=0)/np.maximum(total,1.e-8)
        conf=np.minimum(total,1.)
        # Limit camera pitch and translation influence on vertical placement.
        # Preserve relative differences within each feature, including the
        # upper/lower eyelid arcs and vertical lip separation.
        for key in ('orbital','brow','nose','lips','chin'):
            mask=regions[key][ids] & (conf>.05)
            if not mask.any():continue
            dy=height[mask]-front[mask,1]
            if key in ('orbital','brow'):
                # A profile includes the visible canthi and lid margins. Their
                # elevations must agree with the front without displacing the
                # hidden eye to match the visible one.
                correction=.37*np.clip(dy,-2.0,2.0)
            else:
                correction=.32*np.clip(dy-np.median(dy),-2.,2.)
                if key=='chin':
                    correction+=.22*np.clip(np.median(dy),-2.0,2.0)
                if key=='lips':
                    correction+=.09*np.clip(np.median(dy),-3.,3.)
            front[mask,1]+=conf[mask]*correction
        # Keep a smooth change across the mouth and its immediately adjacent skin.
        ring=regions['mouth'][ids] & ~regions['lips'][ids]
        front[ring,1]+=.14*conf[ring]*np.clip(height[ring]-front[ring,1],-3.,3.)

        # Near the mandibular angle the profile sees vertical placement much
        # better than a grazing frontal view. Fit both observations, using the
        # more frontal surface for the centre of the chin and the mouth.
        side_jaw=(regions['cheek']|regions['parotid']|regions['zygomatic'])[ids]
        balance=side_jaw*conf*ramp(abs(x),20.,53.)*ramp(y,282.,242.)
        front[:,1]+=.87*balance*np.clip(height-front[:,1],-9.,9.)
        trust[:,1]=np.maximum(trust[:,1],1.75*balance)
        front[:,2]=shift
        trust[:,2]=conf*quality
        trust[regions['orbital'][ids],2]*=.75
    # Specialized facial constraints refine, rather than replace, the common
    # 729-row fit. The additional skin rows cover the cranium, temporal sides,
    # ears, nostril entrances, neck and the lower fringe of the jaw.
    fit,information,weights,inferred=all_observations(body,template,groups,ids,xy,observed,
        (m,t),front_size,cameras,photos,side_points,side_sigma or {})
    skin=groups['skin'][ids]
    ears=groups['ears'][ids]
    auxiliary=skin & ~keep
    # Limit inferred skull and neck changes. The under-chin chain below has a
    # second constraint along the measured silhouette; the collar stays fixed.
    bound=np.full_like(fit,[5.5,5.5,4.5])
    bound[y<180.]=[4.5,4.5,4.0]
    bound[ears]=[2.,3.,3.]
    bound[groups['skin'][ids]&~groups['skin_exterior'][ids]]=[3.,4.,3.]
    robust=bound*np.tanh(fit/bound)
    amount=np.where(auxiliary,.56,.058)[:,None]*np.minimum(information,1.)
    amount[~skin]=0.
    amount[NECK_ROWS]*=.20
    support=trust+amount
    front=np.divide(front*trust+robust*amount,support,out=front.copy(),where=support>0.)
    trust=support
    # Record all 729 routes including any observation discarded by cropping.
    # Store prediction-only rows separately to make them auditable.
    summed=np.sum(list(weights.values()),axis=0)
    route=np.full(len(ids),'',dtype='U20')
    route[skin]='skin'
    route[keep]='face'
    route[ears]='ear'
    route[NECK_ROWS]='neck'
    parts=['left_eye','right_eye','upper_teeth_and_gums','lower_teeth_and_gums','tongue']
    for key in parts:route[groups[key][ids]]=key
    if np.any(route=='') or len(np.unique(ids))!=len(ids):
        raise ValueError('GNM 추적점 부위와 번호를 확인해 주세요.')
    report['tracking']=dict(count=len(ids),contributing=int((summed>0.).sum()),
        routes={k:int((route==k).sum()) for k in np.unique(route).tolist()},
        rowMethods=route.tolist(),vertexIds=ids.tolist(),inferredOnly=inferred.tolist(),
        viewWeights={k:v.round(6).tolist() for k,v in weights.items()})
    # Bound data terms in millimetres at the current head scale. Interior
    # structures keep their native shape and follow only the local translation.
    size=np.clip(np.ptp(body[groups['pupils'],0])/66.,.8,1.25)
    limit=np.full_like(front,[11.,11.,7.])
    limit[regions['orbital'][ids],2]=3.
    limit[regions['brow'][ids],2]=3.5
    limit[regions['temple'][ids] | regions['parotid'][ids]]=[10.,9.,5.5]
    limit[regions['chin'][ids],1]=12.
    front=np.clip(front,-limit*size,limit*size)
    delta=diffuse(body,template,groups,tri,ids,front,trust)
    def rigid_offset(key):
        rows=groups[key][ids]
        # Each row contributes according to the reliability of its projections.
        w=summed[rows]
        return (fit[rows]*w[:,None]).sum(0)/max(w.sum(),1.e-8)
    for prefix in ('left','right'):
        eye=groups[prefix+'_eye']
        center=front[eye[ids],:2].mean(0)
        orbit=groups[prefix+'_orbital_region']
        center[1]=.6*np.median(delta[orbit,1])+.4*center[1]
        anchor=np.r_[np.clip(center,-3.,3.),np.median(delta[orbit,2])]
        delta[eye]=anchor+.21*np.clip(rigid_offset(prefix+'_eye')-anchor,-1.8,1.8)
    jaw=[]
    for key in ('upper','lower'):
        name=key+'_teeth_and_gums'
        anchor=.60*np.median(delta[groups[key+'_lip']],axis=0)
        jaw.append(anchor+.22*np.clip(rigid_offset(name)-anchor,-2.,2.))
    # Use both arches for the common rigid motion so the bite cannot open
    # just because upper/lower teeth behind closed lips were estimated apart.
    teeth=np.mean(jaw,axis=0)
    delta[groups['upper_teeth_and_gums']|groups['lower_teeth_and_gums']]=teeth
    delta[groups['tongue']]=teeth+.16*np.clip(rigid_offset('tongue')-teeth,-2.,2.)
    # Mouth wall follows the boundary continuously and tapers towards throat.
    wall=groups['mouth_sock'] & ~groups['skin_exterior']
    rim=groups['skin_exterior'] & (groups['upper_lip']|groups['lower_lip'])
    if wall.any():
        dist,ind=cKDTree(body[rim]).query(body[wall],k=8)
        delta[wall]=delta[rim][ind].mean(1)*ramp(dist[:,0],26.,0.)[:,None]
    # GNM v4 dense correspondence rows 226/233 straddle the mouth
    # fissure; 96 is the inferior midline chin measurement.
    def jaw_length(uv):
        return uv[96,1] - uv[[226,233],1].mean()
    dy=(jaw_length((body+delta)[ids]@m+t)-jaw_length(observed))/scale
    report['jaw']=fit_neck(body,template,groups,ids,delta,cameras,photos,side_points,dy)
    for key,area in regions.items():
        q=area[ids]&valid
        if not q.any():continue
        report['regions'][key]=dict(front=int(q.sum()),side=int(np.count_nonzero(trust[q,2])),
          meanShiftMm=round(float(np.linalg.norm(delta[ids[q]],axis=1).mean()),3))
    return body+delta,report
