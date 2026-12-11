"""A native-resolution RGB image approximated by anisotropic, in-plane Gaussian ellipses."""
import hashlib
import math
import numpy as np
from PIL import Image
import torch


def setup(path,count,seed):
    with Image.open(path) as im: target=torch.from_numpy(np.array(im.convert('RGB'))).cuda().float()/255
    h,w=target.shape[:2]; rows=max(1,round(math.sqrt(count*h/w)))
    # Stratified grid with exactly count cells, also for the dense control. Initial sigma
    # follows cell spacing in every arm; dense cells should not get sparse-sized splats.
    row=torch.arange(rows); lengths=count//rows+(row<count%rows).long()
    y=row.repeat_interleave(lengths); cols=lengths[y]; x=torch.arange(count)-(lengths.cumsum(0)-lengths)[y]
    gen=torch.Generator().manual_seed(seed)
    uv=((torch.stack((x,y),1)+.15+.7*torch.rand(count,2,generator=gen))/torch.stack((cols,torch.full_like(cols,rows)),1)).cuda()
    u,v=uv.T; one=torch.ones_like(u); sigma_x=1.5/cols.cuda().float(); sigma_y=one*(1.5*h/(w*rows))
    xyz=torch.stack((2*u-1,(2*v-1)*h/w,one),1); q=torch.zeros(count,4,device='cuda');q[:,0]=1
    color=target[(v*h).long().clamp_max(h-1),(u*w).long().clamp_max(w-1)]
    state=dict(means=xyz,scales=torch.stack((sigma_x,sigma_y,one*1e-6),1).log(),quats=q,
               colors=torch.logit(color,eps=.02),opacities=one*(-1.1))
    K=torch.tensor([[w/2,0,w/2],[0,w/2,h/2],[0,0,1]],device='cuda',dtype=torch.float32)[None]
    return state,target,(torch.eye(4,device='cuda')[None],K),math.hypot(1,h/w)


def render(p,camera,w,h):
    from gsplat import rasterization
    xy=p['means'][:,:2]; z=torch.zeros_like(xy[:,:1]);q=p['quats']
    rgb,a,info=rasterization(means=torch.cat((xy,z+1),1),quats=torch.cat((q[:,:1],z,z,q[:,3:]),1),
        scales=torch.cat((p['scales'][:,:2].exp(),z+1e-6),1),opacities=p['opacities'].sigmoid(),colors=p['colors'].sigmoid(),
        viewmats=camera[0],Ks=camera[1],width=w,height=h,camera_model='ortho',packed=False)
    return rgb[0],a[0],info


def fingerprint(state):
    digest=hashlib.sha256()
    for k in sorted(state):digest.update(state[k].detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def save_image(rgb,path):
    Image.fromarray((rgb.detach().clamp(0,1)*255).round().byte().cpu().numpy()).save(path)
