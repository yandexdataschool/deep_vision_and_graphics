"""Supplied editor. The student supplies the policy and the actual geometry of new rows."""
import torch
import torch.nn.functional as F


def rotations(q):
    """Unit wxyz quaternions -> local-to-world matrices (columns are local axes)."""
    w,x,y,z=F.normalize(q,dim=-1).unbind(1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),1).reshape(-1,3,3)


@torch.no_grad()
def commit(p, opt, values, origin):
    """origin[j] is a surviving OLD row ID or -1 for a newborn. Preserve the scalar
    Adam step, gather each survivor's moments, initialize children's moments to zero.
    Rebind the optimizer and ParameterDict to exactly the same new Parameter objects.
    """
    keep=origin>=0
    for group in opt.param_groups:
        k=group['name']; old=p[k]; new=torch.nn.Parameter(values[k]); state=opt.state.pop(old,{})
        for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
            if key in state:
                v=state[key]; nv=v.new_zeros(new.shape); nv[keep]=v[origin[keep]]; state[key]=nv
        p[k]=new; group['params']=[new]; opt.state[new]=state


@torch.no_grad()
def reset_opacity(p,opt):
    a=p['opacities']; a.clamp_(max=-4.59511985013459)  # logit(.01); reset is NOT removal
    for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
        if key in opt.state[a]: opt.state[a][key].zero_()


@torch.no_grad()
def edit(p,opt,policy,total,seen,extent,cap,step,rng,snapshot=False):
    n=len(seen); device=seen.device; slots=None if cap is None else cap-n
    clone,split=policy.select_growth(total,seen,p['scales'].amax(1).exp(),extent,slots)
    def valid(m,n): return m.dtype==torch.bool and m.shape==(n,) and m.device==device
    if not valid(clone,n) or not valid(split,n) or (clone&split).any():raise ValueError('Expected disjoint boolean masks over pre-edit rows')
    nc,ns=int(clone.sum()),int(split.sum())
    if slots is not None and nc+ns>slots:raise ValueError('Clone and split share ONE budget')
    snap={'xy':p['means'][:,:2].detach().clone(),'clone':clone,'split':split} if snapshot else None
    chunks={k:[v[~split]] for k,v in p.items()}
    for kind,mask,num,mult in [('clone',clone,nc,1),('split',split,ns,2)]:
        if not num:continue
        parents={k:v[mask] for k,v in p.items()}
        noise=torch.randn(num,2,3,device=device,generator=rng) if kind=='split' else None
        new=policy.children(parents,kind,rotations(parents['quats']),noise)
        for k in p:
            if new[k].shape!=(mult*num,*p[k].shape[1:]):raise ValueError(f'{kind}: incorrect child {k} shape')
            chunks[k].append(new[k])
    values={k:torch.cat(v) for k,v in chunks.items()}; count=n+nc+ns
    drop=policy.prune_mask(values['opacities'])
    if not valid(drop,count):raise ValueError('Expected one bool per post-growth opacity')
    if step>3000: drop=drop | (values['scales'].amax(1).exp()>.1*extent)  # world-size safeguard, NOT a pixel-radius cull
    nd=int(drop.sum())
    if nd==count: raise ValueError('Policy removed the entire scene; check decoded opacities')
    if nc or ns or nd:
        ids=torch.arange(n,device=device)[~split]; origin=torch.cat((ids,ids.new_full((nc+2*ns,),-1)))
        commit(p,opt,{k:v[~drop] for k,v in values.items()},origin[~drop])
    assert len(p['means'])==n+nc+ns-nd
    return dict(step=step,clones=nc,splits=ns,pruned=nd,alive=len(p['means'])),snap
