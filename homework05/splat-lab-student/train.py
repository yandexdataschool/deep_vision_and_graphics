"""One paper-style density loop shared by the 2D comparison and the masked 3D transfer."""
import argparse
import importlib.util
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import planar
from scene import INPUTS, project, training_views
from density import edit, reset_opacity

HERE=Path(__file__).resolve().parent
IMAGE=HERE/'input_bg.png'
SMALL,DENSE=768,16384
ARMS=('fixed-small','adaptive','fixed-dense')
RATES_2D=dict(means=.0007,scales=.004,quats=.002,opacities=.025,colors=.012)
RATES_3D=dict(means=.00004,scales=.0015,quats=.0003,opacities=.003,colors=.004)


def implementation(path):
    spec=importlib.util.spec_from_file_location('lesson_policy',path); mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod);return mod


def fit(state, draw_loss, impl, *, adaptive, steps, width, height, extent, cap, rates, seed, on_progress=None):
    p=torch.nn.ParameterDict({k:torch.nn.Parameter(v) for k,v in state.items()})
    opt=torch.optim.Adam([dict(params=[v],lr=rates[k],name=k) for k,v in p.items()])
    split_rng=torch.Generator(device='cuda').manual_seed(seed+9)
    def counters():return torch.zeros_like(p['opacities']),torch.zeros_like(p['opacities'])
    total,seen=counters(); events=[];snap=None; resets=[]
    every=min(100,max(1,steps//12)); warm=min(500,steps//6); stop=min(15000,steps//2)
    edit_steps=range((warm//every+1)*every,stop,every)
    if adaptive and not edit_steps:raise ValueError('Too few steps for a topology edit (try at least 24)')
    snapshot_step=edit_steps[min(6,len(edit_steps)-1)] if adaptive else None
    # Warm up forward/backward before timing without changing parameters, optimizer or sample RNG.
    loss,_=draw_loss(p,warmup=True); loss.backward();opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize();t0=time.perf_counter()
    secs = 0.0
    report_every = max(1, steps // 100)
    preview_steps = {1, max(1, steps // 2), steps}
    for step in range(1,steps+1):
        if (step-1)%32==0:
            for g in opt.param_groups:g['lr']=rates[g['name']]*.05**((step-1)/steps)
        opt.zero_grad(set_to_none=True); loss,meta=draw_loss(p); track=adaptive and step<stop
        if track:meta['means2d'].retain_grad()
        loss.backward()
        if track:
            with torch.no_grad():
                grad=meta['means2d'].grad[0]; grad=grad*grad.new_tensor([width/2,height/2])
                impl.observe(total,seen,grad,(meta['radii'][0]>0).all(-1))
        opt.step()
        if adaptive and step in edit_steps:
            event,pic=edit(p,opt,impl,total,seen,extent,cap,step,split_rng,snapshot=step==snapshot_step)
            events.append(event);total,seen=counters()
            if pic is not None:snap=pic
        if step<stop and step%3000==0:reset_opacity(p,opt);resets.append(step)  # matched in fixed controls too
        if on_progress and (step % report_every == 0 or step in preview_steps):
            # Charge queued training kernels, but not preview rendering or display.
            torch.cuda.synchronize()
            secs += time.perf_counter() - t0
            with torch.no_grad():
                on_progress(step, loss.item(), p, step in preview_steps)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
    torch.cuda.synchronize(); secs += time.perf_counter()-t0
    stats=dict(train_s=secs,initial=len(state['means']),final=len(p['means']),events=events,resets=resets,snapshot_step=snapshot_step)
    assert stats['final']==stats['initial']+sum(e['clones']+e['splits']-e['pruned'] for e in events)
    return {k:v.detach() for k,v in p.items()},stats,snap


def run(domain,arm,out,impl=None,steps=None,seed=101,image=IMAGE,inputs=INPUTS,loop=fit,progress=None,cap_3d=65_536):
    if not torch.cuda.is_available():raise RuntimeError('Training requires a CUDA GPU.')
    if domain not in ('2d','3d') or (domain=='2d' and arm not in (*ARMS,'uncapped')) or (domain=='3d' and arm not in ('masked-only','adaptive')):raise ValueError('Invalid domain/arm')
    steps=(30000 if domain=='2d' else 16_000) if steps is None else steps
    if steps<1:raise ValueError('Positive training budget required')
    adaptive=arm in ('adaptive','uncapped');out=Path(out)
    if domain == '3d' and not callable(getattr(impl, 'masked_loss', None)):
        raise ValueError('Both 3D arms require an implemented masked_loss.')
    if adaptive and impl is None:raise ValueError('Supply the implemented policy for adaptive training')
    if out.exists():raise FileExistsError(f'{out} exists; choose a fresh directory')
    if domain=='2d':
        state,target,cam,extent=planar.setup(image,DENSE if arm=='fixed-dense' else SMALL,seed)
        h,w=target.shape[:2];rates=RATES_2D;cap=None if arm=='uncapped' else DENSE
        def draw_loss(p,warmup=False):
            rgb,_,meta=planar.render(p,cam,w,h);return (rgb-target).abs().mean(),meta
        def preview(p):
            rgb, _, _ = planar.render(p, cam, w, h)
            return [('Image fit', rgb), ('Absolute error ×4', 4 * (rgb - target).abs())]
    else:
        state=torch.load(inputs/'init/studio-8192.pt',weights_only=True,map_location='cuda'); w=h=768; rates=RATES_3D
        cap = cap_3d if adaptive else None
        if adaptive and (not isinstance(cap, int) or cap < len(state['means'])):
            raise ValueError(f"3D cap must be an integer >= the initial count ({len(state['means'])}).")
        with np.load(inputs/'assignment_scene.npz') as s:centers=np.linalg.inv(s['viewmats'][~s['held_out']])[:,:3,3]
        extent=float(1.1*np.linalg.norm(centers-centers.mean(0),axis=1).max())
        views=training_views(inputs,w); cam_rng=random.Random(seed);bg_rng=torch.Generator(device='cuda').manual_seed(seed+3)
        def draw_loss(p,warmup=False):
            mat,K,pm,matte=views[0] if warmup else cam_rng.choice(views)
            bg=torch.zeros(3,device='cuda') if warmup else torch.rand(3,device='cuda',generator=bg_rng)
            rgb,a,meta=project(p,mat,K,w,bg);return impl.masked_loss(rgb,a,pm,matte,bg),meta
        def preview(p):
            # A fixed TRAIN camera and background; no held-out data or RNG draws.
            mat, K, _, _ = views[0]
            navy = mat.new_tensor([0.065, 0.095, 0.16])
            rgb, alpha, _ = project(p, mat, K, w, navy)
            return [('Training view 0 on navy', rgb), ('Rendered opacity', alpha)]
    cfg=dict(domain=domain,arm=arm,steps=steps,seed=seed,width=w,height=h,extent=extent,cap=cap,rates=rates,
             start='studio-8192.pt (sparse unmasked)'  if domain=='3d' else 'image-sampled jittered grid',start_hash=planar.fingerprint(state))
    out.mkdir(parents=True);(out/'config.json').write_text(json.dumps(cfg,indent=2))
    options = {}
    if progress is not None:
        def report(step, loss, params, show_preview):
            frames = preview(params) if show_preview else None
            progress(step, loss, len(params['means']), frames)
        options['on_progress'] = report
    p,stats,snap=loop(state,draw_loss,impl,adaptive=adaptive,steps=steps,width=w,height=h,extent=extent,cap=cap,rates=rates,seed=seed,**options)
    if progress is not None:
        print('Training complete. Saving outputs and evaluating the final model…', flush=True)
    torch.save({k:v.cpu() for k,v in p.items()},out/'splats.pt')
    if snap is not None:np.savez_compressed(out/'decisions.npz',**{k:v.cpu().numpy() for k,v in snap.items()})
    if domain=='2d':
        with torch.no_grad():
            rgb,_,_=planar.render(p,cam,w,h); diff=rgb-target;stats['image_psnr']=float(-10*diff.square().mean().clamp_min(1e-10).log10())
            planar.save_image(rgb,out/'fit.png');planar.save_image(4*diff.abs(),out/'error-x4.png')
    else:
        from evaluate import score, novel_preview
        stats['before']=score(inputs/'init/studio-8192.pt',out/'before',inputs=inputs)
        stats['after']=score(out/'splats.pt',out/'after',inputs=inputs,export=True)
        novel_preview(p,inputs,out/'novel.png')
    (out/'result.json').write_text(json.dumps(stats,indent=2));return stats


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('domain',choices=('2d','3d'))
    cli.add_argument('arm',choices=(*ARMS,'uncapped','masked-only'));cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--steps',type=int);cli.add_argument('--impl',type=Path,default=HERE/'student.py');cli.add_argument('--image',type=Path,default=IMAGE)
    cli.add_argument('--cap-3d', type=int, default=65_536, help='Maximum splats for adaptive 3D training only')
    a=cli.parse_args(); s=run(a.domain,a.arm,a.out,implementation(a.impl),steps=a.steps,image=a.image,cap_3d=a.cap_3d);print({k:v for k,v in s.items() if k!='events'})
