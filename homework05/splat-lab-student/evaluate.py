"""Score the actual (unmodified) 3D model and render it on studio and navy backgrounds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from scene import INPUTS, cameras, pixels, render


def save_ply(p, path):
    from gsplat import export_splats
    dc = ((p['colors'].sigmoid()-.5)/.28209479177387814)[:,None]
    export_splats(p['means'], p['scales'], F.normalize(p['quats'], dim=-1), p['opacities'],
                  dc, dc[:,:0], format='ply', save_to=str(path))


def preview(path, images, width):
    canvas = Image.new('RGB', (width*len(images),width+24)); draw = ImageDraw.Draw(canvas)
    for j,(title,img) in enumerate(images):
        draw.text((j*width+4,4), title, fill='white')
        canvas.paste(Image.fromarray((img.clamp(0,1)*255).round().byte().cpu().numpy()), (j*width,24))
    canvas.save(path)


@torch.inference_mode()
def score(checkpoint, out, *, inputs=INPUTS, width=768, export=False):
    """Return mean holdout scores and save the images/PLY for exactly the model scored."""
    if not torch.cuda.is_available(): raise RuntimeError('Rendering requires an NVIDIA CUDA device')
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    p = torch.load(checkpoint, weights_only=True, map_location='cuda'); original = len(p['means'])
    if export: save_ply(p, out/'goat.ply')
    with np.load(inputs/'assignment_scene.npz') as s: studio = torch.from_numpy(s['background_rgb']).cuda()
    rows = []
    for i,name,mat,K in cameras(inputs, width, held_out=True):
        gt = pixels(inputs/'eval/rgb'/name, width, 'RGB', Image.Resampling.LANCZOS).cuda().float()/255
        mask = pixels(inputs/f'eval/mask/{i:03}.png', width, 'L', Image.Resampling.NEAREST)[...,0].cuda()>127
        pm, alpha = render(p, mat.cuda(), K.cuda(), width, studio.new_zeros(3))
        rgb = pm + (1-alpha)*studio; fg = alpha[...,0]>=.5
        psnr = -10*(rgb-gt)[mask].square().mean().clamp_min(1e-10).log10()
        rows.append(dict(frame=i, goat_psnr=psnr.item(), iou=((fg&mask).sum()/(fg|mask).sum()).item(),
                         outside_alpha=alpha[...,0][~mask].mean().item()))
        if i == 20:
            navy = pm + (1-alpha)*studio.new_tensor([.065,.095,.16])
            preview(out/'frame20.jpg', [('Observed RGB',gt),('Rendered on studio',rgb),('Rendered on navy',navy)], width)
    with (out/'per-frame.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    stats = {k:float(np.mean([r[k] for r in rows])) for k in ('goat_psnr','iou','outside_alpha')}
    stats.update(views=len(rows), width=width, input_count=original, scored_count=len(p['means']), compact=False)
    (out/'scores.json').write_text(json.dumps(stats, indent=2)); return stats


@torch.inference_mode()
def novel_preview(p, inputs, path):
    """Unscored 6-degree orbit away from a training camera; no image or matte composited."""
    _,_,mat,K=cameras(inputs,768)[0]; c2w=torch.linalg.inv(mat.cuda());axis=c2w[:3,0]
    with np.load(inputs/'assignment_scene.npz') as s:pivot=torch.as_tensor(np.median(s['xyz'],axis=0),device='cuda',dtype=c2w.dtype)
    skew=torch.linalg.cross(axis.expand(3,-1),torch.eye(3,device='cuda'),dim=1).T
    angle=np.deg2rad(6.);R=torch.eye(3,device='cuda')+float(np.sin(angle))*skew+float(1-np.cos(angle))*(skew@skew)
    C=pivot+R@(c2w[:3,3]-pivot);axes=R@c2w[:3,:3];v=torch.eye(4,device='cuda');v[:3,:3]=axes.T;v[:3,3]=-axes.T@C
    rgb,_=render(p,v,K.cuda(),768,torch.tensor([.065,.095,.16],device='cuda'))
    Image.fromarray((rgb.clamp(0,1)*255).round().byte().cpu().numpy()).save(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint', type=Path); cli.add_argument('--inputs', type=Path, default=INPUTS)
    cli.add_argument('--width', type=int, default=768, choices=[384,768]); cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--ply', action='store_true', help='export exactly the scored model; no extra pruning')
    a = cli.parse_args()
    if a.out.exists(): cli.error(f'{a.out} exists; choose a fresh output directory')
    print(score(a.checkpoint, a.out, inputs=a.inputs, width=a.width, export=a.ply))


if __name__ == '__main__': main()
