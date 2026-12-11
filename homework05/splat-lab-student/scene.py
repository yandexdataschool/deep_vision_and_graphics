"""Supplied: calibrated studio goat, fixed train/holdout split, plain gsplat renderer."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

INPUTS = Path(__file__).resolve().parent / 'inputs'
HOLDOUT = [4, 12, 20, 28, 36, 44, 52, 60, 68]


def cameras(inputs, width, held_out=False):
    with np.load(inputs / 'assignment_scene.npz', allow_pickle=False) as s:
        if np.flatnonzero(s['held_out']).tolist() != HOLDOUT or len(s['names']) != 72:
            raise ValueError('Expected the supplied 63/9 calibration split')
        if not np.all(s['sizes'] == [768, 768]):
            raise ValueError('Expected native 768x768 calibration')
        rows = []
        for i in np.flatnonzero(s['held_out'] == held_out):
            K = torch.from_numpy(s['Ks'][i].copy()); K[:2] *= width / 768
            rows.append((int(i), str(s['names'][i]), torch.from_numpy(s['viewmats'][i]), K))
        return rows


def pixels(path, width, mode, filter):
    with Image.open(path) as im:
        if im.size != (768, 768):
            raise ValueError(f'{path}: expected native 768x768 image')
        im = im.convert(mode).resize((width, width), filter)
        return torch.from_numpy(np.array(im)).reshape(width, width, -1)


def training_views(inputs, width):
    """Only camera parameters and TRAIN cutouts enter this path; no evaluation RGB/masks."""
    rows = cameras(inputs, width)
    records = json.loads((inputs / 'train/manifest.json').read_text())['records']
    if [(r['id'], r['name']) for r in records] != [(i,n) for i,n,_,_ in rows]:
        raise ValueError('Cutout manifest does not match the ordered training split')
    views = []
    for _, name, mat, K in rows:
        pm = pixels(inputs/'train/premul'/name, width, 'RGB', Image.Resampling.BOX).cuda().float()/255
        a = pixels(inputs/'train/alpha'/name, width, 'L', Image.Resampling.BOX).cuda().float()/255
        views.append((mat.cuda(), K.cuda(), pm.minimum(a), a))
    return views


def project(p, mat, K, width, bg):
    from gsplat import rasterization
    rgb, alpha, meta = rasterization(means=p['means'], quats=p['quats'], scales=p['scales'].exp(),
                                  opacities=p['opacities'].sigmoid(), colors=p['colors'].sigmoid(),
                                  viewmats=mat[None], Ks=K[None], width=width, height=width,
                                  backgrounds=bg[None], packed=False)
    return rgb[0], alpha[0], meta


def render(p, mat, K, width, bg):
    rgb, alpha, _ = project(p, mat, K, width, bg)
    return rgb, alpha
