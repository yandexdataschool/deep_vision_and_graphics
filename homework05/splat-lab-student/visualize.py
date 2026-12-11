"""Small PIL-only notebook figures, using the same native pixel coordinates for each arm."""
import numpy as np
from PIL import Image,ImageDraw


def strip(panels,size,box=None):
    w,h=size;out=Image.new('RGB',(len(panels)*w,h+24));draw=ImageDraw.Draw(out)
    for j,(label,path) in enumerate(panels):
        with Image.open(path) as im:
            if box is not None:
                x0,y0,x1,y1=box
                if not (0<=x0<x1<=im.width and 0<=y0<y1<=im.height):raise ValueError('Crop outside the image')
                im=im.crop(box)
            out.paste(im.convert('RGB').resize(size,Image.Resampling.LANCZOS),(w*j,24))
        draw.text((w*j+4,4),label,fill='white')
    return out


def overlay(image,decisions):
    with Image.open(image) as src:
        w,h=src.size;im=src.resize((w//2,h//2),Image.Resampling.LANCZOS).convert('RGB')
    with np.load(decisions) as data:
        xy=data['xy'];cl=data['clone'];sp=data['split']
    x=(xy[:,0]+1)*w/4;y=xy[:,1]*w/4+h/4;draw=ImageDraw.Draw(im)
    for X,Y in zip(x[sp],y[sp]):draw.ellipse((X-2,Y-2,X+2,Y+2),outline='#ff922b')
    for X,Y in zip(x[cl],y[cl]):draw.ellipse((X-1,Y-1,X+1,Y+1),fill='#00ffff')
    return im
