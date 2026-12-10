"""Local patch tool: find soft interpolated in-between frames in each SpriteForge clip.

Usage: python tools/local/sharp_frame_remap.py <dir with decoded <clip>_NNNN.png frames under ends/> <output json>
Decode frames first, e.g. ffmpeg -i video/<clip>/color.ivf -i video/<clip>/alpha.ivf -filter_complex "[0:v]format=rgb24[c];[1:v]format=gray[a];[c][a]alphamerge" ends/<clip>_%04d.png
A frame is soft when its Laplacian energy is below 0.72x both neighbours; it is mapped to a sharp neighbour.
"""
import glob, os, sys, json, numpy as np
from PIL import Image
S, OUT = sys.argv[1], sys.argv[2]
def sharp(p):
    a=np.asarray(Image.open(p).convert('L'),dtype=np.float32)[40:520]
    l=4*a[1:-1,1:-1]-a[:-2,1:-1]-a[2:,1:-1]-a[1:-1,:-2]-a[1:-1,2:]
    return float((l**2).mean())
clips=sorted({os.path.basename(p).rsplit('_',1)[0] for p in glob.glob(os.path.join(S,'ends','*_[0-9][0-9][0-9][0-9].png'))})
result={}
for c in clips:
    f=sorted(glob.glob(os.path.join(S,'ends',c+'_[0-9][0-9][0-9][0-9].png')))
    s=np.array([sharp(p) for p in f]); n=len(s)
    soft=np.zeros(n,bool)
    for i in range(n):
        nb=[s[j] for j in (i-1,i+1) if 0<=j<n]
        soft[i]= s[i] < 0.72*min(nb)
    remap=list(range(n))
    for i in range(n):
        if soft[i]:
            if i>0 and not soft[i-1]: remap[i]=i-1
            elif i+1<n and not soft[i+1]: remap[i]=i+1
    k=int(soft.sum())
    if k: result[c]=remap
    print(f"{c:>22} n={n:4d} soft={k:4d} ({100*k/n:4.1f}%)", flush=True)
json.dump({"schema":"amadeus.local.sharp-frame-remap.v1","note":"Local patch: soft interpolated in-between frames are shown as their sharp neighbour to stop sharp/blurry strobing.","clips":result}, open(OUT,'w'), separators=(',',':'))
