import numpy as np
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F
class ResizePad:
    def __call__(self,im):
        w,h=im.size; s=224/max(w,h); im=im.resize((max(1,round(w*s)),max(1,round(h*s))))
        w,h=im.size; return F.pad(im,[(224-w)//2,(224-h)//2,224-w-(224-w)//2,224-h-(224-h)//2],fill=255)
def stain_stats(im):
    od=-np.log((np.asarray(im.convert('RGB'),dtype=float).reshape(-1,3)+1)/256)
    tissue=od[(od>0.15).all(axis=1)]
    if len(tissue)<10: raise ValueError('Insufficient tissue for stain estimation')
    _,v=np.linalg.eigh(np.cov(tissue.T)); v=v[:,1:]; p=tissue@v; ang=np.arctan2(p[:,1],p[:,0]); lo,hi=np.percentile(ang,[1,99]); s=v@np.array([[np.cos(lo),np.cos(hi)],[np.sin(lo),np.sin(hi)]])
    s=s[:,np.argsort(-s[0])]; c=np.linalg.lstsq(s,od.T,rcond=None)[0]; return s,np.maximum(np.percentile(c,99,axis=1),1e-6),c
class Macenko:
    def __init__(self,ref): self.s,self.q,_=stain_stats(ref)
    def __call__(self,im):
        try:
            _,q,c=stain_stats(im); out=256*np.exp(-self.s@(c*self.q[:,None]/q[:,None]))-1
            return Image.fromarray(np.clip(out.T.reshape(np.asarray(im).shape),0,255).astype('uint8'))
        except (ValueError,np.linalg.LinAlgError): return im

def pipeline(ref,train=False):
    ops=[Macenko(ref),ResizePad()]
    if train: ops += [T.RandomHorizontalFlip(),T.RandomVerticalFlip(),T.RandomAffine(15,scale=(.9,1.1)),T.ColorJitter(.1,.1,.1)]
    return T.Compose(ops+[T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
