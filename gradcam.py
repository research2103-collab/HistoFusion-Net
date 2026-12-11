import argparse,torch,numpy as np
from PIL import Image
from model import HistoFusionNet
from preprocessing import pipeline
p=argparse.ArgumentParser(); p.add_argument('--image',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--reference',required=True); p.add_argument('--mag',type=int,choices=[40,100,200,400],required=True); p.add_argument('--out',default='gradcam.png'); a=p.parse_args(); model=HistoFusionNet(pretrained=False).eval(); model.load_state_dict(torch.load(a.checkpoint,map_location='cpu')); acts=[]; grads=[]
def hook(mod,inp,out):
    acts.append(out); out.register_hook(lambda g: grads.append(g))
h=model.cnn.features[-1].register_forward_hook(hook); im=Image.open(a.image).convert('RGB'); x=pipeline(Image.open(a.reference).convert('RGB'))(im).unsqueeze(0); z=model(x,torch.tensor([[40,100,200,400].index(a.mag)])); z[0,z.argmax(1).item()].backward(); cam=(acts[0]*grads[0].mean((2,3),keepdim=True)).sum(1).relu().detach()[0]; cam=cam/(cam.max()+1e-8); import matplotlib.pyplot as plt
base=(x[0]*torch.tensor([.229,.224,.225])[:,None,None]+torch.tensor([.485,.456,.406])[:,None,None]).permute(1,2,0).numpy().clip(0,1); plt.imshow(base); plt.imshow(cam.numpy(),cmap='jet',alpha=.45,extent=(0,224,224,0)); plt.axis('off'); plt.savefig(a.out,bbox_inches='tight'); h.remove()
