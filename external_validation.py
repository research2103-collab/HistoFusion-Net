import argparse,json
from pathlib import Path
import torch,numpy as np
from PIL import Image
from torch.utils.data import DataLoader
from dataset import Images
from model import HistoFusionNet
from preprocessing import pipeline
from evaluate import predict,metrics
p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--run',default='runs/2_full'); a=p.parse_args(); rows=[]
for folder,label in [('Benign',0),('InSitu',1),('Invasive',1)]:
    for f in sorted((Path(a.data)/folder).glob('*')):
        if f.suffix.lower() in ('.tif','.tiff','.png','.jpg'): rows.append((str(f),label,str(f),2))
assert len(rows)==300, 'Expected 300 images in Benign, InSitu, Invasive folders'
d='cuda' if torch.cuda.is_available() else 'cpu'; preds=[]
for i in range(5):
    model=HistoFusionNet(pretrained=False).to(d); model.load_state_dict(torch.load(Path(a.run)/f'fold{i}.pt',map_location=d)); ref=Image.open(Path(a.run)/f'ref{i}.png'); y,pred=predict(model,DataLoader(Images(rows,pipeline(ref)),batch_size=8),d); preds.append(pred)
print(json.dumps(metrics(y,np.mean(preds,axis=0)),indent=2))
