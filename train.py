import argparse,json,random
from pathlib import Path
import numpy as np,torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from dataset import scan,Images
from preprocessing import pipeline
from model import HistoFusionNet
from evaluate import predict,metrics

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--classes',type=int,choices=[2,8],default=2); p.add_argument('--mode',choices=['cnn','swin','fixed','adaptive','full'],default='full'); p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch',type=int,default=32); p.add_argument('--out',default='runs'); a=p.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42); device='cuda' if torch.cuda.is_available() else 'cpu'; rows=scan(a.data,a.classes); y=np.array([r[1] for r in rows]); g=np.array([r[2] for r in rows]); out=Path(a.out)/f'{a.classes}_{a.mode}'; out.mkdir(parents=True,exist_ok=True); probs=np.zeros((len(rows),a.classes)); fold_scores=[]
    for fold,(dev,test) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(y,y,g)):
        tr0,va0=next(StratifiedGroupKFold(4,shuffle=True,random_state=43).split(y[dev],y[dev],g[dev])); tr,va=dev[tr0],dev[va0]; assert not(set(g[tr])&set(g[va]) or set(g[tr])&set(g[test]) or set(g[va])&set(g[test]))
        ref=Image.open(rows[tr[0]][0]).convert('RGB'); ref.save(out/f'ref{fold}.png')
        def loader(idx,training=False): return DataLoader(Images([rows[i] for i in idx],pipeline(ref,training)),batch_size=a.batch,shuffle=training)
        tl,vl,el=loader(tr,True),loader(va),loader(test); model=HistoFusionNet(a.classes,a.mode).to(device); counts=np.bincount(y[tr],minlength=a.classes); loss=torch.nn.CrossEntropyLoss(weight=torch.tensor(len(tr)/(a.classes*np.maximum(counts,1)),dtype=torch.float32,device=device)); opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4); best=-1; wait=0; ck=out/f'fold{fold}.pt'
        for epoch in range(a.epochs):
            model.train()
            for x,m,t in tl:
                opt.zero_grad(); l=loss(model(x.to(device),m.to(device)),t.to(device)); l.backward(); opt.step()
            vy,vp=predict(model,vl,device); score=metrics(vy,vp)['report']['macro avg']['f1-score']; print(fold,epoch,score,flush=True)
            if score>best: best=score; wait=0; torch.save(model.state_dict(),ck)
            else: wait+=1
            if wait>=15: break
        model.load_state_dict(torch.load(ck,map_location=device)); ty,tp=predict(model,el,device); probs[test]=tp; fold_scores.append(metrics(ty,tp))
    result=metrics(y,probs); result['folds']=fold_scores; result['magnifications']={str(m):metrics(y[idx],probs[idx]) for i,m in enumerate([40,100,200,400]) if (idx:=np.array([r[3]==i for r in rows])).any()}; (out/'metrics.json').write_text(json.dumps(result,indent=2)); np.savez(out/'predictions.npz',y=y,probabilities=probs)
if __name__=='__main__': main()
