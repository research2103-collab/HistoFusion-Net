import numpy as np
import torch
from sklearn.metrics import classification_report,confusion_matrix,roc_auc_score,accuracy_score
@torch.no_grad()
def predict(model,loader,device):
    model.eval(); ys=[]; ps=[]
    for x,m,y in loader:
        ps.extend(model(x.to(device),m.to(device)).softmax(1).cpu().numpy()); ys.extend(y.numpy())
    return np.array(ys),np.array(ps)
def metrics(y,p):
    pred=p.argmax(1); cm=confusion_matrix(y,pred,labels=list(range(p.shape[1]))); result={'accuracy':accuracy_score(y,pred),'confusion_matrix':cm.tolist(),'report':classification_report(y,pred,output_dict=True,zero_division=0)}
    if p.shape[1]==2:
        tn,fp,fn,tp=cm.ravel(); result['specificity']=float(tn/max(1,tn+fp))
    try: result['auc']=roc_auc_score(y,p[:,1]) if p.shape[1]==2 else roc_auc_score(y,p,multi_class='ovr',average='macro')
    except ValueError: result['auc']=None
    return result
