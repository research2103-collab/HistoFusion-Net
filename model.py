import torch
from torch import nn
from torchvision.models import efficientnet_b0, swin_t, EfficientNet_B0_Weights, Swin_T_Weights
class HistoFusionNet(nn.Module):
    def __init__(self, classes=2, mode='full', pretrained=True):
        super().__init__(); self.mode=mode
        self.cnn=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None); self.cnn.classifier=nn.Identity()
        self.swin=swin_t(weights=Swin_T_Weights.DEFAULT if pretrained else None); self.swin.head=nn.Identity()
        self.cp=nn.Sequential(nn.Linear(1280,256),nn.LayerNorm(256)); self.sp=nn.Sequential(nn.Linear(768,256),nn.LayerNorm(256))
        self.mag=nn.Embedding(4,16); self.gate=nn.Linear(528,256); self.head=nn.Linear(256,classes)
    def forward(self,x,m):
        if self.mode=='cnn': return self.head(self.cp(self.cnn(x)))
        if self.mode=='swin': return self.head(self.sp(self.swin(x)))
        a,b=self.cp(self.cnn(x)),self.sp(self.swin(x))
        if self.mode=='fixed': z=(a+b)/2
        else:
            e=self.mag(m) if self.mode=='full' else a.new_zeros((len(a),16))
            g=torch.sigmoid(self.gate(torch.cat([a,b,e],1))); z=g*a+(1-g)*b
        return self.head(z)
