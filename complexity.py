import torch,time
from model import HistoFusionNet
m=HistoFusionNet(pretrained=False).eval(); x=torch.randn(1,3,224,224); mag=torch.tensor([2]); print('Parameters:',sum(p.numel() for p in m.parameters())); print('FP32 parameter bytes:',sum(p.numel()*p.element_size() for p in m.parameters()))
with torch.no_grad():
    for _ in range(3): m(x,mag)
    t=time.perf_counter()
    for _ in range(10): m(x,mag)
    print('CPU latency ms:',(time.perf_counter()-t)*100)
try:
    from fvcore.nn import FlopCountAnalysis
    print('Estimated FLOPs (check unsupported ops):',FlopCountAnalysis(m,(x,mag)).total())
except ImportError: print('Install fvcore for FLOP estimate')
