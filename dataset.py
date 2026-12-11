from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import re
SUBTYPES=['A','F','PT','TA','DC','LC','MC','PC']; MAGS=[40,100,200,400]
def scan(root,classes):
    rows=[]
    for p in sorted(Path(root).rglob('*.png')):
        m=re.match(r'SOB_([BM])_([A-Z]+)-(.+)-(40|100|200|400)-(\d+)\.png$',p.name,re.I)
        if m:
            b,s,patient,mag,_=m.groups(); rows.append((str(p),int(b=='M') if classes==2 else SUBTYPES.index(s),patient,MAGS.index(int(mag))))
    if not rows: raise ValueError('No BreakHis images found')
    return rows
class Images(Dataset):
    def __init__(self,rows,transform): self.rows=rows; self.transform=transform
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        p,y,g,m=self.rows[i]; return self.transform(Image.open(p).convert('RGB')),m,y
