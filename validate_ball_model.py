from pathlib import Path
import json,numpy as np
from PIL import Image
from recognition_box import RecognitionBox
root=Path(__file__).parent/'测试视频'/'sample'/'sample_1'; det=RecognitionBox(); pos=neg=hit=fp=0
for im in sorted(root.glob('*.png')):
 arr=np.asarray(Image.open(im).convert('RGB'))[:,:,::-1].copy(); jf=im.with_suffix('.json'); cand=det._candidates(arr)
 if jf.exists():
  data=json.loads(jf.read_text(encoding='utf-8')); boxes=[s['points'] for s in data.get('shapes',[]) if s.get('label')=='golf_ball']; pos+=1
  found=any(any(min(pt[0] for pt in box)<=x*arr.shape[1]<=max(pt[0] for pt in box) and min(pt[1] for pt in box)<=y*arr.shape[0]<=max(pt[1] for pt in box) for box in boxes) for x,y,a in cand)
  hit+=int(found)
 else: neg+=1; fp+=bool(cand)
print(f'positive_frames={pos} detected_in_box={hit} recall={hit/max(1,pos):.3f}; negative_frames={neg} false_positive_frames={fp} rate={fp/max(1,neg):.3f}')
