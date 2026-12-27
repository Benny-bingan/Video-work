"""Trained golf-ball candidate classifier plus short-term flight-motion gate."""
import math, time
from collections import deque
from pathlib import Path
import cv2
import numpy as np

MODEL=Path(__file__).with_name('ball_hog_model.npz')
class RecognitionBox:
    def __init__(self):
        d=np.load(MODEL); self.weight=d['weight'].astype(np.float32); self.bias=float(d['bias'][0])
        self.hog=cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9)
        self.history=deque(maxlen=8); self.last_hit=0.0
    def _features(self,gray,x,y,w,h):
        H,W=gray.shape; cx=x+w/2; cy=y+h/2; side=max(32,w*1.7,h*1.7)
        xa=max(0,int(cx-side/2)); xb=min(W,int(cx+side/2)); ya=max(0,int(cy-side/2)); yb=min(H,int(cy+side/2))
        crop=gray[ya:yb,xa:xb]
        if crop.size==0:return None
        crop=cv2.resize(crop,(64,64),interpolation=cv2.INTER_AREA if crop.shape[0]>64 else cv2.INTER_CUBIC)
        return self.hog.compute(crop).reshape(-1).astype(np.float32)
    def _candidates(self,frame):
        H,W=frame.shape[:2]; hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        mask=cv2.inRange(hsv,np.array((0,0,180)),np.array((180,100,255)))
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
        n,labels,stats,cent=cv2.connectedComponentsWithStats(mask,8); gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); out=[]
        for i in range(1,n):
            x,y,w,h,area=map(int,stats[i])
            if area<5 or area>max(1200,int(W*H*.003)) or y+h<H*.38: continue
            if not .35<=w/max(1,h)<=2.8: continue
            feat=self._features(gray,x,y,w,h)
            if feat is not None and float(feat@self.weight+self.bias)>0:
                out.append((float(cent[i][0]/W),float(cent[i][1]/H),area))
        return out
    def detect(self,frame):
        now=time.monotonic(); cur=self._candidates(frame); diag=math.hypot(frame.shape[1],frame.shape[0]); hit=False
        for x,y,a in cur:
            for prev_t,prevs in self.history:
                dt=now-prev_t
                if dt<=0 or dt>.16: continue
                for px,py,pa in prevs:
                    dist=math.hypot(x-px,y-py)*diag
                    if py>.48 and dist/dt>max(180,diag*.12): hit=True; break
                if hit:break
            if hit:break
        self.history.append((now,cur))
        if hit and now-self.last_hit>2.0:
            self.last_hit=now; return True
        return False
    def close(self): self.history.clear()
