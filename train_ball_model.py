from pathlib import Path
import json, random, cv2, numpy as np
from PIL import Image

ROOT=Path(__file__).parent/'测试视频'/'sample'/'sample_1'
OUT=Path(__file__).parent/'ball_hog_model.npz'
SIZE=(64,64)
hog=cv2.HOGDescriptor(SIZE,(16,16),(8,8),(8,8),9)
def feat(patch):
 patch=cv2.resize(patch,SIZE)
 return hog.compute(patch).reshape(-1).astype(np.float32)
def crop_box(img,x1,y1,x2,y2,scale=1.6):
 h,w=img.shape[:2]; cx=(x1+x2)/2; cy=(y1+y2)/2; bw=max(8,(x2-x1)*scale); bh=max(8,(y2-y1)*scale)
 xa=max(0,int(cx-bw/2)); xb=min(w,int(cx+bw/2)); ya=max(0,int(cy-bh/2)); yb=min(h,int(cy+bh/2))
 return cv2.cvtColor(img[ya:yb,xa:xb],cv2.COLOR_BGR2GRAY)
positives=[]; negatives=[]; positives_seen=0; negatives_seen=0
for im_path in sorted(ROOT.glob('*.png')):
 img=np.asarray(Image.open(im_path).convert('RGB'))[:,:,::-1].copy()
 jf=im_path.with_suffix('.json')
 if jf.exists():
  data=json.loads(jf.read_text(encoding='utf-8'))
  for sh in data.get('shapes',[]):
   if sh.get('label')!='golf_ball' or len(sh.get('points',[]))<2: continue
   (x1,y1),(x2,y2)=sh['points'][:2]
   positives.append(feat(crop_box(img,x1,y1,x2,y2)))
   positives_seen+=1
 else:
  negatives_seen+=1
  hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
  mask=cv2.inRange(hsv,np.array((0,0,180)),np.array((180,100,255)))
  mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
  n,lab,stats,cent=cv2.connectedComponentsWithStats(mask,8)
  # Mine actual bright, compact distractors from every frame explicitly marked no-ball.
  for j in range(1,n):
   x,y,w,h,area=map(int,stats[j])
   if 5<=area<=1200 and y+h>=img.shape[0]*.38 and .35<=w/max(1,h)<=2.8:
    negatives.append(feat(crop_box(img,x,y,x+w,y+h)))
X=np.asarray(positives+negatives,np.float32); y=np.r_[np.ones(len(positives),np.int32),np.zeros(len(negatives),np.int32)]
rng=np.random.default_rng(17); order=rng.permutation(len(y)); X=X[order]; y=y[order]
cut=int(len(y)*.8); trainX,validX=X[:cut],X[cut:]; trainY,validY=y[:cut],y[cut:]
svm=cv2.ml.SVM_create(); svm.setType(cv2.ml.SVM_C_SVC); svm.setKernel(cv2.ml.SVM_LINEAR); svm.setC(0.15); svm.train(trainX,cv2.ml.ROW_SAMPLE,trainY)
_,pred=svm.predict(validX); pred=pred.ravel().astype(np.int32); acc=float(np.mean(pred==validY));
# Persist a compact linear model for the runtime detector.
rho,alpha,svidx=svm.getDecisionFunction(0); sv=svm.getSupportVectors(); w=(alpha.reshape(-1,1)*sv[svidx.ravel().astype(int)]).sum(axis=0).astype(np.float32); b=-float(rho)
np.savez(OUT,weight=w,bias=np.array([b],np.float32),size=np.array(SIZE),threshold=np.array([0.0],np.float32))
print(f'positive_boxes={positives_seen} negative_frames={negatives_seen} negative_crops={len(negatives)} samples={len(y)} validation_accuracy={acc:.3f} model={OUT}')
