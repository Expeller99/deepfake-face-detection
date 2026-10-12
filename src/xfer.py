# Трудность датасетов и перенос: единый препроцессинг (кроп лица x1.3 по YuNet, 256px, JPEG q90)
import os, glob, io, numpy as np, pandas as pd, cv2, warnings
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from skimage.feature import local_binary_pattern
warnings.filterwarnings('ignore')
_yn=None
def det():
    global _yn
    if _yn is None: _yn=cv2.FaceDetectorYN.create('models/yunet.onnx','',(320,320),0.5,0.3,50)
    return _yn
def radial(mag,nb=64):
    h,w=mag.shape; y,x=np.indices((h,w)); r=np.hypot(x-w/2,y-h/2); r=(r/r.max()*(nb-1)).astype(int)
    return np.bincount(r.ravel(),mag.ravel(),nb)/np.maximum(np.bincount(r.ravel(),None,nb),1)
def feat(path):
    try:
        im=np.array(Image.open(path).convert('RGB')); H,W=im.shape[:2]
        s=min(1.0,960/max(H,W)) if max(H,W)>960 else (2.0 if max(H,W)<200 else 1.0)
        im2=cv2.resize(im,None,fx=s,fy=s) if s!=1 else im
        d=det(); d.setInputSize((im2.shape[1],im2.shape[0])); _,f=d.detect(cv2.cvtColor(im2,cv2.COLOR_RGB2BGR))
        if f is None or len(f)==0: return None
        f=max(f,key=lambda f:f[2]*f[3]); bx,by,bw,bh=[v/s for v in f[:4]]
        cx,cy,side=bx+bw/2,by+bh/2,max(bw,bh)*1.3
        X0,Y0,X1,Y1=int(cx-side/2),int(cy-side/2),int(cx+side/2),int(cy+side/2)
        pl,pt,pr,pb=max(0,-X0),max(0,-Y0),max(0,X1-W),max(0,Y1-H)
        src=cv2.copyMakeBorder(im,pt,pb,pl,pr,cv2.BORDER_REFLECT)
        crop=cv2.resize(src[Y0+pt:Y1+pt,X0+pl:X1+pl],(256,256),interpolation=cv2.INTER_AREA)
        b=io.BytesIO(); Image.fromarray(crop).save(b,'JPEG',quality=90); crop=np.array(Image.open(b))
        g=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY).astype(np.float32)
        res=g-cv2.medianBlur(g.astype(np.uint8),3).astype(np.float32)
        fft=radial(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(res)))))
        lbp=np.histogram(local_binary_pattern(g.astype(np.uint8),8,1,'uniform'),bins=10,range=(0,10),density=True)[0]
        lab=cv2.cvtColor(crop,cv2.COLOR_RGB2LAB).reshape(-1,3).astype(float)
        col=np.r_[lab.mean(0),lab.std(0)]
        return np.r_[fft,lbp,col], int(min(bw,bh)), path
    except Exception: return None
def load(ds, real_dirs, fake_dirs, nmax=1500):
    rows=[]
    for lab,dirs in [(0,real_dirs),(1,fake_dirs)]:
        fs=sorted(sum([glob.glob(f'data/samples/{ds}/{d}/*') for d in dirs],[]))
        rng=np.random.default_rng(0); fs=list(rng.permutation(fs)[:nmax])
        with ProcessPoolExecutor(10) as ex:
            for r in ex.map(feat,fs,chunksize=16):
                if r: rows.append((r[0],lab,r[1]))
    X=np.stack([r[0] for r in rows]); y=np.array([r[1] for r in rows]); return X,y
if __name__=='__main__':
    D={'OpenForensics':('openforensics',['real'],['fake']),
       'MFFI (2025)':('mffi',['real'],['fake']),
       '140k (StyleGAN)':('k140',['real'],['fake']),
       'DeepFakeFace (SD)':('dff',['real'],['fake_inpainting','fake_insight','fake_text2img'])}
    data={k:load(*v) for k,v in D.items()}
    for k,(X,y) in data.items(): print(k, X.shape, np.bincount(y))
    models={'FFT+LR':lambda: make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.5)),
            'FFT+LBP+цвет, бустинг':lambda: HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05)}
    out=[]
    for mn,mk in models.items():
        for tr,(Xt,yt) in data.items():
            ft=lambda m,X: m[:, :64] if mn=='FFT+LR' else m
            p=cross_val_predict(mk(),ft(Xt,0),yt,cv=StratifiedKFold(5,shuffle=True,random_state=0),method='predict_proba')[:,1]
            out.append(dict(model=mn,train=tr,test=tr,auc=roc_auc_score(yt,p)))
            m=mk().fit(ft(Xt,0),yt)
            for te,(Xe,ye) in data.items():
                if te==tr: continue
                out.append(dict(model=mn,train=tr,test=te,auc=roc_auc_score(ye,m.predict_proba(ft(Xe,0))[:,1])))
    r=pd.DataFrame(out); r.to_csv('xfer.csv',index=False)
    for mn in models: print('\n',mn); print(r[r.model==mn].pivot(index='train',columns='test',values='auc').round(3).to_string())
