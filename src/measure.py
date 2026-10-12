# Замеры по каждому изображению: размер, формат, JPEG-качество, лицо (доля кадра, число лиц),
# поза (yaw/pitch/roll), освещение (яркость, контраст, асимметрия), резкость, тон кожи (ITA).
import os, sys, io, glob, math, json
import numpy as np, cv2, pandas as pd
from PIL import Image
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
from concurrent.futures import ProcessPoolExecutor

STD_LUMA=np.array([16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,14,17,22,29,51,87,80,62,18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99])
def jpeg_quality(im):
    q=getattr(im,'quantization',None)
    if not q: return np.nan
    t=np.array(q[0],dtype=float)
    best,bq=1e9,np.nan
    for Q in range(1,101):
        s=5000/Q if Q<50 else 200-2*Q
        ref=np.clip(np.floor((STD_LUMA*s+50)/100),1,255)
        # Порядок zigzag/естественный у PIL совпадает с natural; сравниваем сортированно для устойчивости
        d=np.abs(np.sort(ref)-np.sort(t)).sum()
        if d<best: best,bq=d,Q
    return bq

_yn=None
def yunet():
    global _yn
    if _yn is None: _yn=cv2.FaceDetectorYN.create('models/yunet.onnx','',(320,320),0.5,0.3,50)
    return _yn

_lm=None
def lm():
    global _lm
    if _lm is None:
        opts=vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path='models/face_landmarker.task'),
            num_faces=5, output_facial_transformation_matrixes=True, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
        _lm=vision.FaceLandmarker.create_from_options(opts)
    return _lm

def euler(M):
    R=np.array(M)[:3,:3]
    sy=math.hypot(R[0,0],R[1,0])
    pitch=math.degrees(math.atan2(R[2,1],R[2,2])); yaw=math.degrees(math.atan2(-R[2,0],sy)); roll=math.degrees(math.atan2(R[1,0],R[0,0]))
    return yaw,pitch,roll

def measure(path):
    try: return _measure(path)
    except Exception as e:
        parts=path.split(os.sep); return {'path':path,'dataset':parts[-3],'group':parts[-2],'label':'real' if parts[-2]=='real' else 'fake','broken':1,'err':str(e)[:80]}

def _measure(path):
    r={'path':path}
    parts=path.split(os.sep); r['dataset']=parts[-3]; r['group']=parts[-2]; r['label']='real' if parts[-2]=='real' else 'fake'
    raw=open(path,'rb').read(); r['bytes']=len(raw)
    im=Image.open(io.BytesIO(raw)); r['format']=im.format; r['w'],r['h']=im.size; r['jpeg_q']=jpeg_quality(im) if im.format=='JPEG' else np.nan
    rgb=np.array(im.convert('RGB')); H,W=rgb.shape[:2]
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    r['img_lum']=gray.mean(); r['img_contrast']=gray.std()
    # Детекция YuNet на исходном кадре (ловит мелкие лица) -> кроп с запасом -> ландмарки/поза MediaPipe
    det=yunet()
    sc=min(1.0,960/max(H,W)) if max(H,W)>960 else (2.0 if max(H,W)<200 else 1.0)
    im2=cv2.resize(rgb,None,fx=sc,fy=sc) if sc!=1.0 else rgb
    det.setInputSize((im2.shape[1],im2.shape[0]))
    _,faces=det.detect(cv2.cvtColor(im2,cv2.COLOR_RGB2BGR))
    faces=[] if faces is None else [f for f in faces if f[14]>=0.6]
    r['n_faces']=len(faces)
    if not faces: return r
    f=max(faces,key=lambda f:f[2]*f[3]); bx,by,bw,bh=[v/sc for v in f[:4]]; r['det_score']=float(f[14])
    x0,x1=np.clip([bx,bx+bw],0,W); y0,y1=np.clip([by,by+bh],0,H)
    r['face_frac']=max(0,(x1-x0)*(y1-y0))/(W*H); r['face_w_px']=bw
    r['face_cx']=(bx+bw/2)/W; r['face_cy']=(by+bh/2)/H
    r['face_cut']=float(bx<-2 or by<-2 or bx+bw>W+2 or by+bh>H+2)
    cx,cy,side=bx+bw/2,by+bh/2,max(bw,bh)*1.8
    X0,Y0=int(cx-side/2),int(cy-side/2); X1,Y1=int(cx+side/2),int(cy+side/2)
    pl,pt,pr,pb=max(0,-X0),max(0,-Y0),max(0,X1-W),max(0,Y1-H)
    src=cv2.copyMakeBorder(rgb,pt,pb,pl,pr,cv2.BORDER_CONSTANT,value=(127,127,127))
    crop=src[Y0+pt:Y1+pt, X0+pl:X1+pl]
    if crop.size==0: return r
    s=320/crop.shape[0]; crop=cv2.resize(crop,(320,320))
    res=lm().detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(crop)))
    if not res.face_landmarks: r['lm_fail']=1; return r
    k=0; lms=res.face_landmarks[0]
    xs=np.array([l.x for l in lms])*320/s+X0; ys=np.array([l.y for l in lms])*320/s+Y0
    r['yaw'],r['pitch'],r['roll']=euler(res.facial_transformation_matrixes[k].tolist() if hasattr(res.facial_transformation_matrixes[k],'tolist') else res.facial_transformation_matrixes[k])
    # Маска лица по выпуклой оболочке ландмарков
    mask=np.zeros((H,W),np.uint8)
    hull=cv2.convexHull(np.stack([xs,ys],1).astype(np.int32)); cv2.fillConvexPoly(mask,hull,1)
    if mask.sum()<50: return r
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(float); L=lab[...,0]*100/255; bch=lab[...,2]-128
    fm=mask.astype(bool)
    r['face_lum']=L[fm].mean(); r['face_contrast']=L[fm].std()
    r['bg_lum']=L[~fm].mean() if (~fm).sum()>100 else np.nan
    cx=int(np.clip(np.median(xs),1,W-1))
    left=L[:, :cx][fm[:, :cx]]; right=L[:, cx:][fm[:, cx:]]
    r['lr_asym']=(left.mean()-right.mean()) if len(left)>20 and len(right)>20 else np.nan  # боковой свет
    r['overexp']=(gray[fm]>=250).mean(); r['underexp']=(gray[fm]<=5).mean()
    # ITA (Individual Typology Angle) по щекам — прокси тона кожи
    ita=np.degrees(np.arctan2(L[fm]-50, bch[fm]+1e-6)); r['ita']=np.median(ita)
    # Резкость на нормированном кропе лица
    fx0,fx1,fy0,fy1=int(x0),int(x1),int(y0),int(y1)
    if fx1-fx0>16 and fy1-fy0>16:
        crop=cv2.resize(gray[fy0:fy1,fx0:fx1],(128,128),interpolation=cv2.INTER_AREA)
        r['sharp']=cv2.Laplacian(crop,cv2.CV_64F).var()
    return r

if __name__=='__main__':
    root=sys.argv[1]; out=sys.argv[2]
    files=sorted(glob.glob(f'{root}/*/*/*'))
    with ProcessPoolExecutor(10) as ex: rows=list(ex.map(measure,files,chunksize=16))
    pd.DataFrame(rows).to_csv(out,index=False); print('rows',len(rows))
