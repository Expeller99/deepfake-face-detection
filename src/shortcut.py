import pandas as pd, numpy as np, warnings
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
d=pd.read_csv('meas_all.csv')
d['is_png']=(d.format=='PNG').astype(int); d['jq']=d.jpeg_q.fillna(101)
groups={'Файл: размер, формат, JPEG, вес':['w','h','bytes','jq','is_png'],
        'Лицо в кадре: доля, положение, число лиц':['face_frac','face_w_px','face_cx','face_cy','n_faces'],
        'Поза: yaw, pitch, roll':['yaw','pitch','roll'],
        'Освещение: яркость, контраст, асимметрия':['face_lum','face_contrast','bg_lum','lr_asym','overexp','underexp','img_lum'],
        'Резкость':['sharp'],
        'Тон кожи (ITA)':['ita']}
groups['Всё вместе']=sum(groups.values(),[])
sets={'OpenForensics (Kaggle)':d[d.dataset=='openforensics'],'140k':d[d.dataset=='k140'],'DeepFakeFace':d[d.dataset=='dff'],'DF40*':d[d.dataset=='df40']}
out=[]
for sn,x in sets.items():
    y=(x.label=='fake').astype(int).values
    for gn,cols in groups.items():
        X=x[cols].values
        aucs=[]
        for seed in range(3):
            p=cross_val_predict(HistGradientBoostingClassifier(max_iter=200,learning_rate=0.05,class_weight='balanced',random_state=seed),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=seed),method='predict_proba')[:,1]
            aucs.append(roc_auc_score(y,p))
        out.append(dict(dataset=sn,group=gn,auc=np.mean(aucs),n=len(x)))
r=pd.DataFrame(out); print(r.pivot(index='group',columns='dataset',values='auc').round(3)); r.to_csv('shortcut_auc.csv',index=False)
# одиночные признаки: AUC (симметризованный) и Cliff's delta
feat=['face_frac','face_w_px','yaw','pitch','face_lum','lr_asym','sharp','ita','bytes']
rows=[]
for sn,x in sets.items():
    y=(x.label=='fake').astype(int)
    for f in feat:
        m=x[f].notna(); a=roc_auc_score(y[m],x.loc[m,f]); rows.append(dict(dataset=sn,feat=f,auc=max(a,1-a)))
print(pd.DataFrame(rows).pivot(index='feat',columns='dataset',values='auc').round(3))
