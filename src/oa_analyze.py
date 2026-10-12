import json, re, collections, pandas as pd
W=json.load(open('oa_corpus.json')); ids=json.load(open('oa_dataset_ids.json'))
ids.pop('DFD (Google)',None)
def abstract(w):
    ii=w.get('abstract_inverted_index') or {}
    pos=[(p,t) for t,ps in ii.items() for p in ps]; return ' '.join(t for p,t in sorted(pos))
rows=[]
for k,w in W.items():
    a=abstract(w); t=(w.get('title') or ''); txt=(t+' '+a).lower()
    refs=set(r.split('/')[-1] for r in (w.get('referenced_works') or []))
    rows.append(dict(id=k,year=w['publication_year'],title=t,txt=txt,refs=refs,nref=len(refs),cites=w.get('cited_by_count',0)))
df=pd.DataFrame(rows)
face=df.txt.str.contains(r'\bface|facial|faces\b')
audio_only=df.txt.str.contains(r'audio|speech|voice') & ~face
img=df.txt.str.contains(r'image|frame|video|visual|picture|photo')
core=df[face & ~audio_only & (df.nref>=10)].copy()
print('all',len(df),'face-related with refs>=10',len(core), core.year.value_counts().sort_index().to_dict())
for name,lst in ids.items():
    s=set(x['id'] for x in lst)
    core[name]=core.refs.apply(lambda r: len(r & s)>0)
ds=[n for n in ids]
tab=pd.DataFrame({'cite_share':core[ds].mean(), 'n':core[ds].sum()})
by=core.groupby('year')[ds].mean().T
tab=tab.join(by).sort_values('cite_share',ascending=False)
print(tab.round(3).to_string())
# упоминания в аннотациях (включая датасеты без статьи)
pat={'FF++':r'faceforensics|ff\+\+','Celeb-DF':r'celeb-?df','DFDC':r'\bdfdc\b|deepfake detection challenge','DF40':r'\bdf40\b','OpenForensics':r'openforensics','WildDeepfake':r'wild-?deepfake',
'DeeperForensics':r'deeperforensics','ForgeryNet':r'forgerynet','DiFF':r'\bdiff\b dataset|diffusion facial forgery','GenImage':r'genimage','140k/FFHQ-StyleGAN':r'140k|ffhq','DFDC':r'\bdfdc\b'}
print({k:int(core.txt.str.contains(v).sum()) for k,v in pat.items()})
# практики анализа данных по аннотациям
prac={'Обобщение (cross-dataset/unseen)':r'cross-dataset|cross dataset|unseen|generaliz','Сжатие / деградации':r'compress|jpeg|degrad|perturbation|robust','Частотный анализ':r'frequenc|spectr|fourier|dct|wavelet',
'Демография / fairness':r'fairness|bias|demographic|gender|ethnic|skin tone|race','Поза головы':r'head pose|\bpose\b|yaw|profile|frontal','Освещение':r'illuminat|lighting|light condition|shadow',
'Размер лица / разрешение':r'resolution|face size|low-quality|low quality','Интерпретация (Grad-CAM, t-SNE)':r'grad-?cam|t-sne|saliency|interpretab|explainab','Шорткаты / ложные корреляции':r'shortcut|spurious|bias'}
core['decade']=core.year
print(pd.DataFrame({k:core.txt.str.contains(v).groupby(core.year).mean() for k,v in prac.items()}).T.round(3).assign(all=lambda x: [core.txt.str.contains(v).mean() for v in prac.values()]).to_string())
core.drop(columns=['refs','txt']).to_csv('oa_core.csv',index=False)
tab.to_csv('oa_dataset_share.csv')
