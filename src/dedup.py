# Дубликаты в Kaggle-версии OpenForensics: dHash 64 бит по всем 190 335 картинкам
import pyarrow.parquet as pq, io, numpy as np, pandas as pd
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
def dh(b):
    im=Image.open(io.BytesIO(b)).convert('L').resize((9,8),Image.BILINEAR); a=np.asarray(im,dtype=np.int16)
    return int(np.packbits((a[:,1:]>a[:,:-1]).flatten()).view('>u8')[0])
def shard(i):
    out=[]; j=0
    for b in pq.ParquetFile(f'data/of_{i}.parquet').iter_batches(batch_size=2000):
        imgs=b.column('image').to_pylist(); lab=b.column('label').to_pylist()
        for k in range(len(imgs)): out.append((i,j,lab[k],imgs[k]['path'],dh(imgs[k]['bytes']))); j+=1
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex: res=sum(ex.map(shard,range(5)),[])
    df=pd.DataFrame(res,columns=['shard','row','label','path','h']); df['label']=df.label.map({0:'fake',1:'real'})
    df.to_csv('of_hash.csv',index=False)
    print('n',len(df), df.label.value_counts().to_dict(), 'unique paths', df.path.nunique())
    g=df.groupby('h'); sz=g.size(); print('exact-hash groups >1:', (sz>1).sum(), 'images in them', sz[sz>1].sum())
    mixed=g.label.nunique(); print('hash groups with BOTH labels:', (mixed>1).sum(), 'images', sz[mixed>1].sum())
    # почти-дубликаты: расстояние Хэмминга <=4 через блоки (pigeonhole: 8 блоков по 8 бит при d<=7 хотя бы 1 совпадает)
    H=df.h.values.astype(np.uint64); pairs=set()
    for b in range(8):
        key=(H>>np.uint64(8*b))&np.uint64(255)
        s=pd.Series(np.arange(len(H))).groupby(key)
        for k,idx in s:
            idx=idx.values
            if len(idx)<2 or len(idx)>3000: continue
            hh=H[idx]; x=hh[:,None]^hh[None,:]
            d=np.unpackbits(x.view(np.uint8).reshape(len(idx),len(idx),8),axis=2).sum(2)
            ii,jj=np.where(np.triu(d<=4,1))
            for a,c in zip(idx[ii],idx[jj]): pairs.add((a,c))
    pairs=list(pairs); lab=df.label.values
    print('near-dup pairs (d<=4):',len(pairs),'cross-label pairs:',sum(lab[a]!=lab[c] for a,c in pairs), 'images involved', len(set(sum(map(list,pairs),[]))))
    pd.DataFrame(pairs,columns=['a','b']).to_csv('of_neardup_pairs.csv',index=False)
