from pathlib import Path
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import cv2,onnx,numpy as np, json,hashlib,sys
from onnx import numpy_helper as nh
from app import ort,nvidia
R=Path('.cache')
D=R/'tuning'
cv2.setNumThreads(2)

def video_data():
    annotations=json.loads((D/'train.json').read_text())
    mapping=json.loads((R/'frames.json').read_text())
    ground={}
    for a in annotations['annotations']:
        if a['category_id']==2 and not a.get('ignore'):
            x,y,w,h=a['bbox']
            ground.setdefault(a['image_id'],[]).append([3,x*2,y*640/240,(x+w)*2,(y+h)*640/240])
    for path in sorted(D.glob('*.mp4')):
        name=path.stem
        split='cval' if name in ['Robbery012','Robbery046'] else 'ctrain'
        frames={int(k):i for i,k in mapping[name] if i in ground}
        assert frames,name
        v=cv2.VideoCapture(str(path))
        for k in range(max(frames)+1):
            assert v.grab()
            if k in frames:
                ok,im=v.retrieve()
                assert ok and im.shape[:2]==(240,320)
                yield split,name+'_'+str(k),im,np.array(ground[frames[k]])
        v.release()

def labels(p,n):
    gt=[]
    for row in p.read_text().splitlines():
        if not row.strip():continue
        c,*v=map(float,row.split())
        if n=='Weapon' and c not in [2,3,5,6,8,9]:continue
        if len(v)==4:
            x,y,w,h=v
            box=[x-w/2,y-h/2,x+w/2,y+h/2]
        else:box=[min(v[::2]),min(v[1::2]),max(v[::2]),max(v[1::2])]
        gt.append([c,*[a*640 for a in box]])
    return np.asarray(gt).reshape(-1,5)

def samples(n):
    full=Path(chr(92)*2+'?'+chr(92)+str(R.resolve()))/n/'test/images'
    seen={hashlib.sha256(p.read_bytes()).digest() for p in full.iterdir()}
    for split in ['valid','train']:
        for p in sorted((D/n/split).glob('*.jpg')):
            data=p.read_bytes()
            key=hashlib.sha256(data).digest()
            if key in seen:continue
            seen.add(key)
            yield split,p.stem,cv2.imdecode(np.frombuffer(data,np.uint8),1),labels(p.with_suffix('.txt'),n)
    if n=='Weapon':yield from video_data()

def heads(m,n):
    prefix='model.24.m.' if n=='Vehicle' else 'model.23.cv3.'
    return [next(x for x in m.graph.node if x.op_type=='Conv' and x.input[1]==prefix+str(i)+('.weight' if n=='Vehicle' else '.2.weight')) for i in range(3)]

def session(m):
    opt=ort.SessionOptions()
    opt.enable_mem_pattern=False
    opt.log_severity_level=3
    s=ort.InferenceSession(m.SerializeToString(),opt,providers=[('DmlExecutionProvider',{'device_id':nvidia()[0]})])
    assert s.get_providers()[0]=='DmlExecutionProvider'
    s.disable_fallback()
    return s

def overlap(boxes,gt):
    if not len(gt):return np.zeros(len(boxes))
    b=boxes[:,None,:]
    inter=np.maximum(0,np.minimum(b[:,:,2:],gt[:,2:])-np.maximum(b[:,:,:2],gt[:,:2])).prod(2)
    return (inter/np.maximum(1e-7,(b[:,:,2:]-b[:,:,:2]).prod(2)+(gt[:,2:]-gt[:,:2]).prod(1)-inter)).max(1)

def extract(n):
    m=onnx.load(R/(n+'.onnx'))
    nodes=heads(m,n)
    params={x.name:nh.to_array(x) for x in m.graph.initializer}
    del m.graph.output[1:]
    for i,node in enumerate(nodes):
        m.graph.output.append(onnx.helper.make_tensor_value_info(node.input[0],1,[1,params[node.input[1]].shape[1],80>>i,80>>i]))
    s=session(m)
    dest=D/(n+('_dense' if n=='Weapon' else '_features'))
    dest.mkdir(exist_ok=True)
    counts={}
    for split,key,im,gt in samples(n):
        path=dest/(split+'_'+key+'.npz')
        counts[split]=counts.get(split,0)+1
        if path.exists():continue
        blob=cv2.dnn.blobFromImage(im,1/255,(640,640),swapRB=True)
        result=s.run(None,{s.get_inputs()[0].name:blob})
        raw=result[0][0] if n=='Vehicle' else result[0][0].T
        anchor_count=3 if n=='Vehicle' else 1
        boxes=raw[:,:4].copy()
        boxes[:,:2]-=boxes[:,2:]/2
        boxes[:,2:]+=boxes[:,:2]
        target=gt if n=='Vehicle' else gt[gt[:,0]==3]
        quality=overlap(boxes,target[:,1:])
        data={'gt':gt}
        offset=0
        for i,node in enumerate(nodes):
            feat=result[1+i][0].reshape(result[1+i].shape[1],-1).T
            for j in range(anchor_count):
                ch=j*12+4 if n=='Vehicle' else 3
                sl=slice(offset,offset+len(feat))
                offset+=len(feat)
                pred=raw[sl]
                score=pred[:,ch%12] if n=='Vehicle' else pred[:,7]
                q=quality[sl]
                select=np.unique(np.r_[np.argpartition(score,-40)[-40:],np.where((score>.005)|(q>=.4))[0]])
                if n=='Weapon':
                    select=np.arange(len(feat))
                x=feat[select]
                w=params[node.input[1]][ch,:,0,0]
                logit=x@w+params[node.input[2]][ch]
                assert np.max(np.abs(1/(1+np.exp(-np.clip(logit,-50,50)))-score[select]))<.002
                data[f'x{i}{j}']=x.astype(np.float16) if n=='Weapon' else x
                data[f'p{i}{j}']=pred[select,:12 if n=='Vehicle' else 14]
                data[f'q{i}{j}']=q[select]
        assert offset==len(raw)
        np.savez(path,**data)
        if sum(counts.values())%100==0:print(n,counts,flush=True)
    print(n,counts,flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:extract(n)
