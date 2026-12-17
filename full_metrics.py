"""Evaluate single-category detections in normalized coordinates, without tracking."""
from pathlib import Path
import csv,json,sys
if __name__ == '__main__' and sys.argv[2:3] in (['trained'], ['coco_proxy']):
    from train_full import YOLO
import cv2,numpy as np
base=Path('.cache/full')

def iou(box,b):
    inter=np.maximum(0,np.minimum(box[2:],b[:,2:])-np.maximum(box[:2],b[:,:2])).prod(1)
    return inter/(np.maximum(1e-9,np.prod(box[2:]-box[:2])+(b[:,2:]-b[:,:2]).prod(1)-inter))
def evaluate(n,version,model):
    cutoff=.35 if n=='weapon' else .25
    conf=[];matches=[];total=0;images=0
    tests=sorted((base/n/'images/test').glob('*.jpg'))
    assert tests
    for path in tests:
        im=cv2.imread(str(path))
        h,w=im.shape[:2]
        gt=[]
        for row in (base/n/'labels/test'/(path.stem+'.txt')).read_text().splitlines():
            _,x,y,a,b=map(float,row.split())
            gt.append([x-a/2,y-b/2,x+a/2,y+b/2])
        gt=np.array(gt).reshape(-1,4)
        total+=len(gt);images+=1
        if version=='previous':
            out=model.run(None,{model.get_inputs()[0].name:cv2.dnn.blobFromImage(im,1/255,(640,640),swapRB=True)})[0][0]
            if n=='vehicle':
                scores=out[:,5:]*out[:,4:5]
            else:
                out=out.T;scores=out[:,4:14]
            ids=scores.argmax(1);prob=scores.max(1)
            keep=prob>=.001
            if n=='weapon':keep &= np.isin(ids,[2,3,5,6,8,9])
            boxes=out[keep,:4]/640
            boxes[:,:2]-=boxes[:,2:]/2
            prob=prob[keep]
            idx=cv2.dnn.NMSBoxes(boxes.tolist(),prob.tolist(),.00099,.45) if len(boxes) else []
            boxes[:,2:]+=boxes[:,:2]
            pred=[(float(prob[i]),boxes[i].clip(0,1)) for i in idx[:300]]
        else:
            classes=([2,3,5,7] if n=='vehicle' else [43]) if version=='coco_proxy' else None
            res=model.predict(im,device=0,verbose=False,conf=.001,iou=.45,classes=classes,agnostic_nms=True,imgsz=640,rect=False,max_det=300)[0]
            pred=[(float(r[4]),r[:4]/[w,h,w,h]) for r in res.boxes.data.cpu().numpy()]
        used=np.zeros((10,len(gt)),bool)
        for p,box in sorted(pred,key=lambda x:-x[0]):
            ok=np.zeros(10,bool)
            if len(gt):
                q=iou(box,gt)
                for j in range(10):
                    scores=np.where(used[j],-1.,q)
                    k=scores.argmax()
                    if scores[k]>=(50+j*5)/100:
                        used[j,k]=True;ok[j]=True
            matches.append(ok);conf.append(p)
    assert total>0
    order=np.argsort(-np.array(conf),kind='stable')
    mat=np.array(matches).reshape(-1,10)[order]
    t=mat.cumsum(0)
    aps=[]
    for j in range(10):
        recall=t[:,j]/total
        precision=t[:,j]/np.arange(1,len(t)+1)
        interp=np.r_[np.maximum.accumulate(precision[::-1])[::-1],0.]
        aps.append(float(interp[np.searchsorted(recall,np.linspace(0,1,101))].mean()))
    records=[]
    for cutoff in [cutoff,.85 if n=='weapon' else .70]:
        tp=int(mat[np.array(conf)[order]>=cutoff,0].sum())
        fp=int((np.array(conf)>=cutoff).sum()-tp)
        record=dict(task=n,version=version,images=images,objects=total,threshold=cutoff,tp=tp,fp=fp,fn=total-tp,
            precision=tp/(tp+fp) if tp+fp else None,recall=tp/total,f1=2*tp/(total+tp+fp),AP50=aps[0],AP50_95=float(np.mean(aps)))
        print(json.dumps(record),flush=True)
        records.append(record)
    (base/(n+'_'+version+'.json')).write_text(json.dumps(records))
    rows=[json.loads(x.read_text()) for x in sorted(base.glob('*.json')) if x.stem.endswith(('_previous','_coco_proxy','_trained'))]
    rows=[rec for group in rows for rec in (group if isinstance(group,list) else [group])]
    with open('full_metrics.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=record.keys());writer.writeheader();writer.writerows(rows)
if __name__=='__main__':
    n,version=sys.argv[1:3]
    if version=='previous':
        from features import session,onnx
        model=session(onnx.load('.cache/'+n.title()+'.onnx'))
    else:
        model=YOLO(str(base/'yolo11s.pt' if version=='coco_proxy' else base/'runs'/n/'weights/best.pt'))
    evaluate(n,version,model)
