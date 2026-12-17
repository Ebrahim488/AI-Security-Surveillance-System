from features import *
from prepare_full import put,stats
for split,key,im,gt in samples('Weapon'):
 if split not in ('train','ctrain'): continue
 labels_out=[]
 for c,x,y,r,b in gt:
  x,y,r,b=np.clip([x,y,r,b],0,640)
  if r>x and b>y:labels_out.append('0 %.7f %.7f %.7f %.7f'%((x+r)/1280,(y+b)/1280,(r-x)/640,(b-y)/640))
 put('weapon','train','aux_'+key,cv2.imencode('.jpg',im)[1].tobytes(),labels_out)
print(stats)
