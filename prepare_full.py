from full_data import base,Slice
import xml.etree.ElementTree as ET
import csv,io,random,collections,hashlib,sys
from pathlib import Path
from functools import lru_cache
stats=collections.Counter()
def box(a,b,c,d,w,h):
 a,b,c,d=max(0,a/w),max(0,b/h),min(1,c/w),min(1,d/h)
 if c<=a or d<=b:return None
 return '0 %.7f %.7f %.7f %.7f'%((a+c)/2,(b+d)/2,c-a,d-b)
def put(n,s,key,jpg,labels):
 dest=base/n
 for kind in ('images','labels'):(dest/kind/s).mkdir(exist_ok=True,parents=True)
 labels=[x for x in labels if x]
 (dest/'images'/s/(key+'.jpg')).write_bytes(jpg)
 (dest/'labels'/s/(key+'.txt')).write_text('\n'.join(labels))
 stats[n,s,'images']+=1
 stats[n,s,'objects']+=len(labels)
def vehicles():
 import vehicles_data as vd
 names=sorted(vd.groups)
 if len(names)!=60 or any(not (vd.dest/n).is_file() for n in names):
  raise SystemExit('Incomplete vehicle archive. Run vehicles_data.py and retry.')
 random.Random(724).shuffle(names)
 for rank,name in enumerate(names):
  path=vd.dest/name
  split='test' if rank<8 else 'val' if rank<16 else 'train'
  items=vd.groups[name]
  vd.z.fp=Slice(path.read_bytes(),items[0].header_offset)
  labs=collections.defaultdict(list)
  for r in csv.DictReader(io.StringIO(vd.z.read(items[0]).decode())):
   labs[r['filename']].append(box(*[float(r[k]) for k in ('xmin','ymin','xmax','ymax','width','height')]))
  for x in items[1:65]:
   short=Path(x.filename)
   put('vehicle',split,name+'_'+short.stem,vd.z.read(x),labs[short.name])
def weapons():
 import gun_data as gd
 if any(not (gd.target/str(i)).is_file() for i in range((gd.size+3999999)//4000000)):
  raise SystemExit('Incomplete weapon archive. Run gun_data.py and retry.')
 @lru_cache(3)
 def data(i):return (gd.target/str(i)).read_bytes()
 z=gd.z
 for x in z.infolist():
  if not x.filename.endswith('.xml'):continue
  image=z.getinfo(x.filename[:-4]+'.jpg')
  a=image.header_offset//4000000;b=(x.header_offset+x.compress_size+180)//4000000
  b=min(b,(gd.size-1)//4000000)
  z.fp=Slice(b''.join(data(i) for i in range(a,b+1)),a*4000000)
  xml=ET.fromstring(z.read(x))
  w,h=[float(xml.findtext('size/'+k)) for k in ['width','height']]
  labels=[]
  for obj in xml.findall('object'):
   kind=obj.findtext('name').lower().strip()
   stats['source',kind]+=1
   if kind not in ('handgun','short_rifle','knife','long_rifle','rifle','gun','shotgun'):continue
   labels.append(box(*[float(obj.findtext('bndbox/'+k)) for k in ['xmin','ymin','xmax','ymax']],w,h))
  cam=Path(x.filename).name[:4]
  split={'Cam1':'val','Cam5':'test','Cam7':'train'}[cam]
  put('weapon',split,cam+'_'+hashlib.sha256(x.filename.encode()).hexdigest()[:16],z.read(image),labels)
def config(n):
 (base/n/'data.yaml').write_text('path: '+(base/n).resolve().as_posix()+'\ntrain: images/train\nval: images/val\ntest: images/test\nnames: ['+n+']\n')
if __name__=='__main__':
 for n,fn in [('vehicle',vehicles),('weapon',weapons)]:
  if not sys.argv[1:] or n in sys.argv[1:]:
   fn()
   config(n)
   print(stats,flush=True)
