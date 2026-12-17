import collections, io, zipfile, json, urllib.request as u, concurrent.futures as cf
from pathlib import Path

base=Path('.cache/full')
base.mkdir(parents=True,exist_ok=True)

class Slice(io.BytesIO):
 """Give a downloaded ZIP range the original archive's file offsets."""
 def __init__(self,b,offset):
  self.offset=offset
  super().__init__(b)
 def tell(self):return super().tell()+self.offset
 def seek(self,n,whence=0):
  return super().seek(n-self.offset if whence==0 else n,whence)+self.offset
def block(url,a,b):
 for retry in range(4):
  try:
   req=u.Request(url,headers={'Range':f'bytes={a}-{b}'})
   with u.urlopen(req,timeout=80) as r:
    assert r.status==206 and r.headers['Content-Range'].startswith('bytes '+str(a)+'-')
    data=r.read()
    assert len(data)==b-a+1
    return data
  except Exception as e:
   if retry==3:raise RuntimeError((type(e).__name__,getattr(e,'code',None))) from None
def remote(repo,file,size,extent):
 url='https://huggingface.co/datasets/'+repo+'/resolve/main/'+file
 path=base/(file+'.tail')
 if not path.exists():path.write_bytes(block(url,size-extent,size-1))
 return url,zipfile.ZipFile(Slice(path.read_bytes(),size-extent))
def vehicle():
 return remote('abhineet123/ua_detrac','ua_detrac_training_set.zip',5630247258,16000000)
def gun():
 url='https://huggingface.co/api/datasets/jsalazar/US-Real-time-gun-detection-in-CCTV-An-open-problem-dataset'
 data=json.load(u.urlopen(url,timeout=60))
 print('gun',len(data['siblings']),data['siblings'][:8],flush=True)
def inspect():
 url,z=vehicle()
 print(len(z.infolist()),z.namelist()[:5],collections.Counter(Path(x).suffix for x in z.namelist()).most_common(10),flush=True)
 print([x for x in z.namelist() if x.endswith(('.xml','.txt','.csv','.json'))][:8])
if __name__=='__main__':
 with cf.ThreadPoolExecutor(2) as p:list(p.map(lambda fn:fn(),[inspect,gun]))
