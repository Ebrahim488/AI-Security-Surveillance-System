from pathlib import Path
import urllib.request as u,concurrent.futures as cf,shutil,hashlib,json
sources={'hadi':('Hadi959/weapon-detection-yolov8','best.onnx'),'apex':('Apex-05/weapons-detector','yolo11l_weapon.onnx'),'scan':('steppacodes/weaponscan','best.onnx'),'suhas':('Suhas1805/Live_Anomaly_and_Weapon_Detection','Weapon_detection.onnx')}
def get(n):
 repo,file=sources[n]
 try:
  meta=json.load(u.urlopen('https://huggingface.co/api/models/'+repo+'?blobs=true'))
  info=next(f for f in meta['siblings'] if f['rfilename']==file)
  print(n,info['size'],flush=True)
  path=Path('.cache')/(n+'.onnx')
  if not path.exists():
   with u.urlopen('https://huggingface.co/'+repo+'/resolve/'+meta['sha']+'/'+file,timeout=120) as r,path.with_suffix('.part').open('wb') as f:shutil.copyfileobj(r,f)
   assert hashlib.sha256(path.with_suffix('.part').read_bytes()).hexdigest()==info['lfs']['sha256']
   path.with_suffix('.part').replace(path)
  print(n,'ready',flush=True)
 except Exception as e:print(n,type(e).__name__,getattr(e,'code',''),flush=True)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(4) as p:list(p.map(get,sources))
