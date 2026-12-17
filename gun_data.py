from full_data import *
import time
repo='jsalazar/US-Real-time-gun-detection-in-CCTV-An-open-problem-dataset'
size=1485019798
url,z=remote(repo,'weapons_images_2fps.zip',size,5000000)
target=base/'gunzip'
target.mkdir(exist_ok=True)
def get(i):
 a=i*4000000
 b=min(a+4000000,size)-1
 p=target/str(i)
 if not p.is_file() or p.stat().st_size!=b-a+1:
  p.write_bytes(block(url,a,b))
 return i
if __name__=='__main__':
 with cf.ThreadPoolExecutor(5) as pool:
  for f in cf.as_completed([pool.submit(get,j) for i in range(12) for j in range(i,(size+3999999)//4000000,12)]):
   try:print(f.result(),flush=True)
   except Exception as e:print(str(e),flush=True)
