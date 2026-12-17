from full_data import *
url,z=vehicle()
dest=base/'vehzip'
dest.mkdir(exist_ok=True)
groups={}
for x in z.infolist():
 if x.filename.endswith(('.jpg','.csv')):
  group=x.filename.split('/')[0]
  if not group.startswith('detrac_') or not group.replace('_','').isalnum():
   raise ValueError('Invalid sequence name')
  groups.setdefault(group,[]).append(x)
def get(name):
 items=groups[name]
 path=dest/name
 a=items[0].header_offset
 end=items[64].header_offset+items[64].compress_size+512
 if not path.exists():path.write_bytes(block(url,a,end))
 return name
if __name__=='__main__':
 with cf.ThreadPoolExecutor(4) as pool:
  for f in cf.as_completed([pool.submit(get,n) for n in groups]):
   try:print(f.result(),flush=True)
   except Exception as e:print(str(e),flush=True)
