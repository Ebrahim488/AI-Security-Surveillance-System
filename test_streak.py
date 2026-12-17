from app import MIN_HITS, MultiObjectTracker, update_tracks
tracker=MultiObjectTracker('Weapon')
detection={'class':'handgun','confidence':.9,'bbox':[10,10,100,100]}
out=[]
for present in [1,1,0,1,1,1,1,1,1,0]:
    visible=update_tracks(tracker,[detection] if present else [])
    out.append(any(t.streak>=MIN_HITS for t in visible))
assert out==[False]*7+[True,True,False],out
print(out)
