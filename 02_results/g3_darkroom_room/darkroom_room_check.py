import sys; sys.path.insert(0,"src")
import numpy as np, pandas as pd
from boardmem import darkroom as D, darkroom_select as SL
rows=[]
for H in (32,100):
  for st in D.SETTINGS:
    for i in range(2000):
      mem,g=D.build_instance(9_990_000+i,st,H,np.arange(D.NS)); pub=D.public(mem)
      rew=set(int(x) for x in pub["s2"][pub["r"]>0])
      seen = g in rew
      pq=SL.point_belief(pub); pt = pq.sum()>0 and int(pq.argmax())==g
      bq=SL.bayes_belief(pub,16.0); bt = int(bq.argmax())==g and bq.max()>2/D.NS
      stale = len(rew-{g})>0
      rows.append(dict(H=H,setting=st,seen=seen,point_ok=pt,bayes_ok=bt,room=seen and not pt,stale_unseen=stale and not seen))
R=pd.DataFrame(rows)
print((R.groupby(["H","setting"]).mean()*100).round(1))
print((R.groupby("H").mean(numeric_only=True)*100).round(1)); import sys as _s; R.groupby(["H","setting"]).mean().mul(100).round(2).to_csv(_s.argv[1]+"/room_by_setting.csv"); R.groupby("H").mean(numeric_only=True).mul(100).round(2).to_csv(_s.argv[1]+"/room_pooled.csv")
