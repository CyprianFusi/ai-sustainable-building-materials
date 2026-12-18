"""Exact interventional Shapley attribution over a small explicit background sample."""
import math
import numpy as np
from .physics import FEATURES
def shapley(suite,x,background,model="hybrid"):
    x=np.asarray(x); bg=np.asarray(background); n=len(FEATURES)
    batch=[]
    for mask in range(1<<n):
        z=bg.copy()
        idx=[j for j in range(n) if mask&(1<<j)]
        z[:,idx]=x[idx]; batch.append(z)
    vals=suite.predict(model,np.vstack(batch)).reshape(1<<n,len(bg)).mean(1)
    phi=np.zeros(n)
    for j in range(n):
        for mask in range(1<<n):
            if mask&(1<<j): continue
            s=mask.bit_count()
            weight=math.factorial(s)*math.factorial(n-s-1)/math.factorial(n)
            phi[j]+=weight*(vals[mask|(1<<j)]-vals[mask])
    return {"base":float(vals[0]),"prediction":float(vals[-1]),"contributions":dict(zip(FEATURES,map(float,phi)))}
