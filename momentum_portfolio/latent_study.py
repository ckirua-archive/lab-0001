"""Multi-timeframe PCA + ridge return model; no moving-average crossover signals."""
import json
import numpy as np
from portfolio_momentum import ASSETS,data,ewma,hma

def lag_return(log,h):
 out=np.full_like(log,np.nan); out[h:]=log[h:]-log[:-h]; return out
def volatility(log,h):
 r=np.diff(log,axis=0,prepend=np.nan); out=np.full_like(log,np.nan)
 for i in range(h,len(log)): out[i]=np.nanstd(r[i-h:i],axis=0)
 return out
def features(close):
 log=np.log(close); cols=[]
 for h in (1,4,24,72): cols.append(lag_return(log,h))
 for h in (24,72): cols.append(volatility(log,h))
 for h in (24,72): cols.append(log-np.column_stack([ewma(log[:,j],h) for j in range(log.shape[1])]))
 for h in (48,96): cols.append(log-np.column_stack([hma(log[:,j],h) for j in range(log.shape[1])]))
 return np.stack(cols,axis=2)
def fit_predict(x,y,split,components,ridge):
 n,a,f=x.shape; valid=np.isfinite(x).all(2); train=(np.arange(n)[:,None]<split)&valid&np.isfinite(y)
 xt=x[train]; yt=y[train]; mean=xt.mean(0); std=xt.std(0); z=(x-mean)/np.maximum(std,1e-8); u,s,v=np.linalg.svd(z[train],full_matrices=False); basis=v[:components].T
 zall=z@basis; design=np.column_stack([np.ones(len(xt)),(z[train]@basis)]); coef=np.linalg.solve(design.T@design+ridge*np.eye(components+1),design.T@yt)
 return np.concatenate([np.ones((n,a,1)),zall],axis=2)@coef, float((s[:components]**2).sum()/(s**2).sum())
def backtest(pred,close,split,fee_bps=20):
 eq=1.; w=np.zeros(close.shape[1]); curve=[]; turns=[]
 for i in range(split,len(close)-25):
  if i%24==0:
   nw=np.zeros_like(w); j=int(np.argmax(pred[i]));
   if pred[i,j]>0: nw[j]=1.
   turn=np.abs(nw-w).sum(); eq*=1-turn*fee_bps/1e4; w=nw; turns.append(turn)
  eq*=float(np.exp((np.log(close[i+1])-np.log(close[i]))@w));curve.append(eq)
 dd=np.array(curve)/np.maximum.accumulate(curve)-1 if curve else [0]
 return {'return':eq-1,'max_drawdown':float(np.min(dd)),'rebalances':len(turns),'mean_turnover':float(np.mean(turns)) if turns else 0.}
def main():
 ts,close=data(); x=features(close); y=np.full_like(close,np.nan); y[:-24]=np.log(close[24:]/close[:-24]); split=len(ts)*2//3; rows=[]
 for k in (2,3,4,6):
  for ridge in (.1,1.,10.):
   p,explained=fit_predict(x,y,split,k,ridge); rows.append({'components':k,'ridge':ridge,'explained_variance':explained,'holdout':backtest(p,close,split)})
 out={'assets':ASSETS,'split_index':split,'features':['return_1h','return_4h','return_24h','return_72h','vol_24h','vol_72h','ewma_displacement_24h','ewma_displacement_72h','hma_displacement_48h','hma_displacement_96h'],'rows':rows};open('latent_study.json','w').write(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
