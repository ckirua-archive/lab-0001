"""Five-minute raw-trade VWAP, flow, volatility, and latent portfolio research."""
import sys,json
from pathlib import Path
import numpy as np
_ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(_ROOT/'stink-quoter'))
from stink_quoter.data.kraken import load_trades
from latent_study import fit_predict,backtest
ASSETS=('BTC','ETH','SOL','HYPE'); STEP=300
def bars(asset):
 t=load_trades(asset,source='local',limit=None); b=(t.ts//STEP).astype(np.int64)*STEP; u,idx=np.unique(b,return_index=True); vol=np.add.reduceat(t.volume,idx); pv=np.add.reduceat(t.price*t.volume,idx); signed=np.add.reduceat(t.volume*np.where(t.side=='b',1.,-1.),idx); return u,pv/vol,vol,signed/vol
def roll(x,n):
 out=np.full_like(x,np.nan,dtype=float)
 for i in range(n,len(x)): out[i]=np.mean(x[i-n:i],axis=0)
 return out
def load():
 raw=[bars(a) for a in ASSETS]; ts=raw[0][0]
 for x,*_ in raw[1:]: ts=np.intersect1d(ts,x)
 close=[]; volume=[]; flow=[]
 for x,p,v,f in raw:
  ix=np.searchsorted(x,ts);close.append(p[ix]);volume.append(v[ix]);flow.append(f[ix])
 return ts,np.column_stack(close),np.column_stack(volume),np.column_stack(flow)
def features(close,vol,flow):
 log=np.log(close);cols=[]
 for h in (1,12,48,288):
  z=np.full_like(log,np.nan);z[h:]=log[h:]-log[:-h];cols.append(z)
 for h in (12,48):
  vwap=roll(close,h);cols.append(log-np.log(vwap));cols.append(roll(flow,h))
 for h in (12,48):
  z=np.full_like(log,np.nan)
  for i in range(h,len(log)): z[i]=np.std(np.diff(log[i-h:i],axis=0),axis=0)
  cols.append(z)
 return np.stack(cols,axis=2)
def main():
 ts,c,v,f=load();x=features(c,v,f);y=np.full_like(c,np.nan);y[:-12]=np.log(c[12:]/c[:-12]);split=len(ts)*2//3;rows=[]
 for k in (2,3,4,6):
  p,e=fit_predict(x,y,split,k,1.);rows.append({'components':k,'explained':e,'train':backtest(p[:split],c[:split],0,fee_bps=10.),'holdout':backtest(p,c,split,fee_bps=10.)})
 best=max(rows,key=lambda r:r['train']['return']);out={'assets':ASSETS,'bars':len(ts),'start':int(ts[0]),'end':int(ts[-1]),'features':'5m returns, VWAP displacement, signed trade-flow imbalance, realized volatility','selected':best,'rows':rows};open('raw_vwap_study.json','w').write(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
