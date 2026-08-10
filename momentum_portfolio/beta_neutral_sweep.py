"""Five-minute raw-VWAP beta-neutral residual mean-reversion sweep."""
import json
from pathlib import Path
import numpy as np
from raw_vwap_model import load
PAIRS=(('ETH','BTC'),('SOL','BTC'),('HYPE','BTC'))
def simulate(x,y,start,end,lookback,entry,exit_,fee=10.):
 lx,ly=np.log(x),np.log(y); eq=1.;pos=0; eb=ex=ey=0.;curve=[]; trades=0
 for i in range(max(start,lookback),end-1):
  a=i-lookback; bx=lx[a:i];by=ly[a:i]; b=float(np.cov(bx,by,ddof=1)[0,1]/np.var(by,ddof=1)); res=lx[i]-(bx.mean()+b*(ly[i]-by.mean())); hist=bx-(bx.mean()+b*(by-by.mean())); z=res/np.std(hist,ddof=1)
  if not pos and abs(z)>=entry: pos=-1 if z>0 else 1; eb=b;ex=x[i];ey=y[i];eq*=1-2*fee/1e4;trades+=1
  elif pos and abs(z)<=exit_:
   r=pos*((x[i]/ex-1)-eb*(y[i]/ey-1))/(1+abs(eb));eq*=1+r-2*fee/1e4;pos=0
  curve.append(eq)
 dd=np.array(curve)/np.maximum.accumulate(curve)-1 if curve else [0]
 return {'return':eq-1,'trades':trades,'max_drawdown':float(np.min(dd))}
def main():
 ts,c,_,_=load();names=('BTC','ETH','SOL','HYPE'); folds=np.linspace(288,len(ts)-1,4,dtype=int); rows=[]
 for alt,hedge in PAIRS:
  xi,yi=names.index(alt),names.index(hedge)
  for lb,e in ((288,1.5),(288,2.),(576,1.5),(576,2.)):
   out=[simulate(c[:,xi],c[:,yi],int(folds[j]),int(folds[j+1]),lb,e,.5) for j in range(3)];rows.append({'pair':f'{alt}/{hedge}','lookback_bars':lb,'entry_z':e,'folds':out,'mean_return':float(np.mean([z['return'] for z in out])),'positive_folds':int(sum(z['return']>0 for z in out))})
 data={'protocol':{'bar_minutes':5,'lookbacks':'24h,48h','fees':'10bps per leg per entry/exit','folds':3},'rows':rows};Path('beta_neutral_sweep.json').write_text(json.dumps(data,indent=2)+'\n');lines=['# Raw-VWAP Beta-Neutral Pair Sweep','','| Pair | Lookback | Entry z | Fold 1 | Fold 2 | Fold 3 | Mean | Positive folds |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in rows:lines.append(f"| {r['pair']} | {r['lookback_bars']} | {r['entry_z']} | "+' | '.join(f"{z['return']:.2%}" for z in r['folds'])+f" | {r['mean_return']:.2%} | {r['positive_folds']}/3 |")
 Path('BETA_NEUTRAL_SWEEP.md').write_text('\n'.join(lines)+'\n');print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
