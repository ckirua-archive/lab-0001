"""Transparent raw-trade model sweep with three chronological evaluation folds."""
import json
from pathlib import Path
import numpy as np
from raw_vwap_model import load,features

def simulate(score,close,start,end,fee=10.):
 w=np.zeros(close.shape[1]);eq=1.;curve=[];turn=[]
 for i in range(start,end-1):
  if i%24==0:
   nw=np.zeros_like(w); j=int(np.nanargmax(score[i]))
   if np.isfinite(score[i,j]) and score[i,j]>0:nw[j]=1.
   t=np.abs(nw-w).sum();eq*=1-t*fee/1e4;w=nw;turn.append(t)
  eq*=float(np.exp((np.log(close[i+1])-np.log(close[i]))@w));curve.append(eq)
 dd=np.array(curve)/np.maximum.accumulate(curve)-1 if curve else [0]
 return {'return':eq-1,'max_drawdown':float(np.min(dd)),'turnover':float(np.mean(turn)) if turn else 0.,'rebalances':len(turn)}
def main():
 ts,c,v,f=load();x=features(c,v,f); names={'flow_momentum':x[:,:,5],'flow_reversion':-x[:,:,5],'vwap_reversion':-x[:,:,4],'vwap_momentum':x[:,:,4],'one_hour_momentum':x[:,:,1],'one_hour_reversion':-x[:,:,1]};folds=np.linspace(96,len(ts)-1,4,dtype=int);rows=[]
 for name,score in names.items():
  tests=[simulate(score,c,int(folds[i]),int(folds[i+1])) for i in range(3)]; rows.append({'model':name,'folds':tests,'mean_return':float(np.mean([z['return'] for z in tests])),'positive_folds':int(sum(z['return']>0 for z in tests))})
 out={'data':{'assets':['BTC','ETH','SOL','HYPE'],'bars':len(ts),'start_ts':int(ts[0]),'end_ts':int(ts[-1])},'protocol':{'bar_minutes':5,'rebalance_minutes':120,'fee_bps_per_turnover':10,'folds':3,'models':'fixed rules; no model selected on test folds'},'rows':rows};Path('raw_trade_model_sweep.json').write_text(json.dumps(out,indent=2)+'\n')
 lines=['# Raw-Trade Portfolio Model Sweep','','## Protocol','- BTC, ETH, SOL, HYPE raw Kraken trades aggregated to five-minute VWAP bars.','- Two-hour rebalance, long top positive score or cash, 10 bps turnover cost.','- Three chronological folds; all models fixed before scoring.','','## Results','','| Model | Fold 1 | Fold 2 | Fold 3 | Mean | Positive folds |','|---|---:|---:|---:|---:|---:|']
 for r in rows: lines.append(f"| {r['model']} | "+' | '.join(f"{z['return']:.2%}" for z in r['folds'])+f" | {r['mean_return']:.2%} | {r['positive_folds']}/3 |")
 lines+=['','## Interpretation','A model is not a candidate unless its returns and sign are stable across folds. Raw flow/VWAP are used directly; this report does not treat in-sample PCA fits as evidence.','']
 Path('RAW_TRADE_MODEL_SWEEP.md').write_text('\n'.join(lines));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
