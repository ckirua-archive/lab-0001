"""Regime-conditional PCA/ridge model using five-minute raw-trade features."""
import json
import numpy as np
from raw_vwap_model import load,features
from latent_study import backtest

def main():
 ts,c,v,f=load();x=features(c,v,f);y=np.full_like(c,np.nan);y[:-12]=np.log(c[12:]/c[:-12]);n,a,q=x.shape;split=n*2//3
 # BTC 4h realized volatility; its median is learned on training only.
 btc=np.log(c[:,0]); vol=np.full(n,np.nan)
 for i in range(48,n): vol[i]=np.std(np.diff(btc[i-48:i]))
 threshold=float(np.nanmedian(vol[:split])); regime=vol>threshold
 valid=np.isfinite(x).all(2)&np.isfinite(y); train=(np.arange(n)[:,None]<split)&valid
 mean=x[train].mean(0);std=x[train].std(0);z=(x-mean)/np.maximum(std,1e-8);_,s,vh=np.linalg.svd(z[train],full_matrices=False);basis=vh[:2].T; latent=z@basis;pred=np.full((n,a),np.nan)
 details=[]
 for high in (False,True):
  mask=train&(regime[:,None]==high); design=np.column_stack([np.ones(mask.sum()),latent[mask]]);coef=np.linalg.solve(design.T@design+np.eye(3),design.T@y[mask]);all_design=np.concatenate([np.ones((n,a,1)),latent],axis=2);pred[regime==high]=all_design[regime==high]@coef;details.append({'regime':'high_vol' if high else 'low_vol','train_samples':int(mask.sum())})
 out={'bars':n,'split':split,'volatility_threshold':threshold,'regimes':details,'train':backtest(pred[:split],c[:split],0,fee_bps=10.),'holdout':backtest(pred,c,split,fee_bps=10.)};open('regime_study.json','w').write(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
