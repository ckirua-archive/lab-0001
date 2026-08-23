"""Long-only BTC/ETH/SOL/HYPE portfolio momentum research with EWMA and HMA."""
from __future__ import annotations
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
_ROOT=Path(__file__).resolve().parents[1]; _SQ=_ROOT/'stink-quoter'
if str(_SQ) not in sys.path: sys.path.insert(0,str(_SQ))
from stink_quoter.data.kraken import load_ohlcvt

ASSETS=('BTC','ETH','SOL','HYPE')
@dataclass(frozen=True,slots=True)
class Config:
    fast_ewma:int=24; slow_ewma:int=96; hma_period:int=48; top_n:int=2; rebalance_bars:int=24; fee_bps:float=20.
def wma(x,n):
    out=np.full(len(x),np.nan); w=np.arange(1,n+1,dtype=float); out[n-1:]=np.convolve(x,w[::-1]/w.sum(),mode='valid'); return out
def hma(x,n):
    return wma(2*wma(x,n//2)-wma(x,n),int(np.sqrt(n)))
def ewma(x,span):
    out=np.empty(len(x)); out[0]=x[0]; a=2/(span+1)
    for i in range(1,len(x)): out[i]=a*x[i]+(1-a)*out[i-1]
    return out
def data():
    bars=[load_ohlcvt(a,interval=60,source='trades') for a in ASSETS]; ts=bars[0].ts
    for b in bars[1:]: ts=np.intersect1d(ts,b.ts)
    return ts,np.column_stack([b.close[np.searchsorted(b.ts,ts)] for b in bars])
def run(ts,close,cfg,*,evaluation_start=0):
    log=np.log(close); r=np.diff(log,axis=0); f=np.column_stack([ewma(log[:,j],cfg.fast_ewma) for j in range(close.shape[1])]); s=np.column_stack([ewma(log[:,j],cfg.slow_ewma) for j in range(close.shape[1])]); hm=np.column_stack([hma(log[:,j],cfg.hma_period) for j in range(close.shape[1])]); w=np.zeros(close.shape[1]); equity=1.; curve=[]; turns=[]
    start=max(cfg.slow_ewma,cfg.hma_period)+1
    for i in range(start,len(close)-1):
        if i%cfg.rebalance_bars==0:
            score=(f[i]-s[i])+(log[i]-hm[i]); eligible=np.flatnonzero(score>0); chosen=eligible[np.argsort(score[eligible])[-cfg.top_n:]] if len(eligible) else np.array([],int); nw=np.zeros_like(w)
            if len(chosen):
                vol=np.std(r[max(0,i-72):i,chosen],axis=0); raw=1/np.maximum(vol,1e-6); nw[chosen]=raw/raw.sum()
            if i>=evaluation_start:
                turn=np.abs(nw-w).sum(); equity*=1-turn*cfg.fee_bps/1e4; turns.append(turn)
            w=nw
        if i>=evaluation_start:
            equity*=float(np.exp(r[i]@w)); curve.append(equity)
    return {'return':equity-1,'max_drawdown':float((np.array(curve)/np.maximum.accumulate(curve)-1).min()) if curve else 0.,'mean_turnover':float(np.mean(turns)) if turns else 0.,'rebalances':len(turns)}
def main():
 ts,close=data(); cfg=Config(); print({'config':asdict(cfg),'data':{'bars':len(ts),'assets':ASSETS},'result':run(ts,close,cfg)})
if __name__=='__main__':main()
