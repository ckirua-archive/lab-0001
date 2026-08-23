"""Causal raw-print simulation and walk-forward tuning for HYPE profile bids."""
from __future__ import annotations
import itertools, json
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
from trade_event_research import _STINK_QUOTER
from stink_quoter.data.kraken import load_trades
from stink_quoter.strategy.bars import build_tick_bars
from stink_quoter.strategy.profile import atr_bin_size, pick_stink_limit, profile_from_info_bars

@dataclass(frozen=True, slots=True)
class Config:
    mode: str; max_distance_atr: float; vwap_regime: str; target: str; stop_atr: float; hold_bars: int; fee_bps: float = 10.0

@dataclass(frozen=True, slots=True)
class Fill:
    decision_ts: float; fill_ts: float; exit_ts: float; entry: float; exit: float; net_return: float; reason: str

def first_index(ts, after): return int(np.searchsorted(ts, after, side="right"))
def regime(v): return "below" if v < -1 else "above" if v > 1 else "near"
def metrics(fills):
    r=np.array([x.net_return for x in fills]); eq=np.cumprod(1+r) if len(r) else np.array([1.]); dd=eq/np.maximum.accumulate(eq)-1
    return {"trades":len(fills),"cumulative":float(eq[-1]-1),"mean":float(r.mean()) if len(r) else 0.,"win_rate":float((r>0).mean()) if len(r) else 0.,"max_drawdown":float(dd.min())}

def simulate(hype, cfg: Config, *, profile_bars=48, tick_n=300):
    info=build_tick_bars(hype,tick_n); buys=hype.side=="b"; sells=hype.side=="s"; bts,bpx=hype.ts[buys],hype.price[buys]; sts,spx=hype.ts[sells],hype.price[sells]
    out=[]; end=profile_bars
    while end < len(info)-max(300,cfg.hold_bars):
        close=float(info.close[end-1]); atr=float(np.mean(info.high[end-profile_bars:end]-info.low[end-profile_bars:end]))
        if atr<=0: end+=1; continue
        typ,vol=info.typical[end-profile_bars:end],info.volume[end-profile_bars:end]; vwap=float(np.average(typ,weights=vol)); vr=(close-vwap)/atr
        if regime(vr)!=cfg.vwap_regime and cfg.vwap_regime!="any": end+=1; continue
        p=profile_from_info_bars(info,end,lookback_bars=profile_bars,bin_size=atr_bin_size(info,end,mult=.25),top_hvn=3)
        quote=pick_stink_limit(p,close=close,mode=cfg.mode,min_px=close-cfg.max_distance_atr*atr,max_px=close)
        if not np.isfinite(quote): end+=1; continue
        decision=float(info.end_ts[end-1]); expiry=float(info.end_ts[end+300-1]); a,b=first_index(sts,decision),first_index(sts,expiry); hit=np.flatnonzero(spx[a:b]<=quote)
        if not len(hit): end+=1; continue
        fi=a+int(hit[0]); fill_ts=float(sts[fi]); fill_px=float(quote); nodes=p.bin_centers[p.hvn_idx]; hvn=nodes[(nodes>fill_px)&(nodes<=fill_px+3*atr)]
        target=float(vwap if cfg.target=="vwap" else np.min(hvn)) if (cfg.target=="vwap" and vwap>fill_px) or (cfg.target=="hvn" and len(hvn)) else fill_px+atr
        stop=fill_px-cfg.stop_atr*atr; end_ts=float(info.end_ts[end+cfg.hold_bars-1]); bi=first_index(bts,fill_ts); si=first_index(sts,fill_ts); be=first_index(bts,end_ts); se=first_index(sts,end_ts)
        tp=np.flatnonzero(bpx[bi:be]>=target); sl=np.flatnonzero(spx[si:se]<=stop)
        candidates=[]
        if len(tp): candidates.append((float(bts[bi+tp[0]]),target,"target"))
        if len(sl): candidates.append((float(sts[si+sl[0]]),stop,"stop"))
        if candidates: xt,xp,reason=min(candidates)
        else:
            j=first_index(sts,end_ts); 
            if j==len(sts): break
            xt,xp,reason=float(sts[j]),float(spx[j]),"time"
        net=xp/fill_px-1-2*cfg.fee_bps/10_000
        out.append(Fill(decision,fill_ts,xt,fill_px,xp,net,reason)); end=max(end + 1, int(np.searchsorted(info.end_ts,xt,side="right")))
    return out

def main():
    hype=load_trades("HYPE",source="local",limit=None); split=float(hype.ts[len(hype)*2//3]); rows=[]
    for mode,dist,reg,target,stop,hold in itertools.product(("lvn","below_hvn"),(0.5,1.,2.),("any","near"),("hvn",),(1.,2.),(300,)):
        c=Config(mode,dist,reg,target,stop,hold); f=simulate(hype,c); tr=[x for x in f if x.exit_ts<split]; ho=[x for x in f if x.decision_ts>=split]; rows.append({"config":asdict(c),"train":metrics(tr),"holdout":metrics(ho)})
    eligible=[r for r in rows if r["train"]["trades"]>=5]; selected=max(eligible,key=lambda r:r["train"]["cumulative"])
    out={"protocol":{"raw_print_fills":True,"split_ts":split,"candidates":len(rows),"selection":"best training cumulative, >=5 trades"},"selected":selected,"rows":rows}; Path("hype_quote_strategy_tuning.json").write_text(json.dumps(out,indent=2)+"\n"); print(json.dumps({"selected":selected,"candidates":len(rows)},indent=2))
if __name__=="__main__": main()
