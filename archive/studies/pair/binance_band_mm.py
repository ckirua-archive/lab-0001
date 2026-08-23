"""Conservative Binance USD-M band-depth market-maker approximation.

`bookDepth` supplies aggregate depth at percentage bands, not queue state. A fill
therefore requires a subsequent aggressor trade through the quoted ±0.2% band
and sufficient trade size to clear a configurable fraction of displayed depth.
"""
from __future__ import annotations
import csv, io, json, urllib.request, zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
from mm_inventory import RiskConfig, plan

BASE = "https://data.binance.vision/data/futures/um/daily"
@dataclass(frozen=True, slots=True)
class Config:
    symbol: str="HYPEUSDT"; date: str="2026-03-31"; quote_bps: float=20.; queue_fraction: float=.001; size: float=1.; maker_fee_bps: float=1.; inventory_limit: float=2.; risk_sized: bool=False; equity_usdc: float=100.; max_leverage: float=2.; daily_loss_limit_usdc: float=3.; trend_filter_bps: float=0.; imbalance_filter: float=0.

def download_csv(kind, symbol, date):
    name=f"{symbol}-{kind}-{date}.zip"; url=f"{BASE}/{kind}/{symbol}/{name}"
    data=urllib.request.urlopen(url,timeout=60).read(); z=zipfile.ZipFile(io.BytesIO(data)); return list(csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]),encoding='utf-8')))
def depth_frames(rows):
    frames=[]; cur=[]; last=None
    for r in rows:
        if r['timestamp']!=last and cur:
            frames.append(cur); cur=[]
        cur.append(r); last=r['timestamp']
    if cur: frames.append(cur)
    out=[]
    for rs in frames:
        levels={float(r['percentage']):(float(r['depth']),float(r['notional'])) for r in rs}; implied=[n/d/(1+p/100) for p,(d,n) in levels.items() if d]
        if -.2 not in levels or .2 not in levels: continue
        out.append((np.datetime64(rs[0]['timestamp']).astype('datetime64[ms]').astype(np.int64),float(np.median(implied)),levels[-.2][0],levels[.2][0]))
    return out
def replay(cfg: Config, *, frames=None, trades=None):
    frames=frames or depth_frames(download_csv('bookDepth',cfg.symbol,cfg.date)); trades=trades or download_csv('aggTrades',cfg.symbol,cfg.date)
    tts=np.array([int(r['transact_time']) for r in trades],dtype=np.int64); px=np.array([float(r['price']) for r in trades]); qty=np.array([float(r['quantity']) for r in trades]); maker=np.array([r['is_buyer_maker'].lower()=='true' for r in trades])
    inv=cash=0.; fills=[]; variance=0.; previous_mid=frames[0][1]
    risk=RiskConfig(equity_usdc=cfg.equity_usdc,max_leverage=cfg.max_leverage,daily_loss_limit_usdc=cfg.daily_loss_limit_usdc,max_clip_base=cfg.size)
    for i, ((ts,mid,bid_depth,ask_depth),(next_ts,_,_,_)) in enumerate(zip(frames,frames[1:])):
        if cash + inv * mid <= -cfg.daily_loss_limit_usdc:
            cash += inv * mid; inv = 0.; break
        ret=np.log(mid/previous_mid); variance=.94*variance+.06*ret*ret; previous_mid=mid
        sized=plan(mid,float(np.sqrt(variance*30.0)),inv,risk) if cfg.risk_sized else None
        bid_size=sized.bid_size if sized else cfg.size; ask_size=sized.ask_size if sized else cfg.size
        limit=sized.max_inventory_base if sized else cfg.inventory_limit
        trend=np.log(mid/frames[max(0,i-30)][1])*1e4
        if cfg.trend_filter_bps > 0. and trend <= -cfg.trend_filter_bps: bid_size=0.
        if cfg.trend_filter_bps > 0. and trend >= cfg.trend_filter_bps: ask_size=0.
        imbalance=(bid_depth-ask_depth)/(bid_depth+ask_depth)
        if cfg.imbalance_filter > 0. and imbalance <= -cfg.imbalance_filter: bid_size=0.
        if cfg.imbalance_filter > 0. and imbalance >= cfg.imbalance_filter: ask_size=0.
        bid=mid*(1-cfg.quote_bps/1e4); ask=mid*(1+cfg.quote_bps/1e4); a=np.searchsorted(tts,ts,side='right'); b=np.searchsorted(tts,next_ts,side='right')
        sells=qty[a:b][maker[a:b]& (px[a:b]<=bid)].sum(); buys=qty[a:b][~maker[a:b]& (px[a:b]>=ask)].sum()
        if bid_size and inv+bid_size<=limit and sells>=bid_depth*cfg.queue_fraction:
            inv+=bid_size; cash-=bid_size*bid*(1+cfg.maker_fee_bps/1e4); fills.append(('buy',int(ts),bid))
        if ask_size and inv-ask_size>=-limit and buys>=ask_depth*cfg.queue_fraction:
            inv-=ask_size; cash+=ask_size*ask*(1-cfg.maker_fee_bps/1e4); fills.append(('sell',int(ts),ask))
    mark=frames[-1][1]; pnl=cash+inv*mark
    return {"frames":len(frames),"trades":len(trades),"fills":len(fills),"inventory":inv,"mark":mark,"pnl_usdt":pnl,"fills_detail":fills}
def main():
    cfg=Config(); result=replay(cfg); Path('hype_band_mm_replay.json').write_text(json.dumps({"config":asdict(cfg),"result":result},indent=2)+"\n"); print(json.dumps({"config":asdict(cfg),"result":{k:v for k,v in result.items() if k!='fills_detail'}},indent=2))
if __name__=='__main__': main()
