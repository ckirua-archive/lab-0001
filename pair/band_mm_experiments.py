"""Out-of-sample sensitivity study for Binance band-depth market-maker proxy."""
from dataclasses import replace
from datetime import date, timedelta
import json
from pathlib import Path
from binance_band_mm import Config, depth_frames, download_csv, replay

DAYS = [(date(2026,3,31)-timedelta(days=i)).isoformat() for i in range(7)]
LIMITS = (1.0,2.0,4.0,5.0)
def main():
    rows=[]
    for day in DAYS:
        cfg=Config(date=day); frames=depth_frames(download_csv('bookDepth',cfg.symbol,day)); trades=download_csv('aggTrades',cfg.symbol,day)
        for limit in LIMITS:
            result=replay(replace(cfg,inventory_limit=limit),frames=frames,trades=trades)
            rows.append({"date":day,"inventory_limit":limit,**{k:v for k,v in result.items() if k!='fills_detail'}})
    summary={}
    for limit in LIMITS:
        xs=[r for r in rows if r['inventory_limit']==limit]
        pnl=[r['pnl_usdt'] for r in xs]
        summary[str(limit)]={"days":len(xs),"total_pnl_usdt":sum(pnl),"mean_daily_pnl_usdt":sum(pnl)/len(pnl),"positive_days":sum(x>0 for x in pnl),"fills":sum(r['fills'] for r in xs)}
    out={"protocol":{"dates":DAYS,"equity_usdc":100.0,"quote_bps":20,"queue_fraction":.001,"maker_fee_bps":1,"note":"inventory sensitivity only; queue fraction is an execution assumption, not optimized"},"summary":summary,"rows":rows}
    Path('hype_band_mm_sensitivity.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['summary'],indent=2))
if __name__=='__main__':main()
