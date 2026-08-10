"""Binance USD-M Futures 1h multi-asset latent portfolio simulation."""
from __future__ import annotations
import csv,io,json,urllib.request,zipfile
from dataclasses import asdict
from datetime import date,timedelta
import numpy as np
from latent_study import features,fit_predict,backtest
from portfolio_momentum import Config
ASSETS=('BTCUSDT','ETHUSDT','SOLUSDT','HYPEUSDT'); BASE='https://data.binance.vision/data/futures/um/daily/klines'
DAYS=[(date(2026,3,2)+timedelta(days=i)).isoformat() for i in range(30)]
def day_bars(symbol,day):
 url=f'{BASE}/{symbol}/1h/{symbol}-1h-{day}.zip'; blob=urllib.request.urlopen(url,timeout=60).read(); z=zipfile.ZipFile(io.BytesIO(blob)); rows=list(csv.reader(io.TextIOWrapper(z.open(z.namelist()[0])))); return [(int(r[0]),float(r[4])) for r in rows if r and r[0].isdigit()]
def load():
 series={a:dict(sum((day_bars(a,d) for d in DAYS),[])) for a in ASSETS}; ts=sorted(set.intersection(*(set(x) for x in series.values()))); return np.array(ts),np.column_stack([[series[a][t] for t in ts] for a in ASSETS])
def main():
 ts,close=load(); x=features(close); y=np.full_like(close,np.nan); y[:-24]=np.log(close[24:]/close[:-24]); split=len(ts)*2//3; rows=[]
 for k in (2,3,4,6):
  for ridge in (.01,.1,1.,10.):
   p,explained=fit_predict(x,y,split,k,ridge); rows.append({'components':k,'ridge':ridge,'explained_variance':explained,'train':backtest(p[:split],close[:split],0,fee_bps=5.),'holdout':backtest(p,close,split,fee_bps=5.)})
 best=max(rows,key=lambda r:r['train']['return']); out={'assets':ASSETS,'bars':len(ts),'dates':DAYS,'split_index':split,'execution':{'fee_bps_per_turnover':5.,'rebalance':'daily next-bar close'},'rows':rows,'selected_by_train':best};open('vision_latent_replay.json','w').write(json.dumps(out,indent=2)+'\n');print(json.dumps({'bars':len(ts),'selected_by_train':best},indent=2))
if __name__=='__main__':main()
