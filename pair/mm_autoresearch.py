"""Frozen 30-day train/holdout study for risk-sized band market making."""
from dataclasses import replace
from datetime import date,timedelta
import itertools
import json
from pathlib import Path
from binance_band_mm import Config,depth_frames,download_csv,replay
DAYS=[(date(2026,3,2)+timedelta(days=i)).isoformat() for i in range(30)]
def score(xs):
 p=[x['pnl_usdt'] for x in xs]; return {'days':len(p),'total':sum(p),'mean':sum(p)/len(p),'positive':sum(x>0 for x in p)}
def main():
 cache={d:(depth_frames(download_csv('bookDepth','HYPEUSDT',d)),download_csv('aggTrades','HYPEUSDT',d)) for d in DAYS}; rows=[]
 for stop,imbalance in itertools.product((2.,3.),(0.,.05,.10,.20)):
  cfg=Config(risk_sized=True,daily_loss_limit_usdc=stop,imbalance_filter=imbalance); daily=[]
  for d,(f,t) in cache.items(): daily.append({'date':d,**{k:v for k,v in replay(replace(cfg,date=d),frames=f,trades=t).items() if k!='fills_detail'}})
  rows.append({'config':{'daily_loss_limit_usdc':stop,'imbalance_filter':imbalance},'train':score(daily[:15]),'holdout':score(daily[15:]),'daily':daily})
 best=max(rows,key=lambda r:r['train']['total']); out={'protocol':{'train_days':DAYS[:15],'holdout_days':DAYS[15:],'configs':len(rows),'fixed':{'equity':100,'leverage':2,'queue_fraction':.001}},'selected':best,'rows':rows};Path('hype_mm_autoresearch.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'selected':best['config'],'train':best['train'],'holdout':best['holdout']},indent=2))
if __name__=='__main__':main()
