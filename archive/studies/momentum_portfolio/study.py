import json
from dataclasses import asdict
from portfolio_momentum import Config,data,run

def main():
 ts,close=data(); split=len(ts)*2//3; rows=[]
 for fast,slow,hma,top,rebalance in ((12,48,24,1,24),(12,96,48,1,24),(24,96,48,1,24),(24,96,48,2,24),(24,168,72,1,24),(24,168,72,2,24)):
  c=Config(fast,slow,hma,top,rebalance,20.); rows.append({'config':asdict(c),'train':run(ts,close,c,evaluation_start=0),'holdout':run(ts,close,c,evaluation_start=split)})
 best=max(rows,key=lambda x:x['train']['return']); out={'split_index':split,'rows':rows,'selected':best};open('momentum_study.json','w').write(json.dumps(out,indent=2)+'\n');print(json.dumps(best,indent=2))
if __name__=='__main__':main()
