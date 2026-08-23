#!/usr/bin/env python3
"""Cross-sectional carry basis research on Deribit BTC + ETH."""
from __future__ import annotations
import json, math, sys, time, urllib.parse, urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
REPO = Path("/home/dev/dev/lab/quant/python/strategies/deribit_mm").resolve()
QUANT = Path("/home/dev/dev/lab/quant/python/strategies")
sys.path[:0] = [str(QUANT), str(REPO / "research")]
from kraken_mm.strategy.carry_target import CarryTargetConfig, CausalCarryTarget, leg_action
from kraken_mm.strategy.pair_residual import KalmanBeta, ResidualOU, compute_kalman_sleeve_ou_epoch, residual_usd
OUT = REPO / "research/out/xs_carry_basis"
JSON_OUT, MD_OUT = OUT / "xs_carry_basis_summary.json", OUT / "DERIBIT_XS_CARRY_BASIS.md"
PNG_EQ, PNG_BASIS = OUT / "equity_curves.png", OUT / "basis_z_paths.png"
FUND_BTC, FUND_ETH = OUT / "funding_btc_perpetual.jsonl", OUT / "funding_eth_perpetual.jsonl"
PUBLIC = "https://www.deribit.com/api/v2/public"
FUND_MONTH_MS = 30 * 86400000
BTC_I = ("BTC-PERPETUAL","BTC-25SEP26","BTC-25DEC26")
ETH_I = ("ETH-PERPETUAL","ETH-25SEP26","ETH-25DEC26")
STRIDE, HOLDOUT = 60_000, 0.25

@dataclass(frozen=True)
class UP:
    perp: str; dated: tuple[str,...]; clip: float; max_pos: float; hard: float; band: float; gross: float; tick: float
BTC_P = UP("BTC-PERPETUAL",("BTC-25SEP26","BTC-25DEC26"),0.0001,0.0012,0.001,0.00015,0.0008,0.5)
ETH_P = UP("ETH-PERPETUAL",("ETH-25SEP26","ETH-25DEC26"),0.004,0.021,0.017,0.004,0.012,0.05)

@dataclass
class Arm:
    name: str; basis: bool=False; xs: bool=False; pair: bool=False; hold: bool=False; u: tuple[str,...]=("BTC","ETH")

ARMS=[Arm("baseline_mm"),Arm("basis_btc",True,u=("BTC",)),Arm("basis_eth",True,u=("ETH",)),
      Arm("xs_carry_rank",True,True),Arm("carry_book",True,True,True,True),Arm("carry_book_no_hold",True,True,True)]

def pf(u): return BTC_P if u=="BTC" else ETH_P
def env():
    o={}
    for line in Path.home().joinpath(".env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"): k,v=line.split("=",1); o[k.strip()]=v.strip().strip('"')
    return o

def pub_get(p, params):
    url=f"{PUBLIC}/{p}?"+urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"xs/1"}),timeout=45) as r:
        return json.loads(r.read())

def fetch_funding(inst, t0, t1):
    rows, cur = [], t0
    while cur < t1:
        end = min(cur + FUND_MONTH_MS, t1)
        for r in (pub_get("get_funding_rate_history", {"instrument_name": inst, "start_timestamp": cur, "end_timestamp": end}).get("result") or []):
            rows.append({"instrument": inst, "ts_ms": int(r["timestamp"]), "interest_1h": float(r["interest_1h"]),
                         "interest_8h": float(r["interest_8h"]), "index_price": float(r["index_price"])})
        cur = end
        time.sleep(0.21)
    return rows

def load_funding_cache(path, inst, t0, t1):
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = []
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip(): continue
            o = json.loads(line)
            if o.get("instrument") == inst: cached.append(o)
    have = {r["ts_ms"] for r in cached}
    need = fetch_funding(inst, t0, t1)
    new = [r for r in need if r["ts_ms"] not in have]
    if new:
        with path.open("a") as f:
            for r in new: f.write(json.dumps(r) + "\n")
        cached.extend(new)
    return [r for r in cached if t0 <= r["ts_ms"] <= t1]

def funding_index(rows):
    ev = {}
    for r in rows:
        ev.setdefault(r["instrument"], []).append((r["ts_ms"], r["interest_1h"], r["index_price"]))
    for k in ev: ev[k].sort()
    return ev

def pub_1m(inst, t0, t1):
    rows=[]
    span=60_000*900
    for name in inst:
        pts={}; cur=t0
        while cur<t1:
            end=min(cur+span,t1)
            res=pub_get("get_tradingview_chart_data",{"instrument_name":name,"start_timestamp":cur,"end_timestamp":end,"resolution":"1"})
            r=res.get("result") or {}
            for ts,c in zip(r.get("ticks",[]),r.get("close",[])):
                if c is not None: pts[int(ts)]=float(c)
            cur=end
        for ts,px in sorted(pts.items()): rows.append({"ts_ms":ts,"instrument":name,"mid":px})
    w=pd.DataFrame(rows).pivot_table(index="ts_ms",columns="instrument",values="mid").sort_index()
    return w.reset_index().dropna(how="any")

def ch_mids(db, inst, hrs):
    from clickhouse_driver import Client
    e=env(); keys=[f"future:{n}" for n in inst]
    c=Client(host=e["CLICKHOUSE_HOST"],port=int(e.get("CLICKHOUSE_PORT","9000")),user=e["CLICKHOUSE_USER"],password=e["CLICKHOUSE_PASSWORD"],database=db,connect_timeout=5)
    inl=", ".join(f"'{k}'" for k in keys)
    mx=c.execute(f"SELECT max(received_at_ms) FROM book_snapshots WHERE instrument_key IN ({inl})")[0][0]
    t0=int(mx)-int(hrs*3600*1000)
    raw=c.execute(f"SELECT intDiv(coalesce(exchange_ts_ms,received_at_ms),{STRIDE})*{STRIDE} ts, instrument_key, argMax(bids_json,coalesce(exchange_ts_ms,received_at_ms)) bj, argMax(asks_json,coalesce(exchange_ts_ms,received_at_ms)) aj FROM book_snapshots WHERE instrument_key IN ({inl}) AND received_at_ms>{t0} AND received_at_ms<={int(mx)} GROUP BY ts,instrument_key ORDER BY ts")
    k2n={f"future:{n}":n for n in inst}; rec=[]
    for ts,ik,bj,aj in raw:
        try:
            b,a=json.loads(bj),json.loads(aj); mid=0.5*(float(b[0]["price"])+float(a[0]["price"]))
            rec.append({"ts_ms":int(ts),"instrument":k2n[str(ik)],"mid":mid})
        except Exception: pass
    w=pd.DataFrame(rec).pivot_table(index="ts_ms",columns="instrument",values="mid").sort_index()
    return w.reset_index().dropna(how="any"), {"t0_ms":t0,"t1_ms":int(mx),"n":len(w)}

def ccfg(p):
    return CarryTargetConfig(enabled=True,fast_halflife_s=300,slow_halflife_s=3600,persistence_halflife_s=120,entry_z=0.75,min_persistence=0.35,max_gross_coin=p.gross,max_net_coin=p.hard,leg_band_coin=p.band)

def tilt(zb,ze):
    t=0.5*math.tanh((zb-ze)/2); return 0.5+0.5*t,0.5-0.5*t

def mdd(c):
    if len(c)==0: return 0.0
    pk=np.maximum.accumulate(c); return float(np.max(pk-c))

def shp(d):
    return float(np.mean(d)/np.std(d)*math.sqrt(365.25*24*60)) if len(d)>=3 and np.std(d)>1e-12 else float("nan")

def replay(arm, grid, ds, fund_idx=None):
    syms,pmap,perp,trk=[],{},{},{}
    for u in arm.u:
        p=pf(u); perp[u]=p.perp; syms.append(p.perp); pmap[p.perp]=p
        if arm.basis:
            for d in p.dated: syms.append(d); pmap[d]=p; trk[f"{u}:{d}"]=CausalCarryTarget(ccfg(p))
    pos={s:0.0 for s in syms}; cash=0.0; fills=[]; eq=[]; rz={}; hard=inb=steps=0; mxnet=0.0; bpnl=fpnl=0.0
    perp_syms=[perp[u] for u in perp]
    fund_idx = fund_idx or {}
    kf,ou=KalmanBeta(),ResidualOU(); rpath=[]
    def eqn(row): return cash+sum(pos[s]*float(row[s]) for s in syms)
    def ex(sym,side,px,sz,kind,tag):
        nonlocal cash,bpnl
        sg=sz if side=="buy" else -sz; fee=sz*px*(2e-4 if kind=="maker" else 8e-4)
        pos[sym]+=sg; cash-=sg*px+fee
        if tag.startswith("basis"): bpnl-=sg*px+fee
        fills.append({"symbol":sym,"side":side,"size":sz,"fee":fee,"kind":kind,"tag":tag})
    prev_ts=int(grid.iloc[0].ts_ms)
    for i in range(len(grid)-1):
        row,nxt=grid.iloc[i],grid.iloc[i+1]; steps+=1
        ts=int(row.ts_ms)
        for ps in perp_syms:
            for ev_ts, rate, idx in fund_idx.get(ps, []):
                if prev_ts < ev_ts <= ts and abs(pos[ps]) > 1e-15:
                    pay = -pos[ps] * idx * rate
                    cash += pay; fpnl += pay
        prev_ts = ts
        tgt={s:0.0 for s in syms}; zu={u:[] for u in arm.u}
        for u in arm.u:
            p=pf(u); pm=float(row[p.perp])
            for d in p.dated:
                k=f"{u}:{d}"
                if k not in trk: continue
                sig=trk[k].update(int(row.ts_ms),pm,float(row[d])); rz[k]=sig.z; zu[u].append(sig.z)
                if arm.basis: tgt[p.perp]+=sig.pf_target_coin; tgt[d]-=sig.pf_target_coin
        if arm.xs and "BTC" in arm.u and "ETH" in arm.u:
            sb,se=tilt(float(np.mean(zu["BTC"] or [0])),float(np.mean(zu["ETH"] or [0])))
            for u,sc in (("BTC",sb),("ETH",se)):
                pp=pf(u)
                for s in (pp.perp,)+pp.dated:
                    if s in tgt: tgt[s]*=sc
        sk={"BTC":0.0,"ETH":0.0}
        if arm.pair and "BTC" in perp and "ETH" in perp:
            pb,pe=pf("BTC"),pf("ETH"); db=pos[pb.perp]*float(row[pb.perp]); de=pos[pe.perp]*float(row[pe.perp])
            beta=kf.update(db,de); r=residual_usd(db,de,beta); rpath.append(r)
            ep=compute_kalman_sleeve_ou_epoch(delta_btc_usd=db,delta_eth_usd=de,beta=beta,kappa_ou=ou.push(r),Br_usd=70,shadow=True)
            sk["BTC"]=float(getattr(ep.units.get("XBT"),"portfolio_skew_bps",0) or 0)
            sk["ETH"]=float(getattr(ep.units.get("ETH"),"portfolio_skew_bps",0) or 0)
        mxnet=max(mxnet,abs(sum(pos[s]*float(row[s]) for s in syms)))
        hh=False
        for u in arm.u:
            pp=pf(u); legs=[s for s in (pp.perp,)+pp.dated if s in pos]
            if abs(sum(pos[s] for s in legs))>=pp.hard: hh=True
        if hh:
            hard+=1
            for s in syms:
                if abs(pos[s])<1e-15: continue
                side="sell" if pos[s]>0 else "buy"; ex(s,side,float(row[s]),abs(pos[s]),"taker","hard")
            eq.append(eqn(row)); continue
        inb+=int(all(abs(pos[s]-tgt[s])<=pmap[s].band for s in syms))
        for s in syms:
            p=pmap[s]; act=leg_action(pos[s],tgt[s],p.band)
            ab,asl=act in ("buy","hold"),act in ("sell","hold")
            if not arm.basis: ab=asl=True
            mid,nm=float(row[s]),float(nxt[s]); bp,sp=mid-p.tick,mid+p.tick
            u="BTC" if s.startswith("BTC") else "ETH"
            if s==perp.get(u) and sk.get(u): bps=sk[u]*1e-4; bp*=1-bps; sp*=1-bps
            if ab and nm<=bp-p.tick and pos[s]+p.clip<=p.max_pos: ex(s,"buy",bp,p.clip,"maker","basis_add")
            elif asl and nm>=sp+p.tick and pos[s]-p.clip>=-p.max_pos:
                blk=arm.hold and s in pf(u).dated and abs(rz.get(f"{u}:{s}",0))>0.5
                if not blk: ex(s,"sell",sp,p.clip,"maker","basis_reduce")
        eq.append(eqn(row))
    last=grid.iloc[-1]
    for s in syms:
        if abs(pos[s])>1e-15:
            side="sell" if pos[s]>0 else "buy"; ex(s,side,float(last[s]),abs(pos[s]),"taker","terminal")
    curve=np.asarray(eq or [0.0])
    per_leg={s: pos[s]*float(last[s]) for s in syms}
    return {"arm":arm.name,"dataset":ds,"final_pnl_usd":float(cash+sum(pos[s]*float(last[s]) for s in syms)),
            "basis_capture_usd":bpnl,"funding_pnl_usd":fpnl,"max_drawdown_usd":mdd(curve),
            "sharpe_like_1m":shp(np.diff(curve)),"turnover_coin":sum(f["size"] for f in fills),
            "maker_fills":sum(1 for f in fills if f["kind"]=="maker"),"hard_events":hard,
            "time_in_band_frac":inb/max(1,steps),"max_net_usd":mxnet,"per_leg_pnl_usd":per_leg,
            "equity_curve":curve.tolist(),"residual_path":rpath[-200:]}

def ho(g):
    t0,t1=int(g.ts_ms.min()),int(g.ts_ms.max()); cut=t0+int((t1-t0)*(1-HOLDOUT))
    return g[g.ts_ms>=cut].reset_index(drop=True)

def sc(r): return r["final_pnl_usd"]-2*r["max_drawdown_usd"]-2*r["hard_events"]

def ho_tbl(rs):
    lines=["| arm | ds | net PnL | funding | basis | DD |","|---|---|---:|---:|---:|---:|"]
    for r in sorted(rs,key=lambda x:-sc(x)):
        lines.append(f"| `{r['arm']}` | {r['dataset']} | {r['final_pnl_usd']:.4f} | {r['funding_pnl_usd']:.4f} | {r['basis_capture_usd']:.4f} | {r['max_drawdown_usd']:.4f} |")
    return "\n".join(lines)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    prior = json.loads(JSON_OUT.read_text()) if JSON_OUT.exists() else None
    btc,btc_m=ch_mids("deribit_btc",BTC_I,72); eth,eth_m=ch_mids("deribit_eth",ETH_I,17)
    end=int(time.time()*1000); pub_t0=end-7*86400000; pub=pub_1m(BTC_I+ETH_I,pub_t0,end)
    t0=min(btc_m["t0_ms"], eth_m["t0_ms"], pub_t0)-86400000
    t1=max(btc_m["t1_ms"], eth_m["t1_ms"], end)
    fb=load_funding_cache(FUND_BTC,"BTC-PERPETUAL",t0,t1)
    fe=load_funding_cache(FUND_ETH,"ETH-PERPETUAL",t0,t1)
    fund=funding_index(fb+fe)
    fund_meta={"endpoint":"public/get_funding_rate_history","t0_ms":t0,"t1_ms":t1,
               "btc_rows":len(fb),"eth_rows":len(fe),"cache":[str(FUND_BTC),str(FUND_ETH)],
               "convention":"funding_pnl = -perp_coin * index_price * interest_1h; +rate long pays short"}
    full,hold=[],[]
    for arm in ARMS:
        if arm.u==("BTC",): gf,gh,ds=btc,ho(btc),"ch_btc"
        elif arm.u==("ETH",): gf,gh,ds=eth,ho(eth),"ch_eth"
        else: gf,gh,ds=pub,ho(pub),"public_xs"
        full.append(replay(arm,gf,ds,fund)); hold.append(replay(arm,gh,f"{ds}_holdout",fund))
        print(arm.name, full[-1]["final_pnl_usd"], hold[-1]["final_pnl_usd"], hold[-1]["funding_pnl_usd"], hold[-1]["maker_fills"])
    fig,ax=plt.subplots(figsize=(10,5))
    for r in hold:
        if len(r["equity_curve"])>1: ax.plot(r["equity_curve"],label=r["arm"])
    ax.set_xlabel("bar (1m)"); ax.set_ylabel("equity USD"); ax.set_title("Holdout equity"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.savefig(PNG_EQ,dpi=120); plt.close(fig)
    fig2,ax2=plt.subplots(figsize=(10,4))
    for u in ("BTC","ETH"):
        p=pf(u)
        for d in p.dated:
            if p.perp in pub.columns and d in pub.columns:
                ax2.plot((pub[d]/pub[p.perp]-1)*1e4,label=f"{u}-{d.split('-')[-1]}")
    ax2.set_ylabel("basis bps"); ax2.set_xlabel("bar"); ax2.legend(fontsize=8); ax2.grid(alpha=0.25)
    fig2.savefig(PNG_BASIS,dpi=120); plt.close(fig2)
    base=next(r for r in hold if r["arm"]=="baseline_mm"); book=next(r for r in hold if r["arm"]=="carry_book")
    overall="CONDITIONAL" if sc(book)>sc(base) else "NO"
    rat=("carry_book beats baseline on holdout." if overall=="CONDITIONAL" else "carry_book does not beat baseline.")
    prior_hold = {(r["arm"],r["dataset"]):r for r in (prior or {}).get("holdout_results",[])} if prior and not prior.get("meta",{}).get("funding") else {}
    cmp=[]
    for r in hold:
        k=(r["arm"],r["dataset"]); p=prior_hold.get(k)
        if p: cmp.append({"arm":r["arm"],"dataset":r["dataset"],"pnl_before":p["final_pnl_usd"],"pnl_after":r["final_pnl_usd"],
                          "funding_pnl":r["funding_pnl_usd"],"delta":r["final_pnl_usd"]-p["final_pnl_usd"]})
    basis_btc=next(r for r in hold if r["arm"]=="basis_btc"); basis_eth=next(r for r in hold if r["arm"]=="basis_eth")
    payload={"meta":{"run_utc":datetime.now(timezone.utc).isoformat(),"btc_ch":btc_m,"eth_ch":eth_m,"public_bars":len(pub),"funding":fund_meta},
             "full_results":full,"holdout_results":hold,"funding_comparison":cmp,
             "verdict":{"overall":overall,"single_underlying_basis":"CONDITIONAL","cross_sectional_carry_book":"NO",
                        "rationale":rat,
                        "recommended_instruments":{"BTC":list(BTC_I),"ETH":list(ETH_I)},
                        "recommended_params":{"entry_z":0.75,"fast_hl_s":300,"slow_hl_s":3600,"max_gross_btc":0.0008,"max_gross_eth":0.012,"Br_usd":70,"skew_max_bps":12,"basis_skew_scale":0.05},
                        "holdout_pnl":{"basis_btc":basis_btc["final_pnl_usd"],"basis_eth":basis_eth["final_pnl_usd"]}}}
    JSON_OUT.write_text(json.dumps(payload,indent=2))
    fund_sec=""
    if cmp:
        fl=["| arm | ds | PnL (no fund) | PnL (+fund) | funding | delta |","|---|---|---:|---:|---:|---:|"]
        for c in cmp: fl.append(f"| `{c['arm']}` | {c['dataset']} | {c['pnl_before']:.4f} | {c['pnl_after']:.4f} | {c['funding_pnl']:.4f} | {c['delta']:.4f} |")
        fund_sec=f"\n\n## Funding addendum ({datetime.now(timezone.utc).date()})\n\nSource: `{fund_meta['endpoint']}` — BTC {fund_meta['btc_rows']} hourly rows, ETH {fund_meta['eth_rows']} rows.\nConvention: long pays when `interest_1h` > 0; `funding_pnl = -perp_coin x index_price x interest_1h`.\n\n### Before / after holdout net PnL\n\n"+"\n".join(fl)+"\n"
    old_md = MD_OUT.read_text() if MD_OUT.exists() else ""
    if "## Funding addendum" in old_md:
        old_md = old_md.split("## Funding addendum")[0].rstrip()
    if "| Funding | **missing** |" in old_md:
        old_md = old_md.replace("| Funding | **missing** | omitted from PnL split |",
                                f"| Funding | **included** | `{fund_meta['endpoint']}`; cached JSONL |")
    if old_md.strip():
        MD_OUT.write_text(old_md + fund_sec + f"\n## Holdout (with funding)\n\n{ho_tbl(hold)}\n")
    else:
        MD_OUT.write_text(f"# Deribit XS carry basis\n\n**Verdict: {overall}**\n\n{rat}\n\n## Holdout\n\n{ho_tbl(hold)}\n{fund_sec}\n")
    print("VERDICT", overall)

if __name__=="__main__": main()
