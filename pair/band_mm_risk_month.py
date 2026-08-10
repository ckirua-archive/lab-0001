"""Thirty-day frozen risk-sized HYPEUSDT band-depth market-maker replay."""
from dataclasses import replace
from datetime import date, timedelta
import json
from pathlib import Path
from binance_band_mm import Config, replay

DAYS = [(date(2026, 3, 31) - timedelta(days=i)).isoformat() for i in range(30)]
def main():
    cfg = Config(risk_sized=True)
    rows = []
    for day in DAYS:
        result = replay(replace(cfg, date=day))
        rows.append({"date": day, **{key: value for key, value in result.items() if key != "fills_detail"}})
    pnl = [row["pnl_usdt"] for row in rows]
    equity = [100.0]
    for value in pnl: equity.append(equity[-1] + value)
    peaks = []
    peak = equity[0]
    for value in equity:
        peak = max(peak, value); peaks.append(peak)
    out = {"config": {"equity_usdc": 100.0, "max_leverage": 2.0, "daily_loss_limit_usdc": 3.0, "risk_sized": True}, "rows": rows, "summary": {"days": len(rows), "total_pnl_usdt": sum(pnl), "mean_daily_pnl_usdt": sum(pnl) / len(pnl), "positive_days": sum(value > 0 for value in pnl), "max_drawdown_usdt": min(value - peak for value, peak in zip(equity, peaks)), "ending_equity_usdt": equity[-1]}}
    Path("hype_band_mm_risk_month.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["summary"], indent=2))
if __name__ == "__main__": main()
