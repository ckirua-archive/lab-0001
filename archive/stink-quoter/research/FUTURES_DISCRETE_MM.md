# Futures discrete inventory-aware market making

**Generated:** 2026-08-11T18:27:04.611864+00:00
**Verdict: NO DEPLOY / NO PAPER**

## Outcome

- Winning family: **value_profile** with `geometric` inventory sizing.
- Vanilla AS baseline wins: **False**.
- Decision: Failed: live_like_positive, calibrated_healthy, fold_distribution, pair_loo, fee_25_survival, lag_300_survival
- No service, live configuration, or deployment state was changed.

## Design and data

- Kraken PF 1m trade OHLC supplies executable ranges; Binance Vision completed 300-aggTrade bars supply causal delta, imbalance, momentum, session POC/VAH/VAL and rolling tick-bar LVN.
- Binance levels are mapped by a causal EWMA Kraken/Binance basis. Lag and basis are stressed; raw cross-venue levels are never assumed identical.
- Quotes decided on completed bars become eligible 1–2 bars later. Strict trade-through plus a deterministic queue haircut is used. This is conservative fill uncertainty, not queue-position precision.
- Ten symbols each have a hard $10 notional cap, so total worst-case inventory is $100. Neutral/soft/hard bands govern exposure; taker flatten occurs only on age, hard-cap, toxicity, or end-of-window triggers.
- Maker fills pay Kraken 2bp; forced flatten pays 5bp plus slippage. No funding is charged because the selected maximum inventory age is below one hour.

## Purged walk-forward selected policy

| fold | selected | calibrated net / DD / fills | live_like net / DD / fills |
|---|---|---:|---:|
| wf1 | value_profile/geometric | -20.43 / -20.55 / 9309 | -19.30 / -19.60 / 6531 |
| wf2 | value_profile/geometric | -13.60 / -13.69 / 7889 | -10.65 / -10.80 / 5472 |
| wf3 | value_profile/geometric | -15.15 / -15.26 / 8121 | -11.50 / -11.56 / 5583 |
| wf4 | value_profile/geometric | -15.61 / -15.75 / 9016 | -11.11 / -11.31 / 6195 |

### Aggregate OOS

| profile | net | DD | gross | fees | turnover | fills | forced | adv 1m/5m bp | inv dwell |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| calibrated | -64.78 | -20.55 | -21.65 | 43.12 | 130693 | 34335 | 15490 | -1.64/-1.44 | 34.1% |
| live_like | -52.56 | -19.60 | -21.73 | 30.83 | 91635 | 23781 | 11196 | -2.53/-1.91 | 24.6% |

## Family comparison (OOS live_like)

| family | net | DD | fees | fills | min pair LOO |
|---|---:|---:|---:|---:|---:|
| microprice | 0.00 | -0.00 | 0.01 | 4 | -0.00 |
| value_profile | -52.56 | -19.60 | 30.83 | 23781 | -49.57 |
| regime_switch | -87.80 | -29.23 | 47.43 | 49731 | -81.72 |
| as_baseline | -112.79 | -39.00 | 53.00 | 50640 | -107.28 |
| deterministic | -118.88 | -42.99 | 58.23 | 66557 | -113.31 |
| queue_ladder | -123.01 | -42.84 | 60.90 | 77515 | -116.72 |
| inventory_bands | -125.53 | -43.88 | 60.26 | 70058 | -119.57 |

## Prior stink comparison

| design | profile | net | DD | gross | fees | turnover | fills |
|---|---|---:|---:|---:|---:|---:|---:|
| live baseline | calibrated | 93.06 | -2.14 | 144.18 | 51.13 | 127359 | 1685 |
| live baseline | live_like | -12.79 | -14.77 | 39.60 | 52.39 | 104802 | 1371 |
| fee-hurdle simple | calibrated | 95.67 | -1.42 | 127.48 | 31.82 | 79557 | 1324 |
| fee-hurdle simple | live_like | 3.18 | -5.13 | 34.27 | 31.09 | 62176 | 1028 |

## Stress

```json
{
  "fee_1.25x": {
    "net_pnl_usd": -60.2643233709853,
    "gross_pnl_usd": -21.72918946886605,
    "fees_usd": 38.535133902119256,
    "turnover_usd": 91634.61424339122,
    "maker_turnover_usd": 49964.0,
    "taker_turnover_usd": 41670.61424339122,
    "fills": 23781,
    "maker_fills": 12585,
    "forced_flattens": 11196,
    "post_only_rejects": 3221,
    "max_dd_usd": -21.629511955219236,
    "fee_to_gross": null,
    "maker_fill_rate": 0.5292039863756781,
    "avg_abs_inventory_usd": 9.477874007658027,
    "inventory_dwell_frac": 0.2463333120574619,
    "time_at_soft_cap_frac": 0.23648887697440088,
    "adverse_1m_bps": -2.5307729812348057,
    "adverse_5m_bps": -1.9079468925813434,
    "maker_fill_quality_bps": -2.4945032676563796,
    "pair_net": {
      "PF_ADAUSD": -9.36045383405836,
      "PF_ETHUSD": -10.155612759878558,
      "PF_HYPEUSD": -4.155901816916167,
      "PF_LINKUSD": -3.37202919363826,
      "PF_SOLUSD": -4.161612483448643,
      "PF_SUIUSD": -3.487858140175436,
      "PF_TAOUSD": -5.462948521560885,
      "PF_XBTUSD": -7.873166977510019,
      "PF_XRPUSD": -4.59518741278283,
      "PF_ZECUSD": -7.639552231016145
    },
    "leave_one_pair_out_net": {
      "PF_ADAUSD": -50.90386953692694,
      "PF_ETHUSD": -50.108710611106744,
      "PF_HYPEUSD": -56.10842155406914,
      "PF_LINKUSD": -56.89229417734704,
      "PF_SOLUSD": -56.10271088753666,
      "PF_SUIUSD": -56.77646523080987,
      "PF_TAOUSD": -54.80137484942442,
      "PF_XBTUSD": -52.391156393475285,
      "PF_XRPUSD": -55.669135958202475,
      "PF_ZECUSD": -52.624771139969155
    },
    "min_leave_one_pair_out": -56.89229417734704
  },
  "fee_1.50x": {
    "net_pnl_usd": -67.97135015140965,
    "gross_pnl_usd": -21.72918946886605,
    "fees_usd": 46.24216068254361,
    "turnover_usd": 91634.61424339122,
    "maker_turnover_usd": 49964.0,
    "taker_turnover_usd": 41670.61424339122,
    "fills": 23781,
    "maker_fills": 12585,
    "forced_flattens": 11196,
    "post_only_rejects": 3221,
    "max_dd_usd": -23.700095088432995,
    "fee_to_gross": null,
    "maker_fill_rate": 0.5292039863756781,
    "avg_abs_inventory_usd": 9.477874007658027,
    "inventory_dwell_frac": 0.2463333120574619,
    "time_at_soft_cap_frac": 0.23648887697440088,
    "adverse_1m_bps": -2.5307729812348057,
    "adverse_5m_bps": -1.9079468925813434,
    "maker_fill_quality_bps": -2.4945032676563796,
    "pair_net": {
      "PF_ADAUSD": -10.424648899244925,
      "PF_ETHUSD": -11.328733857865842,
      "PF_HYPEUSD": -4.656226114538806,
      "PF_LINKUSD": -3.7561477640955854,
      "PF_SOLUSD": -4.7178551041743395,
      "PF_SUIUSD": -3.794213630089118,
      "PF_TAOUSD": -6.274881787745963,
      "PF_XBTUSD": -9.11522020844442,
      "PF_XRPUSD": -5.46945943436977,
      "PF_ZECUSD": -8.433963350840889
    },
    "leave_one_pair_out_net": {
      "PF_ADAUSD": -57.54670125216472,
      "PF_ETHUSD": -56.64261629354381,
      "PF_HYPEUSD": -63.31512403687085,
      "PF_LINKUSD": -64.21520238731406,
      "PF_SOLUSD": -63.25349504723531,
      "PF_SUIUSD": -64.17713652132053,
      "PF_TAOUSD": -61.69646836366369,
      "PF_XBTUSD": -58.85612994296523,
      "PF_XRPUSD": -62.501890717039885,
      "PF_ZECUSD": -59.53738680056876
    },
    "min_leave_one_pair_out": -64.21520238731406
  },
  "fill_p_0.25_delay2": {
    "net_pnl_usd": -44.23502707376815,
    "gross_pnl_usd": -18.953008181282534,
    "fees_usd": 25.282018892485617,
    "turnover_usd": 74566.437784971,
    "maker_turnover_usd": 40004.0,
    "taker_turnover_usd": 34562.437784971,
    "fills": 19247,
    "maker_fills": 10042,
    "forced_flattens": 9205,
    "post_only_rejects": 3579,
    "max_dd_usd": -16.87968721910328,
    "fee_to_gross": null,
    "maker_fill_rate": 0.5217436483607835,
    "avg_abs_inventory_usd": 7.854103357331963,
    "inventory_dwell_frac": 0.2025690529684096,
    "time_at_soft_cap_frac": 0.19616556032135077,
    "adverse_1m_bps": -2.6502627675133326,
    "adverse_5m_bps": -2.113465453569349,
    "maker_fill_quality_bps": -2.5262272768830005,
    "pair_net": {
      "PF_ADAUSD": -6.450698573927555,
      "PF_ETHUSD": -7.855701307751299,
      "PF_HYPEUSD": -2.466925306542169,
      "PF_LINKUSD": -2.421125167497584,
      "PF_SOLUSD": -3.3916562607029976,
      "PF_SUIUSD": -2.721037495721008,
      "PF_TAOUSD": -3.889998758144717,
      "PF_XBTUSD": -5.361999755961614,
      "PF_XRPUSD": -3.3271379026545675,
      "PF_ZECUSD": -6.348746544864641
    },
    "leave_one_pair_out_net": {
      "PF_ADAUSD": -37.7843284998406,
      "PF_ETHUSD": -36.379325766016855,
      "PF_HYPEUSD": -41.768101767225986,
      "PF_LINKUSD": -41.813901906270566,
      "PF_SOLUSD": -40.84337081306516,
      "PF_SUIUSD": -41.513989578047145,
      "PF_TAOUSD": -40.34502831562344,
      "PF_XBTUSD": -38.87302731780654,
      "PF_XRPUSD": -40.90788917111358,
      "PF_ZECUSD": -37.88628052890351
    },
    "min_leave_one_pair_out": -41.813901906270566
  },
  "fill_p_0.20_delay3": {
    "net_pnl_usd": -27.56370634158403,
    "gross_pnl_usd": -13.391501662928974,
    "fees_usd": 14.172204678655056,
    "turnover_usd": 41168.809357310034,
    "maker_turnover_usd": 21374.0,
    "taker_turnover_usd": 19794.809357310038,
    "fills": 10482,
    "maker_fills": 5351,
    "forced_flattens": 5131,
    "post_only_rejects": 4276,
    "max_dd_usd": -11.951410508601962,
    "fee_to_gross": null,
    "maker_fill_rate": 0.5104941804999046,
    "avg_abs_inventory_usd": 4.449403782202879,
    "inventory_dwell_frac": 0.11302853094362746,
    "time_at_soft_cap_frac": 0.11125425517429194,
    "adverse_1m_bps": -3.419857268248575,
    "adverse_5m_bps": -2.8315299535698832,
    "maker_fill_quality_bps": -3.288735570661912,
    "pair_net": {
      "PF_ADAUSD": -4.305138190861817,
      "PF_ETHUSD": -4.299428033319886,
      "PF_HYPEUSD": -1.7130424463869076,
      "PF_LINKUSD": -1.8836413016412652,
      "PF_SOLUSD": -1.9274540376027276,
      "PF_SUIUSD": -2.1832789632993754,
      "PF_TAOUSD": -2.187409475284383,
      "PF_XBTUSD": -2.6240438414614444,
      "PF_XRPUSD": -2.602364477021714,
      "PF_ZECUSD": -3.83790557470451
    },
    "leave_one_pair_out_net": {
      "PF_ADAUSD": -23.258568150722212,
      "PF_ETHUSD": -23.264278308264146,
      "PF_HYPEUSD": -25.850663895197123,
      "PF_LINKUSD": -25.680065039942765,
      "PF_SOLUSD": -25.6362523039813,
      "PF_SUIUSD": -25.380427378284654,
      "PF_TAOUSD": -25.376296866299647,
      "PF_XBTUSD": -24.939662500122587,
      "PF_XRPUSD": -24.961341864562318,
      "PF_ZECUSD": -23.72580076687952
    },
    "min_leave_one_pair_out": -25.850663895197123
  },
  "binance_lag_60s": {
    "net_pnl_usd": -48.3661615254466,
    "gross_pnl_usd": -18.195714254074836,
    "fees_usd": 30.17044727137176,
    "turnover_usd": 89598.09454274333,
    "maker_turnover_usd": 48762.0,
    "taker_turnover_usd": 40836.09454274333,
    "fills": 23235,
    "maker_fills": 12267,
    "forced_flattens": 10968,
    "post_only_rejects": 5318,
    "max_dd_usd": -18.47274999476475,
    "fee_to_gross": null,
    "maker_fill_rate": 0.5279535183989671,
    "avg_abs_inventory_usd": 9.289662927899899,
    "inventory_dwell_frac": 0.2410787334899237,
    "time_at_soft_cap_frac": 0.2318252144607843,
    "adverse_1m_bps": -2.5982900519841854,
    "adverse_5m_bps": -2.0003881346408385,
    "maker_fill_quality_bps": -2.5270601546428253,
    "pair_net": {
      "PF_ADAUSD": -7.431923948615106,
      "PF_ETHUSD": -7.608656756034482,
      "PF_HYPEUSD": -3.557015778578717,
      "PF_LINKUSD": -2.7746310280378705,
      "PF_SOLUSD": -3.520724638637518,
      "PF_SUIUSD": -3.1485654306244655,
      "PF_TAOUSD": -4.222801527677802,
      "PF_XBTUSD": -6.303455277553662,
      "PF_XRPUSD": -3.7702615801505073,
      "PF_ZECUSD": -6.028125559536465
    },
    "leave_one_pair_out_net": {
      "PF_ADAUSD": -40.93423757683149,
      "PF_ETHUSD": -40.757504769412115,
      "PF_HYPEUSD": -44.809145746867884,
      "PF_LINKUSD": -45.591530497408726,
      "PF_SOLUSD": -44.84543688680908,
      "PF_SUIUSD": -45.217596094822134,
      "PF_TAOUSD": -44.1433599977688,
      "PF_XBTUSD": -42.06270624789294,
      "PF_XRPUSD": -44.59589994529609,
      "PF_ZECUSD": -42.33803596591014
    },
    "min_leave_one_pair_out": -45.591530497408726
  },
  "binance_lag_300s": {
    "net_pnl_usd": -45.42408435301901,
    "gross_pnl_usd": -17.76974921961064,
    "fees_usd": 27.654335133408367,
    "turnover_usd": 81864.67026681651,
    "maker_turnover_usd": 44260.0,
    "taker_turnover_usd": 37604.67026681651,
    "fills": 21174,
    "maker_fills": 11132,
    "forced_flattens": 10042,
    "post_only_rejects": 12454,
    "max_dd_usd": -14.058123417990952,
    "fee_to_gross": null,
    "maker_fill_rate": 0.5257391140077453,
    "avg_abs_inventory_usd": 8.510964098305296,
    "inventory_dwell_frac": 0.22031479353894334,
    "time_at_soft_cap_frac": 0.21247683057598038,
    "adverse_1m_bps": -2.645526186331281,
    "adverse_5m_bps": -1.8847712519163071,
    "maker_fill_quality_bps": -2.7048141216694797,
    "pair_net": {
      "PF_ADAUSD": -5.296522208167451,
      "PF_ETHUSD": -7.071828071338185,
      "PF_HYPEUSD": -3.1139725724820426,
      "PF_LINKUSD": -2.3977715625421085,
      "PF_SOLUSD": -3.4938723762106587,
      "PF_SUIUSD": -3.1599571829061657,
      "PF_TAOUSD": -5.444777630599866,
      "PF_XBTUSD": -5.02687478085795,
      "PF_XRPUSD": -4.051039768466855,
      "PF_ZECUSD": -6.367468199447727
    },
    "leave_one_pair_out_net": {
      "PF_ADAUSD": -40.12756214485156,
      "PF_ETHUSD": -38.35225628168082,
      "PF_HYPEUSD": -42.31011178053697,
      "PF_LINKUSD": -43.0263127904769,
      "PF_SOLUSD": -41.93021197680835,
      "PF_SUIUSD": -42.26412717011284,
      "PF_TAOUSD": -39.979306722419146,
      "PF_XBTUSD": -40.39720957216106,
      "PF_XRPUSD": -41.373044584552154,
      "PF_ZECUSD": -39.056616153571284
    },
    "min_leave_one_pair_out": -43.0263127904769
  }
}
```

## Promotion note

NO DEPLOY / NO PAPER. Failed: live_like_positive, calibrated_healthy, fold_distribution, pair_loo, fee_25_survival, lag_300_survival Vanilla AS is a labeled ablation and lost to value_profile. Do not deploy or restart services.

## Limitations

- Minute OHLC does not reveal intrabar path, queue rank, cancellations ahead, or actual Kraken book spread. Both-side touches are resolved adversarially to one fill.
- Binance lead/lag and basis are proxies; profile levels are basis-normalized and explicitly lag-stressed.
- Results support at most a paper experiment. Live parity needs a completed-tick-bar Binance feed, synchronized Kraken snapshots, and exchange order telemetry.
