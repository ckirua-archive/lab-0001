# Futures robust live edge

**Generated:** 2026-08-11T18:46:39.834453+00:00
**Verdict:** REJECT

## Result

The exact-live rule did not clear every adversarial promotion gate; it remains disabled.

The rule is disabled by default. No config, gateway, service, or process was changed.

## Architecture: cleaner, not market maker

The existing custom stink quote generator remains the sole source of every quote level. This study never creates a bid/ask, microprice quote, VA quote, or continuous two-sided market-making level. The callback sees an already-generated stink candidate and may only return 0x, 0.5x, or 1x. Continuous-MM/AS quote generation is irrelevant here; the inventory control was tested only as a same-side sizing overlay and is a no-op under max_positions=1.

## Best rule

`{"actions": "0x below skip, 0.5x below full, 1x otherwise", "architecture": "post-generator cleaner; existing stink levels unchanged", "deployment": "disabled", "family": "equal-pair shrunken side/session/depth cells with partial pair pooling", "features": ["depth_bin", "drawdown_bin", "pair_partial_pool_offset", "rv_ratio_bin", "side", "utc_session"], "fold_selected_specs": ["core_rv_dd_cell50_pair100_skip15_full1.15", "core_rv_dd_cell50_pair100_skip15_full1.15", "core_cell50_pair100_skip15_full1.15", "core_cell50_pairoff_skip15_full1.15"]}`

Retained candidates use side, quote-depth bin, UTC session, train-only partial pair pooling, and optionally completed-bar RV/drawdown bins. The same `RobustLiveEdgePolicy.from_context` function is called by sim and live.

## Aggregate OOS

| rule | profile | net | DD | fills | fees |
|---|---|---:|---:|---:|---:|
| baseline | calibrated | 93.06 | -2.14 | 1685 | 51.13 |
| baseline | live_like | -12.79 | -14.77 | 1371 | 52.39 |
| entry_pack | calibrated | 114.21 | -1.74 | 1633 | 48.77 |
| entry_pack | live_like | -10.42 | -13.69 | 1328 | 50.19 |
| core | calibrated | 74.90 | -1.24 | 1369 | 33.82 |
| core | live_like | -12.84 | -13.44 | 1149 | 35.78 |
| core_rv_dd | calibrated | 75.64 | -1.61 | 1368 | 34.02 |
| core_rv_dd | live_like | -10.42 | -12.39 | 1131 | 36.29 |
| exact | calibrated | 75.42 | -1.18 | 1369 | 33.64 |
| exact | live_like | -10.65 | -12.63 | 1132 | 35.86 |
| prior_fee_hurdle | calibrated | 95.67 | -1.42 | 1324 | 31.82 |
| prior_fee_hurdle | live_like | 3.18 | -5.13 | 1028 | 31.09 |
| ev_cleaner_holdout | calibrated | 26.63 | -1.31 | 678 | 15.94 |
| ev_cleaner_holdout | live_like | -1.09 | -2.91 | 585 | 16.71 |

## Fold OOS

- wf1: cal 39.55, live_like 0.06; selected `core_rv_dd_cell50_pair100_skip15_full1.15`.
- wf2: cal 10.04, live_like -1.06; selected `core_rv_dd_cell50_pair100_skip15_full1.15`.
- wf3: cal 7.50, live_like -3.77; selected `core_cell50_pair100_skip15_full1.15`.
- wf4: cal 18.34, live_like -5.88; selected `core_cell50_pairoff_skip15_full1.15`.

## Stress and robustness

- Fee stress: `{"1.0": {"avg_net_per_trade": -0.009407680435911713, "fee_to_gross": 1.4221740216724574, "fees_usd": 35.85763520499619, "fills": 1132, "funding_usd": -0.005113304660099592, "gross_pnl_usd": 25.21325425620424, "max_dd_usd": -12.627898982853797, "net_pnl_usd": -10.649494253452058, "turnover_usd": 71715.27040999239, "win_rate": 0.6757950530035336}, "1.25": {"avg_net_per_trade": -0.017326769482951504, "fee_to_gross": 1.777717527090572, "fees_usd": 44.82204400624524, "fills": 1132, "funding_usd": -0.005113304660099592, "gross_pnl_usd": 25.21325425620424, "max_dd_usd": -20.152100262339413, "net_pnl_usd": -19.6139030547011, "turnover_usd": 71715.27040999239, "win_rate": 0.6015901060070671}, "1.5": {"avg_net_per_trade": -0.025245858529991297, "fee_to_gross": 2.1332610325086865, "fees_usd": 53.78645280749429, "fills": 1132, "funding_usd": -0.005113304660099592, "gross_pnl_usd": 25.21325425620424, "max_dd_usd": -28.962041712074328, "net_pnl_usd": -28.578311855950147, "turnover_usd": 71715.27040999239, "win_rate": 0.5318021201413428}}`
- Threshold perturbation: `{"0.9": {"calibrated": {"avg_net_per_trade": 0.06022389118809451, "fee_to_gross": 0.30535047380064245, "fees_usd": 40.58231428445261, "fills": 1533, "funding_usd": 0.0014906320848480238, "gross_pnl_usd": 132.90404884371665, "max_dd_usd": -1.6089688787257472, "net_pnl_usd": 92.32322519134888, "turnover_usd": 101242.51604327337, "win_rate": 0.8825831702544031}, "live_like": {"avg_net_per_trade": -0.007797405682470689, "fee_to_gross": 1.3004283980169387, "fees_usd": 41.80190660918426, "fills": 1239, "funding_usd": -0.003798935183405898, "gross_pnl_usd": 32.14471990378648, "max_dd_usd": -12.48290121472988, "net_pnl_usd": -9.660985640581183, "turnover_usd": 83603.81321836852, "win_rate": 0.6811945117029863}}, "1.0": {"calibrated": {"avg_net_per_trade": 0.055092972874712105, "fee_to_gross": 0.30844532675790487, "fees_usd": 33.63822278414398, "fills": 1369, "funding_usd": 0.0031759015810170657, "gross_pnl_usd": 109.05732674804383, "max_dd_usd": -1.1761932773581307, "net_pnl_usd": 75.42227986548087, "turnover_usd": 83464.27786131894, "win_rate": 0.8758217677136596}, "live_like": {"avg_net_per_trade": -0.009407680435911713, "fee_to_gross": 1.4221740216724574, "fees_usd": 35.85763520499619, "fills": 1132, "funding_usd": -0.005113304660099592, "gross_pnl_usd": 25.21325425620424, "max_dd_usd": -12.627898982853797, "net_pnl_usd": -10.649494253452058, "turnover_usd": 71715.27040999239, "win_rate": 0.6757950530035336}}, "1.1": {"calibrated": {"avg_net_per_trade": 0.03980146097908704, "fee_to_gross": 0.3281675287129315, "fees_usd": 21.48255637415127, "fills": 1105, "funding_usd": 0.0010073957442492327, "gross_pnl_usd": 65.46216336029819, "max_dd_usd": -1.1761932773581307, "net_pnl_usd": 43.98061438189118, "turnover_usd": 53274.63263413325, "win_rate": 0.8751131221719457}, "live_like": {"avg_net_per_trade": -0.007716405904399682, "fee_to_gross": 1.4870110226621969, "fees_usd": 22.941254120917517, "fills": 974, "funding_usd": -0.002288556056490268, "gross_pnl_usd": 15.427763326088716, "max_dd_usd": -9.26970165904823, "net_pnl_usd": -7.51577935088529, "turnover_usd": 45882.50824183503, "win_rate": 0.6786447638603696}}}`
- Maker-touch stress: `{"0.4": {"avg_net_per_trade": 0.052499836547766646, "fee_to_gross": 0.3409970473753554, "fees_usd": 37.188226415732316, "fills": 1369, "funding_usd": 0.0031759015810170657, "gross_pnl_usd": 109.05732674804383, "max_dd_usd": -1.1761932773581307, "net_pnl_usd": 71.87227623389253, "turnover_usd": 83464.27786131894, "win_rate": 0.8597516435354273}, "0.5": {"avg_net_per_trade": 0.05337811271684843, "fee_to_gross": 0.32997201942605686, "fees_usd": 35.98586634025935, "fills": 1369, "funding_usd": 0.0031759015810170657, "gross_pnl_usd": 109.05732674804383, "max_dd_usd": -1.1761932773581307, "net_pnl_usd": 73.0746363093655, "turnover_usd": 83464.27786131894, "win_rate": 0.8641344046749452}, "0.7": {"avg_net_per_trade": 0.055092972874712105, "fee_to_gross": 0.30844532675790487, "fees_usd": 33.63822278414398, "fills": 1369, "funding_usd": 0.0031759015810170657, "gross_pnl_usd": 109.05732674804383, "max_dd_usd": -1.1761932773581307, "net_pnl_usd": 75.42227986548087, "turnover_usd": 83464.27786131894, "win_rate": 0.8758217677136596}, "0.9": {"avg_net_per_trade": 0.057271455543364144, "fee_to_gross": 0.28232862343653115, "fees_usd": 30.865299393777384, "fills": 1370, "funding_usd": 0.0031759015810170657, "gross_pnl_usd": 109.32401758660525, "max_dd_usd": -1.1641932773581303, "net_pnl_usd": 78.46189409440888, "turnover_usd": 83539.31650556097, "win_rate": 0.8941605839416058}}`
- Exact pair LOO: `{"base": {"PF_ADAUSD": -10.425749383756319, "PF_ETHUSD": -14.426535896800193, "PF_HYPEUSD": -7.0815277834809605, "PF_LINKUSD": -10.378306399189773, "PF_SOLUSD": -8.56817942999896, "PF_SUIUSD": -9.829100507916081, "PF_TAOUSD": -7.345328651860976, "PF_XBTUSD": -10.58913504394815, "PF_XRPUSD": -10.650523387338113, "PF_ZECUSD": -8.49948912385258}, "fee25": {"PF_ADAUSD": -19.24977874770316, "PF_ETHUSD": -22.01832322696275, "PF_HYPEUSD": -15.697820601725674, "PF_LINKUSD": -19.287321890930002, "PF_SOLUSD": -16.97958674386249, "PF_SUIUSD": -18.675605915121533, "PF_TAOUSD": -14.757653486391426, "PF_XBTUSD": -19.392862751112578, "PF_XRPUSD": -19.042904246334313, "PF_ZECUSD": -15.858467557029275}}`
- Block bootstrap: `{"day": {"block": "day", "blocks": 61, "iterations": 5000, "median_net": -10.881288787421672, "net_ci95": [-23.693349859679156, 2.4869571660544008], "p_net_gt_0": 0.0568}, "week": {"block": "week", "blocks": 11, "iterations": 5000, "median_net": -10.550749451949919, "net_ci95": [-19.519919134684123, -2.5700876951394074], "p_net_gt_0": 0.0034}}`
- Concentration: `{"by_month_net": {"2026-01": -1.3946773058535054, "2026-02": -0.4685920541643404, "2026-03": -8.786224893434207}, "by_pair_net": {"PF_ADAUSD": -0.4514490424318348, "PF_ETHUSD": 0.754428649342327, "PF_HYPEUSD": -3.4440457430621936, "PF_LINKUSD": 0.3060901156393809, "PF_SOLUSD": -2.410060110038811, "PF_SUIUSD": -3.713215500249749, "PF_TAOUSD": -3.6642202544654023, "PF_XBTUSD": 0.4405555063448039, "PF_XRPUSD": 2.9458682051350165, "PF_ZECUSD": -1.413446079665595}, "by_session_net": {"asia": -10.532310556774993, "cme": 2.4546374931921653, "london": -2.5718211898692274}, "by_week_net": {"2026-W04": 0.058225013957320215, "2026-W05": -0.643411383065176, "2026-W06": 0.831626549497522, "2026-W07": -1.1086884981488585, "2026-W08": 0.31668178601623653, "2026-W09": -1.3964608094966995, "2026-W10": -2.6461479038619196, "2026-W11": -1.7155244995043064, "2026-W12": -1.072256332354859, "2026-W13": -3.7116398240760082, "2026-W14": 0.43810164758468684}, "leave_one_pair_out_net": {"PF_ADAUSD": -10.19804521102022, "PF_ETHUSD": -11.403922902794381, "PF_HYPEUSD": -7.205448510389861, "PF_LINKUSD": -10.955584369091435, "PF_SOLUSD": -8.239434143413243, "PF_SUIUSD": -6.936278753202306, "PF_TAOUSD": -6.985273998986653, "PF_XBTUSD": -11.090049759796859, "PF_XRPUSD": -13.595362458587072, "PF_ZECUSD": -9.23604817378646}, "leave_one_week_out_net": {"2026-W04": -10.707719267409376, "2026-W05": -10.006082870386878, "2026-W06": -11.481120802949576, "2026-W07": -9.540805755303197, "2026-W08": -10.96617603946829, "2026-W09": -9.253033443955355, "2026-W10": -8.003346349590135, "2026-W11": -8.933969753947748, "2026-W12": -9.577237921097195, "2026-W13": -6.9378544293760465, "2026-W14": -11.087595901036742}, "min_leave_one_pair_out": -13.595362458587072, "min_leave_one_week_out": -11.481120802949576, "note": "Attribution LOO on realized shared-book OOS trades; it does not substitute skipped opportunities."}`

## Pair and policy investigation

XRP/ADA dominance was tested through train-only partial-pooling offsets and exact leave-one-pair book reruns. Offsets are not a hand-maintained allow/deny list; unseen pairs receive zero. The fold policies show whether the effect persisted: [{"PF_ADAUSD": -0.9749236804414898, "PF_ETHUSD": 2.4384606681322465, "PF_SOLUSD": -0.4816844034647244, "PF_SUIUSD": 1.4899487634990858, "PF_TAOUSD": -3.870208450912831, "PF_XBTUSD": 0.4508566855777041, "PF_XRPUSD": 0.7530703502549918, "PF_ZECUSD": 2.946572093118337}, {"PF_ADAUSD": 4.903038665936113, "PF_ETHUSD": 7.723734328854715, "PF_HYPEUSD": -6.28599703519051, "PF_LINKUSD": -0.7838877442588507, "PF_SOLUSD": 5.3679176163136155, "PF_SUIUSD": -1.7843307795439263, "PF_TAOUSD": -7.5599185263732425, "PF_XBTUSD": 0.3977537435939929, "PF_XRPUSD": 8.483578719278315, "PF_ZECUSD": -1.6333713635900566}, {"PF_ADAUSD": 4.841682986297036, "PF_ETHUSD": 7.119923286784568, "PF_HYPEUSD": -8.036629897380285, "PF_LINKUSD": -0.035822917669228425, "PF_SOLUSD": 5.094375099922552, "PF_SUIUSD": -4.151446062778398, "PF_TAOUSD": -6.090509583955269, "PF_XBTUSD": 0.0010252504258768747, "PF_XRPUSD": 7.7262145812249345, "PF_ZECUSD": -0.6829428031762454}, {}]

- Inventory hybrid: rejected; `{"avg_net_per_trade": -0.009407680435911713, "fee_to_gross": 1.4221740216724574, "fees_usd": 35.85763520499619, "fills": 1132, "funding_usd": -0.005113304660099592, "gross_pnl_usd": 25.21325425620424, "max_dd_usd": -12.627898982853797, "net_pnl_usd": -10.649494253452058, "turnover_usd": 71715.27040999239, "win_rate": 0.6757950530035336}`
- No-repeat/rearm: rejected; `{"avg_net_per_trade": -0.0109335878149698, "fee_to_gross": 1.53381711006918, "fees_usd": 32.3475319202234, "fills": 1030, "funding_usd": -0.0036261034221056025, "gross_pnl_usd": 21.089562574226616, "max_dd_usd": -14.13438805926622, "net_pnl_usd": -11.261595449418893, "turnover_usd": 64695.063840446805, "win_rate": 0.6679611650485436}`

## Incremental feature screening

- **core_side_depth_session_pair_pool:** `exact_screened_rejected` — exact shared completed-bar callback, but negative live-like OOS.
- **plus_rv_drawdown:** `exact_screened_rejected` — exact shared completed-bar callback, but negative live-like OOS.
- **binance_tick_microprice_flow_basis_lag:** `rejected` — no Binance real-time feed exists in the futures service; exact parity fails.
- **tick_profile_va_poc_lvn_hvn:** `rejected` — historical completed Binance tick bars have no live futures-service twin.
- **spot_flow:** `rejected` — dense historical overlay and asynchronous one-pair REST refresh are not identical.
- **inventory_age_rearm:** `rejected` — max_positions=1 leaves q=0 whenever a new stink is generated; no causal incremental signal.

## Parity and promotion

- Exact callback parity test: PASS.
- Calibrated retention gate: False.
- Base live-like gate: False.
- +25% fees gate: False.
- Fold floor gate: False.
- Pair LOO gate: False.

**REJECT.** Do not paper or promote.
