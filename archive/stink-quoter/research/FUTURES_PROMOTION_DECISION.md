# Futures promotion decision

### Fee-hurdle entry pack live deploy *(2026-08-13)* — **LIVE AUTHORIZED**

User authorized paper→live despite fill gate &lt;30. Deployed:

- **Entry pack:** `sell_flow_arm=False`, `profile_min_depth=0.012`, `profile_max_depth=0.03`
- **Fee hurdle:** frozen entry_pack ridge + skip 14.2358 / full 17.5448 bps (`STINK_FEE_HURDLE=1`; kill-switch `=0`)
- **Unchanged:** trail +8/−4, exit 30m, max_pos=1, $100 equity, live10 pairs, immediate taker exits
- **Not enabled:** `um_toxicity` remains shadow-only
- **Services:** restarted `stink-quoter-futures-live` + `stink-quoter-shadow` (full_shadow); spot left stopped; gateway untouched

See ledger row `fee_hurdle_live_deploy`. Shadow deployed baseline now = entry pack + fee hurdle.

---

**NO DEPLOY / NO PAPER** *(prior discrete-MM note)*

NO DEPLOY / NO PAPER. Failed: live_like_positive, calibrated_healthy, fold_distribution, pair_loo, fee_25_survival, lag_300_survival Vanilla AS is a labeled ablation and lost to value_profile. Do not deploy or restart services.

Source: `research/FUTURES_DISCRETE_MM.md`. No live change was made.

### Recency-aware rolling validation *(2026-08-11)* — **PAPER ONLY** *(superseded by 2026-08-13 user-authorized live)*

Selected `fee_hurdle` with 6w train/4w validation/Nonew half-life. Latest exact validation ends 2026-03-31 because Kraken spot-flow/profile Q2/Q3 archives are unavailable. See [`FUTURES_RECENCY_ROLLING.md`](FUTURES_RECENCY_ROLLING.md).
