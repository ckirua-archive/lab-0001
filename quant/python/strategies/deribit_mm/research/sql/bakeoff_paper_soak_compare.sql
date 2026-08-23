-- Bakeoff paper soak comparison (read-only).
-- Strategy tag lives in trade_id / order_id: sim:{strategy_id}:...
-- Arms sharing paper-carry-target are split by time cuts (set below).
-- Usage: clickhouse-client / driver with ~/.env — never MCP.

-- === knobs ===
-- FAIR_TOX_START_UTC / FADE_START_UTC: wall times when Phase 1 / Phase 2 began.
-- Leave FADE_START far future until Phase 2 is applied.

WITH
    toDateTime64('2026-08-21 18:07:31', 3, 'UTC') AS fair_tox_start,
    toDateTime64('2026-08-21 18:09:36', 3, 'UTC') AS fade_start
SELECT
    multiIf(
        strategy_id = 'paper-cartea', 'paper-cartea',
        strategy_id = 'paper-carry-target' AND ts >= fade_start, 'carry_fade_on_fair_tox',
        strategy_id = 'paper-carry-target' AND ts >= fair_tox_start, 'fair_tox',
        strategy_id = 'paper-carry-target', 'carry_pre_fair_tox',
        strategy_id
    ) AS arm,
    strategy_id,
    count() AS n_fills,
    min(ts) AS t0,
    max(ts) AS t1,
    dateDiff('second', min(ts), max(ts)) AS span_s,
    count() / greatest(dateDiff('second', min(ts), max(ts)), 1) * 3600.0 AS fills_per_hour,
    avg(amount_btc) AS mean_amt_btc,
    sum(abs(coalesce(fee_est_btc, fee, 0))) AS fees_btc
FROM
(
    SELECT
        ts,
        trade_id,
        amount_btc,
        fee,
        fee_est_btc,
        if(
            startsWith(trade_id, 'sim:') AND length(splitByChar(':', trade_id)) >= 2,
            splitByChar(':', trade_id)[2],
            'unknown'
        ) AS strategy_id
    FROM deribit_mm.fills FINAL
    WHERE src = 'sim'
      AND ts >= now() - INTERVAL 24 HOUR
)
GROUP BY arm, strategy_id
ORDER BY arm;

-- Markout m5 by arm (join on trade_id)
WITH
    toDateTime64('2026-08-21 18:07:31', 3, 'UTC') AS fair_tox_start,
    toDateTime64('2026-08-21 18:09:36', 3, 'UTC') AS fade_start
SELECT
    multiIf(
        strategy_id = 'paper-cartea', 'paper-cartea',
        strategy_id = 'paper-carry-target' AND f.ts >= fade_start, 'carry_fade_on_fair_tox',
        strategy_id = 'paper-carry-target' AND f.ts >= fair_tox_start, 'fair_tox',
        strategy_id = 'paper-carry-target', 'carry_pre_fair_tox',
        strategy_id
    ) AS arm,
    count() AS n_mo,
    avg(m.markout_5s_bps) AS mean_m5_bps,
    median(m.markout_5s_bps) AS med_m5_bps,
    avg(m.markout_1s_bps) AS mean_m1_bps,
    avg(m.markout_30s_bps) AS mean_m30_bps,
    avg(m.fee_bps) AS mean_fee_bps,
    avg(m.markout_5s_bps - coalesce(m.fee_bps, 1.5)) AS mean_fee_on_m5_bps
FROM deribit_mm.fills AS f FINAL
INNER JOIN deribit_mm.fills_markouts AS m FINAL
    ON f.trade_id = m.trade_id AND f.instrument = m.instrument
WHERE f.src = 'sim'
  AND m.src = 'sim'
  AND f.ts >= now() - INTERVAL 24 HOUR
  AND m.markout_5s_bps IS NOT NULL
GROUP BY arm
ORDER BY arm;

-- How to read:
--   strategy tag  -> splitByChar(':', trade_id)[2]  (paper-cartea | paper-carry-target)
--   arm           -> strategy + time cut (fair_tox vs carry_fade_on_fair_tox)
--   m5            -> mean markout_5s_bps (higher / less negative = better)
--   fill rate     -> fills_per_hour
--   equity        -> paper soaks share one Deribit account; use fee-on cumsum from
--                   sim fills x signed m5 USD, NOT account_snapshots.equity
