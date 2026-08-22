# MM model search (research only)

**Status:** PASS on ETH OOS with `v7_q90_liq` (blunt fee floor kept).
**LIVE:** ETH=`v7_q90_liq` (`kraken-mm-eth`); XBT=`v11_vol_regime_width` (`kraken-mm`). No ClickHouse MCP.

## Objective

Beat `blunt_live` on walk-forward OOS **fee-adj equity AND period Sharpe**
(PF_ETHUSD) using **blunt quote width** + better **side / size / inventory**.

## Hard constraint (v0 v3 FAIL)

Do **NOT** drop fee floor / join-flood on microprice/OF  strength . Prefer
overlays that blank/reduce adverse side, �-scale clip, AS reservation
(worsen-only), intensity sizing, MLOFI skew, toxicity, regime switch, basis.

## Paper citations by arm

| Arm | Mechanism | Citation / URL |
|-----|-----------|----------------|
| `v4_of_l2_skew` | OFI skew-first (blank/shrink adverse) | [arxiv 2608.07690](https://arxiv.org/html/2608.07690); Cont Kukanov Stoikov OFI 2014 |
| `v5_vol_clip` | clip " 1/� | vol targeting / risk parity (practitioner) |
| `v6_as_reserv` | reservation + Gu�ant � size | [Avellaneda Stoikov 2008](https://people.orie.cornell.edu/sstoikov/papers/HighFrequencyTrading.pdf); Gu�ant � (Hummingbot AS deep-dive) |
| `v7_q90_liq` | q90 fade/cascade liq skew | local `liq_reversal` / prior ETH blunt+liq PASS |
| `v8_combo` / `v9_vol_liq` | stacks | combination of above |
| `v10_intensity_size` | size " �=A e^{-��} | [Gu�ant 2012](https://doi.org/10.1007/s11579-012-0087-0); local �H"0.17/bp (`fill_intensity.py`) |
| `v11_vol_regime_width` | high-� step-behind (fee floor kept) | AS/GLFT half-spread �! with � ([hftbacktest GLFT](https://hftbacktest.readthedocs.io/en/py-v2.2.0/tutorials/GLFT%20Market%20Making%20Model%20and%20Grid%20Trading.html)) |
| `v12_mlofi_skew` | multi-level depth-weighted imb | [Xu et al. MLOFI 2019](https://doi.org/10.1142/s2382626619500114); local notebook `Market_Impact_in_Trader_Agents_MLOFI.ipynb` |
| `v13_tox_markout` | rolling aggressor markout blank | Cartea Jaimungal adverse selection / toxicity gating |
| `v14_qret_clip` | clip from q90\|�mid\| risk budget | return-distribution vol targeting |
| `v15_regime_oneside` | trend �! one-sided | *Market Making with Alpha Signals* (local MM Papers) |
| `v16_arrival_asym` | size " opposite MO arrival | Gu�ant/Cartea arrival asymmetry; [persistent OF SIAM 2021](https://doi.org/10.1137/20m1376054) |
| `v17_pf_ff_basis` | PF"FF mid basis lean | cross-venue basis / UHFT lead-lag (local HFT notebook) |
| `v18_intensity_tox` | intensity + tox | Gu�ant + Cartea stack |

Local corpus: `/home/dev/auto-research/papers/MM Papers/` and
`/home/dev/auto-research/books/10. Market Making/`.

## Pass rule

PASS if **any** candidate beats `blunt_live` on OOS fee-adj equity **and**
period Sharpe (PF_ETHUSD), with min fill activity.

## Artifacts

| Path | Role |
|------|------|
| `research/MM_MODEL_SEARCH.md` | this note |
| `research/run_mm_model_search.py` | walk-forward runner |
| `research/out/mm_model_search_summary.json` | machine summary |
| `research/out/MM_MODEL_SEARCH_BAKEOFF.md` | verdict table |
| `notebooks/kraken_mm_model_search.ipynb` | equity / signals / fills |

```bash
cd /home/dev/dev/lab/quant/python/strategies
PYTHONPATH=. /home/dev/.venvs/dev/bin/python \
  kraken_mm/research/run_mm_model_search.py --symbols PF_ETHUSD
```

## Latest bakeoff

**PASS** — v7_q90_liq PASS vs blunt: eq +0.0679->+0.0794, period Sharpe 0.02164244382957032->0.025026035748274455

Best arm: `v7_q90_liq`

Missing signal: `None`

- Artifacts: `research/out/mm_model_search_summary.json`, `research/out/MM_MODEL_SEARCH_BAKEOFF.md`, `research/out/mm_model_search_equity.png`
- LIVE applied: False (XBT untouched)

