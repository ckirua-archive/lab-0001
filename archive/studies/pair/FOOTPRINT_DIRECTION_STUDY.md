# Footprint Direction Study

## Fixed protocol

Features and the decision are known at `close[i]`. Every rolling reference is strictly prior. Each forward return interval starts at `close[i]` and ends strictly after *i* at `close[i+h]`. April 2026 is warmup only. Coefficients, 1/99 winsor limits, and standardization are fitted only on May. June is validation and July is held out.

Binance Vision `bookDepth` is aggregate base/notional depth at percentage bands. It is not top-of-book size, an L2 queue, or executable liquidity.

All models are predeclared and unselected. `flow_matched` is the only valid incremental-depth comparator for `combined`: it uses only flow columns on exactly the same combined complete-case rows in May, June, and July. `flow_only` remains the all-flow-available descriptive baseline and can have a different denominator. All models use an intercept, fixed L2 = 1, and the deterministic Newton solver. Horizons are 1, 3, and 10 footprints.

## Out-of-sample metrics

| Asset | Horizon | Model | Split | N | Up rate | Accuracy | ROC AUC | Log loss | Brier | Q1/Q2/Q3/Q4/Q5 mean signed bps |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| BTC | 1 | flow_only | June | 193831 | 0.497139 | 0.526479 | 0.536700 | 0.691140 | 0.248998 | -0.349/-0.129/-0.034/0.118/0.337 |
| BTC | 1 | flow_only | July | 113523 | 0.500145 | 0.528395 | 0.539728 | 0.690767 | 0.248812 | -0.325/-0.115/-0.006/0.117/0.362 |
| BTC | 1 | depth_only | June | 192961 | 0.497023 | 0.501562 | 0.501776 | 0.693134 | 0.249993 | -0.028/-0.020/0.004/-0.027/0.013 |
| BTC | 1 | depth_only | July | 113507 | 0.500119 | 0.501670 | 0.503019 | 0.693142 | 0.249997 | -0.006/0.022/-0.013/0.021/0.008 |
| BTC | 1 | combined | June | 192961 | 0.497023 | 0.526376 | 0.536817 | 0.691135 | 0.248995 | -0.345/-0.139/-0.030/0.122/0.334 |
| BTC | 1 | combined | July | 113507 | 0.500119 | 0.528161 | 0.539658 | 0.690771 | 0.248814 | -0.330/-0.113/0.008/0.110/0.357 |
| BTC | 1 | flow_matched (matched combined complete-case) | June | 192961 | 0.497023 | 0.526386 | 0.536524 | 0.691149 | 0.249003 | -0.346/-0.131/-0.029/0.112/0.336 |
| BTC | 1 | flow_matched (matched combined complete-case) | July | 113507 | 0.500119 | 0.528285 | 0.539650 | 0.690781 | 0.248819 | -0.323/-0.112/-0.006/0.110/0.363 |
| BTC | 3 | flow_only | June | 193829 | 0.494395 | 0.514830 | 0.521618 | 0.692509 | 0.249681 | -0.395/-0.161/-0.055/0.109/0.334 |
| BTC | 3 | flow_only | July | 113521 | 0.499159 | 0.514654 | 0.519572 | 0.692630 | 0.249742 | -0.262/-0.039/-0.008/0.079/0.327 |
| BTC | 3 | depth_only | June | 192959 | 0.494364 | 0.501687 | 0.504120 | 0.693142 | 0.249998 | -0.166/-0.056/-0.002/-0.006/0.056 |
| BTC | 3 | depth_only | July | 113505 | 0.499123 | 0.503053 | 0.505225 | 0.693112 | 0.249982 | -0.008/0.002/-0.043/0.057/0.088 |
| BTC | 3 | combined | June | 192959 | 0.494364 | 0.515768 | 0.522371 | 0.692458 | 0.249655 | -0.430/-0.178/-0.039/0.132/0.342 |
| BTC | 3 | combined | July | 113505 | 0.499123 | 0.515669 | 0.520736 | 0.692549 | 0.249701 | -0.247/-0.110/0.012/0.121/0.321 |
| BTC | 3 | flow_matched (matched combined complete-case) | June | 192959 | 0.494364 | 0.515151 | 0.521534 | 0.692491 | 0.249672 | -0.391/-0.163/-0.047/0.096/0.332 |
| BTC | 3 | flow_matched (matched combined complete-case) | July | 113505 | 0.499123 | 0.514154 | 0.519512 | 0.692623 | 0.249738 | -0.265/-0.042/0.000/0.092/0.310 |
| BTC | 10 | flow_only | June | 193822 | 0.488701 | 0.511877 | 0.514106 | 0.692754 | 0.249804 | -0.487/-0.271/-0.073/0.072/0.198 |
| BTC | 10 | flow_only | July | 113514 | 0.498872 | 0.506827 | 0.510411 | 0.692980 | 0.249916 | -0.229/0.009/0.055/0.124/0.367 |
| BTC | 10 | depth_only | June | 192952 | 0.488769 | 0.503250 | 0.505105 | 0.693100 | 0.249976 | -0.672/-0.139/0.131/0.039/0.085 |
| BTC | 10 | depth_only | July | 113498 | 0.498855 | 0.509146 | 0.510561 | 0.692999 | 0.249926 | -0.085/-0.200/0.055/0.316/0.240 |
| BTC | 10 | combined | June | 192952 | 0.488769 | 0.511127 | 0.515592 | 0.692773 | 0.249813 | -0.745/-0.300/0.028/0.122/0.339 |
| BTC | 10 | combined | July | 113498 | 0.498855 | 0.512529 | 0.516070 | 0.692795 | 0.249824 | -0.366/-0.033/0.095/0.196/0.433 |
| BTC | 10 | flow_matched (matched combined complete-case) | June | 192952 | 0.488769 | 0.512718 | 0.514310 | 0.692737 | 0.249795 | -0.491/-0.256/-0.101/0.072/0.221 |
| BTC | 10 | flow_matched (matched combined complete-case) | July | 113498 | 0.498855 | 0.506899 | 0.510322 | 0.692980 | 0.249917 | -0.220/-0.037/0.090/0.137/0.355 |
| HYPE | 1 | flow_only | June | 105023 | 0.498748 | 0.509831 | 0.513396 | 0.692899 | 0.249876 | 0.018/0.041/-0.199/-0.027/0.146 |
| HYPE | 1 | flow_only | July | 45602 | 0.492040 | 0.508684 | 0.511643 | 0.692941 | 0.249897 | -0.068/-0.089/-0.026/-0.176/0.145 |
| HYPE | 1 | depth_only | June | 104377 | 0.498731 | 0.503703 | 0.503399 | 0.693192 | 0.250022 | 0.073/-0.023/0.078/0.018/-0.170 |
| HYPE | 1 | depth_only | July | 45595 | 0.492071 | 0.505209 | 0.501974 | 0.693146 | 0.250000 | 0.115/-0.092/-0.143/-0.001/-0.094 |
| HYPE | 1 | combined | June | 104377 | 0.498731 | 0.511214 | 0.512191 | 0.692961 | 0.249907 | 0.149/-0.087/-0.179/0.021/0.074 |
| HYPE | 1 | combined | July | 45595 | 0.492071 | 0.509025 | 0.510598 | 0.692982 | 0.249917 | -0.003/-0.166/-0.075/-0.082/0.112 |
| HYPE | 1 | flow_matched (matched combined complete-case) | June | 104377 | 0.498731 | 0.510697 | 0.513507 | 0.692893 | 0.249873 | 0.035/-0.036/-0.127/-0.035/0.141 |
| HYPE | 1 | flow_matched (matched combined complete-case) | July | 45595 | 0.492071 | 0.508521 | 0.511412 | 0.692945 | 0.249899 | -0.008/-0.133/-0.018/-0.177/0.122 |
| HYPE | 3 | flow_only | June | 105021 | 0.497310 | 0.506080 | 0.511374 | 0.693065 | 0.249959 | 0.227/-0.084/-0.195/-0.207/0.196 |
| HYPE | 3 | flow_only | July | 45600 | 0.491842 | 0.501272 | 0.507372 | 0.693330 | 0.250091 | -0.046/-0.066/-0.244/-0.275/-0.008 |
| HYPE | 3 | depth_only | June | 104375 | 0.497255 | 0.502994 | 0.505788 | 0.693198 | 0.250025 | 0.154/0.059/-0.044/0.103/-0.327 |
| HYPE | 3 | depth_only | July | 45593 | 0.491852 | 0.493497 | 0.498879 | 0.693461 | 0.250157 | 0.075/-0.016/-0.163/-0.057/-0.476 |
| HYPE | 3 | combined | June | 104375 | 0.497255 | 0.507162 | 0.511591 | 0.693060 | 0.249956 | 0.257/-0.131/-0.043/0.019/-0.157 |
| HYPE | 3 | combined | July | 45593 | 0.491852 | 0.499945 | 0.505348 | 0.693426 | 0.250139 | 0.080/-0.052/-0.410/-0.075/-0.179 |
| HYPE | 3 | flow_matched (matched combined complete-case) | June | 104375 | 0.497255 | 0.506778 | 0.511988 | 0.693032 | 0.249942 | 0.177/-0.116/-0.112/-0.239/0.235 |
| HYPE | 3 | flow_matched (matched combined complete-case) | July | 45593 | 0.491852 | 0.501064 | 0.507513 | 0.693308 | 0.250080 | 0.016/-0.094/-0.229/-0.337/0.008 |
| HYPE | 10 | flow_only | June | 105014 | 0.497838 | 0.499733 | 0.510549 | 0.693312 | 0.250082 | -0.375/-0.006/0.207/-0.483/0.430 |
| HYPE | 10 | flow_only | July | 45593 | 0.489242 | 0.490536 | 0.500498 | 0.693918 | 0.250385 | 0.344/-0.386/-0.318/-0.882/-0.881 |
| HYPE | 10 | depth_only | June | 104368 | 0.497882 | 0.498496 | 0.506101 | 0.693431 | 0.250142 | 0.700/-0.183/-0.454/-0.757/0.497 |
| HYPE | 10 | depth_only | July | 45586 | 0.489207 | 0.485697 | 0.488345 | 0.694263 | 0.250557 | 1.073/-0.138/-1.026/-1.104/-0.924 |
| HYPE | 10 | combined | June | 104368 | 0.497882 | 0.499099 | 0.511142 | 0.693277 | 0.250065 | 0.471/-0.476/-0.702/-0.250/0.760 |
| HYPE | 10 | combined | July | 45586 | 0.489207 | 0.488220 | 0.489366 | 0.694284 | 0.250568 | 0.887/0.447/-0.584/-1.509/-1.360 |
| HYPE | 10 | flow_matched (matched combined complete-case) | June | 104368 | 0.497882 | 0.500230 | 0.510993 | 0.693252 | 0.250052 | -0.352/0.197/0.004/-0.445/0.399 |
| HYPE | 10 | flow_matched (matched combined complete-case) | July | 45586 | 0.489207 | 0.490721 | 0.500053 | 0.693861 | 0.250357 | 0.557/-0.341/-0.570/-0.821/-0.944 |

## May-frozen coefficients

The intercept and coefficients below are the immutable states used for both later months.

| Asset | Horizon | Model | May N | Iterations | Intercept | Coefficients |
|---|---:|---|---:|---:|---:|---|
| BTC | 1 | flow_only | 112202 | 4 | -0.00736525 | normalized_notional_delta=0.17839, log_trade_speed_relative_median=-0.0368561, log_notional_speed_relative_median=0.0318118, mean_trade_size_imbalance=-0.0336039, poc_migration_8_normalized=-0.0240064 |
| BTC | 1 | depth_only | 107491 | 3 | -0.0107735 | depth_imbalance_0_2pct=-0.0058637, depth_imbalance_1pct=0.00271507, depth_imbalance_5pct=0.00365855, log_depth_notional_0_2pct_relative_median=-0.00271233, depth_imbalance_0_2pct_change=0.00657865, depth_staleness_seconds=-0.0090564 |
| BTC | 1 | combined | 107491 | 4 | -0.0108511 | normalized_notional_delta=0.178209, log_trade_speed_relative_median=-0.0307596, log_notional_speed_relative_median=0.0264828, mean_trade_size_imbalance=-0.0345333, poc_migration_8_normalized=-0.0183219, depth_imbalance_0_2pct=0.00394771, depth_imbalance_1pct=-0.00191139, depth_imbalance_5pct=0.00261782, log_depth_notional_0_2pct_relative_median=-0.00271952, depth_imbalance_0_2pct_change=0.015067, depth_staleness_seconds=-0.00929419 |
| BTC | 1 | flow_matched (matched combined complete-case) | 107491 | 4 | -0.0108494 | normalized_notional_delta=0.177383, log_trade_speed_relative_median=-0.0286184, log_notional_speed_relative_median=0.0242758, mean_trade_size_imbalance=-0.0345212, poc_migration_8_normalized=-0.0207864 |
| BTC | 3 | flow_only | 112200 | 3 | 0.00418144 | normalized_notional_delta=0.106349, log_trade_speed_relative_median=-0.0274984, log_notional_speed_relative_median=0.0290783, mean_trade_size_imbalance=-0.0203972, poc_migration_8_normalized=-0.004659 |
| BTC | 3 | depth_only | 107489 | 3 | 0.000390569 | depth_imbalance_0_2pct=0.000464242, depth_imbalance_1pct=0.0159349, depth_imbalance_5pct=0.000699085, log_depth_notional_0_2pct_relative_median=-0.00521144, depth_imbalance_0_2pct_change=-0.000498987, depth_staleness_seconds=0.0022907 |
| BTC | 3 | combined | 107489 | 4 | 0.000392449 | normalized_notional_delta=0.104548, log_trade_speed_relative_median=-0.0364195, log_notional_speed_relative_median=0.0396422, mean_trade_size_imbalance=-0.0184857, poc_migration_8_normalized=0.00186446, depth_imbalance_0_2pct=0.00934769, depth_imbalance_1pct=0.0133524, depth_imbalance_5pct=-0.000701531, log_depth_notional_0_2pct_relative_median=-0.00660539, depth_imbalance_0_2pct_change=0.00508057, depth_staleness_seconds=0.00212742 |
| BTC | 3 | flow_matched (matched combined complete-case) | 107489 | 4 | 0.000393533 | normalized_notional_delta=0.104995, log_trade_speed_relative_median=-0.0323999, log_notional_speed_relative_median=0.0354276, mean_trade_size_imbalance=-0.0197355, poc_migration_8_normalized=-0.00261898 |
| BTC | 10 | flow_only | 112193 | 3 | -0.00925641 | normalized_notional_delta=0.0522565, log_trade_speed_relative_median=-0.00885883, log_notional_speed_relative_median=0.0129592, mean_trade_size_imbalance=-0.0119147, poc_migration_8_normalized=-0.000458823 |
| BTC | 10 | depth_only | 107482 | 3 | -0.0109937 | depth_imbalance_0_2pct=0.0256375, depth_imbalance_1pct=0.0163581, depth_imbalance_5pct=0.00432936, log_depth_notional_0_2pct_relative_median=-0.0162709, depth_imbalance_0_2pct_change=-0.00521699, depth_staleness_seconds=0.00740745 |
| BTC | 10 | combined | 107482 | 4 | -0.0110022 | normalized_notional_delta=0.0490622, log_trade_speed_relative_median=-0.0245293, log_notional_speed_relative_median=0.029664, mean_trade_size_imbalance=-0.00819066, poc_migration_8_normalized=0.00710025, depth_imbalance_0_2pct=0.0313522, depth_imbalance_1pct=0.0151455, depth_imbalance_5pct=0.00332259, log_depth_notional_0_2pct_relative_median=-0.0176126, depth_imbalance_0_2pct_change=-0.0023075, depth_staleness_seconds=0.00730787 |
| BTC | 10 | flow_matched (matched combined complete-case) | 107482 | 3 | -0.0109837 | normalized_notional_delta=0.0504306, log_trade_speed_relative_median=-0.0151589, log_notional_speed_relative_median=0.0191936, mean_trade_size_imbalance=-0.0112243, poc_migration_8_normalized=-0.00235254 |
| HYPE | 1 | flow_only | 77398 | 3 | -0.0047095 | normalized_notional_delta=0.0637834, log_trade_speed_relative_median=-0.0126308, log_notional_speed_relative_median=-0.0018307, mean_trade_size_imbalance=-0.0309658, poc_migration_8_normalized=0.0160875 |
| HYPE | 1 | depth_only | 73936 | 3 | -0.00530082 | depth_imbalance_0_2pct=-0.0253154, depth_imbalance_1pct=-0.0137506, depth_imbalance_5pct=0.0114236, log_depth_notional_0_2pct_relative_median=0.0137721, depth_imbalance_0_2pct_change=0.0117625, depth_staleness_seconds=0.00418196 |
| HYPE | 1 | combined | 73936 | 3 | -0.00530825 | normalized_notional_delta=0.0572075, log_trade_speed_relative_median=-0.00592358, log_notional_speed_relative_median=-0.0096033, mean_trade_size_imbalance=-0.0266855, poc_migration_8_normalized=0.0143336, depth_imbalance_0_2pct=-0.0193196, depth_imbalance_1pct=-0.00610233, depth_imbalance_5pct=0.00848259, log_depth_notional_0_2pct_relative_median=0.0145768, depth_imbalance_0_2pct_change=0.0103797, depth_staleness_seconds=0.00449591 |
| HYPE | 1 | flow_matched (matched combined complete-case) | 73936 | 3 | -0.00530879 | normalized_notional_delta=0.056375, log_trade_speed_relative_median=-0.0153382, log_notional_speed_relative_median=0.000332514, mean_trade_size_imbalance=-0.0244189, poc_migration_8_normalized=0.0190012 |
| HYPE | 3 | flow_only | 77396 | 3 | 0.0177327 | normalized_notional_delta=0.0430533, log_trade_speed_relative_median=-0.0248814, log_notional_speed_relative_median=0.0068325, mean_trade_size_imbalance=-0.020473, poc_migration_8_normalized=0.0246101 |
| HYPE | 3 | depth_only | 73934 | 3 | 0.0166165 | depth_imbalance_0_2pct=-0.0220273, depth_imbalance_1pct=-0.0190462, depth_imbalance_5pct=0.0149861, log_depth_notional_0_2pct_relative_median=0.0133387, depth_imbalance_0_2pct_change=0.00742587, depth_staleness_seconds=-0.00638839 |
| HYPE | 3 | combined | 73934 | 3 | 0.0166183 | normalized_notional_delta=0.0390687, log_trade_speed_relative_median=-0.0102548, log_notional_speed_relative_median=-0.0081014, mean_trade_size_imbalance=-0.0168187, poc_migration_8_normalized=0.0209001, depth_imbalance_0_2pct=-0.0157212, depth_imbalance_1pct=-0.0110244, depth_imbalance_5pct=0.0117181, log_depth_notional_0_2pct_relative_median=0.0138945, depth_imbalance_0_2pct_change=0.00550845, depth_staleness_seconds=-0.0060877 |
| HYPE | 3 | flow_matched (matched combined complete-case) | 73934 | 3 | 0.0166147 | normalized_notional_delta=0.0388206, log_trade_speed_relative_median=-0.0184954, log_notional_speed_relative_median=0.000893015, mean_trade_size_imbalance=-0.0150969, poc_migration_8_normalized=0.0261957 |
| HYPE | 10 | flow_only | 77389 | 3 | 0.0442328 | normalized_notional_delta=0.0139114, log_trade_speed_relative_median=0.00704782, log_notional_speed_relative_median=0.00140311, mean_trade_size_imbalance=-0.0232997, poc_migration_8_normalized=0.021436 |
| HYPE | 10 | depth_only | 73927 | 3 | 0.0409006 | depth_imbalance_0_2pct=0.0227601, depth_imbalance_1pct=-0.0295085, depth_imbalance_5pct=0.00341925, log_depth_notional_0_2pct_relative_median=0.0220984, depth_imbalance_0_2pct_change=-0.0162841, depth_staleness_seconds=-0.0134335 |
| HYPE | 10 | combined | 73927 | 3 | 0.0409067 | normalized_notional_delta=0.00604306, log_trade_speed_relative_median=0.0166788, log_notional_speed_relative_median=-0.00955946, mean_trade_size_imbalance=-0.0142663, poc_migration_8_normalized=0.0224533, depth_imbalance_0_2pct=0.0247569, depth_imbalance_1pct=-0.0217413, depth_imbalance_5pct=0.0013879, log_depth_notional_0_2pct_relative_median=0.0232632, depth_imbalance_0_2pct_change=-0.0172907, depth_staleness_seconds=-0.0133134 |
| HYPE | 10 | flow_matched (matched combined complete-case) | 73927 | 3 | 0.0408916 | normalized_notional_delta=0.0087965, log_trade_speed_relative_median=0.00676742, log_notional_speed_relative_median=0.00216296, mean_trade_size_imbalance=-0.0183554, poc_migration_8_normalized=0.0243188 |
