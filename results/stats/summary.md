# Ringkasan 5d (angka utama, tanpa interpretasi berlebihan)

- H1: rasio MAE_B(B2)/MAE_B(B0) = 1.1014 [0.8874, 1.3538] -> tidak didukung
- H2: h<=2: dMAE=1.43 [0.5086,2.4229] n_ctry=40; h>=5: dMAE=-0.9159 [-1.871,0.1002] n_ctry=92
- H2 (rasio): ratio_h>=5 - ratio_h<=2 = -0.8044 [-1.4515,-0.3566] (ratio<=2=1.621, ratio>=5=0.816) -> didukung
- H3: pooled subset 2-3obs, dMAE(B2-B1d)=-1.1871 [-2.733,0.1943] n_ctry=45 p=0.12879 descriptive=False
- H4[SVR_default]: tidak didukung (max_p_holm=0.2202, dMAE_vs_B0=-0.9672)
- H4[SVR_random]: tidak didukung (max_p_holm=0.1592, dMAE_vs_B0=-1.0395)
- H4[SVR_tpe]: tidak didukung (max_p_holm=0.2202, dMAE_vs_B0=-0.9889)
- H4[SVR_pso]: tidak didukung (max_p_holm=0.2202, dMAE_vs_B0=-0.9853)
- H4[GBDT]: didukung (max_p_holm=0.0154, dMAE_vs_B0=-1.139)
- H5[SVR_pso - SVR_random]: dMAE_B=0.0542 [0.0135,0.0974] equivalent=True
- H5[SVR_pso - SVR_tpe]: dMAE_B=0.0036 [-0.039,0.0474] equivalent=True
- H6[Region]: LRT=-648.8797006930399 df=6 p=1.0 slope=-0.35268916893461066 [-2.083911872141453,1.3785335342722318]
- H6[IncomeGroup]: LRT=18.053182681547696 df=3 p=0.00042887921737866375 slope=-0.10965013526863802 [-0.25948744738679863,0.040187176849522596]
