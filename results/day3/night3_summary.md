## opt_bench runs (n3_*): opt vs B0, paired, same process

| run | TTFT change per workload (128/128 .. 512/512) | decode change | tokens equal |
|---|---|---|---|
| n3_bfused_L14_top4_spin | +2% +1% +16% +3% +4% +1% | -2% +2% -3% +0% +2% +0% | 2/6 |
| n3_ftsplit_3L_4s8_ka_c256 | +7% +6% +8% +6% +9% +5% | -1% +2% -3% -0% +1% +1% | 1/6 |
| n3_ftsplit_L14_2s4_ka_c256 | +3% -2% +9% +4% +4% +0% | -2% +2% -3% -1% +1% +0% | 0/6 |
| n3_ftsplit_L14_6s8_ka_c256 | +7% +3% +5% +7% +6% +2% | -3% +1% -3% -1% +1% +0% | 2/6 |
| n3_ftsplit_L14_6s8_ka_c512 | +3% +3% +9% +5% +7% +4% | -2% +2% -2% -1% +0% +0% | 1/6 |
| n3_ftsplit_L14_6s8_ka_int8_c256 | +2% +2% +6% +5% +5% +1% | -1% +2% -3% -0% +2% +0% | 1/6 |
| n3_ftsplit_L14_6s8_ka_int8_c512 | +4% +3% +3% +4% +6% +1% | -1% +7% +2% +0% +0% +0% | 3/6 |
| n3_null_c256_a | -0% -3% +1% +0% -0% -2% | -1% +2% -2% -4% +5% -1% | 6/6 |
| n3_null_c256_b | +1% -2% -3% -0% +2% -2% | -1% +3% -3% +0% +2% +0% | 6/6 |
| n3_null_c256_spin | +1% -2% -1% +0% +1% -1% | -1% +3% -5% +1% +2% +0% | 6/6 |
| n3_null_c512 | +1% -0% -0% +0% +2% -2% | -1% +3% -1% +1% +0% +1% | 6/6 |

## D inside FreeToken (d_ft): decode tok/s

| run | workload | FreeToken | plain-eager (equal, diff@) | spec (equal, diff@, accepted/verifies) | spec vs FreeToken | spec vs plain-eager |
|---|---|---|---|---|---|---|
| n3_d_ft_bench_tau0 | in128_out128 | 49.0 | 42.4 (True, None) | 51.5 (False, 72, 58/70) | 1.05x | 1.21x |
| n3_d_ft_bench_tau0 | in128_out256 | 47.3 | 40.5 (True, None) | 50.4 (False, 72, 118/138) | 1.07x | 1.24x |
| n3_d_ft_bench_tau0 | in128_out512 | 44.2 | 38.5 (True, None) | 49.4 (False, 72, 243/269) | 1.12x | 1.28x |
| n3_d_ft_bench_tau0 | in512_out128 | 44.2 | 38.3 (True, None) | 48.7 (False, 2, 62/66) | 1.10x | 1.27x |
| n3_d_ft_bench_tau0 | in512_out256 | 43.2 | 37.8 (True, None) | 49.3 (False, 2, 126/130) | 1.14x | 1.30x |
| n3_d_ft_bench_tau0 | in512_out512 | 42.0 | 37.1 (True, None) | 48.4 (False, 2, 253/258) | 1.15x | 1.31x |
| n3_d_ft_tau0 | short_explain | 50.1 | 42.2 (True, None) | 43.9 (False, 120, 90/166) | 0.88x | 1.04x |
| n3_d_ft_tau0 | short_code | 47.8 | 41.4 (True, None) | 49.3 (False, 17, 110/145) | 1.03x | 1.19x |
| n3_d_ft_tau0 | doc_summarize | 41.8 | 37.4 (True, None) | 38.9 (False, 66, 91/164) | 0.93x | 1.04x |
| n3_d_ft_tau0 | doc_questions | 42.7 | 37.3 (True, None) | 39.6 (False, 207, 95/160) | 0.93x | 1.06x |
| n3_d_ft_tau08 | short_explain | 49.7 | 42.5 (True, None) | 43.4 (False, 173, 72/96) | 0.87x | 1.02x |
| n3_d_ft_tau08 | short_code | 47.5 | 41.4 (True, None) | 47.8 (False, 17, 98/119) | 1.01x | 1.16x |
| n3_d_ft_tau08 | doc_summarize | 41.7 | 37.5 (True, None) | 38.7 (False, 43, 73/99) | 0.93x | 1.03x |
| n3_d_ft_tau08 | doc_questions | 42.6 | 37.1 (True, None) | 40.0 (True, None, 84/106) | 0.94x | 1.08x |

## D with an mlx_lm target (d_e2e): decode tok/s

| run | prompt | base | k | spec | speedup | tokens/verify | equal (diff@) | draft ms/call |
|---|---|---|---|---|---|---|---|---|
| n3_d_e2e_ane | short_explain | 49.1 | 1 | 48.7 | 0.99x | 1.53 | False (79) | 2.84 |
| n3_d_e2e_ane | short_explain | 49.1 | 2 | 42.5 | 0.87x | 1.72 | False (79) | 2.73 |
| n3_d_e2e_ane | short_code | 48.1 | 1 | 56.1 | 1.17x | 1.76 | False (113) | 2.96 |
| n3_d_e2e_ane | short_code | 48.1 | 2 | 46.0 | 0.96x | 2.24 | False (113) | 4.67 |
| n3_d_e2e_ane | doc_summarize | 44.3 | 1 | 42.5 | 0.96x | 1.52 | False (22) | 3.14 |
| n3_d_e2e_ane | doc_summarize | 44.3 | 2 | 37.0 | 0.83x | 1.81 | False (22) | 3.19 |
| n3_d_e2e_ane | doc_questions | 45.4 | 1 | 42.3 | 0.93x | 1.55 | False (77) | 3.29 |
| n3_d_e2e_ane | doc_questions | 45.4 | 2 | 37.9 | 0.84x | 1.83 | False (77) | 3.41 |
| n3_d_e2e_ane_tau08 | short_explain | 49.1 | 1 | 48.4 | 0.98x | 2.74 | False (63) | 2.82 |
| n3_d_e2e_ane_tau08 | short_explain | 49.1 | 2 | 43.7 | 0.89x | 3.27 | False (79) | 3.15 |
| n3_d_e2e_ane_tau08 | short_code | 48.5 | 1 | 53.9 | 1.11x | 2.14 | False (113) | 2.86 |
| n3_d_e2e_ane_tau08 | short_code | 48.5 | 2 | 51.8 | 1.07x | 2.66 | False (154) | 4.15 |
| n3_d_e2e_ane_tau08 | doc_summarize | 45.9 | 1 | 41.2 | 0.90x | 2.41 | False (149) | 3.80 |
| n3_d_e2e_ane_tau08 | doc_summarize | 45.9 | 2 | 39.4 | 0.86x | 2.93 | False (60) | 4.14 |
| n3_d_e2e_ane_tau08 | doc_questions | 45.6 | 1 | 40.6 | 0.89x | 2.45 | False (11) | 4.10 |
| n3_d_e2e_ane_tau08 | doc_questions | 45.6 | 2 | 39.0 | 0.85x | 3.04 | False (11) | 4.02 |
| n3_d_e2e_gpu | short_explain | 49.3 | 1 | 44.7 | 0.91x | 1.53 | False (79) | 6.63 |
| n3_d_e2e_gpu | short_explain | 49.3 | 2 | 37.3 | 0.76x | 1.73 | False (79) | 5.63 |
| n3_d_e2e_gpu | short_code | 48.7 | 1 | 51.8 | 1.06x | 1.72 | False (113) | 5.72 |
| n3_d_e2e_gpu | short_code | 48.7 | 2 | 45.7 | 0.94x | 2.20 | False (113) | 5.93 |
| n3_d_e2e_gpu | doc_summarize | 46.2 | 1 | 40.2 | 0.87x | 1.54 | False (22) | 6.17 |
| n3_d_e2e_gpu | doc_summarize | 46.2 | 2 | 27.0 | 0.58x | 1.39 | False (22) | 5.88 |
| n3_d_e2e_gpu | doc_questions | 45.4 | 1 | 40.7 | 0.90x | 1.55 | False (77) | 6.02 |
| n3_d_e2e_gpu | doc_questions | 45.4 | 2 | 27.7 | 0.61x | 1.49 | False (77) | 5.94 |
