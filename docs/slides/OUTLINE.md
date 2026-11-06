# Talk outline (10 minutes, 12 slides)

One line per slide: what is on it | the single point to make. Pointers only.

1. Title, author, Northeastern | (none)
2. Problem box from CLAUDE.md + toy graph (notes 2) | connection = reason for review; corroboration should beat one link
3. MRF and message equation (notes 1), homophily psi with h = h_max w | the model in one picture
4. fig:vast_a1 (phase diagram) | dense graph: stable coupling below h = 0.0053 or everything saturates
5. tab:vast_failure (A2, A3 rows) | below the bound beliefs track degree (0.917); exact marginals do too, so it is the model
6. fig:vast_a4 (toy transition) | corroboration survives to about 5 background edges per node, not 580
7. tab:vast_e1_test (lbp_norm, max_direct_edge, raw rows) + tab:configs ratio column | normalisation lifts AP 0.003 to 0.363; ratio 0.079, linear regime
8. tab:vast_perdraw | comparable to max_direct_edge: within one sd, ahead 5 of 7
9. fig:vast_e6 | under noise the max is immune; propagation pays for every link
10. fig:icij_scan + tab:icij_superadd | sparse graph allows a nonlinear coupling (0.844), but it saturates: sub-additive 0.79 to 0.91
11. tab:icij_perdraw + tab:icij_reach | proximity-trivial: two_hop_count above LBP 7 of 7; only 40 to 49 of 146 reachable
12. Summary: two regimes, two failure modes, pre-registration (7d395db, 84d3c05), privacy rule | what was and was not shown
