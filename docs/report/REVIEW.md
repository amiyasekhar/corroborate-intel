# Reviewer pass on main.tex (2026-11-06)

A sceptical read with the results in hand. Line numbers refer to main.tex at commit bdc5749, before the fixes. Every fix below is applied in the following commit.

Checked and found clean: all 13 bib entries are cited and every citation is in the bib. No table or figure mixes the testbeds except the configuration table. The only ICIJ name in the text, Platifino Limited, is a listed seed; check_claims.py ran its name check against the raw CSVs. Every other number in the paper matches its table or results JSON at printed precision.

| Line | Quoted text | Issue | Fix |
|---|---|---|---|
| 137 | "outranks the singly-linked one in every repetition while the stability ratio stays below about 1.5 (to $m = 5$, ratio 1.42)" | **Wrong number.** results/vast2020/A4: at m = 5 the fraction is 0.9, not 1. | "every repetition to m = 2 (coupling ratio 0.78) and in 0.9 of them at m = 5 (ratio 1.42)" |
| 142 | "Corroboration (b above c ...) disappears once the stability ratio ... passes 1" | Contradicts the data: corroboration holds at ratio 1.42. b and c are undefined. The caption does not say the toy is not VAST data. | Defines b and c and says the toy is hand-built. Says corroboration disappears between ratio 1.42 and 2.43. |
| 118 | "There is no stable coupling at which two strong seed links lift a node away..." | Universal claim; the evidence is a finite scan and the E3 sweep, not cited here. | "In the scanned range no stable coupling...", plus the E3 result (no cell reaches AP 0.02, Table vast_more). |
| 118, 127 | "$2h\langle w\text{-}deg\rangle = 1$ ... falls at $h = 0.0053$"; "$2h\langle d\rangle$" | The bound is on $h_{max}$ ($h = h_{max} w$). "Stability ratio" and "coupling ratio" are used for the same quantity. | Uses $h_{max}$ throughout and defines "coupling ratio" once, in the phase-diagram paragraph. |
| 127 | "Lowering $h$ further shrinks the signal into the convergence tolerance." | No experiment shown for this. | Replaced with the E3 result: at the weakest coupling the best AP is 0.019 (Table vast_more). |
| 129 | "The failure is in the model specification." | Overgeneral: shown only on five 12 to 16 node subgraphs. | "On these subgraphs, then, the dependence on degree comes from the model specification, not from loopy inference." Same qualifier in the Conclusion (236). |
| 146 | "pairs of seeds with three or more records are 30.9 times more frequent than seed-to-other pairs ... Repeated contact is a real signal" | Misstates the statistic (a ratio of fractions) and hides that it rests on 30 seed-seed pairs (Table vast_failure, B0). | States the ratio of fractions and the 30 pairs; "real signal" becomes "a signal". |
| 148 | "The raw model has AP 0.003, ... and to the base rate." | The base rate value is not given anywhere in the paper. | Base rate 0.003 added here and in the Table vast_e1_test caption. |
| 148 | "For lbp_norm, P@25 is 0.480" | Selective: max_direct_edge has a higher P@25 (0.497). | Adds "against 0.497 for max_direct_edge". |
| 148 | "because at its stable coupling belief is again a sum of many small messages" | Causal claim with no support cited. | Cites the B2 saturation pin ($h_{max}$ 0.005) and mean evidence degree 26.5 (Table vast_failure). |
| 175 | "on its best test draw" | Cherry-picked draw without saying so. | Adds "the most favourable case". |
| 184 | "lbp_norm and max_direct_edge track each other: 0.108 against 0.174 at the smallest budget" | Contradicted by its own numbers: at 5 seeds lbp_norm is clearly lower. E2 draws not stated. | Close from 9 seeds up; lower at 5 seeds; test draws 3 to 7 stated. |
| 184 | "Message residuals decrease monotonically at every damping value" | True for draw 0 only. 43 VAST and 20 ICIJ E1 runs have some residual increase. No table cited. | Qualified to draw 0 and cites Table vast_more. Adds that every E1 run on both testbeds converged within 200 sweeps, not always monotonically. |
| 184 | "so double counting appears where the coupling is strong" | A correlation of 0.75 with cycles is consistent with double counting; it does not show it. | "consistent with double counting around loops at strong coupling" |
| 192 | "The hypothesis ... is refuted: added edges raise the degrees that lbp_norm divides by" | Tone ("refuted"). The hypothesis appears without context, and the mechanism is untested. | "The hypothesis stated before the run ... is not supported." Explains why max and shortest path are immune; the degree mechanism is "the likely reason". |
| 198 | "0.0370 of them at 0.3"; "this is the stable nonlinear regime that testbed 1 could not reach" | Mixed units (percent, then fraction). The nonlinearity claim is not cited at this point. | "3.7%". Cites Figure vast_a1 for testbed 1 and Table icij_superadd for the nonlinearity. |
| 207 | "The nonlinearity saturates; it does not corroborate." | Too strong for 1 to 34 nodes per row. | "on these nodes the nonlinearity compresses the evidence instead of multiplying it" |
| 211 | superadd caption | Columns "ratio", "2 / 1 nbr" and "2 mod. vs 1 strong" are undefined. | Each column defined in the caption. |
| 223 | "The task is proximity-trivial" | Term used without a definition in the body. | Defined at this point and in the Abstract. |
| 223 | "The raw model equals its uniform-weight ablation (0.060)" | 0.057 is not equal to 0.060. | "is no better than" |
| 223 | "on a graph of median degree 1, dividing by sqrt(d_i d_j) penalises the nodes with several seed neighbours" | Causal claim with no experiment. | "A likely reason, not tested separately:" |
| 223 | "Keeping address edges lowers every method" | Only two methods were run with address edges. | "lowers both methods run with them", with both numbers. |
| 171 | "LBP is above the single-link baselines and degree but below the seed count." | sum_direct_edges, a single-link baseline, is above LBP. | Names the three baselines LBP beats and the two that beat it. |
| 231 | "AP falls ... for every method, because the base rate falls with it" | E2 ran two methods. "because" is untested. | "for both methods run, as the base rate falls with it" |
| 238 | "the normalisation that helped on the dense graph lowers AP here" | 0.051 against 0.057 is within one sd; the size of the effect is hidden. | "slightly lowers mean AP here, to 0.051, with P@25 of 0.000", citing Table icij_e1_test. |
| 236 | "any coupling below the stability bound ... any coupling above it" | Universal; the evidence is the scan. | "every coupling scanned" |
| (new) | none | The question "under what circumstances does it succeed, when does it fail" was not answered explicitly per testbed. | New paragraph "When it succeeds and when it fails" at the end of each testbed subsection, every claim cited. |
| 45 | Abstract: "below its stability bound beliefs track degree, above it they saturate" | Causal claim cited only to the E1 table. | Adds Figure vast_a1 and Table vast_failure. |
| 45 | "the nonlinearity of the stable coupling saturates rather than corroborates" | Overclaim given the few testable nodes. | "On the few nodes where it can be tested, the stable coupling there is sub-additive". |
| 57 | "it ties a one-line baseline" | "Tie" is informal and stronger than the agreed wording. | "is comparable to" |
| 77 | "the sum of those weights, which is the first-order term of linearised BP" | It is proportional to that term (scaled by the coupling). | "proportional to the first-order term" |
| 79 | "$\sum -\log b$ over its intermediate nodes" | $b$ is undefined at this point. | "where $b$ is a node's LBP belief" |
| 88 | GNN "too few to train one"; Bayesian network "requires a directed acyclic graph" | Asserted without a test. The DAG argument conflates the model graph with the data graph. | "leave few labels ... I did not try one". BN needs directions on symmetric relations and no directed cycles. |
| 99 | "whose topics include exactly sanction"; "which join thousands of unrelated companies" | Ambiguous wording. The "thousands" claim has no support. | Topic `sanction` itself, `sanction.linked` excluded. "the 832,721 registered_address edges, which link nodes only through a shared registration address". |
| 107, 123, 133 | captions of configs, A1, vast_failure | Use w-deg, "saturated fraction" and the codes A1 to B2 without definitions. | Each term defined in its caption. |
