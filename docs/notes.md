# Project notes

Running EXPLAIN log. One section per implementation step: what was built, the equations, a worked example, what can go wrong.

## 1. Model and inference

Code: `src/corroborate/model.py`, `src/corroborate/lbp.py`, `src/corroborate/exact.py`. Tests: `tests/test_core.py`.

### What was built

- `PairwiseMRF`: a pairwise binary Markov Random Field stored in log space. `n` nodes, `edges` (E, 2) listing each undirected edge once, `log_phi` (n, 2) node potentials, `log_psi` (E, 2, 2) edge potentials.
- `build_mrf`: turns a prior probability per node, a weight per edge and the seed sets into the potentials.
- `run_lbp`: damped, log-space, vectorised sum-product loopy belief propagation. Returns beliefs, a converged flag, the iteration count and the residual per sweep.
- `brute_force_marginals`: exact marginals by enumerating all 2^n states, n <= 20.
- `variable_elimination_marginals`: exact marginals by variable elimination with a greedy min-degree order. Works on cyclic graphs. Also returns the induced width of the order.

### Why an undirected model

Each entity i gets a binary variable x_i. x_i = 1 means "connected to the known set", x_i = 0 means not. The data is a relationship graph: shared addresses, shared officers, co-occurrence in a communication. These relations have no natural direction, and the graph has many cycles. A Bayesian network needs a directed acyclic structure, so it would force us to invent directions and break cycles. An undirected model (MRF) takes the graph as it is: one factor per node, one factor per edge.

### The joint distribution

    P(x) = (1/Z) * prod_i phi_i(x_i) * prod_{(i,j) in E} psi_ij(x_i, x_j)

Z is the normalising constant (partition function), the sum of the product over all 2^n assignments.

Node potential, from a prior probability p_i:

    phi_i = [1 - p_i, p_i]

Positive seeds are clamped to p = 0.999, negative seeds to p = 0.001. Not 1 and 0, so every state keeps a finite log potential. These clamp values are our choice, not supplied data.

Edge potential, from a weight w_ij in [0, 1] and a ceiling h_max in [0, 0.5):

    h = h_max * w_ij
    psi_ij = [[0.5 + h, 0.5 - h],
              [0.5 - h, 0.5 + h]]

Agreeing states get 0.5 + h, disagreeing states get 0.5 - h. The odds multiplier an edge can pass is (0.5 + h) / (0.5 - h). With w = 0 the matrix is all 0.5, a constant factor that cancels in Z, so the edge carries no information. With h_max = 0.4 and w = 1 the multiplier is 0.9 / 0.1 = 9.

### Sum-product message update

Belief propagation computes marginals P(x_i) by passing messages along edges. The message from i to j is a function of x_j and summarises everything on i's side of the edge:

    m_{i->j}(x_j) = sum_{x_i} phi_i(x_i) * psi_ij(x_i, x_j) * prod_{k in N(i), k != j} m_{k->i}(x_i)

Derivation on a tree. Fix edge (i, j) and cut it. The marginal of x_j is the product of two terms: everything on j's side and everything on i's side summed over all variables on i's side. Summing out i's side one layer at a time gives: the leaf nodes send phi_leaf summed against psi; an interior node i multiplies its own phi_i by the messages from its other neighbours, multiplies by psi_ij, and sums over x_i. That is the equation above. The belief is the product of phi_i with all incoming messages:

    b_i(x_i) = (1/Z_i) * phi_i(x_i) * prod_{k in N(i)} m_{k->i}(x_i)

On a tree, after as many sweeps as the diameter, b_i equals the true marginal. On a graph with cycles the same update is run anyway; that is "loopy" BP.

### Why log space

A node with degree 200 multiplies 200 messages. Each message entry is below 1, so the product underflows double precision. We store log messages and replace products by sums and sums by logsumexp:

    log m_{i->j}(x_j) = logsumexp_{x_i} [ log phi_i(x_i) + log psi_ij(x_i, x_j) + sum_{k != j} log m_{k->i}(x_i) ]

Messages are normalised to sum to 1 after each update. This does not change the beliefs (a constant per message cancels in Z_i) and keeps numbers in range.

### The cavity trick

The product over k != j, done per directed edge, costs O(degree) per edge and O(sum of degree^2) per sweep. Instead compute the full incoming sum once per node,

    S_i(x_i) = sum_{k in N(i)} log m_{k->i}(x_i)

and for each directed edge i -> j subtract the one message that must be excluded:

    cav_{i->j}(x_i) = log phi_i(x_i) + S_i(x_i) - log m_{j->i}(x_i)

"Cavity" because we remove j's contribution and look at i with a hole where j was. In the code `S` is built with `np.add.at` over directed-edge targets, and `log_m[rev]` is the reverse message. The whole sweep is a few array operations over the 2E directed edges.

### Why damping

On cyclic graphs the synchronous update can oscillate or diverge. Damping mixes the candidate message with the previous one in probability space:

    m_new = (1 - d) * m_candidate + d * m_old

A fixed point of the damped update is a fixed point of the undamped one, so damping changes nothing about what the answer means, only whether the iteration reaches it. d = 0 is plain BP; d around 0.5 is the usual choice. Convergence is declared when the largest change of any message entry over one sweep is below `tol`. The residual history is returned so a non-converging run can be seen rather than hidden.

### Worked example: a 3-node chain

Nodes 0, 1, 2 with edges 0-1 and 1-2. Node 0 is a positive seed. Nodes 1 and 2 have prior 0.1. Both edges have w = 1 and h_max = 0.2, so h = 0.2 and

    psi = [[0.7, 0.3],
           [0.3, 0.7]]

    phi_0 = [0.001, 0.999]
    phi_1 = [0.9, 0.1]
    phi_2 = [0.9, 0.1]

Leaf messages first. Node 0 to node 1, for x_1 = 0 and x_1 = 1:

    m_{0->1}(0) = 0.001*0.7 + 0.999*0.3 = 0.3004
    m_{0->1}(1) = 0.001*0.3 + 0.999*0.7 = 0.6996

Node 2 to node 1:

    m_{2->1}(0) = 0.9*0.7 + 0.1*0.3 = 0.66
    m_{2->1}(1) = 0.9*0.3 + 0.1*0.7 = 0.34

Node 1 to node 2 uses the cavity: phi_1 times the message from 0 only.

    cav(0) = 0.9 * 0.3004 = 0.27036
    cav(1) = 0.1 * 0.6996 = 0.06996
    m_{1->2}(0) = 0.27036*0.7 + 0.06996*0.3 = 0.21024
    m_{1->2}(1) = 0.27036*0.3 + 0.06996*0.7 = 0.13008
    normalised: [0.6178, 0.3822]

Beliefs:

    b_1 proportional to phi_1 * m_{0->1} * m_{2->1}
        = [0.9*0.3004*0.66, 0.1*0.6996*0.34] = [0.17844, 0.02379]
        normalised: [0.8824, 0.1176]

    b_2 proportional to phi_2 * m_{1->2}
        = [0.9*0.6178, 0.1*0.3822] = [0.5560, 0.0382]
        normalised: [0.9357, 0.0643]

So node 1 moves from prior 0.100 to 0.118: the seed pushes it up, node 2's low prior pushes it back down. Node 2 moves from 0.100 to 0.064: the only thing it hears is node 1, which is mostly negative. `run_lbp` with no damping reproduces these numbers in 3 sweeps and `brute_force_marginals` agrees to all printed digits, as it must on a tree.

Two things this example shows. First, the effect of a seed two hops away is small when the edges are weak (h = 0.2). Second, a neighbour with a strong negative prior pulls belief down, not just up: the model is symmetric in the two states.

### Exact inference, for measuring error

Brute force sums the product over all 2^n states. It is the reference for n <= 20.

Variable elimination sums out one variable at a time. To eliminate v: collect every factor mentioning v, multiply them into one factor over the union of their scopes, sum over v. The result is a new factor over v's neighbours, which is exactly why cycles cost more: eliminating a node on a cycle connects its two neighbours, and the largest factor built has (induced width + 1) variables. The answer is still exact; only the cost changes. We pick the order greedily by minimum degree and report the induced width so the cost of exact inference can be stated for each subgraph we check.

### What a belief is and is not

A belief b_i(1) is the fixed point of the message updates at node i, normalised to sum to 1 with b_i(0).

On a tree it equals the marginal probability P(x_i = 1) under the model. On a cyclic graph it is an approximation of that marginal, with no bound on the error in general. It is not a calibrated probability: a belief of 0.9 does not mean 90% of such nodes are positive. It is also not a statement about the world: the model's marginal is only as good as the priors and the edge weights, which are our modelling choices. We use beliefs as ranking scores: a higher belief means the graph, under our weights, connects that entity more strongly to the known set, and it is therefore ranked higher for review.

### What could go wrong

- No convergence on cyclic graphs. The residual can oscillate forever. Mitigation: damping, a max iteration cap, and reporting the converged flag and residual history with every result.
- Over-confidence from double counting. On a cycle, evidence that i sent out comes back to i through the other side of the loop and is treated as independent. Beliefs drift toward 0 or 1. The exact-inference comparison on small subgraphs measures how bad this is.
- Strong couplings can make it worse, but not always, and not on the test graph. The 12-node cyclic test graph (seed 2, h_max = 0.2, damping 0.5) converges in 31 sweeps with max |LBP - exact| = 0.00045; the same graph at h_max = 0.45 still converges, in 39 sweeps, with error 0.00058. An earlier draft of this note claimed it would fail the 0.05 threshold. It does not. The effect is visible on a smaller, frustrated graph: 4 nodes, edges 0-1, 1-2, 0-2, 1-3, 2-3 (two triangles sharing edge 1-2), all weights 1, prior 0.5, node 0 a positive seed and node 3 a negative seed, damping 0.5. Measured with `run_lbp` against `brute_force_marginals`:

      h_max   converged   sweeps   max |LBP - exact|
      0.2     yes         28       0.00036
      0.3     yes         29       0.0021
      0.4     yes         26       0.0145
      0.45    yes         28       0.0559

  At h_max = 0.45 the error sits on the two seeds: LBP gives node 0 a belief of 0.928 where the exact marginal is 0.872 (node 3: 0.072 vs 0.128). The two seeds disagree, every path between them runs through the shared middle, and LBP counts each seed's evidence more than once as it goes around the two triangles, so it is more sure of each seed than the model actually is. Nodes 1 and 2 are exactly 0.5 in both, by symmetry. In none of the dozen small graphs tried (complete graph on 8 nodes, 4x4 grid, dense 12-node random graphs with and without damping) did raising h_max break convergence, and on some of them the error went down as h_max went up. So at n <= 16: strong coupling plus conflicting evidence on a loop raises the error measurably; strong coupling alone does not; oscillation was not observed. Whether that holds on the real graphs is a hypothesis for experiment E5, not a fact.
- Clamping to 0.999 rather than 1. A seed can in principle be argued down by enough negative neighbours. With these potentials that takes a very large amount of counter-evidence, but it is possible and it is a choice.
- Weights are not reliabilities. None of the datasets ships a confidence per edge; w is derived. If the derivation is wrong, the ranking is wrong, and no amount of exact inference fixes that. The derivation must be documented per testbed.
- Variable elimination blows up on dense subgraphs. Cost is exponential in the induced width; the function reports the width so a run that would not finish can be refused up front.

## 2. Baselines and toy results

Code: `src/corroborate/baselines.py`, `src/corroborate/paths.py`, `src/corroborate/metrics.py`, `experiments/e0_toy.py`. Tests: `tests/test_baselines_paths_metrics.py`.

### What was built

- `baselines.neighborhood_count(n, edges, seeds, hops=2)`: number of distinct seeds within `hops` hops. Unweighted BFS distances from every seed via scipy, then count seeds with distance <= hops. A seed reached by three routes counts once.
- `baselines.weighted_shortest_path(n, edges, weights, seeds)`: score = -(cheapest path cost to any seed) with edge cost -log(w). Dijkstra from all seeds at once (`min_only=True`). w = 0 edges are dropped; unreachable nodes get -inf.
- `baselines.degree(n, edges)`: unweighted degree. Ignores the seeds. Included so the methods can be checked against "just rank the busy nodes".
- `paths.evidence_path(n, edges, weights, beliefs, s, t, heuristic=None)`: cheapest path from a seed to a node under the objective

      cost = sum over path edges of -log(w_ij) + sum over intermediate nodes of -log(b_j)

  Uniform-cost search with a binary heap: pop the cheapest frontier node, expand it, push neighbours, stop when t is popped. Every cost is non-negative, so the first pop of t is optimal. An optional heuristic turns it into A*; with none it is plain UCS. No admissible informative heuristic for this objective is known to me, so none is supplied and the docstring says so.
- `metrics.precision_at_k`, `recall_at_k`, `average_precision`: computed directly from the ranked label list. Ties are broken by a seeded random permutation before a stable sort, so a baseline that gives many nodes the same score (2-hop count) does not get credit for the loader's input order.

Every baseline sees the same graph, weights and seeds as LBP. Seeds are removed from the candidate set before scoring, because a seed scored by its own clamp is a free hit.

### The toy graph

12 nodes, 18 edges, one seed a1. Hand-built, illustrative, not evidence.

- a1..a4: a cell, pairwise edges at 0.9 (a1-a2, a1-a3, a2-a3, a2-a4, a3-a4)
- b: edges to a3 and a4 at 0.5 each (corroborated twice, by two different cell members)
- c: one edge to a1 at 0.6 (a single uncorroborated tip)
- H: a hub, edges at 0.3 to a1, a2, n1, n2, n3
- n1..n5: a ring at 0.8 (n1-n2, n2-n3, n3-n4, n4-n5, n5-n1), an ordinary group that happens to deal with H

Truth: {a2, a3, a4, b}. The question the toy asks is whether b (two moderate links) outranks c (one slightly stronger link), and whether the ring stays low.

Exact marginals come from brute force; variable elimination agrees to 1e-15 with induced width 3.

### Three runs

Columns: exact marginal, weighted LBP, uniform-weight LBP (all w = 1), shortest path score, 2-hop seed count. AP and P@4 over the 11 non-seed candidates. Numbers are copied from `python experiments/e0_toy.py <prior> <h_max>`.

**Run A: prior 0.05, h_max 0.45.** LBP converged in 40 sweeps. max |LBP - exact| = 0.0012.

      node  truth  exact  LBP-w  LBP-u     SP  2hop
      a2    yes    0.004  0.003  0.000  -0.11     1
      a3    yes    0.003  0.002  0.000  -0.11     1
      a4    yes    0.001  0.000  0.000  -0.21     1
      H            0.008  0.008  0.000  -1.20     1
      n1..n3       0.001  0.001  0.000  -2.41     1
      n4, n5       0.002  0.002  0.000  -2.63     0
      b     yes    0.008  0.008  0.000  -0.80     1
      c            0.108  0.108  0.010  -0.51     1

      exact / LBP weighted  top-4: c, H, b, a2      AP 0.483 / 0.449
      LBP uniform           top-4: c, n4, n5, b     AP 0.317
      shortest path         top-4: a2, a3, a4, c    AP 0.950
      2-hop count           top-4: a2, a3, a4, H    AP 0.413
      degree                top-4: H, a2, a3, a4    AP 0.528

**Run B: prior 0.5, h_max 0.45.** LBP converged in 159 sweeps. max |LBP - exact| = 0.1378.

      node  truth  exact  LBP-w  LBP-u     SP  2hop
      a2    yes    0.988  0.998  1.000  -0.11     1
      a3    yes    0.988  0.999  1.000  -0.11     1
      a4    yes    0.981  0.991  1.000  -0.21     1
      H            0.748  0.861  1.000  -1.20     1
      n1..n3       0.650  0.784  1.000  -2.41     1
      n4, n5       0.636  0.756  0.994  -2.63     0
      b     yes    0.862  0.870  0.997  -0.80     1
      c            0.769  0.770  0.950  -0.51     1

      exact / LBP weighted  top-4: a2, a3, a4, b    AP 1.000 / 1.000
      LBP uniform           top-4: H, a2, a3, n2    AP 0.567
      shortest path         top-4: a2, a3, a4, c    AP 0.950
      2-hop count, degree   unchanged from run A (they do not see the prior)

**Run C: prior 0.5, h_max 0.2.** LBP converged in 60 sweeps. max |LBP - exact| = 0.0231.

      node  truth  exact  LBP-w  LBP-u     SP  2hop
      a2    yes    0.755  0.776  0.889  -0.11     1
      a3    yes    0.752  0.775  0.866  -0.11     1
      a4    yes    0.668  0.683  0.793  -0.21     1
      H            0.589  0.594  0.867  -1.20     1
      n1..n3       0.516  0.516  0.72   -2.41     1
      n4, n5       0.506  0.507  0.615  -2.63     0
      b     yes    0.581  0.588  0.727  -0.80     1
      c            0.620  0.620  0.700  -0.51     1

      exact / LBP weighted  top-4: a2, a3, a4, c    AP 0.917 / 0.917
      LBP uniform           top-4: a2, H, a3, a4    AP 0.771
      shortest path         top-4: a2, a3, a4, c    AP 0.950

Evidence path a1 -> b is a1 -> a3 -> b in all three runs (cost 7.08, 0.80, 1.05; 6 nodes expanded). The route is the same because the weights are; the cost differs because -log(b_a3) differs.

### What changed and why

**A low prior makes a single link outrank corroboration, and worse.** The expectation was that c (one 0.6 link) would outrank b (two 0.5 links) at prior 0.05. It does: c 0.108, b 0.008. What was not expected is that c also outranks the cell members a2, a3, a4 (0.004, 0.003, 0.001), which have 0.9 edges to the seed. The reason is that the homophily potential carries "not connected" as strongly as "connected". At prior 0.05 every unknown node is a confident negative, and a2's four strong edges go to the seed and to three other confident negatives (a3, a4, H). Three negative pulls at 0.9 beat one positive pull at 0.9. c has only the one edge, to the seed, so nothing pulls it down. Under a low prior, degree is a penalty, which is backwards for this problem. Shortest path, which does not see the prior at all, gets AP 0.950 here and is the best method in run A.

**A neutral prior fixes the ranking, at strong coupling.** Run B puts a2, a3, a4, b at the top for both exact and weighted LBP, AP 1.000. b (0.862) is above c (0.769): two moderate links beat one slightly stronger one, which is the behaviour the method is meant to have. Shortest path cannot do this: its score for b is the single cheapest route (-log 0.9 - log 0.5 = 0.80) and it never adds the second route, so c stays above b in every run and its AP is capped at 0.950.

**At weak coupling the neutral prior is not enough.** Run C, prior 0.5 and h_max 0.2, puts c (0.620) back above b (0.581) and AP drops to 0.917. With h = 0.1 per 0.5 edge, each of b's links passes an odds multiplier of only 0.6/0.4 = 1.5, through intermediate nodes that are themselves at 0.75 and 0.67; c's one 0.6 link at h = 0.12 goes straight to the clamped seed. Corroboration wins only when the couplings are strong enough for two hops of moderate evidence to beat one hop of slightly stronger evidence. This contradicts the simple story "neutral prior fixes ranking" and has to be stated: the ranking depends on h_max, and h_max is a modelling choice with no data behind it on this toy.

**Strong coupling increases the approximation error on the loops.** Run C to run B, same prior, h_max 0.2 to 0.45: max |LBP - exact| goes 0.0231 to 0.1378, and the sweeps to converge 60 to 159. The error is on the hub and the ring (H 0.861 vs 0.748, n1 0.784 vs 0.650), where the graph has cycles H-n1-n2, H-n2-n3 and the 5-ring, not on the cell. LBP is over-confident there, the double-counting effect. The ranking is unaffected in this case because the errors push nodes that are already below the positives. Run A shows the other side: h_max 0.45 but error only 0.0012, because with everything near 0 there is nothing to double count. Coupling strength raises the error only when beliefs are in the uncertain middle.

**Uniform weights are consistently worse.** LBP-u ranks H in the top 4 in runs B and C and the ring nodes n4, n5 in run A. With every edge at weight 1 the hub's five edges and the ring's 0.8 edges carry the same force as the cell's 0.9 edges, so the ordinary group is pulled up. This is the ablation that shows the weights matter, on a toy where the weights were written to make it so; it proves nothing about real data.

**The baselines.** 2-hop count gives 1 to nine of the eleven candidates and 0 to two, so its AP (0.413) is mostly the seeded tie-break. Degree ranks H first in every run. Neither is competitive here; both are kept because on the real graphs they are the honest floor.

### What could go wrong

- The toy was built to show corroboration winning, and in two of three runs it does not. On the real graphs the priors and h_max will have to be chosen before looking at the held-out labels and reported with the result, or the ranking can be tuned into existence.
- The evidence path objective adds -log(b_j) for intermediate nodes, so a path through a node the model is unsure about looks expensive even when the links are strong. That is intended (the path should go through corroborated nodes), but it means path cost is not comparable across runs with different priors, as the 7.08 vs 0.80 for the same route shows.
- Shortest path is prior-free and did well on the toy. If it matches LBP on the real data, that is a negative result for the method and must be reported as one.
- AP over 11 candidates with 4 positives moves in steps of about 0.05 per swapped pair. Differences smaller than that on the toy mean nothing.

## 3. VAST 2020 data

Code: `src/corroborate/testbeds/mc1zip.py` (archive reader and converter), `src/corroborate/testbeds/vast2020.py` (loader, neighbourhood, collapse, weight schemes, labels, split), `scripts/convert_vast2020.py`, `scripts/check_vast2020.py`. Tests: `tests/test_vast2020.py`. Results: `results/vast2020/checks.json`.

### What was built

- Archive reader. MC1.zip (1.59 GB) has no central directory, so `zipfile` and `unzip` reject it. `iter_entries` walks local file headers from the start and inflates each entry with `zlib` in 4 MB chunks. The first entry, CGCS-GraphData.csv, carries a zip64 extra field with the real sizes (6.35 GB uncompressed) and no data descriptor; the reader also handles entries that do have one. The 12 other entries are VAST 2019 files packaged upstream by mistake; they are listed in meta.json and skipped.
- Converter. Reads the CSV in 64 MB blocks, parses each block with the pandas C engine, and writes Source (int32), eType (int8), Target (int32), Time (int64), Weight (float32), SourceLocation and TargetLocation (int16, -1 for missing) as flat binary files under `data/interim/vast2020/`. Lat/lon are dropped. 40 seconds for the whole file, memory bounded by the block size.
- Loader. `load_edges` memory-maps the columns. `build_adjacency` makes an undirected CSR over distinct neighbour pairs with record multiplicities, cached on disk; variants by edge-type subset get their own cache. `extract_neighborhood` is breadth-first by hop with a cap. `subgraph_records` pulls every raw record with both endpoints in a node set. `collapse` turns records into one undirected edge per pair with count, count per channel, number of channels, first and last time, and weight sum.
- Weight schemes (our assumptions, no reliability field exists): `uniform` (1.0), `channel` (per-channel prior times `1 - exp(-count / 3)`, max over channels; priors phone 0.5, email 0.5, sell 0.7, buy 0.7, author-of 0.9, financial 0.8, travel-to 0.8), `channel_multi` (channel scheme, then a bonus closing 30% of the gap to 1 when two or more channels link the pair). Each returns its constants so they land in the result JSON.
- Labels and split. Positives are the union of the two reviewer-guide lists: 135 nodes (98 and 88, sharing 51). Seeds are drawn from person-type positives; everything else positive is held out; candidates are the non-seed nodes of the neighbourhood. Unlabelled nodes are scored as negatives for ranking metrics, which is stated in the label metadata.

### Cleaning the raw file

The file has 124,014,118 data lines. 145,944 have the wrong number of fields or a missing required value. A further 7,960 parse as numbers but are fragments of two records run together: an eType like 24429238, a Target above 2^31, or a Time of 2.7e15. Those were only caught after the first conversion produced node ids up to 2.1e9. The bounds used to reject them were read off the data: node ids are dense up to 659,127 and then 501 distinct source ids appear in 641 scattered rows; |Time| is continuous up to about 5e9 and the next values start at 1e10. Rows are kept only if eType is an integer in 0..6, both ids are integers in [0, 660000] and |Time| < 1e10. Every reason is counted in meta.json (field count or missing 145,944; eType 4,313; id 6,353; time 4,131; a row can fail more than one). Kept: 123,860,214 rows.

Records by type: phone 48,650,338; email 70,638,456; sell 389,139; buy 389,132; author-of 259,307; financial 2,041,842; travel-to 1,492,000. 200,944 distinct node ids have at least one record.

### Node types

The reviewer guide gives a numeric type per labelled node. Matching against the public JSON mirror and the template node file: 1 person, 2 product, 3 document, 4 financial category (the 29 spending categories in template_nodes.csv), 5 country (the travel destinations). Inferred for every node from edge semantics: phone and email endpoints, author-of sources and travel-to sources are persons; author-of targets are documents; travel-to targets are countries; for sell, buy and financial, which run in both directions, the endpoint that is not a person is the product or category. Result: 164,614 persons, 2,722 products, 33,571 documents, 29 categories, 8 countries, 4 nodes with conflicting votes. All 135 labelled nodes get the type the reviewer guide gives them. The first version of the rule assumed financial records always run person to category; it produced 100,005 conflicts and only 27 categories, and was wrong.

### Checks

Config: 5 person seeds per draw, 10 draws, rng seed 0, hops 1 to 3, two adjacency variants (all edge types; all but financial).

**1. Existence.** All 135 labelled node ids are in the graph with at least one record. Positives by type: 93 persons, 2 products, 5 documents, 29 categories, 6 countries.

**2. Edge types inside the planted groups** (records with both endpoints in the set), against the template mirror:

      type        mirror   seed1 match   q3 hidden match
      phone         314       280           363
      email         249       238           306
      sell            9         4             9
      buy             9         4             9
      author-of       1         4             1
      financial     691      1095           961
      travel-to      52      1503          1363

Calls, emails, purchases and the publication line up with the mirror to within what two different planted groups would give. Financial and travel are far higher in the big graph than in the mirror: the mirror counts 52 travel records, the big graph has 1,503 records between the Seed1 group's persons and its 6 countries. The mirror is a public team submission, not the official archive, and appears to have collapsed repeated records. The big graph is what we work with.

**3. Degree.** Distinct-neighbour degree, all edge types:

      person positives (n=93):   min 399,  q25 1453,  median 2440,  q75 3726,  max 16657
      random persons (n=5000):   min 1,    q25 2,     median 1083,  q75 2005,  max 34509
      financial categories (29): median 70904, max 100000
      countries (6):             median 27222, max 33000

92.5% of person positives sit above the random-person median and 61.3% above its 75th percentile. Positives are high-degree nodes. Degree is therefore a real baseline here, not a sanity check, and any method has to beat it to claim anything. Two cautions: the random sample includes the 47,959 persons with degree 2 or less, who are mostly people seen only as authors, so the comparison flatters the positives somewhat; and the category and country nodes have degree 27,000 to 100,000, so a hop through one of them reaches the whole population.

**4 and 5. Reach and neighbourhood size from 5 person seeds** (mean over 10 draws; recall over held-out positives, excluding the seeds):

      hops   nodes (all types)      recall persons   recall all positives
      1      13,893 (9,298-22,632)   0.33 (min 0.13)  0.49
      2     103,799                  1.00             0.98
      3     113,403                  1.00             1.00

Without financial edges the sizes are within 30 nodes of these and person recall is identical; recall over all positives drops to 0.76 at 2 hops because the 29 category nodes become unreachable.

Recall at 2 hops is 1.0 on every draw, so hops = 3 is not needed. The problem is the other way round: 2 hops from 5 persons already covers 103,800 of the 200,944 nodes, half the graph, and it is the phone and email density that does it, not the hub nodes. Person positives have median degree 2,440, so one hop from 5 seeds is already 9,000 to 23,000 nodes. The working graph will have to be capped; `extract_neighborhood` does that by keeping, at the hop where the cap is hit, the nodes with the most links into the nodes already included (then lowest degree, then random) and recording what was dropped. Whether the cap loses positives is something each experiment must report.

### What could go wrong

- The cap is a modelling choice that touches recall. A positive dropped at hop 2 can never be ranked. Every result JSON must carry the neighbourhood size, the cap, the number of positives dropped, and the hop where the cap applied.
- Category and country positives. 35 of the 135 labels are the 29 spending categories and 6 countries, which every person in the graph touches. Ranking them is meaningless, and a seed among them would expand to the whole graph. Seeds are persons only. Whether to score the 35 as held-out positives at all is open; the default keeps them and the metadata says so, but the person-only numbers should be reported alongside.
- Weights have no ground truth. The channel priors and the saturation constant are guesses written to sound reasonable. The uniform scheme is the control; if it matches the channel schemes, the weights add nothing and that is the finding.
- Repeated-record inflation. 1,503 travel records between a few dozen people and 6 countries means the collapse step sees counts in the hundreds; with k = 3 those saturate immediately and the weight is just the channel prior. The repeat count only matters for pairs with 1 to 5 records.
- The random-person degree comparison counts nodes that only appear as authors. A fairer baseline comparison restricts to persons with at least one call or email.
