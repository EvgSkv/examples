# Table integration benchmark (honest gold)

An integrable-set-discovery benchmark in the format of Ji et al.
(VLDBJ'24, "Table Integration in Data Lakes"), with ground truth
true *by construction*: base entities are rows of a wide LDBC SNB
join (person x university x city); each row is split into 2-4
overlapping column-fragments (the outer union of imaginary sources),
the join key is dropped, values get 15% paraphrases + 15% typos.

Files:

- `B1.csv` - 3346 fragments of 1200 entities, 9 attributes.
- `integrable_sets.txt` - gold: one list of row indices per entity.
- `pairwise.txt` - the same as pairs (clique closure, self-pairs included).
- `bench_gen.py` - generator (any size, seed-reproducible).
- `prepare_plm.py` - perception: MiniLM tuple embeddings -> kNN
  candidates + pair features into a duckdb (`robin_B1.duckdb`).
- `robin_pipeline.l` - the Logica pipeline: S1 learns pair matching
  (@NeuralTarget logistic over features), S2 names each integrable set
  by its smallest linked record (transitive closure by rules). Writes
  `test_scores` and `component_out` back.
- `robin_pipeline_fast.l` - same pipeline, same answer, but S2 is the
  three-line Liu-Tarjan connected components in socratic mode:
  O(log n) rounds, seconds on 100k-node graphs. One semantics, two
  execution strategies.
- `evaluate.py` - closure-aware pairwise P/R/F1 + Hungarian similarity.

The benchmark also carries sources and conflicts: every fragment
comes from crm (5% corrupted cells), billing (15%) or excel (35%),
half of the corruption being plain lies (another entity's value), so
stage S3 learns source trust (a second @NeuralTarget, softmax fusion
likelihood, verbatim as in the paper) from a sample of verified cells
(`source.csv`, `truth.csv`), and S4 resolves golden records by trust
voting. S3 uses `sparse: true`: member states live as vectors over
their supports, so string-keyed fusion never materializes the domain
cube (needs the engine at or after the Dec 2026 sparse-chain fix;
DISALLOW_DENSE=1 in the environment makes the engine fail loudly if
anything goes dense).

Numbers on B1 (threshold 0.97): pairwise P=0.885 R=0.450 F1=0.597,
set similarity 0.378; learned trust ordering crm > billing >> excel (generator profile:
5/15/35% corruption); on contested cells trust-fusion 0.69-0.72 vs plain
majority 0.612; full run peaks at ~1GB RAM. For scale: the paper reports hours per stage
on a 4090 at comparable sizes; this pipeline is minutes on a laptop
CPU, and stage S2 is seconds.

Run locally:

    python3 bench_gen.py ours/B1 1200
    python3 prepare_plm.py ours/B1 robin_B1.duckdb
    JAX_PLATFORMS=cpu python3 logica.py robin_pipeline.l run Done
    python3 evaluate.py robin_B1.duckdb ours/B1

In Logica Studio: mount this repo; `robin_B1.duckdb` appears as a
database (one-way mirror: repo -> studio) and `robin_pipeline.l`
attaches it by relative path.
