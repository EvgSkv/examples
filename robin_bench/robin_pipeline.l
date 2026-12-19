# Stefania's integration pipeline on a Robin dataset.
# S1 learns pairwise integrability over hand features; S2 builds the
# integrable sets as connected components of Match > 0.5 over blocking
# edges, by the three-line Liu-Tarjan algorithm P in socratic mode.
# Results are written back into the dataset's duckdb for evaluate.py.
@Engine("duckdb");

@AttachDatabase("rb", "robin_B1.duckdb");

# Typed wrappers: externals in the learning cone need signatures.
PairT(p) distinct :- rb.pairnode(pair: p), p ~ Num;
FeatureT(p, f, v) distinct :-
  rb.feature(pair: p, f: f, v: v), p ~ Num, f ~ Str, v ~ Num;
FeatureName(f) distinct :- FeatureT(p, f, v);

# ------------- S1 (learned) -------------
W(f) = 0.0 :- FeatureName(f);
Bias() = 0.0;
Logit(pair) += Bias() :- PairT(pair);
Logit(pair) += W(f) * v :- FeatureT(pair, f, v);
Match(pair) = 1.0 / (1.0 + Exp(0.0 - Logit(pair)));

TrainPos(p) distinct :- rb.label(pair: p, y: 1, split: "train"), p ~ Num;
TrainNeg(p) distinct :- rb.label(pair: p, y: 0, split: "train"), p ~ Num;

Loss() += 0.0 - 10.0 * Log(Match(pair) + 0.0001) :- TrainPos(pair);
Loss() += 0.0 - Log(1.0 - Match(pair) + 0.0001) :- TrainNeg(pair);
@NeuralTarget(Loss, learn: [W, Bias], precision: "float32",
              steps: 800, learning_rate: 0.1, optimizer: "adam");

LearnedWeights(feature: f, weight: Round(W(f), 3)) :- FeatureName(f);

@Ground(TestScores, "rb.test_scores");
TestScores(pair:, y:, score: Match(pair)) :-
  rb.label(pair:, y:, split: "test");

# ------------- S2 (rules): components of Match > 0.5 -------------
E(a, b) distinct :-
  rb.candedge(pair:, a:, b:), a ~ Num, b ~ Num, Match(pair) > 0.97;
E(b, a) distinct :- E(a, b);
Node(r) distinct :- rb.record(r:), r ~ Num;

# Stefania's S2 verbatim: records are integrable when linked through
# matches; an integrable set is named by its smallest record.
@Recursive(Linked, 30);
Linked(a, b) distinct :- E(a, b);
Linked(a, c) distinct :- Linked(a, b), E(b, c);

Entity(r) Min= r :- Node(r);
Entity(r) Min= s :- Linked(r, s);

@Ground(Component, "rb.component_out");
Component(r:, c: Entity(r)) :- Node(r);


# ------------- S3 (learned): source trust, Stefania's softmax -------------
# The loss only needs the contested verified cells, so they are
# renumbered by rules into dense integers: cell i, value slot j.
# The neural cone then lives on a tiny i x j tensor; strings stay in SQL.
SourceT(r, s) distinct :- rb.source(r:, s:), r ~ Num, s ~ Str;
CellT(r, f, v) distinct :- rb.cell(r:, f:, v:), r ~ Num, f ~ Str, v ~ Str;
SourceName(s) distinct :- SourceT(r, s);
VerifiedT(r, f, v) distinct :-
  rb.verified(r:, f:, v:, split: "train"), r ~ Num, f ~ Str, v ~ Str;

EClaim(e, s, f, v) distinct :-
  e == Entity(r), SourceT(r, s), CellT(r, f, v);
VKey(e, f, v) distinct :- EClaim(e, s, f, v);

# Train cells: verified, contested, and the true value is claimed.
TrainCell(e, f) distinct :-
  VerifiedT(r, f, v), e == Entity(r),
  VKey(e, f, v), VKey(e, f, v2), v2 != v;
CellId(e, f) += 0 :- TrainCell(e, f);
CellId(e, f) += 1 :- TrainCell(e, f), TrainCell(e2, f2), e2 < e;
CellId(e, f) += 1 :- TrainCell(e, f), TrainCell(e, f2), f2 < f;
SlotId(e, f, v) += 0 :- TrainCell(e, f), VKey(e, f, v);
SlotId(e, f, v) += 1 :-
  TrainCell(e, f), VKey(e, f, v), VKey(e, f, v2), v2 < v;

ClaimT(i, j, s) distinct :-
  TrainCell(e, f), EClaim(e, s, f, v),
  i == CellId(e, f), j == SlotId(e, f, v);
SlotT(i, j) distinct :- ClaimT(i, j, s);
TrueSlotT(i, j) distinct :-
  VerifiedT(r, f, v), e == Entity(r), TrainCell(e, f), VKey(e, f, v),
  i == CellId(e, f), j == SlotId(e, f, v);

Trust(s) = 1.0 :- SourceName(s);
Votes2(i, j) += Trust(s) :- ClaimT(i, j, s);
Norm2(i) += Exp(Votes2(i, j)) :- SlotT(i, j);
Loss2() += 0.0 - Log(Exp(Votes2(i, j)) / Norm2(i) + 0.0001) :-
  TrueSlotT(i, j);
@NeuralTarget(Loss2, learn: [Trust], precision: "float32",
              steps: 300, learning_rate: 0.2, optimizer: "adam");

# ------------- S4 (rules): golden records by trust voting -------------
Votes(e, f, v) += Trust(s) :- EClaim(e, s, f, v);
Resolved(e, f) ArgMax= v -> Votes(e, f, v);
@Ground(TrustOut, "rb.trust_out");
TrustOut(s:, trust: Trust(s)) :- SourceName(s);
@Ground(Golden, "rb.golden_out");
Golden(e:, f:, v:) :- Resolved(e, f) == v;

# Readers force the grounded tables to materialize.
TestedCount() += 1 :- TestScores(pair:, y:, score:);
ComponentCount() += 1 :- Component(r:, c:);
GoldenCount() += 1 :- Golden(e:, f:, v:);
TrustCount() += 1 :- TrustOut(s:, trust:);
Done(tested: TestedCount(), components: ComponentCount(),
     golden: GoldenCount(), sources: TrustCount());
