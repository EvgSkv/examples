# Listing 1 at scale: the agreed edit, over benchmark B2 (98 008 rows).
@Engine("duckdb");
@AttachDatabase("rb", "robin_B2.duckdb");

# --- Plumbing: benchmark tables in the listing's vocabulary. ---
Record(r) distinct :- rb.record(r:), r ~ Num;
Candidate(a, b) distinct :- rb.pairnode(pair:, a:, b:), a ~ Num, b ~ Num;
Feature(a, b, f, v) distinct :-
  rb.pairnode(pair:, a:, b:), rb.feature(pair:, f:, v:),
  a ~ Num, b ~ Num, f ~ Str, v ~ Num;
FeatureName(f) distinct :- Feature(a, b, f, v);
Integrable(a, b) distinct :-
  rb.label(pair:, y: 1, split: "train"), rb.pairnode(pair:, a:, b:),
  a ~ Num, b ~ Num;
NotIntegrable(a, b) distinct :-
  rb.label(pair:, y: 0, split: "train"), rb.pairnode(pair:, a:, b:),
  a ~ Num, b ~ Num;
SourceName(s) distinct :- rb.source(r:, s:), s ~ Str;
Source(r, s) distinct :- rb.source(r:, s:), r ~ Num, s ~ Str;
Claim(r, a, v) distinct :- rb.cell(r:, f: a, v:), r ~ Num, a ~ Str, v ~ Str;
Verified(r, a, v) distinct :-
  rb.verified(r:, f: a, v:, split: "train"), r ~ Num, a ~ Str, v ~ Str;

# --- S1 (learned): pairwise integrability. ---
W(f) = 0.0 :- FeatureName(f);
Bias() = 0.0;
Logit(a, b) += Bias() :- Candidate(a, b);
Logit(a, b) += W(f) * v :- Candidate(a, b), Feature(a, b, f, v);
Match(a, b) = 1 / (1 + Exp(0 - Logit(a, b)));
Loss() += 0 - 10 * Log(Match(a, b) + 0.0001) :- Integrable(a, b);
Loss() += 0 - Log(1 - Match(a, b) + 0.0001) :- NotIntegrable(a, b);
@NeuralTarget(Loss, learn: [W, Bias], sparse: true, precision: "float32",
              learning_rate: 0.1, steps: 600, optimizer: "adam");

# --- S2 (rules): integrable sets = connected components of strong matches. ---
Edge(a, b) distinct :- Match(a, b) > 0.9999;
Edge(b, a) distinct :- Edge(a, b);
@Recursive(Entity, 100);
Entity(r) Min= r :- Record(r);
Entity(r) Min= Entity(s) :- Edge(r, s);

# --- S3 (learned): conflict resolution by source trust. Verbatim. ---
Trust(s) = 1.0 :- SourceName(s);
SourceClaim(e, s, a, v) distinct :-
  e = Entity(r), Source(r, s), Claim(r, a, v);
Votes(e, a, v) += Trust(s) :- SourceClaim(e, s, a, v);
Norm(e, a)     += Exp(Votes(e, a, v));
Belief(e, a, v) = Exp(Votes(e, a, v)) / Norm(e, a);
Loss2() += 0 - Log(Belief(e, a, v)) :-
  Verified(r, a, v), e = Entity(r);
@NeuralTarget(Loss2, learn: [Trust], sparse: true, precision: "float32",
              learning_rate: 0.2, steps: 300, optimizer: "adam");
Resolved(e, a) ArgMax= v -> Belief(e, a, v);

# --- Outputs for the evaluator. ---
@Ground(TestScores, "rb.test_scores");
TestScores(pair:, y:, score: Match(a, b)) :-
  rb.label(pair:, y:, split: "test"), rb.pairnode(pair:, a:, b:),
  a ~ Num, b ~ Num;
@Ground(Component, "rb.component_out");
Component(r:, c: Entity(r)) :- Record(r);
@Ground(TrustOut, "rb.trust_out");
TrustOut(s:, trust: Trust(s)) :- SourceName(s);
@Ground(Golden, "rb.golden_out");
Golden(e:, f: a, v:) :- Resolved(e, a) == v;
TestedCount() += 1 :- TestScores(pair:, y:, score:);
ComponentCount() += 1 :- Component(r:, c:);
GoldenCount() += 1 :- Golden(e:, f:, v:);
TrustCount() += 1 :- TrustOut(s:, trust:);
Done(tested: TestedCount(), components: ComponentCount(),
     golden: GoldenCount(), sources: TrustCount());
