# Stefania's customer pipeline, end to end on hand-made data.
# Three true customers hide behind seven records from three sources;
# S1 learns matching (supervised THROUGH the closure: r2~r3 share no
# feature and meet only via r1), S2 clusters, S3 learns source trust
# (the spreadsheet lies about cities) and resolves golden records.
@Engine("duckdb");

# ------------- Records and sources -------------
Record(r) :- r in [1, 2, 3, 4, 5, 6, 7];
SourceName("crm");
SourceName("billing");
SourceName("excel");

# Who came from where.
Source(1, "crm");     # Petr Petrov
Source(2, "billing"); # P. Petrov
Source(3, "excel");   # Pyotr Petrof
Source(4, "crm");     # Anna Karenina
Source(5, "billing"); # A. Karenina
Source(6, "crm");     # Otto Bauer
Source(7, "excel");   # Otto Bower

# ------------- S0: candidate pairs with features -------------
FeatureData(1, 2, "same_email", 1.0);   # petr@mail.ru
FeatureData(1, 3, "same_phone", 1.0);   # +7900...
FeatureData(2, 3, "name_sim", 0.2);     # "P. Petrov" vs "Pyotr Petrof"
FeatureData(4, 5, "same_email", 1.0);   # anna@rzd.ru
FeatureData(6, 7, "same_phone", 1.0);
FeatureData(6, 7, "name_sim", 0.8);
FeatureData(3, 6, "name_sim", 0.3);     # spurious: Petrof ~ Bauer? no.
FeatureData(1, 4, "same_city", 1.0);    # both in Piter: means nothing.
FeatureData(2, 7, "same_city", 1.0);    # also meaningless.

Candidate(a, b) distinct :-
  FeatureData(a, b, f, v) | FeatureData(b, a, f, v);
Feature(a, b, f, v) distinct :-
  FeatureData(a, b, f, v) | FeatureData(b, a, f, v);
FeatureName(f) distinct :- Feature(a, b, f, v);

# Supervision: same customer / different customers. Note (2, 3):
# no shared feature, the gradient must travel through record 1.
Integrable(2, 3);
Integrable(4, 5);
Integrable(6, 7);
NotIntegrable(1, 4);
NotIntegrable(2, 7);
NotIntegrable(3, 6);

# ------------- S1 (learned): matching through the closure -------------
W(f) = 0.0 :- FeatureName(f);
Bias() = 0.0;
Logit(a, b) += Bias() :- Candidate(a, b);
Logit(a, b) += W(f) * v :- Candidate(a, b), Feature(a, b, f, v);
Match(a, b) = 1.0 / (1.0 + Exp(0.0 - Logit(a, b)));

@Recursive(Linked, 8, mode: "neural");
Linked(a, b) Max= Match(a, b);
Linked(a, c) Max= Least(Linked(a, b), Match(b, c));

Loss() += 0.0 - Log(Linked(a, b) + 0.0001) :- Integrable(a, b);
Loss() += 0.0 - Log(1.0 - Linked(a, b) + 0.0001) :- NotIntegrable(a, b);
@NeuralTarget(Loss, learn: [W, Bias], precision: "float32",
              steps: 600, learning_rate: 0.2, optimizer: "adam");

# ------------- S2 (rules): single-linkage clusters at 0.5 -------------
Entity(r) Min= r :- Record(r);
Entity(r) Min= s :- Linked(r, s) > 0.5;

# ------------- S3 (learned): fusion with source trust -------------
# The spreadsheet confuses cities; crm and billing agree.
Claim(1, "city", "Piter");
Claim(2, "city", "Piter");
Claim(3, "city", "Ufa");      # excel lies
Claim(1, "phone", "+7900");
Claim(3, "phone", "+7900");   # even excel gets phones right
Claim(4, "city", "Piter");
Claim(5, "city", "Moscow");   # billing moved Anna by mistake
Claim(6, "city", "Vienna");
Claim(7, "city", "Linz");     # excel again
Claim(6, "phone", "+4366");
Claim(7, "phone", "+4399");   # and phones it typoes too

Trust(s) = 1.0 :- SourceName(s);
SourceClaim(e, s, a, v) distinct :-
  e == Entity(r), Source(r, s), Claim(r, a, v);
Votes(e, a, v) += Trust(s) :- SourceClaim(e, s, a, v);
Norm(e, a) += Exp(Votes(e, a, v));
Belief(e, a, v) = Exp(Votes(e, a, v)) / Norm(e, a);

# Ground truth we can verify: crm is right, excel is wrong.
Verified(1, "city", "Piter");
Verified(6, "city", "Vienna");
Verified(6, "phone", "+4366");
Verified(4, "city", "Piter");

Loss2() += 0.0 - Log(Belief(e, a, v) + 0.0001) :-
  Verified(r, a, v), e == Entity(r);
@NeuralTarget(Loss2, learn: [Trust], precision: "float32",
              steps: 400, learning_rate: 0.2, optimizer: "adam");

# ------------- S4 (rules): the golden records -------------
Resolved(entity: e, attr: a) ArgMax= v -> Belief(e, a, v);

# ------------- Reports -------------
@OrderBy(Clusters, "col0");
Clusters(r, Entity(r)) :- Record(r);
@OrderBy(TrustOut, "col0");
TrustOut(s, Round(Trust(s), 3)) :- SourceName(s);
@OrderBy(Golden, "entity", "attr");
Golden(entity: e, attr: a, value: v) :-
  Resolved(entity: e, attr: a) == v;
