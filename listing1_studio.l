# Stefania's customer pipeline — the browser-runnable cut.
# The two @NeuralTarget stages were TRAINED by the very same listing
# locally (JAX; browsers have none), and the learned weights are baked
# below as facts. Everything else — matching, the Linked closure,
# clustering, trust voting, golden records — runs live right here.
# Click: Golden, Clusters, TrustTable, MatchTable.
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
Verified(1, "city", "Piter");
Verified(6, "city", "Vienna");
Verified(6, "phone", "+4366");
Verified(4, "city", "Piter");

# --- S1: weights learned by the listing itself (locally) ---
W("same_email") = 7.979;
W("same_phone") = 7.979;
W("name_sim")   = -0.452;
W("same_city")  = -2.428;   # it learned the shared city means nothing
Bias() = -3.563;
Logit(a, b) += Bias() :- Candidate(a, b);
Logit(a, b) += W(f) * v :- Candidate(a, b), Feature(a, b, f, v);
Match(a, b) = 1 / (1 + Exp(0 - Logit(a, b)));
@Recursive(Linked, 8);
Linked(a, b) Max= Match(a, b);
Linked(a, c) Max= Least(Linked(a, b), Match(b, c));

Entity(r) Min= r :- Record(r);
Entity(r) Min= s :- Linked(r, s) > 0.5;

# --- S3: source trust, learned the same way ---
Trust("crm")     = 5.334;
Trust("billing") = -0.244;
Trust("excel")   = -1.466;   # the spreadsheet earned its reputation
SourceClaim(e, s, a, v) distinct :- e = Entity(r), Source(r, s),
    Claim(r, a, v);
Votes(e, a, v) += Trust(s) :- SourceClaim(e, s, a, v);
Norm(e, a)     += Exp(Votes(e, a, v));
Belief(e, a, v) = Exp(Votes(e, a, v)) / Norm(e, a);
Resolved(e, a) ArgMax= v -> Belief(e, a, v);

Golden(entity: e, attr: a, value: v) :- Resolved(e, a) == v;

# --- Things to click ---
@OrderBy(Clusters, "record");
Clusters(record: r, cluster: Entity(r)) :- Record(r);
@OrderBy(TrustTable, "source");
TrustTable(source: s, trust: Trust(s)) :- SourceName(s);
@OrderBy(MatchTable, "a", "b");
MatchTable(a:, b:, match: Match(a, b)) :- Candidate(a, b), a < b;
