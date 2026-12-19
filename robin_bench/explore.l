# Poke around the night's results: run any predicate.
@Engine("duckdb");
@AttachDatabase("rb", "robin_B1.duckdb");

# How large did the discovered integrable sets come out?
ClusterSize(c) += 1 :- rb.component_out(r:, c:);
@OrderBy(SizeHistogram, "col0");
SizeHistogram(size) += 1 :- ClusterSize(c) == size;

# What the pipeline believes about the sources.
TrustTable(source: s, trust: t) :- rb.trust_out(s:, trust: t);

# A slice of the golden records.
@OrderBy(GoldenSample, "e", "f");
@Limit(GoldenSample, 60);
GoldenSample(e:, f:, v:) :- rb.golden_out(e:, f:, v:);

# Classifier scores on held-out pairs: bucket x label counts.
@OrderBy(ScoreBuckets, "col0", "col1");
ScoreBuckets(bucket, y) += 1 :-
  rb.test_scores(pair:, y:, score:),
  bucket == ToInt64(score * 10.0);
