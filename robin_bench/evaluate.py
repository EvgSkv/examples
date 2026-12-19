"""Their metrics over our pipeline outputs (TestScores, Component)."""
import ast
import duckdb
import numpy as np
import sys
from scipy.optimize import linear_sum_assignment

db, data = sys.argv[1], sys.argv[2]
con = duckdb.connect(db, read_only=True)

# ---- Pairwise F1 on the held-out split, closure-aware: a test pair is
# predicted integrable iff its records land in one component. ----
comp = dict(con.sql('SELECT r, c FROM component_out').fetchall())
test = con.sql("""
  SELECT l.pair, l.y, p.a, p.b FROM label l JOIN pairnode p USING (pair)
  WHERE l.split = 'test'""").fetchall()
tp = fp = fn = tn = 0
for pair, y, a, b in test:
    pred = 1 if comp.get(a) == comp.get(b) else 0
    if pred and y: tp += 1
    elif pred and not y: fp += 1
    elif y: fn += 1
    else: tn += 1
# Gold pairs missed by blocking are false negatives too (honest recall).
gold_pairs = {tuple(sorted(p)) for p in ast.literal_eval(open(data + '/pairwise.txt').read())
              if p[0] != p[1]}
known = {tuple(sorted((a, b))) for _, _, a, b in test}
trainknown = {tuple(sorted(x)) for x in con.sql(
    "SELECT a, b FROM pairnode JOIN label USING (pair) WHERE split = 'train'").fetchall()}
extra_fn = 0
for g in gold_pairs:
    if g not in known and g not in trainknown:
        if comp.get(g[0]) == comp.get(g[1]):
            tp += 1
        else:
            extra_fn += 1
fn += extra_fn
prec = tp / max(1, tp + fp)
rec = tp / max(1, tp + fn)
f1 = 2 * prec * rec / max(1e-9, prec + rec)
print('pairwise (closure-aware, incl. unblocked gold): P=%.3f R=%.3f F1=%.3f' % (prec, rec, f1))

# ---- Similarity (their Hungarian-matched Jaccard) ----
gt_sets = [set(ast.literal_eval(l)) for l in open(data + '/integrable_sets.txt') if l.strip()]
clusters = {}
for r, c in comp.items():
    clusters.setdefault(c, set()).add(r)
pred_sets = [s for s in clusters.values() if len(s) > 1]
nn, mm = len(gt_sets), len(pred_sets)
if nn and mm:
    cost = np.zeros((nn, mm))
    for i, g in enumerate(gt_sets):
        for j, p in enumerate(pred_sets):
            inter = len(g & p)
            if inter:
                cost[i, j] = -inter / len(g | p)
    ri, ci = linear_sum_assignment(cost)
    sim = -cost[ri, ci].sum() / max(nn, mm)
else:
    sim = 0.0
print('sets: gt=%d pred=%d Similarity=%.3f' % (nn, mm, sim))


# ---- S3: conflict resolution accuracy on pure components ----
try:
    golden = {(int(r[0]), str(r[1])): str(r[2]) for r in
              con.sql('SELECT e, f, v FROM golden_out').fetchall()}
    votes = {}
    for r, s, f, v, e in con.sql(
        'SELECT c.r, s.s, c.f, c.v, co.c FROM cell c '
        'JOIN source s ON s.r = c.r '
        'JOIN component_out co ON co.r = c.r').fetchall():
        votes.setdefault((int(e), str(f)), []).append((int(r), str(v)))
    truth = {(int(r[0]), str(r[1])): str(r[2]) for r in
             con.sql("SELECT r, f, v FROM verified WHERE split = 'test'").fetchall()}
    comp_rows = {}
    for r, c in con.sql('SELECT r, c FROM component_out').fetchall():
        comp_rows.setdefault(int(c), []).append(int(r))
    # pure component: all member rows belong to one gold set
    row_set = {}
    for si, s in enumerate(gt_sets):
        for x in s:
            row_set[x] = si
    total = both_right = ours_right = maj_right = 0
    from collections import Counter
    for (e, f), claims in votes.items():
        vals = {v for _, v in claims}
        if len(vals) < 2:
            continue  # no conflict
        members = comp_rows.get(e, [])
        gsets = {row_set.get(r, -1 - r) for r in members}
        if len(gsets) != 1:
            continue  # impure component: an S2 error, not S3's
        tv = None
        for r in members:
            if (r, f) in truth:
                tv = truth[(r, f)]
                break
        if tv is None:
            continue
        total += 1
        maj = Counter(v for _, v in claims).most_common(1)[0][0]
        ours = golden.get((e, f))
        ours_right += (ours == tv)
        maj_right += (maj == tv)
    if total:
        print('conflicts on pure components: %d | trust-fusion acc %.3f | majority acc %.3f'
              % (total, ours_right / total, maj_right / total))
    tr = con.sql('SELECT s, trust FROM trust_out ORDER BY s').fetchall()
    print('learned trust:', ', '.join('%s=%.2f' % (s, t) for s, t in tr))
except Exception as ex:
    print('S3 metrics skipped:', ex)
