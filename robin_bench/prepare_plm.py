"""Robin -> duckdb with PLM perception: MiniLM tuple embeddings drive
both the candidate graph (kNN) and the pair features; hand features
stay as auxiliaries. Levels the perception with their DeBERTa setup."""
import ast
import csv
import duckdb
import numpy as np
import pandas as pd
import random
import re
import sys

DATA = sys.argv[1]
OUT = sys.argv[2]
NAME = DATA.rstrip('/').split('/')[-1]

rows = list(csv.reader(open(DATA + '/' + NAME + '.csv')))
header, tuples = rows[0], rows[1:]
n = len(tuples)
print(NAME, ':', n, 'tuples,', len(header), 'attrs', flush=True)

gold_pairs = {tuple(sorted(p)) for p in ast.literal_eval(open(DATA + '/pairwise.txt').read())
              if p[0] != p[1]}

def norm(s):
    return re.sub(r'\s+', ' ', s.strip().lower())

def tokens(s):
    return set(re.findall(r'[a-z0-9]+', norm(s)))

def trigrams(s):
    s = ' ' + s + ' '
    return {s[i:i + 3] for i in range(len(s) - 2)}

# ---- PLM embeddings of serialized tuples ----
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
texts = []
for t in tuples:
    parts = ['%s: %s' % (header[j], norm(t[j])) for j in range(len(header)) if norm(t[j])]
    texts.append('; '.join(parts))
emb = model.encode(texts, batch_size=128, show_progress_bar=False,
                   normalize_embeddings=True)
emb = np.asarray(emb, dtype=np.float32)
import time as _t
print('embeddings:', emb.shape, flush=True)

# ---- Candidates: embedding kNN, in row blocks ----
import time
t0 = time.time()
K = 25
B = 1024
cand = set()
for start in range(0, n, B):
    block = emb[start:start + B] @ emb.T
    for bi in range(block.shape[0]):
        i = start + bi
        row = block[bi]
        row[i] = -1
        for j in np.argpartition(-row, K)[:K]:
            cand.add((min(i, int(j)), max(i, int(j))))
print('candidates:', len(cand), 'in %.0fs' % (time.time() - t0), flush=True)

# Set-level connectivity check of the candidate graph.
gold_sets = [ast.literal_eval(l) for l in open(DATA + '/integrable_sets.txt') if l.strip()]
tuple_entity_of = {i: i for i in range(n)}
for si, s in enumerate(gold_sets):
    for x in s:
        tuple_entity_of[x] = n + si
par = list(range(n))
def find(x):
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x
for a, b in cand:
    ra, rb = find(a), find(b)
    if ra != rb:
        par[ra] = rb
conn = sum(1 for s in gold_sets if len({find(x) for x in s}) == 1)
print('gold sets connected by kNN graph: %d/%d' % (conn, len(gold_sets)), flush=True)

tup_tokens = [set() for _ in range(n)]
for i, t in enumerate(tuples):
    for v in t:
        tup_tokens[i] |= tokens(v)

def feats(a, b):
    out = {'emb_cos': float(max(0.0, emb[a] @ emb[b]))}
    ta, tb = tuples[a], tuples[b]
    both = agree = fuzzy = conflict = one_sided = 0
    for j in range(len(header)):
        va, vb = norm(ta[j]), norm(tb[j])
        if va and vb:
            both += 1
            if va == vb:
                agree += 1
            else:
                ga, gb = trigrams(va), trigrams(vb)
                if len(ga & gb) / max(1, len(ga | gb)) >= 0.45:
                    fuzzy += 1
                else:
                    conflict += 1
        elif va or vb:
            one_sided += 1
    m = len(header)
    out['both'] = both / m
    out['agree'] = agree / max(1, both)
    # Per-attribute verdicts: an exact match and a mismatch are
    # different signals per column (a second is not a typo).
    for j2 in range(len(header)):
        va2, vb2 = norm(ta[j2]), norm(tb[j2])
        if va2 and vb2:
            out[('eq_' if va2 == vb2 else 'ne_') + header[j2]] = 1.0
    out['fuzzy'] = fuzzy / max(1, both)
    out['conflict'] = conflict / max(1, both)
    out['complement'] = one_sided / m
    out['tup_jac'] = len(tup_tokens[a] & tup_tokens[b]) / max(1, len(tup_tokens[a] | tup_tokens[b]))
    return out

# ---- Labels: their protocol, gold pairs 70/30 + sampled negatives ----
rng = random.Random(42)
gold = sorted(gold_pairs)
rng.shuffle(gold)
cut = int(0.7 * len(gold))
neg_pool = set()
while len(neg_pool) < 25 * len(gold):
    a, b = rng.randrange(n), rng.randrange(n)
    if a != b:
        p = (min(a, b), max(a, b))
        if p not in gold_pairs:
            neg_pool.add(p)
neg_pool = sorted(neg_pool)
rng.shuffle(neg_pool)
ncut = int(0.7 * len(neg_pool))
labeled = ([(p, 1, 'train') for p in gold[:cut]] +
           [(p, 1, 'test') for p in gold[cut:]] +
           [(p, 0, 'train') for p in neg_pool[:ncut]] +
           [(p, 0, 'test') for p in neg_pool[ncut:]])

all_pairs = sorted(set(cand) | {p for p, _, _ in labeled})
feature_rows, pair_rows, label_rows, edge_rows = [], [], [], []
for (a, b) in all_pairs:
    pid = a * n + b
    pair_rows.append((pid, a, b))
    for f, v in feats(a, b).items():
        if v != 0.0:
            feature_rows.append((pid, f, v))
    if (a, b) in cand:
        edge_rows.append((pid, a, b))
for p, y, split in labeled:
    label_rows.append((p[0] * n + p[1], y, split))

con = duckdb.connect(OUT)
con.sql('CREATE OR REPLACE TABLE record AS SELECT UNNEST(RANGE(%d)) AS r' % n)
con.register('pairs_df', pd.DataFrame(pair_rows, columns=['pair', 'a', 'b']))
con.sql('CREATE OR REPLACE TABLE pairnode AS SELECT * FROM pairs_df')
con.register('feat_df', pd.DataFrame(feature_rows, columns=['pair', 'f', 'v']))
con.sql('CREATE OR REPLACE TABLE feature AS SELECT * FROM feat_df')
con.register('lab_df', pd.DataFrame(label_rows, columns=['pair', 'y', 'split']))
con.sql('CREATE OR REPLACE TABLE label AS SELECT * FROM lab_df')
con.register('edge_df', pd.DataFrame(edge_rows, columns=['pair', 'a', 'b']))
con.sql('CREATE OR REPLACE TABLE candedge AS SELECT * FROM edge_df')

# S3 inputs when the benchmark carries sources and truth.
import os
if os.path.exists(DATA + '/source.csv'):
    src_df = pd.read_csv(DATA + '/source.csv')
    con.register('src_df', src_df)
    con.sql('CREATE OR REPLACE TABLE source AS SELECT * FROM src_df')
    cell_rows = []
    for i, t in enumerate(tuples):
        for j in range(len(header)):
            nv = norm(t[j])
            if nv:
                cell_rows.append((i, header[j], nv))
    con.register('cell_df', pd.DataFrame(cell_rows, columns=['r', 'f', 'v']))
    con.sql('CREATE OR REPLACE TABLE cell AS SELECT * FROM cell_df')
    tr_df = pd.read_csv(DATA + '/truth.csv')
    vrng = random.Random(7)
    ent_split = {e: ('train' if vrng.random() < 0.3 else 'test')
                 for e in sorted({tuple_entity_of[i] for i in range(n)})}
    ver_rows = [(int(r.r), str(r.f), norm(str(r.v)),
                 ent_split[tuple_entity_of[int(r.r)]])
                for r in tr_df.itertuples()]
    con.register('ver_df', pd.DataFrame(ver_rows, columns=['r', 'f', 'v', 'split']))
    con.sql('CREATE OR REPLACE TABLE verified AS SELECT * FROM ver_df')
    print('S3 tables: cells', len(cell_rows), 'verified', len(ver_rows), flush=True)
con.close()
tr = [(y, s) for _, y, s in label_rows]
print('train pos/neg:', sum(1 for y, s in tr if s == 'train' and y),
      sum(1 for y, s in tr if s == 'train' and not y), flush=True)
print('written', OUT, flush=True)
