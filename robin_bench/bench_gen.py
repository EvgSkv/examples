"""An honest table-integration benchmark, Robin-recipe but ground truth
by construction: base rows are entities; each row is split into 2-4
overlapping column-fragments (the outer-union of imaginary sources);
noise = paraphrases + typos; conflicts carry source reliability.
Output files use Robin's exact format, so the pipeline reads them as is."""
import csv
import duckdb
import json
import random
import re
import sys

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else '/Users/evgenyskvortsov/ccmac/robin/ours/B1'
N_ENT = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
rng = random.Random(2026)

import os
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Base table: a wide LDBC join (public data, already on disk) ----
P = '/Users/evgenyskvortsov/gh/workspace/logica_studio/snb_sf01'
con = duckdb.connect()
base = con.sql(f"""
  SELECT p.firstName AS first_name, p.lastName AS last_name,
         p.gender AS gender,
         CAST(p.birthday AS VARCHAR) AS birthday,
         c.name AS city, u.name AS university,
         CAST(s.classYear AS VARCHAR) AS class_year,
         comp.name AS company,
         CAST(CAST(to_timestamp(p.birthday / 1000) AS DATE) AS VARCHAR)
           AS born_date,
         CAST(p.id AS VARCHAR) AS person_id
  FROM read_parquet('{P}/person.parquet') p
  JOIN read_parquet('{P}/place.parquet') c ON p.place = c.id
  LEFT JOIN read_parquet('{P}/person_studyAt_organisation.parquet') s ON s.person = p.id
  LEFT JOIN read_parquet('{P}/organisation.parquet') u ON u.id = s.university
  LEFT JOIN (
    SELECT w.person, MIN(o.name) AS name
    FROM read_parquet('{P}/person_workAt_organisation.parquet') w
    JOIN read_parquet('{P}/organisation.parquet') o ON o.id = w.company
    GROUP BY w.person) comp ON comp.person = p.id
  ORDER BY p.id
""").fetchall()
header = ['first_name', 'last_name', 'gender', 'birthday', 'city',
          'university', 'class_year', 'company', 'born_date', 'person_id']
base = [list(map(lambda x: '' if x is None else str(x), r)) for r in base][:N_ENT]
print('base entities:', len(base))

# ---- Noise: paraphrases (semantic equivalence) and typos ----
PARA = {
    'male': ['m', 'man'], 'female': ['f', 'woman'],
    'firefox': ['mozilla firefox'], 'chrome': ['google chrome'],
    'internet explorer': ['ie', 'msie'], 'safari': ['apple safari'],
}
def paraphrase(v):
    lv = v.lower()
    if lv in PARA:
        return rng.choice(PARA[lv])
    words = lv.split(' ')
    if len(words) > 1 and rng.random() < 0.5:
        return ' '.join(words[::-1])          # word swap
    return lv

def typo(v):
    if len(v) < 3:
        return v
    i = rng.randrange(len(v) - 1)
    kind = rng.random()
    if kind < 0.4:
        return v[:i] + v[i + 1] + v[i] + v[i + 2:]   # swap
    if kind < 0.7:
        return v[:i] + v[i + 1:]                     # deletion
    return v[:i] + v[i] + v[i:]                      # doubling

# Sources with different honesty: err = chance to corrupt a cell;
# half of corruptions are lies (another entity's value), half typos
# or paraphrases. Trust must be learned, Stefania-style.
SOURCES = [('crm', 0.05), ('billing', 0.15), ('excel', 0.35)]
col_pool = {}
def noisy(v, err, j):
    if not v:
        return v
    r = rng.random()
    if r >= err:
        return v
    if r < err * 0.5:
        pool = col_pool.get(j)
        if pool is None:
            pool = col_pool[j] = sorted({row[j] for row in base if row[j]})
        lie = rng.choice(pool)
        return lie if lie != v else typo(v)
    if r < err * 0.75:
        return paraphrase(v)
    return typo(v)

# ---- Fragments: overlapping column subsets per entity ----
# person_id is a join key the sources privately knew; it does NOT
# survive into the published fragments (that would be cheating).
VISIBLE = list(range(9))  # drop person_id from fragments
fragments = []            # (entity, row-values)
for e, row in enumerate(base):
    k = rng.choice([2, 2, 3, 3, 4])
    cols = VISIBLE[:]
    rng.shuffle(cols)
    # Each fragment: a random arc of 4-6 visible columns; arcs overlap.
    for fi in range(k):
        start = rng.randrange(len(cols))
        width = rng.randint(4, 6)
        chosen = {cols[(start + d) % len(cols)] for d in range(width)}
        sname, serr = SOURCES[rng.randrange(len(SOURCES))]
        frag = ['' for _ in VISIBLE]
        for j in chosen:
            frag[j] = noisy(row[j], serr, j)
        fragments.append((e, sname, frag))

order = list(range(len(fragments)))
rng.shuffle(order)
tuple_entity = {}
tuple_source = {}
rows_out = []
for new_idx, old_idx in enumerate(order):
    e, sname, frag = fragments[old_idx]
    tuple_entity[new_idx] = e
    tuple_source[new_idx] = sname
    rows_out.append(frag)
print('fragments:', len(rows_out))

# ---- Write Robin-format files ----
name = OUT_DIR.rstrip('/').split('/')[-1]
with open(os.path.join(OUT_DIR, name + '.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow([header[j] for j in VISIBLE])
    w.writerows(rows_out)

ent_members = {}
for idx, e in tuple_entity.items():
    ent_members.setdefault(e, []).append(idx)
with open(os.path.join(OUT_DIR, 'integrable_sets.txt'), 'w') as f:
    for e in sorted(ent_members):
        ms = ent_members[e]
        if len(ms) > 1:
            f.write(str(sorted(ms)) + '\n')
pairs = []
for ms in ent_members.values():
    ms = sorted(ms)
    for i in range(len(ms)):
        for j in range(i, len(ms)):
            pairs.append([ms[i], ms[j]])
with open(os.path.join(OUT_DIR, 'pairwise.txt'), 'w') as f:
    f.write(json.dumps(pairs))

with open(os.path.join(OUT_DIR, 'source.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['r', 's'])
    for idx in range(len(rows_out)):
        w.writerow([idx, tuple_source[idx]])
with open(os.path.join(OUT_DIR, 'truth.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['r', 'f', 'v'])
    for idx in range(len(rows_out)):
        row = base[tuple_entity[idx]]
        for j in VISIBLE:
            if row[j]:
                w.writerow([idx, header[j], row[j]])

nsets = sum(1 for ms in ent_members.values() if len(ms) > 1)
print('sets:', nsets, 'pairs (incl self):', len(pairs))
print('written to', OUT_DIR)
