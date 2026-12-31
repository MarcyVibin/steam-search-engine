import json
import sqlite3
from math import sqrt

#connect via sqlite and load data into results object, which is a json object
con = sqlite3.connect("data/answers.db")
rows = con.execute("""
  SELECT json_object(
    'id', id,
    'query_type', json_extract(answer, '$.query_type'),
    'preference', json_extract(answer, '$.preference'),
    'k', json_extract(answer, '$.k'),
    'sbert_results', json_extract(answer, '$.sbert_results'),
    'relevant', json_extract(answer, '$.relevant')
  ) AS result
  FROM answers
""").fetchall()
con.close()
results = [json.loads(row[0]) for row in rows]


# Winrate
sbert_pref_vibe = 0
sbert_pref_genre = 0
tfidf_pref_vibe = 0
tfidf_pref_genre = 0
tie_pref_vibe = 0
tie_pref_genre = 0

for result in results:
  vibe = result["query_type"] == "vibe"
  if result["preference"] == "sbert":
    if vibe:
      sbert_pref_vibe += 1
    else:
      sbert_pref_genre += 1
  elif result["preference"] == "tfidf":
    if vibe:
      tfidf_pref_vibe += 1
    else:
      tfidf_pref_genre += 1
  elif result["preference"] == "tie":
    if vibe:
      tie_pref_vibe += 1
    else:
      tie_pref_genre += 1



sbert_pref = sbert_pref_vibe + sbert_pref_genre
tfidf_pref = tfidf_pref_vibe + tfidf_pref_genre
tie_pref = tie_pref_vibe + tie_pref_genre
decided = sbert_pref + tfidf_pref
print(f"SBERT winrate: {sbert_pref / decided:.1%} ({sbert_pref}/{decided})")

# Tie Rate
total = decided + tie_pref
print(f"Tie rate: {tie_pref / total:.1%} ({tie_pref}/{total})")


# Winrate per query type
decided_vibe = sbert_pref_vibe + tfidf_pref_vibe
decided_genre = sbert_pref_genre + tfidf_pref_genre
print(f"Vibe: {sbert_pref_vibe / decided_vibe:.1%} ({sbert_pref_vibe}/{decided_vibe})")
print(f"Genre: {sbert_pref_genre / decided_genre:.1%} ({sbert_pref_genre}/{decided_genre})")

# Confidence Intervals

def wilson(wins, n, z=1.96):
  p = wins / n
  d = 1 + z**2 / n
  mid = (p + z**2 / (2 * n)) / d
  half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
  return mid - half, mid + half

for name, wins, n in (
  ("All", sbert_pref, decided),
  ("Vibe", sbert_pref_vibe, decided_vibe),
  ("Genre", sbert_pref_genre, decided_genre),
):
  low, high = wilson(wins, n)
  print(f"{name} 95% CI: [{low:.1%}, {high:.1%}]")


# P@k - currently not possible

