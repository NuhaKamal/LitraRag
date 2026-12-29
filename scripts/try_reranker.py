"""Smoke test: does the cross-encoder put the right passage first?"""

import time

from fastembed.rerank.cross_encoder import TextCrossEncoder

question = (
    "Can my muscles handle more weight while they lengthen under load than while they shorten?"
)
passages = [
    "Compound sets combine single-joint and multi-joint exercises.",
    "Eccentric actions, in which activated muscles are forcibly lengthened, afford the ability "
    "to use maximal loads that are 20% to 40% greater than that of concentric actions.",
    "Anaerobic glycolysis is dominant during exercise lasting 15 to 120 seconds.",
]

start = time.perf_counter()
reranker = TextCrossEncoder(model_name="Xenova/ms-marco-MiniLM-L-6-v2")
print(f"Model loaded in {time.perf_counter() - start:.1f} s")

start = time.perf_counter()
scores = list(reranker.rerank(question, passages))
print(f"Scored {len(passages)} passages in {(time.perf_counter() - start) * 1000:.0f} ms\n")

for score, passage in sorted(zip(scores, passages, strict=True), reverse=True):
    print(f"{score:7.2f}  {passage[:70]}")
