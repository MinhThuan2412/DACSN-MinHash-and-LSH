import minHash_LSH as mhl
import json
import pandas as pd

# IN_FILE = "./data/corpus_10k.jsonl"
# TEXT = "./demo/bai1.txt"

# text = []
# with open(IN_FILE,encoding="utf-8") as f:
#     for line in f:
#         text.append(mhl.normalize(json.loads(line)["text"]))

# with open(TEXT, encoding="utf-8") as f:
#     test = f.read()

# sh_t=mhl.hash_shingles(mhl.word_shingles(mhl.normalize(test),3)) 
# shingles = [mhl.hash_shingles(mhl.word_shingles(t,3)) for t in text]
# mh = mhl.MinHasher(1000,47)
# sigs = mh.signatures(shingles)
# idx = mhl.build_lsh_index(sigs,125,8)
# sig_t = mh.signature(sh_t)
# set = mhl.query_lsh(idx,sig_t,125,8)
# print(set)
# for i in set:
#     print(mhl.exact_jaccard(sh_t,shingles[i]))



best,top = mhl.nearest_threshold_br(96,0.6,top=10,exact_k=True)
print(best)
print(top)
s1 = mhl.p_candidate(0.4,16,6)
s2 = mhl.p_candidate(0.8,16,6)
print(s1)
print(s2)