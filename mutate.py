import json
import random

from minHash_LSH import normalize
SEED = 241606
# bài 4 seed=2006, p=0.1, so=9090
# bài 5 seed 241606, p=0.01, so=5360

def mutate(words, p, vocab, rng):
    out = []
    for w in words:
        if rng.random() < p:
            op = rng.choice(("sub", "del", "ins"))
            if op == "sub":
                out.append(rng.choice(vocab))
            elif op == "ins":
                out.extend([w, rng.choice(vocab)])
            # "del": bỏ qua w
        else:
            out.append(w)
    return out


def build_vocab(docs, vocab_seed):
    rng = random.Random(vocab_seed)
    vocab = []
    for d in docs:
        vocab.extend(rng.sample(normalize(d).split(), k=2))
    return vocab

IN_FILE = "./data/corpus_10k.jsonl"
TEXT = "./demo/bai5.txt"
docs = []
with open(IN_FILE,encoding="utf-8") as f:
    for line in f:
        docs.append(json.loads(line)["text"])

rng = random.Random(SEED)
vocab = build_vocab(docs, SEED)
so = rng.randint(0,len(docs))
words = docs[so].split()
new_text = " ".join(mutate(words, 0.01, vocab, random.Random(so) ))
print(so)
with open(TEXT, "w", encoding="utf-8") as f:
    f.write(new_text)