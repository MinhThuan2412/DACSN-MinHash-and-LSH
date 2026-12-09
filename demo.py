# demo.py
import argparse
import json
import os
import time

import numpy as np

from minHash_LSH import (MinHasher, word_shingles, char_shingles, hash_shingles,
                         exact_jaccard, estimate_jaccard,
                         build_lsh_index, query_lsh, normalize)

CORPUS_FILE = "./data/corpus_10k.jsonl"
CACHE = "./demo/sigs_cache.npy"

MODE, Q = "word", 3
K, B, R = 1000, 125, 8
SEED = 42
T = 0.55
BATCH = 1000

# shingle
def to_shingles(text, mode, q):
    fn = word_shingles if mode == "word" else char_shingles
    return hash_shingles(fn(normalize(text), q))


# đọc dữ liệu
def read_corpus(path):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs.append({"id": d["id"], "text": d["text"]})
    return docs


def read_txt(path):
    with open(path, encoding="utf-8") as f:
        return f.read()

# def read_json(path):
#     with open(path, encoding="utf-8") as f:
#         return json.load(f)["text"]

# MinHash
def load_or_build_sigs(docs, mh, cache_path, mode, q, rebuild = False, batch=BATCH):
    if os.path.exists(cache_path) and not rebuild:
        sigs = np.load(cache_path)
        print(f"Cache: đọc {sigs.shape[0]} chữ ký từ {cache_path}")
        return sigs

    print(f"Tính chữ ký cho {len(docs)} văn bản ...")
    t0 = time.time()
    sigs = None
    for s in range(0, len(docs), batch):
        sh = [to_shingles(d["text"], mode, q) for d in docs[s:s + batch]]
        sigs = mh.signatures(sh, sigs=sigs)
        print(f"  {min(s + batch, len(docs))}/{len(docs)}  ({time.time() - t0:.1f}s)")

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    with open(cache_path, "wb") as f:
        np.save(f, sigs)
    print(f"Cache: đã lưu {cache_path}")
    return sigs


# truy vấn
def search(q_sh, docs, sigs, index, mh, args):
    if q_sh.size == 0:
        raise ValueError("Văn bản quá ngắn, không tạo được shingle nào.")
    sig_q = mh.signature(q_sh)

    t0 = time.time()
    cands = query_lsh(index, sig_q, args.b, args.r)
    results = []
    for pos in cands:                                  # kiểm chứng: J chính xác
        s = to_shingles(docs[pos]["text"], args.mode, args.q)
        j = exact_jaccard(q_sh, s)
        if j >= args.t:
            results.append((pos, j, estimate_jaccard(sig_q, sigs[pos])))
    results.sort(key=lambda x: -x[1])
    return results, len(cands), time.time() - t0

# vét cạn
def brute_force(q_sh, shingles, args):
    t0 = time.time()
    truth = {}
    for pos, d in enumerate(shingles):
        j = exact_jaccard(q_sh, d)
        if j >= args.t:
            truth[pos] = j
    return truth, time.time() - t0

# CLI
def parse_args():
    ap = argparse.ArgumentParser(description="Tìm văn bản gần trùng bằng MinHash + LSH")
    ap.add_argument("txt", help="file .txt cần so sánh")
    ap.add_argument("--corpus", default=CORPUS_FILE, help="file corpus .jsonl")
    ap.add_argument("--cache", default=CACHE, help="file cache chữ ký (.npy)")
    ap.add_argument("--mode", choices=["word", "char"], default=MODE)
    ap.add_argument("-q", type=int, default=Q, help="độ dài shingle (word: 3, char: 5)")
    ap.add_argument("-k", type=int, default=K, help="số hàm băm MinHash")
    ap.add_argument("-b", type=int, default=B, help="số băng")
    ap.add_argument("-r", type=int, default=R, help="số hàng mỗi băng")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--t", type=float, default=T, help="ngưỡng Jaccard")
    ap.add_argument("--top", type=int, default=10, help="số kết quả hiển thị")
    ap.add_argument("--rebuild", action="store_true", help="bỏ qua cache chữ ký, tính lại và ghi đè")
    ap.add_argument("--force", action="store_true", help="chạy thêm vét cạn để đối chiếu kết quả và thời gian")
    args = ap.parse_args()
    if args.b * args.r > args.k:
        ap.error(f"b*r = {args.b * args.r} vượt quá k = {args.k}")
    return args


def main():
    args = parse_args()

    docs = read_corpus(args.corpus)
    text = read_txt(args.txt)
    print(f"Corpus: {len(docs)} văn bản | k={args.k}, b={args.b}, r={args.r}, "
          f"mode={args.mode}, q={args.q}, t={args.t}")

    # minhash
    mh = MinHasher(k=args.k, seed=args.seed)
    sigs = load_or_build_sigs(docs, mh, args.cache, args.mode, args.q, args.rebuild)

    # tạo index cho lsh
    t0 = time.time()
    index = build_lsh_index(sigs, args.b, args.r)
    t_idx = time.time() - t0
    print(f"Chỉ mục LSH: {len(sigs)} văn bản, {t_idx:.1f}s\n")

    # xử lý văn bản vào
    q_sh = to_shingles(text, args.mode, args.q)
    results, n_cands, dt = search(q_sh, docs, sigs, index, mh, args)

    # in kết quả
    print(f"File {args.txt}: {q_sh.size} shingle")
    print(f"LSH: {n_cands} ứng viên, {len(results)} văn bản có J >= {args.t} " f"({dt * 1000:.1f} ms)\n")
    if not results:
        print("Không có văn bản gần trùng.")
    for rank, (pos, j, j_hat) in enumerate(results[:args.top], 1):
        snippet = docs[pos]["text"][:100].replace("\n", " ")
        print(f"id={docs[pos]['id']:<4} J={j:.4f}  Ĵ={j_hat:.4f}  {snippet}...")
    if len(results) > args.top:
        print(f"... và {len(results) - args.top} kết quả khác")

    if args.force:
        print("\nĐối chiếu với vét cạn ...")
        shingles = [to_shingles(d["text"],args.mode,args.q) for d in docs]
        truth, t_bf = brute_force(q_sh, shingles, args)
        found = {pos for pos, _, _ in results}
        missed = truth.keys() - found

        print(f"Vét cạn: {len(truth)} văn bản có J >= {args.t} ({t_bf:.2f} s)")
        print(f"LSH    : {len(found)} văn bản ({dt + t_idx:.1f} ms), "
              f"bỏ lỡ {len(missed)}, ")
        if truth:
            print(f"Recall : {len(found & truth.keys()) / len(truth):.4f}")
        for pos in sorted(missed, key=lambda p: -truth[p]):
            print(f"bỏ lỡ id={docs[pos]['id']:<6} J={truth[pos]:.4f}")


if __name__ == "__main__":
    main()