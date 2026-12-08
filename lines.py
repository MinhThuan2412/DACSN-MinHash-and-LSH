import json
import re
import os
import numpy as np
import matplotlib.pyplot as plt

from minHash_LSH import word_shingles, char_shingles, hash_shingles, exact_jaccard

IN_FILE = "./data/corpus_10k_with_variants.jsonl"
LSH_FILES = [
    "./data/minhash_lsh_10kpairs_b125r8.csv",
    "./data/minhash_lsh_10kpairs_b100r10.csv",
    "./data/minhash_lsh_10kpairs_b200r5.csv",
]
CACHE = "./data/exact_j_10kpairs.npy"   
MODE, Q = "word", 3
N_BINS = 20                              # số khoảng J (độ rộng 0.05)
shingle_fn = word_shingles if MODE == "word" else char_shingles

# 1. J chính xác của 10.000 cặp (i, n+i)
texts = []
with open(IN_FILE, encoding="utf-8") as f:
    for line in f:
        texts.append(json.loads(line)["text"])
n = len(texts) // 2

if os.path.exists(CACHE):
    J = np.load(CACHE)
else:
    J = np.empty(n)
    for i in range(n):
        a = hash_shingles(shingle_fn(texts[i], Q))
        b = hash_shingles(shingle_fn(texts[n + i], Q))
        J[i] = exact_jaccard(a, b)
        if (i + 1) % 1000 == 0:
            print(f"J: {i + 1}/{n}")
    np.save(CACHE, J)

# 2. Đọc tập ứng viên, chỉ giữ cặp dạng (i, n+i)
def read_candidates(path):
    with open(path, encoding="utf-8") as f:
        header = f.readline()
    b = int(re.search(r"\bb=(\d+)", header).group(1))
    r = int(re.search(r"\br=(\d+)", header).group(1))
    hit = np.zeros(n, dtype=bool)
    with open(path, encoding="utf-8") as f:
        f.readline()   # dòng chú thích
        f.readline()   # dòng header cột
        for line in f:
            line = line.strip()
            if not line:
                continue
            i, j = map(int, line.split(",")[0].split("-"))
            if j == i + n:
                hit[i] = True
    return b, r, hit

# 3. Vẽ
edges = np.linspace(0, 1, N_BINS + 1)
centers = (edges[:-1] + edges[1:]) / 2
bin_idx = np.clip(np.digitize(J, edges) - 1, 0, N_BINS - 1)
cnt = np.bincount(bin_idx, minlength=N_BINS)

s = np.linspace(0, 1, 500)
colors = ["tab:blue", "tab:orange", "tab:green"]

fig, ax = plt.subplots(figsize=(9, 6))
for path, c in zip(LSH_FILES, colors):
    b, r, hit = read_candidates(path)
    theta = (1 / b) ** (1 / r)
    label = f"b={b}, r={r} (θ={theta:.3f})"

    ax.plot(s, 1 - (1 - s ** r) ** b, color=c, lw=2, label=f"P(s) lý thuyết, {label}")

    hits = np.bincount(bin_idx, weights=hit, minlength=N_BINS)
    ok = cnt > 0
    p_emp = hits[ok] / cnt[ok]
    se = np.sqrt(p_emp * (1 - p_emp) / cnt[ok])          # sai số chuẩn nhị thức
    ax.errorbar(centers[ok], p_emp, yerr=se, fmt="o", color=c, ms=5,
                capsize=2, alpha=0.85, label=f"Thực nghiệm, b={b}, r={r}")

T = 0.55
ax.axvline(T, color="k", ls="--", lw=1, label=f"Ngưỡng t = {T}")
ax.set_xlabel("Độ tương đồng Jaccard s")
ax.set_ylabel("Xác suất trở thành cặp ứng viên")
ax.set_title(f"Đường cong chữ S: lý thuyết và thực nghiệm (k=1000, {n} cặp, {N_BINS} khoảng J)")
ax.set_xlim(0, 1)
ax.set_ylim(-0.02, 1.02)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
#plt.savefig("./data/s_curve.png", dpi=150)

# In dữ liệu
for path in LSH_FILES:
    b_, r_, hit_ = read_candidates(path)
    hits_ = np.bincount(bin_idx, weights=hit_, minlength=N_BINS)
    p_pair = 1 - (1 - J ** r_) ** b_
    p_sum = np.bincount(bin_idx, weights=p_pair, minlength=N_BINS)

    print(f"\n(b={b_}, r={r_})")
    print(f"{'Khoảng J':<11}{'Tâm':>7}{'Số cặp':>7}{'Ứng viên':>10}"
          f"{'Thực nghiệm':>13}{'Sai số':>8}{'LT (tâm)':>10}{'LT (TB)':>9}")
    for k in range(N_BINS):
        if cnt[k] == 0:
            continue
        emp = hits_[k] / cnt[k]
        se = np.sqrt(emp * (1 - emp) / cnt[k])
        p_ctr = 1 - (1 - centers[k] ** r_) ** b_        # P(s) tại tâm khoảng
        p_avg = p_sum[k] / cnt[k]                       # trung bình P(J_i) trong khoảng
        print(f"{edges[k]:.2f}-{edges[k+1]:.2f}  {centers[k]:>7.3f}{cnt[k]:>7d}{int(hits_[k]):>10d}"
              f"{emp:>13.3f}{se:>8.3f}{p_ctr:>10.3f}{p_avg:>9.3f}")
plt.show()