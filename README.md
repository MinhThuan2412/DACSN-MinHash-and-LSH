# Phát hiện văn bản gần trùng bằng MinHash và LSH

Đồ án cơ sở ngành, Trường Đại học Nha Trang. Mã nguồn và dữ liệu thực nghiệm cho báo cáo: shingling → MinHash → LSH (banding) → kiểm chứng bằng Jaccard chính xác, đánh giá so với vét cạn.

## Cài đặt

Yêu cầu: Python 3.9+, kết nối Internet (lần đầu tải corpus từ Hugging Face).

```bash
git clone https://github.com/MinhThuan2412/DACSN-MinHash-and-LSH.git
cd DACSN-MinHash-and-LSH
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy pandas matplotlib datasets pytest
```

Chạy mọi lệnh từ thư mục chứa các file `.py` (các script import `minHash_LSH`).

## Các file chính

| File | Chức năng |
| --- | --- |
| `minHash_LSH.py` | Thư viện dùng chung: shingling, băm FNV-1a, `MinHasher`, Jaccard ước lượng/chính xác, `lsh_candidates`, `build_lsh_index`, `query_lsh`, chọn `k`, chọn `(b, r)` |
| `downloadCorpus.py` | Tải 10.000 bài BKAINewsCorpus, chuẩn hóa, tạo biến thể làm ground truth |
| `jaccardCheck.py`, `stat.py` | Kiểm chứng sai số của Ĵ (mục 9) |
| `bruteForce.py` | Vét cạn, tạo đáp án chuẩn |
| `lshCheck.py` | Quy trình MinHash + LSH, ghi các cặp ứng viên kèm J thật |
| `statLSH.py` | Đánh giá LSH so với vét cạn: TP/FP/FN, candidate recall/precision |
| `lines.py` | Vẽ đường cong chữ S lý thuyết và thực nghiệm (mục 12) |
| `demo.py`, `mutate.py` | Demo truy vấn và sinh văn bản mẫu (mục 16) |
| `test_minHash.py`, `test_lsh.py`, `test_queryLSH.py` | Kiểm thử đơn vị |

## Kiểm thử

```bash
pytest test_minHash.py test_lsh.py test_queryLSH.py -v
```

## Tái tạo các bảng chính

### Bước 0. Dữ liệu

```bash
python downloadCorpus.py
```

Kết quả trong `./data/`: `corpus_10k.jsonl` (10.000 bài gốc) và `corpus_10k_with_variants.jsonl` (10.000 bài gốc đã chuẩn hóa + 10.000 biến thể, `p` quay vòng trong `[0.02, 0.05, 0.1, 0.2, 0.3, 0.5]`). Seed cố định (`SEED = 47`) nên chạy lại cho cùng kết quả. Bản mẫu `corpus_1k_with_variants.jsonl` (dòng 0–999 là bài gốc, dòng `1000 + i` là biến thể của bài `i`) đã có sẵn trong `./data/`.

### Sai số ước lượng MinHash (k = 128, 1.000 cặp)

Trong `jaccardCheck.py` đặt `IN_FILE = "./data/corpus_10k_with_variants.jsonl"`, `MODE = "word"`, `Q = 3`, `K = 128`, `SEED = 42`, `N_PAIRS = 1000`, rồi:

```bash
python jaccardCheck.py     # ghi ./data/jaccard_check.csv
python stat.py             # in thống kê và hiện 3 biểu đồ (Hình 9.1)
```

`stat.py` đọc `k` từ dòng chú thích của CSV nên không cần sửa tay.

### LSH so với vét cạn (n = 2.000, k = 1.000)

Dùng `corpus_1k_with_variants.jsonl`, `MODE = "word"`, `Q = 3`, `T = 0.55`.

```bash
python bruteForce.py       # ./data/brute_force_1kpairs.csv (khoảng 400 s)
```

Chạy `lshCheck.py` ba lần với `K = 1000` và đổi `B`, `R`, `OUT_FILE` mỗi lần:

| `B`, `R` | `OUT_FILE` |
| --- | --- |
| 125, 8 | `./data/minhash_lsh_1kpairs_b125r8.csv` |
| 100, 10 | `./data/minhash_lsh_1kpairs_b100r10.csv` |
| 200, 5 | `./data/minhash_lsh_1kpairs_b200r5.csv` |

```bash
python lshCheck.py
python statLSH.py          # in ứng viên, TP/FP/FN, recall, precision cho 3 file
```

Bảng 10.1 (θ và P(s) lý thuyết) tính trực tiếp từ `θ = (1/b)^(1/r)` và `P(s) = 1 - (1 - s^r)^b`, không cần chạy dữ liệu.

### Đường cong chữ S (n = 20.000)

Dùng `corpus_10k_with_variants.jsonl`, chạy `lshCheck.py` với `K = 1000` cho ba cấu hình như trên, đặt `OUT_FILE` là `./data/minhash_lsh_10kpairs_b125r8.csv`, `..._b100r10.csv`, `..._b200r5.csv`. Sau đó:

```bash
python lines.py            # tính J của 10.000 cặp (cache ./data/exact_j_10kpairs.npy) và vẽ hình
```

`lines.py` chỉ giữ các ứng viên dạng `(i, n+i)`. Bảng 12.2 (TN ± SE và LT(TB) theo 20 khoảng J) chưa có script riêng; dữ liệu đầu vào là `J` trong file cache `.npy` và vector `hit` do `read_candidates` trả về.

### Mở rộng lên 20.000 văn bản

1. Trong `bruteForce.py` đặt `IN_FILE = "./data/corpus_10k_with_variants.jsonl"` và `OUT_FILE = "./data/brute_force_10kpairs.csv"`. Vét cạn mất khoảng 11 giờ.
2. Chạy `lshCheck.py` với `IN_FILE` như trên và ba cấu hình `(b, r)` ở trên (ghi ra các file `10kpairs`). Thời gian từng giai đoạn được in ra màn hình (Bảng 13.1).
3. Trong `statLSH.py` đổi `BRUTE_FILE` và `LSH_FILE` sang các file `10kpairs`, rồi chạy `python statLSH.py` (Bảng 13.2).

Khi `K = 1000`, mảng tạm trong `MinHasher.signature` khoảng 160 MB; nếu thiếu RAM, giảm `chunk`.

### Ảnh hưởng của k

Dùng cùng dữ liệu 20.000 văn bản, chạy `lshCheck.py` với:

| Bảng | `K` | `(B, R)` |
| --- | --- | --- |
| 14.1 | 128, 256, 512, 1000 | (16, 8), (32, 8), (64, 8), (125, 8) |
| 14.2 | 128, 256, 512, 1000 | (32, 4) trong mọi lần chạy |

Đặt `OUT_FILE` khác nhau cho từng lần chạy, rồi đánh giá bằng `statLSH.py`. Thời gian MinHash đọc từ dòng `MinHash xong` khi chạy `lshCheck.py`.

## Chạy demo

Demo tìm trong `corpus_10k.jsonl` (10.000 bài gốc, không có biến thể) các bài có J ≥ t với một file `.txt` bất kỳ.

```bash
mkdir -p demo
python demo.py ./demo/bai1.txt           # truy vấn
python demo.py ./demo/bai1.txt --force   # thêm vét cạn để đối chiếu recall và thời gian
```

Lần chạy đầu tính chữ ký cho 10.000 bài (khoảng 2 phút với k = 1.000) và lưu vào `./demo/sigs_cache.npy`; các lần sau đọc cache. Dùng `--rebuild` để tính lại, nhất là khi đổi `-k`, `--mode`, `-q` hoặc `--seed`, vì cache không tự phát hiện việc đổi tham số.

Tham số dòng lệnh (mặc định theo báo cáo): `--mode word`, `-q 3`, `-k 1000`, `-b 125`, `-r 8`, `--t 0.55`, `--seed 42`, `--top 10`. Cần `b * r <= k`.

Kết quả in ra gồm số ứng viên LSH, các bài có J ≥ t (id, J chính xác, Ĵ, 100 ký tự đầu) và thời gian truy vấn.

### Văn bản mẫu

| Mẫu | Cách tạo |
| --- | --- |
| `bai1.txt` | Copy nguyên văn một bài trong `corpus_10k.jsonl` (trùng hoàn toàn) |
| `bai2.txt` | Một bài trong BKAINewsCorpus nhưng không nằm trong 10.000 bài đã lấy (không trùng) |
| `bai3.txt` | Một bài trong corpus, cắt bỏ khoảng một nửa |
| `bai4.txt` | Sinh bằng `mutate.py` với `p = 0.1` (gần ngưỡng) |
| `bai5.txt` | Sinh bằng `mutate.py` với `p = 0.01` (rất gần) |

`mutate.py` chọn ngẫu nhiên một bài trong `corpus_10k.jsonl` theo `SEED`, biến đổi với tỉ lệ `p` (đối số thứ hai của `mutate(...)`) và ghi ra `TEXT`. Mỗi lần chạy: sửa `SEED`, `p` và `TEXT` rồi chạy `python mutate.py`; số thứ tự bài gốc được in ra màn hình để đối chiếu với kết quả demo. Các seed đã dùng được ghi trong comment đầu file.

## Lưu ý

- `bruteForce.py` và `lshCheck.py` phải dùng cùng `MODE`, `Q`, `T`, cùng file corpus, và cùng định dạng cột `pair`, thì `statLSH.py` mới so sánh được.
- `lshCheck.py` ghi toàn bộ cặp ứng viên kèm J thật; việc lọc `J >= t` làm ở `statLSH.py`.
- FN chỉ do LSH bỏ lỡ (không khôi phục được ở bước kiểm chứng); FP của ứng viên là các cặp `J < t`, được loại ở bước kiểm chứng.