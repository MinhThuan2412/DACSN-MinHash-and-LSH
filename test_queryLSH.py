# test_minhash_lsh.py
import numpy as np
import pytest

from minHash_LSH import (MinHasher, P, build_lsh_index, query_lsh,
                         lsh_candidates)


# helpers
def random_docs(n, size=200, seed=0):
    """n tập băm shingle giả (uint32, đã unique, giá trị < P)."""
    rng = np.random.default_rng(seed)
    return [np.unique(rng.integers(0, P, size=size)).astype(np.uint32)
            for _ in range(n)]


def band_key(sigs, doc, band, r):
    return tuple(sigs[doc, band * r:(band + 1) * r])


# fixtures
K_SMALL = 16

@pytest.fixture
def mh():
    return MinHasher(k=K_SMALL, seed=1)

@pytest.fixture
def docs():
    return random_docs(6)

B, R = 4, 2

@pytest.fixture
def sigs():
    return np.array([
        [1, 2, 3, 4, 5, 6, 7, 8],          # doc 0
        [1, 2, 3, 4, 5, 6, 7, 8],          # doc 1: giống hệt doc 0
        [9, 9, 3, 4, 9, 9, 9, 9],          # doc 2: chỉ trùng doc 0 ở băng 1
        [10, 11, 12, 13, 14, 15, 16, 17],  # doc 3: khác hoàn toàn
    ], dtype=np.uint32)

@pytest.fixture
def index(sigs):
    return build_lsh_index(sigs, B, R)


# signatures
class TestSignatures:
    def test_new_matrix_shape_dtype_and_values(self, mh, docs):
        out = mh.signatures(docs)
        assert out.shape == (6, K_SMALL)
        assert out.dtype == np.uint32
        expected = np.stack([mh.signature(h) for h in docs])
        np.testing.assert_array_equal(out, expected)

    def test_empty_without_sigs(self, mh):
        out = mh.signatures([])
        assert out.shape == (0, K_SMALL)
        assert out.dtype == np.uint32

    def test_extend_appends_new_rows_at_end(self, mh, docs):
        old = mh.signatures(docs[:4])
        ext = mh.signatures(docs[4:], sigs=old)
        assert ext.shape == (6, K_SMALL)
        np.testing.assert_array_equal(ext[:4], old)            # hàng cũ giữ nguyên
        np.testing.assert_array_equal(ext[4], mh.signature(docs[4]))
        np.testing.assert_array_equal(ext[5], mh.signature(docs[5]))

    def test_extend_equals_computing_all_at_once(self, mh, docs):
        full = mh.signatures(docs)
        ext = mh.signatures(docs[3:], sigs=mh.signatures(docs[:3]))
        np.testing.assert_array_equal(full, ext)

    def test_extend_does_not_mutate_input(self, mh, docs):
        old = mh.signatures(docs[:4])
        snapshot = old.copy()
        mh.signatures(docs[4:], sigs=old)
        assert old.shape == (4, K_SMALL)
        np.testing.assert_array_equal(old, snapshot)

    def test_extend_with_no_new_docs_keeps_content(self, mh, docs):
        old = mh.signatures(docs[:4])
        np.testing.assert_array_equal(mh.signatures([], sigs=old), old)

    @pytest.mark.parametrize("bad", [
        np.zeros((2, K_SMALL + 1), dtype=np.uint32),   # sai k
        np.zeros((2, K_SMALL), dtype=np.uint64),       # sai dtype
        np.zeros(K_SMALL, dtype=np.uint32),            # không phải 2 chiều
    ], ids=["k-mismatch", "dtype-mismatch", "not-2d"])
    def test_invalid_sigs_raises(self, mh, docs, bad):
        with pytest.raises(ValueError):
            mh.signatures(docs, sigs=bad)

    def test_empty_shingle_doc_gets_all_P(self, mh, docs):
        empty = np.array([], dtype=np.uint32)
        out = mh.signatures([empty, docs[0]])
        assert np.all(out[0] == P)


# build_lsh_index
class TestBuildLshIndex:
    def test_returns_one_dict_per_band(self, index):
        assert len(index) == B
        assert all(isinstance(buckets, dict) for buckets in index)

    def test_each_doc_in_exactly_one_bucket_per_band(self, index, sigs):
        for buckets in index:
            ids = sorted(d for members in buckets.values() for d in members)
            assert ids == list(range(len(sigs)))

    def test_identical_signatures_share_bucket_in_every_band(self, index, sigs):
        for band in range(B):
            members = index[band][band_key(sigs, 0, band, R)]
            assert {0, 1} <= set(members)

    @pytest.mark.parametrize("band,shared", [(0, False), (1, True),
                                             (2, False), (3, False)])
    def test_partial_match_shares_only_matching_band(self, index, sigs, band, shared):
        members = index[band][band_key(sigs, 0, band, R)]
        assert (2 in members) is shared

    def test_different_doc_never_shares_bucket(self, index, sigs):
        for band in range(B):
            assert index[band][band_key(sigs, 3, band, R)] == [3]

    def test_bucket_key_is_band_slice_bytes(self, index, sigs):
        assert tuple(sigs[2, 2:4]) in index[1]

    def test_unused_trailing_rows_are_ignored(self):
        # b*r = 6 < k = 8: hai cột cuối không tham gia
        s = np.array([[1, 2, 3, 4, 5, 6, 0, 0],
                      [1, 2, 3, 4, 5, 6, 9, 9]], dtype=np.uint32)
        idx = build_lsh_index(s, 3, 2)
        assert len(idx) == 3
        assert all(len(buckets) == 1 for buckets in idx)   # cả 2 doc cùng bucket

    def test_b_times_r_exceeding_k_raises(self, sigs):
        with pytest.raises(ValueError):
            build_lsh_index(sigs, 5, 2)                    # 10 > 8


# query_lsh
class TestQueryLsh:
    def test_finds_itself_and_duplicate(self, index, sigs):
        cands = query_lsh(index, sigs[0], B, R)
        assert isinstance(cands, set)
        assert {0, 1} <= cands

    def test_partial_band_match_is_candidate(self, index, sigs):
        assert 2 in query_lsh(index, sigs[0], B, R)

    def test_no_match_returns_empty_set(self, index):
        q = np.array([100, 101, 102, 103, 104, 105, 106, 107], dtype=np.uint32)
        assert query_lsh(index, q, B, R) == set()

    def test_unrelated_doc_not_returned(self, index, sigs):
        assert 3 not in query_lsh(index, sigs[0], B, R)

    def test_result_has_no_duplicates_across_bands(self, index, sigs):
        # doc 0, 1 trùng ở cả 4 băng nhưng mỗi id chỉ xuất hiện một lần
        assert sorted(query_lsh(index, sigs[0], B, R)) == [0, 1, 2]

    def test_dtype_does_not_affect_hit(self, index, sigs):
    # khóa là tuple các số numpy: so sánh theo giá trị, nên dtype khác vẫn khớp
        q = sigs[0].astype(np.uint64)
        res = query_lsh(index, q, B, R)
        assert 0 in res
        assert res == query_lsh(index, sigs[0], B, R)

    def test_consistent_with_lsh_candidates(self, index, sigs):
        pairs = lsh_candidates(sigs, B, R)
        for i in range(len(sigs)):
            expected = {y if x == i else x for x, y in pairs if i in (x, y)}
            got = query_lsh(index, sigs[i], B, R) - {i}
            assert got == expected, f"lệch ở doc {i}"


# ---------------------------------------------------------------- end-to-end
def test_end_to_end_identical_found_disjoint_not():
    a = np.arange(0, 1000, dtype=np.uint32)
    a_dup = a.copy()
    c = np.arange(100000, 101000, dtype=np.uint32)         # rời nhau hoàn toàn
    mh = MinHasher(k=64, seed=42)
    s = mh.signatures([a, a_dup, c])
    idx = build_lsh_index(s, 16, 4)
    cands = query_lsh(idx, mh.signature(a), 16, 4)
    assert {0, 1} <= cands
    assert 2 not in cands