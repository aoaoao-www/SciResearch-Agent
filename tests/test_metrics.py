from eval.metrics import calibration_curve, citation_precision_recall, mean


def test_citation_pr_basic():
    p, r = citation_precision_recall({"a", "b", "c"}, {"a", "b"})
    assert r == 1.0  # both expected docs cited
    assert round(p, 3) == round(2 / 3, 3)  # one of three cited docs is spurious


def test_citation_pr_no_expected_is_none():
    # insufficient-evidence questions have no expected evidence -> metric not meaningful
    assert citation_precision_recall({"a"}, set()) == (None, None)


def test_citation_pr_no_citations():
    p, r = citation_precision_recall(set(), {"a", "b"})
    assert p == 0.0 and r == 0.0


def test_mean_ignores_none():
    assert mean([1.0, None, 3.0]) == 2.0
    assert mean([None]) == 0.0


def test_calibration_curve_buckets():
    pairs = [(0.1, 0.0), (0.15, 0.0), (0.9, 1.0), (0.95, 1.0)]
    curve = calibration_curve(pairs, n_bins=5)
    assert len(curve) == 5
    # low-confidence bin: low accuracy; high-confidence bin: high accuracy
    assert curve[0]["n"] == 2 and curve[0]["accuracy"] == 0.0
    assert curve[4]["n"] == 2 and curve[4]["accuracy"] == 1.0
