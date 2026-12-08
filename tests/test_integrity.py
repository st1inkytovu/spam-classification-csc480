from spamrobust.integrity import check_leakage, verify_manifest


def test_data_matches_manifest():
    assert verify_manifest() == []


def test_no_leakage():
    assert check_leakage() == []
