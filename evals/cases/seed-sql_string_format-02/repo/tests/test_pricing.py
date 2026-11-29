from shop import pricing


def test_line_total():
    assert pricing.line_total(2.5, 4) == 10.0
