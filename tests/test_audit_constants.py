"""Lock test for the pinned auditor phrasing vocabularies."""

from idoneus.core.audit import constants as ac


def test_forbidden_phrases_pinned():
    assert ac.FORBIDDEN_PHRASES == (
        "definitely",
        "guaranteed",
        "best model",
        "fastest",
        "always",
    )


def test_hedge_markers_pinned():
    assert ac.HEDGE_MARKERS == (
        "\u00b1",
        "\u2013",
        "~",
        "estimate",
        "approximately",
        "range",
        "about",
        "up to",
    )


def test_unit_markers_pinned_longest_first():
    assert ac.UNIT_MARKERS == ("tokens/s", "tok/s", "GiB", "GB", "ms", "s")


def test_number_with_unit_regex_matches_magnitudes():
    assert ac.NUMBER_WITH_UNIT.search("20.3 GiB")
    assert ac.NUMBER_WITH_UNIT.search("820ms")
    assert ac.NUMBER_WITH_UNIT.search("10.0s")
    # "tokens" is not a unit marker, so a context count does not trip the rule.
    assert not ac.NUMBER_WITH_UNIT.search("32768 tokens")
    assert not ac.NUMBER_WITH_UNIT.search("batch=4")
