from mlcore.plates.combine import FrameReading, combine
from mlcore.plates.formats import display, fix_confusions, normalise, plausibility, split_year


def _r(text, conf, area=1000):
    return FrameReading(text, tuple([conf] * len(text)), area)


def test_normalise_strips_separators_and_province_words():
    assert normalise("lea-1234 PUNJAB") == "LEA1234"
    assert normalise("ICT  AB 123") == "AB123"
    assert normalise("ابc-12") == "C12"


def test_split_year_variants():
    assert split_year("LEM16A6660") == ("LEMA6660", "16")
    assert split_year("LEA123407") == ("LEA1234", "07")
    assert split_year("07LEA1234") == ("LEA1234", "07")
    assert split_year("ABC123") == ("ABC123", None)


def test_fix_confusions_is_positional():
    assert fix_confusions("1EA12O4") == "IEA1204"
    assert fix_confusions("LEB8888") == "LEB8888"


def test_plausibility_scores():
    assert plausibility("LEA1234") == 1.0
    assert plausibility("A1B2C3") == 0.5
    assert plausibility("ABCDEFG") == 0.0


def test_display_hyphenates_standard_plates():
    assert display("LEA1234") == "LEA-1234"
    assert display("A1B2") == "A1B2"


def test_combine_majority_beats_single_confident_misread():
    out = combine([_r("LEA1234", 0.7)] * 3 + [_r("LEA1284", 0.9)])
    assert out.text == "LEA1234"
    assert out.frames_read == 3


def test_combine_empty_returns_unread():
    out = combine([])
    assert out.text == ""
    assert out.best_index is None


def test_combine_year_kept_separately():
    out = combine([_r("LEM16A6660", 0.8), _r("LEMA6660", 0.8)])
    assert out.text == "LEMA6660"
    assert out.year == "16"
    assert out.frames_read == 2


def test_split_year_two_row_without_suffix():
    assert split_year("LED138531", "two_row") == ("LED8531", "13")
    assert split_year("LEM16A6660", "two_row") == ("LEMA6660", "16")


def test_split_year_one_row_trailing():
    assert split_year("LEA123407", "one_row") == ("LEA1234", "07")


def test_combine_two_row_layout():
    rs = [FrameReading("LED138531", (0.8,) * 9, 1000, "two_row") for _ in range(2)]
    out = combine(rs)
    assert out.text == "LED8531"
    assert out.year == "13"


def test_fix_confusions_leaves_valid_plates_alone():
    assert fix_confusions("LES123") == "LES123"
    assert fix_confusions("LEB123") == "LEB123"
    assert fix_confusions("1EA12O4") == "IEA1204"


def test_split_year_two_row_short_serial_is_not_split():
    assert split_year("LEMA6660", "two_row") == ("LEMA6660", None)


def test_combine_enforces_length_bounds():
    assert combine([_r("A", 0.9)]).text == ""
    out = combine([_r("ABCD1234567", 0.99), _r("LEA1234", 0.5)])
    assert out.text == "LEA1234"


def test_non_ascii_digits_never_pass_as_plate_digits():
    # "١٢٣٤" are Arabic-Indic digits: str.isdigit() and a Unicode \d accept
    # them, but a plate core is ASCII A-Z0-9 only.
    arabic = "LEA١٢٣٤"
    assert plausibility(arabic) == 0.0
    assert display(arabic) == arabic
    assert fix_confusions("LE0١٢٣٤") == "LE0١٢٣٤"
    assert split_year("LEA١٢٣٤٠٧") == ("LEA١٢٣٤٠٧", None)
    assert split_year("٠٧LEA1234") == ("٠٧LEA1234", None)
