"""Task 7: the P-LPCD fetcher, the plate-text rebuild, the plate-disjoint split
and the threshold rule used to measure the plate reader on Pakistani plates.

No test here touches the network, the real dataset or the ONNX models: the
fetcher is exercised against an in-memory zip, and the text rebuild against
three hand-checked P-LPCD label files copied as tiny fixtures (labels only --
the dataset's images are never committed).
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import struct
import zipfile
import zlib
from pathlib import Path

import pytest

from tools import fetch_plpcd

FIXTURES = Path(__file__).parent / "fixtures" / "plpcd"


# --------------------------------------------------------------------------- #
# fetch_plpcd: central directory + range reads, against an in-memory zip
# --------------------------------------------------------------------------- #

class BytesSource:
    """A ``fetch_plpcd`` byte source over an in-memory archive; records reads."""

    def __init__(self, blob: bytes) -> None:
        self.blob = blob
        self.size = len(blob)
        self.reads: list[tuple[int, int]] = []

    def read(self, start: int, length: int) -> bytes:
        assert 0 <= start and start + length <= self.size, (start, length)
        self.reads.append((start, length))
        return self.blob[start:start + length]


def _zip(members: dict[str, bytes], *, stored: tuple[str, ...] = ()) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data, compress_type=(
                zipfile.ZIP_STORED if name in stored else zipfile.ZIP_DEFLATED))
    return buf.getvalue()


PR = "P-LPCD/PR-LPCD"


def _plpcd_like() -> dict[str, bytes]:
    return {
        "P-LPCD/dataset_info/ReadMe.txt": b"info",
        f"{PR}/images/train/lp_0001.jpg": b"\xff\xd8 one " * 50,
        f"{PR}/labels/train/lp_0001.txt": b"11 0.4 0.4 0.1 0.2\n",
        # A large unrelated member between the wanted ones: the fetcher must
        # not download it just to keep one contiguous range.
        "P-LPCD/PS-LPCD/images/train/lp_back_000001.jpg": random.Random(7).randbytes(1_500_000),
        f"{PR}/images/val/lp_0002.jpg": b"\xff\xd8 two " * 50,
        f"{PR}/labels/val/lp_0002.txt": b"4 0.5 0.4 0.1 0.2\n",
        # Real-image copies under PS-LPCD and anything not matching the strict
        # PR-LPCD name pattern are ignored.
        "P-LPCD/PS-LPCD/images/test_1/lp_0003.jpg": b"copy",
        f"{PR}/images/train/../../../evil.jpg": b"nope",
        f"{PR}/images/train/lp_0004.png": b"nope",
    }


def test_fetch_extracts_only_pr_lpcd_members(tmp_path):
    members = _plpcd_like()
    source = BytesSource(_zip(members, stored=(f"{PR}/images/val/lp_0002.jpg",)))

    summary = fetch_plpcd.fetch_plpcd(tmp_path, source=source, max_gap=4096)

    assert sorted(p.name for p in (tmp_path / "images").iterdir()) == ["lp_0001.jpg", "lp_0002.jpg"]
    assert sorted(p.name for p in (tmp_path / "labels").iterdir()) == ["lp_0001.txt", "lp_0002.txt"]
    assert (tmp_path / "images" / "lp_0001.jpg").read_bytes() == members[f"{PR}/images/train/lp_0001.jpg"]
    assert (tmp_path / "images" / "lp_0002.jpg").read_bytes() == members[f"{PR}/images/val/lp_0002.jpg"]
    assert (tmp_path / "labels" / "lp_0002.txt").read_bytes() == members[f"{PR}/labels/val/lp_0002.txt"]
    assert json.loads((tmp_path / "shipped_split.json").read_text()) == {
        "lp_0001": "train", "lp_0002": "val"}
    assert summary["written"] == 4 and summary["skipped"] == 0
    assert not (tmp_path.parent / "evil.jpg").exists()
    # The 1.5 MB (incompressible) unrelated member was never downloaded.
    assert sum(length for _, length in source.reads) < 1_000_000


def test_fetch_is_idempotent_and_refetches_a_damaged_file(tmp_path):
    blob = _zip(_plpcd_like())
    fetch_plpcd.fetch_plpcd(tmp_path, source=BytesSource(blob))
    (tmp_path / "labels" / "lp_0001.txt").write_bytes(b"tampered")

    again = BytesSource(blob)
    summary = fetch_plpcd.fetch_plpcd(tmp_path, source=again)

    assert summary == {"members": 4, "written": 1, "skipped": 3}
    assert (tmp_path / "labels" / "lp_0001.txt").read_bytes() == b"11 0.4 0.4 0.1 0.2\n"


def test_fetch_rejects_a_member_whose_crc_does_not_match(tmp_path):
    members = {f"{PR}/labels/train/lp_0001.txt": b"11 0.4 0.4 0.1 0.2\n"}
    blob = bytearray(_zip(members, stored=tuple(members)))
    at = blob.index(b"11 0.4")
    blob[at] = ord("9")   # corrupt the stored payload, not the headers

    with pytest.raises(fetch_plpcd.FetchError, match="CRC"):
        fetch_plpcd.fetch_plpcd(tmp_path, source=BytesSource(bytes(blob)))
    assert not (tmp_path / "labels" / "lp_0001.txt").exists()


def test_central_directory_reads_zip64_end_records(monkeypatch):
    # P-LPCD has ~84k members: its end-of-central-directory record holds
    # 0xFFFF and the real count/offset live in the zip64 records.
    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 2)
    blob = bytearray(_zip(_plpcd_like()))
    eocd = blob.rindex(b"PK\x05\x06")
    struct.pack_into("<HHII", blob, eocd + 8, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF)

    entries = fetch_plpcd.read_central_directory(BytesSource(bytes(blob)))

    assert len(entries) == len(_plpcd_like())
    one = next(e for e in entries if e.name.endswith("train/lp_0001.jpg"))
    assert one.crc32 == zlib.crc32(_plpcd_like()[one.name])


def test_merged_ranges_are_capped_in_size(tmp_path):
    # Close members are fetched in one range, but never more than max_span
    # bytes at once (a dense archive must not become one huge request).
    members = {f"{PR}/labels/train/lp_{i:04d}.txt": random.Random(i).randbytes(3000)
               for i in range(1, 9)}
    source = BytesSource(_zip(members, stored=tuple(members)))
    fetch_plpcd.fetch_plpcd(tmp_path, source=source, max_gap=1 << 20, max_span=8000)
    assert len(list((tmp_path / "labels").iterdir())) == 8
    data_reads = source.reads[2:]          # after the tail and the central directory
    assert len(data_reads) >= 3 and max(length for _, length in data_reads) <= 8000 + 4096


def test_spans_split_at_the_default_64_mb_cap():
    entry = lambda offset: fetch_plpcd.ZipEntry("x", 0, 0, 0, 10 << 20, 10 << 20, offset, 0)
    entries = [entry(i * (11 << 20)) for i in range(12)]          # 12 x 10 MB, packed
    groups = list(fetch_plpcd._spans(entries, max_gap=1 << 20))
    assert len(groups) > 1
    for group in groups:
        span = fetch_plpcd._member_end(group[-1]) - group[0].header_offset
        assert span <= fetch_plpcd.MAX_SPAN_BYTES or len(group) == 1


def test_truncated_zip64_extra_is_a_fetch_error():
    # A member claiming zip64 sizes whose extra field holds too few values.
    extra = struct.pack("<HHQ", 0x0001, 8, 123)
    with pytest.raises(fetch_plpcd.FetchError, match="zip64"):
        fetch_plpcd._zip64_extra(extra, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)


def test_ssl_context_never_disables_verification():
    import ssl
    ctx = fetch_plpcd.ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname


# --------------------------------------------------------------------------- #
# Plate text from P-LPCD character boxes
# --------------------------------------------------------------------------- #

from mlcore.training import plates_eval as pe  # noqa: E402

# Three label files copied verbatim from P-LPCD's PR-LPCD (labels only), each
# checked by eye against its photo.  aspect = image height / width.
HAND_CHECKED = {
    # "LED · 13 / 8531": small year top-right, plate tilted about -19 degrees.
    "lp_0001.txt": (480 / 500, "LED8531", "13"),
    # "PUNJAB / LEM 16-over-A / 6660": small year stacked over a small series
    # letter (the PUNJAB box is ignored) -- the plan's own worked example.
    "lp_0011.txt": (485 / 500, "LEMA6660", "16"),
    # "LEA · 16 / 8674 A": full-size year on row 1, its series letter level
    # with row 2 -- same column, same convention as lp_0011: after the letters.
    "lp_0026.txt": (234 / 500, "LEAA8674", "16"),
}


@pytest.mark.parametrize("name", sorted(HAND_CHECKED))
def test_rebuild_text_from_hand_checked_labels(name):
    aspect, core, year = HAND_CHECKED[name]
    boxes = pe.parse_label((FIXTURES / name).read_text())

    plate = pe.rebuild_text(boxes, aspect=aspect)

    assert (plate.core, plate.year, plate.rows) == (core, year, 2)


def _layout(rows, *, angle=0.0, small=(), aspect=1.0):
    """Synthetic label lines: *rows* of characters laid out left to right.

    Characters whose (row, index) is in *small* get a 0.6x box; the whole
    layout is then rotated by *angle* degrees about the centre (in pixels).
    """
    import math
    chars = pe.CLASS_CHARS
    lines = []
    t = math.radians(angle)
    for r, text in enumerate(rows):
        for i, ch in enumerate(text):
            h = 0.12 if (r, i) in small else 0.20
            w = h * 0.5
            x, y = 0.12 + 0.095 * i, 0.35 + 0.27 * r - (0.04 if (r, i) in small else 0.0)
            px, py = x - 0.5, (y - 0.5)
            rx, ry = px * math.cos(t) - py * math.sin(t), px * math.sin(t) + py * math.cos(t)
            bw = abs(w * math.cos(t)) + abs(h * math.sin(t))
            bh = abs(w * math.sin(t)) + abs(h * math.cos(t))
            lines.append(f"{chars.index(ch)} {rx + 0.5:.5f} {(ry + 0.5) / aspect:.5f} "
                         f"{bw:.5f} {bh / aspect:.5f}")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("angle", [-30.0, -12.0, 0.0, 17.0, 32.0])
def test_rebuild_text_survives_rotation(angle):
    # LEB with a small "18" after it; 2600 below.
    text = _layout(["LEB18", "2600"], angle=angle, small={(0, 3), (0, 4)})
    plate = pe.rebuild_text(pe.parse_label(text))
    assert (plate.core, plate.year, plate.rows) == ("LEB2600", "18", 2)


def test_rebuild_text_one_row_ignores_the_province_box():
    text = _layout(["ACP515"]) + "36 0.5 0.1 0.4 0.1\n"
    plate = pe.rebuild_text(pe.parse_label(text))
    assert (plate.core, plate.year, plate.rows) == ("ACP515", None, 1)


def test_rebuild_text_one_row_small_trailing_year():
    text = _layout(["LEV312611"], small={(0, 7), (0, 8)})
    plate = pe.rebuild_text(pe.parse_label(text))
    assert (plate.core, plate.year, plate.rows) == ("LEV3126", "11", 1)


@pytest.mark.parametrize("rows, small", [
    (["LXE", "S594"], ()),                          # letter inside the digit row
    (["LEV144", "7601"], {(0, 3), (0, 4), (0, 5)}), # three small year digits
    (["LEQ1", "593"], ()),                          # one-digit "year"
    (["LEL13", "32078"], ()),                        # five main digits
    (["L8EC", "5847"], ()),                          # digit inside the letters
])
def test_rebuild_text_rejects_irregular_labels(rows, small):
    with pytest.raises(pe.IrregularLabel):
        pe.rebuild_text(pe.parse_label(_layout(rows, small=small)))


def test_rebuild_text_rejects_too_few_characters():
    with pytest.raises(pe.IrregularLabel):
        pe.rebuild_text(pe.parse_label("11 0.4 0.4 0.1 0.2\n36 0.5 0.1 0.4 0.1\n"))


def test_parse_label_skips_malformed_lines():
    boxes = pe.parse_label("11 0.4 0.4 0.1 0.2\nnot a box\n99 0.1 0.1 0.1 0.1\n4 0.5 nan 0.1 0.2\n\n")
    assert [b.cls for b in boxes] == [11]


# --------------------------------------------------------------------------- #
# Plate-disjoint split
# --------------------------------------------------------------------------- #

def _rec(file, text, year=None):
    return {"file": file, "sha256": f"{abs(hash(file)):064x}"[-64:], "text": text, "year": year}


def _synthetic_records():
    recs = [_rec("a1.jpg", "LED8531", "13"), _rec("a2.jpg", "LED8531", "13"),
            _rec("a3.jpg", "LED8531", None),
            _rec("b1.jpg", "LED8581", "13")]          # one edit from LED8531: same group
    letters = "ABCDFGHJKMNPRSTVWXYZ"
    for i, ch in enumerate(letters):
        recs.append(_rec(f"c{i:02d}.jpg", f"{ch}{ch}Q{1000 + 371 * i}"))
    return recs


def test_split_is_plate_disjoint_deterministic_and_complete():
    recs = _synthetic_records()

    split = pe.make_split(recs, test_fraction=0.30, seed=7)
    again = pe.make_split(list(reversed(recs)), test_fraction=0.30, seed=7)

    assert split["test"] == again["test"] and split["trainable"] == again["trainable"]
    files = [r["file"] for r in split["test"] + split["trainable"]]
    assert sorted(files) == sorted(r["file"] for r in recs)
    test_texts = {r["text"] for r in split["test"]}
    train_texts = {r["text"] for r in split["trainable"]}
    assert not test_texts & train_texts
    assert all(pe.levenshtein(a, b) > 1 for a in test_texts for b in train_texts)
    side = {r["file"]: name for name in ("test", "trainable") for r in split[name]}
    assert len({side[f] for f in ("a1.jpg", "a2.jpg", "a3.jpg", "b1.jpg")}) == 1
    # 21 plate groups (LED8531 + LED8581 merged, 20 others) -> round(0.3 * 21) = 6 in test.
    assert len(pe.plate_groups([r["text"] for r in recs])) == 21
    groups_in_test = pe.plate_groups(sorted(test_texts))
    assert len(groups_in_test) == 6


def test_committed_plpcd_split_is_plate_disjoint():
    data = json.loads(pe.SPLIT_PATH.read_text())
    test, trainable = data["test"], data["trainable"]
    assert test and trainable
    for rec in test + trainable:
        assert set(rec) == {"file", "sha256", "text", "year"}
        assert len(rec["sha256"]) == 64 and int(rec["sha256"], 16) >= 0
        assert pe.CORE_PATTERN.fullmatch(rec["text"]), rec["file"]
        assert rec["year"] is None or (len(rec["year"]) == 2 and rec["year"].isdigit())
    files = [r["file"] for r in test + trainable + data["excluded"]]
    assert len(files) == len(set(files))
    test_texts = {r["text"] for r in test}
    train_texts = {r["text"] for r in trainable}
    assert not test_texts & train_texts
    assert all(pe.levenshtein(a, b) > 1 for a in test_texts for b in train_texts)
    assert data["counts"]["test_images"] == len(test)
    assert data["counts"]["test_plates"] == len(test_texts)
    share = len(pe.plate_groups(sorted(test_texts))) / len(
        pe.plate_groups(sorted(test_texts | train_texts)))
    assert 0.25 <= share <= 0.35


#: sha256 of the sorted test-split file names, one per line.  The test split
#: is frozen: changing its membership invalidates every number measured on
#: it (README, "Plate reading measured on Pakistani plates").
TEST_MEMBERSHIP_SHA256 = "b8b79ffd03c80a6fbda96b53e229fd94cb07f55755c09c168f5eb8a87d8023cf"


def test_test_split_membership_is_frozen():
    names = sorted(r["file"] for r in json.loads(pe.SPLIT_PATH.read_text())["test"])
    assert len(names) == 176
    assert hashlib.sha256("\n".join(names).encode()).hexdigest() == TEST_MEMBERSHIP_SHA256


def _split_doc(test_files, sha="0" * 64):
    return {"note": "synthetic",
            "test": [{"file": f, "sha256": sha, "text": "LED8531", "year": None}
                     for f in test_files],
            "trainable": [], "excluded": []}


def test_save_split_refuses_to_change_test_membership(tmp_path):
    path = tmp_path / "plpcd_split.json"
    assert pe.save_split(_split_doc(["a.jpg", "b.jpg"]), path) == path      # new file
    assert pe.save_split(_split_doc(["b.jpg", "a.jpg"]), path) == path      # same members
    with pytest.raises(pe.SplitChangeError, match="--force-new-split"):
        pe.save_split(_split_doc(["a.jpg", "c.jpg"]), path)
    assert {r["file"] for r in json.loads(path.read_text())["test"]} == {"a.jpg", "b.jpg"}


def test_forced_new_split_goes_to_a_new_file_by_default(tmp_path):
    path = tmp_path / "plpcd_split.json"
    pe.save_split(_split_doc(["a.jpg", "b.jpg"]), path)

    written = pe.save_split(_split_doc(["a.jpg", "c.jpg"]), path, force_new=True)

    assert written == tmp_path / "plpcd_split.new.json"
    assert {r["file"] for r in json.loads(path.read_text())["test"]} == {"a.jpg", "b.jpg"}
    assert {r["file"] for r in json.loads(written.read_text())["test"]} == {"a.jpg", "c.jpg"}
    other = tmp_path / "chosen.json"
    assert pe.save_split(_split_doc(["c.jpg"]), path, force_new=True, out=other) == other


def test_test_split_sha256s_lists_every_test_image():
    hashes = pe.test_split_sha256s()
    data = json.loads(pe.SPLIT_PATH.read_text())
    assert hashes == frozenset(r["sha256"] for r in data["test"])
    assert len(hashes) == 176


def test_assert_disjoint_from_test_catches_copies_of_test_images(tmp_path):
    # PS-LPCD's images/test_150, test_500 and test_650 folders are
    # byte-identical copies of the real PR-LPCD photos: a training set built
    # from PS-LPCD must be checked file by file against the test split.
    leaked = tmp_path / "ps" / "test_650" / "lp_0001.jpg"
    leaked.parent.mkdir(parents=True)
    leaked.write_bytes(b"a real test photo")
    fine = tmp_path / "ps" / "train" / "lp_synth_1.jpg"
    fine.parent.mkdir(parents=True)
    fine.write_bytes(b"a synthetic plate")
    split = tmp_path / "split.json"
    split.write_text(json.dumps(_split_doc(
        ["lp_0001.jpg"], sha=hashlib.sha256(b"a real test photo").hexdigest())))

    assert pe.assert_disjoint_from_test([fine], split_path=split) == 1
    with pytest.raises(pe.SplitLeakError, match="lp_0001.jpg"):
        pe.assert_disjoint_from_test([fine, leaked], split_path=split)
    with pytest.raises(pe.SplitLeakError):               # directories are walked
        pe.assert_disjoint_from_test([tmp_path / "ps"], split_path=split)


# --------------------------------------------------------------------------- #
# Metrics and the threshold rule
# --------------------------------------------------------------------------- #

def test_levenshtein_and_character_accuracy():
    assert pe.levenshtein("LEM6660", "LEMA6660") == 1
    assert pe.levenshtein("", "LED8531") == 7
    assert pe.levenshtein("LED8531", "LED8531") == 0
    acc = pe.character_accuracy([("LED8531", "LED8531"), ("LEM6660", "LEMA6660")])
    assert acc == pytest.approx(1 - 1 / 15)
    # Insertions past the truth length cannot push accuracy below zero.
    assert pe.character_accuracy([("ABCDEFGHIJ", "A1")]) == 0.0


def _scored(spec):
    """``[(confidence, correct?), ...]`` -> ScoredRead rows (None: unreadable)."""
    rows = []
    for i, (conf, ok) in enumerate(spec):
        truth = f"LE{chr(65 + i % 26)}{1000 + i}"
        if conf is None:
            rows.append(pe.ScoredRead(truth=truth, text="", confidence=0.0))
        else:
            rows.append(pe.ScoredRead(truth=truth, text=truth if ok else truth + "X",
                                      confidence=conf))
    return rows


def test_status_table_counts_read_uncertain_unreadable():
    rows = _scored([(0.95, True), (0.75, False), (0.55, True), (None, None)])
    table = pe.status_table(rows, thresholds=(0.5, 0.7, 0.9))
    assert table[0.7] == {"read": 2, "uncertain": 1, "unreadable": 1,
                          "read_correct": 1, "read_precision": 0.5}
    assert table[0.9]["read"] == 1 and table[0.9]["read_precision"] == 1.0
    assert table[0.5]["read"] == 3 and table[0.5]["unreadable"] == 1


def test_threshold_rule_picks_lowest_threshold_reaching_090_precision():
    rows = _scored([(0.95, True)] * 10 + [(0.85, True)] * 4 + [(0.85, False)]
                   + [(0.75, True)] * 2 + [(0.75, False)] * 3
                   + [(0.65, True)] + [(0.65, False)] * 4
                   + [(0.55, False)] * 5 + [(None, None)] * 3)
    # precision: 0.9 -> 1.0, 0.8 -> 14/15, 0.7 -> 16/20, 0.6 -> 17/25, 0.5 -> 17/30
    choice = pe.select_threshold(pe.status_table(rows))
    assert (choice.threshold, choice.provisional) == (0.8, False)


def test_threshold_rule_accepts_exactly_090():
    rows = _scored([(0.65, True)] * 9 + [(0.65, False)] + [(0.55, False)])
    choice = pe.select_threshold(pe.status_table(rows))
    assert (choice.threshold, choice.provisional) == (0.6, False)


def test_threshold_rule_falls_back_to_the_best_precision_when_none_reaches_090():
    # Coordinator ruling R16: no threshold at 0.90 -> the highest measured
    # `read` precision, marked provisional (the 0.90 target was not met).
    rows = _scored([(0.95, True)] * 8 + [(0.95, False)] * 2 + [(0.85, False)] * 2
                   + [(0.6, True)])
    # precision: 0.9 -> 8/10, 0.8 -> 8/12, 0.7 -> 8/12, 0.6 -> 9/13, 0.5 -> 9/13
    choice = pe.select_threshold(pe.status_table(rows))
    assert (choice.threshold, choice.provisional) == (0.9, True)
    assert choice.read_precision == pytest.approx(0.8)


def test_threshold_rule_best_precision_tie_takes_the_lowest_threshold():
    # Same precision, more plates read: the lower threshold wins the tie.
    rows = _scored([(0.95, True), (0.95, False)] * 5 + [(0.6, False)] * 4)
    choice = pe.select_threshold(pe.status_table(rows))
    assert (choice.threshold, choice.provisional) == (0.7, True)


def test_threshold_rule_ignores_thresholds_with_no_reads():
    rows = _scored([(0.55, True), (0.55, False)])
    choice = pe.select_threshold(pe.status_table(rows))
    assert (choice.threshold, choice.provisional, choice.read_precision) == (0.3, True, 0.5)


def test_threshold_rule_without_any_reading_takes_the_highest_threshold():
    choice = pe.select_threshold(pe.status_table(_scored([(None, None)] * 3)))
    assert (choice.threshold, choice.provisional, choice.read_precision) == (0.99, True, None)


def test_threshold_candidates_span_the_admin_range():
    # Ruling R18: the rule runs over the whole range an admin can set.
    from mlcore.config import PLATE_CONFIDENCE_MAX, PLATE_CONFIDENCE_MIN
    assert pe.THRESHOLDS[0] == PLATE_CONFIDENCE_MIN and pe.THRESHOLDS[-1] == PLATE_CONFIDENCE_MAX
    assert {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99} <= set(pe.THRESHOLDS)
    assert list(pe.THRESHOLDS) == sorted(set(pe.THRESHOLDS))


def test_threshold_rule_reaches_into_the_top_of_the_range():
    rows = _scored([(0.995, True)] * 9 + [(0.995, False)] + [(0.98, False)] * 2
                   + [(0.85, True)] * 3 + [(0.85, False)] * 3)
    # precision: 0.99 -> 9/10, 0.97 -> 9/12, 0.9 -> 9/12, 0.8 -> 12/18
    choice = pe.select_threshold(pe.status_table(rows))
    assert (choice.threshold, choice.provisional) == (0.99, False)
    assert choice.read_precision == pytest.approx(0.9)


def test_summary_keys_keep_two_decimals():
    keys = list(pe.summarise(_scored([(0.96, True), (0.5, False)]))["by_threshold"])
    assert keys == [f"{t:.2f}" for t in pe.THRESHOLDS] and "0.95" in keys and "0.97" in keys


def test_each_run_writes_its_own_report(tmp_path):
    import datetime as dt
    first = pe.default_report_path(tmp_path, dt.datetime(2026, 12, 1, 8, 15, 3))
    second = pe.default_report_path(tmp_path, dt.datetime(2026, 12, 1, 9, 2, 44))
    assert first == tmp_path / "eval_2026-12-01T081503.json"
    assert first != second


# --------------------------------------------------------------------------- #
# Scoring a crop goes through the product's own text rules
# --------------------------------------------------------------------------- #

class FakeOCR:
    def __init__(self, text, confidences):
        self.reading = (text, tuple(confidences))
        self.calls = 0

    def read_many(self, crops):
        self.calls += 1
        return [self.reading for _ in crops]


def test_read_crop_uses_the_pipeline_layout_and_text_rules():
    import numpy as np
    ocr = FakeOCR("LED138531", [0.9] * 9)
    square = np.zeros((48, 50, 3), np.uint8)      # h/w 0.96 -> two_row
    wide = np.zeros((20, 50, 3), np.uint8)        # h/w 0.40 -> one_row

    two = pe.read_crop(ocr, square)
    one = pe.read_crop(ocr, wide)

    assert (two.text, two.year, two.layout) == ("LED8531", "13", "two_row")
    assert two.confidence == pytest.approx(0.9)          # standard plate: weight 1.0
    assert (one.text, one.year, one.layout) == ("LED1385", "31", "one_row")
    assert two.ms >= 0.0 and ocr.calls == 2


def test_read_crop_reports_unreadable_as_empty_text():
    import numpy as np
    read = pe.read_crop(FakeOCR("", []), np.zeros((48, 50, 3), np.uint8))
    assert (read.text, read.year, read.confidence) == ("", None, 0.0)


# --------------------------------------------------------------------------- #
# Plate-detector matching
# --------------------------------------------------------------------------- #

def test_detection_matching_counts_tp_fp_fn_at_iou_050():
    truth = [(10, 10, 50, 30), (100, 100, 140, 120)]
    preds = [(12, 11, 50, 31, 0.9),       # matches the first plate
             (11, 10, 49, 30, 0.8),       # duplicate of the same plate -> FP
             (300, 300, 340, 320, 0.7)]   # nothing there -> FP
    assert pe.match_detections(truth, preds, iou=0.5) == (1, 2, 1)
    assert pe.match_detections([], preds[:1]) == (0, 1, 0)
    assert pe.match_detections(truth, []) == (0, 0, 2)


def test_yolo_plate_boxes_accept_boxes_and_polygons():
    text = "0 0.5 0.5 0.2 0.1\n0 0.1 0.1 0.3 0.1 0.3 0.2 0.1 0.2\n1 0.5 0.5 0.1 0.1\nbad\n"
    boxes = pe.yolo_plate_boxes(text, width=200, height=100, plate_class=0)
    assert boxes == [pytest.approx((80, 45, 120, 55)), pytest.approx((20, 10, 60, 20))]
