import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from answer import quote_found  # noqa: E402
from fetch_rbi import parse_index  # noqa: E402
from index import tokenize  # noqa: E402
from ingest import chunk_doc, split_long  # noqa: E402

PASSAGE = ("51. Gold loans granted for non-agricultural purposes: such gold loan accounts shall be treated as NPAs "
           "if instalments of principal and / or interest thereon remain overdue for more than 90 days.")


def test_quote_exact_and_punctuation_insensitive():
    assert quote_found("such gold loan accounts shall be treated as NPAs", PASSAGE)
    assert quote_found("principal and/or interest thereon remain overdue", PASSAGE)


def test_fuzzy_match_never_accepts_a_changed_number():
    assert not quote_found("treated as NPAs if instalments of principal and / or interest thereon remain overdue for more than 180 days", PASSAGE)


def test_quote_rejects_invented_text():
    assert not quote_found("shall be treated as NPAs after 180 days of default", PASSAGE)
    assert not quote_found("NPA", PASSAGE)            # too short to count as evidence


def test_quote_with_ellipsis_checks_each_piece():
    assert quote_found("such gold loan accounts ... remain overdue for more than 90 days", PASSAGE)
    assert not quote_found("such gold loan accounts ... remain overdue for more than 180 days", PASSAGE)


def test_tokenize_keeps_paragraph_numbers():
    assert "35a" in tokenize("Section 35A of the Act")
    assert "5.2.1" in tokenize("see para 5.2.1 above")


def test_chunking_follows_paragraph_numbers():
    # long paragraphs become their own chunks, labelled with chapter + paragraph number
    lines = ["Chapter I", "Preliminary", "1. Short title " + "word " * 200, "2. Definitions " + "word " * 200]
    labels = [lab for lab, _ in chunk_doc(lines)]
    assert "Chapter I | para 2" in labels


def test_short_paragraphs_are_merged():
    lines = ["Chapter II", "5. Rule one " + "word " * 40, "6. Rule two " + "word " * 40]
    out = chunk_doc(lines)
    assert len(out) == 1 and "Rule one" in out[0][1] and "Rule two" in out[0][1]


def test_long_text_is_windowed_with_overlap():
    parts = split_long([str(i) for i in range(800)])
    assert len(parts) == 3 and parts[0][-50:] == parts[1][:50]


def test_index_parser_finds_detail_links_only():
    html = ('<a href="BS_ViewMasDirections.aspx?id=13443">KYC</a>'
            '<a href="BS_ViewMasDirections.aspx?did=403">Commercial Banks</a>'
            '<a href="BS_ViewMasDirections.aspx?id=13443">dup</a>')
    assert parse_index(html) == [("13443", "KYC", "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=13443")]
