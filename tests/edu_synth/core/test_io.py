"""Tests voor het inlezen van databestanden: elk formaat met een eigen testbestand."""

import pandas as pd
import pytest

from edu_synth.core.io import UnreadableFileError, read_table

FRAME = pd.DataFrame(
    {"naam": ["José", "Zoë", "Anne"], "opleiding": ["a, b", "c", "d"], "ec": [60, 45, 30]}
)


@pytest.mark.parametrize("sep", [",", ";", "\t", "|"])
def test_csv_delimiter(sep):
    data = FRAME.to_csv(index=False, sep=sep).encode("utf-8")
    pd.testing.assert_frame_equal(read_table(data), FRAME)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16", "utf-16-le"])
def test_csv_encoding(encoding):
    data = FRAME.to_csv(index=False, sep=";").encode(encoding)
    pd.testing.assert_frame_equal(read_table(data), FRAME)


def test_excel_unicode_text_export():
    """Excel 'Unicode-tekst': UTF-16 met BOM en tabs."""
    data = FRAME.to_csv(index=False, sep="\t").encode("utf-16")
    pd.testing.assert_frame_equal(read_table(data), FRAME)


def test_csv_single_column():
    data = b"opmerking\neen; twee\ndrie\n"
    assert read_table(data).columns.tolist() == ["opmerking"]


def test_csv_empty_rows_and_columns_around_table():
    lines = [";;;;", ";;;;", ";naam;opleiding;ec;", ";José;a, b;60;", ";Zoë;c;45;", ";Anne;d;30;"]
    data = "\n".join([*lines, ";;;;"]).encode("utf-8")
    pd.testing.assert_frame_equal(read_table(data), FRAME)


def test_csv_from_path_with_other_extension(tmp_path):
    path = tmp_path / "export.txt"
    FRAME.to_csv(path, index=False, sep=";", encoding="cp1252")
    pd.testing.assert_frame_equal(read_table(path), FRAME)


def test_xlsx(tmp_path):
    path = tmp_path / "export.xlsx"
    FRAME.to_excel(path, index=False)
    pd.testing.assert_frame_equal(read_table(path), FRAME)


def test_xlsx_with_offset_table_and_wrong_name(tmp_path):
    path = tmp_path / "export.csv"  # naam liegt; inhoud is Excel
    FRAME.to_excel(path, index=False, startrow=3, startcol=2, engine="openpyxl")
    pd.testing.assert_frame_equal(read_table(path.read_bytes()), FRAME)


def test_numbers(tmp_path):
    from numbers_parser import Document

    doc = Document()
    table = doc.sheets[0].tables[0]
    for c, name in enumerate(FRAME.columns):
        table.write(0, c, name)
    for r, row in enumerate(FRAME.itertuples(index=False), start=1):
        for c, value in enumerate(row):
            table.write(r, c, value)
    path = tmp_path / "export.numbers"
    doc.save(path)
    pd.testing.assert_frame_equal(read_table(path), FRAME)


def test_parquet(tmp_path):
    path = tmp_path / "export.parquet"
    FRAME.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(read_table(path), FRAME)
    pd.testing.assert_frame_equal(read_table(path.read_bytes()), FRAME)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "leeg"),
        (b"\n \n", "leeg"),
        (b";;;\n;;;\n", "geen tabel"),
        (b"naam;ec\n", "alleen een kopregel"),
        (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 100, ".xls"),
        (b"PK\x03\x04" + b"\0" * 100, "niet herkend"),
        (b"PAR1 kapot", "kan niet als tabel"),
    ],
)
def test_unreadable_file_gives_dutch_message(data, message):
    with pytest.raises(UnreadableFileError, match=message):
        read_table(data)


def test_unknown_zip_gives_dutch_message(tmp_path):
    import zipfile

    path = tmp_path / "archief.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("readme.txt", "hallo")
    with pytest.raises(UnreadableFileError, match="niet herkend"):
        read_table(path)
