"""Databestanden inlezen — gedeeld door app en CLI.

Het formaat wordt aan de inhoud herkend, niet aan de bestandsnaam: CSV of ander
tekstbestand met scheidingstekens, Excel (.xlsx), Numbers of Parquet.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pandas as pd

# UTF-8 (met of zonder BOM) faalt hard op andere bytes, dus die eerst. Windows-1252 is
# de gangbare export uit Excel en SPSS; latin-1 accepteert elke byte als vangnet.
_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
_DELIMITERS = (",", ";", "\t", "|")
_SNIFF_LINES = 20

_OLE_MAGIC = b"\xd0\xcf\x11\xe0"  # oud Excel (.xls) en andere Office-binaire formaten

_HINT = "Sla het bestand op als CSV of Excel (.xlsx) en probeer het opnieuw."


class UnreadableFileError(ValueError):
    """Het bestand kan niet als tabel worden gelezen. De melding is voor de gebruiker."""


def read_table(source: Path | str | bytes) -> pd.DataFrame:
    """Lees een databestand in als tabel.

    *source* is een pad of de ruwe inhoud. Lege rijen en kolommen rond de tabel
    vallen weg; de eerste rij met inhoud is de kopregel. Gooit
    :class:`UnreadableFileError` met een Nederlandse melding als dat niet lukt.
    """
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if not data.strip():
        raise UnreadableFileError("Het bestand is leeg.")
    if data.startswith(_OLE_MAGIC):
        raise UnreadableFileError(
            "Dit is een oud Excel-bestand (.xls). Sla het in Excel op als .xlsx of CSV "
            "en probeer het opnieuw."
        )

    try:
        if data.startswith(b"PAR1"):
            return pd.read_parquet(io.BytesIO(data))
        if zipfile.is_zipfile(io.BytesIO(data)):
            raw = _read_zip(data)
        else:
            raw = _read_text(data)
    except UnreadableFileError:
        raise
    except Exception as exc:
        message = f"Het bestand kan niet als tabel worden gelezen. {_HINT}"
        raise UnreadableFileError(message) from exc

    return _trim(raw)


def _read_zip(data: bytes) -> pd.DataFrame:
    """Excel (.xlsx) of Numbers: beide zijn zip-bestanden. Leest het eerste werkblad."""
    names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
    if "xl/workbook.xml" in names:
        return pd.read_excel(io.BytesIO(data), header=None, dtype=object)
    if "Index/Document.iwa" in names:
        return _read_numbers(data)
    raise UnreadableFileError(f"Dit bestandsformaat wordt niet herkend. {_HINT}")


def _read_numbers(data: bytes) -> pd.DataFrame:
    import tempfile

    from numbers_parser import Document

    # numbers-parser leest alleen vanaf een pad en sluit dat bestand niet altijd; op
    # Windows mag het opruimen van de tijdelijke map daarom mislukken.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "upload.numbers"
        path.write_bytes(data)
        rows = Document(path).sheets[0].tables[0].rows(values_only=True)
    return pd.DataFrame(rows, dtype=object)


def _read_text(data: bytes) -> pd.DataFrame:
    text = _decode(data)
    return pd.read_csv(
        io.StringIO(text),
        sep=_detect_delimiter(text[:65536]),
        header=None,
        dtype=str,
        skip_blank_lines=True,
    )


def _decode(data: bytes) -> str:
    text = _decode_any(data)
    if "\0" in text:  # binair bestand, geen tekst
        raise UnreadableFileError(f"Dit bestandsformaat wordt niet herkend. {_HINT}")
    return text


def _decode_any(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    # UTF-16 zonder BOM: om en om een nulbyte.
    if data[1:200:2].count(0) > 0.9 * len(data[1:200:2]):
        return data.decode("utf-16-le", errors="replace")
    if data[0:200:2].count(0) > 0.9 * len(data[0:200:2]):
        return data.decode("utf-16-be", errors="replace")
    for encoding in _ENCODINGS:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise AssertionError("latin-1 decodeert elke byte")


def _detect_delimiter(text: str) -> str:
    """Kies het scheidingsteken dat de eerste regels in de meeste gelijke kolommen splitst."""
    lines = [line for line in text.splitlines() if line.strip()][:_SNIFF_LINES]
    best, best_width = ",", 1
    for delimiter in _DELIMITERS:
        widths = {len(row) for row in csv.reader(lines, delimiter=delimiter)}
        if len(widths) == 1 and (width := widths.pop()) > best_width:
            best, best_width = delimiter, width
    return best


def _clean_cell(value: object) -> object:
    """Lege tekst wordt een lege cel; een heel getal als float (Numbers, Excel) een int."""
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _trim(raw: pd.DataFrame) -> pd.DataFrame:
    """Haal lege rijen en kolommen rond de tabel weg en maak de eerste rij de kopregel.

    De tabel gaat daarna opnieuw door ``read_csv``, zodat kolomtypes bij elk
    formaat op dezelfde manier worden afgeleid.
    """
    raw = raw.map(_clean_cell).dropna(how="all").dropna(axis=1, how="all")
    if raw.empty:
        raise UnreadableFileError("Het bestand bevat geen tabel.")
    header = [str(v).strip() if pd.notna(v) else f"Unnamed: {i}" for i, v in enumerate(raw.iloc[0])]
    body = raw.iloc[1:]
    if body.empty:
        raise UnreadableFileError("Het bestand bevat alleen een kopregel, geen gegevens.")
    buf = io.StringIO()
    body.set_axis(header, axis=1).to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf)
