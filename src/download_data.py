"""Download the attributed CC BY 4.0 UCI Online Retail workbook."""

from __future__ import annotations

import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from src.data_pipeline import DATASET_ARCHIVE_URL, DATASET_NAME, RAW_DATA


def download_dataset(output_path: str | Path = RAW_DATA) -> Path:
    """Fetch the official UCI archive and safely extract its workbook."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        if not zipfile.is_zipfile(output_path):
            raise ValueError(f"Existing dataset file is not a valid Excel workbook: {output_path}")
        with zipfile.ZipFile(output_path) as workbook:
            if "xl/workbook.xml" not in workbook.namelist():
                raise ValueError(f"Existing dataset file is not an Excel workbook: {output_path}")
        return output_path

    temporary_archive = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="uci-online-retail-", suffix=".zip", dir=output_path.parent, delete=False
        ) as temporary:
            temporary_archive = Path(temporary.name)
            request = urllib.request.Request(
                DATASET_ARCHIVE_URL,
                headers={"User-Agent": "CustomerPurchasePrediction/1.0 (UCI dataset download)"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, temporary)

        with zipfile.ZipFile(temporary_archive) as archive:
            members = [name for name in archive.namelist() if Path(name).name == "Online Retail.xlsx"]
            if len(members) != 1:
                raise ValueError("The official UCI archive did not contain exactly one Online Retail.xlsx.")
            with archive.open(members[0]) as source, output_path.open("wb") as target:
                shutil.copyfileobj(source, target)
        if not zipfile.is_zipfile(output_path):
            output_path.unlink(missing_ok=True)
            raise ValueError("The downloaded Online Retail workbook failed its ZIP/XLSX integrity check.")
        with zipfile.ZipFile(output_path) as workbook:
            if "xl/workbook.xml" not in workbook.namelist():
                output_path.unlink(missing_ok=True)
                raise ValueError("The downloaded file is not a valid Excel workbook.")
        return output_path
    finally:
        if temporary_archive is not None:
            temporary_archive.unlink(missing_ok=True)


if __name__ == "__main__":
    path = download_dataset()
    print(f"{DATASET_NAME} workbook is ready at {path}.")
    print("License: CC BY 4.0; cite the UCI dataset page in project submissions.")
