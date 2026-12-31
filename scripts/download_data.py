from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd


BASE_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/wine-quality/"
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

FILES = {
    "winequality-red.csv": 1599,
    "winequality-white.csv": 4898,
}


def download_datasets():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename, expected_rows in FILES.items():
        path = DATA_DIR / filename

        if not path.exists():
            print(f"Downloading {filename}...")
            urlretrieve(BASE_URL + filename, path)
        else:
            print(f"{filename} already exists.")

        df = pd.read_csv(path, sep=";")

        if len(df) != expected_rows:
            raise ValueError(
                f"{filename}: Expected {expected_rows} rows, "
                f"found {len(df)}"
            )

        print(f"Validated {filename}: {len(df)} rows")

    print("\nAll datasets ready!")


if __name__ == "__main__":
    download_datasets()