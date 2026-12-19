from pathlib import Path
from urllib.parse import urlparse
import pandas as pd

IN_PATH = Path("data/processed/urls_clean.csv")
OUT_PATH = Path("data/processed/urls_ready.csv")
MAX_URL_LEN = 2000


def extract_host(url: str) -> str:
    u = str(url).strip()
    if not u:
        return ""
    parsed = urlparse(u if "://" in u else f"http://{u}")
    return (parsed.hostname or "").lower()


def main() -> None:
    df = pd.read_csv(IN_PATH)
    df["url"] = df["url"].astype(str).str.strip()
    df["host"] = df["url"].apply(extract_host)

    # Drop empty, malformed, or extreme-length URLs
    df = df[
        (df["url"] != "")
        & (df["host"] != "")
        & (df["url"].str.len() <= MAX_URL_LEN)
    ].copy()

    # Deduplicate exact URLs and keep label balance consistent
    df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)

    phish = df[df["label"] == 1]
    legit = df[df["label"] == 0]
    n = min(len(phish), len(legit))

    ready = (
        pd.concat(
            [
                phish.sample(n=n, random_state=42),
                legit.sample(n=n, random_state=42),
            ],
            ignore_index=True,
        )
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )

    ready.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH} with {len(ready)} rows")
    print(ready["label"].value_counts())


if __name__ == "__main__":
    main()