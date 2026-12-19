from pathlib import Path
from urllib.parse import urlparse
import pandas as pd

READY_PATH = Path("data/processed/urls_ready.csv")
BENIGN_CSV = Path("data/raw/balanced_urls.csv")
MAX_URL_LEN = 2000


def extract_host(url: str) -> str:
    u = str(url).strip()
    if not u:
        return ""
    parsed = urlparse(u if "://" in u else f"http://{u}")
    return (parsed.hostname or "").lower()


def main() -> None:
    base = pd.read_csv(READY_PATH)
    extra = pd.read_csv(BENIGN_CSV)

    # Keep only benign rows (result == 0 / label == benign)
    is_benign = (
        extra["result"].astype(str).str.strip().eq("0")
        | extra["label"].astype(str).str.strip().str.lower().eq("benign")
    )
    benign = pd.DataFrame({
        "url": extra.loc[is_benign, "url"].astype(str).str.strip(),
        "label": 0,
        "source": "balanced_urls_benign",
    })
    benign["host"] = benign["url"].apply(extract_host)

    # Keep benign URLs that actually have paths/queries to break path-length leakage
    parsed_paths = benign["url"].apply(
        lambda u: urlparse(u if "://" in u else f"http://{u}").path
    )
    benign = benign[
        (benign["host"] != "")
        & (benign["url"].str.len() <= MAX_URL_LEN)
        & (parsed_paths.str.len() > 1)
    ].drop_duplicates(subset=["url"])

    phish = base[base["label"] == 1].copy()
    legit = pd.concat([base[base["label"] == 0], benign], ignore_index=True)
    legit = legit.drop_duplicates(subset=["url"])

    n = min(len(phish), len(legit))
    merged = (
        pd.concat([
            phish.sample(n=n, random_state=42),
            legit.sample(n=n, random_state=42),
        ], ignore_index=True)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )

    merged.to_csv(READY_PATH, index=False)
    print(f"Updated {READY_PATH}: {len(merged)} rows")
    print(merged["label"].value_counts())
    print(merged["source"].value_counts())


if __name__ == "__main__":
    main()