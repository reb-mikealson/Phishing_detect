from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/urls_clean.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

pt_path = RAW_DIR / "online-valid.csv"
tr_path = RAW_DIR / "tranco_top1m.csv"

pt = pd.read_csv(pt_path)
tr = pd.read_csv(tr_path, header=None, names=["rank", "domain"])

# Keep a slight buffer on Tranco before deduplicating/balancing
tr = tr.sample(n=min(len(tr), len(pt) * 2), random_state=42)

df = pd.concat(
    [
        pd.DataFrame({"url": pt["url"], "label": 1, "source": "phishtank"}),
        pd.DataFrame({
            "url": "http://" + tr["domain"].astype(str).str.strip(),
            "label": 0,
            "source": "tranco",
        }),
    ],
    ignore_index=True,
)

df["url"] = df["url"].astype(str).str.strip()
df = df[df["url"] != ""].drop_duplicates(subset=["url"]).reset_index(drop=True)

phish = df[df["label"] == 1]
legit = df[df["label"] == 0]
n = min(len(phish), len(legit))

balanced = (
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

balanced.to_csv(OUT_PATH, index=False)
print("Total rows:", len(balanced))
print(balanced["label"].value_counts())
print(balanced["source"].value_counts())