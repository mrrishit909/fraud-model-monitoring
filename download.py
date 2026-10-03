"""Step 1: the Elliptic data set of Bitcoin transactions labelled illicit or licit, over 49 time steps.

    ./venv/bin/python download.py   -> data/elliptic_txs_features.csv  elliptic_txs_classes.csv, results/pull.json

Elliptic (elliptic.co), as redistributed for PyTorch Geometric at data.pyg.org/datasets/elliptic/. Licence, from the data set's Kaggle page: Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International. So none of it is committed,
no adapted copy of it is published (only counts, scores and summaries made from it), and this is a non-commercial portfolio piece. Cite: M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson and C. E. Leiserson,
"Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics", KDD Workshop on Anomaly Detection in Finance, 2019. 203,769 transactions, one per row: txId, a time step (1 to 49, about two weeks each)
and 165 anonymised features (93 about the transaction itself, 72 summarising its neighbours), with no header; and the label of each txId (1 illicit, 2 licit, or unknown). The transaction graph (edge list) is not needed and is not downloaded.
About 690 MB unzipped, so it is not committed; this script fetches it.
"""
import hashlib
import io
import json
import ssl
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import certifi

HERE = Path(__file__).parent
BASE = "https://data.pyg.org/datasets/elliptic/"
FILES = ["elliptic_txs_features.csv", "elliptic_txs_classes.csv"]
CTX = ssl.create_default_context(cafile=certifi.where())


def main():
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    info = {"pulled": date.today().isoformat(), "files": {}}
    for name in FILES:
        blob = urllib.request.urlopen(urllib.request.Request(BASE + name + ".zip", headers={"User-Agent": "research-portfolio (Rishit Raj Mathur)"}), context=CTX, timeout=900).read()
        raw = zipfile.ZipFile(io.BytesIO(blob)).read(name); (HERE / "data" / name).write_bytes(raw)
        info["files"][name] = {"url": BASE + name + ".zip", "zip_bytes": len(blob), "bytes": len(raw), "rows": len(raw.splitlines()), "sha256_zip": hashlib.sha256(blob).hexdigest(), "sha256": hashlib.sha256(raw).hexdigest()}
    (HERE / "results" / "pull.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: (v["rows"], v["bytes"]) for k, v in info["files"].items()}))


if __name__ == "__main__":
    main()
