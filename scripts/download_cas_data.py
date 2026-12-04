# -*- coding: utf-8 -*-
"""
download_cas_data.py
====================
Downloads the six line-of-business files of the CAS Loss Reserve Database
(Schedule P, accident years 1998-2007) into data/raw/.

USAGE (from the repository root)
-----
    python scripts/download_cas_data.py
"""

import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

URLS = {
    "ppauto":   "https://www.casact.org/sites/default/files/2026-03/ppauto_pos98-07%20%281%29.csv",
    "wkcomp":   "https://www.casact.org/sites/default/files/2026-03/wkcomp_pos_98-07.csv",
    "comauto":  "https://www.casact.org/sites/default/files/2026-03/comauto_pos_98-07.csv",
    "medmal":   "https://www.casact.org/sites/default/files/2026-03/medmal_pos_98-07.csv",
    "prodliab": "https://www.casact.org/sites/default/files/2026-03/prodliab_pos_98-07.csv",
    "othliab":  "https://www.casact.org/sites/default/files/2026-03/othliab_pos_98-07.csv",
}

for name, url in URLS.items():
    out = RAW_DIR / f"{name}.csv"
    urllib.request.urlretrieve(url, out)
    print("Downloaded:", out)
