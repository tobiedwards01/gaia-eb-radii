"""Step 0: see what Gaia DR4 actually contains before trusting any table names.

Writes docs/schema_<release>.txt with every table in the release, plus the
columns of eclipsing-binary, non-single-star and epoch tables. Read it, then
fix the VERIFY items in config.py if anything differs.

    python scripts/00_explore_schema.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from ebfit import gaia_io  # noqa: E402

out = config.ROOT / "docs" / f"schema_{config.RELEASE}.txt"
names = gaia_io.describe_schema(config.RELEASE, out)
print(f"{len(names)} tables in {config.RELEASE}; details written to {out}")
for want in (config.TABLE_SOURCE, config.TABLE_EB, config.TABLE_ORBIT):
    print(f"  {'OK     ' if want in names else 'MISSING'} {want}")
