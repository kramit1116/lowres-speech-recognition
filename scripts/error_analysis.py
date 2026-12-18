"""Run: python scripts/error_analysis.py HYPOTHESES_JSON > error_analysis.json"""

import json
import sys

from lowres_asr.errors import analyse

with open(sys.argv[1], encoding="utf-8") as f:
    json.dump(analyse(json.load(f)), sys.stdout, ensure_ascii=False, indent=1)
