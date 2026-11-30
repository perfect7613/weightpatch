"""Spawn any function of the deployed app and print the call id.

    python scripts/spawn_fn.py <function> '<json kwargs>'   # a value "@path" is replaced by that file's text
    python scripts/spawn_fn.py --wait <call_id>             # block until done, print the result
"""
import json
import sys
from pathlib import Path

import modal

if sys.argv[1] == "--wait":
    res = modal.FunctionCall.from_id(sys.argv[2]).get(timeout=int(sys.argv[3]) if len(sys.argv) > 3 else None)
    print(json.dumps(res, indent=1, default=str))
else:
    kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    kw = {k: (Path(v[1:]).read_text() if isinstance(v, str) and v.startswith("@") else v) for k, v in kw.items()}
    call = modal.Function.from_name("weightpatch", sys.argv[1]).spawn(**kw)
    print(call.object_id)
