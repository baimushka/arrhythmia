import sys
sys.path.insert(0, ".")
from pydantic import ValidationError
from configs.lab4_config import Lab4Config

cases = [
    ("chunk_size=0", {"chunk_size": 0}),
    ("distance_quantile=1.0", {"distance_quantile": 1.0}),
    ("confidence_threshold=-0.1", {"confidence_threshold": -0.1}),
]
failed = False
for name, values in cases:
    try:
        Lab4Config(**values)
    except ValidationError as exc:
        print(f"REJECTED | {name} | {str(exc).splitlines()[0]}")
    else:
        failed = True
        print(f"ACCEPTED_UNEXPECTEDLY | {name}")
if failed:
    raise SystemExit(1)
