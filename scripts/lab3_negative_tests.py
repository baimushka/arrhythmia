import sys
sys.path.insert(0, ".")
from pydantic import ValidationError
from configs.lab3_config import Lab3Config

cases = [
    ("chunk_size=0", {"chunk_size": 0}),
    ("epochs=0", {"epochs": 0}),
    ("device=invalid", {"device": "tpu"}),
]
failed = []
for name, values in cases:
    try:
        Lab3Config(**values)
    except ValidationError as exc:
        failed.append((name, "REJECTED", str(exc).splitlines()[0]))
    else:
        failed.append((name, "NOT_REJECTED", "ошибка: конфигурация принята"))
with open("reports/LAB3/config_negative_test.log", "w", encoding="utf-8") as f:
    for row in failed:
        f.write(" | ".join(row) + "\n")
if any(row[1] != "REJECTED" for row in failed):
    raise SystemExit(1)
print("Все 3 невалидные конфигурации отклонены")
