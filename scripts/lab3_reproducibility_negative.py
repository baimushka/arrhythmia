import pandas as pd  # работа с таблицами
from pathlib import Path  # работа с путями

output_dir = Path("reports/LAB3")  # папка результатов
output_dir.mkdir(parents=True, exist_ok=True)  # создаём папку

negative = pd.read_csv(output_dir / "reproducibility_negative_control.csv")  # читаем запуск без seed
positive = pd.read_csv(output_dir / "reproducibility_positive_control.csv")  # читаем запуск с seed

comparison = pd.concat([negative, positive], ignore_index=True)  # объединяем результаты
comparison.to_csv(output_dir / "reproducibility_compare.csv", index=False)  # сохраняем сравнение

print(comparison.to_string(index=False))  # показываем итоговую таблицу
