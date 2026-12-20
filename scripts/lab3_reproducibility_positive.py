import numpy as np  # работа с массивами
import pandas as pd  # сохранение результатов
from configs.lab3_config import Lab3Config  # загрузка настроек
from scripts.train_dl import read_labels, split_indices, fit_preprocessor, choose_device, train_one  # функции проекта

cfg = Lab3Config()  # загружаем настройки
cfg.data_path = "data/raw/arrhythmia.data"  # указываем датасет
cfg.output_dir.mkdir(parents=True, exist_ok=True)  # создаём папку результатов

y = read_labels(cfg.data_path, cfg.chunk_size)  # читаем метки
train_idx, val_idx, test_idx = split_indices(y, cfg)  # делим выборку
train_normal = train_idx[y[train_idx] == 0]  # выбираем нормальные объекты
stats = fit_preprocessor(cfg.data_path, train_normal, cfg)  # готовим обработку
device = choose_device(cfg)  # выбираем устройство

def set_seed(seed):  # задаём случайное состояние
    import random  # работа с генератором случайных чисел
    import torch  # работа с нейросетью
    random.seed(seed)  # фиксируем seed python
    np.random.seed(seed)  # фиксируем seed numpy
    torch.manual_seed(seed)  # фиксируем seed pytorch
    if torch.cuda.is_available():  # проверяем видеокарту
        torch.cuda.manual_seed_all(seed)  # фиксируем seed видеокарты

set_seed(cfg.random_seed)  # фиксируем seed перед первым запуском
model_a, metrics_a, history_a, scores_a, pred_a, yt_a = train_one("full", cfg, train_idx, val_idx, test_idx, y, stats, device)  # первое обучение

set_seed(cfg.random_seed)  # повторно фиксируем seed
model_b, metrics_b, history_b, scores_b, pred_b, yt_b = train_one("full", cfg, train_idx, val_idx, test_idx, y, stats, device)  # второе обучение

score_diff = float(np.max(np.abs(scores_a - scores_b)))  # считаем разницу прогнозов
weight_diff = float(max((model_a.state_dict()[k].cpu() - model_b.state_dict()[k].cpu()).abs().max().item() for k in model_a.state_dict()))  # считаем разницу весов

result = pd.DataFrame([{  # создаём таблицу результата
    "experiment": "with_seed",  # название эксперимента
    "max_score_difference": score_diff,  # разница прогнозов
    "max_weight_difference": weight_diff,  # разница весов
    "weights_differ": weight_diff > 0  # проверяем различие весов
}])  # завершаем таблицу

result.to_csv(cfg.output_dir / "reproducibility_positive_control.csv", index=False)  # сохраняем результат
print(result.to_string(index=False))  # показываем результат
