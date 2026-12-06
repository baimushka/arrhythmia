import sys
sys.path.append(".")
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score
from configs.lab2_config import Lab2Config

cfg = Lab2Config()

df = pd.read_csv(cfg.data_path, header=None, na_values="?")

y = (pd.to_numeric(df.iloc[:, -1]).to_numpy() != 1).astype(int)
X = df.iloc[:, :-1].to_numpy(dtype=float)
X[~np.isfinite(X)] = np.nan

train_idx, test_idx = train_test_split(
    np.arange(len(y)),
    test_size=cfg.test_size,
    random_state=cfg.random_state,
    stratify=y
)

Xtr, Xte = X[train_idx], X[test_idx]
ytr, yte = y[train_idx], y[test_idx]

# правильный подход
imp = SimpleImputer(strategy="median")
sc = StandardScaler()

Xtr_ok = sc.fit_transform(imp.fit_transform(Xtr))
Xte_ok = sc.transform(imp.transform(Xte))

correct = SGDClassifier(
    loss="log_loss",
    alpha=cfg.sgd_alpha,
    max_iter=cfg.epochs,
    tol=None,
    random_state=cfg.random_state
)

correct.fit(Xtr_ok, ytr)

auc_ok = roc_auc_score(
    yte,
    correct.predict_proba(Xte_ok)[:, 1]
)

correct_fit_rows = len(Xtr)


# неправильный подход
# ошибка
imp_bad = SimpleImputer(strategy="median")
sc_bad = StandardScaler()

X_bad = imp_bad.fit_transform(X)
X_bad = sc_bad.fit_transform(X_bad)

# только после этого разделяем данные
Xtr_bad = X_bad[train_idx]
Xte_bad = X_bad[test_idx]

leaky = SGDClassifier(
    loss="log_loss",
    alpha=cfg.sgd_alpha,
    max_iter=cfg.epochs,
    tol=None,
    random_state=cfg.random_state
)

leaky.fit(Xtr_bad, ytr)

auc_bad = roc_auc_score(
    yte,
    leaky.predict_proba(Xte_bad)[:, 1]
)

leaky_fit_rows = len(X)


# проверка

leak_detected = leaky_fit_rows > correct_fit_rows

assert correct_fit_rows == len(train_idx), \
    "Ошибка: правильная предобработка использовала лишние данные"

assert leak_detected, \
    "Ошибка: намеренная утечка не обнаружена"


# рез-ы

lines = [
    "Проверка утечки данных",
    "",
    f"Строк в обучающей выборке: {len(train_idx)}",
    f"Строк во всём датасете: {len(X)}",
    "",
    "Правильный подход:",
    f"ROC-AUC без утечки: {auc_ok:.4f}",
    f"Строк использовано при обучении предобработки: {correct_fit_rows}",
    "",
    "Намеренная утечка:",
    f"ROC-AUC с утечкой: {auc_bad:.4f}",
    f"Строк использовано при обучении предобработки: {leaky_fit_rows}",
    "",
    "Результаты:",
    "Утечка обнаружена: тестовая выборка использовалась при обучении предобработки"
    if leak_detected else "Утечка не обнаружена",
    "",
    f"Разница ROC-AUC: {auc_bad - auc_ok:+.4f}"
]

result = "\n".join(lines)

print(result)

with open("leakage_trap.log", "w", encoding="utf-8") as f:
    f.write(result + "\n")
