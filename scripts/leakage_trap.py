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
y = (df.iloc[:, -1] != 1).astype(int).to_numpy()
X = df.iloc[:, :-1].to_numpy(dtype=float)
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
)

imp = SimpleImputer(strategy="median")
sc = StandardScaler()
Xtr_ok = sc.fit_transform(imp.fit_transform(Xtr))
Xte_ok = sc.transform(imp.transform(Xte))
correct = SGDClassifier(loss="log_loss", alpha=cfg.sgd_alpha,
                       max_iter=cfg.epochs, tol=None,
                       random_state=cfg.random_state)
correct.fit(Xtr_ok, ytr)
auc_ok = roc_auc_score(yte, correct.predict_proba(Xte_ok)[:, 1])

imp_bad = SimpleImputer(strategy="median")
sc_bad = StandardScaler()
X_all_bad = sc_bad.fit_transform(imp_bad.fit_transform(X))
Xtr_bad, Xte_bad, ytr_bad, yte_bad = train_test_split(
    X_all_bad, y, test_size=cfg.test_size, random_state=cfg.random_state,
    stratify=y
)
leaky = SGDClassifier(loss="log_loss", alpha=cfg.sgd_alpha,
                      max_iter=cfg.epochs, tol=None,
                      random_state=cfg.random_state)
leaky.fit(Xtr_bad, ytr_bad)
auc_bad = roc_auc_score(yte_bad, leaky.predict_proba(Xte_bad)[:, 1])

with open("leakage_trap.log", "w", encoding="utf-8") as f:
    f.write(f"ROC-AUC без утечки: {auc_ok:.4f}\\n")
    f.write(f"ROC-AUC с утечкой: {auc_bad:.4f}\\n")
    f.write(f"Разница: {auc_bad-auc_ok:+.4f}\\n")
