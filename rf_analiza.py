# -*- coding: utf-8 -*-
"""
Random Forest: MSE, RMSE, MAE, R2 na zbiorze testowym + wykresy (prognoza vs rzeczywistosc, pojedyncze drzewo,
waznosc cech).  """

import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                   
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.tree import plot_tree

import prognozy_v3 as pv               


MIN_SAMPLES_LEAF = 50
N_TREES = 300
MAX_FEATURES = 0.5
SEED = 42
POKAZ_GLEBOKOSC = 3                     

pv.OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = pv.OUT_DIR

# dane i okna 
df = pv.wczytaj()
n = len(df)
a, b = pv.podzial(n)
Otv = pv.pochodzenia(pv.MIN_ORIGIN, b, pv.TRAIN_STRIDE)     
Ote = pv.pochodzenia(b, n, pv.TEST_STRIDE)                  
Xtv, Ytv = pv.zbuduj(df, Otv)
Xte, Yte = pv.zbuduj(df, Ote)
ytv = Ytv.ravel()
mtv = ~np.isnan(ytv)

# model
model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestRegressor(n_estimators=N_TREES, min_samples_leaf=MIN_SAMPLES_LEAF,
                          max_features=MAX_FEATURES, n_jobs=-1, random_state=SEED))
t0 = time.time()
model.fit(Xtv[mtv], ytv[mtv])
print("Uczenie RF: %.1f s" % (time.time() - t0))

P = np.clip(model.predict(Xte), 0, None).reshape(len(Ote), pv.HORIZON)   # prognozy (ujemne -> 0)
Y = Yte.reshape(len(Ote), pv.HORIZON)
ok = ~np.isnan(Y)                                                         # tylko godziny ze znanym zuzyciem
y_true, y_pred = Y[ok], P[ok]

# miary
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)
var = float(np.var(y_true))
wynik = (
    "RANDOM FOREST - zbior testowy (%d okien, %d godzin ocenianych)\n"
    "  MSE  = %.4f kW^2\n"
    "  RMSE = %.4f kW\n"
    "  MAE  = %.4f kW\n"
    "  R2   = %.4f   (R2 = 1 - MSE / wariancja zuzycia; wariancja testu = %.4f kW^2)\n"
    % (len(Ote), ok.sum(), mse, rmse, mae, r2, var))
print(wynik)
(OUT / "rf_miary.txt").write_text(wynik, encoding="utf-8")

try:
    import pickle
    R = pickle.load(open(pv.PRED_FILE, "rb"))
    Pr = R["P"]["RandomForest"]
    m2 = ~np.isnan(R["Y"]) & ~np.isnan(Pr)
    print("Kontrola z pred_test.pkl: MSE = %.4f, R2 = %.4f" % (
        mean_squared_error(R["Y"][m2], Pr[m2]), r2_score(R["Y"][m2], Pr[m2])))
except Exception as e:
    print("Kontrola z pred_test.pkl pominieta:", type(e).__name__)

#  wykres 1: prognoza vs rzeczywistosc
czas = df.index.to_numpy()[Ote[:, None] + np.arange(pv.HORIZON)[None, :]]          # znaczniki czasu kazdej prognozy
fig, ax = plt.subplots(2, 1, figsize=(13, 8))
ax[0].plot(czas.ravel(), Y.ravel(), color="tab:blue", lw=1, label="rzeczywiste")
ax[0].plot(czas.ravel(), P.ravel(), color="tab:green", lw=1, label="prognoza RF")
ax[0].set_title("Random Forest: prognoza i zużycie na całym zbiorze testowym (%d tygodni)" % len(Ote))
ax[0].set_ylabel("zużycie [kW]"); ax[0].legend(); ax[0].grid(alpha=.3)
k = int(np.nanargmax(np.nanmean(Y, axis=1)))                               # tydzien o najwyzszym zuzyciu
ax[1].plot(czas[k], Y[k], "o-", ms=3, color="tab:blue", label="rzeczywiste")
ax[1].plot(czas[k], P[k], "-", color="tab:green", lw=2, label="prognoza RF")
ax[1].set_title("Przykładowy tydzień (od %s)" % pd.Timestamp(czas[k][0]).strftime("%Y-%m-%d"))
ax[1].set_ylabel("zużycie [kW]"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "rf_prognoza_vs_rzeczywiste.png", dpi=150); plt.close()

#  wykres 2: rzeczywiste vs prognoza (rozrzut)
plt.figure(figsize=(6, 6))
plt.scatter(y_true, y_pred, s=6, alpha=.35)
g = max(y_true.max(), y_pred.max())
plt.plot([0, g], [0, g], "r--", label="idealna prognoza")
plt.xlabel("zużycie rzeczywiste [kW]"); plt.ylabel("prognoza RF [kW]")
plt.title("Random Forest: R² = %.3f, MSE = %.4f" % (r2, mse)); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "rf_rozrzut.png", dpi=150); plt.close()

# wykres 3: pojedyncze drzewo z lasu
rf = model.named_steps["randomforestregressor"]
cechy = list(Xtv.columns)
plt.figure(figsize=(24, 10))
plot_tree(rf.estimators_[0], feature_names=cechy, max_depth=POKAZ_GLEBOKOSC,
          filled=True, rounded=True, fontsize=9, precision=3)
plt.title("Pojedyncze drzewo z Random Forest (pokazano %d poziomy)" % POKAZ_GLEBOKOSC)
plt.savefig(OUT / "rf_drzewo.png", dpi=130, bbox_inches="tight"); plt.close()

#  wykres 4: waznosc cech
imp = pd.Series(rf.feature_importances_, index=cechy).sort_values()
plt.figure(figsize=(8, 8))
imp.plot.barh(color="tab:green")
plt.title("Random Forest: ważność cech"); plt.xlabel("udział w zmniejszaniu błędu")
plt.tight_layout(); plt.savefig(OUT / "rf_waznosc_cech.png", dpi=150); plt.close()
imp.sort_values(ascending=False).round(4).to_csv(OUT / "rf_waznosc_cech.csv", header=["waznosc"])
print("Najwazniejsze cechy:\n", imp.sort_values(ascending=False).head(8).round(3).to_string())
print("\nZapisano pliki w:", OUT)
