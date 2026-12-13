# -*- coding: utf-8 -*-
"""
XGBoost i LightGBM: MSE, RMSE, MAE, R2 na zbiorze testowym + wykresy (prognoza vs rzeczywistosc, rozrzut,
pierwsze drzewo, waznosc cech) + porownanie z Random Forest. 
"""
import pickle
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import prognozy_v3 as pv       

SEED = 42
GLEBOKOSC_DRZEWA = 3          

pv.OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = pv.OUT_DIR

# dane 
df = pv.wczytaj()
n = len(df)
a, b = pv.podzial(n)
Otv = pv.pochodzenia(pv.MIN_ORIGIN, b, pv.TRAIN_STRIDE)
Ote = pv.pochodzenia(b, n, pv.TEST_STRIDE)
Xtv, Ytv = pv.zbuduj(df, Otv)
Xte, Yte = pv.zbuduj(df, Ote)
ytv = Ytv.ravel()
mtv = ~np.isnan(ytv)
Y = Yte.reshape(len(Ote), pv.HORIZON)
ok = ~np.isnan(Y)
czas = df.index.to_numpy()[Ote[:, None] + np.arange(pv.HORIZON)[None, :]]

# wybrane na walidacji ustawienia i prognozy RF z poprzednich etapow
R = pickle.load(open(pv.PRED_FILE, "rb"))
meta = R["meta"]
zgodne = np.array_equal(R["O"], Ote)          
if not zgodne:
    print("UWAGA: plik ma inne okna testowe niz biezace dane - pomijamy Random Forest i kontrole.")
P_rf = R["P"].get("RandomForest") if zgodne else None
md = int(meta.get("XGBoost", {}).get("max_depth", 4))
n_xgb = int(meta.get("XGBoost", {}).get("n_iter", 88)) + 1         
nl = int(meta.get("LightGBM", {}).get("num_leaves", 15))
n_lgb = max(50, int(meta.get("LightGBM", {}).get("n_iter", 69)))
print("XGBoost: max_depth=%d, drzew=%d | LightGBM: num_leaves=%d, drzew=%d" % (md, n_xgb, nl, n_lgb))

# modele 
import xgboost as xgb
import lightgbm as lgb

modele = {}
t0 = time.time()
modele["XGBoost"] = xgb.XGBRegressor(
    n_estimators=n_xgb, max_depth=md, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=5, tree_method="hist", n_jobs=-1, random_state=SEED,
    importance_type="gain").fit(Xtv[mtv], ytv[mtv])
print("Uczenie XGBoost: %.1f s" % (time.time() - t0))
t0 = time.time()
modele["LightGBM"] = lgb.LGBMRegressor(
    n_estimators=n_lgb, num_leaves=nl, learning_rate=0.05, min_child_samples=50, subsample=0.8,
    subsample_freq=1, colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1,
    importance_type="gain").fit(Xtv[mtv], ytv[mtv])
print("Uczenie LightGBM: %.1f s" % (time.time() - t0))

P = {nm: np.clip(m.predict(Xte), 0, None).reshape(len(Ote), pv.HORIZON) for nm, m in modele.items()}
if P_rf is not None:
    P["RandomForest"] = P_rf


#  miary dla modeli 
def miary(Pm):
    m = ok & ~np.isnan(Pm)
    yt, yp = Y[m], Pm[m]
    mse = mean_squared_error(yt, yp)
    return {"MSE": mse, "RMSE": np.sqrt(mse), "MAE": mean_absolute_error(yt, yp), "R2": r2_score(yt, yp), "n": int(m.sum())}


tab = pd.DataFrame({nm: miary(p) for nm, p in P.items()}).T
tab["wariancja_testu"] = float(np.var(Y[ok]))
tab = tab[["MSE", "RMSE", "MAE", "R2", "n", "wariancja_testu"]]
print("\nMIARY NA ZBIORZE TESTOWYM (zuzycie w kW):")
print(tab.round(4).to_string())
tab.round(4).to_csv(OUT / "drzewa_miary.csv")
for nm in modele:
    if nm in meta and "val_MAE" in meta[nm]:
        print("Walidacja %s: MAE = %.4f kW" % (nm, meta[nm]["val_MAE"]))
    if zgodne and nm in R["P"]:
        m = ok & ~np.isnan(R["P"][nm])
        print("Kontrola z pred_test.pkl: %s MSE = %.4f (powinno zgadzac sie z tabela powyzej)" % (
            nm, mean_squared_error(Y[m], R["P"][nm][m])))

# R2 wszystkich modeli (sieci i punkty odniesienia)
if zgodne:
    wszystkie = {nm: miary(p) for nm, p in R["P"].items()}
    pd.DataFrame(wszystkie).T[["MSE", "RMSE", "MAE", "R2"]].round(4).to_csv(OUT / "r2_wszystkie_modele.csv")

# przykladowy tydzien 
sr, sd = np.nanmean(Y, axis=1), np.nanstd(Y, axis=1)
kand = np.where((sd > 0.01) & ~np.isnan(sr))[0]             
k = int(kand[np.argsort(sr[kand])[len(kand) // 2]])          
data_k = pd.Timestamp(czas[k][0]).strftime("%Y-%m-%d")
print("\nPrzykladowy tydzien na wykresach: od %s (mediana zuzycia wsrod tygodni)" % data_k)

KOL = {"XGBoost": "tab:red", "LightGBM": "tab:purple", "RandomForest": "tab:green"}


# rysowanie drzewa 
def rysuj_drzewo(nodes, root, max_depth, plik, tytul):
    """nodes: {id: {'leaf': bool, 'txt': str, 'yes': id, 'no': id}}"""
    pos, krawedzie, licznik = {}, [], [0]

    def uloz(nid, d):
        nd = nodes[nid]
        if nd["leaf"] or d == max_depth:
            x = float(licznik[0]); licznik[0] += 1
        else:
            xs = [uloz(nd["yes"], d + 1), uloz(nd["no"], d + 1)]
            krawedzie.append((nid, nd["yes"], "tak")); krawedzie.append((nid, nd["no"], "nie"))
            x = float(np.mean(xs))
        pos[nid] = (x, -d)
        return x

    uloz(root, 0)
    szer = max(12, licznik[0] * 3.3)
    fig, ax = plt.subplots(figsize=(szer, 2.6 * (max_depth + 1)))
    for p, c, et in krawedzie:
        (x0, y0), (x1, y1) = pos[p], pos[c]
        ax.plot([x0, x1], [y0, y1], color="gray", lw=1, zorder=1)
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.06, et, fontsize=8, ha="center", color="dimgray")
    for nid, (x, y) in pos.items():
        nd = nodes[nid]
        txt = nd["txt"] + ("" if nd["leaf"] or -y < max_depth else "\n(dalsze podzialy...)")
        kol = "#fde0c8" if nd["leaf"] else "#e4eef9"
        ax.text(x, y, txt, ha="center", va="center", fontsize=9, zorder=2,
                bbox=dict(boxstyle="round,pad=0.35", fc=kol, ec="black", lw=0.8))
    ax.set_xlim(-0.6, licznik[0] - 0.4); ax.set_ylim(-max_depth - 0.5, 0.5); ax.axis("off")
    ax.set_title(tytul)
    plt.tight_layout(); plt.savefig(plik, dpi=130, bbox_inches="tight"); plt.close()


def drzewo_xgb(model):
    d = model.get_booster().trees_to_dataframe()
    d = d[d["Tree"] == 0]
    nodes = {}
    for _, r in d.iterrows():
        if r["Feature"] == "Leaf":
            nodes[r["ID"]] = {"leaf": True, "txt": "wkład liścia = %.3f" % r["Gain"]}
        else:
            nodes[r["ID"]] = {"leaf": False, "yes": r["Yes"], "no": r["No"],
                              "txt": "%s < %.3g\nzysk = %.2f\npróbki (cover) = %.0f" % (r["Feature"], r["Split"], r["Gain"], r["Cover"])}
    return nodes, "0-0"


def drzewo_lgb(model):
    d = model.booster_.trees_to_dataframe()
    d = d[d["tree_index"] == 0]
    nodes, root = {}, None
    for _, r in d.iterrows():
        if pd.isna(r["split_feature"]):
            nodes[r["node_index"]] = {"leaf": True, "txt": "wkład liścia = %.3f\npróbki = %d" % (r["value"], r["count"])}
        else:
            nodes[r["node_index"]] = {"leaf": False, "yes": r["left_child"], "no": r["right_child"],
                                      "txt": "%s <= %.3g\nzysk = %.2f\npróbki = %d" % (r["split_feature"], r["threshold"], r["split_gain"], r["count"])}
        if pd.isna(r["parent_index"]):
            root = r["node_index"]
    return nodes, root


# wykresy dla kazdego modelu
for nm, model in modele.items():
    pre = nm.lower()
    Pm = P[nm]
    m_ = miary(Pm)
    # 1. prognoza vs rzeczywistosc
    fig, ax = plt.subplots(2, 1, figsize=(13, 8))
    ax[0].plot(czas.ravel(), Y.ravel(), color="tab:blue", lw=1, label="rzeczywiste")
    ax[0].plot(czas.ravel(), Pm.ravel(), color=KOL[nm], lw=1, label="prognoza " + nm)
    ax[0].set_title("%s: prognoza i zużycie na całym zbiorze testowym (%d tygodni)" % (nm, len(Ote)))
    ax[0].set_ylabel("zużycie [kW]"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(czas[k], Y[k], "o-", ms=3, color="tab:blue", label="rzeczywiste")
    ax[1].plot(czas[k], Pm[k], "-", color=KOL[nm], lw=2, label="prognoza " + nm)
    ax[1].set_title("Przykładowy tydzień (od %s)" % data_k)
    ax[1].set_ylabel("zużycie [kW]"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT / ("%s_prognoza_vs_rzeczywiste.png" % pre), dpi=150); plt.close()
    # 2. rozrzut
    mm = ok & ~np.isnan(Pm)
    plt.figure(figsize=(6, 6))
    plt.scatter(Y[mm], Pm[mm], s=6, alpha=.35, color=KOL[nm])
    g = max(Y[mm].max(), Pm[mm].max())
    plt.plot([0, g], [0, g], "k--", label="idealna prognoza")
    plt.xlabel("zużycie rzeczywiste [kW]"); plt.ylabel("prognoza %s [kW]" % nm)
    plt.title("%s: R² = %.3f, MSE = %.4f" % (nm, m_["R2"], m_["MSE"])); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT / ("%s_rozrzut.png" % pre), dpi=150); plt.close()
    # 3. pierwsze drzewo
    nodes, root = (drzewo_xgb if nm == "XGBoost" else drzewo_lgb)(model)
    rysuj_drzewo(nodes, root, GLEBOKOSC_DRZEWA, OUT / ("%s_drzewo.png" % pre),
                 "%s: pierwsze drzewo z %d (pokazano %d poziomy); wkład liścia = zmiana prognozy, nie prognoza końcowa"
                 % (nm, len(model.get_booster().get_dump()) if nm == "XGBoost" else model.booster_.num_trees(), GLEBOKOSC_DRZEWA))
    # 4. waznosc cech (zysk = laczny spadek bledu)
    imp = pd.Series(model.feature_importances_, index=list(Xtv.columns))
    imp = (imp / imp.sum()).sort_values()
    plt.figure(figsize=(8, 8))
    imp.plot.barh(color=KOL[nm])
    plt.title("%s: ważność cech (zysk)" % nm); plt.xlabel("udział w zmniejszaniu błędu")
    plt.tight_layout(); plt.savefig(OUT / ("%s_waznosc_cech.png" % pre), dpi=150); plt.close()
    imp.sort_values(ascending=False).round(4).to_csv(OUT / ("%s_waznosc_cech.csv" % pre), header=["waznosc"])
    print("\n%s - najwazniejsze cechy:\n%s" % (nm, imp.sort_values(ascending=False).head(8).round(3).to_string()))

# porownanie trzech modeli drzewiastych
plt.figure(figsize=(13, 5))
plt.plot(czas[k], Y[k], "o-", ms=3, color="tab:blue", label="rzeczywiste")
for nm in ("RandomForest", "XGBoost", "LightGBM"):
    if nm in P:
        plt.plot(czas[k], P[nm][k], lw=1.8, color=KOL[nm], label=nm)
plt.title("Modele drzewiaste: przykładowy tydzień (od %s)" % data_k)
plt.ylabel("zużycie [kW]"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "drzewa_porownanie_tydzien.png", dpi=150); plt.close()
print("\nZapisano pliki w:", OUT)
