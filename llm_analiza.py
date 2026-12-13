# -*- coding: utf-8 -*-
"""
Analiza prognoz modeli fundamentalnych (TSFM) i jezykowych (LLM) na tle modeli klasycznych:
MSE, RMSE, MAE, WAPE, R2, MAE w gornym decylu, miary probabilistyczne (WQL, pokrycie przedzialu 80%),
test Diebolda-Mariano, odpornosc na odcinki o stalym odczycie licznika + wykresy.
"""
import pickle
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import prognozy_v3 as pv      

OUT = pv.OUT_DIR
BAZA = "SredniaSezonowa_4tyg"
MIN_RUN = 24                   

R = pickle.load(open(pv.PRED_FILE, "rb"))
Y, P, meta, thr, O = R["Y"], R["P"], R["meta"], R["thr"], R["O"]
QF = OUT / "pred_test_kwantyle.pkl"
QD = pickle.load(open(QF, "rb")) if QF.exists() else {"QL": [0.1, 0.5, 0.9], "Q": {}}
QL, QQ = QD["QL"], QD["Q"]
nW, H = Y.shape


def typ(k):
    return meta.get(k, {}).get("typ", "klasyczny")


def rodzina(k):
    return re.sub(r"_s\d+$", "", k)


if not any(typ(k) in ("TSFM", "LLM") for k in P):
    raise SystemExit("Brak prognoz TSFM/LLM w pred_test.pkl - uruchom najpierw: python llm_prognozy.py tsfm")

# wspolne godziny i maska odcinkow o stalym odczycie
ok = ~np.isnan(Y)
for p in P.values():
    ok &= ~np.isnan(p)


def maska_stale(Y, min_run=MIN_RUN):
    """True dla godzin nalezacych do odcinka >= min_run godzin o identycznym zuzyciu (okna sa kolejne po 168 h)."""
    flat = Y.reshape(-1)
    m = np.zeros(len(flat), bool)
    i = 0
    while i < len(flat):
        j = i
        while j + 1 < len(flat) and not np.isnan(flat[i]) and flat[j + 1] == flat[i]:
            j += 1
        if j - i + 1 >= min_run:
            m[i:j + 1] = True
        i = j + 1
    return m.reshape(Y.shape)


stale = maska_stale(Y) if np.all(np.diff(O) == H) else np.zeros_like(ok)
ok_bs = ok & ~stale
print("Godzin ocenianych: %d | w tym w odcinkach o stalym odczycie: %d (%.1f%%) -> bez nich: %d" % (
    ok.sum(), (ok & stale).sum(), 100 * (ok & stale).sum() / ok.sum(), ok_bs.sum()))


def miary(p, maska=ok):
    y_t, y_p = Y[maska], p[maska]
    e = y_p - y_t
    mse = float(np.mean(e ** 2))
    top = maska & (Y >= thr)
    return {"MSE": mse, "RMSE": np.sqrt(mse), "MAE": float(np.mean(np.abs(e))),
            "WAPE_%": 100 * np.abs(e).sum() / np.abs(y_t).sum(), "R2": 1 - mse / float(np.var(y_t)),
            "MAE_top10": float(np.abs(Y[top] - p[top]).mean()) if top.any() else np.nan,
            "bias": float(e.mean()), "std_prognozy": float(y_p.std()),
            "korelacja": float(np.corrcoef(y_t, y_p)[0, 1])}


def prob(Q, maska=ok):
    y = Y[maska]
    q = Q[maska]                                              # (godziny, kwantyle)
    pin = np.mean([np.mean(np.maximum(ql * (y - q[:, j]), (ql - 1) * (y - q[:, j]))) for j, ql in enumerate(QL)])
    return {"WQL": float(2 * pin / np.mean(np.abs(y))),                  # wazona strata kwantylowa (pinball / srednie zuzycie)
            "pokrycie_80%": float(100 * np.mean((y >= q[:, 0]) & (y <= q[:, -1]))),
            "szerokosc_80%": float(np.mean(q[:, -1] - q[:, 0]))}


# tabela wszystkich przebiegow i rodzin
wiersze = []
for k in P:
    m_all, m_bs = miary(P[k]), miary(P[k], ok_bs)
    r = {"model": k, "rodzina": rodzina(k), "typ": typ(k), "par_M": meta.get(k, {}).get("par_M", np.nan),
         **m_all, "MAE_bez_stalych": m_bs["MAE"], "RMSE_bez_stalych": m_bs["RMSE"], "R2_bez_stalych": m_bs["R2"],
         "MAE_top10_bez_stalych": m_bs["MAE_top10"],
         "czas_prognozy_s": meta.get(k, {}).get("pred_s_per_forecast", np.nan),
         "fallback_udzial": meta.get(k, {}).get("fallback_udzial", np.nan)}
    if k in QQ:
        r.update(prob(QQ[k]))
    wiersze.append(r)
tab = pd.DataFrame(wiersze)
tab.round(4).to_csv(OUT / "llm_miary_wszystkie_przebiegi.csv", index=False)
agg_kol = [c for c in tab.columns if c not in ("model", "rodzina", "typ")]
fam = tab.groupby("rodzina")[agg_kol].median()
fam.insert(0, "typ", tab.groupby("rodzina")["typ"].first())
fam = fam.sort_values("MAE")
fam.round(4).to_csv(OUT / "llm_miary.csv")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("\nMIARY NA ZBIORZE TESTOWYM (mediana po przebiegach; kW):")
print(fam[["typ", "MSE", "RMSE", "MAE", "WAPE_%", "R2", "MAE_top10", "bias", "std_prognozy", "korelacja"]].round(4).to_string())
print("\nODPORNOSC: miary bez odcinkow o stalym odczycie licznika:")
print(fam[["typ", "MAE", "MAE_bez_stalych", "RMSE", "RMSE_bez_stalych", "R2", "R2_bez_stalych"]].round(4).to_string())
if fam[["WQL", "pokrycie_80%"]].notna().any().any():
    print("\nMIARY PROBABILISTYCZNE (przedzial 10-90%; nominalne pokrycie 80%):")
    print(fam[fam["WQL"].notna()][["WQL", "pokrycie_80%", "szerokosc_80%"]].round(3).to_string())
if "fallback_udzial" in fam and fam["fallback_udzial"].notna().any():
    print("\nUdzial godzin, ktorych LLM nie zwrocil w poprawnym formacie (uzupelnione zuzyciem z ostatniej doby):")
    print((100 * fam[fam["fallback_udzial"].notna()]["fallback_udzial"]).round(1).to_string())

# modele reprezentatywne: dla rodzin z wieloma ziarnami - przebieg o medianowym MAE
rep = {}
for f, g in tab.groupby("rodzina"):
    g = g.sort_values("MAE")
    rep[f] = g.iloc[len(g) // 2]["model"]
klasyczne = [f for f in rep if typ(rep[f]) == "klasyczny"]
nowe = [f for f in rep if typ(rep[f]) in ("TSFM", "LLM")]
najl_kl = min(klasyczne, key=lambda f: fam.loc[f, "MAE"])
najl_tsfm = min([f for f in nowe if typ(rep[f]) == "TSFM"], key=lambda f: fam.loc[f, "MAE"], default=None)
najl_llm = min([f for f in nowe if typ(rep[f]) == "LLM"], key=lambda f: fam.loc[f, "MAE"], default=None)
print("\nNajlepszy model klasyczny: %s | najlepszy TSFM: %s | najlepszy LLM: %s" % (najl_kl, najl_tsfm, najl_llm))

# ---------------------------------------------------------------- MAE wg doby horyzontu i godziny doby
czas = pd.DatetimeIndex(pv.wczytaj().index.to_numpy()[O[:, None] + np.arange(H)[None, :]].ravel())
godz = np.asarray(czas.hour).reshape(Y.shape)
dni = (np.arange(H) // 24)[None, :].repeat(nW, 0)
pokaz = [f for f in (["Naiwna_24h", najl_kl] + nowe) if f in rep]
pokaz = list(dict.fromkeys(pokaz))
t_dni = pd.DataFrame({f: [np.abs(Y - P[rep[f]])[ok & (dni == d)].mean() for d in range(7)] for f in pokaz},
                     index=["doba %d" % (d + 1) for d in range(7)])
t_godz = pd.DataFrame({f: [np.abs(Y - P[rep[f]])[ok & (godz == g)].mean() for g in range(24)] for f in pokaz})
t_dni.round(4).to_csv(OUT / "llm_mae_wg_doby.csv")
t_godz.round(4).to_csv(OUT / "llm_mae_wg_godziny.csv")
print("\nMAE wg doby horyzontu [kW]:\n", t_dni.round(4).to_string())

# ---------------------------------------------------------------- test Diebolda-Mariano
def strata(p, maska):
    e2 = np.where(maska, (Y - p) ** 2, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmean(e2, axis=1)


odn = [(BAZA, "srednia sezonowa"), (najl_kl, "najlepszy klasyczny")] + ([("Naiwna_24h", "Naiwna_24h")] if "Naiwna_24h" in rep else [])
dm_rows = []
for f in nowe:
    for ref, opis in odn:
        if ref not in rep or ref == f:
            continue
        for etykieta, maska in (("wszystkie godziny", ok), ("bez stalych odczytow", ok_bs)):
            s, p = pv._dm(strata(P[rep[f]], maska), strata(P[rep[ref]], maska), R.get("stride", pv.TEST_STRIDE))
            dm_rows.append({"model": f, "wzgledem": ref, "opis": opis, "godziny": etykieta, "DM": s, "p_value": p})
dm = pd.DataFrame(dm_rows)
dm.round(4).to_csv(OUT / "llm_test_DM.csv", index=False)
print("\nTest Diebolda-Mariano (strata kwadratowa; DM < 0 = model z kolumny 'model' lepszy od odniesienia):")
print(dm.round(3).to_string(index=False))

# ---------------------------------------------------------------- wykresy
KOL = {}
pal = plt.get_cmap("tab10")
for i, f in enumerate(pokaz):
    KOL[f] = pal(i % 10)
KOL["rzeczywiste"] = "tab:blue"
if najl_kl in KOL:
    KOL[najl_kl] = "tab:red"
STYL = {"klasyczny": "--", "TSFM": "-", "LLM": "-"}

wazne = [i for i in range(nW) if np.nanstd(Y[i]) > 0.01]
sr = np.array([np.nanmean(Y[i]) for i in wazne])
k = wazne[int(np.argsort(sr)[len(sr) // 2])]                  # tydzien o medianowym zuzyciu (bez stalego odczytu)
czas2 = czas.to_numpy().reshape(Y.shape)
wyb = [f for f in [najl_kl, najl_tsfm, najl_llm] if f]

# 1) caly test + przykladowy tydzien
fig, ax = plt.subplots(2, 1, figsize=(13, 8))
ax[0].plot(czas2.ravel(), Y.ravel(), color=KOL["rzeczywiste"], lw=1, label="rzeczywiste")
ax[1].plot(czas2[k], Y[k], "o-", ms=3, color=KOL["rzeczywiste"], label="rzeczywiste")
for f in wyb:
    ax[0].plot(czas2.ravel(), P[rep[f]].ravel(), lw=1, color=KOL[f], label=f)
    ax[1].plot(czas2[k], P[rep[f]][k], lw=2, color=KOL[f], label=f)
ax[0].set_title("Prognozy na calym zbiorze testowym (%d tygodni)" % nW)
ax[1].set_title("Przykladowy tydzien (od %s)" % pd.Timestamp(czas2[k][0]).strftime("%Y-%m-%d"))
for a in ax:
    a.set_ylabel("zuzycie [kW]"); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "llm_prognoza_vs_rzeczywiste.png", dpi=150); plt.close()

# 2) rozrzut dla wszystkich TSFM/LLM
n_n = len(nowe)
kol_n = min(3, n_n)
wie_n = int(np.ceil(n_n / kol_n))
fig, ax = plt.subplots(wie_n, kol_n, figsize=(5 * kol_n, 5 * wie_n), sharex=True, sharey=True, squeeze=False)
g = max(Y[ok].max(), max(P[rep[f]][ok].max() for f in nowe))
for i, f in enumerate(nowe):
    a = ax[i // kol_n][i % kol_n]
    m = miary(P[rep[f]])
    a.scatter(Y[ok], P[rep[f]][ok], s=5, alpha=.3, color=KOL.get(f, "tab:gray"))
    a.plot([0, g], [0, g], "k--")
    a.set_title("%s: R² = %.3f, MSE = %.4f" % (f, m["R2"], m["MSE"]), fontsize=10)
    a.set_xlabel("zuzycie rzeczywiste [kW]"); a.set_ylabel("prognoza [kW]"); a.grid(alpha=.3)
for j in range(n_n, wie_n * kol_n):
    ax[j // kol_n][j % kol_n].axis("off")
plt.tight_layout(); plt.savefig(OUT / "llm_rozrzut.png", dpi=150); plt.close()

# 3) MAE wg doby horyzontu i wg godziny
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for f in pokaz:
    st = STYL[typ(rep[f])]
    ax[0].plot(range(1, 8), t_dni[f].to_numpy(), "o" + st, color=KOL[f], label=f)
    ax[1].plot(range(24), t_godz[f].to_numpy(), st, color=KOL[f], label=f)
ax[0].set_xlabel("doba horyzontu prognozy"); ax[0].set_ylabel("MAE [kW]"); ax[0].set_title("Blad a horyzont"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
ax[1].set_xlabel("godzina doby"); ax[1].set_ylabel("MAE [kW]"); ax[1].set_title("Blad a pora doby"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "llm_mae_horyzont_godzina.png", dpi=150); plt.close()

# 4) slupki: MAE i RMSE (wszystkie godziny i bez stalych odczytow)
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
KT = {"klasyczny": "#9e9e9e", "TSFM": "#1f77b4", "LLM": "#ff7f0e"}
for a, (kol, kol_bs, nazwa) in zip(ax, [("MAE", "MAE_bez_stalych", "MAE [kW]"), ("RMSE", "RMSE_bez_stalych", "RMSE [kW]")]):
    f_sort = fam.sort_values(kol)
    x = np.arange(len(f_sort))
    a.bar(x - 0.2, f_sort[kol], 0.4, color=[KT[t] for t in f_sort["typ"]], label="wszystkie godziny")
    a.bar(x + 0.2, f_sort[kol_bs], 0.4, color=[KT[t] for t in f_sort["typ"]], alpha=.45, hatch="//", label="bez odcinkow o stalym odczycie")
    a.set_xticks(x); a.set_xticklabels(f_sort.index, rotation=60, ha="right", fontsize=8)
    a.set_ylabel(nazwa); a.grid(alpha=.3, axis="y"); a.set_title(nazwa + " modeli (szary: klasyczne, niebieski: TSFM, pomaranczowy: LLM)", fontsize=9)
    a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "llm_porownanie_modeli.png", dpi=150); plt.close()

# 5) wachlarz kwantyli w przykladowym tygodniu
z_kw = [f for f in nowe if rep[f] in QQ][:4]
if z_kw:
    fig, ax = plt.subplots(len(z_kw), 1, figsize=(13, 3.6 * len(z_kw)), squeeze=False)
    for i, f in enumerate(z_kw):
        a = ax[i][0]
        q = QQ[rep[f]][k]
        a.fill_between(czas2[k], q[:, 0], q[:, -1], alpha=.3, color=KOL.get(f, "tab:gray"), label="przedzial 10-90%")
        a.plot(czas2[k], q[:, 1], color=KOL.get(f, "tab:gray"), lw=2, label="mediana prognozy")
        a.plot(czas2[k], Y[k], "o-", ms=3, color=KOL["rzeczywiste"], label="rzeczywiste")
        a.set_title("%s: przedzial predykcji 80%%" % f, fontsize=10); a.set_ylabel("zuzycie [kW]"); a.legend(fontsize=8); a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT / "llm_kwantyle_tydzien.png", dpi=150); plt.close()

    # 6) kalibracja: pokrycie przedzialu 80%
    f2 = fam[fam["pokrycie_80%"].notna()]
    plt.figure(figsize=(8, 5))
    plt.bar(range(len(f2)), f2["pokrycie_80%"], color=[KT[t] for t in f2["typ"]])
    plt.axhline(80, color="k", ls="--", label="nominalne 80%")
    plt.xticks(range(len(f2)), f2.index, rotation=45, ha="right")
    plt.ylabel("odsetek godzin w przedziale [%]"); plt.title("Kalibracja przedzialu 10-90%"); plt.legend(); plt.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig(OUT / "llm_kalibracja.png", dpi=150); plt.close()

# 7) koszt a dokladnosc: czas jednej prognozy vs MAE
plt.figure(figsize=(8, 5.5))
for f, r in fam.iterrows():
    t = max(float(r["czas_prognozy_s"]), 1e-5) if pd.notna(r["czas_prognozy_s"]) else np.nan
    if np.isnan(t):
        continue
    plt.scatter(t, r["MAE"], s=60, color=KT[r["typ"]])
    plt.annotate(f, (t, r["MAE"]), fontsize=8, xytext=(4, 3), textcoords="offset points")
plt.xscale("log"); plt.xlabel("czas jednej prognozy 168 h [s] (skala log)"); plt.ylabel("MAE [kW]")
plt.title("Dokladnosc a koszt obliczen"); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "llm_czas_vs_blad.png", dpi=150); plt.close()

# 8) rozklad bledow
plt.figure(figsize=(9, 5))
bins = np.linspace(-1.5, 1.5, 61)
for f in wyb:
    e = (P[rep[f]] - Y)[ok]
    plt.hist(np.clip(e, -1.5, 1.5), bins=bins, histtype="step", lw=1.8, color=KOL[f], label="%s (sredni blad %+.3f)" % (f, e.mean()))
plt.xlabel("blad prognozy = prognoza - rzeczywiste [kW]"); plt.ylabel("liczba godzin"); plt.title("Rozklad bledow (wartosci skrajne zsumowane w pierwszym i ostatnim slupku)")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(OUT / "llm_bledy_hist.png", dpi=150); plt.close()

print("\nZapisano pliki llm_* w:", OUT)
