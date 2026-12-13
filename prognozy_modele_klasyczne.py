# -*- coding: utf-8 -*-
"""
Prognoza zużycia energii 
Horyzont: 168 h (7 dni), historia: 168 h.  Modele: punkty odniesienia, ARIMA(SARIMAX),
Random Forest, XGBoost, LightGBM, LSTM, GRU.
"""
import os, sys, time, math, pickle, re, warnings
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd

# ====================================================================================
# KONFIGURACJA PARAMETRÓW
# ====================================================================================
DATA_DIR = Path(os.environ.get(
    "DANE_DIR", r"dane"))
OUT_DIR = DATA_DIR / "wyniki"
CONS_FILE, PRICE_FILE, WEATHER_FILE = "CLEAN_Lerta_House3.csv", "Poland.csv", "pogoda.csv"
START, END = "2020-02-27", "2021-07-19"      # okres analizy (UTC)

HORIZON, HISTORY = 168, 168                  # prognoza 7 dni na podstawie 7 dni
SPLIT = (0.6, 0.2, 0.2)                      # trening / walidacja / test (chronologicznie)
TRAIN_STRIDE, VAL_STRIDE, TEST_STRIDE = 24, 24, 168   
MIN_ORIGIN = 336                           
USE_FUTURE_PRICE = True  
USE_WEATHER = True        
SEED = 42
WEATHER_TZ = "Europe/Warsaw"   # strefa czasowa 
END_MODEL = "2021-03-31 23:00"   # koniec okresu do modelowania
MAX_GAP_H = 168            # luka w zużyciu >= 7 dni uznawana za "długą"
CUT_AT_FIRST_LONG_GAP = True   # przytnij zbiór do początku pierwszej długiej luki
DEBUG = False              # True = bardzo mały test

# parametry pomocnicze zależne od DEBUG
N_EST = 100 if DEBUG else 2000               # maks. liczba drzew (LightGBM/XGBoost, z early stopping)
RF_TREES = 30 if DEBUG else 300
MAX_TEST = 3 if DEBUG else None              # ogranicz liczbę okien testowych
ARIMA_TRAIN_DAYS, ARIMA_CONTEXT_H, ARIMA_FOURIER_K = 90, 24 * 21, 3
EPOCHS, PATIENCE, BATCH, HIDDEN = (3 if DEBUG else 60), 8, 64, 64
DEEP_SEEDS = [0] if DEBUG else [0, 1, 2]
DEEP_STRIDE = 6                              # krok okien uczących dla sieci (więcej próbek)

PRED_FILE = OUT_DIR / "pred_test.pkl"
DATA_PKL = DATA_DIR / "zbior_godzinowy.pkl"


# ====================================================================================
# POMOCNICZE: czas, kalendarz, święta
# ====================================================================================
def _czas(s):
    from pandas.api.types import is_numeric_dtype
    return pd.to_datetime(s, unit="s", utc=True) if is_numeric_dtype(s) else pd.to_datetime(s, utc=True)


def swieta_pl(lata):
    from dateutil.easter import easter
    dni = set()
    for r in lata:
        for m, d in [(1, 1), (1, 6), (5, 1), (5, 3), (8, 15), (11, 1), (11, 11), (12, 25), (12, 26)]:
            dni.add(pd.Timestamp(int(r), m, d).date())
        e = easter(int(r))
        for k in (0, 1, 49, 60):               # Wielkanoc, poniedziałek, Zielone Świątki, Boże Ciało
            dni.add(e + timedelta(days=k))
    return dni


def kalendarz(index_utc):
    """Cechy kalendarzowe w czasie lokalnym Europe/Warsaw dla indeksu UTC (bez strefy)."""
    loc = index_utc.tz_localize("UTC").tz_convert("Europe/Warsaw")
    sw = swieta_pl(set(loc.year))
    cal = pd.DataFrame({"hour": loc.hour.to_numpy(), "dow": loc.day_of_week.to_numpy()}, index=index_utc)
    cal["holiday"] = np.array([d in sw for d in loc.date], dtype=int)
    cal["weekend"] = (cal["dow"] >= 5).astype(int)
    return cal


def przytnij(df):
    if END_MODEL:
        df = df.loc[:END_MODEL]
    na = df["y"].isna().to_numpy(); n = len(na); i = 0; cut = None
    while i < n:
        if na[i]:
            j = i
            while j < n and na[j]:
                j += 1
            if j - i >= MAX_GAP_H:
                print("  długa luka w zużyciu: %s -> %s (%d h)" % (df.index[i], df.index[j - 1], j - i))
                if cut is None:
                    cut = i
            i = j
        else:
            i += 1
    if CUT_AT_FIRST_LONG_GAP and cut is not None and cut > 24 * 90:
        print("  PRZYCIĘTO zbiór do %s (%d z %d godzin)" % (df.index[cut - 1], cut, n))
        df = df.iloc[:cut]
    return df


def znajdz_plik_pogody():
    p = DATA_DIR / WEATHER_FILE
    if p.exists():
        return p
    kand = sorted(DATA_DIR.glob("*pogod*.csv")) + sorted(DATA_DIR.glob("*pogod*.CSV"))
    return kand[0] if kand else None


def dolacz_pogode(df):
    """Dodanie zmiennych pogodowych"""
    p = znajdz_plik_pogody()
    if not USE_WEATHER or p is None:
        print("pogoda: brak pliku (szukano %s i *pogod*.csv w %s) – model bez pogody" % (WEATHER_FILE, DATA_DIR))
        return df
    w = pd.read_csv(p, sep=None, engine="python")
    t = pd.to_datetime(w["time"])
    if WEATHER_TZ and WEATHER_TZ != "UTC":
        t = t.dt.tz_localize(WEATHER_TZ, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    else:
        t = t.dt.tz_localize("UTC")
    w["time"] = t.dt.tz_localize(None)
    w = w.dropna(subset=["time"]).drop_duplicates("time").set_index("time").sort_index()
    out = df.copy()
    for c in w.columns:
        out["w_" + c] = pd.to_numeric(w[c], errors="coerce").reindex(out.index).interpolate(limit=3)
    print("pogoda: dołączono z pliku %s: %s" % (p.name, [c for c in out.columns if c.startswith("w_")]))
    return out


def wczytaj():
    if not DATA_PKL.exists():
        sys.exit("Brak %s – najpierw uruchom etap 'dane'." % DATA_PKL)
    df = pd.read_pickle(DATA_PKL).asfreq("h")
    if not any(c.startswith("w_") for c in df.columns):
        df = dolacz_pogode(df)
    return przytnij(df)


def podzial(n):
    a = int(n * SPLIT[0]); b = int(n * (SPLIT[0] + SPLIT[1]))
    return a, b


def pochodzenia(lo, hi, krok):
    """Pozycje pierwszej godziny prognozy, dla których cały horyzont mieści się w [lo, hi)."""
    return np.arange(lo, hi - HORIZON + 1, krok)


# ====================================================================================
# ETAP 1: ZBIÓR GODZINOWY (zużycie energii + ceny energii + pogoda)
# ====================================================================================
def zuzycie_godzinowe():
    plik = DATA_DIR / CONS_FILE
    kol = pd.read_csv(plik, nrows=0).columns.tolist()
    tcol = kol[0]
    acol = next(c for c in kol if "AGGREG" in str(c).upper())
    t0 = _czas(pd.read_csv(plik, usecols=[tcol], nrows=5000)[tcol])
    dt = float(t0.diff().dt.total_seconds().median())
    prog = 0.5 * 3600.0 / dt                    # godzina ważna, gdy ≥ 50% próbek
    print("kolumna czasu: %s | moc: %s | próbkowanie: %.0f s | próg ważności godziny: %.0f próbek" % (tcol, acol, dt, prog))
    S = pd.Series(dtype="float64"); N = pd.Series(dtype="float64")
    for ch in pd.read_csv(plik, usecols=[tcol, acol], chunksize=1_000_000):
        t = _czas(ch[tcol])
        w = ch[acol].astype("float64").where(ch[acol] > 0)      # 0 = luka uzupełniona zerami -> brak
        g = w.groupby(t.dt.floor("h"))
        S = S.add(g.sum(), fill_value=0); N = N.add(g.count(), fill_value=0)
        del ch, t, w, g
    idx = pd.date_range(S.index.min(), S.index.max(), freq="h")
    S, N = S.reindex(idx, fill_value=0), N.reindex(idx, fill_value=0)
    x = (S / N.where(N >= prog)) / 1000.0        # średnia moc godzinowa [kW]
    x.index = x.index.tz_convert("UTC").tz_localize(None)
    return x


def ceny_godzinowe():
    raw = pd.read_csv(DATA_DIR / PRICE_FILE, usecols=["Datetime (UTC)", "Price (EUR/MWhe)"])
    raw["t"] = pd.to_datetime(raw["Datetime (UTC)"], utc=True).dt.tz_localize(None)
    s = raw.set_index("t")["Price (EUR/MWhe)"].astype("float64").sort_index()
    return s[~s.index.duplicated()]


def etap_dane():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    x, p = zuzycie_godzinowe(), ceny_godzinowe()
    full = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=23), freq="h")
    df = pd.DataFrame(index=full)
    df["y"] = x.reindex(full)
    df["price"] = p.reindex(full).interpolate(limit=6)
    df["price_rel"] = df["price"] / df["price"].rolling(168, min_periods=24).mean()   # cena względna (przyczynowo)
    df = dolacz_pogode(df)
    first, last = df["y"].first_valid_index(), df["y"].last_valid_index()
    df = df.loc[first:last]
    df.to_pickle(DATA_PKL)
    n = len(df); a, b = podzial(n)
    print("\nZbiór: %d godzin | %s -> %s (UTC) | braki zużycia: %.1f%%" % (n, df.index[0], df.index[-1], 100 * df["y"].isna().mean()))
    for nazwa, s, e in (("trening", 0, a), ("walidacja", a, b), ("test", b, n)):
        sub = df.iloc[s:e]
        print("  %-10s %5d h  %s -> %s | braki y: %4.1f%% | średnia y: %.3f kW" % (
            nazwa, len(sub), sub.index[0].date(), sub.index[-1].date(), 100 * sub["y"].isna().mean(), sub["y"].mean()))
    print("Zapisano:", DATA_PKL)


def etap_pogoda():
    import urllib.request, json
    LAT, LON = 52.23, 21.01              
    zmienne = "temperature_2m,relative_humidity_2m,wind_speed_10m,shortwave_radiation"
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s&start_date=%s&end_date=%s"
           "&hourly=%s&timezone=UTC" % (LAT, LON, START, END, zmienne))
    with urllib.request.urlopen(url, timeout=60) as r:
        h = json.load(r)["hourly"]
    pd.DataFrame(h).to_csv(DATA_DIR / WEATHER_FILE, index=False)
    print("Zapisano", DATA_DIR / WEATHER_FILE, "| kolumny:", list(h.keys()))


# ====================================================================================
# CECHY DLA MODELI TABELARYCZNYCH (jeden wiersz = para: okno prognozy x krok h)
# ====================================================================================
def _take(arr, idx):
    out = np.full(idx.shape, np.nan)
    ok = (idx >= 0) & (idx < len(arr))
    out[ok] = arr[idx[ok]]
    return out


def _nanmean(a, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=axis)


def zbuduj(df, O):

    y = df["y"].to_numpy(float); pr = df["price_rel"].to_numpy(float); price = df["price"].to_numpy(float)
    cal = kalendarz(df.index)
    H = np.arange(1, HORIZON + 1)
    T = O[:, None] + H[None, :] - 1                         
    W = np.stack([y[o - HISTORY:o] for o in O])           
    PW = np.stack([pr[o - HISTORY:o] for o in O])
    lagday = _take(y, T - 24 * np.ceil(H / 24).astype(int)[None, :])   
    cols = {
        "h": np.tile(H, (len(O), 1)),
        "hour": cal["hour"].to_numpy()[T], "dow": cal["dow"].to_numpy()[T],
        "holiday": cal["holiday"].to_numpy()[T], "weekend": cal["weekend"].to_numpy()[T],
        "hour_sin": np.sin(2 * np.pi * cal["hour"].to_numpy()[T] / 24),
        "hour_cos": np.cos(2 * np.pi * cal["hour"].to_numpy()[T] / 24),
        "lag168": _take(y, T - 168), "lag336": _take(y, T - 336), "lagday": lagday,
        "savg4": _nanmean(np.stack([_take(y, T - 168 * k) for k in range(1, 5)]), 0),
        "last1": np.repeat(W[:, -1:], HORIZON, 1),
        "mean24": np.repeat(_nanmean(W[:, -24:], 1)[:, None], HORIZON, 1),
        "mean168": np.repeat(_nanmean(W, 1)[:, None], HORIZON, 1),
        "std24": np.repeat(_nan_std(W[:, -24:])[:, None], HORIZON, 1),
        "miss168": np.repeat(np.isnan(W).mean(1)[:, None], HORIZON, 1),
        "price_lag168": _take(pr, T - 168),
        "price_mean24": np.repeat(_nanmean(PW[:, -24:], 1)[:, None], HORIZON, 1),
    }
    if USE_FUTURE_PRICE:
        cols["price_t"] = price[T]; cols["price_rel_t"] = pr[T]
    for c in [c for c in df.columns if c.startswith("w_")]:
        cols[c + "_t"] = df[c].to_numpy(float)[T]
    X = pd.DataFrame({k: v.ravel() for k, v in cols.items()})
    return X, y[T]


def _nan_std(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanstd(a, axis=1)


# ====================================================================================
# METRYKI I ZAPIS WYNIKÓW
# ====================================================================================
def metryki(Y, P, thr=None, maska=None):
    m = ~np.isnan(Y) & ~np.isnan(P)
    if maska is not None:
        m &= maska
    e = (Y - P)[m]; yy = Y[m]
    out = {"n": int(m.sum()), "MAE": float(np.abs(e).mean()), "MSE": float((e ** 2).mean()),
           "RMSE": float(np.sqrt((e ** 2).mean())), "WAPE": float(np.abs(e).sum() / np.abs(yy).sum())}
    if thr is not None:
        top = yy >= thr
        out["MAE_top10"] = float(np.abs(e[top]).mean()) if top.any() else np.nan
    return out


def zapisz_wyniki(nazwa, P, fit_s, pred_s, O, Y, thr, extra=None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    R = {"O": O, "Y": Y, "thr": thr, "stride": TEST_STRIDE, "P": {}, "meta": {}}
    if PRED_FILE.exists():
        with open(PRED_FILE, "rb") as f:
            old = pickle.load(f)
        if np.array_equal(old["O"], O):
            R = old
        else:
            print("UWAGA: zmienił się zestaw okien testowych.")
    R["P"][nazwa] = P
    R["meta"][nazwa] = {"fit_s": fit_s, "pred_s_per_forecast": pred_s / max(1, len(O)), **(extra or {})}
    with open(PRED_FILE, "wb") as f:
        pickle.dump(R, f)
    m = metryki(Y, P, thr)
    print("  %-22s MAE=%.4f RMSE=%.4f WAPE=%.3f | trening %.1fs, prognoza %.3fs" % (
        nazwa, m["MAE"], m["RMSE"], m["WAPE"], fit_s, pred_s / max(1, len(O))))


def _mae(Y, P):
    m = ~np.isnan(Y) & ~np.isnan(P)
    return float(np.abs(Y - P)[m].mean())


# ====================================================================================
# ETAP 2: MODELE KLASYCZNE
# ====================================================================================
def _arima(df, a, b, Ote):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    cal = kalendarz(df.index)
    how = (cal["dow"] * 24 + cal["hour"]).to_numpy()
    cols = {}
    for k in range(1, ARIMA_FOURIER_K + 1):
        cols["sin%d" % k] = np.sin(2 * np.pi * k * how / 168); cols["cos%d" % k] = np.cos(2 * np.pi * k * how / 168)
    ex = pd.DataFrame(cols, index=df.index)
    y = df["y"]
    s = max(0, b - 24 * ARIMA_TRAIN_DAYS)
    t0 = time.time()
    mod = SARIMAX(y.iloc[s:b], exog=ex.iloc[s:b], order=(1, 0, 1), seasonal_order=(1, 1, 0, 24),
                  enforce_stationarity=False, enforce_invertibility=False)
    res = mod.fit(disp=False, maxiter=50)
    fit_s = time.time() - t0
    P = np.full((len(Ote), HORIZON), np.nan)
    t1 = time.time()
    for i, o in enumerate(Ote):
        c0 = max(0, o - ARIMA_CONTEXT_H)
        try:
            r2 = res.apply(y.iloc[c0:o], exog=ex.iloc[c0:o], refit=False)
            f = r2.forecast(steps=HORIZON, exog=ex.iloc[o:o + HORIZON])
            P[i] = np.clip(np.asarray(f, float), 0, None)
        except Exception as e:
            print("   ARIMA: okno %d nieudane (%s)" % (i, type(e).__name__))
    return P, fit_s, time.time() - t1


def _rf(Xtr, ytr, Xva, yva, Xtv, ytv, Xte):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    mk = lambda msl: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
        n_estimators=RF_TREES, min_samples_leaf=msl, max_features=0.5, n_jobs=-1, random_state=SEED))
    t0 = time.time(); best = (np.inf, None)
    for msl in ([20] if DEBUG else [5, 20, 50]):
        m = mk(msl).fit(Xtr, ytr)
        sc = np.abs(m.predict(Xva) - yva).mean()
        print("   RF min_samples_leaf=%d  val MAE=%.4f" % (msl, sc))
        if sc < best[0]:
            best = (sc, msl)
    m = mk(best[1]).fit(Xtv, ytv); fit_s = time.time() - t0
    t1 = time.time(); P = np.clip(m.predict(Xte), 0, None)
    return P, fit_s, time.time() - t1, {"val_MAE": float(best[0]), "min_samples_leaf": best[1]}


def _lgbm(Xtr, ytr, Xva, yva, Xtv, ytv, Xte):
    import lightgbm as lgb
    kw = dict(learning_rate=0.05, min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1)
    t0 = time.time(); best = (np.inf, None, None)
    for nl in ([31] if DEBUG else [15, 31, 63]):
        m = lgb.LGBMRegressor(n_estimators=N_EST, num_leaves=nl, **kw)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="l1", callbacks=[lgb.early_stopping(50, verbose=False)])
        sc = float(m.best_score_["valid_0"]["l1"]); print("   LightGBM num_leaves=%d  val MAE=%.4f  iter=%d" % (nl, sc, m.best_iteration_))
        if sc < best[0]:
            best = (sc, nl, int(m.best_iteration_))
    m = lgb.LGBMRegressor(n_estimators=max(50, best[2]), num_leaves=best[1], **kw).fit(Xtv, ytv)
    fit_s = time.time() - t0
    t1 = time.time(); P = np.clip(m.predict(Xte), 0, None)
    return P, fit_s, time.time() - t1, {"val_MAE": best[0], "num_leaves": best[1], "n_iter": best[2]}


def _xgb(Xtr, ytr, Xva, yva, Xtv, ytv, Xte):
    import xgboost as xgb
    kw = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
              tree_method="hist", n_jobs=-1, random_state=SEED)
    t0 = time.time(); best = (np.inf, None, None)
    for md in ([6] if DEBUG else [4, 6, 8]):
        m = xgb.XGBRegressor(n_estimators=N_EST, max_depth=md, early_stopping_rounds=50, eval_metric="mae", **kw)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        sc = float(m.best_score); print("   XGBoost max_depth=%d  val MAE=%.4f  iter=%d" % (md, sc, m.best_iteration))
        if sc < best[0]:
            best = (sc, md, int(m.best_iteration))
    m = xgb.XGBRegressor(n_estimators=best[2] + 1, max_depth=best[1], **kw).fit(Xtv, ytv)
    fit_s = time.time() - t0
    t1 = time.time(); P = np.clip(m.predict(Xte), 0, None)
    return P, fit_s, time.time() - t1, {"val_MAE": best[0], "max_depth": best[1], "n_iter": best[2]}


def etap_klasyczne():
    df = wczytaj(); n = len(df); a, b = podzial(n)
    Otr = pochodzenia(MIN_ORIGIN, a, TRAIN_STRIDE)
    Ova = pochodzenia(a, b, VAL_STRIDE)
    Otv = pochodzenia(MIN_ORIGIN, b, TRAIN_STRIDE)           # trening + walidacja
    Ote = pochodzenia(b, n, TEST_STRIDE)
    if MAX_TEST:
        Ote = Ote[:MAX_TEST]
    print("Okna: trening %d, walidacja %d, trening+walidacja %d, test %d" % (len(Otr), len(Ova), len(Otv), len(Ote)))
    Xtr, Ytr = zbuduj(df, Otr); Xva, Yva = zbuduj(df, Ova); Xtv, Ytv = zbuduj(df, Otv); Xte, Yte = zbuduj(df, Ote)
    ytr, yva, ytv = Ytr.ravel(), Yva.ravel(), Ytv.ravel()
    ok = lambda v: ~np.isnan(v)
    mtr, mva, mtv = ok(ytr), ok(yva), ok(ytv)
    thr = float(np.nanquantile(df["y"].to_numpy()[:a], 0.9))
    mu = float(np.nanmean(df["y"].to_numpy()[:a]))
    print("Próg górnego decyla zużycia (zbiór uczący): %.3f kW | średnia: %.3f kW" % (thr, mu))
    print("Ważne wartości docelowe: trening %.0f%%, walidacja %.0f%%, test %.0f%%\n" % (
        100 * mtr.mean(), 100 * mva.mean(), 100 * ok(Yte).mean()))
    sh = (len(Ote), HORIZON)

    # --- prognozy bazowych modeli ---
    for nazwa, kol in (("Naiwna_168h", "lag168"), ("Naiwna_24h", "lagday"), ("SredniaSezonowa_4tyg", "savg4")):
        t1 = time.time(); p = Xte[kol].to_numpy(float)
        p = np.where(np.isnan(p), Xte["mean168"].to_numpy(float), p); p = np.where(np.isnan(p), mu, p)
        zapisz_wyniki(nazwa, p.reshape(sh), 0.0, time.time() - t1, Ote, Yte, thr)

    # --- ARIMA (SARIMAX) ---
    try:
        P, f_s, p_s = _arima(df, a, b, Ote)
        zapisz_wyniki("ARIMA", P, f_s, p_s, Ote, Yte, thr)
    except ImportError:
        print("ARIMA pominięta: brak pakietu statsmodels")

    # --- modele drzewiaste ---
    args = (Xtr[mtr], ytr[mtr], Xva[mva], yva[mva], Xtv[mtv], ytv[mtv], Xte)
    for nazwa, fun in (("RandomForest", _rf), ("XGBoost", _xgb), ("LightGBM", _lgbm)):
        try:
            print(nazwa + ":")
            P, f_s, p_s, ex = fun(*args)
            zapisz_wyniki(nazwa, P.reshape(sh), f_s, p_s, Ote, Yte, thr, ex)
        except ImportError as e:
            print("  %s pominięty: brak pakietu (%s)" % (nazwa, e))
    print("\nWyniki zapisano w", PRED_FILE)


# ====================================================================================
# ETAP 3: Modele LSTM i GRU (PyTorch) – prognoza bezpośrednia 168 h, funkcja straty z maską braków
# ====================================================================================
def kanaly(df, a):
    y = df["y"].to_numpy(float)
    mu, sd = np.nanmean(y[:a]), np.nanstd(y[:a])
    ys = (y - mu) / sd
    cal = kalendarz(df.index)
    h, d = cal["hour"].to_numpy(), cal["dow"].to_numpy()
    kal = np.column_stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                           np.sin(2 * np.pi * d / 7), np.cos(2 * np.pi * d / 7), cal["holiday"].to_numpy()])
    def z(v):
        v = np.asarray(v, float); m, s = np.nanmean(v[:a]), np.nanstd(v[:a])
        return np.nan_to_num((v - m) / (s if s > 0 else 1.0))
    pr = z(df["price_rel"].to_numpy(float))
    wea = [z(df[c].to_numpy(float)) for c in df.columns if c.startswith("w_")]
    fut = [kal] + ([pr[:, None]] if USE_FUTURE_PRICE else []) + [w[:, None] for w in wea]
    C_fut = np.hstack(fut)
    C_in = np.hstack([np.nan_to_num(ys)[:, None], (~np.isnan(ys)).astype(float)[:, None], pr[:, None], kal]
                     + [w[:, None] for w in wea])
    return C_in.astype("float32"), C_fut.astype("float32"), ys, mu, sd


def okna(C_in, C_fut, ys, O):
    ii = O[:, None] + np.arange(-HISTORY, 0)[None, :]
    ff = O[:, None] + np.arange(0, HORIZON)[None, :]
    Yt = ys[ff]
    return C_in[ii], C_fut[ff], np.nan_to_num(Yt).astype("float32"), (~np.isnan(Yt)).astype("float32")


def etap_glebokie():
    import torch, torch.nn as nn
    df = wczytaj(); n = len(df); a, b = podzial(n)
    C_in, C_fut, ys, mu, sd = kanaly(df, a)
    Otr = pochodzenia(MIN_ORIGIN, a, DEEP_STRIDE); Ova = pochodzenia(a, b, VAL_STRIDE); Ote = pochodzenia(b, n, TEST_STRIDE)
    if MAX_TEST:
        Ote = Ote[:MAX_TEST]
    Xtr, Ftr, Ytr, Mtr = okna(C_in, C_fut, ys, Otr); Xva, Fva, Yva, Mva = okna(C_in, C_fut, ys, Ova)
    Xte, Fte, Yte_s, _ = okna(C_in, C_fut, ys, Ote)
    keep = Mtr.mean(1) >= 0.3                               
    Xtr, Ftr, Ytr, Mtr = Xtr[keep], Ftr[keep], Ytr[keep], Mtr[keep]
    keepv = Mva.mean(1) >= 0.3
    Xva, Fva, Yva, Mva = Xva[keepv], Fva[keepv], Yva[keepv], Mva[keepv]
    print("Okna: trening %d, walidacja %d, test %d | wejścia: %d kanałów, zmienne przyszłe: %d" % (
        len(Xtr), len(Xva), len(Ote), C_in.shape[1], C_fut.shape[1]))
    Yte = df["y"].to_numpy(float)[Ote[:, None] + np.arange(HORIZON)[None, :]]
    thr = float(np.nanquantile(df["y"].to_numpy()[:a], 0.9))

    class Siec(nn.Module):
        def __init__(self, typ, n_in, n_fut):
            super().__init__()
            self.rnn = (nn.LSTM if typ == "LSTM" else nn.GRU)(n_in, HIDDEN, batch_first=True)
            self.head = nn.Sequential(nn.Linear(HIDDEN + n_fut, 64), nn.ReLU(), nn.Linear(64, 1))
        def forward(self, x, f):
            out, _ = self.rnn(x)
            h = out[:, -1, :].unsqueeze(1).expand(-1, f.shape[1], -1)
            return self.head(torch.cat([h, f], -1)).squeeze(-1)

    T = lambda v: torch.from_numpy(v)
    def strata(model, X, F, Y, M):
        p = model(X, F); return (((p - Y) ** 2) * M).sum() / M.sum().clamp(min=1)

    for typ in ("LSTM", "GRU"):
        for seed in DEEP_SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            model = Siec(typ, C_in.shape[1], C_fut.shape[1])
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
            best, best_state, bad = np.inf, None, 0
            t0 = time.time()
            for ep in range(EPOCHS):
                model.train(); perm = np.random.permutation(len(Xtr))
                for i in range(0, len(perm), BATCH):
                    j = perm[i:i + BATCH]
                    opt.zero_grad()
                    l = strata(model, T(Xtr[j]), T(Ftr[j]), T(Ytr[j]), T(Mtr[j]))
                    l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                model.eval()
                with torch.no_grad():
                    v = float(strata(model, T(Xva), T(Fva), T(Yva), T(Mva)))
                if v < best - 1e-5:
                    best, bad = v, 0; best_state = {k: x.clone() for k, x in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= PATIENCE:
                        break
            fit_s = time.time() - t0
            model.load_state_dict(best_state); model.eval()
            t1 = time.time()
            with torch.no_grad():
                P = model(T(Xte), T(Fte)).numpy() * sd + mu
            zapisz_wyniki("%s_s%d" % (typ, seed), np.clip(P, 0, None), fit_s, time.time() - t1, Ote, Yte, thr,
                          {"val_loss_scaled": best, "epochs": ep + 1})


# ====================================================================================
# ETAP 4: PORÓWNANIE MODELI KLASYCZNYCH
# ====================================================================================
def _dm(L1, L2, krok):
    """Test Diebolda-Mariano na stratach uśrednionych w oknach (HAC, Bartlett, korekta HLN, rozkład t)."""
    from scipy import stats
    d = np.asarray(L1) - np.asarray(L2); d = d[~np.isnan(d)]; T = len(d)  
    if T < 4:
        return np.nan, np.nan
    dbar = d.mean(); lag = max(0, math.ceil(HORIZON / krok) - 1)
    g = lambda k: np.mean((d[k:] - dbar) * (d[:T - k] - dbar))
    var = g(0) + 2 * sum((1 - k / (lag + 1)) * g(k) for k in range(1, lag + 1))
    if var <= 0:
        return np.nan, np.nan
    stat = dbar / math.sqrt(var / T) * math.sqrt((T - 1) / T)
    return float(stat), float(2 * (1 - stats.t.cdf(abs(stat), T - 1)))


def etap_porownanie(baza="SredniaSezonowa_4tyg"):
    with open(PRED_FILE, "rb") as f:
        R = pickle.load(f)
    Y, P, thr, O = R["Y"], R["P"], R["thr"], R["O"]
    wspolna = ~np.isnan(Y)
    for p in P.values():
        wspolna &= ~np.isnan(p)                          
    print("Okna testowe: %d | wspólnych godzin ocenianych: %d\n" % (len(O), wspolna.sum()))
    rows = []
    for nm, p in P.items():
        m = metryki(Y, p, thr, wspolna); me = R["meta"][nm]
        rows.append({"model": nm, "rodzina": re.sub(r"_s\d+$", "", nm), **m,
                     "trening_s": me["fit_s"], "prognoza_s": me["pred_s_per_forecast"]})
    tab = pd.DataFrame(rows)
    kol = ["MSE", "RMSE", "MAE", "WAPE", "MAE_top10", "trening_s", "prognoza_s"]
    wynik = tab.groupby("rodzina")[kol].median().sort_values("MAE")
    wynik["MAE_min"] = tab.groupby("rodzina")["MAE"].min(); wynik["MAE_max"] = tab.groupby("rodzina")["MAE"].max()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_DIR / "metryki_test_wszystkie_przebiegi.csv", index=False)
    wynik.round(4).to_csv(OUT_DIR / "metryki_test.csv")
    pd.set_option("display.width", 200)
    print("METRYKI NA ZBIORZE TESTOWYM (mediana po przebiegach; zużycie w kW):")
    print(wynik.round(4).to_string())

    # MAE wg dnia horyzontu
    dni = np.repeat(np.arange(HORIZON) // 24 + 1, 1)[None, :].repeat(len(O), 0)
    dd = {}
    for nm, p in P.items():
        dd[nm] = [float(np.abs(Y - p)[wspolna & (dni == k)].mean()) for k in range(1, 8)]
    dtab = pd.DataFrame(dd, index=["dzień %d" % k for k in range(1, 8)]).T
    dtab["rodzina"] = [re.sub(r"_s\d+$", "", i) for i in dtab.index]
    dtab = dtab.groupby("rodzina").median()
    dtab.round(4).to_csv(OUT_DIR / "metryki_wg_dnia_horyzontu.csv")
    print("\nMAE wg dnia horyzontu [kW]:"); print(dtab.round(4).to_string())

    # test Diebolda-Mariano względem modelu bazowego (strata kwadratowa, uśredniona w oknach)
    if baza in P:
        def strata(p):
            e2 = np.where(wspolna, (Y - p) ** 2, np.nan)
            return _nanmean_rows(e2)
        Lb = strata(P[baza]); dmr = []
        for nm, p in P.items():
            if nm == baza:
                continue
            s, pv = _dm(strata(p), Lb, R["stride"]); dmr.append({"model": nm, "DM": s, "p_value": pv})
        dm = pd.DataFrame(dmr); dm.round(4).to_csv(OUT_DIR / ("test_DM_vs_%s.csv" % baza), index=False)
        print("\nTest Diebolda-Mariano (strata kwadratowa) względem %s; ujemne DM = model lepszy od bazy:" % baza)
        print(dm.round(4).to_string(index=False))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        ax = dtab.T.plot(figsize=(10, 5), marker="o"); ax.set_ylabel("MAE [kW]"); ax.set_xlabel("dzień horyzontu")
        ax.set_title("Błąd prognozy w zależności od dnia horyzontu (zbiór testowy)"); ax.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(OUT_DIR / "rys_mae_wg_dnia.png", dpi=130); plt.close()
        print("\nZapisano rysunek:", OUT_DIR / "rys_mae_wg_dnia.png")
    except Exception as e:
        print("Rysunek pominięty:", type(e).__name__)


def _nanmean_rows(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(a, axis=1)


if __name__ == "__main__":
    etapy = {"dane": etap_dane, "pogoda": etap_pogoda, "klasyczne": etap_klasyczne,
             "glebokie": etap_glebokie, "porownanie": etap_porownanie}
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg not in etapy:
        sys.exit("Użycie: python prognozy_klasyczne.py [%s]" % "|".join(etapy))
    etapy[arg]()
