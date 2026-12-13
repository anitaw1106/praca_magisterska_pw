# -*- coding: utf-8 -*-
"""
Prognoza zuzycia energii modelami fundamentalnymi (TSFM) i duzymi modelami jezykowymi (LLM)
w TYM SAMYM protokole co modele klasyczne: historia 168 h -> prognoza 168 h, te same 11 okien testowych,
te same miary.  
Wszystkie modele sa uzywane BEZ dostrajania (zero-shot).
"""
import sys
import time
import pickle
import gc
import warnings
import numpy as np
import pandas as pd

import prognozy_v3 as pv        # zmien na prognozy_v4, aby uzyc danych bez odcinkow o stalym odczycie

H, HIST = pv.HORIZON, pv.HISTORY
QL = [0.1, 0.5, 0.9]            # kwantyle prognozy probabilistycznej (przedzial 80%)
OUT = pv.OUT_DIR
QFILE = OUT / "pred_test_kwantyle.pkl"

# ---------------------------------------------------------------- modele
TSFM = {
    "Chronos-Bolt-small": dict(rodzaj="bolt", repo="amazon/chronos-bolt-small", par_M=48),
    "Chronos-Bolt-base": dict(rodzaj="bolt", repo="amazon/chronos-bolt-base", par_M=205),
    "Chronos-2": dict(rodzaj="chronos2", repo="amazon/chronos-2", par_M=120, kov=False),
    "Chronos-2+kov": dict(rodzaj="chronos2", repo="amazon/chronos-2", par_M=120, kov=True),
    "TimesFM": dict(rodzaj="timesfm", repo="google/timesfm-3.0-pytorch", repo25="google/timesfm-2.5-200m-pytorch",
                    par_M=float("nan")),
}
LLM = {
    "Llama-3.1-8B": dict(repo="meta-llama/Llama-3.1-8B", par_M=8000),
    "Mistral-7B": dict(repo="mistralai/Mistral-7B-v0.3", par_M=7000),
}
LLM_TEST = {"LLM-test-Qwen-0.5B": dict(repo="Qwen/Qwen2.5-0.5B", par_M=500)}
# warianty z pelnym promptem (modele instrukcyjne)
LLM_PROMPT = {
    "Llama-3.1-8B-prompt": dict(repo="meta-llama/Llama-3.1-8B-Instruct", par_M=8000),
    "Mistral-7B-prompt": dict(repo="mistralai/Mistral-7B-Instruct-v0.3", par_M=7000),
}
LLM_PROMPT_TEST = {"LLM-test-prompt-Qwen-0.5B": dict(repo="Qwen/Qwen2.5-0.5B-Instruct", par_M=500)}

# ustawienia metody LLMTime (liczby zapisane jako tekst)
LLM_SCALE_Q = 0.9      # skala: kwantyl 0,9 historii ...
LLM_FAC = 30           # ... odpowiada kodowi 30 (kody 0-99 -> zuzycie do ok. 3,3 x kwantyl 0,9)
LLM_SAMPLES = 1        # 1 = dekodowanie zachlanne; >=5 = mediana z probek (t=0,7), da tez kwantyle, ale kosztuje N razy wiecej
LLM_TEMP = 0.7

FORCE = "--force" in sys.argv
USE_4BIT = "--4bit" in sys.argv
JEZYK = "pl" if "--pl" in sys.argv else "en"      # jezyk promptu


# ================================================================== wspolne
def uzupelnij(v):
    s = pd.Series(np.asarray(v, float)).interpolate(limit_direction="both")
    return s.fillna(0.0).to_numpy()


def urzadzenie():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def przygotuj():
    df = pv.wczytaj()
    n = len(df)
    a, b = pv.podzial(n)
    O = pv.pochodzenia(b, n, pv.TEST_STRIDE)
    if getattr(pv, "MAX_TEST", None):
        O = O[:pv.MAX_TEST]
    y = df["y"].to_numpy(float)
    Y = y[O[:, None] + np.arange(H)[None, :]]
    thr = float(np.nanquantile(y[:a], 0.9))
    hist_raw = y[O[:, None] + np.arange(-HIST, 0)[None, :]]
    hist = np.vstack([uzupelnij(r) for r in hist_raw])
    cal = pv.kalendarz(df.index)
    C = pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * cal["hour"] / 24), "hour_cos": np.cos(2 * np.pi * cal["hour"] / 24),
        "dow_sin": np.sin(2 * np.pi * cal["dow"] / 7), "dow_cos": np.cos(2 * np.pi * cal["dow"] / 7),
        "holiday": cal["holiday"].astype(float)}, index=df.index)
    if getattr(pv, "USE_FUTURE_PRICE", True) and "price_rel" in df:
        C["price_rel"] = df["price_rel"].ffill().bfill().fillna(1.0)
    for c in [c for c in df.columns if c.startswith("w_")]:
        C[c] = df[c].ffill().bfill().fillna(0.0)
    return {"df": df, "O": O, "Y": Y, "thr": thr, "hist": hist, "hist_raw": hist_raw, "C": C}


def istniejace():
    if not pv.PRED_FILE.exists():
        print("UWAGA: brak pred_test.pkl - wyniki modeli klasycznych nie sa jeszcze policzone.")
        return {}
    return pickle.load(open(pv.PRED_FILE, "rb"))


def sprawdz_zgodnosc(ctx):
    R = istniejace()
    if R and not np.array_equal(R["O"], ctx["O"]):
        sys.exit("BLAD: pred_test.pkl dotyczy innych okien testowych niz biezace dane. Nic nie zapisuje, "
                 "zeby nie nadpisac wynikow modeli klasycznych.")
    return R


def zapisz_kwantyle(nazwa, Q):
    d = pickle.load(open(QFILE, "rb")) if QFILE.exists() else {"QL": QL, "Q": {}}
    d["Q"][nazwa] = Q
    pickle.dump(d, open(QFILE, "wb"))


def zapisz(nazwa, P, Q, pred_s, extra, ctx):
    OUT.mkdir(parents=True, exist_ok=True)
    pv.zapisz_wyniki(nazwa, np.clip(P, 0, None), 0.0, pred_s, ctx["O"], ctx["Y"], ctx["thr"], extra)
    if Q is not None:
        zapisz_kwantyle(nazwa, np.clip(Q, 0, None))


def juz_policzone(nazwa, R):
    return (not FORCE) and R and nazwa in R.get("P", {})


# ================================================================== TSFM
def tsfm_bolt(cfg, ctx):
    import torch
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(cfg["repo"], device_map=urzadzenie(), torch_dtype=torch.float32)
    kont = [torch.tensor(h, dtype=torch.float32) for h in ctx["hist"]]
    t0 = time.time()
    q, _ = pipe.predict_quantiles(kont, prediction_length=H, quantile_levels=QL)   # (okna, H, 3)
    dt = time.time() - t0
    Q = np.asarray(q.float().cpu().numpy())
    return Q[:, :, 1], Q, dt, {}


def tsfm_chronos2(cfg, ctx):
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained(cfg["repo"], device_map=urzadzenie())
    df, O, C = ctx["df"], ctx["O"], ctx["C"]
    kov = list(C.columns) if cfg.get("kov") else []
    ctx_rows, fut_rows = [], []
    for k, o in enumerate(O):
        ic, iff = np.arange(o - HIST, o), np.arange(o, o + H)
        c = pd.DataFrame({"id": "w%d" % k, "timestamp": df.index[ic], "target": ctx["hist"][k]})
        f = pd.DataFrame({"id": "w%d" % k, "timestamp": df.index[iff]})
        for col in kov:
            c[col] = C[col].to_numpy()[ic]
            f[col] = C[col].to_numpy()[iff]
        ctx_rows.append(c); fut_rows.append(f)
    ctx_df = pd.concat(ctx_rows, ignore_index=True)
    fut_df = pd.concat(fut_rows, ignore_index=True) if kov else None
    t0 = time.time()
    pred = pipe.predict_df(ctx_df, future_df=fut_df, prediction_length=H, quantile_levels=QL,
                           id_column="id", timestamp_column="timestamp", target="target")
    dt = time.time() - t0
    P = np.full((len(O), H), np.nan)
    Q = np.full((len(O), H, len(QL)), np.nan)
    for k in range(len(O)):
        g = pred[pred["id"] == "w%d" % k].sort_values("timestamp")
        P[k] = g["predictions"].to_numpy()
        for j, ql in enumerate(QL):
            col = str(ql) if str(ql) in g.columns else ql
            Q[k, :, j] = g[col].to_numpy()
    return P, Q, dt, {"kowariaty": ",".join(kov)}


def tsfm_timesfm(cfg, ctx):
    """TimesFM: pakiet timesfm 3.x (klasy w module timesfm3) albo 2.5 (timesfm.TimesFM_2p5_200M_torch)."""
    wej = [h.astype(np.float32) for h in ctx["hist"]]
    try:
        from timesfm3 import TimesFM3Evaluator, ModelConfig          # timesfm >= 3.0
        wersja = "3.0"
    except ImportError:
        wersja = "2.5"
    t0 = time.time()
    if wersja == "3.0":
        f = TimesFM3Evaluator(ModelConfig(checkpoint_path=cfg["repo"], per_core_batch_size=16, device=urzadzenie()))
        t0 = time.time()
        wyn = list(f.predict_batch(wej, horizon=H, return_quantiles=True, use_symmetric_averaging=False))
        Q = np.stack([np.asarray(o.quantiles) for o in wyn])[:, :, [0, 4, 8]]      # decyle 0,1 ... 0,9 -> 0,1 / 0,5 / 0,9
    else:
        import timesfm
        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(cfg["repo25"])
        model.compile(timesfm.ForecastConfig(max_context=512, max_horizon=256, normalize_inputs=True,
                                             use_continuous_quantile_head=True, force_flip_invariance=True,
                                             infer_is_positive=True, fix_quantile_crossing=True))
        t0 = time.time()
        _, kw = model.forecast(horizon=H, inputs=wej)
        Q = np.asarray(kw)[:, :, [1, 5, 9]]                 # (okna, H, 10): srednia + decyle
    dt = time.time() - t0
    return Q[:, :, 1], Q, dt, {"wersja_timesfm": wersja}


RUNNERS = {"bolt": tsfm_bolt, "chronos2": tsfm_chronos2, "timesfm": tsfm_timesfm}


def etap_tsfm(wybrane):
    ctx = przygotuj()
    R = sprawdz_zgodnosc(ctx)
    print("Okna testowe: %d | urzadzenie: %s" % (len(ctx["O"]), urzadzenie()))
    for nazwa, cfg in TSFM.items():
        if wybrane and nazwa not in wybrane:
            continue
        if juz_policzone(nazwa, R):
            print("  %-22s juz policzony (uzyj --force, aby powtorzyc)" % nazwa)
            continue
        print("\n>>> %s (%s)" % (nazwa, cfg["repo"]))
        try:
            P, Q, dt, extra = RUNNERS[cfg["rodzaj"]](cfg, ctx)
        except Exception as e:
            print("  POMINIETO %s: %s: %s" % (nazwa, type(e).__name__, str(e)[:300]))
            continue
        zapisz(nazwa, P, Q, dt, {"typ": "TSFM", "repo": cfg["repo"], "par_M": cfg["par_M"],
                                 "urzadzenie": urzadzenie(), **extra}, ctx)
        gc.collect()


# ================================================================== LLM (metoda LLMTime)
def kodowanie(h, q=LLM_SCALE_Q, fac=LLM_FAC):
    """Zuzycie -> kody calkowite 0-99; skala = kwantyl q historii (min. 0,05 kW)."""
    s = max(float(np.quantile(h, q)), 0.05)
    return np.clip(np.round(np.asarray(h) / s * fac), 0, 99).astype(int), s


def do_tekstu(kody):
    """Kazda wartosc = dwie cyfry rozdzielone spacjami, wartosci rozdzielone przecinkiem: '0 7 , 1 2 , ...'."""
    return " , ".join(" ".join("%02d" % c) for c in kody) + " ,"


def dekoduj(tekst, s, fac=LLM_FAC, n=H):
    """Tekst -> n wartosci w kW; niepoprawne grupy dla brakow (NaN)."""
    grupy = tekst.replace(" ", "").replace("\n", "").split(",")
    w = [int(g) / fac * s if (len(g) == 2 and g.isdigit()) else np.nan for g in grupy[:n]]
    return np.array((w + [np.nan] * n)[:n], float)


def uzupelnij_brak(pred, hist_row):
    """Godziny nie odczytane z odpowiedzi modelu -> zuzycie z ostatniej doby historii (jak Naiwna_24h)."""
    out = np.array(pred, float)
    brak = np.isnan(out)
    out[brak] = np.asarray(hist_row)[-24:][np.arange(H) % 24][brak]
    return out, float(brak.mean())


def dozwolone_tokeny(tok, n_vocab):
    """Maska tokenow, ktore skladaja sie wylacznie z cyfr, przecinka i spacji (wymusza format liczbowy)."""
    ok = np.zeros(n_vocab, bool)
    for i in range(min(len(tok), n_vocab)):
        t = tok.convert_ids_to_tokens(i)
        if not t:
            continue
        s = t.replace("▁", " ").replace("Ġ", " ")
        if s and all(ch in "0123456789, " for ch in s):
            ok[i] = True
    return ok


def zaladuj_llm(cfg):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    dev = urzadzenie()
    tok = AutoTokenizer.from_pretrained(cfg["repo"])
    kw = {}
    if USE_4BIT and dev == "cuda":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    kw["torch_dtype"] = torch.float16 if dev == "cuda" else torch.bfloat16
    if dev == "cuda":
        kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(cfg["repo"], **kw)
    model.eval()
    return tok, model


def llm_jeden(nazwa, cfg, ctx):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList
    dev = urzadzenie()
    tok, model = zaladuj_llm(cfg)
    class TylkoCyfry(LogitsProcessor):
        def __init__(self, maska):
            self.maska = torch.tensor(maska)
        def __call__(self, input_ids, scores):
            m = self.maska.to(scores.device)
            if m.shape[0] < scores.shape[-1]:
                m = torch.cat([m, torch.zeros(scores.shape[-1] - m.shape[0], dtype=torch.bool, device=scores.device)])
            return scores.masked_fill(~m[: scores.shape[-1]], float("-inf"))

    proc = LogitsProcessorList([TylkoCyfry(dozwolone_tokeny(tok, model.config.vocab_size))])
    n_w = len(ctx["O"])
    P = np.full((n_w, H), np.nan)
    Q = np.full((n_w, H, len(QL)), np.nan) if LLM_SAMPLES >= 5 else None
    udzial_brak, t_all = [], 0.0
    for k in range(n_w):
        kody, s = kodowanie(ctx["hist"][k])
        prompt = do_tekstu(kody)
        enc = tok(prompt, return_tensors="pt")
        n_tok = enc["input_ids"].shape[1]
        max_new = int(n_tok * 1.05) + 6                  # odpowiedz ma te sama dlugosc co historia (168 wartosci)
        enc = {a: b.to(model.device) for a, b in enc.items()}
        gen_kw = dict(max_new_tokens=max_new, logits_processor=proc, pad_token_id=tok.eos_token_id or 0)
        if LLM_SAMPLES > 1:
            gen_kw.update(do_sample=True, temperature=LLM_TEMP, top_p=0.95, num_return_sequences=LLM_SAMPLES)
        else:
            gen_kw.update(do_sample=False)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, **gen_kw)
        t_all += time.time() - t0
        nowe = out[:, enc["input_ids"].shape[1]:]
        probki = []
        for seq in nowe:
            probki.append(dekoduj(tok.decode(seq, skip_special_tokens=True), s))
        probki = np.vstack(probki)
        # medianowa probka po godzinach (ignoruje braki), potem uzupelnienie ewentualnych brakow
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(probki, axis=0)
        P[k], br = uzupelnij_brak(med, ctx["hist"][k])
        udzial_brak.append(br)
        if Q is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                kwq = np.nanquantile(probki, QL, axis=0)             # (3, H)
            Q[k] = np.where(np.isnan(kwq.T), P[k][:, None], kwq.T)
        print("   okno %2d/%d: %d tokenow historii, %.0f s, godzin nie odczytanych z odpowiedzi: %.0f%%" % (
            k + 1, n_w, n_tok, time.time() - t0, 100 * br))
    del model
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return P, Q, t_all, {"fallback_udzial": float(np.mean(udzial_brak)), "probki": LLM_SAMPLES,
                         "kwantyzacja_4bit": bool(USE_4BIT and dev == "cuda")}


# ================================================================== LLM z pelnym promptem (modele instrukcyjne)
DNI = {"en": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], "pl": ["pon", "wt", "sr", "czw", "pt", "sob", "niedz"]}
ETYKIETY = {  # nazwa kolumny -> (etykieta angielska, polska)
    "w_temp_zewn": ("outdoor temperature", "temperatura zewnetrzna"),
    "w_wilgotnosc": ("humidity", "wilgotnosc"),
    "w_opady": ("precipitation", "opady"),
    "w_predkosc_wiatru": ("wind speed", "predkosc wiatru"),
    "w_promieniowanie_sloneczne": ("solar radiation", "promieniowanie sloneczne"),
}
SZABLON = {
 "en": """You are an expert forecaster of household electricity consumption.

TASK
Forecast the hourly electricity consumption of ONE household (data from a smart meter) for the next 168 hours (7 days). The unit is kW (average power in each hour).

DATA
1) History - the last 168 hours (7 days) of measured consumption, in chronological order. Each row has 24 consecutive hourly values; the row label is the local time (Europe/Warsaw) of the first value in the row.
{historia}

2) Forecast period - 168 consecutive hours, from {start} to {koniec} (local time). Calendar: {daty}.

3) Information known in advance for the forecast period, one block per 24 consecutive hours (weather values are treated as known forecasts; the price index is the hourly market price divided by its weekly average, so 1.0 means an average price):
{kontekst}

HOW TO FORECAST
- Household consumption has a daily rhythm (typically low at night, higher in the morning and in the evening) and a weekly rhythm (weekdays differ from weekends and public holidays). Estimate the typical level and shape from the history, in particular from the same hour on previous days and on the same weekday last week.
- Adjust the forecast using the known information above (calendar, weather, price), where it matters.
- Single sharp peaks are hard to predict. For every hour give your best estimate of the expected consumption.
- Think silently. Do not write your reasoning.

OUTPUT FORMAT (strict)
- Write exactly 168 numbers: the forecasts for consecutive hours, the first for {start}.
- Separate the numbers with commas. Use a dot as the decimal separator and 2 decimal places. Numbers must not be negative. The unit (kW) is implied.
- Output only the numbers. No text, no labels, no explanations, no line numbers, no units.""",
 "pl": """Jestes ekspertem w prognozowaniu zuzycia energii elektrycznej w gospodarstwach domowych.

ZADANIE
Przewiduj godzinowe zuzycie energii elektrycznej JEDNEGO gospodarstwa domowego (dane z inteligentnego licznika) na najblizsze 168 godzin (7 dni). Jednostka to kW (srednia moc w danej godzinie).

DANE
1) Historia - ostatnie 168 godzin (7 dni) zmierzonego zuzycia, w kolejnosci chronologicznej. Kazdy wiersz zawiera 24 kolejne wartosci godzinowe; etykieta wiersza to czas lokalny (Europe/Warsaw) pierwszej wartosci w wierszu.
{historia}

2) Okres prognozy - 168 kolejnych godzin, od {start} do {koniec} (czas lokalny). Kalendarz: {daty}.

3) Informacje znane z gory dla okresu prognozy, jeden blok na 24 kolejne godziny (wartosci pogody traktuj jak znane prognozy; indeks ceny to godzinowa cena rynkowa podzielona przez jej srednia tygodniowa, wiec 1,0 oznacza cene srednia):
{kontekst}

JAK PROGNOZOWAC
- Zuzycie domu ma rytm dobowy (zwykle niskie w nocy, wyzsze rano i wieczorem) oraz tygodniowy (dni robocze roznia sie od weekendow i swiat). Oszacuj typowy poziom i ksztalt na podstawie historii, zwlaszcza tej samej godziny w poprzednich dniach i tego samego dnia tygodnia w zeszlym tygodniu.
- Tam, gdzie ma to znaczenie, skoryguj prognoze na podstawie znanych informacji (kalendarz, pogoda, cena).
- Pojedyncze ostre szczyty sa trudne do przewidzenia. Dla kazdej godziny podaj najlepsze oszacowanie wartosci oczekiwanej.
- Mysl w ciszy. Nie zapisuj rozumowania.

FORMAT ODPOWIEDZI (scisly)
- Zapisz dokladnie 168 liczb: prognozy dla kolejnych godzin, pierwsza dla {start}.
- Liczby rozdziel przecinkami. Uzyj kropki jako separatora dziesietnego i 2 miejsc po przecinku. Liczby nie moga byc ujemne. Jednostka (kW) jest domyslna.
- Zwroc wylacznie liczby. Bez tekstu, etykiet, wyjasnien, numeracji i jednostek.""",
}


def buduj_prompt(ctx, k, jezyk=JEZYK):
    """Pelny prompt dla okna testowego k: opis zadania, historia, kalendarz, znane zmienne, format odpowiedzi."""
    df, O, C = ctx["df"], ctx["O"], ctx["C"]
    o = int(O[k])
    loc = df.index.tz_localize("UTC").tz_convert("Europe/Warsaw")
    dn = DNI[jezyk]
    fmt = lambda t: "%s %s" % (dn[t.weekday()], t.strftime("%Y-%m-%d %H:%M"))
    wiersze = []
    for d in range(HIST // 24):
        i0 = o - HIST + 24 * d
        wiersze.append("[%s] %s" % (fmt(loc[i0]), ", ".join("%.2f" % v for v in ctx["hist"][k][24 * d:24 * d + 24])))
    daty = []
    for dt in sorted(set(loc[o:o + H].date)):
        m = np.array([t.date() == dt for t in loc[o:o + H]])
        sw = bool(C["holiday"].to_numpy()[o:o + H][m].max() > 0)
        pt = pd.Timestamp(dt)
        daty.append("%s %s (%s)" % (dn[pt.weekday()], pt.strftime("%Y-%m-%d"),
                                    ("public holiday" if jezyk == "en" else "swieto") if sw else
                                    (("weekend" if pt.weekday() >= 5 else "working day") if jezyk == "en" else
                                     ("weekend" if pt.weekday() >= 5 else "dzien roboczy"))))
    bloki = []
    for d in range(H // 24):
        i0 = o + 24 * d
        sl = slice(i0, i0 + 24)
        czesci = []
        for col in C.columns:
            if col in ETYKIETY:
                v = C[col].to_numpy()[sl]
                nm = ETYKIETY[col][0 if jezyk == "en" else 1]
                if col == "w_opady":
                    czesci.append("%s: sum %.2f" % (nm, v.sum()) if jezyk == "en" else "%s: suma %.2f" % (nm, v.sum()))
                elif col == "w_temp_zewn":
                    czesci.append("%s: mean %.1f (min %.1f, max %.1f)" % (nm, v.mean(), v.min(), v.max()) if jezyk == "en"
                                  else "%s: srednia %.1f (min %.1f, max %.1f)" % (nm, v.mean(), v.min(), v.max()))
                else:
                    czesci.append("%s: mean %.1f" % (nm, v.mean()) if jezyk == "en" else "%s: srednia %.1f" % (nm, v.mean()))
        if "price_rel" in C.columns:
            v = C["price_rel"].to_numpy()[sl]
            czesci.append("price index: mean %.2f (min %.2f, max %.2f)" % (v.mean(), v.min(), v.max()) if jezyk == "en"
                          else "indeks ceny: srednia %.2f (min %.2f, max %.2f)" % (v.mean(), v.min(), v.max()))
        bloki.append("- %s %s: %s" % ("Block %d" % (d + 1) if jezyk == "en" else "Blok %d" % (d + 1), "(from " + fmt(loc[i0]) + ")" if jezyk == "en" else "(od " + fmt(loc[i0]) + ")", "; ".join(czesci)))
    return SZABLON[jezyk].format(historia="\n".join(wiersze), start=fmt(loc[o]), koniec=fmt(loc[o + H - 1]),
                                 daty=", ".join(daty), kontekst="\n".join(bloki))


def dozwolone_tokeny_liczby(tok, n_vocab):
    """Maska tokenow: cyfry, kropka, przecinek, spacja, nowa linia oraz tokeny konca odpowiedzi."""
    ok = np.zeros(n_vocab, bool)
    for i in range(min(len(tok), n_vocab)):
        t = tok.convert_ids_to_tokens(i)
        if not t:
            continue
        s = t.replace("▁", " ").replace("Ġ", " ").replace("Ċ", "\n")
        if s and all(ch in "0123456789., \n" for ch in s):
            ok[i] = True
    koniec = {tok.eos_token_id}
    for nm in ("<|eot_id|>", "<|im_end|>", "</s>", "<|end_of_text|>"):
        try:
            j = tok.convert_tokens_to_ids(nm)
            if j is not None and j >= 0 and j != getattr(tok, "unk_token_id", None):
                koniec.add(j)
        except Exception:
            pass
    for j in koniec:
        if j is not None and j < n_vocab:
            ok[j] = True
    return ok, sorted(j for j in koniec if j is not None)


def parsuj_liczby(tekst, n=H, maks=10.0):
    """Pierwsze n liczb z odpowiedzi modelu (kW); brakujace -> NaN; wartosci obciete do [0, maks]."""
    import re as _re
    w = [float(x) for x in _re.findall(r"\d+(?:\.\d+)?", tekst)][:n]
    w = np.clip(np.array(w + [np.nan] * (n - len(w)), float), 0, maks)
    return w


def llm_prompt_jeden(nazwa, cfg, ctx):
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    dev = urzadzenie()
    tok, model = zaladuj_llm(cfg)

    class TylkoLiczby(LogitsProcessor):
        def __init__(self, maska):
            self.maska = torch.tensor(maska)
        def __call__(self, input_ids, scores):
            m = self.maska.to(scores.device)
            if m.shape[0] < scores.shape[-1]:
                m = torch.cat([m, torch.zeros(scores.shape[-1] - m.shape[0], dtype=torch.bool, device=scores.device)])
            return scores.masked_fill(~m[: scores.shape[-1]], float("-inf"))

    maska, koniec_ids = dozwolone_tokeny_liczby(tok, model.config.vocab_size)
    proc = LogitsProcessorList([TylkoLiczby(maska)])
    n_w = len(ctx["O"])
    P = np.full((n_w, H), np.nan)
    Q = np.full((n_w, H, len(QL)), np.nan) if LLM_SAMPLES >= 5 else None
    udzial_brak, t_all, log = [], 0.0, []
    for k in range(n_w):
        prompt = buduj_prompt(ctx, k)
        tekst = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        enc = tok(tekst, return_tensors="pt", add_special_tokens=False)
        n_tok = enc["input_ids"].shape[1]
        enc = {a: b.to(model.device) for a, b in enc.items()}
        gen_kw = dict(max_new_tokens=H * 9, logits_processor=proc, eos_token_id=koniec_ids,
                      pad_token_id=tok.eos_token_id or 0)
        if LLM_SAMPLES > 1:
            gen_kw.update(do_sample=True, temperature=LLM_TEMP, top_p=0.95, num_return_sequences=LLM_SAMPLES)
        else:
            gen_kw.update(do_sample=False)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, **gen_kw)
        t_all += time.time() - t0
        odp = [tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True) for seq in out]
        probki = np.vstack([parsuj_liczby(t) for t in odp])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(probki, axis=0)
        P[k], br = uzupelnij_brak(med, ctx["hist"][k])
        udzial_brak.append(br)
        if Q is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                kwq = np.nanquantile(probki, QL, axis=0)
            Q[k] = np.where(np.isnan(kwq.T), P[k][:, None], kwq.T)
        log.append("=== OKNO %d (start: indeks %d) | %d tokenow promptu ===\n%s\n\n--- ODPOWIEDZ MODELU ---\n%s\n" % (
            k + 1, ctx["O"][k], n_tok, prompt, odp[0]))
        print("   okno %2d/%d: prompt %d tokenow, %.0f s, godzin nie odczytanych z odpowiedzi: %.0f%%" % (
            k + 1, n_w, n_tok, time.time() - t0, 100 * br))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("llm_prompt_%s.txt" % nazwa)).write_text("\n\n".join(log), encoding="utf-8")
    del model
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    return P, Q, t_all, {"fallback_udzial": float(np.mean(udzial_brak)), "probki": LLM_SAMPLES, "prompt": "instrukcja+kontekst",
                         "jezyk_promptu": JEZYK, "kwantyzacja_4bit": bool(USE_4BIT and dev == "cuda")}


def etap_llm(zbior, wybrane, prompt=False):
    ctx = przygotuj()
    R = sprawdz_zgodnosc(ctx)
    dev = urzadzenie()
    print("Okna testowe: %d | urzadzenie: %s" % (len(ctx["O"]), dev))
    if dev == "cpu" and zbior in (LLM, LLM_PROMPT):
        print("UWAGA: brak GPU. Modele 7-8 mld parametrow na CPU beda bardzo wolne (godziny) i potrzebuja >16 GB RAM.\n"
              "       Zalecane: Google Colab (GPU T4) z opcja --4bit, albo najpierw `python llm_prognozy.py test`.")
    for nazwa, cfg in zbior.items():
        if wybrane and nazwa not in wybrane:
            continue
        if juz_policzone(nazwa, R):
            print("  %-22s juz policzony (uzyj --force, aby powtorzyc)" % nazwa)
            continue
        print("\n>>> %s (%s)" % (nazwa, cfg["repo"]))
        try:
            P, Q, dt, extra = (llm_prompt_jeden if prompt else llm_jeden)(nazwa, cfg, ctx)
        except Exception as e:
            print("  POMINIETO %s: %s: %s" % (nazwa, type(e).__name__, str(e)[:300]))
            continue
        zapisz(nazwa, P, Q, dt, {"typ": "LLM", "repo": cfg["repo"], "par_M": cfg["par_M"], "urzadzenie": dev, **extra}, ctx)


if __name__ == "__main__":
    arg = [a for a in sys.argv[1:] if not a.startswith("--")]
    etap, wyb = (arg[0] if arg else ""), set(arg[1:])
    if etap == "tsfm":
        etap_tsfm(wyb)
    elif etap == "llm":
        etap_llm(LLM, wyb)
    elif etap == "llm_prompt":
        etap_llm(LLM_PROMPT, wyb, prompt=True)
    elif etap == "test":
        etap_llm(LLM_TEST, wyb)
    elif etap == "test_prompt":
        etap_llm(LLM_PROMPT_TEST, wyb, prompt=True)
    else:
        sys.exit("Uzycie: python llm_prognozy.py [tsfm|llm|llm_prompt|test|test_prompt] [nazwy modeli] [--force] [--4bit]")
