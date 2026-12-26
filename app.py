# -*- coding: utf-8 -*-
"""توقع نتيجة ماتش في الليجا: تطبيق Streamlit.

Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]
URL = "https://www.football-data.co.uk/mmz4281/{}/SP1.csv"
COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HST", "AST"]
CUT_DATE = pd.Timestamp("2026-08-01")          # تدريب قبل التاريخ ده، اختبار بعده
CURRENT_SEASON = SEASONS[-1]

FEATURES_6 = ["H_GF", "H_GA", "H_Points", "A_GF", "A_GA", "A_Points"]
FEATURES_10 = FEATURES_6 + ["H_SOTF", "H_SOTA", "A_SOTF", "A_SOTA"]
ROLL_COLS = ["GF", "GA", "Points", "SOTF", "SOTA"]

LABELS = {"H": "فوز صاحب الأرض", "D": "تعادل", "A": "فوز الضيف"}

TEAM_AR = {
    "Alaves": "ألافيس", "Almeria": "ألميريا", "Ath Bilbao": "أتلتيك بيلباو",
    "Ath Madrid": "أتلتيكو مدريد", "Barcelona": "برشلونة", "Betis": "ريال بيتيس",
    "Cadiz": "قادش", "Celta": "سيلتا فيجو", "Elche": "إلتشي", "Espanol": "إسبانيول",
    "Getafe": "خيتافي", "Girona": "جيرونا", "Granada": "غرناطة",
    "La Coruna": "ديبورتيفو لاكورونيا", "Las Palmas": "لاس بالماس", "Leganes": "ليجانيس",
    "Levante": "ليفانتي", "Malaga": "مالقا", "Mallorca": "مايوركا", "Osasuna": "أوساسونا",
    "Oviedo": "أوفييدو", "Real Madrid": "ريال مدريد", "Santander": "راسينج سانتاندير",
    "Sevilla": "إشبيلية", "Sociedad": "ريال سوسييداد", "Valencia": "فالنسيا",
    "Valladolid": "بلد الوليد", "Vallecano": "رايو فايكانو", "Villarreal": "فياريال",
}


def ar(team: str) -> str:
    """اسم الفريق بالعربي، ولو مش موجود في القاموس نرجّع الاسم زي ما هو."""
    return TEAM_AR.get(team, team)


# ---------------------------------------------------------------- البيانات
@st.cache_data(show_spinner=False)
def load_matches() -> pd.DataFrame:
    """بنقرا المواسم من football-data.co.uk مباشرة (الرابط بيعمل redirect)."""
    frames = []
    for season in SEASONS:
        try:
            d = pd.read_csv(URL.format(season), encoding="utf-8-sig")
        except Exception:
            continue  # موسم لسه مش منشور
        if not set(COLS).issubset(d.columns):
            continue
        d = d[COLS].copy()
        d["Season"] = season
        frames.append(d)
    m = pd.concat(frames, ignore_index=True)

    m["Date"] = pd.to_datetime(m["Date"], dayfirst=True, errors="coerce")
    for c in ["FTHG", "FTAG", "HST", "AST"]:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m["FTR"] = m["FTR"].astype(str).str.strip().str[0].str.upper()
    m = m.dropna(subset=["Date", "FTHG", "FTAG"])
    m = m[m["FTR"].isin(["H", "D", "A"])]
    return m.sort_values("Date").reset_index(drop=True)


def team_rows(m: pd.DataFrame) -> pd.DataFrame:
    """كل ماتش بيبقى صفين: صف لكل فريق من وجهة نظره."""
    home = pd.DataFrame({"Date": m.Date, "Team": m.HomeTeam, "GF": m.FTHG,
                         "GA": m.FTAG, "SOTF": m.HST, "SOTA": m.AST})
    away = pd.DataFrame({"Date": m.Date, "Team": m.AwayTeam, "GF": m.FTAG,
                         "GA": m.FTHG, "SOTF": m.AST, "SOTA": m.HST})
    t = pd.concat([home, away], ignore_index=True)
    t["Points"] = np.select([t.GF > t.GA, t.GF == t.GA], [3, 1], default=0)
    return t.sort_values(["Team", "Date"]).reset_index(drop=True)


def add_rolling(t: pd.DataFrame, window: int = 5, min_periods: int = 3) -> pd.DataFrame:
    """متوسط آخر 5 ماتشات. الـ shift(1) عشان الماتش نفسه ما يدخلش في ميزاته."""
    for c in ROLL_COLS:
        t[c] = t.groupby("Team")[c].transform(
            lambda s: s.shift(1).rolling(window, min_periods=min_periods).mean()
        )
    return t


def build_features(m: pd.DataFrame) -> pd.DataFrame:
    t = add_rolling(team_rows(m))
    tf = t[["Team", "Date"] + ROLL_COLS].copy()

    d = m.merge(tf.add_prefix("H_"), left_on=["Date", "HomeTeam"],
                right_on=["H_Date", "H_Team"], how="left")
    d = d.drop(columns=["H_Date", "H_Team"])
    d = d.merge(tf.add_prefix("A_"), left_on=["Date", "AwayTeam"],
                right_on=["A_Date", "A_Team"], how="left")
    return d.drop(columns=["A_Date", "A_Team"])


@st.cache_resource(show_spinner=False)
def get_data():
    """بترجّع (الماتشات، جدول الميزات، جدول الفرق، الموديل، دقة الاختبار، عدد الاختبار)."""
    m = load_matches()
    d = build_features(m)
    ready = d.dropna(subset=FEATURES_10)
    train = ready[ready.Date < CUT_DATE]
    test = ready[ready.Date >= CUT_DATE]

    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(train[FEATURES_10], train["FTR"])

    # بنقيس الموديل على ماتشات مشافاهاش في التدريب (كلها بعد CUT_DATE)
    acc = float((model.predict(test[FEATURES_10]) == test["FTR"]).mean()) if len(test) else float("nan")
    base_acc = float(test["FTR"].value_counts(normalize=True).max()) if len(test) else float("nan")

    t = add_rolling(team_rows(m))
    return m, ready, t, model, acc, base_acc, len(test)


# ---------------------------------------------------------------- التوقع
def team_state(t: pd.DataFrame, team: str, league_means: pd.Series) -> dict:
    """حالة الفريق قبل ماتشه الجاي: آخر فورم معروف له.

    لو الفريق لعب أقل من 3 ماتشات، الفورم بيبقى فاضي، فبنستخدم متوسط
    الدوري ونعلّم إن التوقع تقريبي.
    """
    rows = t[t.Team == team].sort_values("Date")
    state = {c: np.nan for c in ROLL_COLS}
    if len(rows):
        last = rows.iloc[-1]
        state = {c: last[c] for c in ROLL_COLS}

    enough = all(pd.notna(state[c]) for c in ROLL_COLS)
    if not enough:
        # بنسيب اللي اتحسب فعلًا، والناقص بس بناخده من متوسط الدوري
        state = {c: (float(state[c]) if pd.notna(state[c]) else float(league_means[c]))
                 for c in ROLL_COLS}
    return {"team": team, "values": state, "enough": enough, "played": len(rows)}


def predict_proba(model, home_state: dict, away_state: dict) -> dict:
    """احتمالات H / D / A لماتش بين الفريقين، بترتيب FEATURES_10."""
    row = {f"H_{c}": home_state["values"][c] for c in ROLL_COLS}
    row.update({f"A_{c}": away_state["values"][c] for c in ROLL_COLS})
    X = pd.DataFrame([row])[FEATURES_10]
    probs = model.predict_proba(X)[0]
    out = {str(cls): float(p) for cls, p in zip(model.classes_, probs)}
    out = {k: out.get(k, 0.0) for k in ["H", "D", "A"]}
    total = sum(out.values()) or 1.0
    return {k: v / total for k, v in out.items()}


def recent_form(m: pd.DataFrame, team: str, n: int = 5) -> pd.DataFrame:
    """آخر n ماتشات للفريق: التاريخ، الخصم، النتيجة، والنتيجة النهائية."""
    rows = m[(m.HomeTeam == team) | (m.AwayTeam == team)].sort_values("Date").tail(n)
    out = []
    for _, r in rows.iterrows():
        is_home = r.HomeTeam == team
        gf, ga = (r.FTHG, r.FTAG) if is_home else (r.FTAG, r.FTHG)
        res = "فوز" if gf > ga else ("تعادل" if gf == ga else "خسارة")
        out.append({
            "التاريخ": pd.Timestamp(r.Date).strftime("%Y-%m-%d"),
            "الخصم": ("ضد " if is_home else "بره ") + ar(r.AwayTeam if is_home else r.HomeTeam),
            "النتيجة": f"{int(gf)} - {int(ga)}",
            "الحصيلة": res,
        })
    return pd.DataFrame(out[::-1])


# ---------------------------------------------------------------- الواجهة
def main() -> None:
    st.set_page_config(page_title="توقع نتيجة ماتش في الليجا", page_icon="⚽", layout="wide")
    # الواجهة عربي، فبنخلي اتجاه الصفحة من اليمين للشمال
    st.markdown(
        "<style>"
        ".stApp{direction:rtl;}"
        ".stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label,.stApp [data-testid='stMarkdownContainer']{text-align:right;}"
        "</style>",
        unsafe_allow_html=True,
    )
    st.title("توقع نتيجة ماتش في الليجا")
    st.caption("موديل بيرد على سؤال واحد: مين هيكسب؟ الاحتمالات تقدير من فورم الفريقين، مش ضمانة.")

    with st.spinner("بنحمّل البيانات وندرّب الموديل..."):
        m, ready, t, model, test_acc, base_acc, test_n = get_data()

    if m.empty:
        st.error("مش قادرين نحمّل البيانات من football-data.co.uk دلوقتي. جرّب تاني بعد شوية.")
        st.stop()

    current = m[m.Season == CURRENT_SEASON]
    teams = sorted(current.HomeTeam.unique())
    if len(teams) < 2:
        teams = sorted(m.HomeTeam.unique())

    league_means = t[ROLL_COLS].mean()

    left, right = st.columns(2)
    home = left.selectbox("الفريق صاحب الأرض", teams, index=0,
                          format_func=ar)
    away = right.selectbox("الفريق الضيف", teams,
                           index=min(1, len(teams) - 1), format_func=ar)

    if home == away:
        st.warning("اختار فريقين مختلفين، مش نفس الفريق في الناحيتين.")
        st.stop()

    home_state = team_state(t, home, league_means)
    away_state = team_state(t, away, league_means)
    probs = predict_proba(model, home_state, away_state)

    st.subheader(f"{ar(home)} × {ar(away)}")
    c1, c2, c3 = st.columns(3)
    c1.metric(LABELS["H"], f"{probs['H'] * 100:.0f}%")
    c2.metric(LABELS["D"], f"{probs['D'] * 100:.0f}%")
    c3.metric(LABELS["A"], f"{probs['A'] * 100:.0f}%")

    top = max(probs, key=probs.get)
    if top == "D":
        st.caption("الماتش ده متقارب حسب فورم الفريقين، فالتعادل طالع أعلى احتمال. "
                   "ده مش شائع في الموديل ده، وبيحصل لما الفريقين قريبين من بعض.")
    else:
        st.caption(f"أعلى احتمال: {LABELS[top]} ({probs[top] * 100:.0f}%). "
                   "خد بالك إن التعادل غالبًا أقل احتمال في الموديل ده، وده جزء من مشكلة التعادل.")
    st.markdown("#### شكل الاحتمالات")
    for key in ["H", "D", "A"]:
        st.markdown(f"{LABELS[key]}: **{probs[key] * 100:.0f}%**")
        st.progress(float(probs[key]))

    thin = [ar(s["team"]) for s in (home_state, away_state) if not s["enough"]]
    if thin:
        st.info("الفريق ده لعب ماتشات قليلة في البيانات (" + "، ".join(thin) +
                ")، فالفورم بتاعه محسوب على متوسط الدوري. التوقع تقريبي.")

    st.divider()
    st.markdown("### آخر 5 ماتشات لكل فريق")
    f1, f2 = st.columns(2)
    for col, team in ((f1, home), (f2, away)):
        with col:
            st.markdown(f"**{ar(team)}**")
            form = recent_form(m, team, 5)
            if form.empty:
                st.write("مفيش ماتشات مسجلة للفريق ده.")
            else:
                st.dataframe(form, hide_index=True, width="stretch")

    with st.expander("الموديل ده إيه بالظبط؟"):
        st.markdown(
            "- **البيانات:** football-data.co.uk، الليجا من موسم 2021-22 لحد الموسم الحالي.\n"
            "- **الميزات:** متوسط آخر 5 ماتشات للأهداف والنقاط والتسديدات على المرمى لكل فريق (10 ميزات).\n"
            "- **الموديل:** LogisticRegression بـ `class_weight=\"balanced\"`، اتدرب على كل ماتش قبل 1 أغسطس 2026.\n"
            f"- **الدقة على {test_n} ماتش اختبار:** {test_acc:.3f}، والـ baseline اللي بيقول \"فوز صاحب الأرض\" دايمًا: {base_acc:.3f}.\n"
            f"- **خد بالك:** على {test_n} ماتش، الماتش الواحد بيساوي حوالي {100 / test_n:.1f} نقطة مئوية، "
            "فالفرق الصغير بين موديلين مش دليل على حاجة."
        )


if __name__ == "__main__":
    main()
