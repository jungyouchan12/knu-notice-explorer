# 강남대학교 취창업 공지 탐색기 (텍스트데이터분석 팀 프로젝트)
import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from kiwipiepy import Kiwi
from stopwords import STOP

st.set_page_config(page_title="취창업 공지 탐색기", page_icon="🎓", layout="wide")
MONTHS = [f"{m}월" for m in range(1, 13)]


@st.cache_data
def load_data():
    df = pd.read_csv("data/notices_app.csv", encoding="utf-8-sig").fillna("")
    theta = np.load("data/theta.npy")
    ts = pd.read_csv("data/topic_summary.csv", encoding="utf-8-sig")
    yt = pd.read_csv("data/year_topic.csv", encoding="utf-8-sig", index_col=0)
    se = pd.read_csv("data/seasonality_test.csv", encoding="utf-8-sig")
    df["dt"] = pd.to_datetime(df.date, errors="coerce")
    df["year"] = df.dt.dt.year
    df["month"] = df.dt.dt.month
    return df, theta, ts, yt, se


@st.cache_resource
def build_search(tok_series):
    vec = TfidfVectorizer(analyzer=lambda s: s.split(), min_df=2, max_df=0.5, sublinear_tf=True)
    X = vec.fit_transform(tok_series)
    kiwi = Kiwi()
    for w in ["재맞고", "대플", "취창업", "강인한H", "생성형AI"]:
        kiwi.add_user_word(w, "NNP")
    for w in ["취업캠프", "자기소개서", "현장실습", "인턴십"]:
        kiwi.add_user_word(w, "NNG")
    return vec, X, kiwi


df, theta, ts, yt, se = load_data()
vec, X, kiwi = build_search(df.tok)
LAB = ts.label.tolist()
K = len(LAB)


def qtok(q):
    return [m.form for m in kiwi.tokenize(q)
            if m.tag in {"NNG", "NNP", "SL"} and len(m.form) >= 2 and m.form not in STOP]


def season_index():
    t = pd.DataFrame(theta, columns=LAB)
    t["month"] = df.month.values
    bm = t.groupby("month").mean()
    return bm / t[LAB].mean()


SEASON = season_index()


def snippet(body, terms, n=130):
    b = re.sub(r"\s+", " ", body)
    for t in terms:
        p = b.find(t)
        if p >= 0:
            return "…" + b[max(0, p - 30):p + n]
    return b[:n]


st.title("🎓 강남대학교 취창업 공지 탐색기")
st.caption("취창업 공지 1,486건(2020.01~2026.11)을 텍스트 분석(LDA, TF-IDF)한 결과로 주제를 살펴보고 공지를 찾아 줍니다.")

tab1, tab2, tab3 = st.tabs(["주제로 보기", "검색어로 찾기", "프로젝트 요약"])

# ---------------- 탭 1: 주제로 보기 ----------------
with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        topic_name = st.selectbox("주제를 고르세요", LAB)
    k = LAB.index(topic_name)
    row = ts.iloc[k]
    sig = se[se.topic == topic_name]
    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("공지 수", f"{int(row.n_docs)}건")
        m2.metric("전체 대비", f"{row.share * 100:.0f}%")
        peak = SEASON[topic_name].idxmax()
        m3.metric("가장 몰리는 달", f"{peak}월", f"평소의 {SEASON[topic_name].max():.1f}배")
    st.markdown("**대표 단어**: " + " · ".join(row.top_words.split()[:10]))
    if len(sig):
        r = sig.iloc[0]
        ok = str(r["보정 후 유의(p<0.05/K)"]) == "True"
        st.markdown(
            f"**반복 패턴 검정**: 연도 간 상관 {r['연도 간 평균 상관']:.2f}, p={r['p값']:.3f} → "
            + ("매년 반복되는 패턴이 우연이 아님(보정 후 유의)" if ok else "경향은 있으나 보정 후에는 유의하지 않음(가능성 수준)")
        )
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**월별 계절 지수** (1.0 = 연평균, 클수록 그 달에 자주 나옴)")
        st.bar_chart(pd.DataFrame({"계절 지수": SEASON[topic_name].values}, index=MONTHS))
    with g2:
        st.markdown("**연도별 비율** (2026년은 11월까지)")
        st.line_chart(pd.DataFrame({"비율": yt[topic_name].values * 100}, index=[str(i) for i in yt.index]))
    st.markdown("**이 주제의 대표 공지** (주제 확률이 높은 순)")
    yr = st.slider("연도 범위", int(df.year.min()), int(df.year.max()), (int(df.year.min()), int(df.year.max())))
    m = (df.year >= yr[0]) & (df.year <= yr[1])
    cand = df[m].assign(p=theta[m.values, k]).sort_values("p", ascending=False).head(10)
    for _, r in cand.iterrows():
        with st.expander(f"{r.date}  {r.title}"):
            st.write(f"소속: {r.dept or '-'}  |  주제 확률: {r.p:.2f}")
            st.write(snippet(r.body, [], 200) if len(r.body) >= 30 else "본문이 거의 없는 공지입니다(이미지 공지일 수 있음).")

# ---------------- 탭 2: 검색어로 찾기 ----------------
with tab2:
    q = st.text_input("검색어를 입력하세요", value="면접 준비", placeholder="예: 면접 준비, 자기소개서, 창업, 인턴, 직무 특강, 현장실습")
    c1, c2, c3 = st.columns(3)
    method = c1.radio("검색 방식", ["제목 단순 일치 (최신순)", "TF-IDF 검색"], help="6개 검색어 60건 검증에서 제목 단순 일치 87%, TF-IDF 75%(판정 초안 기준)")
    n = c2.slider("보여줄 공지 수", 5, 20, 10)
    yr2 = c3.slider("연도 범위 ", int(df.year.min()), int(df.year.max()), (int(df.year.min()), int(df.year.max())))
    qt = qtok(q) if q.strip() else []
    if not qt:
        st.info("검색어에서 분석할 단어를 찾지 못했습니다. '지원', '신청' 같은 일반 단어는 제외됩니다.")
    else:
        st.write("검색에 쓰인 단어: " + ", ".join(qt))
        yrmask = ((df.year >= yr2[0]) & (df.year <= yr2[1])).values
        if method.startswith("TF-IDF"):
            qv = vec.transform([" ".join(qt)])
            sims = (X @ qv.T).toarray().ravel()
            sims[~yrmask] = -1
            order = [i for i in np.argsort(-sims) if sims[i] > 0][:50]
        else:
            hits = [(sum(t in df.title.iloc[i] for t in qt), df.dt.iloc[i], i) for i in range(len(df)) if yrmask[i]]
            hits = sorted([h for h in hits if h[0] > 0], key=lambda h: (-h[0], -h[1].value))
            order = [h[2] for h in hits][:50]
        if not order:
            st.warning("결과가 없습니다. 다른 검색어나 방식을 써 보세요.")
        else:
            top = order[:n]
            st.success(f"{len(order)}건 중 상위 {len(top)}건")
            for rank, i in enumerate(top, 1):
                r = df.iloc[i]
                ev = [t for t in qt if t in r.tok.split()]
                with st.expander(f"{rank}. {r.date}  {r.title}"):
                    st.write(f"소속 주제: **{LAB[int(r.dom)]}**  |  작성: {r.dept or '-'}")
                    st.write("근거 단어: " + (", ".join(ev) if ev else "(제목·태그 일치)"))
                    if len(r.body) < 30:
                        st.caption("본문이 거의 없는 공지입니다(이미지 공지일 수 있음). 제목과 태그로만 분석되었습니다.")
                    else:
                        st.write(snippet(r.body, qt))
            g1, g2 = st.columns(2)
            sub = df.iloc[order]
            with g1:
                st.markdown("**검색 결과가 주로 올라온 달** (상위 50건)")
                st.bar_chart(sub.month.value_counts().reindex(range(1, 13), fill_value=0).rename(index=lambda m: f"{m}월").to_frame("공지 수"))
            with g2:
                st.markdown("**검색 결과가 속한 주제** (상위 50건)")
                st.bar_chart(sub.dom.map(lambda d: LAB[int(d)]).value_counts().to_frame("공지 수"))
    st.caption("검색 정확도는 6개 검색어의 상위 10건 판정(precision@10) 기준이며, 놓친 공지 비율(재현율)은 측정하지 않았습니다.")

# ---------------- 탭 3: 프로젝트 요약 ----------------
with tab3:
    st.subheader("프로젝트 요약")
    a, b, c = st.columns(3)
    a.metric("수집 공지", "1,486건")
    b.metric("찾은 주제", "8개")
    c.metric("검색 precision@10", "TF-IDF 75% / 제목 일치 87%")
    st.markdown(
        """
- **데이터**: 강남대 홈페이지 취창업 공지(학교 허락 받아 크롤링), 2020.01~2026.11. 본문이 없는 이미지 공지 25.8%는 제목·태그로 분석.
- **방법**: Kiwi 형태소 분석 → LDA(K=8) → 월별·연도별 분석(순열검정, Bonferroni 보정) → 시드 변경 안정성 검증 → TF-IDF 검색과 정밀도 검증.
- **한계**: 이미지 공지 글자 미수집(OCR 미사용), 연도 변화는 게시 방식 변화일 수 있음, 일부 주제는 안정성이 낮음, 검색 검증은 소수 검색어·판정.
- **AI 사용**: 코드 작성과 분석 보조에 생성형 AI(Claude)를 사용했습니다.
"""
    )
    st.markdown("**주제 목록**")
    st.dataframe(ts.rename(columns={"topic": "번호", "label": "주제 이름", "n_docs": "공지 수", "share": "비율", "top_words": "대표 단어"}), hide_index=True, width="stretch")
