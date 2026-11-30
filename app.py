# 강남대학교 취창업 공지 추천 (텍스트데이터분석 팀 프로젝트)
# 공지 한 건을 고르면, 내용이 가장 비슷한 공지를 TF-IDF + 코사인 유사도 순으로 추천합니다.
import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="비슷한 취창업 공지 찾기", page_icon="🎓", layout="centered")


@st.cache_resource
def load():
    df = pd.read_csv("data/notices_similar.csv", encoding="utf-8-sig").fillna("")
    df["words"] = df.tok.map(lambda s: s.split("|") if s else [])
    vec = TfidfVectorizer(analyzer=lambda x: x, min_df=2, max_df=0.5, sublinear_tf=True)
    X = vec.fit_transform(df.words)
    names = np.array(vec.get_feature_names_out())
    return df, X, names


df, X, names = load()

st.title("🎓 비슷한 취창업 공지 찾기")
st.caption(f"강남대학교 취창업 공지 {len(df):,}건({df.date.min()[:7]} ~ {df.date.max()[:7]}). "
           "공지 하나를 고르면 내용이 가장 비슷한 공지를 순서대로 보여 줍니다.")

kw = st.text_input("공지 제목에서 찾기 (선택)", placeholder="예: 면접, 자기소개서, 창업, 인턴, 현장실습")
cand = df[df.title.str.contains(kw, regex=False)] if kw.strip() else df
if cand.empty:
    st.warning("제목에 해당 단어가 있는 공지가 없습니다. 다른 단어를 입력해 보세요.")
    st.stop()

default = 0
if not kw.strip():
    hit = np.where(df.title.str.contains("릴레이 글로벌 취·창업 톡톡톡") & df.date.str.startswith("2026"))[0]
    if len(hit):
        default = int(hit[0])
order = cand.sort_values("date", ascending=False).index.tolist()
if default in order:
    start = order.index(default)
else:
    start = 0
base = st.selectbox(f"기준 공지 ({len(order):,}건, 최신순)", order, index=start,
                    format_func=lambda i: f"{df.date[i][:10]}  {df.title[i]}")


def snippet(body, n=160):
    b = re.sub(r"\s+", " ", body).strip()
    return b[:n] + ("…" if len(b) > n else "")


def note(i):
    if len(df.body[i]) < 30:
        st.caption("본문이 거의 없는 공지입니다(이미지 공지일 수 있음). 제목과 태그의 단어로만 비교됩니다.")
    else:
        st.write(snippet(df.body[i]))


st.subheader("기준 공지")
st.write(f"**{df.title[base]}**  ·  {df.date[base][:10]}  ·  {df.dept[base] or '-'}")
note(base)

sim = (X @ X[base].T).toarray().ravel()
sim[base] = -1                                     # 자기 자신 제외
top = [int(i) for i in np.argsort(-sim)[:10] if sim[i] > 0]

st.subheader("가장 비슷한 공지 10건")
if not top:
    st.info("이 공지와 겹치는 단어를 가진 공지가 없습니다.")
for rank, j in enumerate(top, 1):
    common = X[base].multiply(X[j]).toarray().ravel()          # 두 공지에 모두 있는 단어의 기여도
    words = [names[k] for k in np.argsort(-common)[:5] if common[k] > 0]
    with st.expander(f"{rank}. {df.title[j]}  ·  {df.date[j][:10]}  ·  유사도 {sim[j]:.2f}"):
        st.write("공통으로 중요한 단어: " + (", ".join(words) if words else "-"))
        note(j)

st.caption("방법: 공지를 TF-IDF 벡터로 바꾸고 코사인 유사도가 높은 순으로 추천합니다. "
           "유사도는 0~1이며 1에 가까울수록 단어 구성이 비슷합니다. 단어 구성을 비교하는 것이라 "
           "같은 사업의 이전 공지는 잘 찾지만, 제목과 본문이 짧은 이미지 공지는 정확도가 낮을 수 있습니다.")
