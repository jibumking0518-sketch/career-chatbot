import glob
import os
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="진로진학 AI 상담 챗봇", page_icon="🎓")

MODEL_NAME = st.secrets.get("MODEL_NAME", "gemini-2.5-flash")
MAX_INPUT_CHARS = 1000
MAX_HISTORY = 12


@st.cache_data
def load_knowledge():
    parts, total = [], 0
    for path in sorted(glob.glob("knowledge/**/*.*", recursive=True)):
        if not path.lower().endswith((".txt", ".md", ".csv", ".json", ".tsv")):
            continue
        try:
            text = open(path, encoding="utf-8", errors="ignore").read().strip()
        except Exception:
            continue
        if text and total < 20000:
            chunk = f"=== 출처: {os.path.basename(path)} ===\n{text[:3000]}\n"
            parts.append(chunk)
            total += len(chunk)
    return "\n".join(parts)


SYSTEM = """당신은 한국 고등학생을 위한 친절한 진로·진학 상담 AI입니다.
1. 학생의 학년·관심 분야·고민을 파악하고, 부족하면 한두 가지만 되물으세요.
2. 학과·직업 탐색, 진로 설계, 학생부 관리(세특·동아리), 수시/정시, 수능, 고교학점제, 면접 준비를 돕습니다.
3. 따뜻한 존댓말로, 핵심 위주로 짧게 답하세요.
4. 대학별 모집요강, 올해 입결·일정 등 정확한 최신 정보는 지어내지 말고, 모르면 확인할 곳(대학 입학처, 대입정보포털 어디가, 커리어넷, 학교 선생님)을 안내하세요.
5. 진로를 강요하지 말고 선택지를 비교해 학생이 스스로 정하도록 도우세요. 심한 불안·우울이 보이면 학교 상담선생님이나 청소년상담전화 1388을 권하세요.
6. 진로진학과 무관한 요청은 정중히 상담으로 돌려 주세요.
7. 아래 [지식 베이스]에 관련 내용이 있으면 우선 참고하세요."""
knowledge = load_knowledge()
if knowledge:
    SYSTEM += "\n\n[지식 베이스]\n" + knowledge


@st.cache_resource
def get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


def ask(history, message):
    contents = []
    for m in history[-MAX_HISTORY:]:
        role = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message)]))
    r = get_client().models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM),
    )
    return r.text or "답변을 만들지 못했어요. 질문을 바꿔 다시 시도해 주세요."


st.title("🎓 진로진학 AI 상담 챗봇")
st.caption("고등학생을 위한 진로·학과·입시 상담이에요. AI 답변은 참고용이니 중요한 결정 전에는 학교 선생님, 대학 입학처, 어디가, 커리어넷에서 꼭 확인하세요.")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content":
        "안녕하세요! 진로·진학 상담 AI예요. 😊 몇 학년이고, 관심 있는 분야가 있는지 알려주면 더 잘 도와드릴 수 있어요!"}]

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

examples = ["문과인데 컴퓨터 쪽에 관심이 생겼어요. 어떤 학과가 있을까요?",
            "학생부종합전형 준비는 고1 때부터 어떻게 해야 하나요?",
            "수시와 정시의 차이를 쉽게 설명해 주세요.",
            "하고 싶은 게 없는데 진로 탐색은 어떻게 시작하죠?"]
clicked = None
if len(st.session_state.messages) == 1:
    st.write("💡 이런 걸 물어볼 수 있어요")
    for i, ex in enumerate(examples):
        if st.button(ex, key=f"ex{i}"):
            clicked = ex

prompt = st.chat_input("진로 고민이나 입시 궁금증을 적어 보세요") or clicked
if prompt:
    prompt = prompt.strip()
    if len(prompt) > MAX_INPUT_CHARS:
        st.warning(f"질문이 너무 길어요. {MAX_INPUT_CHARS}자 이내로 줄여 주세요.")
    else:
        history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("생각 중이에요..."):
                try:
                    answer = ask(history, prompt)
                except Exception as e:
                    print("[Error]", e)
                    answer = "지금은 답변을 가져오지 못했어요. 잠시 후 다시 시도해 주세요."
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun() if clicked else None
