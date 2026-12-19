import streamlit as st
from openai import OpenAIError

from bot import DATA_FILE, get_setting, load_data, stream_answer

st.set_page_config(page_title="SkyNova Airways Assistant", page_icon="✈️")


@st.cache_data
def get_data(modified: float):
    # Keyed on the file's modified time, so saving the spreadsheet reloads it.
    return load_data()


st.title("✈️ SkyNova Airways Assistant")
st.caption("Ask about booking, baggage, check-in, changes, delays, onboard services and miles.")

if not get_setting("openai_api_key"):
    st.error("Add openai_api_key to the .env file, or to the app's secrets on Streamlit Cloud.")
    st.stop()

df = get_data(DATA_FILE.stat().st_mtime)
messages = st.session_state.setdefault("messages", [])
picked = None

with st.sidebar:
    if st.button("New chat", width="stretch"):
        messages.clear()
    st.subheader("Example questions")
    for category, group in df.groupby("Category", sort=False):
        with st.expander(f"{category} ({len(group)})"):
            for row in group.itertuples():
                if st.button(row.Question, key=f"q{row.Index}", width="stretch"):
                    picked = row.Question

for m in messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Type your question") or picked
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            pending = messages + [{"role": "user", "content": question}]
            reply = st.write_stream(stream_answer(pending, df))
            messages += [pending[-1], {"role": "assistant", "content": reply}]
        except OpenAIError as e:
            st.error(f"OpenAI could not answer: {e}")
