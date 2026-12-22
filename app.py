"""Part E, Task E4: offline Streamlit care console (guard, then grounded answer)."""
import json
from pathlib import Path

import streamlit as st

import rag
from guards import guard
from mock_llm import FALLBACK, REFUSAL

ROOT = Path(__file__).resolve().parent
CHOICE = json.loads((ROOT / "outputs" / "rag_choice.json").read_text())


@st.cache_resource
def chunk_store(strategy):
    return rag.build_store(strategy)


st.title("Airtel Care Desk assistant")
st.caption("Answers come only from the help-centre articles (%s chunks, k=%d, threshold %.2f)."
           % (CHOICE["strategy"], CHOICE["k"], CHOICE["threshold"]))

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: %s" % decision
        st.warning(outcome)
    else:
        outcome = rag.answer(chunk_store(CHOICE["strategy"]), question, CHOICE["k"], CHOICE["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### History")
for item in st.session_state.history:
    st.sidebar.markdown("**Q:** %s\n\n**A:** %s" % (item["question"], item["outcome"]))
    st.sidebar.divider()
