"""The active index must resolve (pointer-aware) before caching, so a promoted
index version is used without restarting the app."""

from streamlit.testing.v1 import AppTest


APP_SCRIPT = r'''
import streamlit as st
import app.services.retrieval as svc

calls = []

def fake_load(path):
    calls.append(path)
    return (f"index::{path}", [{"doc_id": "D", "chunk_id": "c", "text": "text"}])

svc.load_vector_store = fake_load
svc.get_index_path = lambda: "artifacts/faiss_qwen_5000"
first = svc.get_index_and_chunks()
svc.get_index_path = lambda: "artifacts/index_versions/v-test"
second = svc.get_index_and_chunks()
third = svc.get_index_and_chunks()
st.session_state["calls"] = calls
st.session_state["paths"] = [first[2], second[2], third[2]]
'''


def test_promoted_index_is_picked_up_without_restart():
    app = AppTest.from_string(APP_SCRIPT, default_timeout=30).run()
    assert not app.exception
    calls = app.session_state["calls"]
    assert len(calls) == 2  # one load per distinct resolved path
    assert calls[0].endswith("faiss_qwen_5000")
    assert calls[1].endswith("index_versions\\v-test") or calls[1].endswith(
        "index_versions/v-test"
    )
    paths = app.session_state["paths"]
    # Re-reading the same resolved path reuses the cached resource.
    assert paths[1] == paths[2]
