from pathlib import Path
import os
import json
import tempfile
import sys

import streamlit as st
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference.session import Conversation, TRANSCRIBE, load_engine

st.set_page_config(page_title="ChemRad-OCSR")
st.title("ChemRad-OCSR")
if st.sidebar.radio("View", ["Recorded example", "Live conversation"]) == "Recorded example":
    st.caption("Recorded four-turn evaluation · chem_000")
    sample = json.loads(Path(__file__).with_name("example.json").read_text(encoding="utf-8"))
    requests = [sample["question"], TRANSCRIBE,
                "Return to the initial reading-comprehension question.",
                "Copy the earlier structure-recognition response."]
    for idx, (request, answer) in enumerate(zip(requests, sample["turns"])):
        with st.chat_message("user"):
            if idx == 1:
                st.image(str(Path(__file__).with_name("example.png")), width=260)
            st.write(request)
        with st.chat_message("assistant"):
            st.write(answer["text"])
            st.caption(f'{answer["route"]} · {answer["reused"]} prefix tokens reused')
    st.stop()
st.caption("Upload a structure to obtain its SMILES, then ask a follow-up question.")
mode = st.radio("Task selection", ["Auto", "Dialogue", "Recognition"], horizontal=True)
state = st.session_state
if st.button("New conversation"):
    state.clear()
    st.rerun()
if "turns" not in state:
    state.turns = []
    state.uploads = tempfile.TemporaryDirectory()
for role, text, photo, info in state.turns:
    with st.chat_message(role):
        if photo:
            st.image(photo, width=260)
        st.write(text)
        if info:
            st.caption(info)
with st.form("request", clear_on_submit=True):
    prompt = st.text_input("Message", placeholder="What does [18F] mean in the previous SMILES?")
    upload = st.file_uploader("Structure image (optional)", type=["png", "jpg", "jpeg"])
    send = st.form_submit_button("Send")
if send and (prompt.strip() or upload):
    try:
        if not all(os.environ.get(key) for key in ("CHEMRAD_BASE", "CHEMRAD_ADAPTER")):
            raise RuntimeError("Live inference requires CHEMRAD_BASE and CHEMRAD_ADAPTER on a CUDA host.")
        if "session" not in state:
            state.session = Conversation(st.cache_resource(load_engine)())
        path = None
        if upload:
            path = str(Path(state.uploads.name) / f"turn-{len(state.turns)}.png")
            with Image.open(upload) as im:
                im.save(path)
        response = state.session.ask(prompt, path, mode)
        rendered = None
        if response["route"] == "specialist":
            mol = Chem.MolFromSmiles(response["text"].strip()) if response["text"].strip() else None
            if mol is not None and mol.GetNumAtoms():
                rendered = Draw.MolToImage(mol, size=(360,240))
        details = f'{response["route"]} · {response["reused_tokens"]} cached prefix tokens reused'
        state.turns.extend([("user", prompt or TRANSCRIBE, path, None),
                            ("assistant", response["text"], rendered, details)])
        st.rerun()
    except Exception as error:
        st.error(str(error))
