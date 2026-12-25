"""Demo page.  streamlit run app.py"""

import streamlit as st

from detector.predict import AudioError, Predictor

LABELS = {"real": "Sounds like a real voice", "fake": "Sounds AI-generated", "uncertain": "Not sure"}

st.set_page_config(page_title="Deep Voice Defender")
st.title("Deep Voice Defender")
st.write("Upload a voice note or record one to check whether the voice sounds real or AI-generated.")


@st.cache_resource
def predictor():
    return Predictor()


upload = st.file_uploader("Audio file", type=["wav", "flac", "mp3", "ogg", "opus", "m4a"])
recording = st.audio_input("Or record your voice")
audio = upload or recording

if audio:
    st.audio(audio)
    try:
        with st.spinner("Listening..."):
            result = predictor()(audio.getvalue())
    except AudioError as e:
        st.error(str(e))
    else:
        st.subheader(LABELS[result["verdict"]])
        st.metric("Estimated chance it is AI-generated", f"{result['probability_fake']:.0%}")
        if len(result["windows"]) > 1:
            st.caption("Estimate for each part of the recording, by start time in seconds")
            st.line_chart(result["windows"], x="start", y="probability_fake", y_label="Chance of AI", x_label="Seconds")
        st.caption("This is an estimate, not proof. It can be wrong, above all on AI voices it has never heard.")
