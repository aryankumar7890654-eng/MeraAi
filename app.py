"""
Mera AI v3 - personal AI tool: documents, awaaz, aur yaaddasht.

    streamlit run app.py

Naya v3 me:
  - Apne PDF/TXT/MD documents par sawaal (RAG, Gemini embeddings + numpy search)
  - Chat history SQLite me save — app band karne ke baad bhi rahe
  - Jawab word-by-word stream hote hain
  - v2 wali awaaz (Sarvam STT + TTS) waise hi
"""

import json
import os
import time
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

import rag
import store
import sarvam_voice as voice

APP_VERSION = "3.0.0"

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:{action}"
OLLAMA_URL = "{base}/api/chat"

DEFAULT_SYSTEM_PROMPT = (
    "Tum mera personal assistant ho. Chhote, seedhe jawab do. "
    "Agar kuch pata na ho to saaf bolo ki pata nahi, bana ke mat batao."
)

DOCS_INSTRUCTION = (
    "Neeche diye gaye documents ke hisson ke aadhar par jawab do. "
    "Agar jawab documents me nahi hai to saaf bolo 'documents me yeh nahi mila'. "
    "Jawab me [1], [2] jaise number lagao taaki pata chale kaun se hisse se aaya."
)

load_dotenv()

DATA_DIR = Path(os.getenv("MERAAI_DATA_DIR") or (Path(__file__).parent / "data"))

# ---------------------------------------------------------------- branding
BRAND_NAME = os.getenv("BRAND_NAME", "Mera AI")
BRAND_TAGLINE = os.getenv("BRAND_TAGLINE", "Documents me se jawab, awaaz me sawaal. Likho ya mic dabao.")
WHATSAPP = os.getenv("WHATSAPP_NUMBER", "")
APP_ICON = os.getenv("APP_ICON", "🤖")  # emoji ya image ka URL
CLIENT_MODE = os.getenv("MERAAI_CLIENT_MODE", "") == "1"  # client ke liye simple UI

st.set_page_config(page_title=BRAND_NAME, page_icon=APP_ICON, layout="wide")


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner=False)
def get_index(path: str) -> rag.Index:
    return rag.Index(path).load()


@st.cache_resource(show_spinner=False)
def get_db(path: str):
    return store.connect(path)


index = get_index(str(DATA_DIR / "index.npz"))
con = get_db(str(DATA_DIR / "chat.db"))


# ---------------------------------------------------------------- LLM (stream)
def gemini_stream(api_key, model, system_prompt, messages, temperature):
    """Gemini se streaming jawab. Pehle next() par request jaati hai."""
    contents = []
    for m in messages:
        role = "user" if m["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})

    payload = {"contents": contents, "generationConfig": {"temperature": temperature}}
    if system_prompt.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    url = GEMINI_BASE.format(model=model, action="streamGenerateContent")
    try:
        r = requests.post(url, params={"key": api_key, "alt": "sse"}, json=payload,
                          stream=True, timeout=180)
    except requests.RequestException as e:
        raise RuntimeError(f"Gemini tak nahi pahunch paya: {e}") from e
    if r.status_code != 200:
        raise RuntimeError(f"Gemini error {r.status_code}: {r.text[:600]}")

    r.encoding = "utf-8"  # warna requests Latin-1 maan leta hai aur Hindi text bigad jata hai
    got = False
    for raw in r.iter_lines():  # bytes milte hain, UTF-8 khud decode karte hain
        if not raw:
            continue
        line = raw.decode("utf-8", errors="replace")
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        if obj.get("promptFeedback", {}).get("blockReason"):
            raise RuntimeError(f"Gemini ne block kiya: {obj['promptFeedback']['blockReason']}")
        for cand in obj.get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                text = part.get("text")
                if text:
                    got = True
                    yield text
    if not got:
        raise RuntimeError("Gemini ne khali jawab diya (shayad safety filter).")


def ollama_stream(base_url, model, system_prompt, messages, temperature):
    """Local Ollama se streaming jawab."""
    chat = []
    if system_prompt.strip():
        chat.append({"role": "system", "content": system_prompt})
    chat.extend({"role": m["role"], "content": m["content"]} for m in messages)

    payload = {"model": model, "messages": chat, "stream": True,
               "options": {"temperature": temperature}}
    url = OLLAMA_URL.format(base=base_url.rstrip("/"))
    try:
        r = requests.post(url, json=payload, stream=True, timeout=300)
    except requests.RequestException as e:
        raise RuntimeError(
            f"Ollama se connect nahi hua ({url}). Check karo ki `ollama serve` chal raha hai. "
            f"Detail: {e}"
        ) from e
    if r.status_code != 200:
        raise RuntimeError(f"Ollama error {r.status_code}: {r.text[:600]}")

    r.encoding = "utf-8"
    got = False
    for raw in r.iter_lines():
        if not raw:
            continue
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if obj.get("error"):
            raise RuntimeError(f"Ollama error: {obj['error']}")
        text = (obj.get("message") or {}).get("content")
        if text:
            got = True
            yield text
        if obj.get("done"):
            break
    if not got:
        raise RuntimeError("Ollama ne khali jawab diya.")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    if CLIENT_MODE:
        st.caption(f"{BRAND_NAME} · settings chhupi hui hain")
        provider = "Gemini API (online)"
        api_key = os.getenv("GEMINI_API_KEY", "")
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        base_url = ""
        system_prompt = DEFAULT_SYSTEM_PROMPT
        temperature = 0.2
        history_limit = 12
        streaming = True
    else:
        st.header("Dimaag (LLM)")

    if not CLIENT_MODE:
        provider = st.radio("Engine", ["Gemini API (online)", "Ollama (local)"], horizontal=False)

        if provider.startswith("Gemini"):
            api_key = st.text_input("Gemini API key", value=os.getenv("GEMINI_API_KEY", ""),
                                    type="password",
                                    help="aistudio.google.com se free key. Ya .env me GEMINI_API_KEY.")
            model = st.text_input("Model", value=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
            base_url = ""
        else:
            base_url = st.text_input("Ollama URL", value="http://localhost:11434")
            model = st.text_input("Model", value="llama3.2")
            api_key = ""

        system_prompt = st.text_area("System prompt", value=DEFAULT_SYSTEM_PROMPT, height=100)
        temperature = st.slider("Temperature (0 = sabse accurate)", 0.0, 1.5, 0.2, 0.1)
        history_limit = st.slider("Kitni purani baatein yaad rakhe", 2, 40, 12, 2)
        streaming = st.checkbox("Jawab stream ho (word-by-word)", value=True)

    st.divider()
    st.header("Documents (RAG)")
    use_docs = st.checkbox("Documents se jawab do", value=len(index) > 0,
                           help="Indexed documents me se relevant hisse dhoondh kar AI ko diye jayenge.")
    top_k = st.slider("Kitne hisse dhoondhe", 1, 8, 4)
    strict = st.checkbox("Sirf documents se jawab (strict)", value=True,
                         help="On: kamzor match par AI 'documents me nahi mila' bolega, hawa me jawab nahi banayega.")
    verify = st.checkbox("Jawab verify karo (ek extra check)", value=True,
                         help="Jawab ke baad AI khud check karta hai ki jawab documents me hai ya nahi. Thoda slow.")

    uploads = st.file_uploader("PDF / TXT / MD / CSV", accept_multiple_files=True,
                               type=["pdf", "txt", "md", "markdown", "csv"])
    if st.button("Documents index karo", use_container_width=True):
        if not uploads:
            st.warning("Pehle koi file chuno.")
        elif not api_key.strip():
            st.error("Indexing ke liye Gemini API key chahiye (embeddings ke liye).")
        else:
            bar = st.progress(0.0, text="Shuru...")
            added = 0
            for i, up in enumerate(uploads, 1):
                bar.progress((i - 1) / len(uploads), text=f"{up.name} padh raha hoon...")
                try:
                    pages = rag.read_document_pages(up.name, up.getvalue())
                    pairs = rag.chunk_pages(pages)
                    if not pairs:
                        raise rag.RagError("isme text nahi mila.")
                    chunks = [c for _, c in pairs]
                    page_nos = [n for n, _ in pairs]
                    vectors = rag.embed_texts(api_key.strip(), chunks)
                    index.remove_source(up.name)  # dobara upload par purana hatao
                    index.add(up.name, chunks, vectors, pages=page_nos)
                    added += len(chunks)
                except rag.RagError as e:
                    st.error(f"{up.name}: {e}")
            if added:
                index.save()
                st.success(f"{added} tukde index ho gaye. Ab sawaal poocho.")
            bar.progress(1.0, text="Ho gaya")

    if len(index):
        st.caption("Indexed: " + ", ".join(f"{f}" for f in index.files))
        if st.button("Index saaf karo", use_container_width=True):
            index.clear()
            index.save()
            st.rerun()

    st.divider()
    st.header("Awaaz (Sarvam)")
    sarvam_key = st.text_input("Sarvam API key", value=os.getenv("SARVAM_API_KEY", ""),
                               type="password", help="dashboard.sarvam.ai se key.")
    use_mic = st.checkbox("Mic se bolke sawaal", value=True)
    use_voice = st.checkbox("Jawab bolke sunao", value=True)
    stt_language = st.selectbox(
        "Mic ki bhasha", ["unknown"] + list(voice.TTS_LANGUAGES),
        format_func=lambda c: "Auto-detect" if c == "unknown" else f"{voice.TTS_LANGUAGES[c]} ({c})",
    )
    tts_language = st.selectbox(
        "Jawab kis bhasha me bole", ["auto"] + list(voice.TTS_LANGUAGES),
        format_func=lambda c: "Auto (mic jaisi bhasha)" if c == "auto" else f"{voice.TTS_LANGUAGES[c]} ({c})",
    )
    speaker = st.text_input("Awaaz (speaker)", value=voice.DEFAULT_SPEAKER)
    pace = st.slider("Bolne ki raftaar", 0.5, 2.0, 1.0, 0.05)

    st.divider()
    st.header("Chat history")
    if st.button("Naya chat", use_container_width=True):
        st.session_state.conv_id = store.new_conversation(con)
        st.session_state.messages = []
        st.rerun()

    conversations = store.list_conversations(con)
    if conversations:
        ids = [c["id"] for c in conversations]
        titles = {c["id"]: c["title"] or "Naya chat" for c in conversations}
        current = st.session_state.get("conv_id")
        pick = st.selectbox("Purane chat", ids,
                            index=ids.index(current) if current in ids else 0,
                            format_func=lambda i: titles[i][:40])
        if pick != current:
            st.session_state.conv_id = pick
            st.session_state.messages = store.messages(con, pick)
            st.rerun()
        if st.button("Yeh chat delete karo", use_container_width=True):
            store.delete_conversation(con, pick)
            st.session_state.conv_id = None
            st.session_state.messages = []
            st.rerun()

    st.divider()
    st.caption(f"Mera AI v{APP_VERSION} · {len(index)} tukde · {len(conversations)} chats")


# ---------------------------------------------------------------- state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conv_id" not in st.session_state:
    st.session_state.conv_id = None
if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None
if "detected_lang" not in st.session_state:
    st.session_state.detected_lang = ""

# app khulte hi pichhla chat wapas kholo (history "yaaddasht" ka matlab yahi hai)
if st.session_state.conv_id is None:
    recent = store.list_conversations(con, limit=1)
    if recent:
        st.session_state.conv_id = recent[0]["id"]
        st.session_state.messages = store.messages(con, recent[0]["id"])


def ensure_conversation() -> str:
    if not st.session_state.conv_id:
        st.session_state.conv_id = store.new_conversation(con)
    return st.session_state.conv_id


def build_llm_messages(prompt: str, hits: list[dict]) -> list[dict]:
    """History + (agar RAG on hai) documents ka context joda hua sawaal."""
    history = [{"role": m["role"], "content": m["content"]}
               for m in st.session_state.messages[-history_limit:]]
    if not hits:
        return history

    context = rag.build_context(hits)
    augmented = (f"{DOCS_INSTRUCTION}\n\n=== DOCUMENTS ===\n{context}\n=== END ===\n\n"
                 f"Sawaal: {prompt}")
    return history[:-1] + [{"role": "user", "content": augmented}]


def verify_answer(context: str, answer: str) -> tuple[bool | None, str]:
    """Jawab sach me documents se hai ya nahi - ek chhota extra LLM check."""
    prompt = (f"DOCUMENTS:\n{context}\n\nANSWER:\n{answer}\n\n"
              "Kya yeh ANSWER sirf DOCUMENTS ke aadhar par hai? "
              "Pehli line me sirf OK ya NOT_OK likho, agle line me ek chhota kaaran.")
    messages = [{"role": "user", "content": prompt}]
    try:
        if provider.startswith("Gemini"):
            text = "".join(gemini_stream(api_key.strip(), model.strip(), "", messages, 0.0))
        else:
            text = "".join(ollama_stream(base_url.strip(), model.strip(), "", messages, 0.0))
    except RuntimeError:
        return None, ""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return None, ""
    return lines[0].upper().startswith("OK"), " ".join(lines[1:])[:300]


st.title(BRAND_NAME)
st.caption(BRAND_TAGLINE)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Documents ke hisse"):
                for i, hit in enumerate(msg["sources"], 1):
                    page = hit.get("page") or 1
                    st.markdown(f"**[{i}] {hit['source']}, page {page}** · score {hit['score']:.2f}")
                    st.caption(hit["text"][:400] + ("..." if len(hit["text"]) > 400 else ""))
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/mp3")


def answer_prompt(prompt: str):
    conv_id = ensure_conversation()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    hits: list[dict] = []
    if use_docs and len(index):
        try:
            with st.spinner("Documents me dhoondh raha hoon..."):
                qvec = rag.embed_texts(api_key.strip(), [prompt], task_type="RETRIEVAL_QUERY")
                hits = index.search(qvec[0], k=top_k, query_text=prompt,
                                    min_score=rag.MIN_SCORE if strict else 0.0)
        except rag.RagError as e:
            st.warning(f"Documents search nahi hue, bina documents jawab de raha hoon: {e}")
            hits = []

    llm_messages = build_llm_messages(prompt, hits)

    if use_docs and strict and len(index) and not hits:
        # kamzor match: AI ko call hi nahi karte, saaf inkaar
        answer = "Documents me iska jawab nahi mila."
        with st.chat_message("assistant"):
            st.warning(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        store.add_message(con, conv_id, "user", prompt)
        store.add_message(con, conv_id, "assistant", answer)
        return

    with st.chat_message("assistant"):
        if provider.startswith("Gemini"):
            gen = gemini_stream(api_key.strip(), model.strip(), system_prompt,
                                llm_messages, temperature)
        else:
            gen = ollama_stream(base_url.strip(), model.strip(), system_prompt,
                                llm_messages, temperature)

        answer = ""
        try:
            if streaming:
                answer = st.write_stream(gen)
            else:
                with st.spinner("Soch raha hoon..."):
                    answer = "".join(gen)
                st.markdown(answer)
        except RuntimeError as e:
            st.error(str(e))
            st.session_state.messages.pop()  # adhoora turn na UI me, na DB me
            if not store.messages(con, conv_id):  # khaali chat pada na rahe
                store.delete_conversation(con, conv_id)
                st.session_state.conv_id = None
            st.stop()

        if hits:
            with st.expander("Documents ke hisse"):
                for i, hit in enumerate(hits, 1):
                    page = hit.get("page") or 1
                    st.markdown(f"**[{i}] {hit['source']}, page {page}** · score {hit['score']:.2f}")
                    st.caption(hit["text"][:400] + ("..." if len(hit["text"]) > 400 else ""))

        if verify and hits and answer.strip():
            with st.spinner("Jawab verify kar raha hoon..."):
                ok, note = verify_answer(rag.build_context(hits), answer)
            if ok is True:
                st.success("Verify: jawab documents se match karta hai.")
            elif ok is False:
                st.warning(f"Verify: dhyaan do - {note or 'jawab documents se poora match nahi karta.'}")

        audio_bytes = None
        if use_voice and answer.strip():
            if not sarvam_key.strip():
                st.warning("Jawab bolne ke liye sidebar me Sarvam API key daalo.")
            else:
                lang = stt_language if tts_language == "auto" else tts_language
                if tts_language == "auto":
                    lang = st.session_state.detected_lang or "hi-IN"
                if lang not in voice.TTS_LANGUAGES:
                    lang = "hi-IN"
                with st.spinner("Awaaz bana raha hoon..."):
                    try:
                        audio_bytes = voice.speak(answer, sarvam_key.strip(), language_code=lang,
                                                  speaker=speaker.strip() or voice.DEFAULT_SPEAKER,
                                                  pace=pace)
                        st.audio(audio_bytes, format="audio/mp3", autoplay=True)
                    except voice.VoiceError as e:
                        st.warning(f"Awaaz nahi ban payi: {e}")

    message = {"role": "assistant", "content": answer}
    if hits:
        message["sources"] = hits
    if audio_bytes:
        message["audio"] = audio_bytes
    st.session_state.messages.append(message)
    # poora turn ek saath save — adhoora turn history me nahi jaata
    store.add_message(con, conv_id, "user", prompt)
    store.add_message(con, conv_id, "assistant", answer)


# ---------------------------------------------------------------- input
audio_value = st.audio_input("Ya bolo (mic) — record karke chhodo") if use_mic else None
prompt = st.chat_input("Apna sawaal likho...")

if prompt:
    if provider.startswith("Gemini") and not api_key.strip():
        st.error("Pehle sidebar me Gemini API key daalo (ya .env me GEMINI_API_KEY rakho).")
        st.stop()
    answer_prompt(prompt)

elif audio_value is not None:
    import hashlib

    audio_data = audio_value.getvalue()
    digest = hashlib.sha1(audio_data).hexdigest()
    if digest != st.session_state.last_audio_hash:
        st.session_state.last_audio_hash = digest
        if provider.startswith("Gemini") and not api_key.strip():
            st.error("Pehle sidebar me Gemini API key daalo.")
            st.stop()
        if not sarvam_key.strip():
            st.error("Mic ke liye sidebar me Sarvam API key daalo (dashboard.sarvam.ai).")
            st.stop()
        try:
            with st.spinner("Sun raha hoon..."):
                result = voice.transcribe(audio_data, sarvam_key.strip(), language_code=stt_language)
        except voice.VoiceError as e:
            st.error(str(e))
            st.stop()

        st.session_state.detected_lang = result["language_code"]
        st.info(f"Mic se suna: {result['transcript']}")
        answer_prompt(result["transcript"])

if WHATSAPP:
    st.divider()
    st.caption(f"Madad chahiye? [WhatsApp par baat karo](https://wa.me/{WHATSAPP})")
