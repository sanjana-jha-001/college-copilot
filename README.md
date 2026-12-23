# 🎓 College Copilot — Private, Offline AI for Students

![Status](https://img.shields.io/badge/Deployment-Not_Deployed_(Local)-lightgrey?style=flat-square)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Local_LLM-Ollama-000000?style=flat-square&logo=ollama&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)

Reads scattered college info (WhatsApp exports, notice PDFs, screenshots), matches it to the student's
subjects/attendance/interests and answers: **"What matters for ME right now and what should I do?"**

## Run
1. Install [Ollama](https://ollama.com), then: `ollama pull qwen2.5:7b` (optional vision: `ollama pull qwen2.5vl:7b`)
2. `pip install -r requirements.txt`
3. `streamlit run app.py`
4. Upload `sample_chat.txt` from the sidebar to test, then your friend's real chat.

## Features
- WhatsApp chat parser (Android + iOS formats), Hinglish-aware extraction ("kal", "aaj")
- Notice PDFs + screenshots (local vision model)
- Priority ranking by urgency x your subjects x your interests; other-branch notices are dropped
- Attendance planner: classes you must attend, safe bunks left, bunk simulator (pure code, no LLM math)
- Internship tab with links, Ask-anything chat (Hinglish), ready-to-send morning WhatsApp message
- Calendar (.ics) export, profile saved locally

## Why open source
Private chats and attendance never leave the laptop, works with no internet, model is swappable, costs nothing.

## Files
- `app.py` — Streamlit web interface.
- `core.py` — Chat parsing, ranking, attendance math, and LLM helpers.
- `sample_chat.txt` — Sample WhatsApp export for quick testing.
- `requirements.txt` — Python dependencies.

## Deployment Status
**Not deployed** (built to run offline on your machine so private chats and attendance never leave the laptop).
