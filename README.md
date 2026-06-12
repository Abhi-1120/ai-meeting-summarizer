# 🎙️ AI Meeting Audio Summarizer using Groq & LangChain

An end-to-end AI-powered meeting summarization pipeline that:

- Transcribes meeting audio using Groq Whisper
- Splits large transcripts into manageable chunks
- Summarizes each chunk independently
- Generates a consolidated professional meeting report
- Extracts:
  - Executive Summary
  - Key Discussion Points
  - Decisions Taken
  - Action Items
  - Risks / Open Issues

---

# 📂 Project Structure

```text
langchain/
│
├── 01_groq_basic.py
├── 02_langchain_pipeline.py
├── meeting_summary.txt
├── requirements.txt
│
└── audio_files/
    └── Council_Meeting.mp3
```

---

# 🚀 Features

### Audio Transcription

Uses Groq Whisper (`whisper-large-v3`) to convert meeting audio into text.

### Intelligent Chunking

Large transcripts are automatically split into smaller chunks to:

- Avoid context window limitations
- Improve summarization quality
- Reduce hallucinations

### AI-Powered Summarization

Uses Groq LLM (`llama-3.3-70b-versatile`) to extract:

- Important discussion points
- Decisions made
- Action items
- Risks and concerns

### Final Meeting Report Generation

All chunk summaries are combined into a professional report format.

---

# 🛠️ Tech Stack

- Python
- Groq API
- Whisper Large v3
- Llama 3.3 70B Versatile
- LangChain
- LangChain Groq
- RecursiveCharacterTextSplitter

---

# 📋 Prerequisites

- Python 3.10+
- Groq API Key

Create a Groq account:

https://console.groq.com

---

# 📦 Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd langchain
```

Create virtual environment:

```bash
python -m venv venv
```

Activate environment:

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🔑 Configure Environment Variables

Set your Groq API Key.

### Windows

```bash
set GROQ_API_KEY=your_api_key
```

### Linux / Mac

```bash
export GROQ_API_KEY=your_api_key
```

---

# 📥 Dependencies

```txt
groq==0.37.1
langchain==1.3.9
langchain-groq==1.1.3
```

Install manually:

```bash
pip install groq langchain langchain-groq
```

---

# ▶️ Run Basic Groq Pipeline

```bash
python 01_groq_basic.py
```

### Workflow

```text
Audio File
    ↓
Whisper Transcription
    ↓
Chunk Splitting
    ↓
Chunk Summaries
    ↓
Final Report Generation
    ↓
meeting_summary.txt
```

---

# ▶️ Run LangChain Pipeline

```bash
python 02_langchain_pipeline.py
```

### LangChain Flow

```text
Audio
 ↓
Whisper
 ↓
Transcript
 ↓
RecursiveCharacterTextSplitter
 ↓
Prompt Template
 ↓
ChatGroq
 ↓
Chunk Summaries
 ↓
Final Consolidated Report
```

---

# ⚙️ Models Used

## Transcription Model

```python
whisper-large-v3
```

Used for:

- Speech-to-text conversion
- Meeting transcription

## Summarization Model

```python
llama-3.3-70b-versatile
```

Used for:

- Meeting analysis
- Summarization
- Action item extraction
- Final report generation

---

# 📄 Sample Output

```markdown
# Executive Summary

Summary of the entire meeting.

# Key Discussion Points

- Topic 1
- Topic 2

# Decisions Taken

- Decision A
- Decision B

# Action Items

- Task 1
- Task 2

# Risks / Open Issues

- Risk 1
- Risk 2
```

---

# 📈 Example Use Cases

- Corporate Meetings
- Team Standups
- Sprint Retrospectives
- Client Calls
- Council Meetings
- Board Meetings
- Training Sessions
- Interview Recordings

---

# 🔍 Project Comparison

| Feature | Basic Groq Pipeline | LangChain Pipeline |
|----------|----------|----------|
| Audio Transcription | ✅ | ✅ |
| Chunking | ✅ Manual | ✅ Recursive Splitter |
| Summarization | ✅ | ✅ |
| LangChain Integration | ❌ | ✅ |
| Prompt Templates | ❌ | ✅ |
| Pipeline Composition | ❌ | ✅ |
| Production Scalability | Medium | High |

---

# 🧠 Learning Outcomes

This project demonstrates:

- Groq API Integration
- Whisper Speech-to-Text
- LLM Prompt Engineering
- Transcript Chunking Strategies
- LangChain Pipelines
- ChatGroq Integration
- AI-Powered Meeting Intelligence
- Large Context Processing

---

# 🔮 Future Improvements

- Speaker Identification
- Multi-language Support
- PDF Report Generation
- Email Report Delivery
- Vector Database Storage
- RAG-based Meeting Search
- Meeting Q&A Chatbot
- Streamlit Dashboard
- FastAPI Integration
- Real-time Meeting Summarization

---

# 📜 License

This project is intended for educational and learning purposes.

---

# 👨‍💻 Author

Built for learning Groq, Whisper, LangChain, and AI-powered meeting summarization workflows.