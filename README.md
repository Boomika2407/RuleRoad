# RuleRoad 🚦
A RAG-based Question Answering system for Tamil Nadu Traffic Rules powered by Groq LLM.

## Features
- Ask questions about TN Traffic Rules in natural language
- Answers grounded in the official TN Traffic Rules PDF
- Chat interface with source excerpts

## Tech Stack
- **PDF Parsing** – pdfplumber
- **Embeddings** – sentence-transformers (all-MiniLM-L6-v2)
- **Vector Store** – FAISS
- **LLM** – Groq API
- **UI** – Streamlit

## Setup

1. Clone the repo
   ```bash
   git clone https://github.com/your-username/RuleRoad.git
   cd RuleRoad
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Add your Groq API key in a `.env` file
   ```
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. Run ingestion (one time only)
   ```bash
   python ingest.py
   ```

5. Launch the app
   ```bash
   streamlit run app.py
   ```
