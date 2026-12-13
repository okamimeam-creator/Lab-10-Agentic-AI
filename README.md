# Lab 10: Agentic AI — CrewAI Multi-Agent System & Topic Research Lab

This repository combines **Lab 10 (`Lab10.ipynb`)** with a full **Node.js + Python CrewAI** web application (`server.js`, `crew_runner.py`, `public/index.html`) that turns topic research into a multi-agent workflow.

## Architecture

- **CrewAI Multi-Agent Pipeline (`crew_runner.py` & `Lab10.ipynb`)**:
  1. **Senior Researcher** (uses `SerperDevTool` for live Google Search)
  2. **Senior Writer** (crafts a structured markdown article from the research report)
  3. **Fact-Check Editor** (verifies claims against the researcher's report and produces a corrected final output)
- **Web Application (`server.js` & `public/index.html`)**:
  - `POST /api/agentic-research` — runs the 2-agent (`basic`) or 3-agent (`editor`) CrewAI crew via `.venv`
  - `POST /api/research` — fast parallel Serper + Groq + Gemini lookup
  - `GET /api/outputs` & `GET /api/outputs/:name` — browse generated reports in `output/`
  - `GET /api/health` — environment & CrewAI readiness check

## Setup

1. Copy `.env.example` to `.env` and add valid API keys:
   - `SERPER_API_KEY` ([serper.dev](https://serper.dev))
   - `GEMINI_API_KEY` / `GOOGLE_API_KEY` ([aistudio.google.com/apikey](https://aistudio.google.com/apikey))
   - `GROQ_API_KEY` ([console.groq.com/keys](https://console.groq.com/keys))
2. Set up Python 3.12 + CrewAI with `uv`:
   ```powershell
   uv venv .venv --python 3.12
   uv pip install --python .venv\Scripts\python.exe "crewai[google-genai]" crewai_tools litellm requests python-dotenv ipykernel nbformat nbclient jupyter
   ```
3. Install Node dependencies (if `node_modules/` is not present):
   ```powershell
   npm install
   ```
4. Run the CrewAI CLI or server:
   ```powershell
   .venv\Scripts\python.exe crew_runner.py --topic "Artificial Intelligence" --mode editor
   .\start_server.ps1
   ```
   Then open `http://localhost:3000`.
