# AI Showcase – Local LLM Playground

This project is a minimal AI development sandbox for experimenting with local Large Language Models (LLMs) using Ollama and Python.

The goal is to understand how LLMs work at a system level:
- sending prompts
- receiving responses
- building simple AI applications
- later evolving into RAG and AI-integrated tools

---

# Prerequisites

## 1. Python
- Python 3.10+ installed
- Verify:
```bash
python --version
```

## 2. Git
- Required for version control
- Verify:
```bash
git --version
```

## 3. Ollama

Install Ollama: https://ollama.com

Verify installation:
```bash
ollama --version
```

Download and run a model:
```bash
ollama run llama3
```

# Setup Instructions

1. Clone repository
```bash
git clone https://github.com/JuergenPower/ai-showcase.git
cd ai-showcase
```

2. Create virtual environment

```bash
python -m venv .venv
```

3. Activate virtual environment (Windows)

```bash
.venv\Scripts\activate
```

4. Install dependencies

```bash
pip install -r requirements.txt
```


# Running the Project

Make sure Ollama is running with a model:

```bash
ollama run llama3
```

Then run the Python script:

```bash
python src\ask_llm.py
```