# 🧙‍♂️ Weekend Wizard

Weekend Wizard is a **CLI-based AI agent** that plans cozy weekend ideas using **tool-calling (MCP)** and a **planner → executor** architecture. It runs locally using **Ollama** (with Mistral 7B) and can call tools like weather lookup, book recommendations, jokes, dog pictures, and trivia.

This project demonstrates a **robust agent loop** that avoids common LLM failures (like partial outputs such as `1`) by separating planning from execution.

---

## ✨ Features

- Interactive CLI agent
- Planner → Executor design (stable on small models)
- Tool calling via MCP (Model Context Protocol)
- Local LLM execution using Ollama
- Defensive JSON parsing and retries

Available tools (from `server_fun.py`):
- `get_weather(lat, lon)`
- `book_recs(topic, limit)`
- `random_joke()`
- `random_dog()`
- `trivia()`

---

## 📁 Project Structure

```
weekend-wizard/
│
├── agent_fun.py        # Main CLI agent (planner + executor)
├── server_fun.py       # MCP tool server (defines tools)
├── README.md           # Project documentation
└── .venv/              # (optional) virtual environment
```

---

## 🔧 Requirements

- **Python 3.10+** (tested with Python 3.13)
- **Ollama** installed and running
- Internet connection (for OpenLibrary & weather APIs)
      
---

## 🧠 LLM Setup (Ollama)

1. Install Ollama from:
   
   https://ollama.com

2. Pull the required model:

   ```bash
   ollama pull mistral:7b
   ```

3. Verify Ollama is running:

   ```bash
   ollama list
   ```

---

## 🐍 Python Setup

### 1️⃣ Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it:

- **Windows**
  ```bash
  .venv\Scripts\activate
  ```

- **macOS / Linux**
  ```bash
  source .venv/bin/activate
  ```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Basic execution

```bash
python agent_fun.py
```

### Specify a custom tool server file (optional)

```bash
python agent_fun.py server_fun.py
```

Once running, you’ll see:

```
Connected tools: ['get_weather', 'book_recs', 'random_joke', 'random_dog', 'trivia']
```

Then interact with the agent:

```
You: I want 2 book ideas about mystery
```

Example output:

```
🔧 LLM called tool: book_recs
Agent:
1) The Hound of the Baskervilles – Arthur Conan Doyle
2) The Girl with the Dragon Tattoo – Stieg Larsson
```

Type `exit` or `quit` to stop.

---

## 🧩 How It Works (High Level)

1. **User input** goes to the planner LLM
2. Planner decides:
   - Which tool to call
   - With what arguments
3. MCP server executes the tool
4. Tool result is sent back to the LLM
5. LLM formats a final natural-language answer

This design prevents:
- Partial outputs (`1`, `ok`, etc.)
- Invalid JSON crashes
- Infinite tool loops

---

## 🛠 Troubleshooting

### ❌ Agent responds with `1`

- Ensure you are using the **planner → executor version** of `agent_fun.py`
- Set Ollama temperature to `0.0`
- Confirm `mistral:7b` is installed

### ❌ JSON errors

- Do not modify the SYSTEM prompt unless you understand the agent contract
- Ensure tools return valid JSON-serializable objects

### ❌ Tool not found

- Verify the tool exists in `server_fun.py`
- Restart the agent after changing tool definitions

---

## 🚀 Next Ideas

- Add memory (conversation state)
- Add tool usage tracing/logging
- Upgrade to multi-agent planner + critic
- Swap Mistral for a larger model (13B+) for better reasoning

---

## 📜 License

This project is for learning and experimentation purposes.

Happy hacking! 🎉

