# 🧙‍♂️ Weekend Wizard

Weekend Wizard is a **CLI-based AI agent** that plans cozy weekend ideas using **tool-calling (MCP)** in a **single, bounded agent loop**. It runs locally using **Ollama** (with Mistral 7B) and can call tools like weather lookup, book recommendations, jokes, dog pictures, and trivia.

This project demonstrates an agent loop that handles common LLM failures: malformed replies, repeated tool calls, and answers made up without calling a tool.

---

## ✨ Features

- Interactive CLI agent
- Single agent loop, limited to 12 steps per request
- Tool calling via MCP (Model Context Protocol)
- Local LLM execution using Ollama
- Structured JSON replies, with one retry that keeps the full conversation
- Final answer checked against all tool results
- Warning when something you asked for was not looked up
- Trivia you can guess: the answer stays hidden until you reply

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
├── agent_fun.py        # Main CLI agent (agent loop)
├── server_fun.py       # MCP tool server (defines tools)
├── test_agent_fun.py   # Unit tests
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
├── Screenshots/        # Example runs
└── .venv/              # (optional) virtual environment, not committed
```

---

## 🔧 Requirements

- **Python 3.10+** (tested with Python 3.13)
- **Ollama** installed and running
- Internet connection (for the weather, book, joke, dog and trivia APIs)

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

Run these commands from the project folder.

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
python agent_fun.py path/to/my_server.py
```

The agent reads the tool list from the server, so custom tools are described to the model automatically.

Once running, you’ll see:

```
Connected tools: ['get_weather', 'book_recs', 'random_joke', 'random_dog', 'trivia']
```

Then interact with the agent:

```
You: I want 2 book ideas about mystery
```

Example output (the wording will vary):

```
🔧 LLM called tool: book_recs
Agent: Try The Mysterious Affair at Styles (1920) or A Caribbean Mystery (1964), both by Agatha Christie.
```

To try several tools at once:

```
You: Plan a cozy Saturday in New York at (40.7128, -74.0060). Include the current weather, 2 book ideas about mystery, one joke, and a dog pic.
```

Weather needs coordinates, not just a city name, and covers current conditions only.

Type `exit` or `quit` to stop.

---

## 🧪 Tests

The tests use scripted model replies, so they need neither Ollama nor the internet:

```bash
python -m unittest -v
```

---

## 🧩 How It Works (High Level)

1. The system prompt lists the tools the MCP server reports
2. The LLM replies with one JSON object: a tool call or a final answer
3. The MCP server executes the tool, and the result goes back to the LLM
4. Steps 2 and 3 repeat, for up to 12 model steps
5. If the LLM tries to answer without calling a tool the request clearly needs, it is sent back to call it
6. The LLM checks its final answer against all tool results before it is shown
7. If the weather tool takes `lat` and `lon`, code only runs it with the exact pair the user typed, and asks for coordinates if there are none
8. Code adds back any image link or requested book the LLM left out, and says so if you asked for another day's weather
9. For trivia, code shows the question and marks the guess; the LLM never sees either

This design handles:
- Malformed replies: one retry, then a clear message
- Repeated tool calls: the tool is not run again, and the LLM is told to use the result it has
- Tool or Ollama errors: the user gets a message and the session continues
- Missing lookups: the answer ends with a "Not looked up" warning

---

## 🛠 Troubleshooting

### ❌ "Something went wrong, so I couldn't answer that"

- Read the error at the end of the message
- Check that Ollama is running and that `ollama list` shows `mistral:7b`

### ❌ "Not looked up, so don't rely on it"

- The model skipped that tool, or the tool failed
- Check your internet connection, then ask again or ask for one thing at a time

### ❌ "Model returned invalid output repeatedly"

- Try rewording the request
- To try another model, change `MODEL` at the top of `agent_fun.py`

### ❌ Tool not found

- Verify the tool exists in `server_fun.py`
- Restart the agent after changing tool definitions

---

## 🚀 Next Ideas

- Remember conversations between sessions
- Add tool usage tracing/logging
- Upgrade to multi-agent planner + critic
- Swap Mistral for a larger model (13B+) for better reasoning

---

## 📜 License

This project is for learning and experimentation purposes.

Happy hacking! 🎉
