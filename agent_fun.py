import asyncio
import json
import random
import re
import sys
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from contextlib import AsyncExitStack
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from ollama import chat

MODEL = "mistral:7b"
MAX_STEPS = 12  # room for all five tools, plus being sent back for skipped ones
DEFAULT_SERVER = Path(__file__).resolve().parent / "server_fun.py"

SYSTEM_INTRO = (
    "You are a cheerful weekend helper.\n"
    "You can call MCP tools.\n\n"
    "AVAILABLE TOOLS (ONLY THESE TOOLS EXIST):\n"
)

SYSTEM_RULES = (
    "TOOL USAGE RULES:\n"
    "- Never invent or assume tools that are not listed above.\n"
    "- If a tool covers what the user asks for, YOU MUST call it.\n"
    "- If a required argument is missing, ask the user for it instead of guessing.\n"
    "- Call at most ONE tool per response.\n"
    "- If the request needs several tools, call them one after another BEFORE the final answer.\n"
    "- Never make up anything a tool can look up. Use tool results only.\n\n"

    "RESPONSE FORMAT RULES:\n"
    "- When calling a tool, respond with EXACTLY ONE valid JSON object:\n"
    "  {\"action\": \"<tool_name>\", \"args\": {...}}\n"
    "- When finished, respond with EXACTLY ONE valid JSON object:\n"
    "  {\"action\": \"final\", \"answer\": \"...\"}\n"
    "- The answer must be a friendly plain-language string, not raw tool data.\n"
    "- Never output text outside JSON.\n"
    "- Never output multiple JSON objects.\n"
    "- No markdown.\n"
)


def build_system_prompt(tools) -> str:
    """Describe the tools the connected server really has, built-in or custom."""
    lines = []
    for i, tool in enumerate(tools, 1):
        schema = tool.inputSchema or {}
        required = schema.get("required", [])
        params = ", ".join(
            f"{name}: {spec.get('type', 'any')}{'' if name in required else ' (optional)'}"
            for name, spec in schema.get("properties", {}).items()
        )
        description = " ".join((tool.description or "").split())
        lines.append(f"{i}) {tool.name}({params})\n   - {description}\n")
    return SYSTEM_INTRO + "".join(lines) + "\n" + SYSTEM_RULES


# -------------------- LLM Helpers --------------------

def extract_json(text: str) -> Dict[str, Any]:
    """Return the first JSON object in text, ignoring code fences or chatter around it."""
    start = (text or "").find("{")
    if start == -1:
        raise json.JSONDecodeError("No JSON object found", text or "", 0)
    obj, _ = json.JSONDecoder().raw_decode(text, start)
    return obj


def check_decision(data: Dict[str, Any], actions: List[str]) -> str:
    """Return what is wrong with the model's decision, or "" if it is usable."""
    if data.get("action") not in actions:
        return f'"action" must be one of {actions}'
    if data["action"] == "final":
        answer = data.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            return '"answer" must be a non-empty string'
    elif not isinstance(data.get("args", {}), dict):
        return '"args" must be an object'
    return ""


def llm_json(messages: List[Dict[str, str]], actions: List[str]) -> Dict[str, Any]:
    """
    Ask the LLM for its next action, limited to the given action names.
    An unusable reply is retried once with the whole conversation, so the
    model can still choose a tool instead of being pushed into a guess.
    """
    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": actions},
            "args": {"type": "object"},
            "answer": {"type": "string"},
        },
        "required": ["action"],
    }
    attempt = list(messages)

    for _ in range(2):
        resp = chat(
            model=MODEL,
            messages=attempt,
            format=schema,
            options={"temperature": 0.0},
        )
        content = resp["message"]["content"] or ""

        try:
            data = extract_json(content)
            problem = check_decision(data, actions)
        except json.JSONDecodeError as e:
            problem = f"not a valid JSON object ({e.msg})"

        if not problem:
            return data

        attempt = messages + [
            {"role": "assistant", "content": content},
            {"role": "user", "content": (
                f"That reply was unusable: {problem}. "
                "Reply again with exactly one JSON object: a tool call or a final answer."
            )},
        ]

    return {
        "action": "final",
        "answer": "⚠️ Model returned invalid output repeatedly. Please try again.",
    }


def reflect_answer(question: str, answer: str, tool_context: str) -> str:
    """Check the answer against every tool result from this turn."""
    reflect = chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Check a draft answer against the user's request and the tool results.\n"
                    'If it is correct, reply {"ok": true}.\n'
                    'If not, reply {"ok": false, "answer": "<full corrected answer>"}.\n'
                    "Use only facts from the tool results, and keep every correct part of the draft."
                ),
            },
            {"role": "user", "content": (
                f"Request:\n{question}\n\n"
                f"Tool results:\n{tool_context}\n\n"
                f"Draft answer:\n{answer}"
            )},
        ],
        format={
            "type": "object",
            "properties": {"ok": {"type": "boolean"}, "answer": {"type": "string"}},
            "required": ["ok"],
        },
        options={"temperature": 0},
    )

    try:
        review = extract_json(reflect["message"]["content"])
    except json.JSONDecodeError:
        return answer

    corrected = review.get("answer")
    if review.get("ok") is False and isinstance(corrected, str) and corrected.strip():
        return corrected.strip()
    return answer


# -------------------- Tool Helpers --------------------

def format_tool_result(result) -> str:
    """Return the tool's own text, without the MCP wrapper around it."""
    if not result.content:
        return "(no result)"
    return "\n".join(
        c.text if c.type == "text" else c.model_dump_json() for c in result.content
    )


def restore_image_links(answer: str, tool_context: str) -> str:
    """Put back image links the model dropped or replaced with "[dog image URL]"."""
    links = re.findall(r"https?://[^\s\"'<>]+\.(?:jpe?g|png|gif|webp)", tool_context, re.IGNORECASE)
    placeholder = re.compile(r"\[[^\[\]]*\b(?:url|link|image|picture|photo)\b[^\[\]]*\](?!\()", re.IGNORECASE)
    for link in dict.fromkeys(links):
        if link in answer:
            continue
        answer, replaced = placeholder.subn(lambda _: link, answer, count=1)
        if not replaced:
            answer += f"\nPicture: {link}"
    return answer


NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def restore_books(question: str, answer: str, result_text: str) -> str:
    """Add books that book_recs found if the answer has fewer than the user asked for."""
    try:
        books = [b for b in json.loads(result_text)["results"] if b.get("title")]
    except (ValueError, TypeError, KeyError, AttributeError):
        return answer  # an error message, or a custom server's own format

    # "2 book ideas", "two mystery novels"; without a number, expect at least one
    match = re.search(r"\b(\d+|one|two|three|four|five)\s+(?:\w+\s+){0,2}(?:books?|novels?)\b", question.lower())
    wanted = 1
    if match:
        wanted = NUMBER_WORDS.get(match[1]) or int(match[1])

    def plain(text: str) -> str:
        return text.casefold().replace("’", "'")

    missing = [b for b in books if plain(b["title"]) not in plain(answer)]
    shortfall = wanted - (len(books) - len(missing))
    if shortfall <= 0 or not missing:
        return answer
    extra = ", ".join(f"'{b['title']}' by {b.get('author', 'Unknown')}" for b in missing[:shortfall])
    return f"{answer}\nAlso from the book search: {extra}"


ASK_COORDINATES = (
    "To check the weather, I need the latitude and longitude, not just a place name. "
    "For example: 48.8566, 2.3522"
)


def takes_coordinates(tool) -> bool:
    """True if the tool has lat and lon inputs; a custom weather tool may take a city instead."""
    inputs = ((tool.inputSchema if tool else None) or {}).get("properties", {})
    return "lat" in inputs and "lon" in inputs


def find_coordinates(text: str) -> List[Tuple[float, float]]:
    """
    Find (lat, lon) pairs in the text, keeping their order and signs:
    "40.7, -74.0", "40.7 N, 74.0 W" or "lat 40.7, lon -74.0".
    """
    text = text.replace("−", "-").replace("–", "-")
    number = r"([-+]?\d+(?:\.\d+)?)(?:\s*°)?(?:\s*([NSEW])\b)?"
    label = r"\b(?:%s)\b(?:\s+(?:is|of))?\W*?" + number

    def value(digits: str, direction: str) -> float:
        if direction:
            return abs(float(digits)) * (-1 if direction.upper() in "SW" else 1)
        return float(digits)

    lat = re.search(label % "lat|latitude", text, re.IGNORECASE)
    lon = re.search(label % "lon|lng|long|longitude", text, re.IGNORECASE)
    if lat and lon:
        pairs = [(value(*lat.groups()), value(*lon.groups()))]
    else:
        pairs = []
        separator = r"(?:\s*[,;/]\s*|\s+and\s+|\s+)"
        # the lookahead lets pairs overlap, so a stray number before them does no harm
        for m in re.finditer(rf"(?<![\w.+-])(?={number}{separator}{number})", text, re.IGNORECASE):
            first, second = value(m[1], m[2]), value(m[3], m[4])
            if (m[2] or "").upper() in ("E", "W") and (m[4] or "").upper() in ("N", "S"):
                first, second = second, first  # "74.0 W, 40.7 N"
            pairs.append((first, second))
    return [(la, lo) for la, lo in pairs if abs(la) <= 90 and abs(lo) <= 180]


def typed_coordinates(history: List[Dict[str, str]]) -> List[Tuple[float, float]]:
    """All coordinates the user typed, leaving out tool results."""
    return [
        pair for m in history
        if m["role"] == "user" and not m["content"].startswith("Tool `")
        for pair in find_coordinates(m["content"])
    ]


def coordinates_given(args: Dict[str, Any], history: List[Dict[str, str]]) -> bool:
    """True if the user typed this exact pair, rather than the model supplying or changing it."""
    try:
        lat, lon = float(args["lat"]), float(args["lon"])
    except (KeyError, TypeError, ValueError):
        return False
    return any(
        abs(lat - typed_lat) < 0.01 and abs(lon - typed_lon) < 0.01
        for typed_lat, typed_lon in typed_coordinates(history)
    )


DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def weather_day_note(question: str, result_text: str) -> str:
    """Return a note if the user asked about another day, as the tool only knows the weather now."""
    try:
        today = datetime.fromisoformat(json.loads(result_text)["local_time"]).weekday()
    except (ValueError, TypeError, KeyError):
        today = None  # a custom server's own format

    asked = re.findall(rf"\b(tomorrow|weekend|next week|{'|'.join(DAYS)})\b", question.lower())
    for day in asked:
        if day in DAYS and DAYS.index(day) == today:
            continue
        if day == "weekend" and today in (5, 6):
            continue
        name = day.capitalize() if day in DAYS else "the weekend" if day == "weekend" else day
        now = f" ({DAYS[today].capitalize()})" if today is not None else ""
        return f"\nℹ️ The weather is for right now{now}, not a forecast for {name}."
    return ""


# -------------------- Trivia --------------------
# The model never sees the question or its answer, so it cannot give them away.

def make_quiz(result_text: str) -> Optional[Dict[str, Any]]:
    """Turn a trivia result into a quiz with shuffled options, or None if it isn't one."""
    try:
        data = json.loads(result_text)
        options = [data["correct_answer"], *data["incorrect_answers"]]
        quiz = {"question": data["question"], "answer": data["correct_answer"], "options": options}
    except (ValueError, TypeError, KeyError):
        return None
    random.shuffle(options)
    return quiz


def remove_model_trivia(answer: str) -> str:
    """Drop any trivia the model wrote itself: it is made up, and the real question follows."""
    kept = []
    after_trivia = False
    for sentence in re.findall(r".+?(?:[.!?](?=\s)|\n|$)\s*", answer, re.DOTALL):
        about_trivia = re.search(r"\b(trivia|quiz)\b", sentence, re.IGNORECASE)
        # its question, options or answer may come as separate sentences
        continues = after_trivia and (
            sentence.rstrip().endswith("?")
            or re.search(r"(?:^|\s)[A-Da-d1-4][).]\s", sentence)
            or re.search(r"\banswer is\b", sentence, re.IGNORECASE)
        )
        after_trivia = bool(about_trivia or continues)
        if not after_trivia:
            kept.append(sentence)
    return "".join(kept).strip() or "Here's your trivia question:"


def show_quiz(quiz: Dict[str, Any]) -> str:
    lines = [f"{letter}) {option}" for letter, option in zip("ABCDEFGH", quiz["options"])]
    return "\n".join([f"❓ {quiz['question']}", *lines, "What's your guess?"])


def mark_guess(quiz: Dict[str, Any], user: str) -> str:
    """Return the verdict if the message is a guess or gives up, or "" if it is something else."""
    text = user.casefold().strip()
    options = quiz["options"]
    letter = re.fullmatch(r"\W*(?:option\s+)?([a-h])\W*", text)
    if letter:
        index = ord(letter[1]) - ord("a")
        guesses = options[index:index + 1]
    else:
        guesses = [o for o in options if o.casefold() == text]
        if not guesses and not expected_tools(user):
            guesses = [o for o in options if re.search(rf"(?<!\w){re.escape(o.casefold())}(?!\w)", text)]

    if len(guesses) == 1:
        if guesses[0] == quiz["answer"]:
            return f"✅ Correct! It's {quiz['answer']}."
        return f"❌ Not quite. The answer is {quiz['answer']}."
    if re.search(r"\b(give up|no idea|don'?t know|the answer|reveal)\b", text.replace("’", "'")):
        return f"The answer is {quiz['answer']}."
    return ""


def expected_tools(text: str) -> List[str]:
    """
    Tools the user's message clearly calls for, found by keyword. This is plain
    code on purpose: the model cannot be trusted to notice its own guesses.
    """
    t = text.lower()
    expected = []
    # "a book about the weather" is not a request for the weather
    not_topic = re.sub(r"\b(books?|novels?|jokes?|trivia|quiz)\b[^.?!,]*\babout (the )?weather\b", "", t)
    if re.search(
        r"\b(weather|temperature|forecast|raining|snowing|how (hot|cold|warm)"
        r"|(is|will) it (be )?(rain|snow|sunny|hot|cold|warm|windy|cloudy))\b", not_topic
    ):
        expected.append("get_weather")
    if re.search(
        r"\b(books?|novels?|novellas?|(good|great) reads?"
        r"|reading (list|ideas?|suggestions?|recommendations?)"
        r"|(something|anything|what)( \w+){0,3} to read|(should|can|could) i read)\b", t
    ):
        expected.append("book_recs")
    if re.search(r"\bjokes?\b", t):
        expected.append("random_joke")
    if re.search(r"\b(dogs?|pupp(y|ies))\b", t) and re.search(
        r"\b(pics?|pictures?|photos?|images?)\b", t
    ):
        expected.append("random_dog")
    if re.search(r"\b(trivia|quiz)\b", t):
        expected.append("trivia")
    return expected


# -------------------- Main Agent Loop --------------------

async def run_turn(session, tool_index, history: List[Dict[str, str]], user: str,
                   state: Optional[Dict[str, Any]] = None) -> str:
    """
    Handle one user message and always return an answer to show.
    state carries an open trivia or weather question from one message to the next.
    """
    state = {} if state is None else state

    if state.get("quiz"):
        verdict = mark_guess(state["quiz"], user)
        if verdict:
            state["quiz"] = None
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": verdict})
            return verdict

    history.append({"role": "user", "content": user})
    expected = expected_tools(user)

    # "48.85, 2.35" answers the agent's own question, so go back to what was asked before it
    weather_question = user
    if state.get("weather_question") and find_coordinates(user):
        weather_question = f"{state.pop('weather_question')} {user}"
        if "get_weather" not in expected:
            expected.append("get_weather")

    expected = [t for t in expected if t in tool_index]
    needs_coordinates = takes_coordinates(tool_index.get("get_weather"))
    weather_asked = "get_weather" in expected
    only_weather = expected == ["get_weather"]

    seen_calls = set()
    called_tools = set()  # includes calls that failed
    tool_payloads: List[str] = []
    book_result = ""
    weather_result = ""
    new_quiz = None
    pending = list(expected)
    if weather_asked and needs_coordinates and not typed_coordinates(history):
        pending.remove("get_weather")  # a reminder to call it would only invite a guess
    corrected = False
    all_actions = [*tool_index, "final"]
    actions = all_actions
    reminded_for: List[str] = []
    answer = None

    for _ in range(MAX_STEPS):  # bounded reasoning loop
        decision = llm_json(history, actions)
        actions = all_actions

        if decision["action"] == "final":
            uncalled = [t for t in pending if t not in called_tools]
            if uncalled and uncalled != reminded_for:
                # The model is answering without looking things up. Send it back,
                # again if needed, for as long as each reminder gets a tool called.
                reminded_for = uncalled
                # Tools without required inputs can always be called, so allow
                # nothing else next. Others may need a question to the user first.
                actions = [
                    t for t in uncalled
                    if tool_index[t] and not (tool_index[t].inputSchema or {}).get("required")
                ] or all_actions
                history.append({"role": "assistant", "content": json.dumps(decision)})
                history.append({"role": "user", "content": (
                    f"You have not called these tools yet: {', '.join(uncalled)}. "
                    "Do not guess. Call the next one now."
                )})
                continue
            answer = decision["answer"]
            break

        tname = decision["action"]
        args = decision.get("args", {})
        history.append({
            "role": "assistant",
            "content": json.dumps({"action": tname, "args": args}),
        })

        if tname == "get_weather" and needs_coordinates and not coordinates_given(args, history):
            weather_asked = True  # its answer may now contain made-up weather
            typed = find_coordinates(user)
            if typed and not corrected:
                corrected = True
                pairs = " or ".join(f"lat {lat}, lon {lon}" for lat, lon in typed)
                history.append({"role": "user", "content": (
                    f"Tool `get_weather` was not run, because the user typed {pairs}. "
                    "Call it again with exactly those values."
                )})
                continue
            if only_weather:
                answer = ""  # replaced below
                break
            # The model guesses these despite the prompt, so allow only a reply next.
            history.append({"role": "user", "content": (
                "Tool `get_weather` was not run, because the user has not given coordinates. "
                "Do not mention the weather."
            )})
            actions = ["final"]
            continue

        call_sig = (tname, json.dumps(args, sort_keys=True))
        if call_sig in seen_calls:
            history.append({"role": "user", "content": (
                f"You already called `{tname}` with those arguments. "
                "Use that result: call a different tool or give the final answer."
            )})
            continue
        seen_calls.add(call_sig)
        called_tools.add(tname)

        print(f"\n🔧 LLM called tool: {tname}")

        try:
            result = await session.call_tool(tname, args)
            payload = f"Tool `{tname}` returned:\n{format_tool_result(result)}"
            failed = result.isError
            if tname == "book_recs" and not failed:
                book_result = format_tool_result(result)
            if tname == "get_weather" and not failed:
                weather_result = format_tool_result(result)
            if tname == "trivia" and not failed:
                new_quiz = make_quiz(format_tool_result(result)) or new_quiz
                if new_quiz:
                    payload = (
                        "Tool `trivia` returned a question. The app shows it to the user below "
                        "your answer, so do not write a trivia question yourself."
                    )
        except Exception as e:
            payload = f"Tool `{tname}` failed: {e}"
            failed = True
        tool_payloads.append(payload)

        if not failed and tname in pending:
            pending.remove(tname)

        # Sent as "user" so the newest message is always a user turn;
        # some chat templates drop system text placed after one.
        history.append({"role": "user", "content": payload})

    if answer is None:  # out of steps: answer from what we have
        history.append({"role": "user", "content": (
            "No more tool calls are allowed. Give the final answer using only "
            "the tool results above, and say what is missing."
        )})
        answer = llm_json(history, ["final"])["answer"]

    if tool_payloads:
        tool_context = "\n\n".join(tool_payloads)
        answer = reflect_answer(user, answer, tool_context)
        # The model's own check misses these, so they are fixed in code.
        if new_quiz:
            answer = remove_model_trivia(answer)
        answer = restore_image_links(answer, tool_context)
        if book_result:
            answer = restore_books(user, answer, book_result)

    if weather_result:
        answer += weather_day_note(weather_question, weather_result)

    if weather_asked and needs_coordinates and not weather_result:
        # Nothing was looked up, so any weather in the answer is made up.
        if find_coordinates(user):
            message = "I couldn't look up the weather for those coordinates. Please check them and try again."
        else:
            message = ASK_COORDINATES
            state["weather_question"] = user
        if only_weather and called_tools <= {"get_weather"}:
            answer = message
        else:
            answer += f"\n⚠️ Ignore any weather above, as it was not looked up. {message}"
        if "get_weather" in pending:
            pending.remove("get_weather")

    if new_quiz:
        state["quiz"] = new_quiz
        answer += "\n" + show_quiz(new_quiz)

    if pending:
        answer += f"\n⚠️ Not looked up, so don't rely on it: {', '.join(pending)}"

    history.append({"role": "assistant", "content": answer})
    return answer


async def main():
    server_path = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_SERVER)

    exit_stack = AsyncExitStack()
    try:
        stdio = await exit_stack.enter_async_context(
            stdio_client(
                StdioServerParameters(
                    command=sys.executable,
                    args=[server_path],
                )
            )
        )
        r_in, w_out = stdio

        session = await exit_stack.enter_async_context(
            ClientSession(r_in, w_out)
        )

        try:
            await session.initialize()
        except Exception:
            await exit_stack.aclose()
            raise

        tools = (await session.list_tools()).tools
        tool_index = {t.name: t for t in tools}

        print("Connected tools:", list(tool_index.keys()))

        history: List[Dict[str, str]] = [
            {"role": "system", "content": build_system_prompt(tools)}
        ]
        state: Dict[str, Any] = {}

        while True:
            user = input("\nYou: ").strip()
            if not user or user.lower() in {"exit", "quit"}:
                break

            turn_start = len(history)
            try:
                answer = await run_turn(session, tool_index, history, user, state)
            except Exception as e:
                del history[turn_start:]  # drop the half-finished turn
                answer = f"⚠️ Something went wrong, so I couldn't answer that: {e}"
            print("Agent:", answer)

    finally:
        await exit_stack.aclose()


if __name__ == "__main__":
    asyncio.run(main())