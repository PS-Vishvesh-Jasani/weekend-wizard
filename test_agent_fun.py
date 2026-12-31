import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import agent_fun as agent


def final(answer):
    return {"action": "final", "answer": answer}


def tool(name, **args):
    return {"action": name, "args": args}


class FakeSession:
    """Stands in for the MCP session; an exception as the result is raised."""

    def __init__(self, result="tool data", is_error=False):
        self.result, self.is_error, self.calls = result, is_error, []

    async def call_tool(self, name, args):
        self.calls.append(name)
        if isinstance(self.result, Exception):
            raise self.result
        return NS(content=[NS(type="text", text=self.result)], isError=self.is_error)


class ExtractJsonTests(unittest.TestCase):
    def test_finds_object(self):
        for text in (
            '{"action": "x"}',
            '```json\n{"action": "x"}\n```',
            'Sure! {"action": "x"} Enjoy!',
        ):
            with self.subTest(text=text):
                self.assertEqual(agent.extract_json(text), {"action": "x"})

    def test_rejects_everything_else(self):
        for text in (None, "", "  ", "hello", "42", "[1, 2]", '{"action": '):
            with self.subTest(text=text), self.assertRaises(json.JSONDecodeError):
                agent.extract_json(text)


class CheckDecisionTests(unittest.TestCase):
    def test_flags_bad_shapes(self):
        actions = ["random_joke", "final"]
        for bad in (
            {},
            {"action": ["random_joke"]},
            {"action": "made_up"},
            {"action": "random_joke", "args": "none"},
            {"action": "final", "answer": {"a": 1}},
            final(" "),
        ):
            with self.subTest(bad=bad):
                self.assertTrue(agent.check_decision(bad, actions))
        self.assertEqual(agent.check_decision(tool("random_joke"), actions), "")
        self.assertEqual(agent.check_decision(final("hi"), actions), "")


class SystemPromptTests(unittest.TestCase):
    def test_describes_custom_tools(self):
        custom = NS(name="find_film", description="Find a film.", inputSchema={
            "properties": {"title": {"type": "string"}, "year": {"type": "integer"}},
            "required": ["title"],
        })
        prompt = agent.build_system_prompt([custom])
        self.assertIn("find_film(title: string, year: integer (optional))", prompt)
        self.assertIn("Find a film.", prompt)
        self.assertNotIn("book_recs", prompt)


class RestoreImageLinksTests(unittest.TestCase):
    LINK = "https://images.dog.ceo/breeds/elkhound-norwegian/n02091467_1.jpg"

    def test_links(self):
        context = json.dumps({"message": self.LINK, "status": "success"})
        for answer, expected in (
            ("A dog: [dog image URL]", f"A dog: {self.LINK}"),
            ("A dog!", f"A dog!\nPicture: {self.LINK}"),
            (f"A dog: {self.LINK}", f"A dog: {self.LINK}"),
            (f"[Dog picture]({self.LINK})", f"[Dog picture]({self.LINK})"),
            ("'Knock?' [very long pause] [dog image URL]", f"'Knock?' [very long pause] {self.LINK}"),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(agent.restore_image_links(answer, context), expected)
        self.assertEqual(agent.restore_image_links("No pictures", "plain text"), "No pictures")


class RestoreBooksTests(unittest.TestCase):
    STYLES = {"title": "The Mysterious Affair at Styles", "author": "Agatha Christie"}
    CARIBBEAN = {"title": "A Caribbean Mystery", "author": "Agatha Christie"}
    RESULT = json.dumps({"topic": "mystery", "results": [STYLES, CARIBBEAN]})
    ONE = "Read 'The Mysterious Affair at Styles'."
    BOTH = "Read The Mysterious Affair at Styles or A Caribbean Mystery."

    def test_adds_only_what_is_missing(self):
        added = "\nAlso from the book search: 'A Caribbean Mystery' by Agatha Christie"
        for question, answer, expected in (
            ("Include 2 book ideas about mystery", self.ONE, self.ONE + added),
            ("two mystery books please", self.ONE, self.ONE + added),
            ("2 book ideas about mystery", self.BOTH, self.BOTH),
            ("5 books about mystery", self.BOTH, self.BOTH),
            ("a mystery book", self.ONE, self.ONE),
        ):
            with self.subTest(question=question, answer=answer):
                self.assertEqual(agent.restore_books(question, answer, self.RESULT), expected)

    def test_ignores_other_formats(self):
        for text in ("not json", "[]", "{}", '{"results": null}', '{"results": ["x"]}'):
            with self.subTest(text=text):
                self.assertEqual(agent.restore_books("2 books", "hi", text), "hi")


class CoordinatesGivenTests(unittest.TestCase):
    def test_only_typed_coordinates_count(self):
        for role, text, lat, lon, expected in (
            ("user", "Weather at (40.7128, -74.0060)?", 40.7128, -74.006, True),
            ("user", "Weather at (40.7128, -74.0060)?", 40.7128, 74.006, False),   # wrong sign
            ("user", "Weather at (40.7128, -74.0060)?", -40.7128, -74.006, False),
            ("user", "Weather at (40.7128, -74.0060)?", -74.006, 40.7128, False),  # swapped
            ("user", "Weather at 40.7 N 74.0 W?", 40.7, -74.0, True),
            ("user", "Weather at 40.7 N 74.0 W?", 40.7, 74.0, False),
            ("user", "Weather at 40.7° N, 74.0° W?", 40.7, -74.0, True),
            ("user", "Weather at 33.9 S, 18.4 E?", -33.9, 18.4, True),
            ("user", "Weather at lat 40.7, lon -74.0?", 40.7, -74.0, True),
            ("user", "Weather at longitude -74.0 and latitude 40.7?", 40.7, -74.0, True),
            ("user", "2 books, and weather at 40.7 −74.0", 40.7, -74.0, True),
            ("user", "Weather on December 31, 2026?", 31, 2026, False),
            ("user", "Weather in Paris?", 48.8567, 2.3508, False),
            ("user", "Weather at 48.8567?", 48.8567, 2.3508, False),
            ("user", "Tool `x` returned: 48.8567 2.3508", 48.8567, 2.3508, False),
            ("assistant", "48.8567, 2.3508", 48.8567, 2.3508, False),
        ):
            with self.subTest(text=text):
                history = [{"role": role, "content": text}]
                self.assertEqual(agent.coordinates_given({"lat": lat, "lon": lon}, history), expected)
        self.assertFalse(agent.coordinates_given({}, [{"role": "user", "content": "1, 2"}]))


class ExpectedToolsTests(unittest.TestCase):
    def test_wording(self):
        for text, expected in (
            ("What's the weather in Paris?", ["get_weather"]),
            ("Is it raining in Paris?", ["get_weather"]),
            ("How cold is it in Oslo?", ["get_weather"]),
            ("Recommend a mystery novel", ["book_recs"]),
            ("Suggest something good to read", ["book_recs"]),
            ("What should I read next?", ["book_recs"]),
            ("A book about the weather", ["book_recs"]),
            ("hello", []),
        ):
            with self.subTest(text=text):
                self.assertEqual(agent.expected_tools(text), expected)

    def test_counts_novels(self):
        result = json.dumps({"results": [{"title": "One", "author": "A"}, {"title": "Two", "author": "B"}]})
        self.assertIn("'Two' by B", agent.restore_books("2 mystery novels", "Try One.", result))


class WeatherDayNoteTests(unittest.TestCase):
    def test_note_only_for_another_day(self):
        tuesday, saturday = "2026-12-29T08:45", "2027-01-02T08:45"
        for question, now, expected in (
            ("Plan my Saturday", tuesday, "(Tuesday), not a forecast for Saturday"),
            ("Weather tomorrow?", saturday, "not a forecast for tomorrow"),
            ("Ideas for the weekend", tuesday, "not a forecast for the weekend"),
            ("Plan my Saturday", saturday, ""),
            ("Ideas for the weekend", saturday, ""),
            ("Weather now?", tuesday, ""),
        ):
            with self.subTest(question=question, now=now):
                note = agent.weather_day_note(question, json.dumps({"local_time": now}))
                self.assertIn(expected, note)
                self.assertEqual(bool(note), bool(expected))
        self.assertIn("Saturday", agent.weather_day_note("Plan my Saturday", "plain text"))


TRIVIA = json.dumps({"question": "Capital of Australia?", "correct_answer": "Canberra",
                     "incorrect_answers": ["Sydney", "Melbourne", "Perth"]})


class QuizTests(unittest.TestCase):
    QUIZ = {"question": "Capital of Australia?", "answer": "Canberra",
            "options": ["Sydney", "Canberra", "Perth", "Melbourne"]}

    def test_marks_guesses(self):
        for guess, expected in (
            ("b", "Correct"), ("B)", "Correct"), ("canberra", "Correct"), ("Is it Canberra?", "Correct"),
            ("A", "Not quite"), ("I think Sydney", "Not quite"),
            ("I give up", "The answer is Canberra"), ("I don’t know", "The answer is Canberra"),
            ("H", ""), ("Sydney or Perth?", ""), ("hello", ""), ("Tell me a joke about Sydney", ""),
        ):
            with self.subTest(guess=guess):
                verdict = agent.mark_guess(self.QUIZ, guess)
                self.assertIn(expected, verdict)
                self.assertEqual(bool(verdict), bool(expected))

    def test_removes_trivia_written_by_the_model(self):
        plan = "It's a chilly day in New York! Let's plan a cozy day indoors."
        for answer, expected in (
            # the first two are real mistral:7b replies
            ("What is the correct answer to the trivia question you just received?",
             "Here's your trivia question:"),
            (plan + " Here's a trivia question to keep your mind warm: What is the name of the first "
             "living being to orbit Earth? A) Laika B) Trakker C) Sputnik D) Rover", plan),
            (plan + " Time for trivia! Who was first in orbit?\nA) Laika\nB) Rover\nThe answer is Laika. "
             "Enjoy your day!", plan + " Enjoy your day!"),
            (plan, plan),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(agent.remove_model_trivia(answer), expected)

    def test_other_formats_are_not_a_quiz(self):
        for text in ("plain text", "[]", "{}", '{"error": "no trivia"}'):
            with self.subTest(text=text):
                self.assertIsNone(agent.make_quiz(text))


class RunTurnTests(unittest.IsolatedAsyncioTestCase):
    TOOLS = {n: None for n in ("book_recs", "random_joke", "random_dog", "trivia")}
    TOOLS["get_weather"] = NS(inputSchema={
        "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}}, "required": ["lat", "lon"]})

    async def turn(self, user, replies, session=None, history=None, state=None):
        self.session = session or FakeSession()
        self.history = history or [{"role": "system", "content": "rules"}]
        self.requests = []
        self.allowed = []
        script = iter(replies)

        def chat(**kwargs):
            self.requests.append([m["content"] for m in kwargs["messages"]])
            self.allowed.append(kwargs["format"]["properties"].get("action", {}).get("enum"))
            reply = next(script)
            if isinstance(reply, Exception):
                raise reply
            return {"message": {"content": reply if isinstance(reply, str) else json.dumps(reply)}}

        with patch.object(agent, "chat", chat), patch("builtins.print"):
            return await agent.run_turn(self.session, self.TOOLS, self.history, user, state)

    async def test_four_tools_then_answer(self):
        answer = await self.turn(
            "Weather at (40.7, -74.0), 2 mystery books, a joke and a dog pic",
            [tool("get_weather", lat=40.7, lon=-74.0), tool("book_recs", topic="mystery"),
             tool("random_joke"), tool("random_dog"), final("plan"), {"ok": True}],
        )
        self.assertEqual(answer, "plan")
        self.assertEqual(len(self.session.calls), 4)
        for name in self.session.calls:  # the review sees every result
            self.assertIn(f"`{name}` returned", self.requests[-1][-1])

    async def test_guess_is_sent_back_for_the_tool(self):
        answer = await self.turn(
            "Tell me a joke", [final("made up"), tool("random_joke"), final("real"), {"ok": True}])
        self.assertEqual(answer, "real")
        self.assertEqual(self.session.calls, ["random_joke"])

    async def test_sent_back_for_each_skipped_tool(self):
        answer = await self.turn(
            "A joke and a dog pic",
            [final("guess"), tool("random_dog"), final("guess"), tool("random_joke"),
             final("real"), {"ok": True}])
        self.assertEqual(answer, "real")
        self.assertEqual(self.session.calls, ["random_dog", "random_joke"])

    async def test_only_tools_without_inputs_are_forced(self):
        tools = {
            "random_joke": NS(inputSchema={"properties": {}}),
            "book_recs": NS(inputSchema={"required": ["topic"]}),
        }
        with patch.object(self, "TOOLS", tools):
            await self.turn("Tell me a joke", [final("x"), tool("random_joke"), final("y"), {"ok": True}])
            self.assertEqual(self.allowed[1], ["random_joke"])
            await self.turn("Any good books?", [final("x"), final("Which topic?")])
            self.assertIn("final", self.allowed[1])

    async def test_guessed_coordinates_are_not_used(self):
        answer = await self.turn(
            "What's the weather in Paris?",
            [tool("get_weather", lat=48.8567, lon=2.3508)])
        self.assertEqual(answer, agent.ASK_COORDINATES)
        self.assertEqual(self.session.calls, [])

    async def test_made_up_weather_is_replaced(self):
        answer = await self.turn("What's the weather in Paris?", [final("It is 21C and sunny")])
        self.assertEqual(answer, agent.ASK_COORDINATES)

    async def test_made_up_weather_in_a_longer_answer_is_flagged(self):
        for replies in (
            [tool("random_joke"), final("Ha! It is 21C."), {"ok": True}],
            [tool("get_weather", lat=48.8, lon=2.3), final("x"), tool("random_joke"),
             final("Ha! It is 21C."), {"ok": True}],
        ):
            with self.subTest(replies=replies):
                answer = await self.turn("A joke and the weather in Paris", replies)
                self.assertIn("Ignore any weather above", answer)
                self.assertIn(agent.ASK_COORDINATES, answer)

    async def test_failed_weather_lookup_shows_no_weather(self):
        answer = await self.turn(
            "Weather at 48.85, 2.35?",
            [tool("get_weather", lat=48.85, lon=2.35), final("It is 21C and sunny"), {"ok": True}],
            FakeSession("503", is_error=True))
        self.assertNotIn("21C", answer)
        self.assertIn("couldn't look up", answer)

    async def test_changed_coordinates_are_corrected(self):
        for lat, lon in ((40.7128, 74.006), (-74.006, 40.7128)):
            with self.subTest(lat=lat, lon=lon):
                answer = await self.turn(
                    "Weather at (40.7128, -74.0060)?",
                    [tool("get_weather", lat=lat, lon=lon), tool("get_weather", lat=40.7128, lon=-74.006),
                     final("Cold."), {"ok": True}])
                self.assertEqual(answer, "Cold.")
                self.assertEqual(self.session.calls, ["get_weather"])
                self.assertIn("lat 40.7128, lon -74.006", self.requests[1][-1])

    async def test_made_up_novel_is_flagged(self):
        answer = await self.turn("Recommend a mystery novel", [final("Try X"), final("Try X")])
        self.assertIn("Not looked up", answer)

    async def test_custom_weather_tool_runs_without_coordinates(self):
        tools = {"get_weather": NS(inputSchema={
            "properties": {"city": {"type": "string"}}, "required": ["city"]})}
        with patch.object(self, "TOOLS", tools):
            answer = await self.turn(
                "What's the weather in Paris?",
                [tool("get_weather", city="Paris"), final("Rainy."), {"ok": True}])
        self.assertEqual(answer, "Rainy.")
        self.assertEqual(self.session.calls, ["get_weather"])

    async def test_trivia_answer_is_hidden_until_the_guess(self):
        state = {}
        answer = await self.turn(
            "Trivia please", [tool("trivia"), final("Here you go!"), {"ok": True}],
            FakeSession(TRIVIA), state=state)
        self.assertIn("Capital of Australia?", answer)
        self.assertNotIn("Canberra", str(self.requests))  # never sent to the model
        verdict = await self.turn("Canberra", [], history=self.history, state=state)
        self.assertIn("Correct", verdict)
        self.assertIsNone(state["quiz"])

    async def test_other_messages_leave_the_quiz_open(self):
        state = {"quiz": QuizTests.QUIZ}
        self.assertEqual(await self.turn("hello", [final("hi")], state=state), "hi")
        self.assertTrue(state["quiz"])

    async def test_day_is_remembered_when_coordinates_come_later(self):
        state = {}
        await self.turn("Weather in Paris on Saturday?", [final("Sunny")], state=state)
        answer = await self.turn(
            "48.85, 2.35", [tool("get_weather", lat=48.85, lon=2.35), final("Rain."), {"ok": True}],
            FakeSession(json.dumps({"local_time": "2026-12-29T08:45"})), history=self.history, state=state)
        self.assertIn("not a forecast for Saturday", answer)

    async def test_made_up_weather_after_giving_coordinates_is_replaced(self):
        state = {}
        await self.turn("Weather in Paris?", [final("Sunny")], state=state)
        answer = await self.turn("48.85, 2.35", [final("Sunny"), final("Sunny")],
                                 history=self.history, state=state)
        self.assertNotIn("Sunny", answer)

    async def test_repeated_guess_is_flagged(self):
        answer = await self.turn("Tell me a joke", [final("made up"), final("made up")])
        self.assertIn("Not looked up", answer)

    async def test_retry_keeps_history_and_can_call_tools(self):
        await self.turn("Tell me a joke", ["no json", tool("random_joke"), final("ha"), {"ok": True}])
        self.assertEqual(self.requests[1][:2], ["rules", "Tell me a joke"])
        self.assertEqual(self.session.calls, ["random_joke"])

    async def test_two_bad_replies_still_give_a_message(self):
        self.assertIn("invalid output", await self.turn("hello", ["bad", "bad"]))

    async def test_repeated_call_still_gives_an_answer(self):
        answer = await self.turn(
            "Tell me a joke", [tool("random_joke")] * agent.MAX_STEPS + [final("done"), {"ok": True}])
        self.assertEqual(answer, "done")
        self.assertEqual(self.session.calls, ["random_joke"])

    async def test_failed_tool_is_flagged(self):
        for session in (FakeSession(RuntimeError("boom")), FakeSession("bad input", is_error=True)):
            with self.subTest(session=session.result):
                answer = await self.turn(
                    "Tell me a joke", [tool("random_joke"), final("sorry"), {"ok": True}], session)
                self.assertIn("Not looked up", answer)

    async def test_dropped_book_is_added(self):
        answer = await self.turn(
            "2 book ideas about mystery",
            [tool("book_recs", topic="mystery", limit=2), final(RestoreBooksTests.ONE), {"ok": True}],
            FakeSession(RestoreBooksTests.RESULT))
        self.assertIn("A Caribbean Mystery", answer)

    async def test_review(self):
        for review, expected in (
            ({"ok": True, "answer": "ignored"}, "draft"),
            ("Looks good.", "draft"),
            ({"ok": False}, "draft"),
            ({"ok": False, "answer": "fixed"}, "fixed"),
        ):
            with self.subTest(review=review):
                answer = await self.turn("Trivia please", [tool("trivia"), final("draft"), review])
                self.assertEqual(answer, expected)


if __name__ == "__main__":
    unittest.main()
