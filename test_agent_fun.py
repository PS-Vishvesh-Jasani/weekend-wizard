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
            ("user", "Weather at 40.7 N 74.0 W?", 40.7, -74.0, True),
            ("user", "Weather in Paris?", 48.8567, 2.3508, False),
            ("user", "Weather at 48.8567?", 48.8567, 2.3508, False),
            ("user", "Tool `x` returned: 48.8567 2.3508", 48.8567, 2.3508, False),
            ("assistant", "48.8567, 2.3508", 48.8567, 2.3508, False),
        ):
            with self.subTest(text=text):
                history = [{"role": role, "content": text}]
                self.assertEqual(agent.coordinates_given({"lat": lat, "lon": lon}, history), expected)
        self.assertFalse(agent.coordinates_given({}, [{"role": "user", "content": "1, 2"}]))


class RunTurnTests(unittest.IsolatedAsyncioTestCase):
    TOOLS = {n: None for n in ("get_weather", "book_recs", "random_joke", "random_dog", "trivia")}

    async def turn(self, user, replies, session=None):
        self.session = session or FakeSession()
        self.history = [{"role": "system", "content": "rules"}]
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
            return await agent.run_turn(self.session, self.TOOLS, self.history, user)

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
            [tool("get_weather", lat=48.8567, lon=2.3508), final("Which coordinates?")])
        self.assertEqual(answer, "Which coordinates?")
        self.assertEqual(self.session.calls, [])
        self.assertEqual(self.allowed[1], ["final"])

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
