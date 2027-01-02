import json
import unittest
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from typing import Any

import httpx2
import openai
from analysis import (
    AskError,
    PropertyAsker,
    answer_schema,
    build_messages,
    parse_answer,
)
from vocabulary import Property, Quantity

from tests.fakes import (
    CHAT_PARAMETERS,
    FakeChatClient,
    config_prompt_set_map,
    recording_traces,
)

PROMPT_SETS = config_prompt_set_map()
OVERPOTENTIAL = PROMPT_SETS[Property.OVERPOTENTIAL]

GOOD = {
    "reported": True,
    "values": [
        {
            "evidence": "η of 270 mV",
            "quantity": "overpotential_mV",
            "value": 270,
            "unit": "mV",
            "material": "NiFe",
            "conditions": "10 mA cm-2",
        }
    ],
}


class StatusError(RuntimeError):
    """A provider's error answer, with what the asker reads from the OpenAI client's own."""

    body: Any = None

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class AnswerSchemaTest(unittest.TestCase):
    def test_quantities_limited_to_property(self):
        schema = answer_schema(Property.STABILITY)
        enum = schema["properties"]["values"]["items"]["properties"]["quantity"]["enum"]
        self.assertEqual(
            enum, ["duration_h", "cycles", "performance_loss_pct", "catalyst_loss_pct"]
        )
        self.assertNotIn("statement", schema["properties"])

    def test_economic_viability_has_statement_not_values(self):
        schema = answer_schema(Property.ECONOMIC_VIABILITY)
        self.assertEqual(
            schema["required"], ["statement_evidence", "statement", "assessment", "reported"]
        )

    def test_reported_comes_after_the_evidence(self):
        schema = answer_schema(Property.OVERPOTENTIAL)
        self.assertEqual(schema["required"], ["values", "reported"])


class BuildMessagesTest(unittest.TestCase):
    def test_few_shot_turns_then_passage(self):
        messages = build_messages(OVERPOTENTIAL, "PAGE TEXT")
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn(OVERPOTENTIAL.instructions, messages[0]["content"])
        roles = [m["role"] for m in messages[1:]]
        self.assertEqual(roles, ["user", "assistant"] * len(OVERPOTENTIAL.examples) + ["user"])
        self.assertIn("PAGE TEXT", messages[-1]["content"])
        first_answer = json.loads(messages[2]["content"])
        self.assertTrue(first_answer["reported"])
        example = OVERPOTENTIAL.examples[0].answer
        self.assertEqual(first_answer["values"][0]["value"], example.values[0].value)


class ParseAnswerTest(unittest.TestCase):
    def test_no_assessment_means_not_reported(self):
        raw = {
            "statement_evidence": "an overpotential of only 195 mV",
            "statement": "Low overpotential, so economically viable.",
            "assessment": "none",
            "reported": True,
        }
        answer = parse_answer(json.dumps(raw), Property.ECONOMIC_VIABILITY)
        self.assertFalse(answer.reported)
        self.assertIsNone(answer.statement)

    def test_assessment_keeps_a_statement(self):
        raw = {
            "statement_evidence": "costs 12 $ per m²",
            "statement": "Electrode material costs 12 $ per m².",
            "assessment": "cost or price figure",
            "reported": True,
        }
        answer = parse_answer(json.dumps(raw), Property.ECONOMIC_VIABILITY)
        self.assertTrue(answer.reported)
        self.assertEqual(answer.assessment, "cost or price figure")

    def test_plain_json(self):
        answer = parse_answer(json.dumps(GOOD), Property.OVERPOTENTIAL)
        self.assertEqual(answer.values[0].quantity, Quantity.OVERPOTENTIAL_MV)

    def test_fenced_json(self):
        answer = parse_answer("```json\n" + json.dumps(GOOD) + "\n```", Property.OVERPOTENTIAL)
        self.assertTrue(answer.reported)

    def test_values_override_reported_false(self):
        answer = parse_answer(json.dumps({**GOOD, "reported": False}), Property.OVERPOTENTIAL)
        self.assertTrue(answer.reported)

    def test_empty_statement_is_dropped(self):
        raw = json.dumps({"reported": False, "statement": "", "statement_evidence": ""})
        answer = parse_answer(raw, Property.ECONOMIC_VIABILITY)
        self.assertIsNone(answer.statement)

    def test_wrong_quantity_rejected(self):
        with self.assertRaises(ValueError):
            parse_answer(json.dumps(GOOD), Property.STABILITY)

    def test_not_json_rejected(self):
        with self.assertRaises(ValueError):
            parse_answer("The overpotential is 270 mV.", Property.OVERPOTENTIAL)


def asker(client, **changes):
    options = CHAT_PARAMETERS | changes
    return PropertyAsker(client, "m", **options)


class PropertyAskerTest(unittest.TestCase):
    def test_sends_its_model_parameters_and_the_json_schema(self):
        client = FakeChatClient(lambda messages, n: GOOD)
        answer = asker(client, temperature=0.7, max_tokens=321).ask(OVERPOTENTIAL, "text")
        self.assertEqual(answer.values[0].value, 270)
        payload = client.calls[0]
        self.assertEqual(payload["model"], "m")
        self.assertEqual((payload["temperature"], payload["max_tokens"]), (0.7, 321))
        self.assertEqual(payload["response_format"]["type"], "json_schema")

    def test_a_null_parameter_is_not_sent(self):
        for key in ("temperature", "top_p", "reasoning_effort", "seed", "presence_penalty"):
            client = FakeChatClient(lambda messages, n: GOOD)
            asker(client, **{key: None}).ask(OVERPOTENTIAL, "text")
            self.assertNotIn(key, client.calls[0], key)

    def test_top_p_and_reasoning_effort_are_sent_as_top_level_fields(self):
        client = FakeChatClient(lambda messages, n: GOOD)
        asker(client, top_p=0.9, reasoning_effort="high").ask(OVERPOTENTIAL, "text")
        payload = client.calls[0]
        self.assertEqual((payload["top_p"], payload["reasoning_effort"]), (0.9, "high"))
        self.assertEqual(payload["temperature"], 0.0)

    def test_seed_and_presence_penalty_are_sent_as_fields_and_top_k_in_the_extra_body(self):
        client = FakeChatClient(lambda messages, n: GOOD)
        asker(client, seed=7, presence_penalty=-0.5, top_k=20).ask(OVERPOTENTIAL, "text")
        payload = client.calls[0]
        self.assertEqual((payload["seed"], payload["presence_penalty"]), (7, -0.5))
        self.assertEqual(payload["extra_body"], {"top_k": 20})
        self.assertNotIn("top_k", payload)  # the OpenAI client has no such argument

    def test_a_null_top_k_is_not_sent(self):
        client = FakeChatClient(lambda messages, n: GOOD)
        asker(client).ask(OVERPOTENTIAL, "text")
        self.assertNotIn("extra_body", client.calls[0])

    def test_zero_is_a_sent_value(self):
        client = FakeChatClient(lambda messages, n: GOOD)
        asker(client, seed=0, presence_penalty=0.0).ask(OVERPOTENTIAL, "text")
        payload = client.calls[0]
        self.assertEqual((payload["seed"], payload["presence_penalty"]), (0, 0.0))

    def test_the_request_timeout_leaves_the_connect_timeout_short(self):
        for seconds, connect in ((90, 5), (2, 2)):
            with self.subTest(seconds):
                client = FakeChatClient(lambda messages, n: GOOD)
                asker(client, request_timeout=seconds).ask(OVERPOTENTIAL, "text")
                timeout = client.calls[0]["timeout"]
                self.assertEqual((timeout.read, timeout.connect), (seconds, connect))

    def test_seed_presence_penalty_and_top_k_can_be_overridden(self):
        names = ("seed", "presence_penalty", "top_k")

        def values(given):
            return tuple(getattr(given, name) for name in names)

        client = FakeChatClient(lambda messages, n: GOOD)
        base = asker(client, seed=1, presence_penalty=0.5, top_k=20, request_timeout=30)
        self.assertEqual(values(base.with_overrides()), (1, 0.5, 20))
        self.assertEqual(values(base.with_overrides(**dict.fromkeys(names))), (None, None, None))
        changed = base.with_overrides(seed=0, presence_penalty=0.0, top_k=5)
        self.assertEqual(values(changed), (0, 0.0, 5))
        self.assertEqual(changed.request_timeout, 30)

    def test_overrides_can_set_a_parameter_to_not_sent(self):
        base = asker(
            FakeChatClient(lambda messages, n: GOOD),
            temperature=0.7,
            top_p=0.9,
            reasoning_effort="low",
        )
        unchanged = base.with_overrides()
        self.assertEqual(
            (unchanged.temperature, unchanged.top_p, unchanged.reasoning_effort), (0.7, 0.9, "low")
        )
        cleared = base.with_overrides(temperature=None, top_p=None, reasoning_effort=None)
        self.assertEqual(
            (cleared.temperature, cleared.top_p, cleared.reasoning_effort), (None, None, None)
        )
        changed = base.with_overrides(top_p=0.5, reasoning_effort="max", max_tokens=10)
        self.assertEqual(
            (changed.top_p, changed.reasoning_effort, changed.max_tokens), (0.5, "max", 10)
        )
        self.assertEqual(base.with_overrides(max_tokens=None).max_tokens, base.max_tokens)

    def test_json_schema_can_be_switched_off(self):
        client = FakeChatClient(lambda messages, n: GOOD)
        asker(client, use_json_schema=False).ask(OVERPOTENTIAL, "text")
        self.assertNotIn("response_format", client.calls[0])

    def test_retries_once_with_feedback(self):
        client = FakeChatClient(lambda messages, n: "nonsense" if n == 1 else GOOD)
        answer = asker(client).ask(OVERPOTENTIAL, "text")
        self.assertTrue(answer.reported)
        self.assertEqual(len(client.calls), 2)
        self.assertIn("not usable", client.calls[1]["messages"][-1]["content"])

    def test_gives_up_after_retries(self):
        client = FakeChatClient(lambda messages, n: "nonsense")
        with self.assertRaises(AskError):
            asker(client, retries=1).ask(OVERPOTENTIAL, "text")
        self.assertEqual(len(client.calls), 2)

    def test_empty_answer_is_not_echoed_back(self):
        # Mistral rejects an assistant message without content with a 400.
        client = FakeChatClient(lambda messages, n: "" if n == 1 else GOOD)
        asker(client).ask(OVERPOTENTIAL, "text")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[1]["messages"], client.calls[0]["messages"])

    def test_answer_cut_off_by_reasoning_gets_a_bigger_budget(self):
        client = FakeChatClient(lambda messages, n: (None, "length") if n == 1 else GOOD)
        answer = asker(client, max_tokens=100).ask(OVERPOTENTIAL, "text")
        self.assertTrue(answer.reported)
        self.assertEqual([c["max_tokens"] for c in client.calls], [100, 400])

    def test_cut_off_every_time_says_so(self):
        client = FakeChatClient(lambda messages, n: (None, "length"))
        with self.assertRaisesRegex(AskError, "without answering"):
            asker(client).ask(OVERPOTENTIAL, "text")

    def test_provider_error_for_a_cut_off_answer_gets_a_bigger_budget(self):
        # Strata answers a JSON-schema request that ran out of tokens with a 502.
        def strata_cut_off():
            return StatusError(
                "Error code: 502 - structured output was incomplete (finish_reason=length); "
                "increase the output budget",
                502,
            )

        client = FakeChatClient(lambda messages, n: strata_cut_off() if n == 1 else GOOD)
        answer = asker(client, max_tokens=100).ask(OVERPOTENTIAL, "text")
        self.assertTrue(answer.reported)
        self.assertEqual([c["max_tokens"] for c in client.calls], [100, 400])

        client = FakeChatClient(lambda messages, n: strata_cut_off())
        with self.assertRaisesRegex(AskError, "without answering"):
            asker(client).ask(OVERPOTENTIAL, "text")

    def test_provider_400_fails_the_page_with_its_message(self):
        error = StatusError("Error code: 400 - Provider returned error", 400)
        error.body = {
            "message": "Provider returned error",
            "metadata": {"raw": json.dumps({"message": "Assistant message must have content"})},
        }
        client = FakeChatClient(lambda messages, n: error)
        with self.assertRaisesRegex(AskError, "Assistant message must have content"):
            asker(client).ask(OVERPOTENTIAL, "text")

    def test_other_client_errors_still_propagate(self):
        error = StatusError("unauthorized", 401)
        client = FakeChatClient(lambda messages, n: error)
        with self.assertRaises(RuntimeError) as caught:
            asker(client).ask(OVERPOTENTIAL, "text")
        self.assertNotIsInstance(caught.exception, AskError)


class UntracedCallTest(unittest.TestCase):
    def test_the_request_holds_nothing_for_langfuse(self):
        client = FakeChatClient(lambda messages, n: "nonsense" if n == 1 else GOOD)
        asker(client, top_k=20).ask(OVERPOTENTIAL, "text", page=4)
        for call in client.calls:
            self.assertEqual(
                set(call),
                {
                    "model",
                    "messages",
                    "max_tokens",
                    "timeout",
                    "temperature",
                    "extra_body",
                    "response_format",
                },
            )


class TracedCallTest(unittest.TestCase):
    """What a Trace shows of the calls of one `ask`, when calls are traced."""

    def setUp(self):
        self.traces = recording_traces(self)

    def test_a_call_is_named_after_the_property_with_its_page_and_attempt(self):
        client = FakeChatClient(lambda messages, n: "nonsense" if n == 1 else GOOD)
        asker(client).ask(OVERPOTENTIAL, "text", page=4)
        self.assertEqual([call.get("name") for call in client.calls], ["overpotential"] * 2)
        metadata = [call["metadata"] for call in client.calls]
        self.assertEqual([(m["page"], m["attempt"]) for m in metadata], [(4, 1), (4, 2)])

    def test_attempts_are_counted_over_every_kind_of_repeat(self):
        busy = StatusError("busy", 503)
        client = FakeChatClient(lambda messages, n: {1: busy, 2: "nonsense", 3: busy}.get(n, GOOD))
        asker(client, sleep=lambda seconds: None).ask(OVERPOTENTIAL, "text")
        self.assertEqual([call["metadata"]["attempt"] for call in client.calls], [1, 2, 3, 4])
        self.assertNotIn("page", client.calls[0]["metadata"])  # none was given

    def test_a_call_shows_exactly_the_parameters_it_was_sent_with(self):
        client = FakeChatClient(lambda messages, n: (None, "length") if n == 1 else GOOD)
        asker(client, max_tokens=100, temperature=None, seed=0, top_k=20).ask(OVERPOTENTIAL, "text")
        self.assertEqual(
            [call["metadata"].get("sent_parameters") for call in client.calls],
            [
                {"max_tokens": 100, "seed": 0, "top_k": 20},
                {"max_tokens": 400, "seed": 0, "top_k": 20},
            ],
        )

    def unusable(self, *replies, **changes):
        """The `unusable-answer` events of an `ask` that gets these replies, then a good one, as
        (reason, metadata)."""
        client = FakeChatClient(lambda messages, n: [*replies, GOOD][n - 1])
        asker(client, sleep=lambda seconds: None, **changes).ask(OVERPOTENTIAL, "text", page=4)
        self.assertEqual({event.name for event in self.traces.events}, {"unusable-answer"})
        return [(event.reason, event.metadata) for event in self.traces.events]

    def test_invalid_json_adds_an_event_with_the_reason(self):
        ((reason, metadata),) = self.unusable("nonsense")
        self.assertIn("not JSON", reason)
        self.assertEqual(metadata, {"page": 4, "attempt": 1, "finish_reason": "stop"})

    def test_an_answer_that_does_not_fit_the_schema_adds_an_event(self):
        ((reason, _),) = self.unusable({"reported": "perhaps", "values": []})
        self.assertIn("does not fit the schema", reason)

    def test_an_empty_answer_adds_an_event(self):
        ((reason, metadata),) = self.unusable("")
        self.assertIn("empty answer", reason)
        self.assertEqual(metadata["finish_reason"], "stop")

    def test_a_cut_off_answer_adds_an_event_with_the_budget_it_used(self):
        # Strata's 502 for a cut-off answer counts as one too.
        strata = StatusError("Error code: 502 - incomplete (finish_reason=length)", 502)
        busy = StatusError("busy", 503)
        first, second = self.unusable((None, "length"), busy, strata, max_tokens=100, retries=2)
        self.assertIn("all 100 tokens", first[0])
        self.assertEqual(first[1], {"page": 4, "attempt": 1, "finish_reason": "length"})
        self.assertIn("all 400 tokens", second[0])
        self.assertEqual(second[1], {"page": 4, "attempt": 3, "finish_reason": "length"})

    def test_the_last_unusable_answer_adds_an_event_too(self):
        client = FakeChatClient(lambda messages, n: "nonsense")
        with self.assertRaises(AskError):
            asker(client, retries=1).ask(OVERPOTENTIAL, "text")
        self.assertEqual([event.metadata["attempt"] for event in self.traces.events], [1, 2])


class FakeProvider:
    """A real OpenAI client on a transport that takes its replies from a list: a response, or a
    transport error to raise. The last one repeats. Counts the requests and the asker's sleeps."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.slept = []
        self.client = openai.OpenAI(
            base_url="http://provider.invalid/v1",
            api_key="key",
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(self._handle)),
        )

    def _handle(self, request):
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    def ask(self, **changes):
        changes = {"sleep": self.slept.append} | changes
        return asker(self.client, **changes).ask(OVERPOTENTIAL, "text")


def answered():
    message = {"role": "assistant", "content": json.dumps(GOOD)}
    return httpx2.Response(
        200, json={"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
    )


def refused(status, message="busy", **headers):
    headers = {name.replace("_", "-"): value for name, value in headers.items()}
    return httpx2.Response(status, json={"error": {"message": message}}, headers=headers)


class ProviderErrorTest(unittest.TestCase):
    def test_the_sampling_parameters_reach_the_request_body(self):
        provider = FakeProvider(answered())
        provider.ask(seed=0, presence_penalty=0.0, top_k=20)
        body = provider.requests[0]
        self.assertEqual((body["seed"], body["presence_penalty"], body["top_k"]), (0, 0.0, 20))

    def test_a_timeout_waiting_for_the_answer_is_not_retried(self):
        provider = FakeProvider(httpx2.ReadTimeout("slow"))
        with self.assertRaisesRegex(AskError, "90 s"):
            provider.ask(request_timeout=90)
        self.assertEqual((len(provider.requests), provider.slept), (1, []))

    def test_a_transient_error_is_retried(self):
        for name, error in {
            "429": refused(429),
            "500": refused(500),
            "503": refused(503),
            "refused connection": httpx2.ConnectError("refused"),
            "connect timeout": httpx2.ConnectTimeout("no route"),
        }.items():
            with self.subTest(name):
                provider = FakeProvider(error, answered())
                self.assertTrue(provider.ask().reported)
                self.assertEqual((len(provider.requests), len(provider.slept)), (2, 1))

    def test_the_third_transient_error_in_a_row_is_raised(self):
        for error, raised in (
            (refused(429), openai.RateLimitError),
            (refused(503), openai.InternalServerError),
            (httpx2.ConnectError("refused"), openai.APIConnectionError),
            (httpx2.ConnectTimeout("no route"), openai.APIConnectionError),
        ):
            with self.subTest(raised.__name__):
                provider = FakeProvider(error)
                with self.assertRaises(raised):
                    provider.ask()
                self.assertEqual(len(provider.requests), 3)
                self.assertEqual(provider.slept, [1, 2])

    def test_retry_after_sets_the_delay_up_to_a_cap(self):
        in_30_s = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
        for header, low, high in (
            ("7", 7, 7),
            ("86400", 60, 60),
            (in_30_s, 20, 30),
            ("0", 1, 1),
            ("nan", 1, 1),
            ("soon", 1, 1),
        ):
            with self.subTest(header):
                provider = FakeProvider(refused(429, retry_after=header), answered())
                provider.ask()
                self.assertEqual(len(provider.slept), 1)
                self.assertTrue(low <= provider.slept[0] <= high, provider.slept)

    def test_a_cut_off_answer_gets_the_bigger_budget_after_one_call(self):
        cut_off = refused(502, "structured output was incomplete (finish_reason=length)")
        provider = FakeProvider(cut_off, answered())
        self.assertTrue(provider.ask(max_tokens=100).reported)
        self.assertEqual([body["max_tokens"] for body in provider.requests], [100, 400])
        self.assertEqual(provider.slept, [])

    def test_other_refusals_are_not_retried(self):
        for status, raised in ((400, AskError), (401, openai.AuthenticationError)):
            with self.subTest(status):
                provider = FakeProvider(refused(status))
                with self.assertRaises(raised):
                    provider.ask()
                self.assertEqual((len(provider.requests), provider.slept), (1, []))

    def test_an_asker_with_overrides_retries_the_same_way(self):
        provider = FakeProvider(refused(503), answered())
        overridden = asker(provider.client, sleep=provider.slept.append).with_overrides(seed=1)
        self.assertTrue(overridden.ask(OVERPOTENTIAL, "text").reported)
        self.assertEqual(provider.slept, [1])


if __name__ == "__main__":
    unittest.main()
