import json
import unittest

from analysis import (
    AskError,
    PropertyAsker,
    answer_schema,
    build_messages,
    parse_answer,
)
from vocabulary import Property, Quantity

from tests.fakes import CHAT_PARAMETERS, FakeChatClient, config_prompt_set_map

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
        for key in ("temperature", "top_p", "reasoning_effort"):
            client = FakeChatClient(lambda messages, n: GOOD)
            asker(client, **{key: None}).ask(OVERPOTENTIAL, "text")
            self.assertNotIn(key, client.calls[0], key)

    def test_top_p_and_reasoning_effort_are_sent_as_top_level_fields(self):
        client = FakeChatClient(lambda messages, n: GOOD)
        asker(client, top_p=0.9, reasoning_effort="high").ask(OVERPOTENTIAL, "text")
        payload = client.calls[0]
        self.assertEqual((payload["top_p"], payload["reasoning_effort"]), (0.9, "high"))
        self.assertEqual(payload["temperature"], 0.0)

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
            error = RuntimeError(
                "Error code: 502 - structured output was incomplete (finish_reason=length); "
                "increase the output budget"
            )
            error.status_code = 502
            return error

        client = FakeChatClient(lambda messages, n: strata_cut_off() if n == 1 else GOOD)
        answer = asker(client, max_tokens=100).ask(OVERPOTENTIAL, "text")
        self.assertTrue(answer.reported)
        self.assertEqual([c["max_tokens"] for c in client.calls], [100, 400])

        client = FakeChatClient(lambda messages, n: strata_cut_off())
        with self.assertRaisesRegex(AskError, "without answering"):
            asker(client).ask(OVERPOTENTIAL, "text")

    def test_provider_400_fails_the_page_with_its_message(self):
        error = RuntimeError("Error code: 400 - Provider returned error")
        error.status_code = 400
        error.body = {
            "message": "Provider returned error",
            "metadata": {"raw": json.dumps({"message": "Assistant message must have content"})},
        }
        client = FakeChatClient(lambda messages, n: error)
        with self.assertRaisesRegex(AskError, "Assistant message must have content"):
            asker(client).ask(OVERPOTENTIAL, "text")

    def test_other_client_errors_still_propagate(self):
        error = RuntimeError("unauthorized")
        error.status_code = 401
        client = FakeChatClient(lambda messages, n: error)
        with self.assertRaises(RuntimeError) as caught:
            asker(client).ask(OVERPOTENTIAL, "text")
        self.assertNotIsInstance(caught.exception, AskError)


if __name__ == "__main__":
    unittest.main()
