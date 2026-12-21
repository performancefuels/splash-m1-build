"""DeepSeek-V4.1-Flash-1214's chat format: the template its GGUFs embed
(dev/tests/fixtures/chat_templates/deepseek41-1214.jinja) served as
test_deepseek_format.py's tests serve 1017's, each of them again over it. It
takes Splash's efforts itself, as DeepSeek's API maps OpenAI's (xhigh its
high), where 1017's refuses those DeepSeek's encoder does not know: the
server renders each by DeepSeek's own name under both (ChatFormat.efforts),
xhigh its most. And the requests of deepseek41-1214-encoding.json render as
the release's reference encoder renders them: tools without a system
message, a later system message, calls with their results, in their calls'
order, the reasoning tools keep, and text that spells the model's markup."""

import json
import unittest
from unittest import mock

from dev.tests import server_fixtures as fixtures
from dev.tests.server import test_deepseek_format as release_1017
from server.tokenization import unquoted

TEMPLATE = (release_1017.FIXTURES / "deepseek41-1214.jinja").read_text()
CASES = json.loads(
    (release_1017.FIXTURES / "deepseek41-1214-encoding.json").read_text()
)


class Template1214:
    """1017's tests over 1214's template, which their tokenizers embed."""

    def setUp(self):
        embedded = mock.patch.object(release_1017, "TEMPLATE", TEMPLATE)
        embedded.start()
        self.addCleanup(embedded.stop)
        super().setUp()


class DeepSeek1214TokenizerContractTests(
    Template1214, release_1017.DeepSeekTokenizerContractTests
):
    pass


class DeepSeek1214ServingTests(Template1214, release_1017.DeepSeekServingTests):
    pass


class DeepSeek1214PromptTests(Template1214, release_1017.DeepSeekPromptTests):
    def test_text_only_parts_do_not_insert_a_blank_line_into_the_prompt(self):
        parts = [
            {"type": "text", "text": "Read\n"},
            {"type": "text", "text": "this."},
        ]
        body = fixtures.chat_body(
            messages=[{"role": "user", "content": parts}], reasoning_effort="none"
        )
        self.assertEqual(
            self.frontend().apply_template(body, deadline=fixtures.FOREVER),
            "<｜begin▁of▁sentence｜><｜User｜>Read\nthis.<｜Assistant｜></think>",
        )

    def test_requests_render_as_the_reference_encoder_renders_them(self):
        frontend = self.frontend()
        for case in CASES:
            for prompt in case["prompts"]:
                effort = prompt["reasoning_effort"]
                with self.subTest(case=case["name"], effort=effort):
                    body = fixtures.chat_body(
                        messages=case["messages"],
                        tools=case.get("tools"),
                        reasoning_effort=effort,
                    )
                    self.assertEqual(
                        unquoted(
                            frontend.apply_template(body, deadline=fixtures.FOREVER)
                        ),
                        prompt["prompt"],
                    )


if __name__ == "__main__":
    unittest.main()
