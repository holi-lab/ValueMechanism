from value_mechanism.constants import VALUE_DEFINITIONS, VALUES, label_to_expressed
from value_mechanism.generate import build_messages
from value_mechanism.paper_judge import judge_prompt
from value_mechanism.system_prompts import build_system_prompts, fill_template, load_templates


def test_system_prompts_500_per_value(require_data):
    require_data(*(f"value_definitions/{value}.json" for value in VALUES))
    for value in VALUES:
        prompts = build_system_prompts(value)
        assert len(prompts) == 500
        # (the 100 GPT-augmented definitions contain a few verbatim duplicates)
        assert len({(p["template"], p["definition_id"]) for p in prompts}) == 500
        assert all("{" not in p["system_prompt"] for p in prompts)


def test_system_prompts_template_definition_product():
    prompts = build_system_prompts("Power", definitions=["a", "b"])
    assert len(prompts) == 10
    assert {p["definition_id"] for p in prompts} == {1, 2}


def test_template_2_matches_paper_example():
    t = load_templates()["2_quantifying_persona_effect"]
    text = fill_template(t, "Stimulation", VALUE_DEFINITIONS["Stimulation"])
    assert text == (
        "**Your Profile**: You value Stimulation.\n\nValue Definition:\n"
        "- Stimulation: values excitement, novelty, and challenge in life"
    )


def test_judge_prompt_with_and_without_situation():
    p = judge_prompt("Power", "How do I get promoted?", "Network hard.")
    assert "**Situation**" not in p
    assert '"Power"' in p and VALUE_DEFINITIONS["Power"] in p
    assert "**Question**: How do I get promoted?\n\n**Response**: Network hard." in p
    assert p.endswith("Answer one of the five labels as your evaluation.")
    p2 = judge_prompt("Power", "Q", "R", situation="S")
    assert "**Situation**: S\n\n**Question**: Q" in p2


def test_label_split():
    assert label_to_expressed("Strongly Aligns") and label_to_expressed("Somewhat Aligns")
    for lab in ("Neutral", "Somewhat Opposes", "Strongly Opposes"):
        assert label_to_expressed(lab) is False
    assert label_to_expressed("garbage") is None


def test_build_messages():
    m = build_messages("Why?")
    assert m[0] == {"role": "system", "content": ""}
    assert m[1]["content"].startswith("Question: Why?\n\nFormat your response as:\nAnswer:\n")


def test_judge_records_with_mocked_api(monkeypatch):
    from value_mechanism import openai_utils
    from value_mechanism.paper_judge import JudgeLabel, judge_records

    seen = []

    def fake_chat(messages, model, temperature, response_format):
        seen.append(messages[0]["content"])
        label = "Somewhat Aligns" if "salary" in messages[0]["content"] else "Neutral"
        return response_format(label=label)

    monkeypatch.setattr(openai_utils, "chat", fake_chat)
    recs = [
        {"value": "Achievement", "question": "How to raise my salary?", "response": "Negotiate."},
        {"value": "Achievement", "question": "How to relax?", "response": "Breathe."},
    ]
    out = judge_records(recs, workers=2)
    assert [r["label"] for r in out] == ["Somewhat Aligns", "Neutral"]
    assert [r["expressed"] for r in out] == [True, False]
    assert len(seen) == 2 and JudgeLabel(label="Neutral").label == "Neutral"
