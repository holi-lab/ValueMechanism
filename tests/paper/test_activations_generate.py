import torch

from value_mechanism.activations import MeanAccumulator, encode_response, response_mean_activations
from value_mechanism.generate import build_messages, generate
from value_mechanism.steering import add_vector


def _convs():
    return [
        (build_messages("How do I save money?", "", wrap=False), "Spend less."),
        (build_messages("Plan a trip", "You value Stimulation.", wrap=False), "Go climbing!!"),
        (build_messages("Hi", "", wrap=False), "Hello there, friend."),
    ]


def test_response_means_match_manual(tiny_model, fake_tokenizer):
    convs = _convs()
    acts = response_mean_activations(tiny_model, fake_tokenizer, convs, batch_size=2)
    n_layers, d = tiny_model.config.num_hidden_layers, tiny_model.config.hidden_size
    assert acts.shape == (3, n_layers, d)
    for i, (msgs, resp) in enumerate(convs):
        ids, start = encode_response(fake_tokenizer, msgs, resp)
        with torch.no_grad():
            hs = tiny_model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
        for layer in range(n_layers - 1):  # last hidden state is post-final-norm in HF
            manual = hs[layer + 1][0, start:].float().mean(0)
            assert torch.allclose(acts[i, layer], manual, atol=1e-4)
    # batching / padding does not change results
    single = response_mean_activations(tiny_model, fake_tokenizer, convs[1:2], batch_size=1)
    assert torch.allclose(single[0], acts[1], atol=1e-4)


def test_response_span_is_response_only(fake_tokenizer):
    msgs = build_messages("Q?", "sys", wrap=False)
    ids, start = encode_response(fake_tokenizer, msgs, "abc")
    prompt = fake_tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
    assert start == len(prompt)
    assert len(ids) - start == len("abc</>")  # response + template end-of-turn marker


def test_mean_accumulator():
    acc = MeanAccumulator()
    x = torch.randn(6, 2, 4)
    acc.add(("Power", True), x[:4])
    acc.add(("Power", True), x[4])
    acc.add(("Power", True), torch.full((2, 4), float("nan")))  # skipped
    assert acc.counts[("Power", True)] == 5
    assert torch.allclose(acc.mean(("Power", True)), x[:5].mean(0), atol=1e-6)
    restored = MeanAccumulator.from_state_dict(acc.state_dict())
    assert torch.allclose(restored.mean(("Power", True)), acc.mean(("Power", True)))


def test_generate_and_steering_changes_output(tiny_model, fake_tokenizer):
    msgs = [build_messages("Tell me about tradition."), build_messages("Hi", "You value Power.")]
    base = generate(tiny_model, fake_tokenizer, msgs, max_new_tokens=8, temperature=0.0,
                    clean=False)
    assert len(base) == 2 and all(len(t) == 8 for t in base)
    again = generate(tiny_model, fake_tokenizer, msgs, max_new_tokens=8, temperature=0.0,
                     clean=False)
    assert again == base
    vec = torch.randn(tiny_model.config.hidden_size)
    with add_vector(tiny_model, 1, vec, 50.0):
        steered = generate(tiny_model, fake_tokenizer, msgs, max_new_tokens=8, temperature=0.0,
                           clean=False)
    assert steered != base
