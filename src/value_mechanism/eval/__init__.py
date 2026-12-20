"""Evaluation benchmarks used in the steering experiments (§4-7).

Steering evaluations (§4-5): `pvq` (questionnaire + free-form PVQ, multilingual),
`dilemmas` (situational dilemmas, pairwise GPT-4o-mini judge), `value_portrait`, and `mmlu`
(capability guard for the layer/coefficient grid search). Import submodules explicitly, e.g.
`from value_mechanism.eval import pvq`; heavy dependencies are imported inside functions.
"""
