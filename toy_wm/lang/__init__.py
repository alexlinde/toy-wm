"""System 2 — the language layer (R8 design §5, amendments #9, #11).

A small from-scratch vision-language model, ported from toy-cot: one
128 px frame + a closed-vocabulary prompt -> an optional <THINK> trace
and a few-word <FINAL> answer. Labels and traces are built from scene and
state arrays (facts.py); privileged state never enters the model's input.

Modules: facts (single-frame scene facts + the done rule), vocab (word
vocabulary + tokenizer), tasks (grounding / done / question / what-now
generators), data (episode-corpus dataset), model (ToyVLM retargeted to
128 px), train, evaluate, loop (System 2 drives the policy), system (the
system evaluation over a suite).
"""
