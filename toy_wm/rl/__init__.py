"""R6 outcome-reward RL machinery (design 2026-11-07_r6_design.md §2.3, §3,
§4, §8.2): chunk-level off-policy critic (EXPO-FT form at delay d=0) over a
FROZEN dp base, OTF selection among base draws (+ bounded edits), the
frozen-base draw cache, and ACCRUE's actor anchor for the carry mode.

Iron rules honoured here: every network input is pixels + proprio (+ base
action windows); priv_state is touched only by the truth tracker inside the
env worker (tests/test_rl_core.py lints this); all randomness flows from
seed_from_path paths; no default parameter values outside argparse."""
