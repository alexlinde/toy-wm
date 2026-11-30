"""The world model: where objects and gripper will be if a plan is executed.
`model` encodes frames and predicts with `slots` (one token per entity);
`chooser` uses it to pick among the policy's plans; `dataset` and `train` fit
it; `windows`, `branch` and `evaluate` measure it."""
