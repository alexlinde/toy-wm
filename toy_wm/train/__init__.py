"""The policy: two frames, the gripper's state and an instruction's ids in, a
16-step plan out. `model` is the whole network, `trunk` its vision, `heads/dp`
the diffusion head, `dataset` the training data, `policy` a trained model as a
controller."""
