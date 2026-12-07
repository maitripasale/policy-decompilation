def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    logit_0 = -4.42*cos_a1 + 2.5*sin_a1 - 0.308*cos_a2 - 2.16*sin_a2 - 0.353*vel_a1 + 0.185*vel_a2 - 74
    logit_1 = -4.45*cos_a1 + 2.46*sin_a1 - 0.287*cos_a2 - 2.16*sin_a2 - 0.343*vel_a1 + 0.275*vel_a2 - 74.2
    logit_2 = -4.7*cos_a1 + 2.77*sin_a1 - 0.309*cos_a2 - 2.13*sin_a2 - 0.392*vel_a1 + 0.391*vel_a2 - 74
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
