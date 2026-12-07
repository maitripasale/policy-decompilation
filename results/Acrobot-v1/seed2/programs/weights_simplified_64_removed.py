def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    logit_0 = -5.3*cos_a1 + 0.239*sin_a1 - 3.07*cos_a2 - 0.918*sin_a2 - 0.661*vel_a1 - 0.485*vel_a2 - 59.6
    logit_1 = -5.36*cos_a1 + 0.397*sin_a1 - 2.95*cos_a2 - 0.98*sin_a2 - 0.71*vel_a1 - 0.356*vel_a2 - 59.7
    logit_2 = -5.36*cos_a1 + 0.425*sin_a1 - 3.04*cos_a2 - 1.03*sin_a2 - 0.726*vel_a1 - 0.295*vel_a2 - 59.5
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
