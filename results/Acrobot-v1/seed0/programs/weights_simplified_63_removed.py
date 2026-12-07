def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 1. Coefficients rounded to 3 significant digits.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    # hidden layer 2: 1 switching neuron(s)
    L2_N20 = max(0.0, -0.892*cos_a1 - 1.22*sin_a1 - 2.39*cos_a2 + 1.54*sin_a2 - 0.0284*vel_a1 - 0.174*vel_a2 + 2.14)
    logit_0 = -5.03*cos_a1 + 1.67*sin_a1 - 1.93*cos_a2 - 1.12*sin_a2 - 0.372*vel_a1 + 0.067*vel_a2 - 0.68*L2_N20 - 72.5
    logit_1 = -4.91*cos_a1 + 1.83*sin_a1 - 1.52*cos_a2 - 1.36*sin_a2 - 0.358*vel_a1 + 0.185*vel_a2 - 0.517*L2_N20 - 73.1
    logit_2 = -5.14*cos_a1 + 2.16*sin_a1 - 1.49*cos_a2 - 1.37*sin_a2 - 0.406*vel_a1 + 0.305*vel_a2 - 0.495*L2_N20 - 72.9
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
