def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 1. Coefficients rounded to 3 significant digits.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    # hidden layer 1: 1 switching neuron(s)
    L1_N0 = max(0.0, -0.493*cos_a1 + 1.35*sin_a1 - 1.09*cos_a2 - 0.469*sin_a2 - 0.0657*vel_a1 + 0.416*vel_a2 - 0.179)
    logit_0 = -14.1*cos_a1 - 4.35*sin_a1 - 3.16*cos_a2 + 2.2*sin_a2 - 0.993*vel_a1 - 0.82*vel_a2 - 1.03*L1_N0 - 53.7
    logit_1 = -14.1*cos_a1 - 4.14*sin_a1 - 2.94*cos_a2 + 1.95*sin_a2 - 0.985*vel_a1 - 0.568*vel_a2 - 0.872*L1_N0 - 54
    logit_2 = -14.1*cos_a1 - 3.93*sin_a1 - 2.67*cos_a2 + 1.69*sin_a2 - 1.06*vel_a1 - 0.39*vel_a2 - 0.76*L1_N0 - 54
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
