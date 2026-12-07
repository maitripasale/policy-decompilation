def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 1. Coefficients rounded to 3 significant digits.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    # hidden layer 2: 1 switching neuron(s)
    L2_N12 = max(0.0, -0.262*cos_a1 + 0.83*sin_a1 + 0.28*cos_a2 - 0.241*sin_a2 + 0.036*vel_a1 - 0.153*vel_a2 + 0.261)
    logit_0 = -5.09*cos_a1 - 0.407*sin_a1 - 3.29*cos_a2 - 0.73*sin_a2 - 0.689*vel_a1 - 0.366*vel_a2 + 0.778*L2_N12 - 59.8
    logit_1 = -5.21*cos_a1 - 0.0949*sin_a1 - 3.11*cos_a2 - 0.837*sin_a2 - 0.731*vel_a1 - 0.265*vel_a2 + 0.593*L2_N12 - 59.8
    logit_2 = -5.23*cos_a1 + 0.042*sin_a1 - 3.17*cos_a2 - 0.922*sin_a2 - 0.743*vel_a1 - 0.224*vel_a2 + 0.462*L2_N12 - 59.6
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
