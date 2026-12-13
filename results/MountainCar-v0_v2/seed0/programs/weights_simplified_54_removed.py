def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 3. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 1 switching neuron(s)
    L1_N5 = max(0.0, 2.35*position + 5.25*velocity + 1.77)
    # hidden layer 2: 2 switching neuron(s)
    L2_N17 = max(0.0, -5.24*position - 367*velocity - 2.35*L1_N5 - 6.76)
    L2_N22 = max(0.0, 5.89*position + 496*velocity + 0.0359*L1_N5 + 6.98)
    logit_0 = -182*position + 884*velocity - 6.46*L1_N5 - 6.76*L2_N17 + 2.99*L2_N22 - 117
    logit_1 = -187*position + 896*velocity - 6.28*L1_N5 - 6.97*L2_N17 + 3.27*L2_N22 - 120
    logit_2 = -189*position + 860*velocity - 6.04*L1_N5 - 7.36*L2_N17 + 3.42*L2_N22 - 121
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
