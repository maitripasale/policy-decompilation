def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 4. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 1 switching neuron(s)
    L1_N4 = max(0.0, 3.58*position - 10.8*velocity + 2.22)
    # hidden layer 2: 3 switching neuron(s)
    L2_N14 = max(0.0, 1.02*position + 126*velocity - 2.41*L1_N4 + 3.38)
    L2_N21 = max(0.0, 4.17*position + 144*velocity - 0.562*L1_N4 + 3.58)
    L2_N26 = max(0.0, 10.7*position + 925*velocity - 0.562*L1_N4 - 8.71)
    logit_0 = -29.1*position - 294*velocity + 39.4*L1_N4 + 4.09*L2_N14 - 3.27*L2_N21 - 4.67*L2_N26 - 76.4
    logit_1 = -29.4*position - 283*velocity + 39.4*L1_N4 + 4.7*L2_N14 - 3.54*L2_N21 - 4.16*L2_N26 - 77
    logit_2 = -30*position - 278*velocity + 40*L1_N4 + 4.9*L2_N14 - 3.71*L2_N21 - 4.07*L2_N26 - 77.6
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
