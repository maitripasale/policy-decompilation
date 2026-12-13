def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 9. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 6 switching neuron(s)
    L1_N2 = max(0.0, 2.28*position - 16.1*velocity + 1.21)
    L1_N4 = max(0.0, 3.58*position - 10.8*velocity + 2.22)
    L1_N5 = max(0.0, 3.67*position + 37.3*velocity + 1.76)
    L1_N19 = max(0.0, 1.72*position - 11.1*velocity + 0.881)
    L1_N20 = max(0.0, 1.24*position - 4.28*velocity + 0.759)
    L1_N26 = max(0.0, -2.36*position + 30.3*velocity - 1.42)
    # hidden layer 2: 3 switching neuron(s)
    L2_N14 = max(0.0, 1.02*position + 126*velocity - 2.93*L1_N2 - 2.41*L1_N4 - 1.25*L1_N5 - 0.102*L1_N19 + 3.84*L1_N20 - 3.59*L1_N26 + 3.38)
    L2_N21 = max(0.0, 4.17*position + 144*velocity + 0.176*L1_N2 - 0.562*L1_N4 - 0.285*L1_N5 - 2.48*L1_N19 + 1.34*L1_N20 - 1.45*L1_N26 + 3.58)
    L2_N26 = max(0.0, 10.7*position + 925*velocity - 1.3*L1_N2 - 0.562*L1_N4 + 0.518*L1_N5 - 1.66*L1_N19 + 1.34*L1_N20 - 1.13*L1_N26 - 8.71)
    logit_0 = -29.1*position - 294*velocity + 44.8*L1_N2 + 39.4*L1_N4 + 10.5*L1_N5 - 32.5*L1_N19 - 44.4*L1_N20 + 15*L1_N26 + 4.09*L2_N14 - 3.27*L2_N21 - 4.67*L2_N26 - 76.4
    logit_1 = -29.4*position - 283*velocity + 45.2*L1_N2 + 39.4*L1_N4 + 10.9*L1_N5 - 32.7*L1_N19 - 45.1*L1_N20 + 15.6*L1_N26 + 4.7*L2_N14 - 3.54*L2_N21 - 4.16*L2_N26 - 77
    logit_2 = -30*position - 278*velocity + 45.7*L1_N2 + 40*L1_N4 + 11.3*L1_N5 - 33.3*L1_N19 - 45.7*L1_N20 + 15.9*L1_N26 + 4.9*L2_N14 - 3.71*L2_N21 - 4.07*L2_N26 - 77.6
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
