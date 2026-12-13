def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 9. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 4 switching neuron(s)
    L1_N0 = max(0.0, 0.844*position + 20.4*velocity + 1.02)
    L1_N2 = max(0.0, 3.69*position + 45.7*velocity + 2.99)
    L1_N5 = max(0.0, 2.35*position + 5.25*velocity + 1.77)
    L1_N11 = max(0.0, 5.1*position - 12*velocity + 0.92)
    # hidden layer 2: 5 switching neuron(s)
    L2_N13 = max(0.0, 30.6*position - 1.01e+03*velocity + 1.27*L1_N0 - 0.31*L1_N2 - 0.354*L1_N5 - 2.2*L1_N11 + 3.88)
    L2_N17 = max(0.0, -1.15*position - 268*velocity - 4.85*L1_N0 - 40.2*L1_N2 - 2.35*L1_N5 - 1.44*L1_N11 - 1.81)
    L2_N22 = max(0.0, 5.88*position + 496*velocity + 0.0162*L1_N0 - 0.362*L1_N2 + 0.0359*L1_N5 + 0.612*L1_N11 + 6.97)
    L2_N23 = max(0.0, 10.3*position + 8.85*velocity + 0.75*L1_N0 - 0.36*L1_N2 + 0.248*L1_N5 - 0.501*L1_N11 + 9.57)
    L2_N30 = max(0.0, 10.9*position + 741*velocity - 0.505*L1_N0 + 1.17*L1_N2 - 2.21*L1_N5 - 2.66*L1_N11 + 8.26)
    logit_0 = -55.1*position - 2.59e+03*velocity - 2.55*L1_N0 + 12.8*L1_N2 - 7.5*L1_N5 + 20*L1_N11 - 3.61*L2_N13 - 6.76*L2_N17 + 2.99*L2_N22 - 0.981*L2_N23 - 1.7*L2_N30 - 85.8
    logit_1 = -54.8*position - 2.64e+03*velocity - 2.59*L1_N0 + 12.8*L1_N2 - 7.28*L1_N5 + 20.2*L1_N11 - 3.68*L2_N13 - 6.97*L2_N17 + 3.27*L2_N22 - 1.21*L2_N23 - 1.8*L2_N30 - 85.4
    logit_2 = -53.7*position - 2.68e+03*velocity - 2.62*L1_N0 + 12.7*L1_N2 - 6.97*L1_N5 + 20.8*L1_N11 - 3.7*L2_N13 - 7.36*L2_N17 + 3.42*L2_N22 - 1.51*L2_N23 - 1.78*L2_N30 - 84
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
