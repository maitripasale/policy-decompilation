def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 10. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 8 switching neuron(s)
    L1_N2 = max(0.0, -5.2*position - 7.84*velocity - 1.43)
    L1_N3 = max(0.0, -0.701*position - 48.6*velocity - 0.347)
    L1_N13 = max(0.0, 1.25*position - 28.8*velocity + 0.0763)
    L1_N14 = max(0.0, 1.08*position + 44.8*velocity + 0.789)
    L1_N16 = max(0.0, -0.214*position - 30.4*velocity - 0.414)
    L1_N20 = max(0.0, -1.98*position + 27.9*velocity - 0.654)
    L1_N26 = max(0.0, 1.76*position + 11.1*velocity + 1.44)
    L1_N27 = max(0.0, 2*position + 8.74*velocity + 1.65)
    # hidden layer 2: 2 switching neuron(s)
    L2_N5 = max(0.0, 8.24*position + 24.2*velocity + 2.79*L1_N2 + 2.42*L1_N3 - 1.4*L1_N13 + 1.3*L1_N14 + 1.02*L1_N16 + 3.01*L1_N20 - 0.319*L1_N26 + 0.572*L1_N27 - 4.54)
    L2_N22 = max(0.0, -0.894*position + 22.9*velocity + 0.701*L1_N2 - 10.7*L1_N3 + 5.34*L1_N13 - 0.0586*L1_N14 + 0.507*L1_N16 - 2.52*L1_N20 - 0.258*L1_N26 - 0.24*L1_N27 - 0.431)
    logit_0 = 16.7*position + 58.6*velocity - 2.28*L1_N2 + 1.1*L1_N3 - 7.39*L1_N13 - 4.1*L1_N14 + 4.7*L1_N16 + 2*L1_N20 - 4.13*L1_N26 - 5.03*L1_N27 + 4.78*L2_N5 - 0.449*L2_N22 - 27.6
    logit_1 = 16.7*position + 58*velocity - 2.4*L1_N2 + 1.3*L1_N3 - 7.35*L1_N13 - 4.06*L1_N14 + 4.33*L1_N16 + 2.37*L1_N20 - 4.15*L1_N26 - 4.99*L1_N27 + 4.81*L2_N5 - 0.458*L2_N22 - 27.7
    logit_2 = 17.3*position + 64.4*velocity - 2.44*L1_N2 + 1.28*L1_N3 - 7.03*L1_N13 - 4.01*L1_N14 + 4.49*L1_N16 + 2.9*L1_N20 - 4.27*L1_N26 - 4.97*L1_N27 + 4.85*L2_N5 - 0.625*L2_N22 - 27.7
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
