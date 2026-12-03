def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 4. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 4 switching neuron(s)
    L1_N3 = max(0.0, -0.701*position - 48.6*velocity - 0.347)
    L1_N13 = max(0.0, 1.25*position - 28.8*velocity + 0.0763)
    L1_N16 = max(0.0, -0.214*position - 30.4*velocity - 0.414)
    L1_N20 = max(0.0, -1.98*position + 27.9*velocity - 0.654)
    logit_0 = 6.81*position - 197*velocity + 1.1*L1_N3 - 7.39*L1_N13 + 4.7*L1_N16 + 2*L1_N20 - 41.8
    logit_1 = 7.51*position - 195*velocity + 1.3*L1_N3 - 7.35*L1_N13 + 4.33*L1_N16 + 2.37*L1_N20 - 41.7
    logit_2 = 8.25*position - 187*velocity + 1.28*L1_N3 - 7.03*L1_N13 + 4.49*L1_N16 + 2.9*L1_N20 - 41.7
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
