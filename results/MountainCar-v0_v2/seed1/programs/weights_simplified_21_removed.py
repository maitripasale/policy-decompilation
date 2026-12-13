def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 2. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 1 switching neuron(s)
    L1_N27 = max(0.0, -0.292*position + 22.8*velocity - 0.0168)
    # hidden layer 2: 1 switching neuron(s)
    L2_N30 = max(0.0, -0.12*position + 3.74*velocity + 0.116*L1_N27 - 0.532)
    logit_0 = 0.613*position - 41.7*velocity + 2.17*L1_N27 + 0.0745*L2_N30 - 49.1
    logit_1 = 0.595*position - 41.7*velocity + 2.21*L1_N27 + 0.104*L2_N30 - 49.1
    logit_2 = 0.621*position - 41.3*velocity + 2.22*L1_N27 + 0.117*L2_N30 - 49.1
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
