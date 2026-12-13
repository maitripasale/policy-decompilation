def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 8. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 1 switching neuron(s)
    L1_N27 = max(0.0, -0.292*position + 22.8*velocity - 0.0168)
    # hidden layer 2: 7 switching neuron(s)
    L2_N13 = max(0.0, 0.0923*position - 1.73*velocity + 0.152*L1_N27 - 0.505)
    L2_N16 = max(0.0, 0.0556*position - 3.62*velocity - 0.0358*L1_N27 - 0.697)
    L2_N17 = max(0.0, -0.054*position - 2.63*velocity - 0.12*L1_N27 - 0.951)
    L2_N18 = max(0.0, 0.0435*position - 3.41*velocity + 0.124*L1_N27 - 0.472)
    L2_N23 = max(0.0, -0.0901*position + 0.9*velocity - 0.155*L1_N27 - 0.506)
    L2_N25 = max(0.0, 1.55*position - 15.5*velocity - 14.5*L1_N27 - 1.5)
    L2_N30 = max(0.0, -0.12*position + 3.74*velocity + 0.116*L1_N27 - 0.532)
    logit_0 = 0.613*position - 41.7*velocity + 2.17*L1_N27 + 0.165*L2_N13 - 0.199*L2_N16 - 0.157*L2_N17 + 0.000267*L2_N18 - 0.0923*L2_N23 - 0.868*L2_N25 + 0.0745*L2_N30 - 49.1
    logit_1 = 0.595*position - 41.7*velocity + 2.21*L1_N27 - 0.0716*L2_N13 + 0.0125*L2_N16 + 0.168*L2_N17 + 0.0858*L2_N18 + 0.0187*L2_N23 - 0.806*L2_N25 + 0.104*L2_N30 - 49.1
    logit_2 = 0.621*position - 41.3*velocity + 2.22*L1_N27 - 0.0968*L2_N13 + 0.0914*L2_N16 - 0.0971*L2_N17 + 0.129*L2_N18 - 0.0774*L2_N23 - 0.682*L2_N25 + 0.117*L2_N30 - 49.1
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
