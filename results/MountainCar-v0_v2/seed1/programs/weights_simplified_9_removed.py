def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 14. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 1 switching neuron(s)
    L1_N27 = max(0.0, -0.292*position + 22.8*velocity - 0.0168)
    # hidden layer 2: 13 switching neuron(s)
    L2_N2 = max(0.0, -0.223*position - 2.49*velocity - 0.138*L1_N27 - 0.825)
    L2_N4 = max(0.0, -0.00177*position + 0.354*velocity - 0.06*L1_N27 - 0.421)
    L2_N6 = max(0.0, 0.202*position + 3.03*velocity - 0.173*L1_N27 - 0.323)
    L2_N7 = max(0.0, -0.166*position - 6.71*velocity - 0.0884*L1_N27 - 0.798)
    L2_N10 = max(0.0, -0.18*position - 6.52*velocity + 0.289*L1_N27 - 1.22)
    L2_N12 = max(0.0, -0.122*position - 0.755*velocity - 0.157*L1_N27 - 0.554)
    L2_N13 = max(0.0, 0.0923*position - 1.73*velocity + 0.152*L1_N27 - 0.505)
    L2_N16 = max(0.0, 0.0556*position - 3.62*velocity - 0.0358*L1_N27 - 0.697)
    L2_N17 = max(0.0, -0.054*position - 2.63*velocity - 0.12*L1_N27 - 0.951)
    L2_N18 = max(0.0, 0.0435*position - 3.41*velocity + 0.124*L1_N27 - 0.472)
    L2_N23 = max(0.0, -0.0901*position + 0.9*velocity - 0.155*L1_N27 - 0.506)
    L2_N25 = max(0.0, 1.55*position - 15.5*velocity - 14.5*L1_N27 - 1.5)
    L2_N30 = max(0.0, -0.12*position + 3.74*velocity + 0.116*L1_N27 - 0.532)
    logit_0 = 0.613*position - 41.7*velocity + 2.17*L1_N27 - 0.0595*L2_N2 + 0.164*L2_N4 - 0.0983*L2_N6 - 0.076*L2_N7 + 0.177*L2_N10 - 0.0657*L2_N12 + 0.165*L2_N13 - 0.199*L2_N16 - 0.157*L2_N17 + 0.000267*L2_N18 - 0.0923*L2_N23 - 0.868*L2_N25 + 0.0745*L2_N30 - 49.1
    logit_1 = 0.595*position - 41.7*velocity + 2.21*L1_N27 + 0.00421*L2_N2 + 0.0696*L2_N4 + 0.152*L2_N6 + 0.0817*L2_N7 + 0.056*L2_N10 + 0.112*L2_N12 - 0.0716*L2_N13 + 0.0125*L2_N16 + 0.168*L2_N17 + 0.0858*L2_N18 + 0.0187*L2_N23 - 0.806*L2_N25 + 0.104*L2_N30 - 49.1
    logit_2 = 0.621*position - 41.3*velocity + 2.22*L1_N27 + 0.0189*L2_N2 - 0.063*L2_N4 - 0.0337*L2_N6 + 0.0724*L2_N7 - 0.0683*L2_N10 - 0.0673*L2_N12 - 0.0968*L2_N13 + 0.0914*L2_N16 - 0.0971*L2_N17 + 0.129*L2_N18 - 0.0774*L2_N23 - 0.682*L2_N25 + 0.117*L2_N30 - 49.1
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
