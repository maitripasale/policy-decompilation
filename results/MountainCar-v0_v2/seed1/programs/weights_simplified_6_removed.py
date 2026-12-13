def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 17. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 4 switching neuron(s)
    L1_N27 = max(0.0, -0.292*position + 22.8*velocity - 0.0168)
    L1_N28 = max(0.0, -0.101*position + 9.07*velocity + 0.551)
    L1_N29 = max(0.0, 0.29*position + 16.4*velocity + 0.596)
    L1_N30 = max(0.0, -0.384*position + 5.51*velocity - 0.701)
    # hidden layer 2: 13 switching neuron(s)
    L2_N2 = max(0.0, -0.182*position + 0.908*velocity - 0.138*L1_N27 - 0.0752*L1_N28 - 0.166*L1_N29 + 0.0633*L1_N30 - 0.684)
    L2_N4 = max(0.0, -0.016*position + 0.0406*velocity - 0.06*L1_N27 - 0.0333*L1_N28 + 0.0376*L1_N29 + 0.0212*L1_N30 - 0.425)
    L2_N6 = max(0.0, 0.164*position + 1.82*velocity - 0.173*L1_N27 - 0.0618*L1_N28 + 0.108*L1_N29 + 0.102*L1_N30 - 0.353)
    L2_N7 = max(0.0, -0.147*position - 2.75*velocity - 0.0884*L1_N27 - 0.194*L1_N28 - 0.134*L1_N29 + 0.108*L1_N30 - 0.612)
    L2_N10 = max(0.0, -0.161*position - 3.77*velocity + 0.289*L1_N27 - 0.114*L1_N28 - 0.105*L1_N29 - 0.0956*L1_N30 - 1.09)
    L2_N12 = max(0.0, -0.0991*position - 1.08*velocity - 0.157*L1_N27 + 0.109*L1_N28 - 0.0405*L1_N29 - 0.112*L1_N30 - 0.59)
    L2_N13 = max(0.0, 0.143*position - 0.343*velocity + 0.152*L1_N27 + 0.0986*L1_N28 - 0.139*L1_N29 - 0.0883*L1_N30 - 0.477)
    L2_N16 = max(0.0, 0.086*position - 0.914*velocity - 0.0358*L1_N27 - 0.0669*L1_N28 - 0.128*L1_N29 - 0.167*L1_N30 - 0.583)
    L2_N17 = max(0.0, -0.032*position + 1.04*velocity - 0.12*L1_N27 - 0.164*L1_N28 - 0.133*L1_N29 + 0.0766*L1_N30 - 0.781)
    L2_N18 = max(0.0, 0.062*position - 0.694*velocity + 0.124*L1_N27 - 0.113*L1_N28 - 0.103*L1_N29 - 0.0627*L1_N30 - 0.348)
    L2_N23 = max(0.0, -0.0715*position + 0.302*velocity - 0.155*L1_N27 + 0.112*L1_N28 - 0.0253*L1_N29 - 0.0982*L1_N30 - 0.553)
    L2_N25 = max(0.0, 1.49*position - 6*velocity - 14.5*L1_N27 - 0.848*L1_N28 - 0.11*L1_N29 + 0.0305*L1_N30 - 0.971)
    L2_N30 = max(0.0, -0.106*position + 2.28*velocity + 0.116*L1_N27 + 0.152*L1_N28 + 0.00501*L1_N29 - 0.143*L1_N30 - 0.619)
    logit_0 = 1.07*position + 17.8*velocity + 2.17*L1_N27 - 2.29*L1_N28 - 2.36*L1_N29 + 0.0728*L1_N30 - 0.0595*L2_N2 + 0.164*L2_N4 - 0.0983*L2_N6 - 0.076*L2_N7 + 0.177*L2_N10 - 0.0657*L2_N12 + 0.165*L2_N13 - 0.199*L2_N16 - 0.157*L2_N17 + 0.000267*L2_N18 - 0.0923*L2_N23 - 0.868*L2_N25 + 0.0745*L2_N30 - 46.4
    logit_1 = 1.05*position + 18.3*velocity + 2.21*L1_N27 - 2.33*L1_N28 - 2.37*L1_N29 + 0.101*L1_N30 + 0.00421*L2_N2 + 0.0696*L2_N4 + 0.152*L2_N6 + 0.0817*L2_N7 + 0.056*L2_N10 + 0.112*L2_N12 - 0.0716*L2_N13 + 0.0125*L2_N16 + 0.168*L2_N17 + 0.0858*L2_N18 + 0.0187*L2_N23 - 0.806*L2_N25 + 0.104*L2_N30 - 46.4
    logit_2 = 1.08*position + 18.7*velocity + 2.22*L1_N27 - 2.32*L1_N28 - 2.37*L1_N29 + 0.0957*L1_N30 + 0.0189*L2_N2 - 0.063*L2_N4 - 0.0337*L2_N6 + 0.0724*L2_N7 - 0.0683*L2_N10 - 0.0673*L2_N12 - 0.0968*L2_N13 + 0.0914*L2_N16 - 0.0971*L2_N17 + 0.129*L2_N18 - 0.0774*L2_N23 - 0.682*L2_N25 + 0.117*L2_N30 - 46.4
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
