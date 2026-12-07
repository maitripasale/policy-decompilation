def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 8. Coefficients rounded to 3 significant digits.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    # hidden layer 1: 4 switching neuron(s)
    L1_N11 = max(0.0, 0.165*cos_a1 - 0.554*sin_a1 + 0.499*cos_a2 + 1.02*sin_a2 - 0.158*vel_a1 - 0.261*vel_a2 + 0.249)
    L1_N13 = max(0.0, 0.154*cos_a1 - 1.05*sin_a1 - 0.294*cos_a2 + 0.973*sin_a2 + 0.0813*vel_a1 - 0.339*vel_a2 + 0.874)
    L1_N17 = max(0.0, -0.756*cos_a1 + 0.418*sin_a1 - 0.48*cos_a2 + 0.401*sin_a2 + 0.0136*vel_a1 - 0.0261*vel_a2 + 0.899)
    L1_N23 = max(0.0, -0.61*cos_a1 - 0.799*sin_a1 - 0.277*cos_a2 - 0.259*sin_a2 + 0.59*vel_a1 + 0.292*vel_a2 - 0.0678)
    # hidden layer 2: 4 switching neuron(s)
    L2_N11 = max(0.0, -1.11*cos_a1 - 0.989*sin_a1 + 0.386*cos_a2 - 0.522*sin_a2 + 0.297*vel_a1 + 0.258*vel_a2 - 0.0509*L1_N11 + 0.0328*L1_N13 - 1.31*L1_N17 - 0.405*L1_N23 + 0.955)
    L2_N13 = max(0.0, -0.104*cos_a1 - 0.877*sin_a1 - 1.34*cos_a2 + 0.273*sin_a2 - 0.285*vel_a1 - 0.338*vel_a2 + 0.0797*L1_N11 + 0.108*L1_N13 + 0.572*L1_N17 - 0.629*L1_N23 + 0.0703)
    L2_N20 = max(0.0, -0.359*cos_a1 - 1.23*sin_a1 - 2.06*cos_a2 + 0.81*sin_a2 - 0.0204*vel_a1 - 0.0303*vel_a2 + 0.219*L1_N11 + 0.194*L1_N13 + 0.793*L1_N17 - 0.36*L1_N23 + 1.21)
    L2_N24 = max(0.0, 0.308*cos_a1 - 0.673*sin_a1 + 0.743*cos_a2 - 0.0351*sin_a2 + 0.478*vel_a1 + 0.352*vel_a2 - 0.00647*L1_N11 + 0.203*L1_N13 + 0.0633*L1_N17 + 0.574*L1_N23 - 1.25)
    logit_0 = -7.01*cos_a1 - 0.0877*sin_a1 - 3.1*cos_a2 + 4.36*sin_a2 - 0.507*vel_a1 - 1.24*vel_a2 - 2.15*L1_N11 - 1.93*L1_N13 - 3.48*L1_N17 + 0.526*L1_N23 - 0.882*L2_N11 + 1.06*L2_N13 - 0.68*L2_N20 + 1.23*L2_N24 - 67.1
    logit_1 = -7.03*cos_a1 + 0.0881*sin_a1 - 2.85*cos_a2 + 4.19*sin_a2 - 0.469*vel_a1 - 1.14*vel_a2 - 2.06*L1_N11 - 2.03*L1_N13 - 3.66*L1_N17 + 0.53*L1_N23 - 1.05*L2_N11 + 1.1*L2_N13 - 0.517*L2_N20 + 1.22*L2_N24 - 67.5
    logit_2 = -7.03*cos_a1 + 0.169*sin_a1 - 2.78*cos_a2 + 4.14*sin_a2 - 0.49*vel_a1 - 1.04*vel_a2 - 1.96*L1_N11 - 2.21*L1_N13 - 3.38*L1_N17 + 0.435*L1_N23 - 1.03*L2_N11 + 0.994*L2_N13 - 0.495*L2_N20 + 1.43*L2_N24 - 67.5
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
