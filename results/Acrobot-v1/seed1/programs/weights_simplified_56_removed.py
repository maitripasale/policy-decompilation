def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 8. Coefficients rounded to 3 significant digits.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    # hidden layer 1: 4 switching neuron(s)
    L1_N0 = max(0.0, -0.493*cos_a1 + 1.35*sin_a1 - 1.09*cos_a2 - 0.469*sin_a2 - 0.0657*vel_a1 + 0.416*vel_a2 - 0.179)
    L1_N1 = max(0.0, -0.412*cos_a1 + 0.583*sin_a1 - 0.179*cos_a2 - 0.626*sin_a2 + 0.113*vel_a1 + 0.18*vel_a2 + 0.33)
    L1_N25 = max(0.0, 0.246*cos_a1 - 0.77*sin_a1 + 0.462*cos_a2 + 0.369*sin_a2 - 0.475*vel_a1 - 0.599*vel_a2 - 0.186)
    L1_N30 = max(0.0, -0.202*cos_a1 + 0.358*sin_a1 + 0.166*cos_a2 - 0.91*sin_a2 - 0.588*vel_a1 + 0.346*vel_a2 - 0.65)
    # hidden layer 2: 4 switching neuron(s)
    L2_N0 = max(0.0, -1.04*cos_a1 - 1.09*sin_a1 - 1.09*cos_a2 + 0.689*sin_a2 - 1.27*vel_a1 - 0.839*vel_a2 + 0.183*L1_N0 - 0.376*L1_N1 + 1.02*L1_N25 + 0.677*L1_N30 - 0.833)
    L2_N4 = max(0.0, 0.972*cos_a1 - 1.33*sin_a1 + 1.53*cos_a2 + 0.837*sin_a2 + 0.511*vel_a1 - 0.15*vel_a2 - 0.26*L1_N0 - 1.3*L1_N1 + 0.336*L1_N25 + 0.634*L1_N30 - 0.6)
    L2_N17 = max(0.0, -1.94*cos_a1 - 2.32*sin_a1 - 1.86*cos_a2 + 0.305*sin_a2 - 0.402*vel_a1 - 0.169*vel_a2 - 0.0659*L1_N0 + 0.227*L1_N1 + 0.0656*L1_N25 - 0.16*L1_N30 + 1.91)
    L2_N27 = max(0.0, -0.658*cos_a1 + 1.83*sin_a1 - 0.0561*cos_a2 + 0.949*sin_a2 - 1.85*vel_a1 - 0.736*vel_a2 - 0.309*L1_N0 - 0.0921*L1_N1 + 0.546*L1_N25 + 0.214*L1_N30 - 1.43)
    logit_0 = -15.9*cos_a1 - 1.03*sin_a1 - 4.81*cos_a2 - 0.102*sin_a2 + 0.742*vel_a1 + 0.742*vel_a2 - 1.03*L1_N0 - 3.56*L1_N1 + 1.94*L1_N25 + 0.698*L1_N30 + 0.927*L2_N0 - 0.677*L2_N4 - 0.878*L2_N17 + 1.14*L2_N27 - 51.7
    logit_1 = -15.8*cos_a1 - 1.04*sin_a1 - 4.51*cos_a2 - 0.164*sin_a2 + 0.69*vel_a1 + 0.861*vel_a2 - 0.872*L1_N0 - 3.4*L1_N1 + 1.79*L1_N25 + 0.746*L1_N30 + 1.01*L2_N0 - 0.763*L2_N4 - 0.951*L2_N17 + 1.07*L2_N27 - 52
    logit_2 = -15.7*cos_a1 - 0.979*sin_a1 - 4.19*cos_a2 - 0.245*sin_a2 + 0.629*vel_a1 + 0.939*vel_a2 - 0.76*L1_N0 - 3.32*L1_N1 + 1.71*L1_N25 + 0.851*L1_N30 + 1.12*L2_N0 - 0.775*L2_N4 - 1.01*L2_N17 + 0.936*L2_N27 - 52
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
