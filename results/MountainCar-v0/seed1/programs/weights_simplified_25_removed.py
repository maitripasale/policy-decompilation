def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 20. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 2: 20 switching neuron(s)
    L2_N2 = max(0.0, -0.297*position + 2.85*velocity - 0.546)
    L2_N4 = max(0.0, 0.0624*position - 0.974*velocity - 0.285)
    L2_N6 = max(0.0, 0.17*position + 0.202*velocity - 0.28)
    L2_N7 = max(0.0, -0.226*position - 0.527*velocity - 0.469)
    L2_N10 = max(0.0, -0.118*position - 2.5*velocity - 0.22)
    L2_N12 = max(0.0, -0.199*position + 1.04*velocity - 0.472)
    L2_N13 = max(0.0, -0.148*position - 2.38*velocity - 0.279)
    L2_N14 = max(0.0, -0.0165*position - 1.33*velocity - 0.188)
    L2_N15 = max(0.0, -0.0357*position + 2.69*velocity - 0.307)
    L2_N16 = max(0.0, 0.0203*position - 1.38*velocity - 0.351)
    L2_N17 = max(0.0, -0.146*position + 2.18*velocity - 0.556)
    L2_N18 = max(0.0, 0.128*position - 0.903*velocity - 0.205)
    L2_N20 = max(0.0, 0.115*position + 0.567*velocity - 0.84)
    L2_N23 = max(0.0, -0.263*position + 1.34*velocity - 0.428)
    L2_N26 = max(0.0, -0.0848*position + 0.296*velocity - 0.19)
    L2_N27 = max(0.0, 0.00599*position - 4.19*velocity - 0.117)
    L2_N28 = max(0.0, 0.343*position + 1.14*velocity - 0.459)
    L2_N29 = max(0.0, -0.00102*position - 0.841*velocity - 0.0497)
    L2_N30 = max(0.0, 0.0113*position + 1.88*velocity - 0.246)
    L2_N31 = max(0.0, 0.0334*position + 0.314*velocity - 0.201)
    logit_0 = 0.0698*position + 0.205*velocity - 0.0595*L2_N2 + 0.123*L2_N4 - 0.0983*L2_N6 - 0.076*L2_N7 + 0.11*L2_N10 - 0.0657*L2_N12 + 0.165*L2_N13 - 0.128*L2_N14 - 0.00705*L2_N15 - 0.199*L2_N16 - 0.157*L2_N17 + 0.000267*L2_N18 + 0.0957*L2_N20 - 0.0923*L2_N23 - 0.0266*L2_N26 - 0.109*L2_N27 - 0.172*L2_N28 + 0.169*L2_N29 + 0.0745*L2_N30 + 0.0277*L2_N31 - 7.26
    logit_1 = 0.0659*position + 0.116*velocity + 0.00421*L2_N2 + 0.111*L2_N4 + 0.152*L2_N6 + 0.0817*L2_N7 - 0.0227*L2_N10 + 0.112*L2_N12 - 0.0716*L2_N13 - 0.0369*L2_N14 + 0.0151*L2_N15 + 0.0125*L2_N16 + 0.168*L2_N17 + 0.0858*L2_N18 + 0.0409*L2_N20 + 0.0187*L2_N23 + 0.119*L2_N26 + 0.0601*L2_N27 - 0.134*L2_N28 + 0.0105*L2_N29 + 0.104*L2_N30 + 0.0572*L2_N31 - 7.26
    logit_2 = 0.0641*position - 0.132*velocity + 0.0189*L2_N2 - 0.0218*L2_N4 - 0.0337*L2_N6 + 0.0724*L2_N7 - 0.0572*L2_N10 - 0.0673*L2_N12 - 0.0968*L2_N13 + 0.13*L2_N14 + 0.0658*L2_N15 + 0.0914*L2_N16 - 0.0971*L2_N17 + 0.129*L2_N18 - 0.0224*L2_N20 - 0.0774*L2_N23 + 0.0727*L2_N26 - 0.148*L2_N27 - 0.0641*L2_N28 - 0.123*L2_N29 + 0.119*L2_N30 + 0.0752*L2_N31 - 7.26
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
