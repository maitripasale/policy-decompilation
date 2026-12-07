def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 16. Coefficients rounded to 3 significant digits.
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
    # hidden layer 2: 8 switching neuron(s)
    L2_N5 = max(0.0, 8.24*position + 24.2*velocity + 2.79*L1_N2 + 2.42*L1_N3 - 1.4*L1_N13 + 1.3*L1_N14 + 1.02*L1_N16 + 3.01*L1_N20 - 0.319*L1_N26 + 0.572*L1_N27 - 4.54)
    L2_N22 = max(0.0, -0.894*position + 22.9*velocity + 0.701*L1_N2 - 10.7*L1_N3 + 5.34*L1_N13 - 0.0586*L1_N14 + 0.507*L1_N16 - 2.52*L1_N20 - 0.258*L1_N26 - 0.24*L1_N27 - 0.431)
    L2_N26 = max(0.0, 1.28*position + 10.9*velocity + 0.0676*L1_N2 - 0.176*L1_N3 - 0.116*L1_N13 - 0.179*L1_N14 - 0.0695*L1_N16 + 0.0685*L1_N20 + 0.000233*L1_N26 - 0.0163*L1_N27 - 1.25)
    L2_N27 = max(0.0, 0.134*position - 4.91*velocity + 0.123*L1_N2 - 0.212*L1_N3 + 0.115*L1_N13 - 0.135*L1_N14 + 0.0903*L1_N16 - 0.0683*L1_N20 - 0.167*L1_N26 - 0.0485*L1_N27 - 0.415)
    L2_N28 = max(0.0, 1.03*position + 7.5*velocity + 0.017*L1_N2 + 0.102*L1_N3 + 0.102*L1_N13 - 0.299*L1_N14 - 0.0432*L1_N16 + 0.182*L1_N20 - 0.171*L1_N26 - 0.0445*L1_N27 - 1.05)
    L2_N29 = max(0.0, 0.888*position + 5.4*velocity - 0.215*L1_N2 + 0.0717*L1_N3 - 0.0422*L1_N13 - 0.259*L1_N14 - 0.113*L1_N16 + 0.0849*L1_N20 - 0.147*L1_N26 - 0.19*L1_N27 - 1.07)
    L2_N30 = max(0.0, -3.76*position - 14.6*velocity + 0.849*L1_N2 - 0.638*L1_N3 + 1.57*L1_N13 + 0.843*L1_N14 - 0.3*L1_N16 - 1.05*L1_N20 + 1.07*L1_N26 + 1.05*L1_N27 + 6.26)
    L2_N31 = max(0.0, 0.353*position + 4.43*velocity - 0.0639*L1_N2 + 0.115*L1_N3 - 0.0353*L1_N13 + 0.139*L1_N14 - 0.12*L1_N16 + 0.054*L1_N20 - 0.164*L1_N26 - 0.172*L1_N27 - 0.381)
    logit_0 = 15.6*position + 54.4*velocity - 2.03*L1_N2 + 0.919*L1_N3 - 6.94*L1_N13 - 3.86*L1_N14 + 4.62*L1_N16 + 1.7*L1_N20 - 3.83*L1_N26 - 4.73*L1_N27 + 4.78*L2_N5 - 0.449*L2_N22 + 0.0752*L2_N26 - 0.057*L2_N27 - 0.148*L2_N28 + 0.0534*L2_N29 - 0.287*L2_N30 - 0.172*L2_N31 - 25.8
    logit_1 = 14.4*position + 49.2*velocity - 1.88*L1_N2 + 0.916*L1_N3 - 6.4*L1_N13 - 3.55*L1_N14 + 4.14*L1_N16 + 1.73*L1_N20 - 3.5*L1_N26 - 4.35*L1_N27 + 4.81*L2_N5 - 0.458*L2_N22 + 0.0366*L2_N26 - 0.0516*L2_N27 - 0.0632*L2_N28 - 0.0275*L2_N29 - 0.608*L2_N30 - 0.174*L2_N31 - 23.9
    logit_2 = 15.2*position + 56.1*velocity - 1.96*L1_N2 + 0.918*L1_N3 - 6.14*L1_N13 - 3.53*L1_N14 + 4.32*L1_N16 + 2.3*L1_N20 - 3.66*L1_N26 - 4.37*L1_N27 + 4.85*L2_N5 - 0.625*L2_N22 + 0.0783*L2_N26 - 0.134*L2_N27 - 0.196*L2_N28 - 0.035*L2_N29 - 0.568*L2_N30 - 0.0798*L2_N31 - 24.1
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
