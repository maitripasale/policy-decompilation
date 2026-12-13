def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 21. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 11 switching neuron(s)
    L1_N0 = max(0.0, 0.844*position + 20.4*velocity + 1.02)
    L1_N2 = max(0.0, 3.69*position + 45.7*velocity + 2.99)
    L1_N3 = max(0.0, -2.74*position - 16.6*velocity - 1.57)
    L1_N4 = max(0.0, 0.456*position - 41.6*velocity + 0.492)
    L1_N5 = max(0.0, 2.35*position + 5.25*velocity + 1.77)
    L1_N11 = max(0.0, 5.1*position - 12*velocity + 0.92)
    L1_N13 = max(0.0, 1.07*position - 22.4*velocity + 0.461)
    L1_N16 = max(0.0, 1.07*position - 41.2*velocity + 0.929)
    L1_N17 = max(0.0, -0.382*position + 48.8*velocity + 0.738)
    L1_N18 = max(0.0, 1.88*position - 12.2*velocity + 1.86)
    L1_N21 = max(0.0, 1.3*position - 42.5*velocity + 0.192)
    # hidden layer 2: 10 switching neuron(s)
    L2_N8 = max(0.0, 0.503*position - 50.7*velocity + 1.46*L1_N0 - 7.29*L1_N2 - 0.259*L1_N3 + 0.37*L1_N4 + 3.69*L1_N5 + 0.198*L1_N11 - 11.1*L1_N13 + 0.796*L1_N16 + 0.0107*L1_N17 + 1.92*L1_N18 - 10.9*L1_N21 - 0.0231)
    L2_N13 = max(0.0, 32.4*position - 720*velocity + 1.27*L1_N0 - 0.31*L1_N2 + 1.72*L1_N3 + 0.0233*L1_N4 - 0.354*L1_N5 - 2.2*L1_N11 + 1.98*L1_N13 - 0.0393*L1_N16 - 5.22*L1_N17 + 0.498*L1_N18 + 0.667*L1_N21 + 9.53)
    L2_N17 = max(0.0, -2.23*position - 22.7*velocity - 4.85*L1_N0 - 40.2*L1_N2 + 2.41*L1_N3 + 3.2*L1_N4 - 2.35*L1_N5 - 1.44*L1_N11 - 3.94*L1_N13 + 3.25*L1_N16 + 1.73*L1_N17 + 1.81*L1_N18 - 3.71*L1_N21 - 7.27)
    L2_N22 = max(0.0, 0.943*position - 136*velocity + 0.0162*L1_N0 - 0.362*L1_N2 - 4.92*L1_N3 - 1.58*L1_N4 + 0.0359*L1_N5 + 0.612*L1_N11 - 4.07*L1_N13 - 3.4*L1_N16 + 6.83*L1_N17 - 0.847*L1_N18 - 5.24*L1_N21 - 0.288)
    L2_N23 = max(0.0, -3.36*position + 55.1*velocity + 0.75*L1_N0 - 0.36*L1_N2 - 4.01*L1_N3 + 0.679*L1_N4 + 0.248*L1_N5 - 0.501*L1_N11 + 3.93*L1_N13 - 0.328*L1_N16 - 1.74*L1_N17 + 1.1*L1_N18 + 1.06*L1_N21 + 2.5)
    L2_N27 = max(0.0, 1.09*position - 37.6*velocity - 0.289*L1_N0 - 0.00359*L1_N2 - 0.212*L1_N3 - 0.338*L1_N4 - 0.139*L1_N5 - 0.123*L1_N11 + 0.115*L1_N13 - 0.0367*L1_N16 - 0.00517*L1_N17 - 0.339*L1_N18 - 0.173*L1_N21 - 1.32)
    L2_N28 = max(0.0, 1.22*position - 43.7*velocity - 0.0939*L1_N0 - 0.00714*L1_N2 + 0.00966*L1_N3 - 0.0938*L1_N4 - 0.184*L1_N5 - 0.274*L1_N11 + 0.102*L1_N13 - 0.0432*L1_N16 - 0.175*L1_N17 - 0.0971*L1_N18 - 0.122*L1_N21 - 0.984)
    L2_N29 = max(0.0, 0.547*position - 17*velocity - 0.129*L1_N0 - 0.22*L1_N2 + 0.0717*L1_N3 - 0.177*L1_N4 + 0.00694*L1_N5 - 0.087*L1_N11 - 0.0422*L1_N13 - 0.113*L1_N16 + 0.0468*L1_N17 - 0.162*L1_N18 + 0.0264*L1_N21 - 0.893)
    L2_N30 = max(0.0, 6.25*position + 262*velocity - 0.505*L1_N0 + 1.17*L1_N2 - 6.89*L1_N3 - 4.21*L1_N4 - 2.21*L1_N5 - 2.66*L1_N11 + 3.67*L1_N13 - 8.02*L1_N16 - 3.57*L1_N17 - 2.72*L1_N18 - 3.34*L1_N21 + 14.7)
    L2_N31 = max(0.0, 0.669*position - 27.1*velocity - 0.0109*L1_N0 - 0.0639*L1_N2 + 0.115*L1_N3 - 0.0709*L1_N4 + 0.11*L1_N5 - 0.0178*L1_N11 - 0.0353*L1_N13 - 0.12*L1_N16 + 0.0821*L1_N17 - 0.139*L1_N18 + 0.0026*L1_N21 - 0.612)
    logit_0 = 20.9*position + 375*velocity - 2.55*L1_N0 + 12.8*L1_N2 + 39.9*L1_N3 - 6.37*L1_N4 - 7.5*L1_N5 + 20*L1_N11 - 27.6*L1_N13 + 54.8*L1_N16 - 9.77*L1_N17 - 13.8*L1_N18 + 4.42*L1_N21 - 3.26*L2_N8 - 3.61*L2_N13 - 6.76*L2_N17 + 2.99*L2_N22 - 0.981*L2_N23 - 0.057*L2_N27 - 0.0317*L2_N28 - 0.026*L2_N29 - 1.7*L2_N30 - 0.172*L2_N31 - 38.2
    logit_1 = 19.7*position + 367*velocity - 2.59*L1_N0 + 12.8*L1_N2 + 39.7*L1_N3 - 6.32*L1_N4 - 7.28*L1_N5 + 20.2*L1_N11 - 27.3*L1_N13 + 55.1*L1_N16 - 10.4*L1_N17 - 13.6*L1_N18 + 4.2*L1_N21 - 3.32*L2_N8 - 3.68*L2_N13 - 6.97*L2_N17 + 3.27*L2_N22 - 1.21*L2_N23 - 0.0516*L2_N27 + 0.0721*L2_N28 - 0.0391*L2_N29 - 1.8*L2_N30 - 0.174*L2_N31 - 38.4
    logit_2 = 19.5*position + 328*velocity - 2.62*L1_N0 + 12.7*L1_N2 + 39.4*L1_N3 - 6.39*L1_N4 - 6.97*L1_N5 + 20.8*L1_N11 - 27.9*L1_N13 + 55.6*L1_N16 - 10.1*L1_N17 - 13.6*L1_N18 + 4.12*L1_N21 - 3.54*L2_N8 - 3.7*L2_N13 - 7.36*L2_N17 + 3.42*L2_N22 - 1.51*L2_N23 - 0.0498*L2_N27 + 0.0236*L2_N28 - 0.0424*L2_N29 - 1.78*L2_N30 - 0.0798*L2_N31 - 38
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
