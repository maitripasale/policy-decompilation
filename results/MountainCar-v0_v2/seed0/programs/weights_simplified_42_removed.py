def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 15. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 9 switching neuron(s)
    L1_N0 = max(0.0, 0.844*position + 20.4*velocity + 1.02)
    L1_N2 = max(0.0, 3.69*position + 45.7*velocity + 2.99)
    L1_N4 = max(0.0, 0.456*position - 41.6*velocity + 0.492)
    L1_N5 = max(0.0, 2.35*position + 5.25*velocity + 1.77)
    L1_N11 = max(0.0, 5.1*position - 12*velocity + 0.92)
    L1_N13 = max(0.0, 1.07*position - 22.4*velocity + 0.461)
    L1_N16 = max(0.0, 1.07*position - 41.2*velocity + 0.929)
    L1_N17 = max(0.0, -0.382*position + 48.8*velocity + 0.738)
    L1_N18 = max(0.0, 1.88*position - 12.2*velocity + 1.86)
    # hidden layer 2: 6 switching neuron(s)
    L2_N8 = max(0.0, 1.21*position - 46.4*velocity + 1.46*L1_N0 - 7.29*L1_N2 + 0.37*L1_N4 + 3.69*L1_N5 + 0.198*L1_N11 - 11.1*L1_N13 + 0.796*L1_N16 + 0.0107*L1_N17 + 1.92*L1_N18 + 0.383)
    L2_N13 = max(0.0, 27.7*position - 748*velocity + 1.27*L1_N0 - 0.31*L1_N2 + 0.0233*L1_N4 - 0.354*L1_N5 - 2.2*L1_N11 + 1.98*L1_N13 - 0.0393*L1_N16 - 5.22*L1_N17 + 0.498*L1_N18 + 6.83)
    L2_N17 = max(0.0, -8.81*position - 62.6*velocity - 4.85*L1_N0 - 40.2*L1_N2 + 3.2*L1_N4 - 2.35*L1_N5 - 1.44*L1_N11 - 3.94*L1_N13 + 3.25*L1_N16 + 1.73*L1_N17 + 1.81*L1_N18 - 11)
    L2_N22 = max(0.0, 14.4*position - 53.9*velocity + 0.0162*L1_N0 - 0.362*L1_N2 - 1.58*L1_N4 + 0.0359*L1_N5 + 0.612*L1_N11 - 4.07*L1_N13 - 3.4*L1_N16 + 6.83*L1_N17 - 0.847*L1_N18 + 7.43)
    L2_N23 = max(0.0, 7.61*position + 122*velocity + 0.75*L1_N0 - 0.36*L1_N2 + 0.679*L1_N4 + 0.248*L1_N5 - 0.501*L1_N11 + 3.93*L1_N13 - 0.328*L1_N16 - 1.74*L1_N17 + 1.1*L1_N18 + 8.79)
    L2_N30 = max(0.0, 25.1*position + 377*velocity - 0.505*L1_N0 + 1.17*L1_N2 - 4.21*L1_N4 - 2.21*L1_N5 - 2.66*L1_N11 + 3.67*L1_N13 - 8.02*L1_N16 - 3.57*L1_N17 - 2.72*L1_N18 + 25.5)
    logit_0 = -88.3*position - 287*velocity - 2.55*L1_N0 + 12.8*L1_N2 - 6.37*L1_N4 - 7.5*L1_N5 + 20*L1_N11 - 27.6*L1_N13 + 54.8*L1_N16 - 9.77*L1_N17 - 13.8*L1_N18 - 3.26*L2_N8 - 3.61*L2_N13 - 6.76*L2_N17 + 2.99*L2_N22 - 0.981*L2_N23 - 1.7*L2_N30 - 101
    logit_1 = -89*position - 293*velocity - 2.59*L1_N0 + 12.8*L1_N2 - 6.32*L1_N4 - 7.28*L1_N5 + 20.2*L1_N11 - 27.3*L1_N13 + 55.1*L1_N16 - 10.4*L1_N17 - 13.6*L1_N18 - 3.32*L2_N8 - 3.68*L2_N13 - 6.97*L2_N17 + 3.27*L2_N22 - 1.21*L2_N23 - 1.8*L2_N30 - 101
    logit_2 = -88.4*position - 326*velocity - 2.62*L1_N0 + 12.7*L1_N2 - 6.39*L1_N4 - 6.97*L1_N5 + 20.8*L1_N11 - 27.9*L1_N13 + 55.6*L1_N16 - 10.1*L1_N17 - 13.6*L1_N18 - 3.54*L2_N8 - 3.7*L2_N13 - 7.36*L2_N17 + 3.42*L2_N22 - 1.51*L2_N23 - 1.78*L2_N30 - 99.8
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
