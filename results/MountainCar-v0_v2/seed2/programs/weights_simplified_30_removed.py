def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 14. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 7 switching neuron(s)
    L1_N2 = max(0.0, 2.28*position - 16.1*velocity + 1.21)
    L1_N4 = max(0.0, 3.58*position - 10.8*velocity + 2.22)
    L1_N5 = max(0.0, 3.67*position + 37.3*velocity + 1.76)
    L1_N9 = max(0.0, 0.386*position - 41.5*velocity - 0.109)
    L1_N19 = max(0.0, 1.72*position - 11.1*velocity + 0.881)
    L1_N20 = max(0.0, 1.24*position - 4.28*velocity + 0.759)
    L1_N26 = max(0.0, -2.36*position + 30.3*velocity - 1.42)
    # hidden layer 2: 7 switching neuron(s)
    L2_N0 = max(0.0, -3.55*position - 55.7*velocity + 2.16*L1_N2 + 3.07*L1_N4 - 0.385*L1_N5 - 0.574*L1_N9 + 11.6*L1_N19 - 12*L1_N20 + 0.39*L1_N26 - 3.74)
    L2_N9 = max(0.0, 1.31*position - 72.6*velocity - 1.88*L1_N2 - 1.56*L1_N4 - 2.29*L1_N5 + 1.22*L1_N9 - 0.61*L1_N19 - 5.27*L1_N20 + 1.77*L1_N26 + 5.11)
    L2_N10 = max(0.0, 0.171*position - 36.2*velocity + 6.83*L1_N2 + 4.11*L1_N4 - 0.872*L1_N5 + 1.15*L1_N9 - 10.7*L1_N19 - 1.21*L1_N20 - 38.2*L1_N26 - 1.5)
    L2_N14 = max(0.0, 1.02*position + 126*velocity - 2.93*L1_N2 - 2.41*L1_N4 - 1.25*L1_N5 - 0.266*L1_N9 - 0.102*L1_N19 + 3.84*L1_N20 - 3.59*L1_N26 + 3.38)
    L2_N21 = max(0.0, 4.17*position + 144*velocity + 0.176*L1_N2 - 0.562*L1_N4 - 0.285*L1_N5 - 13.3*L1_N9 - 2.48*L1_N19 + 1.34*L1_N20 - 1.45*L1_N26 + 3.58)
    L2_N26 = max(0.0, 10.7*position + 925*velocity - 1.3*L1_N2 - 0.562*L1_N4 + 0.518*L1_N5 - 5.86*L1_N9 - 1.66*L1_N19 + 1.34*L1_N20 - 1.13*L1_N26 - 8.71)
    L2_N31 = max(0.0, 0.631*position - 13.6*velocity + 0.0991*L1_N2 - 0.0478*L1_N4 + 0.0422*L1_N5 - 0.0536*L1_N9 - 0.0732*L1_N19 - 0.298*L1_N20 + 0.134*L1_N26 - 0.211)
    logit_0 = -26.4*position - 445*velocity + 40.9*L1_N2 + 36.2*L1_N4 + 5.73*L1_N5 + 19*L1_N9 - 33.8*L1_N19 - 55.3*L1_N20 + 18.7*L1_N26 - 4.14*L2_N0 - 2.07*L2_N9 - 4.82*L2_N10 + 4.09*L2_N14 - 3.27*L2_N21 - 4.67*L2_N26 - 0.0941*L2_N31 - 65.8
    logit_1 = -26.7*position - 435*velocity + 41.3*L1_N2 + 36.2*L1_N4 + 6.14*L1_N5 + 19.5*L1_N9 - 34*L1_N19 - 56.1*L1_N20 + 19.3*L1_N26 - 4.16*L2_N0 - 2.1*L2_N9 - 4.77*L2_N10 + 4.7*L2_N14 - 3.54*L2_N21 - 4.16*L2_N26 + 0.0174*L2_N31 - 66.3
    logit_2 = -27.2*position - 433*velocity + 41.7*L1_N2 + 36.7*L1_N4 + 6.47*L1_N5 + 19.7*L1_N9 - 34.5*L1_N19 - 56.9*L1_N20 + 19.6*L1_N26 - 4.23*L2_N0 - 2.12*L2_N9 - 4.73*L2_N10 + 4.9*L2_N14 - 3.71*L2_N21 - 4.07*L2_N26 - 0.00767*L2_N31 - 66.8
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
