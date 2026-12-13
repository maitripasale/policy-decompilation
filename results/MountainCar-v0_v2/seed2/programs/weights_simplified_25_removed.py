def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 19. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 8 switching neuron(s)
    L1_N2 = max(0.0, 2.28*position - 16.1*velocity + 1.21)
    L1_N4 = max(0.0, 3.58*position - 10.8*velocity + 2.22)
    L1_N5 = max(0.0, 3.67*position + 37.3*velocity + 1.76)
    L1_N9 = max(0.0, 0.386*position - 41.5*velocity - 0.109)
    L1_N19 = max(0.0, 1.72*position - 11.1*velocity + 0.881)
    L1_N20 = max(0.0, 1.24*position - 4.28*velocity + 0.759)
    L1_N26 = max(0.0, -2.36*position + 30.3*velocity - 1.42)
    L1_N31 = max(0.0, -1.53*position + 15.2*velocity - 0.428)
    # hidden layer 2: 11 switching neuron(s)
    L2_N0 = max(0.0, 0.155*position - 92.5*velocity + 2.16*L1_N2 + 3.07*L1_N4 - 0.385*L1_N5 - 0.574*L1_N9 + 11.6*L1_N19 - 12*L1_N20 + 0.39*L1_N26 + 2.42*L1_N31 - 2.71)
    L2_N9 = max(0.0, 2.26*position - 82*velocity - 1.88*L1_N2 - 1.56*L1_N4 - 2.29*L1_N5 + 1.22*L1_N9 - 0.61*L1_N19 - 5.27*L1_N20 + 1.77*L1_N26 + 0.62*L1_N31 + 5.37)
    L2_N10 = max(0.0, 0.926*position - 43.7*velocity + 6.83*L1_N2 + 4.11*L1_N4 - 0.872*L1_N5 + 1.15*L1_N9 - 10.7*L1_N19 - 1.21*L1_N20 - 38.2*L1_N26 + 0.494*L1_N31 - 1.28)
    L2_N14 = max(0.0, 0.0372*position + 136*velocity - 2.93*L1_N2 - 2.41*L1_N4 - 1.25*L1_N5 - 0.266*L1_N9 - 0.102*L1_N19 + 3.84*L1_N20 - 3.59*L1_N26 - 0.641*L1_N31 + 3.11)
    L2_N21 = max(0.0, -0.424*position + 190*velocity + 0.176*L1_N2 - 0.562*L1_N4 - 0.285*L1_N5 - 13.3*L1_N9 - 2.48*L1_N19 + 1.34*L1_N20 - 1.45*L1_N26 - 3.01*L1_N31 + 2.29)
    L2_N26 = max(0.0, 4.6*position + 986*velocity - 1.3*L1_N2 - 0.562*L1_N4 + 0.518*L1_N5 - 5.86*L1_N9 - 1.66*L1_N19 + 1.34*L1_N20 - 1.13*L1_N26 - 4*L1_N31 - 10.4)
    L2_N27 = max(0.0, 0.0906*position + 5.1*velocity - 0.238*L1_N2 + 0.163*L1_N4 - 0.0134*L1_N5 - 0.114*L1_N9 - 0.0958*L1_N19 - 0.0458*L1_N20 - 0.14*L1_N26 - 0.0956*L1_N31 - 1.09)
    L2_N28 = max(0.0, -0.439*position + 65.2*velocity + 0.824*L1_N2 + 0.0118*L1_N4 + 0.166*L1_N5 - 3.07*L1_N9 + 0.458*L1_N19 + 1.23*L1_N20 - 0.541*L1_N26 - 9.55*L1_N31 - 5.6)
    L2_N29 = max(0.0, 1.28*position - 22.6*velocity - 1.25*L1_N2 + 0.0758*L1_N4 + 0.0477*L1_N5 - 1.39*L1_N9 + 0.435*L1_N19 + 1.03*L1_N20 - 0.101*L1_N26 + 0.409*L1_N31 + 5.59)
    L2_N30 = max(0.0, 0.319*position - 105*velocity + 4.01*L1_N2 + 4.59*L1_N4 + 0.406*L1_N5 + 1.06*L1_N9 - 3.82*L1_N19 - 5.56*L1_N20 + 1.88*L1_N26 + 1.87*L1_N31 - 2.24)
    L2_N31 = max(0.0, 0.422*position - 11.6*velocity + 0.0991*L1_N2 - 0.0478*L1_N4 + 0.0422*L1_N5 - 0.0536*L1_N9 - 0.0732*L1_N19 - 0.298*L1_N20 + 0.134*L1_N26 - 0.136*L1_N31 - 0.269)
    logit_0 = -8.88*position + 188*velocity + 7.61*L1_N2 - 0.36*L1_N4 + 2.53*L1_N5 + 9.16*L1_N9 - 2.83*L1_N19 - 9.81*L1_N20 + 3.54*L1_N26 - 2.23*L1_N31 - 4.14*L2_N0 - 2.07*L2_N9 - 4.82*L2_N10 + 4.09*L2_N14 - 3.27*L2_N21 - 4.67*L2_N26 + 0.11*L2_N27 - 5.62*L2_N28 - 1.01*L2_N29 + 7.99*L2_N30 - 0.0941*L2_N31 - 37
    logit_1 = -9.6*position + 207*velocity + 8.22*L1_N2 - 0.579*L1_N4 + 2.92*L1_N5 + 9.91*L1_N9 - 3.03*L1_N19 - 10.8*L1_N20 + 4.07*L1_N26 - 2.46*L1_N31 - 4.16*L2_N0 - 2.1*L2_N9 - 4.77*L2_N10 + 4.7*L2_N14 - 3.54*L2_N21 - 4.16*L2_N26 - 0.0874*L2_N27 - 5.54*L2_N28 - 0.747*L2_N29 + 8.02*L2_N30 + 0.0174*L2_N31 - 38.9
    logit_2 = -10.1*position + 221*velocity + 8.56*L1_N2 - 0.426*L1_N4 + 3.21*L1_N5 + 10.4*L1_N9 - 3.38*L1_N19 - 11.3*L1_N20 + 4.32*L1_N26 - 2.48*L1_N31 - 4.23*L2_N0 - 2.12*L2_N9 - 4.73*L2_N10 + 4.9*L2_N14 - 3.71*L2_N21 - 4.07*L2_N26 + 0.09*L2_N27 - 6.67*L2_N28 - 0.497*L2_N29 + 8.11*L2_N30 - 0.00767*L2_N31 - 40.5
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
