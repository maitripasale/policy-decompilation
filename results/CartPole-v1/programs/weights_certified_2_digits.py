def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 24. Coefficients rounded to 2 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 16 switching neuron(s)
    L1_N0 = max(0.0, 0.22*cart_x + 0.25*cart_v + 0.14*pole_theta + 0.68*pole_omega + 0.23)
    L1_N1 = max(0.0, -0.21*cart_x - 0.026*cart_v - 0.027*pole_theta + 0.49*pole_omega + 0.098)
    L1_N2 = max(0.0, 0.37*cart_x - 0.38*cart_v + 0.62*pole_theta + 0.21*pole_omega + 0.55)
    L1_N3 = max(0.0, 0.35*cart_x + 0.071*cart_v + 0.22*pole_theta - 0.1*pole_omega - 0.29)
    L1_N4 = max(0.0, 0.42*cart_x + 0.065*cart_v - 0.25*pole_theta + 0.16*pole_omega - 0.27)
    L1_N5 = max(0.0, -0.34*cart_x - 0.23*cart_v - 0.031*pole_theta + 0.52*pole_omega - 0.092)
    L1_N6 = max(0.0, -0.21*cart_x - 0.039*cart_v - 0.42*pole_theta - 0.55*pole_omega + 0.46)
    L1_N7 = max(0.0, 0.25*cart_x - 0.36*cart_v + 0.18*pole_theta - 0.63*pole_omega + 0.25)
    L1_N8 = max(0.0, 0.52*cart_x + 0.23*cart_v - 0.39*pole_theta + 0.12*pole_omega + 0.47)
    L1_N9 = max(0.0, 0.11*cart_x + 0.45*cart_v - 0.027*pole_theta - 0.25*pole_omega - 0.34)
    L1_N10 = max(0.0, 0.13*cart_x - 0.16*cart_v + 0.23*pole_theta + 0.48*pole_omega - 0.44)
    L1_N11 = max(0.0, 0.33*cart_x - 0.17*cart_v + 0.25*pole_theta + 0.047*pole_omega - 0.43)
    L1_N12 = max(0.0, 0.27*cart_x - 0.27*cart_v - 0.48*pole_theta - 0.23*pole_omega - 0.35)
    L1_N13 = max(0.0, -0.23*cart_x + 0.55*cart_v - 0.09*pole_theta + 0.021*pole_omega + 0.19)
    L1_N14 = max(0.0, 0.092*cart_x - 0.079*cart_v + 0.39*pole_theta - 0.34*pole_omega + 0.2)
    L1_N15 = max(0.0, 0.16*cart_x - 0.21*cart_v - 0.086*pole_theta - 0.37*pole_omega + 0.37)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, -0.13*L1_N0 - 0.17*L1_N1 + 0.13*L1_N2 - 0.1*L1_N3 + 0.15*L1_N4 - 0.059*L1_N5 + 0.14*L1_N6 - 0.19*L1_N7 - 0.13*L1_N8 + 0.076*L1_N9 + 0.053*L1_N10 - 0.064*L1_N11 + 0.15*L1_N12 + 0.17*L1_N13 - 0.18*L1_N14 - 0.13*L1_N15 - 0.081)
    L2_N1 = max(0.0, 0.43*L1_N0 + 0.12*L1_N1 + 0.06*L1_N2 - 0.25*L1_N3 - 0.15*L1_N4 + 0.23*L1_N5 - 0.16*L1_N6 - 0.37*L1_N7 + 0.08*L1_N8 - 0.19*L1_N9 - 0.15*L1_N10 - 0.12*L1_N11 - 0.2*L1_N12 - 0.16*L1_N13 + 0.14*L1_N14 + 0.0087*L1_N15 + 0.12)
    L2_N2 = max(0.0, 0.059*L1_N0 - 0.23*L1_N1 - 0.18*L1_N2 - 0.083*L1_N3 + 0.057*L1_N4 - 0.22*L1_N5 - 0.13*L1_N6 - 0.13*L1_N7 - 0.017*L1_N8 - 0.11*L1_N9 - 0.017*L1_N10 - 0.17*L1_N11 - 0.17*L1_N12 - 0.16*L1_N13 - 0.1*L1_N14 - 0.22*L1_N15 + 0.14)
    L2_N3 = max(0.0, 0.41*L1_N0 + 0.14*L1_N1 + 0.35*L1_N2 + 0.052*L1_N3 - 0.25*L1_N4 + 0.31*L1_N5 - 0.17*L1_N6 - 0.28*L1_N7 - 0.12*L1_N8 - 0.24*L1_N9 + 0.096*L1_N10 - 0.095*L1_N11 + 0.07*L1_N12 - 0.14*L1_N13 + 0.045*L1_N14 - 0.18*L1_N15 + 0.19)
    L2_N4 = max(0.0, -0.026*L1_N0 + 0.069*L1_N1 + 0.15*L1_N2 + 0.2*L1_N3 + 0.24*L1_N4 - 0.18*L1_N5 + 0.063*L1_N6 - 0.11*L1_N7 - 0.013*L1_N8 - 0.19*L1_N9 + 0.24*L1_N10 - 0.18*L1_N11 + 0.13*L1_N12 + 0.1*L1_N13 + 0.078*L1_N14 - 0.14*L1_N15 - 0.21)
    L2_N5 = max(0.0, 0.18*L1_N0 + 0.051*L1_N1 - 0.021*L1_N2 - 0.21*L1_N3 + 0.14*L1_N4 - 0.032*L1_N5 - 0.13*L1_N6 + 0.23*L1_N7 + 0.014*L1_N8 - 0.12*L1_N9 - 0.095*L1_N10 - 0.013*L1_N11 + 0.14*L1_N12 - 0.096*L1_N13 - 0.15*L1_N14 - 0.15*L1_N15 - 0.2)
    L2_N6 = max(0.0, -0.39*L1_N0 - 0.1*L1_N1 + 0.14*L1_N2 - 0.2*L1_N3 + 0.068*L1_N4 - 0.013*L1_N5 + 0.28*L1_N6 + 0.17*L1_N7 + 0.21*L1_N8 + 0.21*L1_N9 + 0.066*L1_N10 - 0.0036*L1_N11 - 0.037*L1_N12 + 0.2*L1_N13 + 0.18*L1_N14 + 0.12*L1_N15 + 0.11)
    L2_N7 = max(0.0, 0.35*L1_N0 + 0.4*L1_N1 + 0.099*L1_N2 - 0.037*L1_N3 - 0.0079*L1_N4 + 0.12*L1_N5 - 0.052*L1_N6 - 0.1*L1_N7 - 0.16*L1_N8 - 0.083*L1_N9 + 0.23*L1_N10 + 0.057*L1_N11 - 0.037*L1_N12 - 0.12*L1_N13 - 0.25*L1_N14 - 0.26*L1_N15 + 0.28)
    score = -0.4*L2_N0 + 0.61*L2_N1 + 0.086*L2_N2 + 0.64*L2_N3 - 0.051*L2_N4 - 0.63*L2_N5 - 0.44*L2_N6 + 0.67*L2_N7 - 0.14
    return 1 if score > 0 else 0
