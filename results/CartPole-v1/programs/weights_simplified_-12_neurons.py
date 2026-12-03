def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 12. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 7 switching neuron(s)
    L1_N3 = max(0.0, -0.665*cart_x + 0.23*cart_v + 0.489*pole_theta - 0.227*pole_omega - 0.184)
    L1_N6 = max(0.0, 0.516*cart_x + 0.116*cart_v + 0.8*pole_theta - 0.0419*pole_omega + 0.00469)
    L1_N7 = max(0.0, 0.53*cart_x - 0.0278*cart_v + 1.24*pole_theta + 0.757*pole_omega + 0.294)
    L1_N9 = max(0.0, 0.133*cart_x - 0.337*cart_v - 0.579*pole_theta - 0.748*pole_omega + 0.161)
    L1_N10 = max(0.0, 0.286*cart_x + 0.0719*cart_v - 0.564*pole_theta - 1.41*pole_omega + 0.126)
    L1_N11 = max(0.0, 0.346*cart_x - 0.453*cart_v - 1.55*pole_theta - 0.593*pole_omega + 0.169)
    L1_N13 = max(0.0, 0.819*cart_x + 0.404*cart_v + 0.577*pole_theta + 0.385*pole_omega + 0.185)
    # hidden layer 2: 5 switching neuron(s)
    L2_N3 = max(0.0, 0.148*cart_x + 1.05*cart_v + 2.47*pole_theta + 2.33*pole_omega - 0.132*L1_N3 + 0.256*L1_N6 + 0.367*L1_N7 - 0.216*L1_N9 + 0.809*L1_N10 - 0.349*L1_N11 + 0.56*L1_N13 + 0.152)
    L2_N4 = max(0.0, -0.372*cart_x - 1.49*cart_v - 3.55*pole_theta - 2.88*pole_omega - 0.0054*L1_N3 + 0.336*L1_N6 - 0.102*L1_N7 + 1.23*L1_N9 + 0.532*L1_N10 + 0.0531*L1_N11 - 0.515*L1_N13 + 0.677)
    L2_N5 = max(0.0, 0.0334*cart_x + 0.794*cart_v + 2.43*pole_theta + 2.12*pole_omega + 0.593*L1_N3 - 0.135*L1_N6 + 0.138*L1_N7 - 0.0288*L1_N9 + 0.1*L1_N10 - 0.519*L1_N11 + 0.296*L1_N13 + 0.719)
    L2_N6 = max(0.0, 0.201*cart_x + 0.941*cart_v + 3.87*pole_theta + 2.83*pole_omega + 0.224*L1_N3 + 0.619*L1_N6 + 0.179*L1_N7 - 0.0344*L1_N9 + 0.0156*L1_N10 - 0.384*L1_N11 + 0.408*L1_N13 + 0.683)
    L2_N7 = max(0.0, -0.228*cart_x - 0.984*cart_v - 2.17*pole_theta - 1.76*pole_omega - 0.52*L1_N3 - 0.664*L1_N6 - 0.321*L1_N7 + 0.681*L1_N9 + 0.804*L1_N10 + 0.79*L1_N11 - 0.387*L1_N13 + 0.371)
    score = 0.525*cart_x + 1.78*cart_v + 5.86*pole_theta + 4.59*pole_omega + 1.31*L1_N3 + 0.226*L1_N6 + 1.59*L1_N7 - 1.06*L1_N9 - 0.185*L1_N10 - 0.874*L1_N11 + 0.66*L1_N13 + 0.674*L2_N3 - 0.767*L2_N4 + 1.25*L2_N5 + 1.13*L2_N6 - 1.23*L2_N7 - 0.0334
    return 1 if score > 0 else 0
