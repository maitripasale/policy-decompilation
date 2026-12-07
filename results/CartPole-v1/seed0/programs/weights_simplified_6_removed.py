def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 18. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 10 switching neuron(s)
    L1_N3 = max(0.0, -0.665*cart_x + 0.23*cart_v + 0.489*pole_theta - 0.227*pole_omega - 0.184)
    L1_N6 = max(0.0, 0.516*cart_x + 0.116*cart_v + 0.8*pole_theta - 0.0419*pole_omega + 0.00469)
    L1_N7 = max(0.0, 0.53*cart_x - 0.0278*cart_v + 1.24*pole_theta + 0.757*pole_omega + 0.294)
    L1_N9 = max(0.0, 0.133*cart_x - 0.337*cart_v - 0.579*pole_theta - 0.748*pole_omega + 0.161)
    L1_N10 = max(0.0, 0.286*cart_x + 0.0719*cart_v - 0.564*pole_theta - 1.41*pole_omega + 0.126)
    L1_N11 = max(0.0, 0.346*cart_x - 0.453*cart_v - 1.55*pole_theta - 0.593*pole_omega + 0.169)
    L1_N12 = max(0.0, 0.528*cart_x + 0.2*cart_v + 0.36*pole_theta + 0.188*pole_omega - 0.0432)
    L1_N13 = max(0.0, 0.819*cart_x + 0.404*cart_v + 0.577*pole_theta + 0.385*pole_omega + 0.185)
    L1_N14 = max(0.0, -0.142*cart_x + 0.0327*cart_v + 0.228*pole_theta - 0.303*pole_omega - 0.255)
    L1_N15 = max(0.0, 0.0171*cart_x + 0.327*cart_v + 0.894*pole_theta + 0.822*pole_omega + 0.462)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, -0.39*cart_x - 0.954*cart_v - 2.9*pole_theta - 2.01*pole_omega - 0.725*L1_N3 + 0.0362*L1_N6 - 0.645*L1_N7 + 0.283*L1_N9 - 0.0333*L1_N10 + 0.639*L1_N11 - 0.0598*L1_N12 - 0.0339*L1_N13 - 0.0405*L1_N14 - 0.404*L1_N15 + 0.955)
    L2_N1 = max(0.0, 0.0471*cart_x + 0.202*cart_v - 0.132*pole_theta + 0.116*pole_omega - 0.479*L1_N3 + 0.0579*L1_N6 + 0.0601*L1_N7 - 0.233*L1_N9 - 0.448*L1_N10 - 1.01*L1_N11 - 0.359*L1_N12 - 0.129*L1_N13 - 0.18*L1_N14 - 0.19*L1_N15 - 0.146)
    L2_N2 = max(0.0, 0.0395*cart_x + 0.331*cart_v + 1.6*pole_theta + 1.47*pole_omega + 0.48*L1_N3 + 0.297*L1_N6 + 0.886*L1_N7 - 0.787*L1_N9 - 0.247*L1_N10 - 0.112*L1_N11 - 0.116*L1_N12 + 0.68*L1_N13 - 0.0279*L1_N14 + 0.562*L1_N15 + 0.372)
    L2_N3 = max(0.0, 0.135*cart_x + 0.809*cart_v + 1.8*pole_theta + 1.71*pole_omega - 0.132*L1_N3 + 0.256*L1_N6 + 0.367*L1_N7 - 0.216*L1_N9 + 0.809*L1_N10 - 0.349*L1_N11 + 0.121*L1_N12 + 0.56*L1_N13 + 0.293*L1_N14 + 0.753*L1_N15 - 0.196)
    L2_N4 = max(0.0, -0.363*cart_x - 1.32*cart_v - 3.08*pole_theta - 2.45*pole_omega - 0.0054*L1_N3 + 0.336*L1_N6 - 0.102*L1_N7 + 1.23*L1_N9 + 0.532*L1_N10 + 0.0531*L1_N11 - 0.204*L1_N12 - 0.515*L1_N13 + 0.265*L1_N14 - 0.527*L1_N15 + 0.92)
    L2_N5 = max(0.0, 0.0188*cart_x + 0.515*cart_v + 1.67*pole_theta + 1.41*pole_omega + 0.593*L1_N3 - 0.135*L1_N6 + 0.138*L1_N7 - 0.0288*L1_N9 + 0.1*L1_N10 - 0.519*L1_N11 + 0.249*L1_N12 + 0.296*L1_N13 + 0.709*L1_N14 + 0.853*L1_N15 + 0.325)
    L2_N6 = max(0.0, 0.182*cart_x + 0.574*cart_v + 2.86*pole_theta + 1.91*pole_omega + 0.224*L1_N3 + 0.619*L1_N6 + 0.179*L1_N7 - 0.0344*L1_N9 + 0.0156*L1_N10 - 0.384*L1_N11 + 0.435*L1_N12 + 0.408*L1_N13 - 0.804*L1_N14 + 1.12*L1_N15 + 0.163)
    L2_N7 = max(0.0, -0.214*cart_x - 0.725*cart_v - 1.46*pole_theta - 1.1*pole_omega - 0.52*L1_N3 - 0.664*L1_N6 - 0.321*L1_N7 + 0.681*L1_N9 + 0.804*L1_N10 + 0.79*L1_N11 - 0.247*L1_N12 - 0.387*L1_N13 - 0.446*L1_N14 - 0.794*L1_N15 + 0.738)
    score = -1.21*L2_N0 - 0.00278*L2_N1 + 0.911*L2_N2 + 0.674*L2_N3 - 0.767*L2_N4 + 1.25*L2_N5 + 1.13*L2_N6 - 1.23*L2_N7 + 0.319
    return 1 if score > 0 else 0
