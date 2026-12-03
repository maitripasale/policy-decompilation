def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 24. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 16 switching neuron(s)
    L1_N0 = max(0.0, -0.208*cart_x - 0.211*cart_v - 1.05*pole_theta - 0.523*pole_omega + 0.284)
    L1_N1 = max(0.0, -0.0575*cart_x - 0.21*cart_v - 1.37*pole_theta - 0.609*pole_omega + 0.12)
    L1_N2 = max(0.0, -0.0876*cart_x - 0.639*cart_v - 0.9*pole_theta - 1.08*pole_omega + 0.324)
    L1_N3 = max(0.0, -0.665*cart_x + 0.23*cart_v + 0.489*pole_theta - 0.227*pole_omega - 0.184)
    L1_N4 = max(0.0, -0.059*cart_x - 0.35*cart_v - 0.903*pole_theta - 0.951*pole_omega + 0.172)
    L1_N5 = max(0.0, -0.0257*cart_x + 0.624*cart_v + 0.18*pole_theta + 0.105*pole_omega - 0.374)
    L1_N6 = max(0.0, 0.516*cart_x + 0.116*cart_v + 0.8*pole_theta - 0.0419*pole_omega + 0.00469)
    L1_N7 = max(0.0, 0.53*cart_x - 0.0278*cart_v + 1.24*pole_theta + 0.757*pole_omega + 0.294)
    L1_N8 = max(0.0, -0.104*cart_x - 0.452*cart_v + 0.831*pole_theta + 0.152*pole_omega + 0.421)
    L1_N9 = max(0.0, 0.133*cart_x - 0.337*cart_v - 0.579*pole_theta - 0.748*pole_omega + 0.161)
    L1_N10 = max(0.0, 0.286*cart_x + 0.0719*cart_v - 0.564*pole_theta - 1.41*pole_omega + 0.126)
    L1_N11 = max(0.0, 0.346*cart_x - 0.453*cart_v - 1.55*pole_theta - 0.593*pole_omega + 0.169)
    L1_N12 = max(0.0, 0.528*cart_x + 0.2*cart_v + 0.36*pole_theta + 0.188*pole_omega - 0.0432)
    L1_N13 = max(0.0, 0.819*cart_x + 0.404*cart_v + 0.577*pole_theta + 0.385*pole_omega + 0.185)
    L1_N14 = max(0.0, -0.142*cart_x + 0.0327*cart_v + 0.228*pole_theta - 0.303*pole_omega - 0.255)
    L1_N15 = max(0.0, 0.0171*cart_x + 0.327*cart_v + 0.894*pole_theta + 0.822*pole_omega + 0.462)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, 1.37*L1_N0 + 0.421*L1_N1 + 0.753*L1_N2 - 0.725*L1_N3 + 0.249*L1_N4 - 0.302*L1_N5 + 0.0362*L1_N6 - 0.645*L1_N7 + 0.0171*L1_N8 + 0.283*L1_N9 - 0.0333*L1_N10 + 0.639*L1_N11 - 0.0598*L1_N12 - 0.0339*L1_N13 - 0.0405*L1_N14 - 0.404*L1_N15 + 0.222)
    L2_N1 = max(0.0, -0.129*L1_N0 + 0.234*L1_N1 - 0.371*L1_N2 - 0.479*L1_N3 + 0.198*L1_N4 + 0.0948*L1_N5 + 0.0579*L1_N6 + 0.0601*L1_N7 - 0.124*L1_N8 - 0.233*L1_N9 - 0.448*L1_N10 - 1.01*L1_N11 - 0.359*L1_N12 - 0.129*L1_N13 - 0.18*L1_N14 - 0.19*L1_N15 + 0.000775)
    L2_N2 = max(0.0, -0.118*L1_N0 + 0.323*L1_N1 - 0.521*L1_N2 + 0.48*L1_N3 - 0.989*L1_N4 - 0.0168*L1_N5 + 0.297*L1_N6 + 0.886*L1_N7 + 0.673*L1_N8 - 0.787*L1_N9 - 0.247*L1_N10 - 0.112*L1_N11 - 0.116*L1_N12 + 0.68*L1_N13 - 0.0279*L1_N14 + 0.562*L1_N15 + 0.423)
    L2_N3 = max(0.0, -0.00495*L1_N0 - 0.37*L1_N1 - 0.615*L1_N2 - 0.132*L1_N3 - 0.877*L1_N4 + 0.641*L1_N5 + 0.256*L1_N6 + 0.367*L1_N7 - 0.0662*L1_N8 - 0.216*L1_N9 + 0.809*L1_N10 - 0.349*L1_N11 + 0.121*L1_N12 + 0.56*L1_N13 + 0.293*L1_N14 + 0.753*L1_N15 + 0.228)
    L2_N4 = max(0.0, 0.786*L1_N0 + 0.839*L1_N1 + 1.05*L1_N2 - 0.0054*L1_N3 + 0.461*L1_N4 + 0.0994*L1_N5 + 0.336*L1_N6 - 0.102*L1_N7 + 0.309*L1_N8 + 1.23*L1_N9 + 0.532*L1_N10 + 0.0531*L1_N11 - 0.204*L1_N12 - 0.515*L1_N13 + 0.265*L1_N14 - 0.527*L1_N15 + 0.0455)
    L2_N5 = max(0.0, 0.287*L1_N0 - 0.405*L1_N1 - 0.829*L1_N2 + 0.593*L1_N3 - 0.387*L1_N4 - 0.456*L1_N5 - 0.135*L1_N6 + 0.138*L1_N7 + 0.386*L1_N8 - 0.0288*L1_N9 + 0.1*L1_N10 - 0.519*L1_N11 + 0.249*L1_N12 + 0.296*L1_N13 + 0.709*L1_N14 + 0.853*L1_N15 + 0.464)
    L2_N6 = max(0.0, -0.535*L1_N0 - 0.63*L1_N1 - 0.397*L1_N2 + 0.224*L1_N3 - 0.788*L1_N4 - 0.124*L1_N5 + 0.619*L1_N6 + 0.179*L1_N7 + 0.446*L1_N8 - 0.0344*L1_N9 + 0.0156*L1_N10 - 0.384*L1_N11 + 0.435*L1_N12 + 0.408*L1_N13 - 0.804*L1_N14 + 1.12*L1_N15 + 0.467)
    L2_N7 = max(0.0, 0.363*L1_N0 + 0.771*L1_N1 + 0.158*L1_N2 - 0.52*L1_N3 + 0.379*L1_N4 - 0.0834*L1_N5 - 0.664*L1_N6 - 0.321*L1_N7 + 0.558*L1_N8 + 0.681*L1_N9 + 0.804*L1_N10 + 0.79*L1_N11 - 0.247*L1_N12 - 0.387*L1_N13 - 0.446*L1_N14 - 0.794*L1_N15 + 0.191)
    score = -1.21*L2_N0 - 0.00278*L2_N1 + 0.911*L2_N2 + 0.674*L2_N3 - 0.767*L2_N4 + 1.25*L2_N5 + 1.13*L2_N6 - 1.23*L2_N7 + 0.319
    return 1 if score > 0 else 0
