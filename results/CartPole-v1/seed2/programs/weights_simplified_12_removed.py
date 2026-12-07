def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 12. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 4 switching neuron(s)
    L1_N8 = max(0.0, -0.574*cart_x - 0.0931*cart_v + 0.317*pole_theta - 0.108*pole_omega - 0.226)
    L1_N11 = max(0.0, 0.498*cart_x - 0.99*cart_v - 0.522*pole_theta - 0.598*pole_omega + 0.0494)
    L1_N14 = max(0.0, -0.29*cart_x + 0.219*cart_v + 1.03*pole_theta + 0.966*pole_omega + 0.383)
    L1_N15 = max(0.0, -0.516*cart_x + 0.301*cart_v + 1.35*pole_theta + 0.316*pole_omega + 0.144)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, -0.92*cart_x - 1.17*cart_v - 4.97*pole_theta - 4.18*pole_omega - 0.174*L1_N8 + 0.222*L1_N11 + 0.159*L1_N14 - 0.59*L1_N15 + 1.2)
    L2_N1 = max(0.0, -0.47*cart_x - 0.515*cart_v - 2.8*pole_theta - 2.96*pole_omega - 0.265*L1_N8 + 0.968*L1_N11 - 0.18*L1_N14 - 0.426*L1_N15 + 1.1)
    L2_N2 = max(0.0, 0.81*cart_x + 1.11*cart_v + 3.28*pole_theta + 2.09*pole_omega + 0.416*L1_N8 - 0.562*L1_N11 + 0.467*L1_N14 + 0.573*L1_N15 + 0.472)
    L2_N3 = max(0.0, 0.689*cart_x + 0.621*cart_v + 2.45*pole_theta + 0.977*pole_omega - 0.0826*L1_N8 - 0.689*L1_N11 + 0.874*L1_N14 + 0.527*L1_N15 + 0.138)
    L2_N4 = max(0.0, 0.995*cart_x + 1.27*cart_v + 3.49*pole_theta + 2.38*pole_omega + 0.218*L1_N8 - 0.7*L1_N11 + 0.46*L1_N14 + 0.399*L1_N15 + 0.53)
    L2_N5 = max(0.0, 0.924*cart_x + 1.16*cart_v + 3.52*pole_theta + 1.14*pole_omega - 0.774*L1_N8 - 0.349*L1_N11 + 0.361*L1_N14 + 0.561*L1_N15 + 0.202)
    L2_N6 = max(0.0, 1.2*cart_x + 1.36*cart_v + 4.68*pole_theta + 1.87*pole_omega - 0.429*L1_N8 - 0.0147*L1_N11 + 0.755*L1_N14 + 0.599*L1_N15 + 0.189)
    L2_N7 = max(0.0, -0.425*cart_x - 0.28*cart_v - 2.42*pole_theta - 2.23*pole_omega - 0.273*L1_N8 + 0.764*L1_N11 - 0.621*L1_N14 - 0.0162*L1_N15 + 1.21)
    score = -0.836*L2_N0 - 0.897*L2_N1 + 1.37*L2_N2 + 0.938*L2_N3 + 1.09*L2_N4 + 1.09*L2_N5 + 1.26*L2_N6 - 0.568*L2_N7 - 0.274
    return 1 if score > 0 else 0
