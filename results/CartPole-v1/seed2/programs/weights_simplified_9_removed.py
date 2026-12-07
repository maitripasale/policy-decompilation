def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 15. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 7 switching neuron(s)
    L1_N8 = max(0.0, -0.574*cart_x - 0.0931*cart_v + 0.317*pole_theta - 0.108*pole_omega - 0.226)
    L1_N10 = max(0.0, -0.292*cart_x - 0.116*cart_v - 0.37*pole_theta + 0.0979*pole_omega - 0.335)
    L1_N11 = max(0.0, 0.498*cart_x - 0.99*cart_v - 0.522*pole_theta - 0.598*pole_omega + 0.0494)
    L1_N12 = max(0.0, -0.179*cart_x - 0.174*cart_v - 0.95*pole_theta - 0.483*pole_omega + 0.248)
    L1_N13 = max(0.0, -0.251*cart_x - 0.0145*cart_v - 0.039*pole_theta - 0.612*pole_omega + 0.243)
    L1_N14 = max(0.0, -0.29*cart_x + 0.219*cart_v + 1.03*pole_theta + 0.966*pole_omega + 0.383)
    L1_N15 = max(0.0, -0.516*cart_x + 0.301*cart_v + 1.35*pole_theta + 0.316*pole_omega + 0.144)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, -0.699*cart_x - 1.02*cart_v - 4.17*pole_theta - 3.6*pole_omega - 0.174*L1_N8 - 0.484*L1_N10 + 0.222*L1_N11 + 0.838*L1_N12 + 0.286*L1_N13 + 0.159*L1_N14 - 0.59*L1_N15 + 0.922)
    L2_N1 = max(0.0, -0.421*cart_x - 0.57*cart_v - 3.12*pole_theta - 2.86*pole_omega - 0.265*L1_N8 - 0.295*L1_N10 + 0.968*L1_N11 - 0.355*L1_N12 + 0.445*L1_N13 - 0.18*L1_N14 - 0.426*L1_N15 + 1.08)
    L2_N2 = max(0.0, 0.737*cart_x + 1.03*cart_v + 2.88*pole_theta + 1.9*pole_omega + 0.416*L1_N8 - 0.0554*L1_N10 - 0.562*L1_N11 - 0.417*L1_N12 + 0.0062*L1_N13 + 0.467*L1_N14 + 0.573*L1_N15 + 0.573)
    L2_N3 = max(0.0, 0.654*cart_x + 0.526*cart_v + 1.92*pole_theta + 0.863*pole_omega - 0.0826*L1_N8 + 0.359*L1_N10 - 0.689*L1_N11 - 0.569*L1_N12 + 0.265*L1_N13 + 0.874*L1_N14 + 0.527*L1_N15 + 0.214)
    L2_N4 = max(0.0, 0.958*cart_x + 1.21*cart_v + 3.14*pole_theta + 2.27*pole_omega + 0.218*L1_N8 - 0.402*L1_N10 - 0.7*L1_N11 - 0.378*L1_N12 + 0.123*L1_N13 + 0.46*L1_N14 + 0.399*L1_N15 + 0.594)
    L2_N5 = max(0.0, 0.831*cart_x + 1.07*cart_v + 3.05*pole_theta + 0.885*pole_omega - 0.774*L1_N8 + 0.342*L1_N10 - 0.349*L1_N11 - 0.495*L1_N12 - 0.0204*L1_N13 + 0.361*L1_N14 + 0.561*L1_N15 + 0.33)
    L2_N6 = max(0.0, 1.3*cart_x + 1.41*cart_v + 4.95*pole_theta + 2.15*pole_omega - 0.429*L1_N8 - 0.364*L1_N10 - 0.0147*L1_N11 + 0.277*L1_N12 + 0.234*L1_N13 + 0.755*L1_N14 + 0.599*L1_N15 + 0.063)
    L2_N7 = max(0.0, -0.203*cart_x - 0.174*cart_v - 1.86*pole_theta - 1.66*pole_omega - 0.273*L1_N8 - 0.0743*L1_N10 + 0.764*L1_N11 + 0.565*L1_N12 + 0.482*L1_N13 - 0.621*L1_N14 - 0.0162*L1_N15 + 0.949)
    score = -0.836*L2_N0 - 0.897*L2_N1 + 1.37*L2_N2 + 0.938*L2_N3 + 1.09*L2_N4 + 1.09*L2_N5 + 1.26*L2_N6 - 0.568*L2_N7 - 0.274
    return 1 if score > 0 else 0
