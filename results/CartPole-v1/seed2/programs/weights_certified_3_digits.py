def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 24. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 16 switching neuron(s)
    L1_N0 = max(0.0, -0.354*cart_x - 0.22*cart_v - 0.0547*pole_theta + 0.0394*pole_omega - 0.283)
    L1_N1 = max(0.0, -0.378*cart_x - 0.244*cart_v - 1.46*pole_theta + 0.557*pole_omega + 0.182)
    L1_N2 = max(0.0, 0.295*cart_x + 0.74*cart_v + 1.29*pole_theta + 0.484*pole_omega + 0.24)
    L1_N3 = max(0.0, 0.098*cart_x + 0.0269*cart_v - 0.439*pole_theta - 0.298*pole_omega - 0.0815)
    L1_N4 = max(0.0, -0.15*cart_x - 0.416*cart_v - 1.41*pole_theta - 1.15*pole_omega + 0.368)
    L1_N5 = max(0.0, 0.0398*cart_x + 0.0285*cart_v - 0.777*pole_theta - 1.13*pole_omega + 0.328)
    L1_N6 = max(0.0, 0.532*cart_x + 0.278*cart_v + 1.19*pole_theta + 0.914*pole_omega + 0.391)
    L1_N7 = max(0.0, -0.122*cart_x + 0.0161*cart_v - 0.92*pole_theta - 0.658*pole_omega + 0.277)
    L1_N8 = max(0.0, -0.574*cart_x - 0.0931*cart_v + 0.317*pole_theta - 0.108*pole_omega - 0.226)
    L1_N9 = max(0.0, -0.314*cart_x - 0.371*cart_v - 1.28*pole_theta - 0.873*pole_omega + 0.395)
    L1_N10 = max(0.0, -0.292*cart_x - 0.116*cart_v - 0.37*pole_theta + 0.0979*pole_omega - 0.335)
    L1_N11 = max(0.0, 0.498*cart_x - 0.99*cart_v - 0.522*pole_theta - 0.598*pole_omega + 0.0494)
    L1_N12 = max(0.0, -0.179*cart_x - 0.174*cart_v - 0.95*pole_theta - 0.483*pole_omega + 0.248)
    L1_N13 = max(0.0, -0.251*cart_x - 0.0145*cart_v - 0.039*pole_theta - 0.612*pole_omega + 0.243)
    L1_N14 = max(0.0, -0.29*cart_x + 0.219*cart_v + 1.03*pole_theta + 0.966*pole_omega + 0.383)
    L1_N15 = max(0.0, -0.516*cart_x + 0.301*cart_v + 1.35*pole_theta + 0.316*pole_omega + 0.144)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, 0.472*L1_N0 - 0.114*L1_N1 - 0.669*L1_N2 - 0.107*L1_N3 + 0.648*L1_N4 + 1.08*L1_N5 - 0.508*L1_N6 + 0.522*L1_N7 - 0.174*L1_N8 + 0.5*L1_N9 - 0.484*L1_N10 + 0.222*L1_N11 + 0.838*L1_N12 + 0.286*L1_N13 + 0.159*L1_N14 - 0.59*L1_N15 + 0.368)
    L2_N1 = max(0.0, -0.485*L1_N0 + 0.00904*L1_N1 + 0.00748*L1_N2 - 0.0474*L1_N3 + 0.964*L1_N4 + 0.853*L1_N5 - 0.323*L1_N6 + 0.349*L1_N7 - 0.265*L1_N8 + 0.303*L1_N9 - 0.295*L1_N10 + 0.968*L1_N11 - 0.355*L1_N12 + 0.445*L1_N13 - 0.18*L1_N14 - 0.426*L1_N15 + 0.352)
    L2_N2 = max(0.0, -0.128*L1_N0 - 0.0506*L1_N1 + 0.574*L1_N2 - 0.843*L1_N3 - 0.966*L1_N4 + 0.0588*L1_N5 + 0.856*L1_N6 + 0.109*L1_N7 + 0.416*L1_N8 + 0.13*L1_N9 - 0.0554*L1_N10 - 0.562*L1_N11 - 0.417*L1_N12 + 0.0062*L1_N13 + 0.467*L1_N14 + 0.573*L1_N15 + 0.365)
    L2_N3 = max(0.0, -0.321*L1_N0 - 0.436*L1_N1 + 0.0182*L1_N2 + 0.275*L1_N3 - 0.109*L1_N4 - 0.247*L1_N5 + 0.814*L1_N6 + 0.553*L1_N7 - 0.0826*L1_N8 - 0.357*L1_N9 + 0.359*L1_N10 - 0.689*L1_N11 - 0.569*L1_N12 + 0.265*L1_N13 + 0.874*L1_N14 + 0.527*L1_N15 + 0.0798)
    L2_N4 = max(0.0, 0.536*L1_N0 + 0.236*L1_N1 + 1.09*L1_N2 + 0.265*L1_N3 - 0.0281*L1_N4 - 0.11*L1_N5 + 1.09*L1_N6 - 0.16*L1_N7 + 0.218*L1_N8 - 0.405*L1_N9 - 0.402*L1_N10 - 0.7*L1_N11 - 0.378*L1_N12 + 0.123*L1_N13 + 0.46*L1_N14 + 0.399*L1_N15 + 0.114)
    L2_N5 = max(0.0, 0.635*L1_N0 - 0.623*L1_N1 + 0.742*L1_N2 - 0.51*L1_N3 - 0.289*L1_N4 + 0.0591*L1_N5 + 0.471*L1_N6 + 0.152*L1_N7 - 0.774*L1_N8 - 0.315*L1_N9 + 0.342*L1_N10 - 0.349*L1_N11 - 0.495*L1_N12 - 0.0204*L1_N13 + 0.361*L1_N14 + 0.561*L1_N15 + 0.25)
    L2_N6 = max(0.0, -0.478*L1_N0 - 0.72*L1_N1 + 0.592*L1_N2 + 0.0665*L1_N3 - 0.734*L1_N4 + 0.221*L1_N5 + 0.917*L1_N6 - 0.406*L1_N7 - 0.429*L1_N8 - 0.639*L1_N9 - 0.364*L1_N10 - 0.0147*L1_N11 + 0.277*L1_N12 + 0.234*L1_N13 + 0.755*L1_N14 + 0.599*L1_N15 + 0.256)
    L2_N7 = max(0.0, 0.173*L1_N0 - 0.0734*L1_N1 - 0.0993*L1_N2 + 0.409*L1_N3 - 0.0534*L1_N4 + 0.511*L1_N5 + 0.145*L1_N6 + 1.04*L1_N7 - 0.273*L1_N8 + 0.573*L1_N9 - 0.0743*L1_N10 + 0.764*L1_N11 + 0.565*L1_N12 + 0.482*L1_N13 - 0.621*L1_N14 - 0.0162*L1_N15 + 0.266)
    score = -0.836*L2_N0 - 0.897*L2_N1 + 1.37*L2_N2 + 0.938*L2_N3 + 1.09*L2_N4 + 1.09*L2_N5 + 1.26*L2_N6 - 0.568*L2_N7 - 0.274
    return 1 if score > 0 else 0
