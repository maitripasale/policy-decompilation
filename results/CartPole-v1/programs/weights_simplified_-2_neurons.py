def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 22. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 14 switching neuron(s)
    L1_N1 = max(0.0, -0.208*cart_x - 0.0262*cart_v - 0.0273*pole_theta + 0.49*pole_omega + 0.0982)
    L1_N3 = max(0.0, 0.354*cart_x + 0.0705*cart_v + 0.217*pole_theta - 0.103*pole_omega - 0.288)
    L1_N4 = max(0.0, 0.418*cart_x + 0.0648*cart_v - 0.251*pole_theta + 0.164*pole_omega - 0.265)
    L1_N5 = max(0.0, -0.344*cart_x - 0.228*cart_v - 0.0308*pole_theta + 0.516*pole_omega - 0.0916)
    L1_N6 = max(0.0, -0.206*cart_x - 0.039*cart_v - 0.42*pole_theta - 0.547*pole_omega + 0.459)
    L1_N7 = max(0.0, 0.252*cart_x - 0.356*cart_v + 0.184*pole_theta - 0.634*pole_omega + 0.254)
    L1_N8 = max(0.0, 0.524*cart_x + 0.225*cart_v - 0.388*pole_theta + 0.124*pole_omega + 0.474)
    L1_N9 = max(0.0, 0.108*cart_x + 0.454*cart_v - 0.0266*pole_theta - 0.249*pole_omega - 0.339)
    L1_N10 = max(0.0, 0.133*cart_x - 0.16*cart_v + 0.233*pole_theta + 0.476*pole_omega - 0.444)
    L1_N11 = max(0.0, 0.327*cart_x - 0.175*cart_v + 0.25*pole_theta + 0.0471*pole_omega - 0.433)
    L1_N12 = max(0.0, 0.275*cart_x - 0.272*cart_v - 0.479*pole_theta - 0.231*pole_omega - 0.353)
    L1_N13 = max(0.0, -0.228*cart_x + 0.546*cart_v - 0.0904*pole_theta + 0.0213*pole_omega + 0.193)
    L1_N14 = max(0.0, 0.0923*cart_x - 0.0786*cart_v + 0.393*pole_theta - 0.341*pole_omega + 0.196)
    L1_N15 = max(0.0, 0.161*cart_x - 0.206*cart_v - 0.0855*pole_theta - 0.368*pole_omega + 0.375)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, 0.0206*cart_x - 0.0824*cart_v + 0.064*pole_theta - 0.06*pole_omega - 0.17*L1_N1 - 0.101*L1_N3 + 0.152*L1_N4 - 0.0593*L1_N5 + 0.143*L1_N6 - 0.194*L1_N7 - 0.126*L1_N8 + 0.0762*L1_N9 + 0.0529*L1_N10 - 0.0637*L1_N11 + 0.149*L1_N12 + 0.17*L1_N13 - 0.181*L1_N14 - 0.133*L1_N15 - 0.0374)
    L2_N1 = max(0.0, 0.115*cart_x + 0.0845*cart_v + 0.0956*pole_theta + 0.302*pole_omega + 0.119*L1_N1 - 0.253*L1_N3 - 0.148*L1_N4 + 0.225*L1_N5 - 0.16*L1_N6 - 0.369*L1_N7 + 0.0803*L1_N8 - 0.188*L1_N9 - 0.153*L1_N10 - 0.12*L1_N11 - 0.198*L1_N12 - 0.155*L1_N13 + 0.142*L1_N14 + 0.00872*L1_N15 + 0.253)
    L2_N2 = max(0.0, -0.0541*cart_x + 0.0834*cart_v - 0.104*pole_theta + 0.0021*pole_omega - 0.233*L1_N1 - 0.0832*L1_N3 + 0.057*L1_N4 - 0.22*L1_N5 - 0.126*L1_N6 - 0.133*L1_N7 - 0.0173*L1_N8 - 0.111*L1_N9 - 0.0173*L1_N10 - 0.169*L1_N11 - 0.172*L1_N12 - 0.164*L1_N13 - 0.104*L1_N14 - 0.215*L1_N15 + 0.0539)
    L2_N3 = max(0.0, 0.219*cart_x - 0.0315*cart_v + 0.274*pole_theta + 0.35*pole_omega + 0.136*L1_N1 + 0.0517*L1_N3 - 0.249*L1_N4 + 0.305*L1_N5 - 0.168*L1_N6 - 0.283*L1_N7 - 0.119*L1_N8 - 0.242*L1_N9 + 0.0959*L1_N10 - 0.0952*L1_N11 + 0.07*L1_N12 - 0.143*L1_N13 + 0.045*L1_N14 - 0.182*L1_N15 + 0.48)
    L2_N4 = max(0.0, 0.0479*cart_x - 0.0616*cart_v + 0.0863*pole_theta + 0.0125*pole_omega + 0.0692*L1_N1 + 0.198*L1_N3 + 0.242*L1_N4 - 0.181*L1_N5 + 0.0629*L1_N6 - 0.108*L1_N7 - 0.0132*L1_N8 - 0.191*L1_N9 + 0.244*L1_N10 - 0.184*L1_N11 + 0.134*L1_N12 + 0.102*L1_N13 + 0.0776*L1_N14 - 0.138*L1_N15 - 0.131)
    L2_N5 = max(0.0, 0.0325*cart_x + 0.0544*cart_v + 0.0124*pole_theta + 0.121*pole_omega + 0.051*L1_N1 - 0.206*L1_N3 + 0.143*L1_N4 - 0.0318*L1_N5 - 0.132*L1_N6 + 0.233*L1_N7 + 0.0141*L1_N8 - 0.118*L1_N9 - 0.0952*L1_N10 - 0.0127*L1_N11 + 0.14*L1_N12 - 0.0963*L1_N13 - 0.151*L1_N14 - 0.15*L1_N15 - 0.171)
    L2_N6 = max(0.0, -0.0346*cart_x - 0.151*cart_v + 0.0314*pole_theta - 0.238*pole_omega - 0.1*L1_N1 - 0.204*L1_N3 + 0.0684*L1_N4 - 0.0129*L1_N5 + 0.281*L1_N6 + 0.174*L1_N7 + 0.21*L1_N8 + 0.208*L1_N9 + 0.0661*L1_N10 - 0.00358*L1_N11 - 0.0374*L1_N12 + 0.2*L1_N13 + 0.182*L1_N14 + 0.117*L1_N15 + 0.0957)
    L2_N7 = max(0.0, 0.113*cart_x + 0.0501*cart_v + 0.109*pole_theta + 0.257*pole_omega + 0.398*L1_N1 - 0.0368*L1_N3 - 0.00787*L1_N4 + 0.115*L1_N5 - 0.0524*L1_N6 - 0.103*L1_N7 - 0.159*L1_N8 - 0.0825*L1_N9 + 0.234*L1_N10 + 0.057*L1_N11 - 0.0373*L1_N12 - 0.119*L1_N13 - 0.254*L1_N14 - 0.256*L1_N15 + 0.416)
    score = -0.403*L2_N0 + 0.614*L2_N1 + 0.0856*L2_N2 + 0.637*L2_N3 - 0.051*L2_N4 - 0.626*L2_N5 - 0.438*L2_N6 + 0.674*L2_N7 - 0.136
    return 1 if score > 0 else 0
