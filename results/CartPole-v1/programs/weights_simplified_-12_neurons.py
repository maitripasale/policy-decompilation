def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 12. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 9 switching neuron(s)
    L1_N1 = max(0.0, -0.208*cart_x - 0.0262*cart_v - 0.0273*pole_theta + 0.49*pole_omega + 0.0982)
    L1_N3 = max(0.0, 0.354*cart_x + 0.0705*cart_v + 0.217*pole_theta - 0.103*pole_omega - 0.288)
    L1_N4 = max(0.0, 0.418*cart_x + 0.0648*cart_v - 0.251*pole_theta + 0.164*pole_omega - 0.265)
    L1_N5 = max(0.0, -0.344*cart_x - 0.228*cart_v - 0.0308*pole_theta + 0.516*pole_omega - 0.0916)
    L1_N6 = max(0.0, -0.206*cart_x - 0.039*cart_v - 0.42*pole_theta - 0.547*pole_omega + 0.459)
    L1_N9 = max(0.0, 0.108*cart_x + 0.454*cart_v - 0.0266*pole_theta - 0.249*pole_omega - 0.339)
    L1_N11 = max(0.0, 0.327*cart_x - 0.175*cart_v + 0.25*pole_theta + 0.0471*pole_omega - 0.433)
    L1_N12 = max(0.0, 0.275*cart_x - 0.272*cart_v - 0.479*pole_theta - 0.231*pole_omega - 0.353)
    L1_N13 = max(0.0, -0.228*cart_x + 0.546*cart_v - 0.0904*pole_theta + 0.0213*pole_omega + 0.193)
    # hidden layer 2: 3 switching neuron(s)
    L2_N5 = max(0.0, 0.0606*cart_x + 0.0173*cart_v + 0.0034*pole_theta + 0.0819*pole_omega + 0.051*L1_N1 - 0.206*L1_N3 + 0.143*L1_N4 - 0.0318*L1_N5 - 0.132*L1_N6 - 0.118*L1_N9 - 0.0127*L1_N11 + 0.14*L1_N12 - 0.0963*L1_N13 - 0.191)
    L2_N6 = max(0.0, 0.155*cart_x - 0.204*cart_v + 0.0436*pole_theta - 0.427*pole_omega - 0.1*L1_N1 - 0.204*L1_N3 + 0.0684*L1_N4 - 0.0129*L1_N5 + 0.281*L1_N6 + 0.208*L1_N9 - 0.00358*L1_N11 - 0.0374*L1_N12 + 0.2*L1_N13 + 0.319)
    L2_N7 = max(0.0, -0.0618*cart_x + 0.124*cart_v + 0.074*pole_theta + 0.484*pole_omega + 0.398*L1_N1 - 0.0368*L1_N3 - 0.00787*L1_N4 + 0.115*L1_N5 - 0.0524*L1_N6 - 0.0825*L1_N9 + 0.057*L1_N11 - 0.0373*L1_N12 - 0.119*L1_N13 + 0.168)
    score = 0.0864*cart_x + 0.185*cart_v + 0.224*pole_theta + 0.664*pole_omega + 0.16*L1_N1 - 0.122*L1_N3 - 0.249*L1_N4 + 0.333*L1_N5 - 0.205*L1_N6 - 0.27*L1_N9 - 0.134*L1_N11 - 0.0772*L1_N12 - 0.186*L1_N13 - 0.626*L2_N5 - 0.438*L2_N6 + 0.674*L2_N7 + 0.19
    return 1 if score > 0 else 0
