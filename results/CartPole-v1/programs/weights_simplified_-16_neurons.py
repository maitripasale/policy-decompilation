def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 8. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 8 switching neuron(s)
    L1_N1 = max(0.0, -0.208*cart_x - 0.0262*cart_v - 0.0273*pole_theta + 0.49*pole_omega + 0.0982)
    L1_N3 = max(0.0, 0.354*cart_x + 0.0705*cart_v + 0.217*pole_theta - 0.103*pole_omega - 0.288)
    L1_N4 = max(0.0, 0.418*cart_x + 0.0648*cart_v - 0.251*pole_theta + 0.164*pole_omega - 0.265)
    L1_N5 = max(0.0, -0.344*cart_x - 0.228*cart_v - 0.0308*pole_theta + 0.516*pole_omega - 0.0916)
    L1_N9 = max(0.0, 0.108*cart_x + 0.454*cart_v - 0.0266*pole_theta - 0.249*pole_omega - 0.339)
    L1_N11 = max(0.0, 0.327*cart_x - 0.175*cart_v + 0.25*pole_theta + 0.0471*pole_omega - 0.433)
    L1_N12 = max(0.0, 0.275*cart_x - 0.272*cart_v - 0.479*pole_theta - 0.231*pole_omega - 0.353)
    L1_N13 = max(0.0, -0.228*cart_x + 0.546*cart_v - 0.0904*pole_theta + 0.0213*pole_omega + 0.193)
    score = 0.0519*cart_x + 0.372*cart_v + 0.407*pole_theta + 1.38*pole_omega + 0.472*L1_N1 - 0.0576*L1_N3 - 0.285*L1_N4 + 0.416*L1_N5 - 0.416*L1_N9 - 0.0941*L1_N11 - 0.0859*L1_N12 - 0.354*L1_N13 - 0.00367
    return 1 if score > 0 else 0
