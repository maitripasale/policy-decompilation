def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 6. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 5 switching neuron(s)
    L1_N3 = max(0.0, -0.575*cart_x - 0.307*cart_v - 0.615*pole_theta - 0.979*pole_omega + 0.223)
    L1_N6 = max(0.0, 0.681*cart_x + 0.0773*cart_v - 0.823*pole_theta - 0.325*pole_omega - 0.088)
    L1_N9 = max(0.0, -0.441*cart_x + 0.187*cart_v - 0.189*pole_theta + 0.76*pole_omega - 0.235)
    L1_N12 = max(0.0, -0.578*cart_x + 0.982*cart_v + 0.308*pole_theta + 0.114*pole_omega + 0.199)
    L1_N13 = max(0.0, 0.424*cart_x + 0.436*cart_v - 0.214*pole_theta + 0.274*pole_omega - 0.00122)
    # hidden layer 2: 1 switching neuron(s)
    L2_N0 = max(0.0, -0.0784*cart_x + 0.265*cart_v + 1.25*pole_theta + 2.6*pole_omega - 0.0351*L1_N3 + 0.443*L1_N6 + 0.657*L1_N9 + 0.115*L1_N12 + 0.32*L1_N13 - 0.217)
    score = -0.747*cart_x + 6.34*cart_v + 16*pole_theta + 23*pole_omega - 3.75*L1_N3 - 1.38*L1_N6 + 1.04*L1_N9 + 1.97*L1_N12 - 0.0263*L1_N13 + 0.327*L2_N0 + 0.616
    return 1 if score > 0 else 0
