def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 9. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 7 switching neuron(s)
    L1_N1 = max(0.0, 0.444*cart_x - 0.268*cart_v + 0.597*pole_theta + 0.306*pole_omega + 0.21)
    L1_N3 = max(0.0, -0.575*cart_x - 0.307*cart_v - 0.615*pole_theta - 0.979*pole_omega + 0.223)
    L1_N6 = max(0.0, 0.681*cart_x + 0.0773*cart_v - 0.823*pole_theta - 0.325*pole_omega - 0.088)
    L1_N8 = max(0.0, 0.162*cart_x - 0.275*cart_v - 0.619*pole_theta - 0.65*pole_omega + 0.167)
    L1_N9 = max(0.0, -0.441*cart_x + 0.187*cart_v - 0.189*pole_theta + 0.76*pole_omega - 0.235)
    L1_N12 = max(0.0, -0.578*cart_x + 0.982*cart_v + 0.308*pole_theta + 0.114*pole_omega + 0.199)
    L1_N13 = max(0.0, 0.424*cart_x + 0.436*cart_v - 0.214*pole_theta + 0.274*pole_omega - 0.00122)
    # hidden layer 2: 2 switching neuron(s)
    L2_N0 = max(0.0, 0.0239*cart_x + 0.0495*cart_v + 0.664*pole_theta + 2.01*pole_omega + 0.0851*L1_N1 - 0.0351*L1_N3 + 0.443*L1_N6 - 0.866*L1_N8 + 0.657*L1_N9 + 0.115*L1_N12 + 0.32*L1_N13 - 0.0905)
    L2_N7 = max(0.0, -0.194*cart_x + 0.367*cart_v + 2.15*pole_theta + 3.57*pole_omega - 0.0594*L1_N1 - 0.058*L1_N3 - 0.473*L1_N6 - 0.124*L1_N8 + 0.0894*L1_N9 + 0.495*L1_N12 + 0.839*L1_N13 + 0.658)
    score = -0.327*cart_x + 5.5*cart_v + 13*pole_theta + 18.9*pole_omega + 0.243*L1_N1 - 3.71*L1_N3 - 1.04*L1_N6 - 2.2*L1_N8 + 0.972*L1_N9 + 1.61*L1_N12 - 0.626*L1_N13 + 0.327*L2_N0 + 0.715*L2_N7 + 0.486
    return 1 if score > 0 else 0
