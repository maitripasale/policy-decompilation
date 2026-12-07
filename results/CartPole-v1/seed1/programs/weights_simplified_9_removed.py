def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 15. Coefficients rounded to 3 significant digits.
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
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, 0.0239*cart_x + 0.0495*cart_v + 0.664*pole_theta + 2.01*pole_omega + 0.0851*L1_N1 - 0.0351*L1_N3 + 0.443*L1_N6 - 0.866*L1_N8 + 0.657*L1_N9 + 0.115*L1_N12 + 0.32*L1_N13 - 0.0905)
    L2_N1 = max(0.0, -0.0322*cart_x + 0.985*cart_v + 3.34*pole_theta + 3.1*pole_omega + 0.516*L1_N1 - 0.407*L1_N3 - 0.0587*L1_N6 - 0.766*L1_N8 + 0.0705*L1_N9 + 0.251*L1_N12 + 0.163*L1_N13 + 0.695)
    L2_N2 = max(0.0, -0.138*cart_x + 0.795*cart_v + 1.89*pole_theta + 3.21*pole_omega + 0.332*L1_N1 - 0.85*L1_N3 - 0.0978*L1_N6 - 0.31*L1_N8 + 0.438*L1_N9 + 0.461*L1_N12 - 0.56*L1_N13 + 0.886)
    L2_N3 = max(0.0, 0.107*cart_x + 0.404*cart_v - 0.266*pole_theta - 1.09*pole_omega - 0.439*L1_N1 - 0.318*L1_N3 - 0.724*L1_N6 - 0.523*L1_N8 + 0.111*L1_N9 - 0.351*L1_N12 + 0.163*L1_N13 - 0.038)
    L2_N4 = max(0.0, 0.02*cart_x - 1.02*cart_v - 2.03*pole_theta - 3.31*pole_omega + 0.179*L1_N1 + 0.891*L1_N3 + 0.564*L1_N6 + 0.368*L1_N8 - 0.45*L1_N9 - 0.719*L1_N12 - 0.0809*L1_N13 + 0.602)
    L2_N5 = max(0.0, -0.0241*cart_x + 1.05*cart_v + 2.85*pole_theta + 3.16*pole_omega - 0.489*L1_N1 - 0.501*L1_N3 + 0.643*L1_N6 - 0.0585*L1_N8 + 0.0548*L1_N9 + 0.157*L1_N12 - 0.0198*L1_N13 + 0.697)
    L2_N6 = max(0.0, 0.0701*cart_x - 1.26*cart_v - 2.38*pole_theta - 4.51*pole_omega + 0.0862*L1_N1 + 0.646*L1_N3 + 0.425*L1_N6 + 0.454*L1_N8 + 0.187*L1_N9 + 0.168*L1_N12 + 0.159*L1_N13 + 0.735)
    L2_N7 = max(0.0, -0.194*cart_x + 0.367*cart_v + 2.15*pole_theta + 3.57*pole_omega - 0.0594*L1_N1 - 0.058*L1_N3 - 0.473*L1_N6 - 0.124*L1_N8 + 0.0894*L1_N9 + 0.495*L1_N12 + 0.839*L1_N13 + 0.658)
    score = 0.327*L2_N0 + 0.963*L2_N1 + 1.2*L2_N2 + 0.00613*L2_N3 - 1.3*L2_N4 + 0.633*L2_N5 - 1.28*L2_N6 + 0.715*L2_N7 + 0.0316
    return 1 if score > 0 else 0
