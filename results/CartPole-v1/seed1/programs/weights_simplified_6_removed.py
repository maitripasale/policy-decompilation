def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 18. Coefficients rounded to 3 significant digits.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 10 switching neuron(s)
    L1_N1 = max(0.0, 0.444*cart_x - 0.268*cart_v + 0.597*pole_theta + 0.306*pole_omega + 0.21)
    L1_N3 = max(0.0, -0.575*cart_x - 0.307*cart_v - 0.615*pole_theta - 0.979*pole_omega + 0.223)
    L1_N6 = max(0.0, 0.681*cart_x + 0.0773*cart_v - 0.823*pole_theta - 0.325*pole_omega - 0.088)
    L1_N8 = max(0.0, 0.162*cart_x - 0.275*cart_v - 0.619*pole_theta - 0.65*pole_omega + 0.167)
    L1_N9 = max(0.0, -0.441*cart_x + 0.187*cart_v - 0.189*pole_theta + 0.76*pole_omega - 0.235)
    L1_N11 = max(0.0, -0.0449*cart_x + 0.341*cart_v + 0.691*pole_theta + 1.19*pole_omega + 0.311)
    L1_N12 = max(0.0, -0.578*cart_x + 0.982*cart_v + 0.308*pole_theta + 0.114*pole_omega + 0.199)
    L1_N13 = max(0.0, 0.424*cart_x + 0.436*cart_v - 0.214*pole_theta + 0.274*pole_omega - 0.00122)
    L1_N14 = max(0.0, -0.0853*cart_x + 0.263*cart_v + 0.331*pole_theta + 0.715*pole_omega + 0.209)
    L1_N15 = max(0.0, -0.173*cart_x - 0.0783*cart_v + 0.909*pole_theta + 1.01*pole_omega + 0.357)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, 0.0409*cart_x - 0.0941*cart_v + 0.611*pole_theta + 1.78*pole_omega + 0.0851*L1_N1 - 0.0351*L1_N3 + 0.443*L1_N6 - 0.866*L1_N8 + 0.657*L1_N9 + 0.0379*L1_N11 + 0.115*L1_N12 + 0.32*L1_N13 + 0.456*L1_N14 - 0.136*L1_N15 - 0.149)
    L2_N1 = max(0.0, 0.128*cart_x + 0.618*cart_v + 2.19*pole_theta + 1.31*pole_omega + 0.516*L1_N1 - 0.407*L1_N3 - 0.0587*L1_N6 - 0.766*L1_N8 + 0.0705*L1_N9 + 0.809*L1_N11 + 0.251*L1_N12 + 0.163*L1_N13 + 0.486*L1_N14 + 0.478*L1_N15 + 0.172)
    L2_N2 = max(0.0, 0.0557*cart_x + 0.424*cart_v + 0.661*pole_theta + 1.32*pole_omega + 0.332*L1_N1 - 0.85*L1_N3 - 0.0978*L1_N6 - 0.31*L1_N8 + 0.438*L1_N9 + 0.655*L1_N11 + 0.461*L1_N12 - 0.56*L1_N13 + 0.735*L1_N14 + 0.587*L1_N15 + 0.32)
    L2_N3 = max(0.0, 0.0493*cart_x + 0.392*cart_v + 0.243*pole_theta - 0.508*pole_omega - 0.439*L1_N1 - 0.318*L1_N3 - 0.724*L1_N6 - 0.523*L1_N8 + 0.111*L1_N9 - 0.349*L1_N11 - 0.351*L1_N12 + 0.163*L1_N13 + 0.373*L1_N14 - 0.43*L1_N15 + 0.146)
    L2_N4 = max(0.0, 0.00404*cart_x - 0.901*cart_v - 1.8*pole_theta - 2.91*pole_omega + 0.179*L1_N1 + 0.891*L1_N3 + 0.564*L1_N6 + 0.368*L1_N8 - 0.45*L1_N9 - 0.324*L1_N11 - 0.719*L1_N12 - 0.0809*L1_N13 - 0.014*L1_N14 - 0.00133*L1_N15 + 0.706)
    L2_N5 = max(0.0, 0.171*cart_x + 0.877*cart_v + 1.8*pole_theta + 1.68*pole_omega - 0.489*L1_N1 - 0.501*L1_N3 + 0.643*L1_N6 - 0.0585*L1_N8 + 0.0548*L1_N9 + 0.221*L1_N11 + 0.157*L1_N12 - 0.0198*L1_N13 + 0.616*L1_N14 + 0.771*L1_N15 + 0.225)
    L2_N6 = max(0.0, -0.0205*cart_x - 0.617*cart_v - 1.44*pole_theta - 2.68*pole_omega + 0.0862*L1_N1 + 0.646*L1_N3 + 0.425*L1_N6 + 0.454*L1_N8 + 0.187*L1_N9 - 1.21*L1_N11 + 0.168*L1_N12 + 0.159*L1_N13 - 0.819*L1_N14 + 0.195*L1_N15 + 1.21)
    L2_N7 = max(0.0, 0.0592*cart_x + 0.114*cart_v + 0.708*pole_theta + 1.54*pole_omega - 0.0594*L1_N1 - 0.058*L1_N3 - 0.473*L1_N6 - 0.124*L1_N8 + 0.0894*L1_N9 + 0.428*L1_N11 + 0.495*L1_N12 + 0.839*L1_N13 + 0.706*L1_N14 + 1*L1_N15 + 0.0194)
    score = 0.327*L2_N0 + 0.963*L2_N1 + 1.2*L2_N2 + 0.00613*L2_N3 - 1.3*L2_N4 + 0.633*L2_N5 - 1.28*L2_N6 + 0.715*L2_N7 + 0.0316
    return 1 if score > 0 else 0
