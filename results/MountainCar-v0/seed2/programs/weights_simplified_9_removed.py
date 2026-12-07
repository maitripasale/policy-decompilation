def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 19. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 6 switching neuron(s)
    L1_N2 = max(0.0, 0.091*position + 13*velocity + 0.0061)
    L1_N10 = max(0.0, 0.00996*position - 13.9*velocity + 0.0623)
    L1_N21 = max(0.0, 0.256*position + 2.75*velocity - 0.305)
    L1_N22 = max(0.0, 0.161*position + 2.28*velocity - 0.224)
    L1_N25 = max(0.0, 0.288*position + 5.06*velocity - 0.411)
    L1_N30 = max(0.0, 0.316*position - 9.2*velocity + 0.986)
    # hidden layer 2: 13 switching neuron(s)
    L2_N0 = max(0.0, -0.0136*position + 1.78*velocity - 0.154*L1_N2 + 0.0916*L1_N10 + 0.158*L1_N21 - 0.0111*L1_N22 + 0.0788*L1_N25 - 0.0976*L1_N30 - 0.269)
    L2_N2 = max(0.0, 0.0274*position - 1.98*velocity + 0.0145*L1_N2 - 0.1*L1_N10 - 0.039*L1_N21 + 0.0708*L1_N22 - 0.103*L1_N25 + 0.0668*L1_N30 - 0.448)
    L2_N6 = max(0.0, 0.0125*position + 1.38*velocity - 0.116*L1_N2 - 0.0408*L1_N10 + 0.1*L1_N21 + 0.11*L1_N22 + 0.0741*L1_N25 + 0.0689*L1_N30 - 0.418)
    L2_N8 = max(0.0, 0.00607*position - 1.58*velocity + 0.155*L1_N2 - 0.0872*L1_N10 + 0.0247*L1_N21 - 0.095*L1_N22 - 0.104*L1_N25 - 0.125*L1_N30 - 0.392)
    L2_N11 = max(0.0, 0.0508*position + 1.52*velocity - 0.0212*L1_N2 - 0.0919*L1_N10 + 0.00867*L1_N21 - 0.139*L1_N22 - 0.155*L1_N25 + 0.145*L1_N30 - 0.365)
    L2_N12 = max(0.0, -0.101*position - 1.06*velocity + 0.0318*L1_N2 - 0.0869*L1_N10 + 0.164*L1_N21 + 0.0916*L1_N22 + 0.0924*L1_N25 + 0.117*L1_N30 - 0.404)
    L2_N17 = max(0.0, -0.0553*position + 0.347*velocity - 0.0876*L1_N2 - 0.0723*L1_N10 + 0.117*L1_N21 - 0.14*L1_N22 - 0.149*L1_N25 - 0.0783*L1_N30 - 0.247)
    L2_N19 = max(0.0, -0.0157*position - 0.626*velocity - 0.127*L1_N2 + 0.171*L1_N10 + 0.0719*L1_N21 - 0.111*L1_N22 - 0.166*L1_N25 - 0.119*L1_N30 - 0.447)
    L2_N24 = max(0.0, -0.012*position + 3.01*velocity + 0.0987*L1_N2 - 0.00449*L1_N10 + 0.115*L1_N21 + 0.144*L1_N22 + 0.0629*L1_N25 + 0.0835*L1_N30 - 0.404)
    L2_N25 = max(0.0, 0.109*position + 1.61*velocity + 0.0476*L1_N2 - 0.0671*L1_N10 - 0.166*L1_N21 + 0.0855*L1_N22 + 0.118*L1_N25 - 0.142*L1_N30 - 0.338)
    L2_N28 = max(0.0, 0.0924*position + 0.689*velocity + 0.139*L1_N2 - 0.109*L1_N10 - 0.0817*L1_N21 + 0.154*L1_N22 - 0.03*L1_N25 - 0.146*L1_N30 - 0.546)
    L2_N30 = max(0.0, 0.122*position + 0.652*velocity - 0.0314*L1_N2 - 0.0171*L1_N10 - 0.142*L1_N21 - 0.125*L1_N22 + 0.0389*L1_N25 - 0.142*L1_N30 - 0.254)
    L2_N31 = max(0.0, 0.0811*position + 0.911*velocity + 0.0991*L1_N2 + 0.015*L1_N10 + 0.0908*L1_N21 - 0.0882*L1_N22 + 0.146*L1_N25 - 0.0583*L1_N30 - 0.316)
    logit_0 = 1.26*position - 31.2*velocity - 0.696*L1_N2 + 0.845*L1_N10 + 0.741*L1_N21 + 0.727*L1_N22 + 0.227*L1_N25 - 4.57*L1_N30 - 0.166*L2_N0 - 0.143*L2_N2 - 0.134*L2_N6 - 0.026*L2_N8 + 0.0632*L2_N11 - 0.0865*L2_N12 + 0.0525*L2_N17 + 0.135*L2_N19 + 0.0759*L2_N24 - 0.0776*L2_N25 + 0.167*L2_N28 - 0.00499*L2_N30 + 0.0841*L2_N31 - 42.7
    logit_1 = 1.27*position - 31.7*velocity - 0.674*L1_N2 + 0.831*L1_N10 + 0.805*L1_N21 + 0.796*L1_N22 + 0.316*L1_N25 - 4.6*L1_N30 + 0.0406*L2_N0 + 0.153*L2_N2 - 0.0206*L2_N6 + 0.0387*L2_N8 - 0.0208*L2_N11 + 0.0159*L2_N12 + 0.139*L2_N17 + 0.156*L2_N19 + 0.0603*L2_N24 + 0.123*L2_N25 + 0.0014*L2_N28 - 0.114*L2_N30 + 0.145*L2_N31 - 42.7
    logit_2 = 1.27*position - 31.3*velocity - 0.662*L1_N2 + 0.845*L1_N10 + 0.74*L1_N21 + 0.696*L1_N22 + 0.294*L1_N25 - 4.57*L1_N30 - 0.167*L2_N0 + 0.16*L2_N2 + 0.162*L2_N6 + 0.13*L2_N8 - 0.0207*L2_N11 - 0.156*L2_N12 + 0.109*L2_N17 + 0.0664*L2_N19 + 0.0166*L2_N24 - 0.0912*L2_N25 + 0.0309*L2_N28 + 0.101*L2_N30 - 0.0324*L2_N31 - 42.7
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
