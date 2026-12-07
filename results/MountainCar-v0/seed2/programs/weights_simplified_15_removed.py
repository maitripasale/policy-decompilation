def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 13. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 2 switching neuron(s)
    L1_N2 = max(0.0, 0.091*position + 13*velocity + 0.0061)
    L1_N10 = max(0.0, 0.00996*position - 13.9*velocity + 0.0623)
    # hidden layer 2: 11 switching neuron(s)
    L2_N6 = max(0.0, 0.0342*position + 0.751*velocity - 0.116*L1_N2 - 0.0408*L1_N10 - 0.35)
    L2_N8 = max(0.0, -0.0333*position - 0.435*velocity + 0.155*L1_N2 - 0.0872*L1_N10 - 0.515)
    L2_N11 = max(0.0, 0.0967*position + 0.187*velocity - 0.0212*L1_N2 - 0.0919*L1_N10 - 0.222)
    L2_N12 = max(0.0, -0.0636*position - 2.14*velocity + 0.0318*L1_N2 - 0.0869*L1_N10 - 0.289)
    L2_N17 = max(0.0, -0.08*position + 1.07*velocity - 0.0876*L1_N2 - 0.0723*L1_N10 - 0.324)
    L2_N19 = max(0.0, -0.0533*position + 0.466*velocity - 0.127*L1_N2 + 0.171*L1_N10 - 0.564)
    L2_N24 = max(0.0, 0.0144*position + 2.24*velocity + 0.0987*L1_N2 - 0.00449*L1_N10 - 0.321)
    L2_N25 = max(0.0, 0.0639*position + 2.92*velocity + 0.0476*L1_N2 - 0.0671*L1_N10 - 0.478)
    L2_N28 = max(0.0, 0.0463*position + 2.03*velocity + 0.139*L1_N2 - 0.109*L1_N10 - 0.689)
    L2_N30 = max(0.0, 0.0766*position + 1.96*velocity - 0.0314*L1_N2 - 0.0171*L1_N10 - 0.394)
    L2_N31 = max(0.0, 0.0626*position + 1.45*velocity + 0.0991*L1_N2 + 0.015*L1_N10 - 0.373)
    logit_0 = -0.181*position + 10.8*velocity - 0.696*L1_N2 + 0.845*L1_N10 - 0.134*L2_N6 - 0.026*L2_N8 + 0.0632*L2_N11 - 0.0865*L2_N12 + 0.0525*L2_N17 + 0.135*L2_N19 + 0.0759*L2_N24 - 0.0776*L2_N25 + 0.167*L2_N28 - 0.00499*L2_N30 + 0.0841*L2_N31 - 47.2
    logit_1 = -0.186*position + 10.6*velocity - 0.674*L1_N2 + 0.831*L1_N10 - 0.0206*L2_N6 + 0.0387*L2_N8 - 0.0208*L2_N11 + 0.0159*L2_N12 + 0.139*L2_N17 + 0.156*L2_N19 + 0.0603*L2_N24 + 0.123*L2_N25 + 0.0014*L2_N28 - 0.114*L2_N30 + 0.145*L2_N31 - 47.2
    logit_2 = -0.177*position + 10.8*velocity - 0.662*L1_N2 + 0.845*L1_N10 + 0.162*L2_N6 + 0.13*L2_N8 - 0.0207*L2_N11 - 0.156*L2_N12 + 0.109*L2_N17 + 0.0664*L2_N19 + 0.0166*L2_N24 - 0.0912*L2_N25 + 0.0309*L2_N28 + 0.101*L2_N30 - 0.0324*L2_N31 - 47.2
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
