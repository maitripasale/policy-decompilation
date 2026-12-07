def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 4. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    # hidden layer 1: 2 switching neuron(s)
    L1_N2 = max(0.0, 0.091*position + 13*velocity + 0.0061)
    L1_N10 = max(0.0, 0.00996*position - 13.9*velocity + 0.0623)
    # hidden layer 2: 2 switching neuron(s)
    L2_N30 = max(0.0, 0.0766*position + 1.96*velocity - 0.0314*L1_N2 - 0.0171*L1_N10 - 0.394)
    L2_N31 = max(0.0, 0.0626*position + 1.45*velocity + 0.0991*L1_N2 + 0.015*L1_N10 - 0.373)
    logit_0 = -0.181*position + 10.8*velocity - 0.696*L1_N2 + 0.845*L1_N10 - 0.00499*L2_N30 + 0.0841*L2_N31 - 47.2
    logit_1 = -0.186*position + 10.6*velocity - 0.674*L1_N2 + 0.831*L1_N10 - 0.114*L2_N30 + 0.145*L2_N31 - 47.2
    logit_2 = -0.177*position + 10.8*velocity - 0.662*L1_N2 + 0.845*L1_N10 + 0.101*L2_N30 - 0.0324*L2_N31 - 47.2
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
