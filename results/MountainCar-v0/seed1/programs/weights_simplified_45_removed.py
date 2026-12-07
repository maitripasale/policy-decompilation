def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    logit_0 = 0.0698*position + 0.205*velocity - 7.26
    logit_1 = 0.0659*position + 0.116*velocity - 7.26
    logit_2 = 0.0641*position - 0.132*velocity - 7.26
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
