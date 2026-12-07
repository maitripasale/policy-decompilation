def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Coefficients rounded to 3 significant digits.
    """
    position, velocity = obs
    logit_0 = -0.173*position - 0.892*velocity - 47.2
    logit_1 = -0.178*position - 0.887*velocity - 47.2
    logit_2 = -0.168*position - 0.952*velocity - 47.2
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
