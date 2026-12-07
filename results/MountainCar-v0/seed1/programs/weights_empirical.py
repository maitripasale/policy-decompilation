def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 0. Exact full-precision coefficients.
    """
    position, velocity = obs
    logit_0 = 0.06978502418518298*position + 0.20491350534600639*velocity - 7.255132950041436
    logit_1 = 0.06593305104967007*position + 0.11561720290535787*velocity - 7.256268141989299
    logit_2 = 0.06409166557625706*position - 0.13238922605878584*velocity - 7.256721630722003
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
