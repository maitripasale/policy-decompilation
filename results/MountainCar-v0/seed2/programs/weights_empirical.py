def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 2. Exact full-precision coefficients.
    """
    position, velocity = obs
    # hidden layer 1: 2 switching neuron(s)
    L1_N2 = max(0.0, 0.0909578800201416*position + 13.024036407470703*velocity + 0.006096869707107544)
    L1_N10 = max(0.0, 0.009955593384802341*position - 13.877124786376953*velocity + 0.06229119375348091)
    logit_0 = -0.1813513890531936*position + 10.832632690111904*velocity - 0.6959912796674628*L1_N2 + 0.8448661327539552*L1_N10 - 47.22768260995157
    logit_1 = -0.1863319971654479*position + 10.647014897159934*velocity - 0.6741106370189812*L1_N2 + 0.8311664717220214*L1_N10 - 47.2297147602371
    logit_2 = -0.1766182549675876*position + 10.771607111296968*velocity - 0.662279181666574*L1_N2 + 0.8447793418798686*L1_N10 - 47.22939418729763
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
