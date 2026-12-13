def decompiled_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 3. Exact full-precision coefficients.
    """
    position, velocity = obs
    # hidden layer 1: 3 switching neuron(s)
    L1_N27 = max(0.0, -0.29224953055381775*position + 22.752870559692383*velocity - 0.016773367300629616)
    L1_N28 = max(0.0, -0.10102739185094833*position + 9.072935104370117*velocity + 0.5511720180511475)
    L1_N29 = max(0.0, 0.2903742492198944*position + 16.384788513183594*velocity + 0.5961556434631348)
    logit_0 = 1.0682347738175582*position + 17.77367763460227*velocity + 2.17163910403885*L1_N27 - 2.2869230906167566*L1_N28 - 2.3645362975005524*L1_N29 - 46.381067013703166
    logit_1 = 1.0463784740018536*position + 18.27477770554018*velocity + 2.209108229071335*L1_N27 - 2.3330455949258133*L1_N28 - 2.366790087906611*L1_N29 - 46.410836725725716
    logit_2 = 1.0756053870016928*position + 18.65980342505243*velocity + 2.2170402747876246*L1_N27 - 2.321905852814269*L1_N28 - 2.3740140290034457*L1_N29 - 46.36478747402875
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))
