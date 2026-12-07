def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if position <= -0.56446:
        if velocity <= 0.03355:
            return 1
        else:
            return 2
    else:
        if velocity <= 0.00362:
            return 0
        else:
            return 2