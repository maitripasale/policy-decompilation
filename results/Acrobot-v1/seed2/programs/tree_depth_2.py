def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    if vel_a1 <= 0.11251:
        if vel_a2 <= -0.32528:
            return 0
        else:
            return 2
    else:
        if vel_a2 <= 1.70089:
            return 0
        else:
            return 0