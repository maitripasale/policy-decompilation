def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    if pole_omega <= -0.03582:
        if pole_omega <= -0.05181:
            return 0
        else:
            return 0
    else:
        if pole_omega <= 0.08499:
            return 1
        else:
            return 1