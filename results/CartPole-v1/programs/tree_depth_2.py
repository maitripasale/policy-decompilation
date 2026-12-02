def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    if pole_omega <= 0.00208:
        if pole_omega <= -0.05363:
            return 0
        else:
            return 0
    else:
        if pole_omega <= 0.09491:
            return 1
        else:
            return 1