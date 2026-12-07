def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    if pole_omega <= 0.00037:
        if pole_omega <= -0.02589:
            if pole_omega <= -0.07:
                return 0
            else:
                if cart_v <= 0.13456:
                    return 0
                else:
                    return 0
        else:
            if pole_theta <= 0.00197:
                if cart_v <= 0.00744:
                    return 0
                else:
                    return 0
            else:
                if cart_v <= -0.01773:
                    return 0
                else:
                    return 1
    else:
        if pole_omega <= 0.06888:
            if pole_theta <= -0.00166:
                if pole_omega <= 0.00833:
                    return 0
                else:
                    return 1
            else:
                if cart_v <= -0.09506:
                    return 1
                else:
                    return 1
        else:
            return 1