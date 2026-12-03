def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    if pole_omega <= 0.00208:
        if pole_omega <= -0.05363:
            if pole_omega <= -0.06655:
                return 0
            else:
                if cart_v <= 0.52464:
                    return 0
                else:
                    return 1
        else:
            if cart_v <= 0.27452:
                if cart_v <= 0.14338:
                    return 0
                else:
                    if pole_omega <= -0.01454:
                        return 0
                    else:
                        return 1
            else:
                if cart_x <= 1.36943:
                    if pole_omega <= -0.0329:
                        if cart_v <= 0.41002:
                            return 0
                        else:
                            return 1
                    else:
                        return 1
                else:
                    return 0
    else:
        if pole_omega <= 0.09491:
            if cart_v <= -0.15767:
                if pole_theta <= 0.02879:
                    if cart_x <= 0.09915:
                        if pole_omega <= 0.04519:
                            return 0
                        else:
                            return 1
                    else:
                        return 0
                else:
                    if pole_omega <= 0.02274:
                        return 0
                    else:
                        return 1
            else:
                if cart_v <= 0.02418:
                    if pole_omega <= 0.03887:
                        if pole_theta <= 0.02127:
                            return 0
                        else:
                            return 1
                    else:
                        if cart_x <= 1.57016:
                            return 1
                        else:
                            return 0
                else:
                    return 1
        else:
            return 1