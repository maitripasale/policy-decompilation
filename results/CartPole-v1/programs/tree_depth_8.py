def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    if pole_omega <= -0.03582:
        if pole_omega <= -0.05181:
            return 0
        else:
            if pole_theta <= 0.00229:
                return 0
            else:
                return 1
    else:
        if pole_omega <= 0.08499:
            if pole_theta <= -0.00132:
                if pole_omega <= 0.01827:
                    if cart_v <= 0.03306:
                        return 0
                    else:
                        return 1
                else:
                    if pole_theta <= -0.00386:
                        if cart_v <= -0.04866:
                            return 0
                        else:
                            return 1
                    else:
                        if pole_omega <= 0.05521:
                            return 0
                        else:
                            return 1
            else:
                if pole_omega <= 0.01267:
                    if pole_theta <= 0.002:
                        if pole_omega <= -0.02028:
                            return 0
                        else:
                            if pole_theta <= 0.00023:
                                return 0
                            else:
                                return 1
                    else:
                        if cart_v <= -0.09305:
                            return 0
                        else:
                            if pole_theta <= 0.00374:
                                return 1
                            else:
                                return 1
                else:
                    return 1
        else:
            if pole_omega <= 0.1015:
                if pole_theta <= -0.00417:
                    return 0
                else:
                    return 1
            else:
                return 1