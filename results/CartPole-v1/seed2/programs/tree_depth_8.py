def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    if pole_omega <= 0.02624:
        if pole_omega <= -0.06719:
            if pole_omega <= -0.1207:
                return 0
            else:
                if pole_theta <= 0.002:
                    return 0
                else:
                    if cart_v <= 0.0948:
                        return 0
                    else:
                        return 1
        else:
            if pole_theta <= 0.00088:
                if pole_theta <= -0.00116:
                    if pole_omega <= -0.00122:
                        return 0
                    else:
                        if pole_theta <= -0.00199:
                            if cart_x <= -0.02847:
                                return 0
                            else:
                                return 1
                        else:
                            return 0
                else:
                    if pole_omega <= -0.01353:
                        return 0
                    else:
                        return 1
            else:
                if pole_theta <= 0.00265:
                    if pole_omega <= -0.02236:
                        if pole_omega <= -0.05945:
                            return 0
                        else:
                            return 0
                    else:
                        return 1
                else:
                    if pole_omega <= -0.02709:
                        if cart_v <= -0.00221:
                            return 0
                        else:
                            if cart_x <= -0.53306:
                                return 0
                            else:
                                if pole_theta <= 0.00407:
                                    return 1
                                else:
                                    return 1
                    else:
                        return 1
    else:
        if pole_omega <= 0.09829:
            if pole_theta <= -0.00183:
                if cart_x <= -0.00688:
                    return 0
                else:
                    return 1
            else:
                return 1
        else:
            return 1