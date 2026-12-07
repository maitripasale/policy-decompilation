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
                    if pole_theta <= 0.00885:
                        return 0
                    else:
                        if cart_v <= 0.03623:
                            return 0
                        else:
                            if pole_omega <= -0.03304:
                                return 0
                            else:
                                return 1
                else:
                    if pole_theta <= 0.00399:
                        return 0
                    else:
                        return 1
        else:
            if pole_theta <= 0.00197:
                if cart_v <= 0.00744:
                    if pole_omega <= -0.00415:
                        return 0
                    else:
                        if pole_theta <= -0.00157:
                            return 0
                        else:
                            if cart_v <= -0.00835:
                                return 0
                            else:
                                return 1
                else:
                    if pole_omega <= -0.01208:
                        if pole_theta <= -0.00387:
                            return 0
                        else:
                            if pole_omega <= -0.02142:
                                return 0
                            else:
                                if cart_v <= 0.02953:
                                    return 0
                                else:
                                    return 1
                    else:
                        if pole_theta <= -0.00771:
                            return 0
                        else:
                            return 1
            else:
                if cart_v <= -0.01773:
                    if pole_omega <= -0.0045:
                        return 0
                    else:
                        if pole_theta <= 0.00526:
                            return 0
                        else:
                            return 1
                else:
                    if cart_v <= 0.02376:
                        if pole_omega <= -0.00922:
                            if pole_theta <= 0.00892:
                                return 0
                            else:
                                return 1
                        else:
                            return 1
                    else:
                        return 1
    else:
        if pole_omega <= 0.06888:
            if pole_theta <= -0.00166:
                if pole_omega <= 0.00833:
                    if cart_v <= -0.00578:
                        if pole_theta <= -0.00403:
                            return 0
                        else:
                            return 0
                    else:
                        return 1
                else:
                    if cart_v <= -0.03566:
                        if pole_omega <= 0.01804:
                            return 0
                        else:
                            if cart_v <= -0.09539:
                                if pole_omega <= 0.05452:
                                    return 0
                                else:
                                    return 0
                            else:
                                return 1
                    else:
                        if pole_omega <= 0.01324:
                            if pole_theta <= -0.01051:
                                return 0
                            else:
                                return 1
                        else:
                            return 1
            else:
                if cart_v <= -0.09506:
                    if pole_omega <= 0.04411:
                        return 0
                    else:
                        return 1
                else:
                    if pole_theta <= 0.00241:
                        if pole_omega <= 0.00357:
                            if cart_v <= -0.02519:
                                return 0
                            else:
                                return 1
                        else:
                            return 1
                    else:
                        return 1
        else:
            return 1