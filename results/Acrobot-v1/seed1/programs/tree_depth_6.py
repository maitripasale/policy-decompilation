def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    cos_a1, sin_a1, cos_a2, sin_a2, vel_a1, vel_a2 = obs
    if vel_a1 <= 0.10354:
        if vel_a2 <= -0.12867:
            if cos_a1 <= 0.27809:
                if sin_a2 <= -0.70331:
                    return 0
                else:
                    return 0
            else:
                if sin_a2 <= 0.02614:
                    if sin_a2 <= -0.63272:
                        return 2
                    else:
                        if vel_a2 <= -1.03321:
                            return 0
                        else:
                            return 2
                else:
                    return 0
        else:
            if sin_a2 <= 0.69909:
                if sin_a1 <= -0.99393:
                    if vel_a1 <= -1.39059:
                        return 2
                    else:
                        return 0
                else:
                    if cos_a2 <= -0.98033:
                        if vel_a2 <= 2.36092:
                            return 1
                        else:
                            return 2
                    else:
                        if vel_a1 <= -0.18567:
                            return 2
                        else:
                            return 2
            else:
                if vel_a1 <= -1.46061:
                    if vel_a2 <= 2.94782:
                        if cos_a2 <= -0.03016:
                            return 0
                        else:
                            return 2
                    else:
                        return 2
                else:
                    if cos_a1 <= 0.86732:
                        if cos_a1 <= 0.62305:
                            return 0
                        else:
                            return 0
                    else:
                        return 2
    else:
        if sin_a2 <= -0.60777:
            if vel_a2 <= -1.61797:
                return 0
            else:
                if cos_a2 <= -0.3627:
                    return 0
                else:
                    return 2
        else:
            return 0