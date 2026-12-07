def decompiled_policy(obs):
    """
    Decompiled policy program extracted from neural policy weights.
    """
    position, velocity = obs
    if position <= -0.56446:
        if velocity <= 0.03355:
            if velocity <= 0.02255:
                if position <= -0.58251:
                    if velocity <= -0.05488:
                        if position <= -0.61975:
                            return 1
                        else:
                            return 0
                    else:
                        return 1
                else:
                    if velocity <= -0.00784:
                        if velocity <= -0.01536:
                            return 0
                        else:
                            if position <= -0.57487:
                                return 1
                            else:
                                return 0
                    else:
                        return 1
            else:
                if position <= -0.64757:
                    return 1
                else:
                    return 2
        else:
            return 2
    else:
        if velocity <= 0.00362:
            if position <= 0.09904:
                if position <= -0.56174:
                    if velocity <= 0.00025:
                        return 0
                    else:
                        return 1
                else:
                    return 0
            else:
                if velocity <= 0.00145:
                    return 0
                else:
                    return 2
        else:
            if position <= -0.36828:
                if velocity <= 0.01857:
                    if position <= -0.39143:
                        if velocity <= 0.01589:
                            if velocity <= 0.00443:
                                if position <= -0.49269:
                                    return 1
                                else:
                                    return 0
                            else:
                                return 1
                        else:
                            if position <= -0.47559:
                                return 1
                            else:
                                return 2
                    else:
                        if velocity <= 0.00763:
                            return 0
                        else:
                            return 1
                else:
                    return 2
            else:
                if velocity <= 0.00797:
                    if position <= -0.13446:
                        return 0
                    else:
                        if position <= -0.02018:
                            if velocity <= 0.00618:
                                return 0
                            else:
                                return 2
                        else:
                            return 2
                else:
                    return 2