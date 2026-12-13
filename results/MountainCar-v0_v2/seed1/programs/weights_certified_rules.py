def exact_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 12. Exact full-precision coefficients.
    """
    position, velocity = obs
    # hidden layer 1: 10 switching neuron(s)
    L1_N0 = max(0.0, 0.4048289656639099*position - 4.458593368530273*velocity - 0.2749268114566803)
    L1_N14 = max(0.0, -0.6494554877281189*position + 4.897472381591797*velocity - 0.9554347991943359)
    L1_N16 = max(0.0, 0.38619452714920044*position - 7.414231300354004*velocity - 0.5070643424987793)
    L1_N18 = max(0.0, 0.5875934362411499*position - 2.2388181686401367*velocity - 0.2926190495491028)
    L1_N22 = max(0.0, -0.41390684247016907*position + 5.192333221435547*velocity - 0.7527772188186646)
    L1_N25 = max(0.0, -0.5247883200645447*position - 9.151299476623535*velocity + 0.824394941329956)
    L1_N27 = max(0.0, -0.29224953055381775*position + 22.752870559692383*velocity - 0.016773367300629616)
    L1_N28 = max(0.0, -0.10102739185094833*position + 9.072935104370117*velocity + 0.5511720180511475)
    L1_N29 = max(0.0, 0.2903742492198944*position + 16.384788513183594*velocity + 0.5961556434631348)
    L1_N30 = max(0.0, -0.3843504786491394*position + 5.509326457977295*velocity - 0.7014942765235901)
    # hidden layer 2: 2 switching neuron(s)
    L2_N25 = max(0.0, 1.4450399954897053*position - 6.829872271202412*velocity - 0.08382483571767807*L1_N0 + 0.06298279017210007*L1_N14 - 0.019976675510406494*L1_N16 - 0.1289576292037964*L1_N18 - 0.036018967628479004*L1_N22 - 0.0902121439576149*L1_N25 - 14.489920616149902*L1_N27 - 0.8478596806526184*L1_N28 - 0.11042507737874985*L1_N29 + 0.03047425113618374*L1_N30 - 0.8968249497341061)
    L2_N30 = max(0.0, -0.10045679575828398*position + 2.3761894474122656*velocity + 0.050800666213035583*L1_N0 + 0.15897513926029205*L1_N14 - 0.10762543231248856*L1_N16 - 0.1478283405303955*L1_N18 - 0.046118393540382385*L1_N22 + 0.010925990529358387*L1_N25 + 0.11649905890226364*L1_N27 + 0.15231464803218842*L1_N28 + 0.00500544672831893*L1_N29 - 0.1429561823606491*L1_N30 - 0.6275397440663563)
    logit_0 = -0.8494219464354762*position - 15.666569164786877*velocity + 0.09841549719138998*L1_N0 - 0.5455242561076835*L1_N14 + 0.6512914241927681*L1_N16 + 0.3707091839888106*L1_N18 + 0.10805154316275001*L1_N22 - 3.6541528211168615*L1_N25 + 2.17163910403885*L1_N27 - 2.2869230906167566*L1_N28 - 2.3645362975005524*L1_N29 + 0.07281412069996929*L1_N30 - 0.8677065372467041*L2_N25 + 0.07450725138187408*L2_N30 - 43.36860191312783
    logit_1 = -0.8936478070473347*position - 15.5555512320737*velocity + 0.11373947488190028*L1_N0 - 0.5569271157835661*L1_N14 + 0.7039633496175937*L1_N16 + 0.4035303110829678*L1_N18 + 0.13832095284330892*L1_N22 - 3.6967786950947783*L1_N25 + 2.209108229071335*L1_N27 - 2.3330455949258133*L1_N28 - 2.366790087906611*L1_N29 + 0.10109614492673158*L1_N30 - 0.8061917424201965*L2_N25 + 0.1041078120470047*L2_N30 - 43.363231070273216
    logit_2 = -0.8619273692281726*position - 15.12704323313265*velocity + 0.11440809184871759*L1_N0 - 0.5440295226284597*L1_N14 + 0.6792268283794546*L1_N16 + 0.3881878908873013*L1_N18 + 0.10036400232025056*L1_N22 - 3.6920272082114263*L1_N25 + 2.2170402747876246*L1_N27 - 2.321905852814269*L1_N28 - 2.3740140290034457*L1_N29 + 0.09569589381539534*L1_N30 - 0.6821023225784302*L2_N25 + 0.11745712161064148*L2_N30 - 43.3210989203267
    scores = [logit_0, logit_1, logit_2]
    return scores.index(max(scores))


def decompiled_policy(obs):
    """
    Certified rules: in 57 region(s) the network is proven to
    always choose the returned action. Elsewhere, exact_policy (the
    network's exact formula) decides. Exact on the whole input box.
    """
    position, velocity = obs
    if velocity <= 0.029:
        if velocity <= 0.0123:
            if velocity <= -0.02885000387430191:
                if position <= -0.266:
                    return 0  # push_left
                else:
                    if position <= 0.16700004172325134:
                        return 0  # push_left
                    else:
                        return exact_policy(obs)
            else:
                if velocity <= -0.008275001937150955:
                    return 0  # push_left
                else:
                    if velocity <= -0.00497:
                        return 0  # push_left
                    else:
                        if velocity <= -0.00243:
                            return 0  # push_left
                        else:
                            if velocity <= -3.84e-05:
                                return 0  # push_left
                            else:
                                if velocity <= 0.00878:
                                    if velocity <= 0.00124:
                                        return 0  # push_left
                                    else:
                                        if velocity <= 0.00501:
                                            if velocity <= 0.00194:
                                                return 0  # push_left
                                            else:
                                                if position <= -0.772:
                                                    if velocity <= 0.00276:
                                                        if position <= -0.9860000834465027:
                                                            if velocity <= 0.00249:
                                                                if position <= -1.2:
                                                                    return exact_policy(obs)
                                                                else:
                                                                    if position <= -1.0930000417232513:
                                                                        if position <= -1.1465000208616256:
                                                                            if position <= -1.1732500104308128:
                                                                                if velocity <= 0.002215:
                                                                                    return exact_policy(obs)
                                                                                else:
                                                                                    if velocity <= 0.0023525:
                                                                                        return exact_policy(obs)
                                                                                    else:
                                                                                        if position <= -1.1866250052154064:
                                                                                            if velocity <= 0.00242125:
                                                                                                return exact_policy(obs)
                                                                                            else:
                                                                                                return 2  # push_right
                                                                                        else:
                                                                                            return exact_policy(obs)
                                                                            else:
                                                                                return exact_policy(obs)
                                                                        else:
                                                                            return exact_policy(obs)
                                                                    else:
                                                                        return 0  # push_left
                                                            else:
                                                                return exact_policy(obs)
                                                        else:
                                                            return 0  # push_left
                                                    else:
                                                        if velocity <= 0.0038849999999999996:
                                                            if position <= -0.843:
                                                                if velocity <= 0.00324:
                                                                    if position <= -0.899:
                                                                        if position <= -0.917:
                                                                            if position <= -1.0585000834465026:
                                                                                return exact_policy(obs)
                                                                            else:
                                                                                if position <= -0.9877500417232513:
                                                                                    return exact_policy(obs)
                                                                                else:
                                                                                    if velocity <= 0.003:
                                                                                        if position <= -0.9523750208616257:
                                                                                            return exact_policy(obs)
                                                                                        else:
                                                                                            return 0  # push_left
                                                                                    else:
                                                                                        return exact_policy(obs)
                                                                        else:
                                                                            if position <= -0.908:
                                                                                return exact_policy(obs)
                                                                            else:
                                                                                if position <= -0.9035:
                                                                                    return exact_policy(obs)
                                                                                else:
                                                                                    return 0  # push_left
                                                                    else:
                                                                        return 0  # push_left
                                                                else:
                                                                    if velocity <= 0.00336:
                                                                        if velocity <= 0.0033:
                                                                            if velocity <= 0.00327:
                                                                                return exact_policy(obs)
                                                                            else:
                                                                                if position <= -1.0215000834465027:
                                                                                    return 2  # push_right
                                                                                else:
                                                                                    if position <= -0.9322500417232513:
                                                                                        return exact_policy(obs)
                                                                                    else:
                                                                                        if position <= -0.8876250208616256:
                                                                                            return exact_policy(obs)
                                                                                        else:
                                                                                            if velocity <= 0.0032849999999999997:
                                                                                                return 0  # push_left
                                                                                            else:
                                                                                                return exact_policy(obs)
                                                                        else:
                                                                            return exact_policy(obs)
                                                                    else:
                                                                        if velocity <= 0.0036225:
                                                                            if position <= -1.0215000834465027:
                                                                                return 2  # push_right
                                                                            else:
                                                                                if position <= -0.9322500417232513:
                                                                                    return 2  # push_right
                                                                                else:
                                                                                    return exact_policy(obs)
                                                                        else:
                                                                            return 2  # push_right
                                                            else:
                                                                if velocity <= 0.00343:
                                                                    return 0  # push_left
                                                                else:
                                                                    if velocity <= 0.0036574999999999997:
                                                                        if position <= -0.8075:
                                                                            return exact_policy(obs)
                                                                        else:
                                                                            if velocity <= 0.00354375:
                                                                                return 0  # push_left
                                                                            else:
                                                                                if position <= -0.78975:
                                                                                    return exact_policy(obs)
                                                                                else:
                                                                                    if position <= -0.780875:
                                                                                        return exact_policy(obs)
                                                                                    else:
                                                                                        return 0  # push_left
                                                                    else:
                                                                        if velocity <= 0.0037712499999999994:
                                                                            if velocity <= 0.003714375:
                                                                                return exact_policy(obs)
                                                                            else:
                                                                                if velocity <= 0.0037428124999999996:
                                                                                    return exact_policy(obs)
                                                                                else:
                                                                                    if velocity <= 0.0037570312499999995:
                                                                                        return exact_policy(obs)
                                                                                    else:
                                                                                        if position <= -0.8075:
                                                                                            return 2  # push_right
                                                                                        else:
                                                                                            return exact_policy(obs)
                                                                        else:
                                                                            return exact_policy(obs)
                                                        else:
                                                            return 2  # push_right
                                                else:
                                                    if velocity <= 0.003475:
                                                        return 0  # push_left
                                                    else:
                                                        if velocity <= 0.0037:
                                                            return 0  # push_left
                                                        else:
                                                            if position <= -0.7:
                                                                if velocity <= 0.00418:
                                                                    if velocity <= 0.00384:
                                                                        if position <= -0.731:
                                                                            if position <= -0.7515000000000001:
                                                                                return exact_policy(obs)
                                                                            else:
                                                                                if velocity <= 0.00377:
                                                                                    return 0  # push_left
                                                                                else:
                                                                                    return exact_policy(obs)
                                                                        else:
                                                                            return 0  # push_left
                                                                    else:
                                                                        if velocity <= 0.00415:
                                                                            if velocity <= 0.003995:
                                                                                return exact_policy(obs)
                                                                            else:
                                                                                if position <= -0.736:
                                                                                    return 2  # push_right
                                                                                else:
                                                                                    return exact_policy(obs)
                                                                        else:
                                                                            return 2  # push_right
                                                                else:
                                                                    return 2  # push_right
                                                            else:
                                                                if position <= -0.049999958276748635:
                                                                    if velocity <= 0.0043549999999999995:
                                                                        if position <= -0.3749999791383743:
                                                                            if position <= -0.5374999895691871:
                                                                                return exact_policy(obs)
                                                                            else:
                                                                                return 0  # push_left
                                                                        else:
                                                                            return 0  # push_left
                                                                    else:
                                                                        return exact_policy(obs)
                                                                else:
                                                                    return 0  # push_left
                                        else:
                                            if position <= -0.689:
                                                return 2  # push_right
                                            else:
                                                if position <= 0.0856:
                                                    if velocity <= 0.006895:
                                                        if position <= 0.000785:
                                                            if velocity <= 0.0059524999999999995:
                                                                return exact_policy(obs)
                                                            else:
                                                                if position <= -0.34410749999999996:
                                                                    return 2  # push_right
                                                                else:
                                                                    return exact_policy(obs)
                                                        else:
                                                            if velocity <= 0.00641:
                                                                return 0  # push_left
                                                            else:
                                                                return exact_policy(obs)
                                                    else:
                                                        return 2  # push_right
                                                else:
                                                    if velocity <= 0.00752:
                                                        if velocity <= 0.006265:
                                                            if position <= 0.34280004172325135:
                                                                return 0  # push_left
                                                            else:
                                                                return exact_policy(obs)
                                                        else:
                                                            if velocity <= 0.006892499999999999:
                                                                if velocity <= 0.0065787499999999995:
                                                                    return 0  # push_left
                                                                else:
                                                                    if velocity <= 0.00679:
                                                                        if position <= 0.34280004172325135:
                                                                            if position <= 0.21420002086162568:
                                                                                if position <= 0.14990001043081283:
                                                                                    if position <= 0.1177500052154064:
                                                                                        if position <= 0.10167500260770321:
                                                                                            return exact_policy(obs)
                                                                                        else:
                                                                                            return 0  # push_left
                                                                                    else:
                                                                                        return 0  # push_left
                                                                                else:
                                                                                    return 0  # push_left
                                                                            else:
                                                                                return 0  # push_left
                                                                        else:
                                                                            return exact_policy(obs)
                                                                    else:
                                                                        return exact_policy(obs)
                                                            else:
                                                                if position <= 0.202:
                                                                    if velocity <= 0.007206249999999999:
                                                                        return exact_policy(obs)
                                                                    else:
                                                                        if position <= 0.1438:
                                                                            return 2  # push_right
                                                                        else:
                                                                            if position <= 0.1729:
                                                                                return 2  # push_right
                                                                            else:
                                                                                return exact_policy(obs)
                                                                else:
                                                                    if velocity <= 0.007206249999999999:
                                                                        if position <= 0.4010000417232513:
                                                                            if velocity <= 0.007049374999999999:
                                                                                return 0  # push_left
                                                                            else:
                                                                                if position <= 0.30150002086162564:
                                                                                    if position <= 0.2517500104308128:
                                                                                        if position <= 0.2268750052154064:
                                                                                            return exact_policy(obs)
                                                                                        else:
                                                                                            return 0  # push_left
                                                                                    else:
                                                                                        return 0  # push_left
                                                                                else:
                                                                                    return 0  # push_left
                                                                        else:
                                                                            return exact_policy(obs)
                                                                    else:
                                                                        return exact_policy(obs)
                                                    else:
                                                        if position <= 0.155:
                                                            return 2  # push_right
                                                        else:
                                                            if position <= 0.24:
                                                                return 2  # push_right
                                                            else:
                                                                if position <= 0.282:
                                                                    if velocity <= 0.00815:
                                                                        if position <= 0.261:
                                                                            return 2  # push_right
                                                                        else:
                                                                            return exact_policy(obs)
                                                                    else:
                                                                        return 2  # push_right
                                                                else:
                                                                    return exact_policy(obs)
                                else:
                                    return 2  # push_right
        else:
            return 2  # push_right
    else:
        return 2  # push_right
