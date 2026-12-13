def exact_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 24. Exact full-precision coefficients.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 16 switching neuron(s)
    L1_N0 = max(0.0, -0.35429060459136963*cart_x - 0.21973669528961182*cart_v - 0.05472741648554802*pole_theta + 0.03943001851439476*pole_omega - 0.28280723094940186)
    L1_N1 = max(0.0, -0.3782024085521698*cart_x - 0.24423395097255707*cart_v - 1.4583276510238647*pole_theta + 0.557070791721344*pole_omega + 0.18167388439178467)
    L1_N2 = max(0.0, 0.2947732210159302*cart_x + 0.7403432130813599*cart_v + 1.2852509021759033*pole_theta + 0.4839931130409241*pole_omega + 0.24001796543598175)
    L1_N3 = max(0.0, 0.09802377969026566*cart_x + 0.026882175356149673*cart_v - 0.43903064727783203*pole_theta - 0.297526478767395*pole_omega - 0.08153611421585083)
    L1_N4 = max(0.0, -0.1501227766275406*cart_x - 0.4161442816257477*cart_v - 1.4123166799545288*pole_theta - 1.1547276973724365*pole_omega + 0.36827903985977173)
    L1_N5 = max(0.0, 0.03978779539465904*cart_x + 0.028503617271780968*cart_v - 0.7767054438591003*pole_theta - 1.1314915418624878*pole_omega + 0.3277052044868469)
    L1_N6 = max(0.0, 0.5317016839981079*cart_x + 0.2780868113040924*cart_v + 1.1868058443069458*pole_theta + 0.9139704704284668*pole_omega + 0.39103183150291443)
    L1_N7 = max(0.0, -0.12166719883680344*cart_x + 0.01605314575135708*cart_v - 0.9198615550994873*pole_theta - 0.657691478729248*pole_omega + 0.2774449586868286)
    L1_N8 = max(0.0, -0.5736358165740967*cart_x - 0.09306742995977402*cart_v + 0.316925585269928*pole_theta - 0.10789526998996735*pole_omega - 0.22624944150447845)
    L1_N9 = max(0.0, -0.3137223422527313*cart_x - 0.37104037404060364*cart_v - 1.2755168676376343*pole_theta - 0.8725466728210449*pole_omega + 0.39473244547843933)
    L1_N10 = max(0.0, -0.2923699617385864*cart_x - 0.11622250080108643*cart_v - 0.3701287508010864*pole_theta + 0.09790217131376266*pole_omega - 0.3346533179283142)
    L1_N11 = max(0.0, 0.49824777245521545*cart_x - 0.989933967590332*cart_v - 0.5224508047103882*pole_theta - 0.5978920459747314*pole_omega + 0.04943894222378731)
    L1_N12 = max(0.0, -0.1786644607782364*cart_x - 0.17384029924869537*cart_v - 0.9503239393234253*pole_theta - 0.48316243290901184*pole_omega + 0.24796351790428162)
    L1_N13 = max(0.0, -0.25102806091308594*cart_x - 0.01453471090644598*cart_v - 0.039010193198919296*pole_theta - 0.6117978096008301*pole_omega + 0.24343937635421753)
    L1_N14 = max(0.0, -0.2898270785808563*cart_x + 0.2185775488615036*cart_v + 1.0310204029083252*pole_theta + 0.966184675693512*pole_omega + 0.38314923644065857)
    L1_N15 = max(0.0, -0.5155957937240601*cart_x + 0.30058303475379944*cart_v + 1.3542311191558838*pole_theta + 0.31607094407081604*pole_omega + 0.1436476856470108)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, 0.47199416160583496*L1_N0 - 0.11429775506258011*L1_N1 - 0.6685867309570312*L1_N2 - 0.10723381489515305*L1_N3 + 0.6483190059661865*L1_N4 + 1.077690601348877*L1_N5 - 0.5080130696296692*L1_N6 + 0.5215513706207275*L1_N7 - 0.1744682937860489*L1_N8 + 0.5004073977470398*L1_N9 - 0.4842160940170288*L1_N10 + 0.2221110612154007*L1_N11 + 0.8377588391304016*L1_N12 + 0.2857176959514618*L1_N13 + 0.15940336883068085*L1_N14 - 0.5902385711669922*L1_N15 + 0.36818841099739075)
    L2_N1 = max(0.0, -0.4853007197380066*L1_N0 + 0.009037736803293228*L1_N1 + 0.007480576168745756*L1_N2 - 0.04737791791558266*L1_N3 + 0.9639361500740051*L1_N4 + 0.8530259132385254*L1_N5 - 0.32314446568489075*L1_N6 + 0.34923943877220154*L1_N7 - 0.2649615406990051*L1_N8 + 0.3027949035167694*L1_N9 - 0.29463082551956177*L1_N10 + 0.9679402112960815*L1_N11 - 0.3547087013721466*L1_N12 + 0.44468578696250916*L1_N13 - 0.17981447279453278*L1_N14 - 0.4256958067417145*L1_N15 + 0.3524772822856903)
    L2_N2 = max(0.0, -0.1278492510318756*L1_N0 - 0.050555747002363205*L1_N1 + 0.574004054069519*L1_N2 - 0.8434820771217346*L1_N3 - 0.9664444327354431*L1_N4 + 0.05879239737987518*L1_N5 + 0.8561832904815674*L1_N6 + 0.10947491228580475*L1_N7 + 0.4157435894012451*L1_N8 + 0.13021129369735718*L1_N9 - 0.05543956533074379*L1_N10 - 0.5616206526756287*L1_N11 - 0.4167506992816925*L1_N12 + 0.00620204396545887*L1_N13 + 0.4668262302875519*L1_N14 + 0.5728276968002319*L1_N15 + 0.3649141490459442)
    L2_N3 = max(0.0, -0.32061007618904114*L1_N0 - 0.43586674332618713*L1_N1 + 0.01815382018685341*L1_N2 + 0.275054007768631*L1_N3 - 0.10942322015762329*L1_N4 - 0.24748072028160095*L1_N5 + 0.8135722875595093*L1_N6 + 0.5528033375740051*L1_N7 - 0.08263792842626572*L1_N8 - 0.3565714657306671*L1_N9 + 0.35858672857284546*L1_N10 - 0.6893205642700195*L1_N11 - 0.5693614482879639*L1_N12 + 0.2647765874862671*L1_N13 + 0.8741998672485352*L1_N14 + 0.5267195105552673*L1_N15 + 0.07977711409330368)
    L2_N4 = max(0.0, 0.5362439751625061*L1_N0 + 0.2357769012451172*L1_N1 + 1.085935115814209*L1_N2 + 0.26470258831977844*L1_N3 - 0.028094112873077393*L1_N4 - 0.11019840836524963*L1_N5 + 1.0926865339279175*L1_N6 - 0.16032403707504272*L1_N7 + 0.21796885132789612*L1_N8 - 0.40451186895370483*L1_N9 - 0.4023284316062927*L1_N10 - 0.7004550099372864*L1_N11 - 0.3784392774105072*L1_N12 + 0.12272638827562332*L1_N13 + 0.4601207673549652*L1_N14 + 0.39949488639831543*L1_N15 + 0.11391565203666687)
    L2_N5 = max(0.0, 0.6353198289871216*L1_N0 - 0.6232220530509949*L1_N1 + 0.7421881556510925*L1_N2 - 0.5098612904548645*L1_N3 - 0.28935736417770386*L1_N4 + 0.05905313417315483*L1_N5 + 0.4709818661212921*L1_N6 + 0.15197409689426422*L1_N7 - 0.7738391757011414*L1_N8 - 0.3148746192455292*L1_N9 + 0.34168747067451477*L1_N10 - 0.34909307956695557*L1_N11 - 0.4945450723171234*L1_N12 - 0.02037324197590351*L1_N13 + 0.36128613352775574*L1_N14 + 0.5611477494239807*L1_N15 + 0.24980135262012482)
    L2_N6 = max(0.0, -0.47751960158348083*L1_N0 - 0.7202073931694031*L1_N1 + 0.5923070907592773*L1_N2 + 0.0665418729186058*L1_N3 - 0.7341102361679077*L1_N4 + 0.22119952738285065*L1_N5 + 0.9174432754516602*L1_N6 - 0.40574920177459717*L1_N7 - 0.4285826086997986*L1_N8 - 0.6393450498580933*L1_N9 - 0.36391735076904297*L1_N10 - 0.01465400867164135*L1_N11 + 0.2765449285507202*L1_N12 + 0.23449237644672394*L1_N13 + 0.7550668716430664*L1_N14 + 0.599365234375*L1_N15 + 0.2557825744152069)
    L2_N7 = max(0.0, 0.17289400100708008*L1_N0 - 0.07342492043972015*L1_N1 - 0.09925857186317444*L1_N2 + 0.4085008502006531*L1_N3 - 0.05339948087930679*L1_N4 + 0.5114725828170776*L1_N5 + 0.14467398822307587*L1_N6 + 1.0440101623535156*L1_N7 - 0.2734699845314026*L1_N8 + 0.5728411078453064*L1_N9 - 0.07425973564386368*L1_N10 + 0.7639089822769165*L1_N11 + 0.5648815631866455*L1_N12 + 0.48236656188964844*L1_N13 - 0.6208120584487915*L1_N14 - 0.01616780273616314*L1_N15 + 0.26619940996170044)
    score = -0.83566814661026*L2_N0 - 0.8967177271842957*L2_N1 + 1.365495204925537*L2_N2 + 0.9378179609775543*L2_N3 + 1.0932559967041016*L2_N4 + 1.085117757320404*L2_N5 + 1.2610318660736084*L2_N6 - 0.5675639510154724*L2_N7 - 0.2741480618715286
    return 1 if score > 0 else 0


def decompiled_policy(obs):
    """
    Certified rules: in 54 region(s) the network is proven to
    always choose the returned action. Elsewhere, exact_policy (the
    network's exact formula) decides. Exact on the whole input box.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    if pole_omega <= -0.00868:
        if cart_v <= 0.173:
            if cart_x <= 0.0:
                if cart_x <= -0.227:
                    if pole_theta <= 0.00642:
                        if cart_x <= -0.396:
                            if cart_x <= -0.509:
                                return exact_policy(obs)
                            else:
                                if pole_omega <= -0.18:
                                    return 0  # push_left
                                else:
                                    if pole_omega <= -0.152:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                        else:
                            if pole_omega <= -0.245:
                                return 0  # push_left
                            else:
                                if pole_omega <= -0.165:
                                    return 0  # push_left
                                else:
                                    return exact_policy(obs)
                    else:
                        if pole_theta <= 0.0144:
                            if cart_x <= -0.518:
                                return exact_policy(obs)
                            else:
                                if pole_omega <= -0.137:
                                    return 0  # push_left
                                else:
                                    return exact_policy(obs)
                        else:
                            return exact_policy(obs)
                else:
                    if pole_theta <= 0.00408:
                        if pole_omega <= -0.216:
                            return 0  # push_left
                        else:
                            if cart_v <= 0.000588:
                                if pole_omega <= -0.11234:
                                    return 0  # push_left
                                else:
                                    if cart_v <= -0.0118:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= -0.060509999999999994:
                                            return 0  # push_left
                                        else:
                                            if pole_theta <= -0.00315:
                                                if pole_omega <= -0.034595:
                                                    return 0  # push_left
                                                else:
                                                    if cart_x <= -0.0964:
                                                        if pole_omega <= -0.0216375:
                                                            return 0  # push_left
                                                        else:
                                                            if pole_theta <= -0.10632500739097595:
                                                                return 0  # push_left
                                                            else:
                                                                if pole_omega <= -0.01515875:
                                                                    return 0  # push_left
                                                                else:
                                                                    return exact_policy(obs)
                                                    else:
                                                        return exact_policy(obs)
                                            else:
                                                if pole_omega <= -0.034595:
                                                    return 0  # push_left
                                                else:
                                                    if pole_omega <= -0.0176:
                                                        if pole_theta <= 0.000646:
                                                            if cart_x <= -0.0481:
                                                                if cart_x <= -0.13755:
                                                                    return 0  # push_left
                                                                else:
                                                                    return exact_policy(obs)
                                                            else:
                                                                return exact_policy(obs)
                                                        else:
                                                            return exact_policy(obs)
                                                    else:
                                                        return exact_policy(obs)
                            else:
                                if cart_v <= 0.052:
                                    if pole_omega <= -0.11234:
                                        return 0  # push_left
                                    else:
                                        if pole_omega <= -0.0338:
                                            if pole_omega <= -0.07307:
                                                return 0  # push_left
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                    else:
                        if pole_theta <= 0.00691:
                            if pole_omega <= -0.287:
                                return 0  # push_left
                            else:
                                if pole_omega <= -0.2:
                                    return 0  # push_left
                                else:
                                    if cart_v <= 0.000401:
                                        if pole_omega <= -0.10434:
                                            return 0  # push_left
                                        else:
                                            if cart_v <= -0.013:
                                                return exact_policy(obs)
                                            else:
                                                if pole_omega <= -0.056510000000000005:
                                                    return 0  # push_left
                                                else:
                                                    return exact_policy(obs)
                                    else:
                                        return exact_policy(obs)
                        else:
                            if pole_theta <= 0.00862:
                                if pole_omega <= -0.286:
                                    return 0  # push_left
                                else:
                                    if pole_omega <= -0.209:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                            else:
                                return exact_policy(obs)
            else:
                if cart_x <= 0.0499:
                    if pole_theta <= 0.00372:
                        if cart_v <= 0.0478:
                            if pole_omega <= -0.0515:
                                if pole_omega <= -0.0595:
                                    return exact_policy(obs)
                                else:
                                    if cart_v <= 0.0374:
                                        return exact_policy(obs)
                                    else:
                                        if pole_theta <= -0.00125:
                                            if pole_omega <= -0.0574:
                                                return 0  # push_left
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
                            else:
                                return exact_policy(obs)
                        else:
                            return exact_policy(obs)
                    else:
                        return exact_policy(obs)
                else:
                    if cart_x <= 0.0818:
                        if pole_theta <= 0.00365:
                            if cart_v <= 0.0521:
                                if pole_omega <= -0.0557:
                                    if pole_omega <= -1.7778501192092895:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                            else:
                                return exact_policy(obs)
                        else:
                            return exact_policy(obs)
                    else:
                        return exact_policy(obs)
        else:
            if pole_omega <= -0.328:
                if cart_v <= 0.247:
                    if cart_x <= 0.0373:
                        if cart_x <= 0.000747:
                            return exact_policy(obs)
                        else:
                            if pole_theta <= 0.00479:
                                return 0  # push_left
                            else:
                                return exact_policy(obs)
                    else:
                        return exact_policy(obs)
                else:
                    return exact_policy(obs)
            else:
                if cart_x <= -0.227:
                    if cart_v <= 0.216:
                        if pole_theta <= 0.00717:
                            if pole_omega <= -0.262:
                                return 0  # push_left
                            else:
                                return exact_policy(obs)
                        else:
                            return exact_policy(obs)
                    else:
                        return exact_policy(obs)
                else:
                    if pole_theta <= 0.0:
                        if pole_theta <= -0.00667:
                            return exact_policy(obs)
                        else:
                            if cart_x <= -0.00909:
                                if cart_v <= 0.193:
                                    if pole_omega <= -0.16834000000000002:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                            else:
                                return exact_policy(obs)
                    else:
                        if cart_x <= -0.0402:
                            if pole_omega <= -0.16834000000000002:
                                if pole_omega <= -0.311:
                                    if cart_v <= 0.196:
                                        if pole_theta <= 0.10475000739097595:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        return exact_policy(obs)
                                else:
                                    if cart_x <= -0.1336:
                                        if pole_omega <= -0.298:
                                            if cart_v <= 0.195:
                                                if pole_theta <= 0.10475000739097595:
                                                    return 0  # push_left
                                                else:
                                                    return exact_policy(obs)
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
                                    else:
                                        if cart_v <= 0.192:
                                            if pole_theta <= 0.00511:
                                                return 0  # push_left
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
                            else:
                                return exact_policy(obs)
                        else:
                            return exact_policy(obs)
    else:
        if cart_v <= -0.2:
            if pole_omega <= 0.303:
                if pole_theta <= 0.0:
                    if cart_x <= -0.0409:
                        if cart_x <= -0.17:
                            if cart_x <= -0.206:
                                return exact_policy(obs)
                            else:
                                if cart_v <= -0.222:
                                    return exact_policy(obs)
                                else:
                                    if pole_theta <= -0.00492:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= 0.14715999999999999:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                        else:
                            if cart_v <= -0.222:
                                return exact_policy(obs)
                            else:
                                if pole_theta <= -0.00479:
                                    if pole_theta <= -0.00706:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= 0.14715999999999999:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                                else:
                                    if pole_omega <= 0.14715999999999999:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                    else:
                        if cart_x <= 0.0285:
                            if pole_omega <= 0.283:
                                if cart_v <= -0.22:
                                    return exact_policy(obs)
                                else:
                                    if pole_theta <= -0.00694:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= 0.13715999999999998:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                            else:
                                return exact_policy(obs)
                        else:
                            return exact_policy(obs)
                else:
                    if cart_v <= -0.224:
                        return exact_policy(obs)
                    else:
                        if cart_x <= -0.153:
                            if pole_omega <= 0.14715999999999999:
                                return exact_policy(obs)
                            else:
                                if cart_x <= -0.207:
                                    return exact_policy(obs)
                                else:
                                    return 1  # push_right
                        else:
                            if pole_omega <= 0.272:
                                return exact_policy(obs)
                            else:
                                return 1  # push_right
            else:
                if pole_omega <= 0.365:
                    if cart_v <= -0.245:
                        return exact_policy(obs)
                    else:
                        if cart_x <= -0.233:
                            if pole_theta <= -0.00422:
                                return exact_policy(obs)
                            else:
                                if pole_theta <= 0.10264000739097595:
                                    return 1  # push_right
                                else:
                                    return exact_policy(obs)
                        else:
                            if pole_theta <= -0.00495:
                                return exact_policy(obs)
                            else:
                                return 1  # push_right
                else:
                    return exact_policy(obs)
        else:
            if cart_x <= -0.257:
                if pole_theta <= -0.00325:
                    if cart_x <= -0.444:
                        return exact_policy(obs)
                    else:
                        if pole_theta <= -0.00618:
                            return exact_policy(obs)
                        else:
                            if pole_omega <= 0.215:
                                return exact_policy(obs)
                            else:
                                return 1  # push_right
                else:
                    if cart_x <= -0.486:
                        return exact_policy(obs)
                    else:
                        if pole_omega <= 0.0797:
                            return exact_policy(obs)
                        else:
                            if pole_omega <= 0.156:
                                return exact_policy(obs)
                            else:
                                return 1  # push_right
            else:
                if pole_theta <= -0.0043:
                    if pole_theta <= -0.00823:
                        if pole_theta <= -0.0255:
                            return exact_policy(obs)
                        else:
                            if cart_x <= 0.0837:
                                if pole_omega <= 0.217:
                                    return exact_policy(obs)
                                else:
                                    return 1  # push_right
                            else:
                                return exact_policy(obs)
                    else:
                        if cart_x <= 0.0029:
                            if pole_omega <= 0.238:
                                if cart_v <= -0.0495:
                                    if pole_omega <= 0.221:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                                else:
                                    if pole_omega <= 0.11466:
                                        if cart_x <= -0.157:
                                            return exact_policy(obs)
                                        else:
                                            if pole_omega <= 0.052989999999999995:
                                                return exact_policy(obs)
                                            else:
                                                return 1  # push_right
                                    else:
                                        return 1  # push_right
                            else:
                                return 1  # push_right
                        else:
                            if pole_omega <= 0.231:
                                return exact_policy(obs)
                            else:
                                if cart_x <= 0.0444:
                                    return 1  # push_right
                                else:
                                    return exact_policy(obs)
                else:
                    if cart_x <= -0.0226:
                        if cart_v <= -0.0383:
                            if pole_omega <= 0.268:
                                if pole_omega <= 0.12966:
                                    return exact_policy(obs)
                                else:
                                    return 1  # push_right
                            else:
                                return 1  # push_right
                        else:
                            if pole_omega <= 0.00872:
                                return exact_policy(obs)
                            else:
                                if pole_omega <= 0.169:
                                    if pole_omega <= 0.08886000000000001:
                                        if pole_omega <= 0.04879000000000001:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                                    else:
                                        return 1  # push_right
                                else:
                                    return 1  # push_right
                    else:
                        if pole_omega <= 0.232:
                            if cart_x <= 0.0532:
                                if pole_omega <= 0.11166000000000001:
                                    return exact_policy(obs)
                                else:
                                    return 1  # push_right
                            else:
                                return exact_policy(obs)
                        else:
                            if cart_x <= 0.0357:
                                return 1  # push_right
                            else:
                                if cart_x <= 0.0493:
                                    return 1  # push_right
                                else:
                                    return exact_policy(obs)
