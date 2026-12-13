def exact_policy(obs):
    """
    Decompiled from the policy network's weights (ReLU folding).
    Kept neurons: 24. Exact full-precision coefficients.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    # hidden layer 1: 16 switching neuron(s)
    L1_N0 = max(0.0, -0.20768879354000092*cart_x - 0.21137960255146027*cart_v - 1.054182767868042*pole_theta - 0.5225521922111511*pole_omega + 0.28432950377464294)
    L1_N1 = max(0.0, -0.05754587799310684*cart_x - 0.2104959338903427*cart_v - 1.3657550811767578*pole_theta - 0.6085236668586731*pole_omega + 0.11961806565523148)
    L1_N2 = max(0.0, -0.08755838871002197*cart_x - 0.6393811106681824*cart_v - 0.9000229835510254*pole_theta - 1.075116515159607*pole_omega + 0.3240354061126709)
    L1_N3 = max(0.0, -0.6648152470588684*cart_x + 0.22958257794380188*cart_v + 0.4891505837440491*pole_theta - 0.2267475724220276*pole_omega - 0.1842348426580429)
    L1_N4 = max(0.0, -0.058984220027923584*cart_x - 0.34951844811439514*cart_v - 0.9026274681091309*pole_theta - 0.9514130353927612*pole_omega + 0.17233271896839142)
    L1_N5 = max(0.0, -0.02570958435535431*cart_x + 0.6235069632530212*cart_v + 0.18016807734966278*pole_theta + 0.10466061532497406*pole_omega - 0.3736989200115204)
    L1_N6 = max(0.0, 0.516282856464386*cart_x + 0.11551639437675476*cart_v + 0.8002901077270508*pole_theta - 0.04186459630727768*pole_omega + 0.004692974966019392)
    L1_N7 = max(0.0, 0.5298081636428833*cart_x - 0.027770167216658592*cart_v + 1.2383583784103394*pole_theta + 0.7569746375083923*pole_omega + 0.29385194182395935)
    L1_N8 = max(0.0, -0.10445940494537354*cart_x - 0.4516896605491638*cart_v + 0.8307892084121704*pole_theta + 0.1521979421377182*pole_omega + 0.4209213852882385)
    L1_N9 = max(0.0, 0.13312572240829468*cart_x - 0.33707407116889954*cart_v - 0.57917720079422*pole_theta - 0.7475799322128296*pole_omega + 0.16115425527095795)
    L1_N10 = max(0.0, 0.2860258221626282*cart_x + 0.07190349698066711*cart_v - 0.5644146800041199*pole_theta - 1.4058122634887695*pole_omega + 0.12630273401737213)
    L1_N11 = max(0.0, 0.346474289894104*cart_x - 0.45293134450912476*cart_v - 1.550458312034607*pole_theta - 0.5929855108261108*pole_omega + 0.1691400408744812)
    L1_N12 = max(0.0, 0.5281762480735779*cart_x + 0.2003980427980423*cart_v + 0.36035284399986267*pole_theta + 0.18771478533744812*pole_omega - 0.04323834180831909)
    L1_N13 = max(0.0, 0.8185699582099915*cart_x + 0.40409931540489197*cart_v + 0.5774784684181213*pole_theta + 0.3852650821208954*pole_omega + 0.18489867448806763)
    L1_N14 = max(0.0, -0.14187853038311005*cart_x + 0.03266383707523346*cart_v + 0.22811898589134216*pole_theta - 0.3028034567832947*pole_omega - 0.25475436449050903)
    L1_N15 = max(0.0, 0.017052723094820976*cart_x + 0.3268979787826538*cart_v + 0.89431232213974*pole_theta + 0.821780800819397*pole_omega + 0.462426096200943)
    # hidden layer 2: 8 switching neuron(s)
    L2_N0 = max(0.0, 1.366260290145874*L1_N0 + 0.42131707072257996*L1_N1 + 0.7526147961616516*L1_N2 - 0.7252029776573181*L1_N3 + 0.2492160201072693*L1_N4 - 0.302337646484375*L1_N5 + 0.036249928176403046*L1_N6 - 0.6447800397872925*L1_N7 + 0.017093049362301826*L1_N8 + 0.2828421890735626*L1_N9 - 0.03333654627203941*L1_N10 + 0.6389011740684509*L1_N11 - 0.05983179435133934*L1_N12 - 0.03385628014802933*L1_N13 - 0.04051949083805084*L1_N14 - 0.4040118157863617*L1_N15 + 0.22180655598640442)
    L2_N1 = max(0.0, -0.12922297418117523*L1_N0 + 0.23430532217025757*L1_N1 - 0.3708866536617279*L1_N2 - 0.47901180386543274*L1_N3 + 0.19827480614185333*L1_N4 + 0.09476937353610992*L1_N5 + 0.05792620778083801*L1_N6 + 0.060110848397016525*L1_N7 - 0.12395375221967697*L1_N8 - 0.2328823357820511*L1_N9 - 0.4483742117881775*L1_N10 - 1.010751485824585*L1_N11 - 0.35875600576400757*L1_N12 - 0.1289455145597458*L1_N13 - 0.17991507053375244*L1_N14 - 0.19016678631305695*L1_N15 + 0.0007751087541691959)
    L2_N2 = max(0.0, -0.11771995574235916*L1_N0 + 0.3230920135974884*L1_N1 - 0.5206376314163208*L1_N2 + 0.4802987277507782*L1_N3 - 0.9887450933456421*L1_N4 - 0.016848048195242882*L1_N5 + 0.29658636450767517*L1_N6 + 0.8857831358909607*L1_N7 + 0.6728230118751526*L1_N8 - 0.7874186635017395*L1_N9 - 0.24745212495326996*L1_N10 - 0.11214561760425568*L1_N11 - 0.1157672256231308*L1_N12 + 0.6802946925163269*L1_N13 - 0.027920136228203773*L1_N14 + 0.5618475079536438*L1_N15 + 0.4227266013622284)
    L2_N3 = max(0.0, -0.0049483864568173885*L1_N0 - 0.3699870705604553*L1_N1 - 0.6152041554450989*L1_N2 - 0.13186971843242645*L1_N3 - 0.8767763376235962*L1_N4 + 0.6406422257423401*L1_N5 + 0.2558428645133972*L1_N6 + 0.3669678270816803*L1_N7 - 0.06622655689716339*L1_N8 - 0.2158384621143341*L1_N9 + 0.8089146018028259*L1_N10 - 0.3487190306186676*L1_N11 + 0.12119244039058685*L1_N12 + 0.5601986646652222*L1_N13 + 0.2930833399295807*L1_N14 + 0.7527442574501038*L1_N15 + 0.22837895154953003)
    L2_N4 = max(0.0, 0.7864529490470886*L1_N0 + 0.8387794494628906*L1_N1 + 1.0533255338668823*L1_N2 - 0.005396492313593626*L1_N3 + 0.46143653988838196*L1_N4 + 0.09936492145061493*L1_N5 + 0.3357539772987366*L1_N6 - 0.10170942544937134*L1_N7 + 0.3086424469947815*L1_N8 + 1.2270807027816772*L1_N9 + 0.5320541858673096*L1_N10 + 0.05312128737568855*L1_N11 - 0.2040957808494568*L1_N12 - 0.5146031379699707*L1_N13 + 0.2651575803756714*L1_N14 - 0.5267236232757568*L1_N15 + 0.04546913504600525)
    L2_N5 = max(0.0, 0.2867051064968109*L1_N0 - 0.4047999382019043*L1_N1 - 0.8293865919113159*L1_N2 + 0.5927304029464722*L1_N3 - 0.3867036700248718*L1_N4 - 0.4556642174720764*L1_N5 - 0.13459184765815735*L1_N6 + 0.13762733340263367*L1_N7 + 0.3864816725254059*L1_N8 - 0.028755083680152893*L1_N9 + 0.1003781110048294*L1_N10 - 0.5188106298446655*L1_N11 + 0.2489832639694214*L1_N12 + 0.2959210276603699*L1_N13 + 0.7087718844413757*L1_N14 + 0.8531910181045532*L1_N15 + 0.46436190605163574)
    L2_N6 = max(0.0, -0.5353636741638184*L1_N0 - 0.6301013231277466*L1_N1 - 0.39722102880477905*L1_N2 + 0.22426599264144897*L1_N3 - 0.7877609133720398*L1_N4 - 0.12428514659404755*L1_N5 + 0.6188631653785706*L1_N6 + 0.17863702774047852*L1_N7 + 0.4463447034358978*L1_N8 - 0.03443935513496399*L1_N9 + 0.015604861080646515*L1_N10 - 0.38441896438598633*L1_N11 + 0.4346082806587219*L1_N12 + 0.40802374482154846*L1_N13 - 0.8036504983901978*L1_N14 + 1.123987078666687*L1_N15 + 0.46702879667282104)
    L2_N7 = max(0.0, 0.36329877376556396*L1_N0 + 0.7709032297134399*L1_N1 + 0.15831074118614197*L1_N2 - 0.5203238725662231*L1_N3 + 0.379154235124588*L1_N4 - 0.08337992429733276*L1_N5 - 0.663655698299408*L1_N6 - 0.32090193033218384*L1_N7 + 0.5581986904144287*L1_N8 + 0.6810243725776672*L1_N9 + 0.8038841485977173*L1_N10 + 0.7903248071670532*L1_N11 - 0.2470657229423523*L1_N12 - 0.3873443305492401*L1_N13 - 0.4457952380180359*L1_N14 - 0.7938092350959778*L1_N15 + 0.1909378319978714)
    score = -1.2085322141647339*L2_N0 - 0.0027822167612612247*L2_N1 + 0.910622626543045*L2_N2 + 0.6735016107559204*L2_N3 - 0.7665885090827942*L2_N4 + 1.2512856721878052*L2_N5 + 1.1291038990020752*L2_N6 - 1.2278751134872437*L2_N7 + 0.31925466656684875
    return 1 if score > 0 else 0


def decompiled_policy(obs):
    """
    Certified rules: in 46 region(s) the network is proven to
    always choose the returned action. Elsewhere, exact_policy (the
    network's exact formula) decides. Exact on the whole input box.
    """
    cart_x, cart_v, pole_theta, pole_omega = obs
    if pole_omega <= -0.211:
        if cart_v <= 0.17:
            if cart_x <= 0.0:
                if pole_theta <= 0.00469:
                    if cart_x <= -0.865:
                        if cart_x <= -1.05:
                            if cart_x <= -1.12:
                                if cart_x <= -1.19:
                                    if cart_x <= -1.41:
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
                        return 0  # push_left
                else:
                    if pole_theta <= 0.00731:
                        if cart_x <= -0.221:
                            if cart_x <= -0.508:
                                if cart_x <= -1.02:
                                    return exact_policy(obs)
                                else:
                                    return 0  # push_left
                            else:
                                return 0  # push_left
                        else:
                            return 0  # push_left
                    else:
                        if pole_theta <= 0.0129:
                            if cart_x <= -0.134:
                                if cart_x <= -0.268:
                                    return exact_policy(obs)
                                else:
                                    return 0  # push_left
                            else:
                                return 0  # push_left
                        else:
                            return exact_policy(obs)
            else:
                return exact_policy(obs)
        else:
            if cart_v <= 0.196:
                if cart_x <= 0.0:
                    if pole_theta <= 0.00535:
                        if cart_x <= -0.178:
                            if cart_x <= -0.228:
                                return exact_policy(obs)
                            else:
                                return 0  # push_left
                        else:
                            return 0  # push_left
                    else:
                        if pole_theta <= 0.00765:
                            if cart_x <= -0.173:
                                return exact_policy(obs)
                            else:
                                return 0  # push_left
                        else:
                            return exact_policy(obs)
                else:
                    return exact_policy(obs)
            else:
                if cart_v <= 0.219:
                    if cart_x <= 0.0:
                        if pole_theta <= 0.00548:
                            if cart_x <= -0.196:
                                return exact_policy(obs)
                            else:
                                return 0  # push_left
                        else:
                            return exact_policy(obs)
                    else:
                        return exact_policy(obs)
                else:
                    return exact_policy(obs)
    else:
        if cart_v <= -0.206:
            if pole_omega <= 0.338:
                if cart_x <= 0.0:
                    if pole_theta <= 0.0:
                        if cart_x <= -0.689:
                            if cart_v <= -0.349:
                                return exact_policy(obs)
                            else:
                                if pole_omega <= 0.093:
                                    return exact_policy(obs)
                                else:
                                    if pole_theta <= -0.00568:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= 0.21550000000000002:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                        else:
                            if pole_omega <= 0.301:
                                if cart_x <= -0.234:
                                    if pole_omega <= 0.0996:
                                        return exact_policy(obs)
                                    else:
                                        if cart_x <= -0.283:
                                            return exact_policy(obs)
                                        else:
                                            if cart_v <= -0.22:
                                                if pole_omega <= 0.20029999999999998:
                                                    return exact_policy(obs)
                                                else:
                                                    if cart_v <= -0.222:
                                                        return exact_policy(obs)
                                                    else:
                                                        if pole_theta <= -0.00479:
                                                            return exact_policy(obs)
                                                        else:
                                                            return 1  # push_right
                                            else:
                                                return exact_policy(obs)
                                else:
                                    if cart_x <= -0.117:
                                        if pole_omega <= 0.289:
                                            if pole_omega <= 0.281:
                                                return exact_policy(obs)
                                            else:
                                                if cart_v <= -0.221:
                                                    return exact_policy(obs)
                                                else:
                                                    if pole_theta <= -0.10475000739097595:
                                                        return exact_policy(obs)
                                                    else:
                                                        return 1  # push_right
                                        else:
                                            if cart_v <= -0.225:
                                                return exact_policy(obs)
                                            else:
                                                if pole_theta <= -0.10475000739097595:
                                                    return exact_policy(obs)
                                                else:
                                                    return 1  # push_right
                                    else:
                                        if pole_omega <= 0.268:
                                            return exact_policy(obs)
                                        else:
                                            if cart_v <= -0.221:
                                                return exact_policy(obs)
                                            else:
                                                if pole_theta <= -0.10475000739097595:
                                                    return exact_policy(obs)
                                                else:
                                                    return 1  # push_right
                            else:
                                if cart_v <= -0.245:
                                    return exact_policy(obs)
                                else:
                                    if pole_theta <= -0.10475000739097595:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                    else:
                        if cart_v <= -0.239:
                            if cart_v <= -0.35:
                                return exact_policy(obs)
                            else:
                                if pole_omega <= 0.294:
                                    return exact_policy(obs)
                                else:
                                    return 1  # push_right
                        else:
                            if pole_omega <= 0.275:
                                if pole_omega <= 0.032000000000000015:
                                    return exact_policy(obs)
                                else:
                                    if cart_x <= -0.889:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= 0.15350000000000003:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                            else:
                                return 1  # push_right
                else:
                    return exact_policy(obs)
            else:
                if cart_v <= -0.393:
                    if cart_v <= -0.423:
                        return exact_policy(obs)
                    else:
                        if cart_x <= -0.328:
                            if pole_theta <= -0.00518:
                                return exact_policy(obs)
                            else:
                                return 1  # push_right
                        else:
                            return exact_policy(obs)
                else:
                    if cart_x <= -0.314:
                        if pole_theta <= -0.00506:
                            if pole_theta <= -0.00654:
                                return exact_policy(obs)
                            else:
                                return 1  # push_right
                        else:
                            return 1  # push_right
                    else:
                        if pole_theta <= -0.00569:
                            return exact_policy(obs)
                        else:
                            return 1  # push_right
        else:
            if cart_x <= -0.201:
                if pole_omega <= 0.0608:
                    if cart_v <= -0.029:
                        if pole_theta <= 0.00262:
                            if cart_x <= -0.6:
                                if cart_v <= -0.139:
                                    if cart_x <= -0.982:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= 0.0427:
                                            if pole_omega <= -0.08415:
                                                return 0  # push_left
                                            else:
                                                return exact_policy(obs)
                                        else:
                                            return exact_policy(obs)
                                else:
                                    if cart_x <= -0.908:
                                        return exact_policy(obs)
                                    else:
                                        if pole_omega <= -0.0751:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                            else:
                                if pole_omega <= -0.0751:
                                    return 0  # push_left
                                else:
                                    return exact_policy(obs)
                        else:
                            if pole_omega <= 0.011:
                                if pole_theta <= 0.00623:
                                    if pole_omega <= -0.198:
                                        return 0  # push_left
                                    else:
                                        if pole_omega <= -0.189:
                                            return 0  # push_left
                                        else:
                                            return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                            else:
                                return exact_policy(obs)
                    else:
                        if pole_theta <= -0.00207:
                            return exact_policy(obs)
                        else:
                            if pole_omega <= 0.000374:
                                if cart_v <= -0.00181:
                                    if pole_theta <= 0.00417:
                                        if pole_omega <= -0.205:
                                            return 0  # push_left
                                        else:
                                            if pole_omega <= -0.203:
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
                    if pole_theta <= -0.00395:
                        return exact_policy(obs)
                    else:
                        if cart_x <= -0.695:
                            if cart_v <= 1.3970001192092896:
                                if pole_omega <= 0.0742:
                                    if cart_v <= -0.188:
                                        if pole_theta <= 0.10277500739097595:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                            else:
                                return 1  # push_right
                        else:
                            return exact_policy(obs)
            else:
                if pole_theta <= -0.00529:
                    if pole_theta <= -0.0226:
                        return exact_policy(obs)
                    else:
                        if pole_omega <= -0.0424:
                            if cart_v <= 0.0576:
                                if cart_x <= 0.0248:
                                    if pole_omega <= -0.0904:
                                        return 0  # push_left
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return exact_policy(obs)
                            else:
                                return exact_policy(obs)
                        else:
                            if cart_x <= -0.00941:
                                if pole_omega <= 0.253:
                                    if cart_v <= -0.0256:
                                        if pole_omega <= 0.117:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return 1  # push_right
                            else:
                                if cart_x <= 0.0598:
                                    if pole_omega <= 0.143:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                                else:
                                    return exact_policy(obs)
                else:
                    if pole_omega <= -0.024:
                        return exact_policy(obs)
                    else:
                        if cart_x <= -0.086:
                            if cart_v <= -0.0252:
                                if pole_omega <= 0.269:
                                    if pole_omega <= 0.12250000000000001:
                                        return exact_policy(obs)
                                    else:
                                        return 1  # push_right
                                else:
                                    return 1  # push_right
                            else:
                                return exact_policy(obs)
                        else:
                            if cart_x <= -0.0267:
                                if pole_omega <= 0.256:
                                    if cart_v <= -0.046:
                                        if pole_omega <= 0.116:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return 1  # push_right
                            else:
                                if pole_omega <= 0.244:
                                    if cart_v <= -0.022:
                                        if pole_omega <= 0.11:
                                            return exact_policy(obs)
                                        else:
                                            return 1  # push_right
                                    else:
                                        return exact_policy(obs)
                                else:
                                    return 1  # push_right
