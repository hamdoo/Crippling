"""
Crippling Stress Analysis Engine
================================
Pure computational module implementing three classical aerospace structural
crippling methodologies:
  1. Niu Method (M. C.-Y. Niu, Airframe Structural Design, Section 5.3)
  2. Needham Method (E. F. Bruhn, Section C7.2; R. A. Needham, April 1954)
  3. Gerard Method (E. F. Bruhn, Sections C7.4 & C7.6; G. Gerard, January 1958)

All stresses are in ksi, dimensions in inches (in), and areas in in^2.
"""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# =============================================================================
# 1. DATABASES & REFERENCE CONSTANTS
# =============================================================================

# Niu Method — Digitized log-log curves (Fig. 5.3.2 Extrusions, Fig. 5.3.3 Formed)
NIU_CHART_DATA: Dict[str, Dict[str, Any]] = {
    "2024-T3 or T4 Extrusion": {
        "form": "Extrusion",
        "curve_id": "1",
        "default_fcy": 38.0,
        "One Edge Free": {
            "cutoff": 10.327,
            "p1": (10.327, 37.8236),
            "p2": (142.292, 5.23453),
        },
        "No Edge Free": {
            "cutoff": 23.1597,
            "p1": (23.1597, 37.5767),
            "p2": (237.196, 6.58291),
        },
    },
    "7075-T6 Extrusion": {
        "form": "Extrusion",
        "curve_id": "2",
        "default_fcy": 70.0,
        "One Edge Free": {
            "cutoff": 7.31749,
            "p1": (7.31749, 70.0),
            "p2": (202.786, 5.55231),
        },
        "No Edge Free": {
            "cutoff": 16.5186,
            "p1": (16.5186, 70.0),
            "p2": (290.457, 8.01193),
        },
    },
    "7178-T6 Extrusion": {
        "form": "Extrusion",
        "curve_id": "3",
        "default_fcy": 78.0,
        "One Edge Free": {
            "cutoff": 6.89378,
            "p1": (6.89378, 78.2431),
            "p2": (210.893, 5.77481),
        },
        "No Edge Free": {
            "cutoff": 15.5616,
            "p1": (15.5616, 78.2431),
            "p2": (302.06, 8.38775),
        },
    },
    "2024-T3 Clad Sheet and Plates": {
        "form": "Sheet & Plate",
        "curve_id": "1",
        "default_fcy": 37.0,
        "One Edge Free": {
            "cutoff": 8.62682,
            "p1": (8.62682, 36.9352),
            "p2": (97.388, 5.23482),
        },
        "No Edge Free": {
            "cutoff": 28.9321,
            "p1": (28.9321, 36.6938),
            "p2": (164.927, 9.2604),
        },
    },
    "7075-T6 Bare Sheet and Plates": {
        "form": "Sheet & Plate",
        "curve_id": "2",
        "default_fcy": 69.0,
        "One Edge Free": {
            "cutoff": 5.76964,
            "p1": (5.76964, 68.8569),
            "p2": (116.087, 6.28971),
        },
        "No Edge Free": {
            "cutoff": 15.1901,
            "p1": (15.1901, 68.8569),
            "p2": (176.008, 9.95295),
        },
    },
}

# Common aerospace material quick-presets for Needham & Gerard (typical MMPDS values, ksi)
MATERIAL_PRESETS: Dict[str, Dict[str, float]] = {
    "Custom": {"E": 10500.0, "Fcy": 70.0},
    "2024-T3 Sheet/Plate (Typical)": {"E": 10700.0, "Fcy": 40.0},
    "2024-T3 Clad Sheet (Typical)": {"E": 10500.0, "Fcy": 37.0},
    "2024-T3511 Extrusion (Typical)": {"E": 10800.0, "Fcy": 42.0},
    "7075-T6 Bare Sheet (Typical)": {"E": 10500.0, "Fcy": 69.0},
    "7075-T6 Clad Sheet (Typical)": {"E": 10300.0, "Fcy": 66.0},
    "7075-T6511 Extrusion (Typical)": {"E": 10700.0, "Fcy": 72.0},
    "7178-T6 Extrusion (Typical)": {"E": 10500.0, "Fcy": 78.0},
}

# Needham Method — Ce coefficients
NEEDHAM_CE: Dict[str, float] = {
    "Two Edges Free": 0.316,
    "One Edge Free": 0.342,
    "No Edge Free": 0.366,
}

# Needham Method — Digitized dimensionless curves: (b'/t, Fcc / sqrt(Fcy * E))
NEEDHAM_GRAPH: Dict[str, List[Tuple[float, float]]] = {
    "Two Edges Free": [
        (6.12820827161809, 0.081545718184577), (6.24863087617895, 0.0811836062872176),
        (6.24911320970857, 0.0808216752649317), (6.36953581426944, 0.0804595633675723),
        (6.37033970348546, 0.0798563449970959), (6.49108386373274, 0.079252945751546),
        (6.49188775294877, 0.0786497273810696), (6.61263191319604, 0.0780463281355196),
        (6.73353685128652, 0.0773222852158744), (6.73450151834576, 0.0765984231713028),
        (6.85524567859303, 0.0759950239257528), (6.97615061668352, 0.0752709810061075),
        (7.09689477693079, 0.0746675817605576), (7.09769866614682, 0.0740643633900812),
        (7.09850255536285, 0.0734611450196049), (7.21940749345333, 0.0727371020999596),
        (7.34031243154381, 0.0720130591803144), (7.46105659179109, 0.0714096599347644),
        (7.46202125885032, 0.0706857978901927), (7.58276541909759, 0.0700823986446428),
        (7.70350957934487, 0.0694789993990928), (7.82425373959215, 0.0688756001535428),
        (7.94499789983942, 0.0682722009079929), (7.94580178905545, 0.0676689825375165),
        (8.06670672714593, 0.0669449396178713), (8.18777244307962, 0.0661002530241308),
        (8.42877843004456, 0.0652553855553166), (8.54968336813504, 0.0645313426356714),
        (8.67074908406872, 0.0636866560419309), (8.79181480000241, 0.0628419694481903),
        (9.03266000912414, 0.0621177456534715), (9.15356494721462, 0.0613937027338262),
        (9.2743091074619, 0.0607903034882763), (9.39537482339559, 0.0599456168945358),
        (9.51611898364286, 0.0593422176489858), (9.63670236604693, 0.0588594620775311),
        (9.75728574845101, 0.0583767065060764), (9.87802990869828, 0.0577733072605264),
        (9.99877406894556, 0.0571699080149764), (10.1193574513496, 0.0566871524435218),
        (10.2399408337537, 0.0562043968720671), (10.360684994001, 0.0556009976265171),
        (10.4814291542483, 0.0549975983809671), (10.6021733144955, 0.0543941991354171),
        (10.7225959190564, 0.0540320872380577), (10.8433400793037, 0.0534286879925078),
        (10.9639234617077, 0.0529459324210531), (11.0845068441118, 0.0524631768495984),
        (11.2050902265159, 0.0519804212781437), (11.3255128310768, 0.0516183093807842),
        (11.5660364845121, 0.0511353729342559), (11.6866198669161, 0.0506526173628012),
        (11.807042471477, 0.0502905054654418), (11.9274650760379, 0.0499283935680824),
        (12.0478876805987, 0.049566281670723), (12.1683102851596, 0.0492041697733635),
        (12.2887328897205, 0.0488420578760041), (12.4093162721245, 0.0483593023045494),
        (12.5298996545286, 0.0478765467330947), (12.6503222590895, 0.0475144348357353),
        (12.7707448636503, 0.0471523229383759), (13.0111077392425, 0.0467900301659428),
        (13.0115900727721, 0.046428099143657), (13.1320126773329, 0.0460659872462976),
        (13.3723755529251, 0.0457036944738646), (13.4927981574859, 0.0453415825765051),
        (13.6132207620468, 0.0449794706791457), (13.7338041444509, 0.044496715107691),
        (13.8540659711685, 0.0442552468844269), (13.9744885757294, 0.0438931349870674),
        (14.094750402447, 0.0436516667638033), (14.2151730070079, 0.0432895548664439),
        (14.3354348337256, 0.0430480866431797), (14.5757977093177, 0.0426857938707467),
        (14.6962203138785, 0.0423236819733872), (14.8164821405962, 0.0420822137501231),
        (14.9367439673139, 0.0418407455268589), (15.1772676207492, 0.0413578090803306),
        (15.29769022531, 0.0409956971829712), (15.5380531009022, 0.0406334044105382),
        (15.6586364833062, 0.0401506488390835), (15.8991601367416, 0.0396677123925552),
        (16.2596240612081, 0.0391845950709533), (16.5001477146434, 0.038701658624425),
        (16.6205703192043, 0.0383395467270655), (16.8609331947964, 0.0379772539546325),
        (17.1012960703885, 0.0376149611821995), (17.3416589459807, 0.0372526684097665),
        (17.5820218215728, 0.0368903756373334), (17.7024444261336, 0.036528263739974),
        (17.9426465238825, 0.0362866146416362), (18.1830093994747, 0.0359243218692032),
        (18.4233722750668, 0.0355620290967702), (18.6637351506589, 0.0351997363243371),
        (18.904098026251, 0.0348374435519041), (19.1444609018431, 0.0344751507794711),
        (19.3848237774352, 0.0341128580070381), (19.6250258751841, 0.0338712089087003),
        (19.8653887507763, 0.0335089161362673), (20.2256918973996, 0.0331464424887606),
        (20.4660547729917, 0.0327841497163276), (20.8263579196151, 0.032421676068821),
        (21.0667207952072, 0.0320593832963879), (21.3069228929561, 0.0318177341980502),
        (21.6672260395795, 0.0314552605505435), (22.0275291862028, 0.0310927869030369),
        (22.2677312839518, 0.0308511378046991), (22.5079333817007, 0.0306094887063614),
        (22.7481354794496, 0.0303678396080236), (22.9883375771985, 0.0301261905096859),
        (23.2285396749474, 0.0298845414113481), (23.5888428215708, 0.0295220677638415),
        (23.8288841414765, 0.029401062339599), (24.0690862392254, 0.0291594132412612),
        (24.4292286080055, 0.0289175832678499), (24.6694307057544, 0.0286759341695121),
        (25.0297338523778, 0.0283134605220055), (25.5099772700324, 0.0279508059994252),
        (25.990220687687, 0.027588151476845), (26.4703033274984, 0.02734614062836),
        (26.9505467451531, 0.0269834861057798), (27.3108498917764, 0.0266210124582731),
        (27.7909325315878, 0.0263790016097882), (28.1512356782112, 0.0260165279622815),
        (28.7512585890538, 0.0257743362387229), (29.1115617356772, 0.0254118625912163),
        (29.5916443754886, 0.0251698517427313), (30.0717270153, 0.0249278408942464),
        (30.5519704329546, 0.0245651863716661), (31.1519933437973, 0.0243229946481075),
        (31.6322367614519, 0.0239603401255273), (32.2322596722946, 0.0237181484019687),
        (32.8324433609804, 0.0233553130043149), (33.5525673206975, 0.0229922967315874),
        (34.1525902315402, 0.0227501050080288), (34.7526131423828, 0.0225079132844703),
        (35.2328565600375, 0.02214525876189), (35.8328794708801, 0.0219030670383314),
        (36.552842652754, 0.0216606944396993), (37.2729666124711, 0.0212976781669718),
        (37.992929794345, 0.0210553055683396), (38.4730124341564, 0.0208132947198547),
        (38.9530950739679, 0.0205712838713697), (39.6730582558418, 0.0203289112727375),
        (40.0332006246219, 0.0200870812993261), (40.6332235354646, 0.0198448895757676),
        (41.4731269883697, 0.0196023361020618), (42.1930901702436, 0.0193599635034296),
        (42.7931130810863, 0.019117771779871), (43.393135991929, 0.0188755800563124),
        (44.2330394448341, 0.0186330265826067), (45.0729428977393, 0.0183904731089009),
        (46.1528876705501, 0.0180269142109526), (46.872850852424, 0.0177845416123204),
        (47.8326945763604, 0.017541807263541), (48.6725980292656, 0.0172992537898352),
        (49.3924004332963, 0.0171775248652983), (49.9924233441389, 0.0169353331417397),
        (50.9522670680753, 0.0166925987929603), (51.9119500141685, 0.0165705081182762),
        (52.6319131960425, 0.016328135519644), (53.4718166489476, 0.0160855820459382),
        (54.1916190529783, 0.0159638531214013), (54.911421457009, 0.0158421241968644),
        (55.6313846388829, 0.0155997515982322), (56.5910675849761, 0.0154776609235481),
        (57.31103076685, 0.0152352883249159), (58.0308331708807, 0.015113559400379),
        (58.7506355749114, 0.0149918304758421), (59.5903782499734, 0.0148699206762316),
        (60.3101806540041, 0.0147481917516947), (61.1500841069092, 0.0145056382779889),
        (61.989666004128, 0.0145043721524737), (62.8294086791899, 0.0143824623528632),
        (63.5492110832206, 0.0142607334283262), (64.509054807157, 0.0140179990795468),
        (65.5886780242815, 0.0138957275297891), (66.3084804283122, 0.0137739986052522),
        (67.1482231033741, 0.0136520888056417), (68.3477865915298, 0.0135296363808104),
        (69.5475108575287, 0.0132865402818838), (70.5071938036219, 0.0131644496071996),
        (71.8266975628089, 0.0130418163072947), (72.9064815577765, 0.0127989010834417),
        (74.1060450459322, 0.0126764486586104), (75.4255488051192, 0.0125538153587054),
        (76.5051720222436, 0.0124315438089477), (77.8246757814306, 0.0123089105090427),
        (78.7843587275238, 0.0121868198343586), (79.6241014025857, 0.0120649100347481),
        (80.1038624867107, 0.0120641865344537),
    ],
    "One Edge Free": [
        (6.84801067564879, 0.0814239892600401), (6.96891561373927, 0.0806999463403948),
        (7.08982055182975, 0.0799759034207496), (7.21072548992023, 0.0792518605011043),
        (7.33179120585392, 0.0784071739073638), (7.45301769963081, 0.077441843639528),
        (7.45414314453325, 0.0765973379208611), (7.57520886046694, 0.0757526513271206),
        (7.69627457640063, 0.0749079647333801), (7.81750107017752, 0.0739426344655443),
        (7.93856678611121, 0.0730979478718038), (8.05947172420169, 0.0723739049521585),
        (8.18053744013537, 0.071529218358418), (8.30176393391227, 0.0705638880905822),
        (8.42266887200275, 0.069839845170937), (8.54357381009323, 0.0691158022512917),
        (8.66463952602692, 0.0682711156575512), (8.78538368627419, 0.0676677164120013),
        (8.90628862436468, 0.066943673492356), (9.02703278461195, 0.0663402742468061),
        (9.14777694485923, 0.0657368750012561), (9.38878293182417, 0.064892007532442),
        (9.51000942560106, 0.0639266772646062), (9.75101541256599, 0.063081809795792),
        (9.87224190634289, 0.0621164795279563), (9.99314684443337, 0.061392436608311),
        (10.2341528313983, 0.0605475691394969), (10.4748372626768, 0.0599439890188733),
        (10.5960637564537, 0.0589786587510375), (10.8370697434187, 0.0581337912822234),
        (10.9581354593523, 0.0572891046884829), (11.1993022241605, 0.0563235935455735),
        (11.439986655439, 0.0557200134249499), (11.6808318645607, 0.0549957896302311),
        (11.8018975804944, 0.0541511030364905), (12.0424212339298, 0.0536681665899622),
        (12.2832664430515, 0.0529439427952434), (12.404171381142, 0.0522198998755981),
        (12.6448558124205, 0.0516163197549746), (12.885540243699, 0.051012739634351),
        (13.126546230664, 0.0501678721655369), (13.3673914397857, 0.049443648370818),
        (13.6082366489074, 0.0487194245760992), (13.8490818580291, 0.0479952007813803),
        (14.0897662893077, 0.0473916206607567), (14.3306114984294, 0.0466673968660379),
        (14.5711351518647, 0.0461844604195096), (14.8119803609865, 0.0454602366247907),
        (15.1726050632962, 0.0448564756290936), (15.5333905434492, 0.0441320709593011),
        (15.7742357525709, 0.0434078471645823), (16.0149201838495, 0.0428042670439587),
        (16.375384108316, 0.0423211497223568), (16.6160685395946, 0.0417175696017332),
        (16.8565921930299, 0.0412346331552049), (17.0971158464652, 0.0407516967086766),
        (17.3374787220573, 0.0403894039362435), (17.6981034243671, 0.0397856429405464),
        (18.0587281266769, 0.0391818819448492), (18.4193528289866, 0.038578120949152),
        (18.7798167534532, 0.0380950036275501), (19.1402806779198, 0.0376118863059482),
        (19.3808043313551, 0.0371289498594199), (19.6211672069472, 0.0367666570869868),
        (19.9816311314138, 0.0362835397653849), (20.3420950558803, 0.035800422443783),
        (20.7025589803469, 0.0353173051221811), (21.0630229048135, 0.0348341878005792),
        (21.5435878781545, 0.0342302459298084), (21.9040518026211, 0.0337471286082065),
        (22.3844559981189, 0.033263830411531), (22.8648601936167, 0.0327805322148555),
        (23.3452643891145, 0.03229723401818), (23.7057283135811, 0.031814116696578),
        (24.1859717312357, 0.0314514621739978), (24.5462748778591, 0.0310889885264912),
        (25.0266790733569, 0.0306056903298156), (25.5069224910115, 0.0302430358072354),
        (26.1074277353838, 0.029638913061391), (26.7077722019129, 0.0291554339896419),
        (27.1880156195675, 0.0287927794670616), (27.7881993082533, 0.0284299440694078),
        (28.3883829969392, 0.0280671086717539), (28.7486861435626, 0.0277046350242473),
        (29.3488698322484, 0.0273417996265935), (29.9490535209343, 0.0269789642289396),
        (30.5492372096201, 0.0266161288312858), (31.149420898306, 0.0262532934336319),
        (31.7497653648351, 0.0257698143618828), (32.4698893245522, 0.0254067980891553),
        (33.0699122353948, 0.0251646063655968), (33.6700959240807, 0.0248017709679429),
        (34.3902198837978, 0.0244387546952155), (35.1103438435149, 0.024075738422488),
        (35.9505688521065, 0.0235918976005917), (36.7906330828549, 0.0232287004527906),
        (37.8705778556657, 0.0228651415548423), (38.8307431352885, 0.0223811198578724),
        (39.6708073660369, 0.0220179227100713), (40.5110323746285, 0.021534081888175),
        (41.4710368764081, 0.0211707038653003), (42.191000058282, 0.0209283312666681),
        (43.0310642890303, 0.0205651341188671), (43.9910687908099, 0.0202017560959924),
        (44.9510732925896, 0.0198383780731177), (46.0310180654004, 0.0194748191751695),
        (47.1108020603681, 0.0192319039513165), (47.9507055132732, 0.0189893504776107),
        (48.6706686951471, 0.0187469778789785), (49.750613467958, 0.0183834189810302),
        (50.8303974629256, 0.0181405037571772), (51.6703009158308, 0.0178979502834714),
        (52.8700251818297, 0.0176548541845448), (53.8298689057661, 0.0174121198357654),
        (54.7897126297025, 0.017169385486986), (55.7495563536389, 0.0169266511382066),
        (57.0693816685123, 0.0165627304901112), (58.1491656634799, 0.0163198152662582),
        (58.9889083385419, 0.0161979054666476), (60.1886326045408, 0.015954809367721),
        (61.2684165995084, 0.015711894143868), (62.4679800876641, 0.0155894417190367),
        (63.5477640826318, 0.0153465264951837), (64.7474883486307, 0.0151034303962571),
        (65.9472126146296, 0.0148603342973305), (67.1467761027853, 0.0147378818724992),
        (68.2263993199097, 0.0146156103227414), (69.3060225370342, 0.0144933387729837),
        (70.1459259899393, 0.0142507852992779), (71.1056089360325, 0.0141286946245938),
        (72.3053332020314, 0.0138855985256672), (73.3849564191559, 0.0137633269759095),
        (74.8244004493741, 0.0136405128009309), (76.024124715373, 0.0133974167020043),
        (77.4635687455912, 0.0132746025270257), (78.9031735536526, 0.0130311446779519),
        (79.982796770777, 0.0129088731281942),
    ],
    "No Edge Free": [
        (7.44755125296183, 0.0815437285587673), (7.56861696889552, 0.0806990419650268),
        (7.81042684507648, 0.0792509561257363), (7.93165333885337, 0.0782856258579005),
        (8.05320138831668, 0.0770790082418742), (8.29501126449764, 0.0756309224025837),
        (8.5368211406786, 0.0741828365632932), (8.77895257254598, 0.0724934633758122),
        (9.02060167088374, 0.071166021210617), (9.26273310275111, 0.0694766480231359),
        (9.67846887687075, 0.0675189165181146), (9.98623339717554, 0.0665801145944077),
        (10.2278824955133, 0.0652526724292125), (10.5896326427255, 0.0638044057148484),
        (10.8314425189065, 0.0623563198755579), (11.1927103325891, 0.0612699841834797),
        (11.4340378752404, 0.060183829366475), (11.6753654178918, 0.0590976745494703),
        (11.9165321826999, 0.0581321634065609), (12.157698947508, 0.0571666522636515),
        (12.3988657123162, 0.0562011411207421), (12.6400324771243, 0.0552356299778328),
        (12.8808776862461, 0.0545114061831139), (13.2418239442422, 0.0536663578392262),
        (13.4828299312072, 0.0528214903704121), (13.8440977448898, 0.0517351546783338),
        (14.0852645096979, 0.0507696435354244), (14.4462107676941, 0.0499245951915367),
        (14.8073178035335, 0.0489589031735537), (15.1684248393729, 0.0479932111555706),
        (15.5293710973691, 0.0471481628116829), (15.8903173553653, 0.0463031144677952),
        (16.131162564487, 0.0455788906730763), (16.4917872667968, 0.0449751296773792),
        (16.9728345736674, 0.0440092567843225), (17.3336200538204, 0.0432848521145301),
        (17.6944055339734, 0.0425604474447376), (18.0550302362831, 0.0419566864490405),
        (18.4158157164361, 0.041232281779248), (18.7764404187459, 0.0406285207835508),
        (19.3774279966478, 0.0396624670154206), (19.7380526989576, 0.0390587060197234),
        (20.338718721173, 0.0383339395997838), (20.8194444723573, 0.0376093540549177),
        (21.3003310013847, 0.0367641248359564), (21.7807351968825, 0.0362808266392808),
        (22.3812404412548, 0.0356767038934364), (22.7418651435646, 0.0350729428977393),
        (23.34253116578, 0.0343481764777996), (24.1833992857444, 0.0333817609595222),
        (25.0239458500224, 0.0326566327894353), (25.7445521432691, 0.031931685494422),
        (26.7051997564216, 0.0310857327751663), (27.6656865917308, 0.0303604237300058),
        (28.62617342704, 0.0296351146848453), (29.4665592134748, 0.0290306301888537),
        (30.427046048784, 0.0283053211436932), (31.38737210625, 0.027700655772628),
        (32.3475373858729, 0.027216634075658), (33.6678450342758, 0.0264907824052767),
        (34.7481113627731, 0.0258859361591379), (35.9484787401448, 0.0251602653638302),
        (37.1485245618301, 0.0246758819167131), (38.2287908903274, 0.0240710356705742),
        (39.4289974898559, 0.0234660085493618), (40.7489835825725, 0.0229814442271711),
        (42.1892315020067, 0.0222554116817161), (43.9893002345347, 0.0215288365110404),
        (45.9091484602507, 0.0209227241393864), (47.8291574638099, 0.020195968093637),
        (49.389024098589, 0.019711042021299), (50.948890733368, 0.0192261159489611),
        (52.6285368613351, 0.0188616526756448), (54.3083437671454, 0.0183765457282332),
        (55.8680496240813, 0.0180122633299905), (57.4279162588604, 0.0175273372576525),
        (58.6276405248593, 0.0172842411587259), (59.8273647908582, 0.0170411450597993),
        (61.2669695989196, 0.0167976872107255), (63.1864962689492, 0.016432862187262),
        (64.8661423969163, 0.0160683989139457), (66.6655680180714, 0.015824398439651),
        (68.7050349591323, 0.0154593925411139), (70.6245616291619, 0.0150945675176504),
        (72.0640056593801, 0.0149717533426718), (73.263729925379, 0.0147286572437452),
        (74.7031739555972, 0.0146058430687667), (76.2627190346898, 0.0143622043446193),
        (77.3423422518143, 0.0142399327948615), (78.4219654689387, 0.0141176612451038),
        (79.3816484150319, 0.0139955705704197), (80.1014508190626, 0.0138738416458828),
    ],
}

# Gerard Method — Bruhn Table C7.1 configuration & cut-offs
GERARD_CONFIG: Dict[str, Dict[str, Any]] = {
    "Angles": {
        "case_key": "Distorted",
        "cutoff_factor": 0.7,
        "default_g": 2.0,
        "uses_g": True,
        "fig_ref": "Bruhn Fig. C7.7",
        "note": "Basic angle section: g = 2 flanges + 0 cuts = 2.",
    },
    "V Groove Plates": {
        "case_key": "Distorted",
        "cutoff_factor": 1.0,
        "default_g": 3.0,
        "uses_g": True,
        "fig_ref": "Bruhn Fig. C7.7",
        "note": "Count total flanges plus cuts required to decompose into basic angles.",
    },
    "Multi-Corner Sections, Including Tubes": {
        "case_key": "Distorted",
        "cutoff_factor": 0.8,
        "default_g": 12.0,
        "uses_g": True,
        "fig_ref": "Bruhn Fig. C7.7",
        "note": "Square/rectangular tube: 8 flanges + 4 cuts -> g = 12.",
    },
    "Stiffened Panels": {
        "case_key": "Distorted",
        "cutoff_factor": 1.0,
        "default_g": 3.0,
        "uses_g": True,
        "fig_ref": "Bruhn Fig. C7.7",
        "note": "Sum the flanges and cuts of the stiffened panel cross-section.",
    },
    "Tee, Cruciform and H Sections": {
        "case_key": "Straight",
        "cutoff_factor": 0.8,
        "default_g": 3.0,
        "uses_g": True,
        "fig_ref": "Bruhn Fig. C7.8",
        "note": "Straight unloaded edges: Tee g=3, Cruciform g=4, H-Section g=7.",
    },
    "2 Corner Sections (Zee, J, Channels)": {
        "case_key": "Two-Corner",
        "cutoff_factor": 0.9,
        "default_g": None,
        "uses_g": False,
        "fig_ref": "Bruhn Fig. C7.9",
        "note": "Two-corner formula (Fig. C7.9) does not require the g-factor.",
    },
}

GERARD_GRAPH: Dict[str, Dict[str, Tuple[float, float]]] = {
    "Distorted": {"p1": (0.290701, 1.60096), "p2": (6.20097, 0.120378)},
    "Straight": {"p1": (0.279208, 1.12796), "p2": (8.78871, 0.283228)},
    "Two-Corner": {"p1": (2.45151, 1.65202), "p2": (80.855, 0.113207)},
}


# =============================================================================
# 2. INTERPOLATION HELPERS
# =============================================================================

def interpolate_log_log(x: float, p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Power-law interpolation/extrapolation along a straight line in log-log space."""
    if x <= 0:
        raise ValueError("Log-log interpolation requires x > 0.")
    x1, y1 = p1
    x2, y2 = p2
    slope = math.log(y2 / y1) / math.log(x2 / x1)
    return y1 * ((x / x1) ** slope)


def interpolate_piecewise_linear(
    x: float, points: List[Tuple[float, float]]
) -> Tuple[float, str]:
    """
    Piecewise linear interpolation over sorted (x, y) points.
    Returns (interpolated_y, range_status) where range_status is
    'in_range', 'below_min', or 'above_max'.
    """
    if x <= points[0][0]:
        return points[0][1], "below_min"
    if x >= points[-1][0]:
        return points[-1][1], "above_max"
    for i in range(len(points) - 1):
        x0, y0 = points[i]
        x1, y1 = points[i + 1]
        if x0 <= x <= x1:
            if abs(x1 - x0) < 1e-12:
                return y0, "in_range"
            t = (x - x0) / (x1 - x0)
            return y0 + t * (y1 - y0), "in_range"
    return points[-1][1], "above_max"


# =============================================================================
# 3. NIU METHOD SOLVER
# =============================================================================

@dataclass
class NiuSegmentResult:
    index: int
    edge: str
    b: float
    t: float
    bt: float
    area: float
    fcc_raw: float
    fcc: float
    load_contrib: float
    status: str


@dataclass
class NiuResult:
    material: str
    fcy: float
    segments: List[NiuSegmentResult]
    total_area: float
    total_load_contrib: float
    fcc_total: float
    warnings: List[str] = field(default_factory=list)


def solve_niu(
    material: str, fcy: float, segments: List[Dict[str, Any]]
) -> NiuResult:
    if material not in NIU_CHART_DATA:
        raise ValueError(f"Unknown Niu material: {material}")
    if fcy <= 0:
        raise ValueError("Compressive yield stress Fcy must be positive.")
    if not segments:
        raise ValueError("At least one segment is required.")

    mat_data = NIU_CHART_DATA[material]
    results: List[NiuSegmentResult] = []
    warnings: List[str] = []
    sum_btf = 0.0
    sum_bt = 0.0

    for idx, seg in enumerate(segments, start=1):
        edge_raw = str(seg.get("edge", "One Edge Free"))
        edge = "One Edge Free" if "One" in edge_raw else "No Edge Free"
        b = float(seg["b"])
        t = float(seg["t"])
        if b <= 0 or t <= 0:
            raise ValueError(f"Segment #{idx}: width b and thickness t must be positive.")

        bt = b / t
        area = b * t
        curve = mat_data[edge]
        cutoff = curve["cutoff"]
        x_max = curve["p2"][0]

        if bt <= cutoff:
            fcc_raw = fcy
            fcc = fcy
            status = "Yield Cut-off (b/t <= cutoff)"
        else:
            fcc_raw = interpolate_log_log(bt, curve["p1"], curve["p2"])
            if fcc_raw > fcy:
                fcc = fcy
                status = "Capped at Fcy"
            elif bt > x_max:
                fcc = fcc_raw
                status = f"Extrapolated (b/t > {x_max:.0f})"
                warnings.append(
                    f"Segment #{idx} has b/t = {bt:.2f}, exceeding the plotted chart limit ({x_max:.1f})."
                )
            else:
                fcc = fcc_raw
                status = "Log-Log Curve"

        load_contrib = area * fcc
        sum_btf += load_contrib
        sum_bt += area

        results.append(
            NiuSegmentResult(
                index=idx,
                edge=edge,
                b=b,
                t=t,
                bt=bt,
                area=area,
                fcc_raw=fcc_raw,
                fcc=fcc,
                load_contrib=load_contrib,
                status=status,
            )
        )

    if sum_bt <= 0:
        raise ValueError("Total cross-sectional area must be positive.")

    return NiuResult(
        material=material,
        fcy=fcy,
        segments=results,
        total_area=sum_bt,
        total_load_contrib=sum_btf,
        fcc_total=sum_btf / sum_bt,
        warnings=warnings,
    )


# =============================================================================
# 4. NEEDHAM METHOD SOLVER
# =============================================================================

@dataclass
class NeedhamUnitResult:
    index: int
    edge: str
    ce: float
    a: float
    b: float
    t: float
    bp_t: float
    area: float
    cutoff_bp_t: float
    fcc_formula: float
    fcc_graph: float
    graph_y: float
    status: str


@dataclass
class NeedhamResult:
    E: float
    fcy: float
    units: List[NeedhamUnitResult]
    total_area: float
    fcc_formula: float
    fcc_graph: float
    fcc_recommended: float
    warnings: List[str] = field(default_factory=list)


def solve_needham(
    E: float, fcy: float, units: List[Dict[str, Any]], use_area_weighting: bool = True
) -> NeedhamResult:
    """
    Solve crippling stress via Needham's method (Bruhn Section C7.2).

    Note on weighting:
      Bruhn defines section crippling stress as Fcc = sum(Ai * Fcci) / sum(Ai),
      where Ai = (a + b) * t for each basic angle unit. When all angle units have
      identical thickness t, weighting by (a + b)*t is identical to (a + b).
    """
    if E <= 0 or fcy <= 0:
        raise ValueError("Elastic modulus E and yield stress Fcy must be positive.")
    if not units:
        raise ValueError("At least one angle unit is required.")

    sqrt_fcy_e = math.sqrt(fcy * E)
    results: List[NeedhamUnitResult] = []
    warnings: List[str] = []
    sum_pf = 0.0
    sum_pg = 0.0
    sum_w = 0.0
    total_area = 0.0

    for idx, u in enumerate(units, start=1):
        edge_raw = str(u.get("edge", "One Edge Free"))
        if "Two" in edge_raw:
            edge = "Two Edges Free"
        elif "No" in edge_raw:
            edge = "No Edge Free"
        else:
            edge = "One Edge Free"

        a = float(u["a"])
        b = float(u["b"])
        t = float(u["t"])
        if a <= 0 or b <= 0 or t <= 0:
            raise ValueError(f"Angle Unit #{idx}: flange widths a, b and thickness t must be positive.")

        bp_t = ((a + b) / 2.0) / t
        area = (a + b) * t
        weight = area if use_area_weighting else (a + b)
        ce = NEEDHAM_CE[edge]
        cutoff_bp_t = (ce ** (4.0 / 3.0)) * ((E / fcy) ** (2.0 / 3.0))

        # Formula calculation
        if bp_t <= cutoff_bp_t:
            fcc_f = fcy
            status = "Yield Cut-off (Fcy)"
        else:
            fcc_f = min((ce * sqrt_fcy_e) / (bp_t ** 0.75), fcy)
            status = "Formula & Graph"

        # Graph interpolation
        graph_y, rng_status = interpolate_piecewise_linear(bp_t, NEEDHAM_GRAPH[edge])
        fcc_g = min(graph_y * sqrt_fcy_e, fcy)

        if rng_status == "above_max":
            status = "Graph Clamped (b'/t > 80)"
            warnings.append(
                f"Unit #{idx}: b'/t = {bp_t:.2f} exceeds Needham chart maximum (80). "
                "Graph reading is clamped at b'/t = 80; rely on the analytical formula."
            )
        elif rng_status == "below_min":
            if bp_t > cutoff_bp_t:
                status = "Graph Left Plateau"

        sum_pf += fcc_f * weight
        sum_pg += fcc_g * weight
        sum_w += weight
        total_area += area

        results.append(
            NeedhamUnitResult(
                index=idx,
                edge=edge,
                ce=ce,
                a=a,
                b=b,
                t=t,
                bp_t=bp_t,
                area=area,
                cutoff_bp_t=cutoff_bp_t,
                fcc_formula=fcc_f,
                fcc_graph=fcc_g,
                graph_y=graph_y,
                status=status,
            )
        )

    res_form = sum_pf / sum_w
    res_graph = sum_pg / sum_w
    fcc_recommended = min(res_form, res_graph)

    return NeedhamResult(
        E=E,
        fcy=fcy,
        units=results,
        total_area=total_area,
        fcc_formula=res_form,
        fcc_graph=res_graph,
        fcc_recommended=fcc_recommended,
        warnings=warnings,
    )


# =============================================================================
# 5. GERARD METHOD SOLVER
# =============================================================================

@dataclass
class GerardResult:
    section_type: str
    case_key: str
    fig_ref: str
    cutoff_factor: float
    g: Optional[float]
    A: float
    t: float
    E: float
    fcy: float
    x_param: float
    y_formula_ratio: float
    y_graph_ratio: float
    fcc_formula_raw: float
    fcc_graph_raw: float
    fcc_max_cutoff: float
    fcc_recommended: float
    cutoff_applied: bool
    warnings: List[str] = field(default_factory=list)


def solve_gerard(
    section_type: str,
    A: float,
    t: float,
    E: float,
    fcy: float,
    g: Optional[float] = None,
) -> GerardResult:
    if section_type not in GERARD_CONFIG:
        raise ValueError(f"Unknown Gerard section type: {section_type}")
    if A <= 0 or t <= 0 or E <= 0 or fcy <= 0:
        raise ValueError("Area A, thickness t, modulus E, and Fcy must all be positive.")

    cfg = GERARD_CONFIG[section_type]
    case_key = cfg["case_key"]
    cutoff_factor = cfg["cutoff_factor"]
    uses_g = cfg["uses_g"]
    warnings: List[str] = []

    if uses_g:
        if g is None or g <= 0:
            raise ValueError("The g-factor must be a positive number for this section type.")
    else:
        g = None

    if case_key == "Distorted":
        x_param = (A / (g * (t ** 2))) * math.sqrt(fcy / E)
        y_form = 0.56 * ((1.0 / x_param) ** 0.85)
    elif case_key == "Straight":
        x_param = (A / (g * (t ** 2))) * math.sqrt(fcy / E)
        y_form = 0.67 * ((1.0 / x_param) ** 0.40)
    else:  # Two-Corner
        x_param = (A / (t ** 2)) * ((fcy / E) ** (1.0 / 3.0))
        y_form = 3.2 * ((1.0 / x_param) ** 0.75)

    p1 = GERARD_GRAPH[case_key]["p1"]
    p2 = GERARD_GRAPH[case_key]["p2"]
    y_graph = interpolate_log_log(x_param, p1, p2)

    if x_param < p1[0] or x_param > p2[0]:
        warnings.append(
            f"Dimensionless parameter X = {x_param:.3f} lies outside the plotted "
            f"{cfg['fig_ref']} range [{p1[0]:.2f}, {p2[0]:.2f}]."
        )

    fcc_formula_raw = y_form * fcy
    fcc_graph_raw = y_graph * fcy
    fcc_max = cutoff_factor * fcy
    fcc_recommended = min(fcc_formula_raw, fcc_graph_raw, fcc_max)
    cutoff_applied = (fcc_formula_raw > fcc_max) or (fcc_graph_raw > fcc_max)

    return GerardResult(
        section_type=section_type,
        case_key=case_key,
        fig_ref=cfg["fig_ref"],
        cutoff_factor=cutoff_factor,
        g=g,
        A=A,
        t=t,
        E=E,
        fcy=fcy,
        x_param=x_param,
        y_formula_ratio=y_form,
        y_graph_ratio=y_graph,
        fcc_formula_raw=fcc_formula_raw,
        fcc_graph_raw=fcc_graph_raw,
        fcc_max_cutoff=fcc_max,
        fcc_recommended=fcc_recommended,
        cutoff_applied=cutoff_applied,
        warnings=warnings,
    )


# =============================================================================
# 6. REPORT EXPORT & PROJECT IMPORT (JSON + LEGACY DESKTOP TXT)
# =============================================================================

def format_niu_report(res: NiuResult) -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 76,
        "NIU CRIPPLING ANALYSIS REPORT",
        f"Date: {now}",
        "Methodology: M. C.-Y. Niu, Airframe Structural Design, Section 5.3",
        "=" * 76,
        "",
        f"Material: {res.material}",
        f"Yield Stress (Fcy): {res.fcy:.2f} ksi",
        "",
        "-" * 76,
        f"{'Seg #':<7} {'Edge Type':<18} {'bi (in)':<10} {'ti (in)':<10} {'b/t':<9} {'Fcci (ksi)':<10}",
        "-" * 76,
    ]
    for s in res.segments:
        lines.append(
            f"{s.index:<7} {s.edge:<18} {s.b:<10.4f} {s.t:<10.4f} {s.bt:<9.2f} {s.fcc:<10.2f}"
        )
    lines.extend([
        "-" * 76,
        f"Total Area: {res.total_area:.4f} in^2",
        f"FINAL RESULT: Fcc total = {res.fcc_total:.2f} ksi",
        "=" * 76,
    ])
    return "\n".join(lines)


def format_needham_report(res: NeedhamResult) -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 88,
        "NEEDHAM CRIPPLING ANALYSIS REPORT",
        f"Date: {now}",
        "Methodology: E. F. Bruhn Section C7.2 & R. A. Needham (April 1954)",
        "=" * 88,
        "",
        f"Elastic Modulus (E): {res.E:.2f} ksi",
        f"Yield Stress (Fcy): {res.fcy:.2f} ksi",
        "",
        "-" * 88,
        f"{'Unit #':<7} {'Edge Condition':<18} {'a (in)':<9} {'b (in)':<9} {'t (in)':<9} {'b`/t':<8} {'Fcc,f':<10} {'Fcc,g':<10}".replace("`", "'"),
        "-" * 88,
    ]
    for u in res.units:
        lines.append(
            f"{u.index:<7} {u.edge:<18} {u.a:<9.4f} {u.b:<9.4f} {u.t:<9.4f} "
            f"{u.bp_t:<8.2f} {u.fcc_formula:<10.2f} {u.fcc_graph:<10.2f}"
        )
    lines.extend([
        "-" * 88,
        f"Total Area: {res.total_area:.4f} in^2",
        f"FINAL RESULT: Fcc (Formula) = {res.fcc_formula:.2f} ksi | Fcc (Graph) = {res.fcc_graph:.2f} ksi",
        f"Recommended Design Value: Fcc = {res.fcc_recommended:.2f} ksi",
        "=" * 88,
    ])
    return "\n".join(lines)


def format_gerard_report(res: GerardResult) -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    g_str = f"{res.g:.3g}" if res.g is not None else "N/A (2-Corner Section)"
    lines = [
        "=" * 76,
        "GERARD CRIPPLING ANALYSIS REPORT",
        f"Date: {now}",
        f"Methodology: E. F. Bruhn C7.4, C7.6 ({res.fig_ref}) & G. Gerard (January 1958)",
        "=" * 76,
        "",
        f"Section Type: {res.section_type}",
        f"g factor: {g_str}",
        f"Area (A): {res.A:.4f} in^2",
        f"Thickness (t): {res.t:.4f} in",
        f"Elastic Modulus (E): {res.E:.2f} ksi",
        f"Yield Stress (Fcy): {res.fcy:.2f} ksi",
        f"Dimensionless Parameter (X): {res.x_param:.4f}",
        "",
        "-" * 76,
        f"Fcc (Formula) = {res.fcc_formula_raw:.2f} ksi",
        f"Fcc (Graph)   = {res.fcc_graph_raw:.2f} ksi",
        f"Table C7.1 Cut-off ({res.cutoff_factor:.1f} * Fcy) = {res.fcc_max_cutoff:.2f} ksi",
        "-" * 76,
        f"FINAL RESULT: Recommended Fcc = {res.fcc_recommended:.2f} ksi",
        "=" * 76,
    ]
    return "\n".join(lines)


def parse_legacy_txt_project(text: str) -> Dict[str, Any]:
    """
    Parse either a JSON project export or a legacy TXT report produced by
    the desktop Tkinter Crippling Stress Analysis Tool.
    """
    stripped = text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)

    lines = [ln.strip() for ln in text.splitlines()]
    header = " ".join(lines[:4]).upper()

    if "NIU" in header:
        material = list(NIU_CHART_DATA.keys())[0]
        fcy = 38.0
        segments = []
        for ln in lines:
            if "Material:" in ln:
                cand = ln.split("Material:", 1)[1].strip()
                if cand in NIU_CHART_DATA:
                    material = cand
            elif "Yield Stress (Fcy):" in ln:
                val_str = ln.split("Yield Stress (Fcy):", 1)[1].replace("ksi", "").strip().split()[0]
                fcy = float(val_str)
            elif ln and ln[0].isdigit():
                parts = ln.split()
                if len(parts) >= 5:
                    # Handle both old 5-col and new 6-col formats
                    edge = "One Edge Free" if "One" in ln else "No Edge Free"
                    # Find floats after "Free"
                    after_edge = ln.split("Free", 1)[1].split()
                    if len(after_edge) >= 2:
                        segments.append({
                            "edge": edge,
                            "b": float(after_edge[0]),
                            "t": float(after_edge[1]),
                        })
        return {"method": "Niu", "material": material, "fcy": fcy, "segments": segments}

    if "NEEDHAM" in header:
        E, fcy = 10500.0, 66.0
        units = []
        for ln in lines:
            if "Elastic Modulus (E):" in ln:
                E = float(ln.split("Elastic Modulus (E):", 1)[1].replace("ksi", "").strip().split()[0])
            elif "Yield Stress (Fcy):" in ln:
                fcy = float(ln.split("Yield Stress (Fcy):", 1)[1].replace("ksi", "").strip().split()[0])
            elif ln and ln[0].isdigit():
                if "Free" in ln:
                    if "Two" in ln:
                        edge = "Two Edges Free"
                    elif "No" in ln:
                        edge = "No Edge Free"
                    else:
                        edge = "One Edge Free"
                    nums = ln.split("Free", 1)[1].split()
                    if len(nums) >= 3:
                        units.append({
                            "edge": edge,
                            "a": float(nums[0]),
                            "b": float(nums[1]),
                            "t": float(nums[2]),
                        })
        return {"method": "Needham", "E": E, "fcy": fcy, "units": units}

    if "GERARD" in header:
        section_type = list(GERARD_CONFIG.keys())[0]
        g_val: Optional[float] = 2.0
        A, t, E, fcy = 0.25, 0.063, 10500.0, 70.0
        for ln in lines:
            if "Section Type:" in ln:
                cand = ln.split("Section Type:", 1)[1].strip()
                if cand in GERARD_CONFIG:
                    section_type = cand
            elif "g factor:" in ln:
                raw_g = ln.split("g factor:", 1)[1].strip()
                try:
                    g_val = float(raw_g.split()[0])
                except ValueError:
                    g_val = None
            elif "Area (A):" in ln:
                A = float(ln.split("Area (A):", 1)[1].strip().split()[0])
            elif "Thickness (t):" in ln:
                t = float(ln.split("Thickness (t):", 1)[1].strip().split()[0])
            elif "Elastic Modulus (E):" in ln:
                E = float(ln.split("Elastic Modulus (E):", 1)[1].strip().split()[0])
            elif "Yield Stress (Fcy):" in ln:
                fcy = float(ln.split("Yield Stress (Fcy):", 1)[1].strip().split()[0])
        return {
            "method": "Gerard",
            "section_type": section_type,
            "g": g_val,
            "A": A,
            "t": t,
            "E": E,
            "fcy": fcy,
        }

    raise ValueError("Unrecognized project file format.")
