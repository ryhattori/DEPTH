# The atlas

The default is the Kim lab's unified mouse brain atlas (Chon et al., *Nat. Commun.* 2019) in its
second version: 20 µm, with corrected labels, made isotropic. It is the Franklin-Paxinos labels
brought into the Allen CCFv3 space, so its regions carry Paxinos's names (A29a, MPtA, 7N...). For
Allen's names choose the Allen CCFv3 atlas.

The Kim labels begin about 1 mm into the olfactory bulb, so DEPTH takes the bulb's front from the
Allen CCFv3: the same regions everywhere else, and outlines on the bulb tips that begin a whole-brain
series. The Kim atlas's first version is offered too, at 10 and 25 µm, and the Allen CCFv3 at 10 and
25 µm. All share the CCFv3 space, so placements carry over between them.

The atlases come from BrainGlobe's atlas repository and are downloaded the first time one is chosen
(a few hundred MB at 20 or 25 µm, about 1.4 GB each at 10 µm) into `.brainglobe` in your home folder,
where brainglobe-atlasapi finds them too. The ones with the bulb's front are then made on your
computer from two of them. In making them, a piece of cortex labelled inside other tissue takes the
label round it: the Kim labels mark two small islands in the lateral hypothalamus as Cg2 layer 2/3,
which would otherwise count toward Cg2.

## Terms

The atlases are their sources', not DEPTH's, and come under their terms, not its GPL. All
are in the Allen CCFv3 space and the Kim atlas's reference brain is Allen's. Under the Allen
Institute's Terms of Use that means free for research and other non-commercial use, with commercial
use needing the Allen Institute's permission. The Kim atlas's second version is CC BY 4.0. DEPTH
builds the atlases with the bulb's front on your computer and never distributes them. In published
work, cite the atlas used: Chon et al., *Nat. Commun.* 10, 5067 (2019), and for the CCFv3 and the
bulb's front Wang et al., *Cell* 181, 936-953 (2020).

DEPTH's section network is Built with DINOv3: its encoder started from Meta's DINOv3 ConvNeXt-Tiny,
and its weights are under the DINOv3 License (`DINOv3_LICENSE.md`, beside them). The network was
trained in part on Allen Institute sections, and its atlas masks are derived from the CCFv3, so the
Allen Institute's terms apply to them as to the atlases.
