# Availability of the 3D datasets used by competitors and by us (checked 19 Nov 2026)

Status: DONE (desk check). ✓ = read on the official page or record; ~ = from the paper, a search summary of the
challenge site, or a mirror (the official page could not be opened from the cluster); ? = not found. Rows marked ~ or ?
should be re-checked by hand before they are quoted. All datasets below are 3D.

## Datasets used by competitors

| Dataset | Available? | What it contains | Licence | Commercial use | Check |
|---|---|---|---|---|---|
| Synthetic vessels (Tetteh / DeepVesselNet) | Yes, open download | 136 synthetic 3D angiography volumes with vessel masks, centrelines, bifurcations and radius | none stated (cite the paper) | not stated | ✓ |
| Trexplorer Super data (Naeem 2025) | Yes, open download | centreline trees with radius: synthetic single-tree volumes, plus graphs for ATM'22 and PARSE (images from the challenges) | "Academic Research Use Only"; no redistribution without the authors' permission | no | ✓ |
| ATM'22 | On request (signed agreement) | 500 chest CT scans with airway masks | redistribution prohibited | restricted | ~ |
| PARSE 2022 | Yes since 10 Sep 2025 (training set); before, on request | 200 CT pulmonary angiograms with pulmonary-artery masks | CC BY-NC-ND (page says "6.0"), limited to challenge use | no | ~ |
| TopCoW 2024 | Yes, open download | brain MRA + CTA pairs (125 patients) with Circle of Willis multiclass masks | open use with attribution (opendata.swiss); external sets have own licences | needs permission | ✓ |
| CoW centreline graphs (Musio 2025) | Yes, open download | labelled CoW centreline graphs, meshes, morphometric features, derived from TopCoW | CC BY-NC 4.0 | no | ✓ |
| ImageCAS | Yes, Kaggle (account token needed; 71 GB in 20 split-zip parts) | 1,000 coronary CTA scans with coronary-artery masks | CC BY-NC 4.0 (Kaggle metadata, 20 Nov) | no | ✓ |
| ImageCAS-X (Bransby et al. 2026, Zenodo 23894668, v3 of 2 Nov 2026) | Yes, open download | for 800 ImageCAS scans: new lumen + coronary-segment masks, labelled centrelines, meshes, scan descriptors, pretrained weights; no images | CC BY 4.0 | yes | ✓ |
| Awakening ImageCAS (Leccardi et al. 2026, Zenodo 23243094) | Yes, open download | ostia for all 1,000 scans; centreline trees with radius (GML / VTK / Slicer) on the ImageCAS masks (999 scans) and on the ImageCAS-X masks (800); per-scan QC; no images | CC BY-NC 4.0 | no | ✓ |
| ASOCA | On request (challenge registration) | 40 coronary CTA scans (20 normal, 20 diseased) with coronary annotations, plus 20 test images | per the data paper, open to all researchers | yes, per the paper | ~ |
| AortaSeg24 | On request (challenge registration) | 100 CTA scans with masks of 23 aortic branches and zones | not found | ? | ? |
| VesselGraph (Paetzold et al. 2021) | Yes, open download | **graphs only, no scans**: whole mouse-brain vessel graphs (nodes, edges, radius, length), extracted with Voreen from VesSAP segmentations | data CC BY-NC 4.0, code MIT (from a mirror) | no | ~ |
| VesSAP (Todorov et al. 2020) | Yes, public SFTP (guide on the site, 20 Nov); blocked from Jean Zay (proxy refuses the port) | light-sheet scans of cleared whole mouse brains; registered atlas data; trained models + training data; segmentations; centrelines, bifurcation points, radii | CC BY-NC 4.0 (site) | no | ✓ |
| TPLSM microscopy (Mathys 2025) | Not stated | 10 two-photon microscopy patches | — | — | ? |

## Our datasets

| Dataset | Available? | What it contains | Licence | Commercial use | Check |
|---|---|---|---|---|---|
| IXI | Yes, open download | about 570 brain TOF-MRA scans (plus T1, T2, PD, DTI); images only, no vessel labels | CC BY-SA 3.0 | yes | ✓ |
| TopBrain | Yes, open download | brain CTA + MRA with multiclass whole-brain vessel masks (50 public training volumes) | open use with attribution (opendata.swiss) | needs permission | ✓ |
| BRAVA | Yes, freely shared (paper, registry) | expert arterial-tree tracings with radius (SWC), 61 subjects; TOF-MRA images from the ICBM MRA atlas | attribution; formal terms not found | not stated | ~ |
| TubeTK / UNC healthy MRA | Yes, free download | 100 healthy T1 + MRA pairs; vessel centrelines with radius for a subset | free within medicine; other uses need Dr Bullitt's approval | within medicine | ~ |

Open point: the vessel labels we use on IXI are not part of IXI; their provenance is still recorded as unknown
(`docs/IXI_DATASET.md` §8).

## Links

- Synthetic vessels (Tetteh / DeepVesselNet):
  [datasets wiki](https://github.com/giesekow/deepvesselnet/wiki/Datasets),
  [paper (Tetteh et al. 2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7753013)
- Trexplorer Super data: [Zenodo 15888958](https://zenodo.org/records/15888958)
- ATM'22: [challenge site](https://atm22.grand-challenge.org/), [Zenodo mirror](https://zenodo.org/record/6590026)
- PARSE 2022: [rules](https://parse2022.grand-challenge.org/Participation/),
  [dataset page](https://parse2022.grand-challenge.org/Dataset/)
- TopCoW 2024: [Zenodo 15692630](https://zenodo.org/records/15692630),
  [data page](https://topcow24.grand-challenge.org/data/)
- CoW centreline graphs: [Zenodo 17358162](https://zenodo.org/records/17358162)
- ImageCAS: [repository](https://github.com/XiaoweiXu/ImageCAS-A-Large-Scale-Dataset-and-Benchmark-for-Coronary-Artery-Segmentation-based-on-CT),
  Kaggle xiaoweixumedicalai/imagecas
- ImageCAS-X: [Zenodo 23894668](https://zenodo.org/records/23894668), [paper](https://arxiv.org/abs/2608.30404)
- Awakening ImageCAS: [Zenodo 23243094](https://zenodo.org/records/23243094), [project page](https://hal9000-lab.github.io/Awakening-ImageCAS)
- Local copies (20 Nov 2026): `$STORE/datasets/ImageCAS/` (kaggle_v3, ImageCAS-X_v3_zenodo23894668,
  Awakening_zenodo23243094); `$SCRATCH/datasets/VesselGraph/zenodo_5367262` (code + sample only)
- ASOCA: [UNSW page](https://www.unsw.edu.au/research/svmg/resources/asoca-dataset),
  [data paper](https://www.nature.com/articles/s41597-023-02016-2.pdf)
- AortaSeg24: [paper](https://arxiv.org/abs/2502.05330),
  [data announcement](https://grand-challenge.org/forums/forum/multi-class-segmentation-of-aortic-branches-and-zones-in-cta-726/topic/exciting-news-the-challenge-dataset-is-now-available-2242)
- VesselGraph: [repository mirror](https://github.imc.re/jocpae/VesselGraph), [Zenodo](https://zenodo.org/records/5367262)
- VesSAP: [paper (Todorov et al. 2020, PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7591801),
  [Nature Methods](https://www.nature.com/articles/s41592-020-0792-1.pdf),
  [data site](https://discotechnologies.org/VesSAP/) with an access guide PDF (public SFTP server)
- Mathys et al. 2025: [paper](https://arxiv.org/abs/2504.11858)
- IXI: [Fed-IXI / FLamby](https://owkin.github.io/FLamby/fed_ixi.html),
  [Papers with Code](https://www.paperswithcode.com/dataset/ixi-dataset); official site brain-development.org/ixi-dataset
- TopBrain: [Zenodo 16878417](https://zenodo.org/records/16878417)
- BRAVA: [paper (Wright et al. 2013)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3971907),
  [NITRC](https://www.nitrc.org/projects/breva/), [registry](https://rrid.site/data/record/nlx_144509-1/SCR_001407/resolver);
  official site cng.gmu.edu/brava (unreachable from the cluster: certificate error)
- TubeTK / UNC healthy MRA: [UNC Brain Artery Tree data](https://marron.web.unc.edu/brain-artery-tree-data/),
  [TubeTK data wiki](https://cmake.org/Wiki/TubeTK/Data)
