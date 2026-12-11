# Public datasets: what we checked (11 Dec 2026)

**How we checked:** from a small CPU server, with no accounts. We used HEAD requests,
public APIs (Hugging Face, Dataverse, Mendeley, Kaggle metadata), README/LICENSE files,
and one 380 KB sample (keremberke PPE valid-mini: COCO json + jpg, readable). Nothing
large was downloaded.

**What could not be read:**
- Roboflow Universe pages return 403 to automated requests. Their licences, image counts
  and class lists come from search snippets and are marked *unverified*.
- Kaggle returns 404 to plain requests. Licences were read from its public metadata.

All details per source are in `configs/sources.yaml`.

**Licence caution:** most Roboflow, HF and Kaggle sets are re-uploads of web images. The
CC licence covers the labels as published; the photos' own rights are often unclear.
For the product:
- credit every source (README "Licences")
- keep the `SOURCE.json` written next to each download
- rely on our **own consented Indian site photos** for val, test and the Indian cases

## Summary table

Classes: H = helmet, nH = no_helmet, S = safety_shoes, iF = improper_footwear,
V = vest, Hn = harness, E = eye_protection, Ea = ear_protection, M = mask,
G = gloves, P = person.

| Source (id) | Licence (as read) | Commercial OK | Our classes labelled | Images | Size | Needs owner account? | Reachable from server |
|---|---|---|---|---|---|---|---|
| Ultralytics Construction-PPE (`ultralytics_construction_ppe`) | CC BY 4.0 (Nov 2026 version; old version was AGPL) | **yes** | H nH S iF V E G P | 1,000 | 648 MB | no | yes |
| Hard Hats, HF keremberke (`hf_keremberke_hardhat`) | CC BY 4.0 | **yes** | H nH | 19,745 | 1.1 GB | no | yes |
| PPEs, HF keremberke (`hf_keremberke_ppe`) | CC BY 4.0 | **yes** | H nH S iF E M G | 11,978 | 2.3 GB | no | yes (sample read) |
| Construction Site Safety v1, HF keremberke (`hf_keremberke_css`) | CC BY 4.0 | **yes** | H nH V M G S P | 398 | 28 MB | no | yes |
| Hard Hat Workers, Dataverse (`hard_hat_workers`) | CC0 | **yes** | H nH | 7,035 | 268 MB | no | yes |
| PPE_Detection, HF HB1204 (`hf_hb1204_ppe`) | CC BY 4.0 | **yes** | H nH S V E G P | 3,086 | 130 MB | no | yes |
| Construction PPE fruwx, HF vikasaarna (`hf_vikasaarna_ppe`) | MIT | **yes** | H nH S iF V P | 4,460 | 289 MB | no | yes |
| ppe-detection, HF VincentGOURBIN (`hf_vincent_ppe`) | CC BY 4.0 | **yes** | H nH V P | 3,712 (incl. 3x aug.) | 174 MB | no | yes |
| SHEL5K, Mendeley (`shel5k`) | CC BY 4.0 | **yes** | H nH P | 5,000 | 1.3 GB | browser | metadata yes, files Cloudflare-blocked |
| PPE 5-class, Mendeley (`mendeley_ppe_5class`) | CC BY 4.0 | **yes** | unverified (likely H nH V P) | 2,586 | 209 MB | browser | metadata yes, files blocked |
| PPE2286, Mendeley (`mendeley_ppe2286`) | CC BY 4.0 | **yes** | H nH V | 2,286 | 65 MB | browser | metadata yes, files blocked |
| Construction Site Safety latest, Roboflow (`roboflow_css`) | CC BY 4.0 (v1 confirmed) | unverified | H nH V M P | about 2,800 | about 200 MB | **Roboflow key** | no (403) |
| PPE dataset, Kaggle ndomalau (`kaggle_ndomalau_ppe`) | CC BY 4.0 | **yes** | H nH V P | 4,060 | 238 MB | **Kaggle key** | no (404 to curl) |
| shoes-and-barefoot, Roboflow (`rf_shoes_barefoot`) | unverified | unverified | S iF (barefoot, sandal/slipper, casual shoe) | about 515 | small | **Roboflow key** | no |
| safety-shoes-detection ljsov, Roboflow (`rf_safety_shoes_ljsov`) | Public Domain (snippet) | unverified | S iF (FlipFlops) | about 1,300 | small | **Roboflow key** | no |
| body_harness, Roboflow (`rf_body_harness`) | CC BY 4.0 (snippet) | unverified | Hn P | about 800 | small | **Roboflow key** | no |
| harness_detection coo5d, Roboflow (`rf_harness_coo5d`) | CC BY 4.0 (snippet) | unverified | Hn | about 1,430 | small | **Roboflow key** | no |
| harness dyxml, Roboflow (`rf_harness_dyxml`) | CC BY 4.0 (snippet) | unverified | Hn | about 1,000 | small | **Roboflow key** | no |
| Construction Workers 2, Roboflow (`rf_construction_workers_2`) | CC BY 4.0 (snippet) | unverified | Hn H nH V P | unverified | small | **Roboflow key** | no |
| EPP earmuff, Roboflow (`rf_epp_earmuff`) | CC BY 4.0 (snippet) | unverified | Ea | about 6,900 (verify) | ? | **Roboflow key** | no |
| ppe-dataset-for-workplace, Roboflow (`rf_siabar_workplace`) | CC BY 4.0 (snippet) | unverified | S Ea E G M | about 516 | small | **Roboflow key** | no |
| safety_earmuff-ppe, Roboflow (`rf_earmuff_7r1q3`) | MIT (snippet) | unverified | Ea | about 500 | small | **Roboflow key** | no |
| PPE zuljv (face shield/goggles/gloves), Roboflow (`rf_ppe_zuljv`) | CC BY 4.0 (snippet) | unverified | E G | unverified | ? | **Roboflow key** | no |
| glove-detection, Roboflow (`rf_glove_6wnaj`) | CC BY 4.0 (snippet) | unverified | G | unverified | ? | **Roboflow key** | no |
| mask-detection N95/respirator, Roboflow (`rf_mask_f3suo`) *trial* | CC BY 4.0 (snippet) | unverified | M (face close-ups) | unverified | ? | **Roboflow key** | no |
| **SH17** (`sh17`) *trial only* | **CC BY-NC-SA 4.0** | **no** | H nH S iF V E Ea M G P (all except harness) | 8,099 | 13.1 GB | **Kaggle key** | GitHub yes |
| 51ddhesh PPE, HF (`hf_51ddhesh_ppe`) *trial* | CC BY 4.0 on card, source not stated | unclear | V S M H E G | ? | 668 MB | no | yes |
| RF100 construction-safety, HF (`rf100_construction_safety`) *trial* | "cc" only | unclear | H nH V P | 1K to 10K | 151 MB | no | yes |
| SHWD (`shwd`) *trial* | MIT (repo); images scraped | unclear | H nH | 7,581 | ? | no (Google Drive) | yes |
| GDUT-HWD (`gdut_hwd`) *trial* | code Apache; data none | unclear | H nH | 3,174 | 647 MB | no (Drive) | GitHub yes |
| CHV (`chv`) | none stated | **no** | H V P | 1,330 | ? | no | yes |
| Pictor-v3 (`pictor_ppe`) | none stated | **no** | H V P | 774 public | ? | no | yes |
| SFCHD (`sfchd`), real CCTV | none stated | **no** (ask authors) | H nH V P | 12,373 | ? | no | yes |
| CHVG (`chvg`) | none stated | **no** | ? | ? | 104 MB | no | yes |
| PPE Kit, Kaggle (`kaggle_ppe_kit`) | "Unknown" | **no** | (same as Ultralytics) | ? | 170 MB | Kaggle | no |
| MOCS (`mocs`) | CC BY-NC 4.0 + form | **no** | P only | 41,668 | ? | request form | not checked |

Not used for other reasons:
- **Voxel51 / Kaggle andrewmvd hard-hat** (CC0): a 5,000-image subset of Hard Hat
  Workers. We take the Dataverse original or SHEL5K instead.
- **Kaggle Construction Site Safety** (CC BY 4.0): a copy of `roboflow_css`. Enable it
  instead if the owner has Kaggle but not Roboflow.
- **jhboyo/ppe-dataset**: an aggregation with unclear provenance.
- **hf-vision/hardhat**, **TheMrguiller/...**: no licence.

## Gaps (what public data does not cover)

| Need | Public coverage | Plan |
|---|---|---|
| **Indian sites** | **none found**: no public Indian construction PPE dataset on Kaggle, Mendeley, Zenodo, figshare or GitHub (one Chennai/Jharkhand UAV study has no download) | own photos (500 first), mandatory for val/test |
| harness | only small Roboflow sets (about 800 to 1,400 images each); one paper says no public harness set exists | Roboflow sets + own photos at height |
| improper footwear (chappal, barefoot) | only `rf_shoes_barefoot` (about 515) and FlipFlops; "no_shoes"/"no_boots" elsewhere | own photos are essential |
| ear protection | small Roboflow sets; SH17 (NC) | Roboflow sets + own photos near machines |
| saree / dhoti / cloth head cover | none | own photos |

## What the owner must download himself

**A. Free accounts and keys** (once). Put them in `/workspace/.env` on RunPod, never
on the command line (see README):

1. **Roboflow:** sign up at https://app.roboflow.com, then Settings > API Keys >
   copy the *Private API Key*. Set `ROBOFLOW_API_KEY=...`.
2. **Kaggle:** sign up at https://www.kaggle.com, then Settings > API Tokens >
   *Generate New Token*. Set `KAGGLE_API_TOKEN=...` (the legacy pair
   `KAGGLE_USERNAME` + `KAGGLE_KEY` from kaggle.json also works).
3. Hugging Face: not needed (none of our HF sets are gated). Set `HF_TOKEN` only to
   avoid rate limits.

**B. Before downloading, open each Roboflow page and check the licence shown on the
page.** If it says CC BY 4.0, MIT or Public Domain, set `commercial_use_ok: true` in
`configs/sources.yaml`. Then `python scripts/download_all.py` downloads them all.

| Source id | Page to open |
|---|---|
| roboflow_css | https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety |
| rf_shoes_barefoot | https://universe.roboflow.com/digitele-networks-qyanu/shoes-and-barefoot |
| rf_safety_shoes_ljsov | https://universe.roboflow.com/salman-hashmi-mytbv/safety-shoes-detection-ljsov |
| rf_body_harness | https://universe.roboflow.com/construction-images/body_harness |
| rf_harness_coo5d | https://universe.roboflow.com/harness-ptv9o/harness_detection-coo5d |
| rf_harness_dyxml | https://universe.roboflow.com/vgg2coco/harness-dyxml |
| rf_construction_workers_2 | https://universe.roboflow.com/fyp-h6hxz/construction-workers-2-gfmiz |
| rf_epp_earmuff | https://universe.roboflow.com/epp-lutdo/epp-bu89s |
| rf_siabar_workplace | https://universe.roboflow.com/siabar/ppe-dataset-for-workplace |
| rf_earmuff_7r1q3 | https://universe.roboflow.com/teste-roqse/safety_earmuff-ppe-7r1q3 |
| rf_ppe_zuljv | https://universe.roboflow.com/ppe-qjjkg/ppe-zuljv |
| rf_glove_6wnaj | https://universe.roboflow.com/agts1/glove-detection-6wnaj |
| rf_mask_f3suo (trial) | https://universe.roboflow.com/kku-ai-camp-luxxo/mask-detection-f3suo |

Kaggle (downloaded by script once the key is set):
- kaggle_ndomalau_ppe: https://www.kaggle.com/datasets/ndomalau/personal-protective-equipment-ppe-dataset
- sh17 (trial only, 13 GB, non-commercial): https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection

**C. Browser downloads.** Mendeley blocks scripts with a Cloudflare check. Download on
the laptop ("Download All"), then copy to the pod (`scp` or the RunPod file browser)
into `data/raw/<id>/` and unzip:

| Source id | Link |
|---|---|
| shel5k | https://data.mendeley.com/datasets/9rcv8mm682/4 |
| mendeley_ppe_5class | https://data.mendeley.com/datasets/8vf7z6v5sb/1 |
| mendeley_ppe2286 | https://data.mendeley.com/datasets/zkzghjvpn2 |

**D. Own site photos** (most important). Collect them with workers' written consent
(DPDP Act), label them to `docs/DATASET-SCHEMA.md`, export as COCO, and put them in
`data/raw/own_site/`.

**No account needed** (the script downloads these on RunPod): ultralytics_construction_ppe,
hf_keremberke_hardhat, hf_keremberke_ppe, hf_keremberke_css, hard_hat_workers,
hf_hb1204_ppe, hf_vikasaarna_ppe, hf_vincent_ppe. That is about 5 GB, roughly 51,000
images before dedupe.
