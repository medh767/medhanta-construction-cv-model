# Dataset schema

Source: *Construction Site PPE Compliance: Computer Vision Dataset Plan*, v1.0, 11 Dec 2026,
sections 4 to 10. Fields marked **(added)** are not in the plan. The code needs them to
train on mixed public sources. The plan's fields are unchanged.

Format: **COCO JSON**. Boxes are in pixels as `[x, y, width, height]`. There are three
record types: Image, Person and PPE item. Persons and PPE items are both COCO
`annotations`. A person is an annotation with category `person` (id 11). Every
annotation keeps its schema fields in an `attributes` object.

## Categories (`configs/classes.yaml`; ids are fixed and only ever appended)

| id | name | item | polarity | subtypes |
|---|---|---|---|---|
| 1 | helmet | helmet | positive | hard_hat, with_chin_strap |
| 2 | no_helmet | helmet | negative | bare_head, cap_hat, cloth_turban_scarf |
| 3 | safety_shoes | footwear | positive | shoe, gumboot |
| 4 | improper_footwear | footwear | negative | barefoot, chappal_sandal, ordinary_shoe |
| 5 | vest | vest | positive | vest, jacket |
| 6 | harness | harness | positive | full_body, waist_belt |
| 7 | eye_protection | eye | positive | goggles, face_shield, welding_mask |
| 8 | ear_protection | ear | positive | muffs, plugs |
| 9 | mask | mask | positive | dust_mask, respirator, cloth_cover |
| 10 | gloves | gloves | positive | cotton, leather, rubber, welding |
| 11 | person | (the Person record) | | |

## Image (`images[]`)

| Attribute | Allowed values |
|---|---|
| id (`image_id`) | unique whole number |
| file_name | text, e.g. `site03_cam2_20261211_101500.jpg` |
| width, height | pixels, whole number ≥ 320 (`merge_and_split.py --min-side`) |
| source | own_site / roboflow_css / kaggle_helmet / sh17 / other_public |
| licence | own_consented / CC-BY-4.0 / CC0 / CC-BY-NC-SA / other (code also writes MIT) |
| commercial_use_ok | yes / no |
| site_type | building / road_highway / bridge_flyover / metro_rail / industrial / other |
| region | india / other |
| camera_view | gate_kiosk / cctv_high / cctv_eye_level / handheld / drone |
| time_of_day | day / dusk_dawn / night_lit |
| lighting | good / low / backlit / harsh_sun |
| weather | clear / rain / fog_dust |
| crowd_level | 1 / 2-5 / 6-15 / 16+ |
| split | train / val / test (written by merge_and_split; folder name `valid` = val) |
| annotator_id | text |
| review_status | draft / reviewed / rejected (rejected images are never used) |
| **source_id** (added) | our id from `configs/sources.yaml`, e.g. `hf_keremberke_ppe` |
| **site_id** (added) | split key. Own data: one id per physical site. Public data: source + original file stem without frame numbers, so frames of one video stay together |
| **labelled_categories** (added) | category ids that are boxed exhaustively in this image (from the source's `labels`). Any category not in this list is **unknown**, not absent |
| **pseudo_labelled_categories** (added) | ids filled in by a teacher model (`pseudo_label.py`) |
| **status_hints** (added) | `[{bbox, item, status}]` from public "NO-xxx" boxes, e.g. `NO-Safety Vest` gives `{item: vest, status: not_worn}` |
| **orig_split**, **orig_file_name** (added) | the split and path in the source dataset, kept for tracing |

## Person (annotation with `category_id = 11`, fields in `attributes`)

| Attribute | Allowed values |
|---|---|
| person_id | unique within the image |
| bbox | x, y, width, height (pixels) |
| occlusion | none / partial (< 50% hidden) / heavy (≥ 50%) |
| truncated | yes / no (cut by image edge) |
| distance | near (> 300 px tall) / mid (100 to 300 px) / far (< 100 px) |
| posture | standing / bending / sitting_kneeling / climbing / lying |
| at_height | yes / no / unknown |
| activity | general / welding / cutting_grinding / drilling_breaking / concrete_cement / material_handling / driving_operating / painting_chemical / unknown |
| clothing | shirt_trousers / saree / salwar / dhoti_lungi / coverall / other |
| visible_head, visible_eyes, visible_ears, visible_nose_mouth, visible_torso, visible_hands, visible_feet | yes / no |
| helmet_status, footwear_status, vest_status, harness_status, eye_status, ear_status, mask_status, gloves_status | worn / not_worn / not_visible |

## PPE item (annotation with `category_id` 1 to 10, fields in `attributes`)

| Attribute | Allowed values |
|---|---|
| item_id | unique within the image |
| person_id | wearer's person_id, or none |
| category | one of the 10 categories (`category_id`) |
| bbox | x, y, width, height (pixels) |
| occlusion | none / partial / heavy |
| worn_correctly | yes / no / unknown |
| subtype | see the table above |
| colour | white / yellow / green / red / blue / orange / other |
| **raw_class** (added) | class name in the source dataset |
| **pseudo**, **score**, **teacher** (added, top level) | `pseudo: true` for teacher boxes, with the teacher score |
| **iscrowd** (COCO) | 1 = ignore region (uncertain teacher box). Never trained as an object or as background, and never scored |

## Labelling rules (plan section 9)

1. Box every person. A person under 30 px tall gets distance = far, and their item boxes are optional.
2. Item boxes cover only the item, not the body part.
3. Use `not_worn` only when the body part is clearly visible. Otherwise use `not_visible`.
4. A helmet held in the hand is linked to the person with worn_correctly = no.
5. Split by site, not by image: one site never appears in both train and test (`site_id`).
6. Every image is reviewed by a second person before use (review_status = reviewed).

Labelling tool: CVAT or Label Studio. Set up the categories above with their attributes
as label attributes, and export as COCO 1.0. CVAT writes attributes into
`annotations[].attributes`, which is what `convert_to_coco.py` reads. Put image-level
fields (site_id, lighting ...) into the image records, either with a small CSV join
before conversion or as CVAT tags.

## Target size (first trial, plan section 10)

| Category | Minimum boxes |
|---|---|
| helmet, no_helmet, vest | 2,000 each |
| safety_shoes, improper_footwear | 1,000 each |
| harness, mask, gloves | 500 each |
| eye_protection, ear_protection | 300 each |
| Own Indian site photos | 500 images, fully labelled to this schema |

`merge_and_split.py` writes `split_report.json` with the box counts per class and split.
Check it against this table.
