# LiteCariesNet

Code of the study on a lightweight model that finds dental caries in smartphone photographs and runs on the phone itself.
LiteCariesNet has 433,224 parameters. From all photographs of a person it gives one of three answers: *possible caries, see a
dentist*, *not sure*, or *no visible caries*.

The repository holds every step from the public photographs to the tables and figures of the article: grouping of photographs by
person, the split by person, training of LiteCariesNet and seven compared models, the choice of cut-offs, the locked test, the
conversion for Android, and the tests on two phones.

> For research only. LiteCariesNet is not a medical device and does not replace a dentist.

| 176 people of the locked test, new to the models | Parameters, millions | Android file, MB | mAP50 (95% CI) | Time on a phone, ms |
| --- | --- | --- | --- | --- |
| **LiteCariesNet** | **0.43** | **1.82** | **0.879 (0.855 to 0.900)** | **34.5** |
| YOLO11n | 2.59 | 10.51 | 0.878 (0.848 to 0.901) | 103.1 |
| YOLO26n | 2.50 | 9.72 | 0.880 (0.850 to 0.903) | 88.8 |
| YOLOv8s | 11.14 | 44.62 | 0.875 (0.846 to 0.898) | 371.7 |

Time: one photograph, 4 threads, Infinix Note 30 Pro. On photographs from two phone models that were never used in training,
LiteCariesNet scored 0.814 (0.761 to 0.858), and all compared models scored lower there too.

## Folders

| Folder | What is in it |
| --- | --- |
| `litecariesnet/` | the model, data preparation, training, scoring and the three answers |
| `scripts/` | the steps of the study, numbered in the order in which they run |
| `compared_models/` | the seven compared models; everything that uses Ultralytics is in `ultralytics_agpl/` |
| `design_variants/` | design ideas that were tested and left out (S5 Table); LiteCariesNet does not need them |
| `phone_test/` | the test on an Android phone, with its own instructions |
| `figures/` | programs that draw the figures and tables |
| `results/` | the numbers of the study, see [results/README.md](results/README.md) |
| `weights/` | the trained weights of LiteCariesNet: `litecariesnet.pt` (PyTorch) and `litecariesnet.tflite` (Android) |
| `notebooks/` | a notebook that goes through all steps |
| `tools/` | the search for visits of one person that were stored under two numbers |
| `tests/` | short checks that need no photographs and no graphics card |
| `LICENSE` | the GNU Affero General Public License, version 3 |

## Setup

Python 3.13 was used. Training needs a graphics card; the study used two NVIDIA T4. All other steps run on a normal computer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-compared-models.txt     # YOLO models and RT-DETR-L
pip install -r requirements-android.txt             # step 9 only
python -m pytest tests               # about one minute
```

## Try it without training

Draw the tables and figures from the saved numbers of the study:

```bash
python figures/make_tables.py            # to work/tables_of_the_article
python figures/draw_result_figures.py    # to work/figures
```

With the trained weights in `weights/`, get an answer for one person from any number of photographs:

```bash
python scripts/answer_one_person.py front.jpg upper.jpg lower.jpg --draw work/answer
```

## All steps

The photographs are the public *Annotated Intraoral Image Dataset for Dental Caries Detection*, Zenodo record
[14827784](https://zenodo.org/records/14827784) (CC BY 4.0). They are not part of this repository; step 1 downloads them.
Every script takes `--data` (default `data`) and `--work` (default `work`). Finished trainings are kept, so an interrupted
step goes on when it is started again.

```bash
python scripts/01_download_dataset.py            # photographs and boxes of the dentists
python scripts/02_people_and_split.py            # who is on which photograph; development parts and locked test
python scripts/03_train_development.py           # 8 models x 4 parts
python scripts/03_train_development.py --repeats # 4 models with two more random starts
python scripts/04_analyze_development.py         # mAP50 and cut-offs; prints the MD5 checksum of the cut-offs
python scripts/05_train_final.py                 # 8 models on all development people, 3 random starts
python scripts/06_locked_test.py --cutoffs-md5 <checksum from step 4>
python scripts/07_extra_analyses.py              # by phone, curves, calibration, net benefit, box size, server time
python scripts/08_published_split.py             # published split against a split by person
python scripts/09_export_android.py              # 32-bit files and the package for the phones
```

Then follow [phone_test/README.md](phone_test/README.md) for the two phones. The design ideas (S5 Table) are in
`scripts/10_design_variants.py --round 1|2|3|full`; its first lines say what rounds 1 and 2 need in addition.

`--steps 30` in steps 3 and 5 makes very short trainings, only to see that everything runs. On one T4, a full training takes 11
minutes for LiteCariesNet, 15 to 43 minutes for the YOLO models and SSDLite, and 110 minutes for RT-DETR-L. That is about 17 hours
for the 32 trainings of step 3.

**The locked test.** In the study, the 176 people were scored once, after the design, the answer rule and the cut-offs had been
fixed. Step 6 scores nothing if a training is missing or if the cut-offs are not the ones whose checksum you give. If you change the
model, compare your versions with step 4 and leave the locked test for the end.

## Which program makes which table and figure

`figures/make_tables.py` writes every table with results, and `figures/draw_result_figures.py` draws the result figures. Both read
`results/`, or your own run with `--scores work/scores --phones <folder with the phone results>`.

| In the article | Numbers from step | Made by |
| --- | --- | --- |
| Fig 1 (photographs), Fig 8 (examples with score maps) | 2; 5 and 7 | `figures/draw_photo_figures.py` |
| Fig 4 (accuracy, size, time) | 6, 7, phone test | `draw_result_figures.py` |
| Fig 5 (by phone; speed on two phones) | 7, phone test | `draw_result_figures.py` |
| Fig 6 (differences), Fig 7 (three answers) | 6 | `draw_result_figures.py` |
| Table 2 (photographs, people, split) | 2 | `make_tables.py` |
| Table 3 (training settings), S1 and S2 Table | | `litecariesnet/settings.py`, `litecariesnet/augment.py`, `compared_models/` |
| Table 4 (locked test) | 6, 7, 9 | `make_tables.py` |
| Table 5 (by phone), Table 7 (three answers) | 6, 7 | `make_tables.py` |
| Table 6 (speed, memory, accuracy on phones) | 9, phone test | `make_tables.py` |
| S3 Table (development people, repeats) | 4 | `make_tables.py` |
| S4 Table (published split) | 8 | `make_tables.py` |
| S5 Table (design ideas) | 10 | `make_tables.py` |
| S6 Table (two answers), S7 Table (unseen phones), S8 Table (retractor) | 6 | `make_tables.py` |
| S9 Table and S7 Fig (five minutes of use, battery temperature) | phone test | `make_tables.py`, `draw_result_figures.py` |
| S1 Fig (ROC, precision-recall), S2 Fig (false detections), S4 Fig (decision curve) | 7 | `draw_result_figures.py`, only with your own run |
| S3 Fig (calibration), S5 Fig (box size) | 7 | `draw_result_figures.py` |
| S6 Fig (retractor) | 6 | `draw_result_figures.py` |

Table 1 lists published studies, and Fig 2 (overview) and Fig 3 (architecture) are diagrams. They have no program here.

## What to expect

- **Step 2:** 6,196 photographs of 651 people, 51 of them without marked caries. Development: 475 people and 4,671 photographs.
  Locked test: 176 people and 1,525 photographs. The script compares the locked people with `results/locked_test_people.csv`.
- **Step 4:** LiteCariesNet 0.894 (0.879 to 0.909); cut-offs near 0.480 and 0.621.
- **Step 6:** LiteCariesNet 0.879 (0.855 to 0.900) on 1,012 photographs. Of 153 people with marked caries, about 135 are
  told to see a dentist, 13 get *not sure*, and 6 get *no visible caries*.
- **Step 9:** a file of about 1.8 MB for LiteCariesNet, with the same scores as the model.

A new training will not repeat these numbers to the last digit, because graphics cards add numbers in a changing order. In the study,
three random starts of LiteCariesNet gave 0.894, 0.890 and 0.888 on the development people.

## Good to know

- **People.** The dataset has no person numbers. People were found from the visit number and time in the file names:
  consecutive visits with and without a retractor less than 40 minutes apart in the main part, and visits less than 15 minutes
  apart on the same phone in the pilot part. 28 interrupted visits were joined after a visual comparison of the teeth, which was
  made by an AI tool and not by a dentist.
- **Order of the split.** The locked people were drawn before these 28 joins. A joined person went to the locked test only if no
  part of their photographs was already in use for development.
- **Random starts.** The seed is 2027 plus the part number, plus 100 for each repeat. The final trainings have part number −1:
  their seeds are 2026, 2126 and 2226.
- **YOLO26n** normally shifts the weight between its two prediction heads during training. In the training loop used here, the
  weights stayed at 0.8 and 0.2. The effect on its score is not known.
- **Starting weights** are downloaded at the first training. If a line says `WARNING: the published backbone weights could not be
  loaded`, stop and check the internet connection, because the model would start from random numbers.
- **Shared settings.** All models saw the same photographs, steps and augmentation. These settings were not tuned for the compared
  models.
- **Photographs with a cheek retractor** were used in training. The main analysis leaves out those that are marked as such.

## License

Copyright (C) 2026 Md Istiak Ahamed

The code and the trained weights in this repository are free software under version 3 of the GNU Affero General Public License
(AGPL-3.0). The full text is in [LICENSE](LICENSE). You may use, change and share them. If you share a changed version, or let others
use it over a network, you must offer them its source code under the same license. There is no warranty.

Parts from others keep their own licenses:

- **Photographs and boxes of the dataset:** Ahmed et al., Zenodo record [14827784](https://zenodo.org/records/14827784), CC BY 4.0.
  The photographs are not in this repository. The boxes of the dentists for the 1,012 photographs of the main analysis are in
  `results/phones/detections_LiteCariesNet_Infinix-Note-30-Pro.json`, in the pixels of the 640 x 480 pictures.
- **Ultralytics library,** used in `compared_models/ultralytics_agpl/`: AGPL-3.0.
- **Published starting weights** (MobileNetV4 from `timm`, SSDLite from `torchvision`, YOLO and RT-DETR from Ultralytics): the scripts
  download them, and the licenses of their owners apply.

## Citation

Article: not published yet; the reference will be added here. `CITATION.cff` holds the reference of this code.

Please cite the dataset as well: Ahmed SMF, Ghori MH, Khalid A, Nooruddin A, Adnan N, Lal A, Umer F. Annotated intraoral image dataset
for dental caries detection. Sci Data. 2025;12:1297. [doi.org/10.1038/s41597-025-05647-9](https://doi.org/10.1038/s41597-025-05647-9)
