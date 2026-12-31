# Results of the study

These files hold the numbers that the study's own runs saved. They have the same form as the files that the scripts write to
`work/scores`, so that the tables and figures can be drawn without the photographs and without training. The locked test
was scored once.

| File | Written by step | Decimals, and what is missing |
| --- | --- | --- |
| `dataset_and_split.csv` | 2 | counts |
| `locked_test_people.csv` | 2 | the 176 people of the locked test, with the photographs and boxes of the main analysis |
| `development_map50.csv` | 4 | 3 decimals (repeats: 4) |
| `development_people.csv` | 4 | answers for the repeats of four models; the first starts are not in the file |
| `cutoffs.json` | 4 | 4 decimals; the study used the full numbers |
| `locked_map50.csv` | 6 | 3 decimals |
| `locked_differences.csv` | 6 | 6 decimals; three measures, all people |
| `locked_two_answers.csv` | 6 | 3 decimals; all people |
| `locked_three_answers.csv` | 6 | counts; all people, and people on unseen phones |
| `by_phone.csv`, `calibration.csv`, `found_by_box_size.csv` | 7 | full or 6 decimals |
| `server_time.csv` | 7 | plus the minutes per training from step 3 |
| `published_split.csv` | 8 | 3 decimals |
| `android_files.csv` | 9 | mAP50 with 4 decimals |
| `phones/` | phone test | output of the test program on two phones, and all detections of LiteCariesNet on the Infinix |
| `design_variants.csv` | 10 | 3 decimals; five more comparisons than S5 Table |

Rounded to 3 decimals, these numbers are the ones in the tables of the article.

The curves of S1, S2 and S4 Fig are not in this folder. Step 7 calculates them from your own run.

In `locked_test_people.csv`, 24 people have no box, but the article counts 23 without marked caries. One person has marked caries
only in photographs taken with a cheek retractor, which the main analysis leaves out. This person counts as a person with caries.

The file with the detections in `phones/` also holds the boxes of the dentists (`dentists`), converted to pixels of the 640 x 480
pictures. They come from the dataset of Ahmed et al., Zenodo record [14827784](https://zenodo.org/records/14827784), CC BY 4.0.
