# Data

The datasets are public but are not included in this repository. Download them and place them as shown.

## Clinical: Kerala PCOS dataset

1. Download from Kaggle: https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos
2. Put `PCOS_data_without_infertility.xlsx` in `data/clinical/`.

541 women from ten hospitals in Kerala, India; 177 with PCOS. `clinical/prep.py` cleans the sheet `Full_new`, flags implausible values and maps 40 predictors to the five sources S1–S5. Another location can be set with the environment variable `PCOS_XLSX`.

## Ultrasound: PCOSGen

1. Download the **updated** train and test releases of PCOSGen (Handa et al.) from Zenodo. The training release is https://zenodo.org/records/10430727; find the test release by searching Zenodo for "PCOSGen test dataset".
2. Place them as
   ```
   work/ultrasound/data/updated train dataset/images/...      + class_label.xlsx
   work/ultrasound/data/updated test dataset/images/...       + class label.csv
   ```

4,668 images (3,200 train, 1,468 test) with two labels: normal / abnormal and PCO visible / not visible.
