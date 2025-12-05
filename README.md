# Multi-modal AI for Opportunistic Screening, Staging and Progression Risk Stratification of Steatotic Liver Disease



## Introduction
This is the official repository of MAOSS

**Multi-modal AI for Opportunistic Screening, Staging and Progression Risk Stratification of Steatotic Liver Disease** 


## Installation Guide:
The code is based on Python 3.8.0

1. Clone the repository

2. Create the environment and instal dependices.
```bash
conda env create -f environment.yml
```
Typically, it will take few minutes to complete the installation.

3. Install pytorch
```bash
conda install pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=10.2 -c pytorch
```

## Run

#### CT data preprocessing:
1. run ```./datasets/dataset_custom.py``` cropping 3D liver image (Supplementary Section 1. Liver image preprocessing)
2. run ```./datasets/extract_biometry.py``` extracting conventional CT-based biomarkers (Describing in Supplementary Section 3.)
3. run ```./datasets/ct_markers_utils.py``` extracting CT-based biomarkers for fibrosis assessment specifically LSVR (liver-segment volume ratio), LSN (liver surface nodularity), SV(splenic volume).

#### Run the following command for testing:
```bash
bash demo.sh
```
swap the "main" in demo.sh to run different versions of models, 

main.py- to run the MAOSS ssessing steatosis and fibrosis jointly 

Modifying the arguments to fit your local env:.<br>
```--test_path```: path to test datasets.<br>
```--ctbio_path```: path to json files produced by running ```./datasets/extract_biometry.py``` containing CT biomarkers.<br>
```--labo_path```: path to .xlsx file containing the laboratory results and gold standard ground truth.<br>
```--model_path```: path to model checkpoints (5 folds) for testing. <br>
```--res_path```: path to save results, including all_probs.npy: output ordinal scores for each fold; probs.npy: averaged the 5-folds outputs; <br>
     distfeats.npy: currated distllation token features; feats.npy: ordinal regression token features;<br>
```--with_dist```: True to save currated distllation token feature <br>

#### Run the following command for ploting MAOSS saliency:
```bash
python saliency.py
```
