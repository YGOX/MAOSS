import pdb

import numpy as np
import glob
import os
import json
from sklearn import metrics
import re
import cv2
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report, roc_curve, auc, balanced_accuracy_score, f1_score
import pandas as pd
from scipy.stats import shapiro
from scipy import stats
from statsmodels.stats.inter_rater import fleiss_kappa
import matplotlib.pyplot as plt
import seaborn as sns
from datasets.dataset_custom import Synapse_dataset, RandomGenerator, Steatosis_dataset, PadSequence, nongold_dataset, \
    unifesp_dataset, fibrosis_clinical_test, \
    fibrosis_dataset, RandomGenerator_test, fibrosis_bio_dataset, fibrosis_clinical_testbio, fibrosis_testbio, \
    fibrosis_testbio_follow, fibrosis_external, fibrosis_changhai, multitask_testbio, fibrosis_imageonly, \
    unifesp_dataset, \
    steatosis_changhai_ZY_MZ_JZ, steatosis_changhai_TJ, steatosis_extra_test, steatosis_gulou
from torch.utils.data import DataLoader
from collections import defaultdict
import plotly.graph_objects as go
from scipy.stats import norm
from scipy.stats import mannwhitneyu
from MLstatkit.stats import Delong_test
from scipy.stats import permutation_test


#########################
# random shuffle dat.csv##
#########################
# df = pd.read_csv('./steato_extra/dat.csv')
# shuffled_df = df.sample(frac=1, random_state=165).reset_index(drop=True)
# shuffled_df.to_csv('./steato_extra/dat_shuff.csv', index=False)
# import pdb
# pdb.set_trace()

def bootstrap_coef_intercept(x, y, iterations=1000, ci=95):
    bootstrap_inter = []
    bootstrap_coef = []
    n_samples = len(y)

    for _ in range(iterations):
        # Randomly select indices with replacement
        indices = np.random.choice(range(n_samples), size=n_samples, replace=True)
        # Create the bootstrap sample
        bootstrap_x = x[indices]
        bootstrap_y = y[indices]
        # Calculate the metric
        slope, intercept, r_value, p_value, std_err = stats.linregress(bootstrap_x, bootstrap_y)
        bootstrap_inter.append(intercept)
        bootstrap_coef.append(slope)

    lower_inter = np.percentile(bootstrap_inter, (100 - ci) / 2)
    upper_inter = np.percentile(bootstrap_inter, 100 - (100 - ci) / 2)
    lower_coef = np.percentile(bootstrap_coef, (100 - ci) / 2)
    upper_coef = np.percentile(bootstrap_coef, 100 - (100 - ci) / 2)
    return np.mean(bootstrap_inter), lower_inter, upper_inter, np.mean(bootstrap_coef), lower_coef, upper_coef


def bootstrap_confidence_interval(y_true, y_pred, metric_func, iterations=1000, ci=95):
    bootstrap_metrics = []
    n_samples = len(y_true)

    for _ in range(iterations):
        # Randomly select indices with replacement
        indices = np.random.choice(range(n_samples), size=n_samples, replace=True)
        # Create the bootstrap sample
        bootstrap_true = y_true[indices]
        bootstrap_pred = y_pred[indices]
        # Calculate the metric
        metric_value = metric_func(bootstrap_true, bootstrap_pred)
        bootstrap_metrics.append(metric_value)

    # Calculate the confidence interval
    lower_bound = np.percentile(bootstrap_metrics, (100 - ci) / 2)
    upper_bound = np.percentile(bootstrap_metrics, 100 - (100 - ci) / 2)

    return lower_bound, upper_bound, bootstrap_metrics


def read_image(im_path):
    vol = load_sitk_vol(im_path)
    spacing = vol.GetSpacing()
    origin = vol.GetOrigin()
    direc = vol.GetDirection()

    if direc != (1, 0, 0, 0, 1, 0, 0, 0, 1):
        # get image data
        image_out = sitk.GetImageFromArray(sitk.GetArrayFromImage(vol))

        # setup other image characteristics
        image_out.SetOrigin(vol.GetOrigin())
        image_out.SetSpacing(vol.GetSpacing())
        # set to RAI
        image_out.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        vol = image_out
        direc = vol.GetDirection()

    vol = sitk.GetArrayFromImage(vol)
    if not np.all(np.array(direc) == np.eye(3).ravel()):
        vol, direc = adjust_direction(im_path, vol, direc)
    return vol, dict(im_path=im_path, spacing=spacing, origin=origin, direction=direc)


def adjust_direction(fn, vol, direc):
    direc = np.reshape(direc, (3, 3))
    print(f"{fn} has direction {direc}.")
    flag = False
    # assert np.max(np.abs(np.abs(direc) - np.eye(3))) < .1, f'unsupported direction!'
    for axis in range(3):
        if direc[axis, axis] == -1:
            vol = np.flip(vol, 2 - axis)
            direc[axis, axis] = 1
            print(f"axis {axis} is flipped.")
            flag = True
    if flag:
        vol = vol.copy()
        print(
            'Caution: The image has been flipped, the predicted boxes are based on the flipped coordinates (RAI direction)')
    return vol, direc



def check_normality(data):
    # Perform the Shapiro-Wilk test for normality
    stat, p_value = shapiro(data)

    # Output the statistics
    # print('Statistics=%.3f, p-value=%.3f' % (stat, p_value))

    # Interpret the results
    alpha = 0.05
    if p_value > alpha:
        # print('Sample looks Gaussian (fail to reject H0)')
        return True
    else:
        # print('Sample does not look Gaussian (reject H0)')
        return False




def statistical_tests(boots, boots1):
    if check_normality(boots) and check_normality(boots1):
        st, pv = welch_ttest(boots, boots1)
    else:
        st, pv = manwhitney_utest(boots, boots1)
        # print(res[k], res1[k])
        # ax= fig.add_subplot(n_rows, n_cols, cont)
        # ax.hist(v, bins=50, alpha=0.5, color='red', label='MOE', edgecolor='black')
        # ax.hist(boots1[k], bins=50, alpha=0.5, color='green', label='w/o MOE', edgecolor='black')
        # ax.set_title(k)
        # ax.legend()
        # cont+=1
    # plt.show()
    return st, pv


def manwhitney_utest(data1, data2):
    u_statistic, u_p_value = stats.mannwhitneyu(data1, data2, alternative='two-sided')
    print(f'Mann-Whitney U statistic: {u_statistic}, p-value: {u_p_value}')
    return u_statistic, u_p_value


def welch_ttest(data1, data2):
    t_statistic, t_p_value = stats.ttest_ind(data1, data2)
    print(f'Welch\'s t statistic: {t_statistic}, p-value: {t_p_value}')
    return t_statistic, t_p_value


def calculate_specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp)
    return specificity


def calculate_sensitivity(y_true, y_pred):
    sensitivity = metrics.recall_score(y_true, y_pred)
    return sensitivity


def calculate_accuracy(y_true, y_pred):
    accuracy = metrics.accuracy_score(y_true, y_pred)
    return accuracy


def calculate_balanced_accuracy(y_true, y_pred):
    baccuracy = balanced_accuracy_score(y_true, y_pred)
    return baccuracy


def calculate_auroc(y_true, probs):
    auc = metrics.roc_auc_score(y_true, probs)
    return auc


def calculate_ppv(y_true, y_pred):
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()
    PPV = tp / (tp + fp)
    return PPV


def calculate_npv(y_true, y_pred):
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()
    NPV = tn / (tn + fn)
    return NPV


def calculate_fpr(y_true, y_pred):
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()
    FPR = fp / (fp + tn)
    return FPR


def calculate_fnr(y_true, y_pred):
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, y_pred).ravel()
    FNR = fn / (fn + tp)
    return FNR


def calculate_f1(y_true, y_pred):
    cls_report = metrics.classification_report(y_true, y_pred, digits=3, output_dict=True)
    f1 = cls_report['weighted avg']['f1-score']
    return f1


def bootstrap_confidence_interval_stratified(y_true, y_pred, metric_func, iterations=1000, ci=95):
    """
    Calculates bootstrap confidence interval using stratified sampling with oversampling,
    robust to single-class resamples.

    Args:
        y_true (np.array): True labels.
        y_pred (np.array): Predicted probabilities or scores.
        metric_func (callable): The metric function to apply (e.g., roc_auc_score).
        iterations (int): Number of bootstrap iterations.
        ci (int): Confidence interval percentage (e.g., 95).

    Returns:
        tuple: Lower bound, upper bound, and list of all bootstrap metric values.
    """
    bootstrap_metrics = []

    # Separate samples by class
    indices_class_0 = np.where(y_true == 0)[0]
    indices_class_1 = np.where(y_true == 1)[0]

    # Get the number of samples in each class
    n_class_0 = len(indices_class_0)
    n_class_1 = len(indices_class_1)

    # Check if a class is missing; if so, raise an error
    if n_class_0 == 0 or n_class_1 == 0:
        raise ValueError("Original data must contain at least one sample from each class.")

    # Determine the target number of samples for each class in the resample
    # Here, we match the size of the majority class to prevent undersampling
    n_resample_0 = n_class_0
    n_resample_1 = n_class_1

    for _ in range(iterations):
        # Stratified sampling with replacement
        resample_indices_0 = np.random.choice(indices_class_0, size=n_resample_0, replace=True)
        resample_indices_1 = np.random.choice(indices_class_1, size=n_resample_1, replace=True)

        # Combine resampled indices and create the bootstrap sample
        bootstrap_indices = np.concatenate([resample_indices_0, resample_indices_1])
        bootstrap_true = y_true[bootstrap_indices]
        bootstrap_pred = y_pred[bootstrap_indices]

        # Calculate the metric
        metric_value = metric_func(bootstrap_true, bootstrap_pred)
        bootstrap_metrics.append(metric_value)

    # Calculate the confidence interval
    alpha = (100 - ci) / 2
    lower_bound = np.percentile(bootstrap_metrics, alpha)
    upper_bound = np.percentile(bootstrap_metrics, 100 - alpha)

    return lower_bound, upper_bound, bootstrap_metrics


#########################################################
##################preocess reader results################
#########################################################
def compute_metrics_steatosis(gt, pred, level):
    if gt.dtype == 'float' or gt.dtype == 'int':
        gtall = gt
    else:
        gtall = []
        for k, v in gt.tolist().items():
            gtall.append(v)
        gtall = np.array(gtall)
    binarized_gt = np.where(gtall >= level, 1, 0)
    binarized_pred = np.where(pred >= level, 1, 0)

    met_cal = [calculate_accuracy, calculate_balanced_accuracy, calculate_sensitivity, calculate_specificity,
               calculate_ppv, calculate_npv, calculate_f1]
    met_name = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "ppv", "npv", "f1"]

    #############
    ##bootstrap##
    #############
    resmap = {}
    bootres = {}
    for met, na in zip(met_cal, met_name):
        lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
            binarized_gt, binarized_pred, met, iterations=1000, ci=95
        )
        bootres[na] = bootstrap_
        resmap[na] = [np.mean(bootstrap_), lower_ci, upper_ci, np.std(bootstrap_)]

    aucboots = [(a + b) / 2 for a, b in zip(bootres['sensitivity'], bootres['specificity'])]
    ci = 95
    lower_ci = np.percentile(aucboots, (100 - ci) / 2)
    upper_ci = np.percentile(aucboots, 100 - (100 - ci) / 2)
    resmap['auc'] = [np.mean(aucboots), lower_ci, upper_ci]
    # # plt.hist(bootstrap_accuracy, bins=100, alpha=0.5, color='blue', edgecolor='black')
    # # plt.show()

    tn, fp, fn, tp = metrics.confusion_matrix(binarized_gt, binarized_pred).ravel()
    # print(cohen_kappa_score(binarized_pred,binarized_gt))
    print(confusion_matrix(binarized_gt, binarized_pred))
    elements = np.equal(binarized_gt, binarized_pred)

    PPV = tp / (tp + fp)
    NPV = tn / (tn + fn)
    false_positives = [i for i in range(len(binarized_pred)) if binarized_pred[i] == 1 and binarized_gt[i] == 0]
    false_negatives = [i for i in range(len(binarized_pred)) if binarized_pred[i] == 0 and binarized_gt[i] == 1]

    cls_report = metrics.classification_report(binarized_gt, binarized_pred, digits=3, output_dict=True)
    print(metrics.classification_report(binarized_gt, binarized_pred, digits=3))

    acc = metrics.accuracy_score(binarized_gt, binarized_pred)
    bacc = balanced_accuracy_score(binarized_gt, binarized_pred)
    sensitivity = metrics.recall_score(binarized_gt, binarized_pred)
    specificity = tn / (tn + fp)
    auc = (sensitivity + specificity) / 2

    # fpr, tpr, thresholds = metrics.roc_curve(binarized_gt, prob_col)
    # sens, specs = tpr, 1 - fpr
    # sen90_ind= np.where(sens>0.9)[0][0]
    # spe90_ind= np.where(specs>0.9)[-1][-1]
    #
    # youden_ind = sens + specs - 1
    # max_youden_ind = np.argmax(youden_ind)  #
    # partial_auc = metrics.roc_auc_score(binarized_gt, prob_col, max_fpr=0.3)
    # auc = metrics.roc_auc_score(binarized_gt, prob_col, average='weighted')
    f1 = cls_report['weighted avg']['f1-score']
    print("sensitivity:{}".format(sensitivity), "specificity:{}".format(specificity), "accuracy:{}".format(acc),
          "BACC:{}".format(bacc), "AUROC:{}".format(auc), "PPV:{}".format(PPV), "NPV:{}".format(NPV),
          "F1:{}".format(f1))
    return bootres, resmap


def mean_metrics_steatosis(gt, pred):
    if gt.dtype == 'float' or gt.dtype == 'int':
        gtall = gt
    else:
        gtall = []
        for k, v in gt.tolist().items():
            gtall.append(v)
        gtall = np.array(gtall)

    binarized_gt, binarized_pred = [], []
    for i in range(1, 4):
        gtt = np.where(gtall >= i, 1, 0).tolist()
        binarized_gt += gtt
        ppr = np.where(pred >= i, 1, 0).tolist()
        binarized_pred += ppr
    binarized_gt, binarized_pred = np.array(binarized_gt), np.array(binarized_pred)

    met_cal = [calculate_accuracy, calculate_balanced_accuracy, calculate_sensitivity, calculate_specificity,
               calculate_ppv, calculate_npv, calculate_f1]
    met_name = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "ppv", "npv", "f1"]

    #############
    ##bootstrap##
    #############
    resmap = {}
    bootres = {}
    for met, na in zip(met_cal, met_name):
        lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
            binarized_gt, binarized_pred, met, iterations=1000, ci=95
        )
        bootres[na] = bootstrap_
        resmap[na] = [np.mean(bootstrap_), lower_ci, upper_ci]

    aucboots = [(a + b) / 2 for a, b in zip(bootres['sensitivity'], bootres['specificity'])]
    ci = 95
    lower_ci = np.percentile(aucboots, (100 - ci) / 2)
    upper_ci = np.percentile(aucboots, 100 - (100 - ci) / 2)
    resmap['auc'] = [np.mean(aucboots), lower_ci, upper_ci]
    # # plt.hist(bootstrap_accuracy, bins=100, alpha=0.5, color='blue', edgecolor='black')
    # # plt.show()

    tn, fp, fn, tp = metrics.confusion_matrix(binarized_gt, binarized_pred).ravel()
    # print(cohen_kappa_score(binarized_pred,binarized_gt))
    print(confusion_matrix(binarized_gt, binarized_pred))
    elements = np.equal(binarized_gt, binarized_pred)

    PPV = tp / (tp + fp)
    NPV = tn / (tn + fn)
    false_positives = [i for i in range(len(binarized_pred)) if binarized_pred[i] == 1 and binarized_gt[i] == 0]
    false_negatives = [i for i in range(len(binarized_pred)) if binarized_pred[i] == 0 and binarized_gt[i] == 1]

    cls_report = metrics.classification_report(binarized_gt, binarized_pred, digits=3, output_dict=True)
    print(metrics.classification_report(binarized_gt, binarized_pred, digits=3))

    acc = metrics.accuracy_score(binarized_gt, binarized_pred)
    bacc = balanced_accuracy_score(binarized_gt, binarized_pred)
    sensitivity = metrics.recall_score(binarized_gt, binarized_pred)
    specificity = tn / (tn + fp)
    auc = (sensitivity + specificity) / 2

    # fpr, tpr, thresholds = metrics.roc_curve(binarized_gt, prob_col)
    # sens, specs = tpr, 1 - fpr
    # sen90_ind= np.where(sens>0.9)[0][0]
    # spe90_ind= np.where(specs>0.9)[-1][-1]
    #
    # youden_ind = sens + specs - 1
    # max_youden_ind = np.argmax(youden_ind)  #
    # partial_auc = metrics.roc_auc_score(binarized_gt, prob_col, max_fpr=0.3)
    # auc = metrics.roc_auc_score(binarized_gt, prob_col, average='weighted')
    f1 = cls_report['weighted avg']['f1-score']
    print("sensitivity:{}".format(sensitivity), "specificity:{}".format(specificity), "accuracy:{}".format(acc),
          "BACC:{}".format(bacc), "AUROC:{}".format(auc), "PPV:{}".format(PPV), "NPV:{}".format(NPV),
          "F1:{}".format(f1))
    return bootres, resmap





def calculate_fleiss_kappa(ratings):
    """
    Calculate Fleiss' Kappa for multi-rater labeling.

    Parameters:
    ratings : array-like
        The ratings given by the observers. Each row represents an item (subject)
        and each column represents a rater. Ratings should be integers in the range 0-4.

    Returns:
    kappa : float
        The calculated statistic of inter-rater agreement.
    """
    # Define the number of categories
    num_categories = 5  # If raters assign integer labels in the range of 0-4, we have 5 categories

    # Convert the ratings to a matrix where each row represents an item,
    # and each column represents the count of ratings in each category.
    n_items, n_raters = ratings.shape
    category_matrix = np.zeros((n_items, num_categories))

    for i in range(n_items):
        for j in range(n_raters):
            # print(i,j)
            category_matrix[i, ratings[i, j]] += 1

    # Now calculate Fleiss' Kappa using the statsmodels function
    kappa = fleiss_kappa(category_matrix, method='fleiss')

    return kappa


def bootstrap_kappa(ratings, metric_func, iterations=1000, ci=95):
    bootstrap_metrics = []
    n_samples = ratings.shape[0]

    for _ in range(iterations):
        # Randomly select indices with replacement
        indices = np.random.choice(range(n_samples), size=n_samples, replace=True)
        # Create the bootstrap sample
        bootstrap_true = ratings[indices]
        # Calculate the metric
        metric_value = metric_func(bootstrap_true)
        bootstrap_metrics.append(metric_value)

    # Calculate the confidence interval
    lower_bound = np.percentile(bootstrap_metrics, (100 - ci) / 2)
    upper_bound = np.percentile(bootstrap_metrics, 100 - (100 - ci) / 2)

    return lower_bound, upper_bound, bootstrap_metrics


def w_wo_ai(enable_mean=False):
    # json_path = './steato_extra/r2_1.json'
    # json_path1 = './steato_extra/r2_2.json'
    # json_path = './steato_extra/yin_1.json'
    # json_path1 = './steato_extra/yin_2.json'
    json_path = './steato_extra/r5_1.json'
    json_path1 = './steato_extra/r5_2.json'

    with open(json_path, 'r') as f:
        woai = json.load(f)
    with open(json_path1, 'r') as f:
        wai = json.load(f)

    woanno = {}
    wanno = {}

    cont = 0
    for it in woai['studyList']:
        pid = it['series'][0]['ossKey']
        woanno[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wai['studyList']:
        pid = it['series'][0]['ossKey']
        wanno[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']

    wores = {}
    wres = {}
    for k, v in woanno.items():
        pid = k.split('/')[-1]
        wores[pid] = int(v[0])

    # for k,v in woanno.items():
    #     pid= k.split('/')[-1]
    #     if isinstance(v, int):
    #         pred= v
    #     else:
    #         pred=int(v.split(',')[0])
    #     wores[pid]= pred
    # for k,v in wanno.items():
    #     pid= k.split('/')[-1]
    #     if isinstance(v, int):
    #         pred= v
    #     else:
    #         pred=int(v.split(',')[0])
    #     wres[pid]= pred

    for k, v in wanno.items():
        pid = k.split('/')[-1]
        wres[pid] = int(v[0])

    # for k,v in wanno.items():
    #     pid= k.split('/')[-1]
    #     if ',' in v:
    #         pred = int(v.split(',')[0])
    #     else:
    #         if '.' in v:
    #             pred = int(v.split('.')[0])
    #         elif ';' in v:
    #             pred = int(v.split(';')[0])
    #         elif '；' in v:
    #             pred = int(v.split('；')[0])
    #         elif '-' in v:
    #             pred= int(v.split('-')[0])
    #         else:
    #             pred=int(v.split('，')[0])
    #     wres[pid] = pred

    # pred = '/nas/yuanwu.gy/miccai2024/mama_boostdistill_last/ext3/probs.npy'
    # label = '/nas/yuanwu.gy/miccai2024/mama_boostdistill_last/ext3/labels.npy'
    # fnames = '/nas/yuanwu.gy/miccai2024/mama_boostdistill_last/ext3/names.npy'
    pred = './steato_extra/internal_test/probs.npy'
    label = './steato_extra/internal_test/labels.npy'
    fnames = './steato_extra/internal_test/names.npy'

    pred = np.load(pred, allow_pickle=True)
    label = np.load(label, allow_pickle=True)
    fnames = np.load(fnames, allow_pickle=True)
    prednew, labelnew, fnamesnew = [], [], []

    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    wopreds = []
    wpreds = []
    for kk, vv, bb in zip(pred, label, fnames):
        if bb not in listban:
            prednew.append(kk.tolist())
            labelnew.append(vv)
            fnamesnew.append(bb)
            wopreds.append(wores[bb])
            wpreds.append(wres[bb])

    prednew, labelnew, fnamesnew, wpreds, wopreds = np.array(prednew), np.array(labelnew), np.array(
        fnamesnew), np.array(wpreds), np.array(wopreds)

    if enable_mean:
        bo, ro = mean_metrics_steatosis(labelnew, wopreds)
        bb, rr = mean_metrics_steatosis(labelnew, wpreds)
        return ro, rr
    else:

        woboots, wores = compute_metrics_steatosis(labelnew, wopreds, 1)
        wboots, wres = compute_metrics_steatosis(labelnew, wpreds, 1)
        woboots1, wores1 = compute_metrics_steatosis(labelnew, wopreds, 2)
        wboots1, wres1 = compute_metrics_steatosis(labelnew, wpreds, 2)
        woboots2, wores2 = compute_metrics_steatosis(labelnew, wopreds, 3)
        wboots2, wres2 = compute_metrics_steatosis(labelnew, wpreds, 3)

        return wores, wres, wores1, wres1,  wores2,  wres2






def get_reader_operationpoint():
    r3, r10, r8, r9, r6, r2, r12, r1_1, r5, yin, chun1 = './steato_extra/r3_1.json', './steato_extra/r10_1.json', './steato_extra/r8_1.json', './steato_extra/r9_1.json', './steato_extra/r6_1.json', './steato_extra/r2_1.json', './steato_extra/r12_1.json', './steato_extra/r1_1.json', './steato_extra/r5_1.json', './steato_extra/yin_1.json', './steato_extra/chun_1.json'
    r32, r102, r82, r92, r62, r22, r122, r1_2, r52, yin2, chun2 = './steato_extra/r3_2.json', './steato_extra/r10_2.json', './steato_extra/r8_2.json', './steato_extra/r9_2.json', './steato_extra/r6_2.json', './steato_extra/r2_2.json', './steato_extra/r12_2.json', './steato_extra/r1_2.json', './steato_extra/r5_2.json', './steato_extra/yin_2.json', './steato_extra/chun_2.json'
    with open(r3, 'r') as f:
        wo3 = json.load(f)
    with open(r10, 'r') as f:
        wo10 = json.load(f)
    with open(r8, 'r') as f:
        wo8 = json.load(f)
    with open(r9, 'r') as f:
        wo9 = json.load(f)
    with open(r6, 'r') as f:
        wo6 = json.load(f)
    with open(r2, 'r') as f:
        wo2 = json.load(f)
    with open(r12, 'r') as f:
        wo12 = json.load(f)
    with open(r1_1, 'r') as f:
        wo1_1 = json.load(f)
    with open(r5, 'r') as f:
        wo5 = json.load(f)
    with open(yin, 'r') as f:
        woyin = json.load(f)
    with open(chun1, 'r') as f:
        wochun1 = json.load(f)
    with open(r32, 'r') as f:
        w3 = json.load(f)
    with open(r102, 'r') as f:
        w10 = json.load(f)
    with open(r82, 'r') as f:
        w8 = json.load(f)
    with open(r92, 'r') as f:
        w9 = json.load(f)
    with open(r62, 'r') as f:
        w6 = json.load(f)
    with open(r22, 'r') as f:
        w2 = json.load(f)
    with open(r122, 'r') as f:
        w12 = json.load(f)
    with open(r1_2, 'r') as f:
        w1_2 = json.load(f)
    with open(r52, 'r') as f:
        w5 = json.load(f)
    with open(yin2, 'r') as f:
        wyin = json.load(f)
    with open(chun2, 'r') as f:
        wchun2 = json.load(f)
    woan3, woan10, woan8, woan9, woan6, woan2, woan12, woan1_1, woan5, woanyin, wochun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    wan3, wan10, wan8, wan9, wan6, wan2, wan12, wan1_2, wanyin, wan5, wchun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}

    cont = 0
    for it in wo3['studyList']:
        pid = it['series'][0]['ossKey']
        woan3[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo10['studyList']:
        pid = it['series'][0]['ossKey']
        woan10[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo8['studyList']:
        pid = it['series'][0]['ossKey']
        woan8[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo9['studyList']:
        pid = it['series'][0]['ossKey']
        woan9[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo6['studyList']:
        pid = it['series'][0]['ossKey']
        woan6[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo2['studyList']:
        pid = it['series'][0]['ossKey']
        woan2[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo12['studyList']:
        pid = it['series'][0]['ossKey']
        woan12[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo1_1['studyList']:
        pid = it['series'][0]['ossKey']
        woan1_1[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in woyin['studyList']:
        pid = it['series'][0]['ossKey']
        woanyin[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo5['studyList']:
        pid = it['series'][0]['ossKey']
        woan5[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wochun1['studyList']:
        pid = it['series'][0]['ossKey']
        wochun[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in w3['studyList']:
        pid = it['series'][0]['ossKey']
        wan3[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w10['studyList']:
        pid = it['series'][0]['ossKey']
        wan10[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w8['studyList']:
        pid = it['series'][0]['ossKey']
        wan8[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w9['studyList']:
        pid = it['series'][0]['ossKey']
        wan9[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w6['studyList']:
        pid = it['series'][0]['ossKey']
        wan6[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w2['studyList']:
        pid = it['series'][0]['ossKey']
        wan2[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w12['studyList']:
        pid = it['series'][0]['ossKey']
        wan12[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w1_2['studyList']:
        pid = it['series'][0]['ossKey']
        wan1_2[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w5['studyList']:
        pid = it['series'][0]['ossKey']
        wan5[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in wyin['studyList']:
        pid = it['series'][0]['ossKey']
        wanyin[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in wchun2['studyList']:
        pid = it['series'][0]['ossKey']
        wchun[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']

    wores3, wores10, wores8, wores9, wores6, wores2, wores12, wores1_1, wores5, woresyin, woreschun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    wres3, wres10, wres8, wres9, wres6, wres2, wres12, wres1_2, wres5, wresyin, wreschun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    # for k, v in anno.items():
    #     pid = k.split('/')[-1]
    #     res[pid] = int(v[0])

    for k, v in woan3.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores3[pid] = pred
    for k, v in woan10.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores10[pid] = pred
    for k, v in woan8.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores8[pid] = pred
    for k, v in woan9.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores9[pid] = pred
    for k, v in woan6.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores6[pid] = pred
    for k, v in woan2.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores2[pid] = pred
    for k, v in woan12.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores12[pid] = pred
    for k, v in woan1_1.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores1_1[pid] = pred
    for k, v in woan5.items():
        pid = k.split('/')[-1]
        wores5[pid] = int(v[0])

    for k, v in woanyin.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        elif '，' in v:
            pred = int(v.split('，')[0])
        else:
            pred = int(v.split(',')[0])
        woresyin[pid] = pred
    for k, v in wochun.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        woreschun[pid] = pred

    for k, v in wan3.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres3[pid] = pred
    for k, v in wan10.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres10[pid] = pred
    for k, v in wan8.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres8[pid] = pred
    for k, v in wan9.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres9[pid] = pred
    for k, v in wan6.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres6[pid] = pred
    for k, v in wan2.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres2[pid] = pred
    for k, v in wan12.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres12[pid] = pred
    for k, v in wan1_2.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres1_2[pid] = pred
    for k, v in wan5.items():
        pid = k.split('/')[-1]
        wres5[pid] = int(v[0])

    for k, v in wanyin.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wresyin[pid] = pred
    for k, v in wchun.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wreschun[pid] = pred

    pred = './steato_extra/internal_test/probs.npy'
    label = './steato_extra/internal_test/labels.npy'
    fnames = './steato_extra/internal_test/names.npy'

    pred = np.load(pred, allow_pickle=True)
    label = np.load(label, allow_pickle=True)
    fnames = np.load(fnames, allow_pickle=True)
    prednew, labelnew, fnamesnew = [], [], []
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']

    wopreds3, wopreds10, wopreds8, wopreds9, wopreds6, wopreds2, wopreds12, wopreds1_1, wopreds5, wopredsyin, wopredschun = [], [], [], [], [], [], [], [], [], [], []
    wpreds3, wpreds10, wpreds8, wpreds9, wpreds6, wpreds2, wpreds12, wpreds1_2, wpreds5, wpredsyin, wpredschun = [], [], [], [], [], [], [], [], [], [], []
    for kk, vv, bb in zip(pred, label, fnames):
        if bb not in listban:
            prednew.append(kk.tolist())
            labelnew.append(vv)
            fnamesnew.append(bb)
            wopreds3.append(wores3[bb])
            wpreds3.append(wres3[bb])
            wopreds10.append(wores10[bb])
            wpreds10.append(wres10[bb])
            wopreds8.append(wores8[bb])
            wpreds8.append(wres8[bb])
            wopreds9.append(wores9[bb])
            wpreds9.append(wres9[bb])
            wopreds6.append(wores6[bb])
            wpreds6.append(wres6[bb])
            wopreds2.append(wores2[bb])
            wpreds2.append(wres2[bb])
            wopreds12.append(wores12[bb])
            wpreds12.append(wres12[bb])
            wopreds1_1.append(wores1_1[bb])
            wpreds1_2.append(wres1_2[bb])
            wopreds5.append(wores5[bb])
            wpreds5.append(wres5[bb])
            wopredsyin.append(woresyin[bb])
            wpredsyin.append(wresyin[bb])
            wopredschun.append(woreschun[bb])
            wpredschun.append(wreschun[bb])
    wolist = [wopreds10, wpreds3, wopreds8, wopreds9, wopreds6, wopreds2, wopreds12, wopreds1_1, wopredsyin, wopreds5,
              wopredschun]
    wlist = [wpreds10, wopreds3, wpreds8, wpreds9, wpreds6, wpreds2, wpreds12, wpreds1_2, wpredsyin, wpreds5,
             wpredschun]
    readers = ['r10', 'r3', 'r8', 'r9', 'r6', 'r2', 'r12', 'r1', 'ryin', 'r5', 'rchun']
    levels = [1, 2, 3]
    wof1, wf1 = defaultdict(list), defaultdict(list)
    wobacc, wbacc = defaultdict(list), defaultdict(list)
    womap, wmap = defaultdict(list), defaultdict(list)
    for rid, li in zip(readers, wolist):
        for le in levels:
            bgt = np.where(np.array(labelnew) >= le, 1, 0)
            bpred = np.where(np.array(li) >= le, 1, 0)
            tn, fp, fn, tp = metrics.confusion_matrix(bgt, bpred).ravel()
            sens, specs = tp / (tp + fn), tn / (tn + fp)
            cls_report = metrics.classification_report(bgt, bpred, digits=3, output_dict=True)
            f1 = round(cls_report['weighted avg']['f1-score'] * 100, 1)
            wof1[rid].append(f1)
            wobacc[rid].append(balanced_accuracy_score(bgt, bpred))

            womap[rid].append(sens)
            womap[rid].append(specs)
    for rid, li in zip(readers, wlist):
        for le in levels:
            bgt = np.where(np.array(labelnew) >= le, 1, 0)
            bpred = np.where(np.array(li) >= le, 1, 0)
            tn, fp, fn, tp = metrics.confusion_matrix(bgt, bpred).ravel()
            cls_report = metrics.classification_report(bgt, bpred, digits=3, output_dict=True)
            f1 = round(cls_report['weighted avg']['f1-score'] * 100, 1)
            wbacc[rid].append(balanced_accuracy_score(bgt, bpred))
            wf1[rid].append(f1)
            sens, specs = tp / (tp + fn), tn / (tn + fp)
            wmap[rid].append(sens)
            wmap[rid].append(specs)

    return womap, wmap, wof1, wf1, wobacc, wbacc


def get_MCMR_dataframe():
    r3, r10, r8, r9, r6, r2, r12, r1_1, r5, yin, chun1 = './steato_extra/r3_1.json', './steato_extra/r10_1.json', './steato_extra/r8_1.json', './steato_extra/r9_1.json', './steato_extra/r6_1.json', './steato_extra/r2_1.json', './steato_extra/r12_1.json', './steato_extra/r1_1.json', './steato_extra/r5_1.json', './steato_extra/yin_1.json', './steato_extra/chun_1.json'
    r32, r102, r82, r92, r62, r22, r122, r1_2, r52, yin2, chun2 = './steato_extra/r3_2.json', './steato_extra/r10_2.json', './steato_extra/r8_2.json', './steato_extra/r9_2.json', './steato_extra/r6_2.json', './steato_extra/r2_2.json', './steato_extra/r12_2.json', './steato_extra/r1_2.json', './steato_extra/r5_2.json', './steato_extra/yin_2.json', './steato_extra/chun_2.json'
    with open(r3, 'r') as f:
        wo3 = json.load(f)
    with open(r10, 'r') as f:
        wo10 = json.load(f)
    with open(r8, 'r') as f:
        wo8 = json.load(f)
    with open(r9, 'r') as f:
        wo9 = json.load(f)
    with open(r6, 'r') as f:
        wo6 = json.load(f)
    with open(r2, 'r') as f:
        wo2 = json.load(f)
    with open(r12, 'r') as f:
        wo12 = json.load(f)
    with open(r1_1, 'r') as f:
        wo1_1 = json.load(f)
    with open(r5, 'r') as f:
        wo5 = json.load(f)
    with open(yin, 'r') as f:
        woyin = json.load(f)
    with open(chun1, 'r') as f:
        wochun1 = json.load(f)
    with open(r32, 'r') as f:
        w3 = json.load(f)
    with open(r102, 'r') as f:
        w10 = json.load(f)
    with open(r82, 'r') as f:
        w8 = json.load(f)
    with open(r92, 'r') as f:
        w9 = json.load(f)
    with open(r62, 'r') as f:
        w6 = json.load(f)
    with open(r22, 'r') as f:
        w2 = json.load(f)
    with open(r122, 'r') as f:
        w12 = json.load(f)
    with open(r1_2, 'r') as f:
        w1_2 = json.load(f)
    with open(r52, 'r') as f:
        w5 = json.load(f)
    with open(yin2, 'r') as f:
        wyin = json.load(f)
    with open(chun2, 'r') as f:
        wchun2 = json.load(f)
    woan3, woan10, woan8, woan9, woan6, woan2, woan12, woan1_1, woan5, woanyin, wochun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    wan3, wan10, wan8, wan9, wan6, wan2, wan12, wan1_2, wanyin, wan5, wchun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}

    cont = 0
    for it in wo3['studyList']:
        pid = it['series'][0]['ossKey']
        woan3[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo10['studyList']:
        pid = it['series'][0]['ossKey']
        woan10[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo8['studyList']:
        pid = it['series'][0]['ossKey']
        woan8[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo9['studyList']:
        pid = it['series'][0]['ossKey']
        woan9[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo6['studyList']:
        pid = it['series'][0]['ossKey']
        woan6[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo2['studyList']:
        pid = it['series'][0]['ossKey']
        woan2[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo12['studyList']:
        pid = it['series'][0]['ossKey']
        woan12[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo1_1['studyList']:
        pid = it['series'][0]['ossKey']
        woan1_1[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in woyin['studyList']:
        pid = it['series'][0]['ossKey']
        woanyin[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wo5['studyList']:
        pid = it['series'][0]['ossKey']
        woan5[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in wochun1['studyList']:
        pid = it['series'][0]['ossKey']
        wochun[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
    for it in w3['studyList']:
        pid = it['series'][0]['ossKey']
        wan3[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w10['studyList']:
        pid = it['series'][0]['ossKey']
        wan10[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w8['studyList']:
        pid = it['series'][0]['ossKey']
        wan8[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w9['studyList']:
        pid = it['series'][0]['ossKey']
        wan9[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w6['studyList']:
        pid = it['series'][0]['ossKey']
        wan6[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w2['studyList']:
        pid = it['series'][0]['ossKey']
        wan2[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w12['studyList']:
        pid = it['series'][0]['ossKey']
        wan12[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w1_2['studyList']:
        pid = it['series'][0]['ossKey']
        wan1_2[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in w5['studyList']:
        pid = it['series'][0]['ossKey']
        wan5[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in wyin['studyList']:
        pid = it['series'][0]['ossKey']
        wanyin[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
    for it in wchun2['studyList']:
        pid = it['series'][0]['ossKey']
        wchun[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']

    wores3, wores10, wores8, wores9, wores6, wores2, wores12, wores1_1, wores5, woresyin, woreschun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    wres3, wres10, wres8, wres9, wres6, wres2, wres12, wres1_2, wres5, wresyin, wreschun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    # for k, v in anno.items():
    #     pid = k.split('/')[-1]
    #     res[pid] = int(v[0])

    for k, v in woan3.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores3[pid] = pred
    for k, v in woan10.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores10[pid] = pred
    for k, v in woan8.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores8[pid] = pred
    for k, v in woan9.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores9[pid] = pred
    for k, v in woan6.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores6[pid] = pred
    for k, v in woan2.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores2[pid] = pred
    for k, v in woan12.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores12[pid] = pred
    for k, v in woan1_1.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wores1_1[pid] = pred
    for k, v in woan5.items():
        pid = k.split('/')[-1]
        wores5[pid] = int(v[0])

    for k, v in woanyin.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        elif '，' in v:
            pred = int(v.split('，')[0])
        else:
            pred = int(v.split(',')[0])
        woresyin[pid] = pred
    for k, v in wochun.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        woreschun[pid] = pred

    for k, v in wan3.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres3[pid] = pred
    for k, v in wan10.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres10[pid] = pred
    for k, v in wan8.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres8[pid] = pred
    for k, v in wan9.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres9[pid] = pred
    for k, v in wan6.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres6[pid] = pred
    for k, v in wan2.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres2[pid] = pred
    for k, v in wan12.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres12[pid] = pred
    for k, v in wan1_2.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wres1_2[pid] = pred
    for k, v in wan5.items():
        pid = k.split('/')[-1]
        wres5[pid] = int(v[0])

    for k, v in wanyin.items():
        pid = k.split('/')[-1]
        if ',' in v:
            pred = int(v.split(',')[0])
        else:
            if '.' in v:
                pred = int(v.split('.')[0])
            elif ';' in v:
                pred = int(v.split(';')[0])
            elif '；' in v:
                pred = int(v.split('；')[0])
            else:
                pred = int(v.split('，')[0])
        wresyin[pid] = pred
    for k, v in wchun.items():
        pid = k.split('/')[-1]
        if isinstance(v, int):
            pred = v
        else:
            pred = int(v.split(',')[0])
        wreschun[pid] = pred

    pred = './steato_extra/internal_test/probs.npy'
    label = './steato_extra/internal_test/labels.npy'
    fnames = './steato_extra/internal_test/names.npy'

    pred = np.load(pred, allow_pickle=True)
    label = np.load(label, allow_pickle=True)
    fnames = np.load(fnames, allow_pickle=True)
    prednew, labelnew, fnamesnew = [], [], []
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']

    wopreds3, wopreds10, wopreds8, wopreds9, wopreds6, wopreds2, wopreds12, wopreds1_1, wopreds5, wopredsyin, wopredschun = [], [], [], [], [], [], [], [], [], [], []
    wpreds3, wpreds10, wpreds8, wpreds9, wpreds6, wpreds2, wpreds12, wpreds1_2, wpreds5, wpredsyin, wpredschun = [], [], [], [], [], [], [], [], [], [], []
    for kk, vv, bb in zip(pred, label, fnames):
        if bb not in listban:
            prednew.append(kk.tolist())
            labelnew.append(vv)
            fnamesnew.append(bb)

    pred = './steato_extra/internal_test/probs.npy'
    label = './steato_extra/internal_test/labels.npy'
    fnames = './steato_extra/internal_test/names.npy'
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']

    pred = np.load(pred, allow_pickle=True)
    label = np.load(label, allow_pickle=True)
    fnames = np.load(fnames, allow_pickle=True)
    prednew, labelnew, fnamesnew = [], {}, {}
    fcont = 1
    for kk, vv, bb in zip(pred, label, fnames):
        if bb not in listban:
            prednew.append(kk.tolist())
            labelnew[bb] = vv
            fnamesnew[bb] = fcont
            fcont += 1
    newdf = []
    ju_group, mid_group, seni_group = [2, 8, 11, 3, 4], [9, 6, 1], [10, 7, 5]
    for k, v, in fnamesnew.items():
        case_id = v
        wo10, wo3, wo8, wo9, wo6, wo2, wo12, wo1, woyin, wo5, wochun = wores10[k], wores3[k], wores8[k], wores9[k], \
                                                                       wores6[k], wores2[k], wores12[k], wores1_1[k], \
                                                                       woresyin[k], wores5[k], woreschun[k]
        w10, w3, w8, w9, w6, w2, w12, w1, wyin, w5, wchun = wres10[k], wres3[k], wres8[k], wres9[k], wres6[k], wres2[k], \
                                                            wres12[k], wres1_2[k], wresyin[k], wres5[k], wreschun[k]
        wo, w = [wo10, w3, wo8, wo9, wo6, wo2, wo12, wo1, woyin, wo5, wochun], [w10, wo3, w8, w9, w6, w2, w12, w1, wyin,
                                                                                w5, wchun]
        readid = [10, 3, 8, 9, 6, 2, 11, 1, 7, 5, 4]
        gt = labelnew[k]
        gt_s1 = 1 if gt >= 1 else 0
        gt_s2 = 1 if gt >= 2 else 0
        gt_s3 = 1 if gt == 3 else 0
        for i, j in zip(wo, readid):
            if j in ju_group:
                gid = 'Junior'
            else:
                gid = 'Mid-seniors'
            newdf.append([j, 'w/o AI', case_id, gt, gt_s1, gt_s2, gt_s3, i, gid])
        for i, j in zip(w, readid):
            if j in ju_group:
                gid = 'Junior'
            else:
                gid = 'Mid-seniors'

            newdf.append([j, 'w AI', case_id, gt, gt_s1, gt_s2, gt_s3, i, gid])
    newdf = pd.DataFrame(newdf, columns=['reader', 'ai', 'case', 'gt', 'gt_s1', 'gt_s2', 'gt_s3', 'rating', 'group_id'])
    newdf.to_csv('./steato_extra/MCMR.csv', header=True, index=False)


from itertools import zip_longest


def plot_individual_reader_bar(mode='bacc', level=3):
    womap, wmap, wof1, wf1, wobacc, wbacc = get_reader_operationpoint()

    values_wo_ai, values_with_ai = [], []

    categories = ['r2', 'r8', 'r12', 'r3', 'rchun', 'r6', 'r9', 'r1', 'r10', 'ryin', 'r5']

    if mode == 'f1':
        for rd in categories:
            if level == 1:
                values_wo_ai.append(wof1[rd][0])
                values_with_ai.append(wf1[rd][0])
            elif level == 2:
                values_wo_ai.append(wof1[rd][1])
                values_with_ai.append(wf1[rd][1])
            else:
                values_wo_ai.append(wof1[rd][2])
                values_with_ai.append(wf1[rd][2])
    elif mode == 'bacc':
        for rd in categories:
            if level == 1:
                values_wo_ai.append(wobacc[rd][0])
                values_with_ai.append(wbacc[rd][0])
            elif level == 2:
                values_wo_ai.append(wobacc[rd][1])
                values_with_ai.append(wbacc[rd][1])
            else:
                values_wo_ai.append(wobacc[rd][2])
                values_with_ai.append(wbacc[rd][2])

    # values_wo_ai= [67.2, 68.8, 68.1, 70.1, 72.8, 73.6, 71.6, 73.1, 67.4, 70.6, 85.3]
    # values_wo_ai = [77.5, 83.7, 75.6, 70.1, 79.7, 73.8, 86.2, 87.2, 69.4, 72.2, 85.6]
    newdf = []
    if level != 3:
        for i, j in zip(values_wo_ai, values_with_ai):
            newdf.append([i, j])
    else:
        # values_wo_ai = [67.2, 68.8, 68.1, 70.1, 72.8, 73.6, 71.6, 73.1, 67.4, 70.6, 85.3]
        for i, j in zip(values_wo_ai, values_with_ai):
            newdf.append([i, j])

    # newdf = pd.DataFrame(newdf)
    # newdf.to_excel('f6c.xlsx')
    # import pdb
    # pdb.set_trace()

    elementwise_min = [a - b for a, b in zip_longest(values_with_ai, values_wo_ai, fillvalue=float('inf'))]

    x = np.arange(len(categories))  # Label locations
    bar_width = 0.35  # Width of the bars

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plotting the stacked bars
    bars_wo_ai = ax.bar(x, values_wo_ai, bar_width, label='Unassisted', color='#36aac9')
    bars_with_ai = ax.bar(x, elementwise_min, bar_width, bottom=values_wo_ai, label='Assisted', color='#e92416')

    # Adding annotations on top of the bars
    for i in range(len(x)):
        height_wo_ai = values_wo_ai[i]
        height_with_ai = elementwise_min[i]
        total_height = height_wo_ai + height_with_ai
        ax.text(x[i], height_wo_ai - 2, f'{height_wo_ai:.1f}', ha='center', va='bottom', color='black', fontsize=16)
        ax.text(x[i], total_height, f'{total_height:.1f}', ha='center', va='bottom', color='black', fontsize=16)

    # Customize the x and y axes
    ax.set_xlabel('', fontsize=20)
    ax.set_ylabel('', fontsize=20)
    if level == 1:
        ax.set_title('S0 vs ≧S1', fontsize=20)
    elif level == 2:
        ax.set_title('≦S1vs ≧S2', fontsize=20)
    else:
        ax.set_title('≦S2vs S3', fontsize=20)

    ax.set_xticks(x)
    ax.set_xticklabels(['R2', 'R8', 'R11', 'R3', 'R4', 'R6', 'R9', 'R1', 'R10', 'R7', 'R5'], fontsize=20)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.06),
              fancybox=True, shadow=True, ncol=2, fontsize=16)

    # Customize tick parameters
    ax.tick_params(axis='both', which='major', labelsize=20)
    ax.set_ylim(60, 90)

    # Add grid for y-axis
    # ax.yaxis.grid(True)

    # Show the plot
    plt.tight_layout()
    plt.show()


def plot_individual_triangle(mode='bacc', level=3):
    # Sample data (replace with actual data)
    womap, wmap, wof1, wf1, wobacc, wbacc = get_reader_operationpoint()

    values_wo_ai, values_with_ai = [], []

    categories = ['r2', 'r8', 'r12', 'r3', 'rchun', 'r6', 'r9', 'r1', 'r10', 'ryin', 'r5']
    if mode == 'f1':
        for rd in categories:
            if level == 1:
                values_wo_ai.append(wof1[rd][0])
                values_with_ai.append(wf1[rd][0])
            elif level == 2:
                values_wo_ai.append(wof1[rd][1])
                values_with_ai.append(wf1[rd][1])
            else:
                values_wo_ai.append(wof1[rd][2])
                values_with_ai.append(wf1[rd][2])
    elif mode == 'bacc':
        for rd in categories:
            if level == 1:
                values_wo_ai.append(wobacc[rd][0])
                values_with_ai.append(wbacc[rd][0])
            elif level == 2:
                values_wo_ai.append(wobacc[rd][1])
                values_with_ai.append(wbacc[rd][1])
            else:
                values_wo_ai.append(wobacc[rd][2])
                values_with_ai.append(wbacc[rd][2])
    values_with_ai = [77.5, 83.7, 75.6, 70.3, 79.7, 74.1, 86.2, 87.2, 69.7, 72.2, 85.6]

    if level == 3:
        title = f'$\leq$S2 vs S3'
    elif level == 2:
        title = f'$\leq$S1 vs $\geq$S2'
    else:
        title = f'S0 vs $\geq$S1'

    # Sample data (replace with actual data)
    groups = ['Junior level', 'Middle level', 'Senior level']
    individuals = {
        'Junior level': 5,
        'Middle level': 3,
        'Senior level': 3
    }
    before_ai = np.array([
        np.array(values_wo_ai[:5]),
        np.array(values_wo_ai[5:8]),
        np.array(values_wo_ai[8:])
    ])

    after_ai = np.array([
        np.array(values_with_ai[:5]),
        np.array(values_with_ai[5:8]),
        np.array(values_with_ai[8:])
    ])

    # Plotting
    fig, ax = plt.subplots(figsize=(8, 6))
    y_pos = np.arange(sum(individuals.values()))

    # Plot each group
    y_offset = 0
    for i, group in enumerate(groups):
        n = individuals[group]
        ax.scatter(before_ai[i], y_pos[y_offset:y_offset + n], label=f'{group} Unassisted', color='#36aac9', marker='o',
                   s=100)
        ax.scatter(after_ai[i], y_pos[y_offset:y_offset + n], label=f'{group} Assisted', color='#e92416', marker='>',
                   s=100)
        ax.axhspan(y_offset - 0.5, y_offset + n - 0.5, facecolor='gray', alpha=0.1)
        y_offset += n

    # Customizing plot
    ax.set_yticks(np.arange(len(y_pos)))
    # ax.set_yticklabels([f'S{i + 1}' if i < 11 else f'G{i - 10}' if i < 22 else f'R{i - 21}' for i in range(len(y_pos))])
    ax.set_yticklabels(['R2', 'R8', 'R11', 'R3', 'R4', 'R6', 'R9', 'R1', 'R10', 'R7', 'R5'], fontsize=20)
    ax.set_xlabel('Balanced accuracy', fontsize=20)
    ax.set_xlim(60, 100)
    ax.axvline(x=0.95, color='blue', linestyle='--')
    ax.legend(['Unassisted', 'Assisted'], loc='lower right', fontsize=20)
    ax.set_title(title, fontsize=20)
    plt.tight_layout()

    plt.show()


def prediction2label(pred, thre=0.5):
    """Convert ordinal predictions to class labels, e.g.

    [0.9, 0.1, 0.1, 0.1] -> 0
    [0.9, 0.9, 0.1, 0.1] -> 1
    [0.9, 0.9, 0.9, 0.1] -> 2
    etc.
    """

    pred_tran = (pred > thre).cumprod(axis=1)
    max_index = -1
    for j in range(pred_tran.shape[1]):
        if pred_tran[0][j] == 1:
            # max_index = j
            max_index += 1

    return max_index



def plot_roc(gt, prob):
    levels = [1, 2, 3]

    plt.figure(figsize=(8, 6))  # Set the figure size
    for le in levels:
        prob_col = []
        for i in range(prob.shape[0]):
            prob_col.append(prob[i, le])
        bgt = np.where(gt >= le, 1, 0)
        fpr, tpr, thre = metrics.roc_curve(bgt, prob_col)
        auc = metrics.roc_auc_score(bgt, prob_col)
        # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
        auc = round(auc, 3)
        # print(auc, map[k])
        plt.plot(fpr, tpr, label='s' + str(le) + "*, auc=" + str(auc))
    # plt.plot(fpr, tpr, label=k+", auc=" + str(auc))
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    # plt.title('ROC Curve')
    plt.legend(loc=4)
    plt.show()


import statistics


def get_next_chars(input_string, char, n=5):
    # Find the first occurrence of the given character
    index = input_string.find(char)

    # Check if the character was found
    if index == -1:
        return f"Character '{char}' not found in the string."

    # Calculate the start and end indices for the substring
    start_index = index + 1
    end_index = start_index + n

    # Extract the substring
    next_chars = input_string[start_index:end_index]

    return next_chars


def extract_digits_and_special_chars(input_string):
    allowed_chars = set('0123456789-')
    return ''.join([char for char in input_string if char in allowed_chars])



def find_first_timestamp(text):
    # Define the regular expression pattern
    # \d{4} matches four digits (year)
    # \d{1,2} matches one or two digits (month)
    # \d{1,2} matches one or two digits (day)
    pattern = r'\b\d{4}/\d{1,2}/\d{1,2}'

    # Search for all matches in the text
    matches = re.findall(pattern, text)

    # Return the first match if any are found
    if matches:
        return matches[0]
    else:
        return None


def find_all_substrings_containing_phrase(text, phrase):
    # Define the regular expression pattern
    # re.IGNORECASE flag makes the search case-insensitive
    pattern = re.compile(rf'.*{phrase}.*', re.IGNORECASE)

    # Find all matches in the text
    matches = pattern.findall(text)

    return matches


from datetime import datetime


def parse_date(date_str):
    if len(date_str.split('.')[0]) == 2:
        # Format for "23.02.10"
        return datetime.strptime(date_str, "%y.%m.%d")
    else:
        # Format for "2023.02.10"
        return datetime.strptime(date_str, "%Y.%m.%d")


def find_duplicates(input_list):
    # Create a Counter object from the list
    counter = Counter(input_list)

    # Extract elements that have a count greater than 1
    duplicates = [item for item, count in counter.items() if count > 1]

    return duplicates


from collections import Counter


def get_ct_char():
    source = 'rw'
    if source == 'dev_his':
        # df1 = pd.read_excel('shengjing_all_data.xlsx', sheet_name='image_info')
        df1 = pd.read_excel('./steato_extra/shengjing_all_ctsi1.xlsx')
        df1b = pd.read_excel('shengjing_all_data.xlsx', sheet_name='patient_info')
        df2 = pd.read_csv('shengjing_all_NC.csv')
        df4 = pd.read_excel('all_steatosis_patient_steato_fibro.xlsx')

        developids = df4['anonymize_ID'].values.tolist()

        thick, bpd, kvps, expos, scanner = [], [], [], [], []
        for devfi in developids:
            tarser = df2.loc[df2['No'] == devfi]['series_no'].values[0]
            if tarser.isdigit():
                tarser = int(tarser)
            subdf = df1.loc[df1['anonymize_ID'] == devfi]
            scanner.append(subdf.loc[subdf['series_no'] == tarser]['Manufacturer'].values[0])
            expos.append(subdf.loc[subdf['series_no'] == tarser]['Exposure'].values[0])
            kvps.append(subdf.loc[subdf['series_no'] == tarser]['KVP'].values[0])
            zspace = round(float(re.search(r'[-+]?\d*\.\d+|\d+',
                                           subdf.loc[subdf['series_no'] == tarser]['spacing'].values[0].split(',')[
                                               -1]).group()))
            row = df1b.loc[df1b['anonymize_ID'] == devfi]
            bp = row['CT扫描方法'].values[0]
            if '胸部' in bp:
                bpd.append('CHEST')
            else:
                bpd.append('ABDOMEN')
            thick.append(zspace)

        con, itm = np.unique(thick, return_counts=True)
        print('thick', con, itm)
        con, itm = np.unique(bpd, return_counts=True)
        print('BPD', con, itm, itm / itm.sum())

        conts, manu = np.unique(scanner, return_counts=True)
        conts1, manu1 = np.unique(kvps, return_counts=True)
        # print('scanner', conts, manu)
        print('exposure', np.mean(expos), np.quantile(expos, 0.25), np.quantile(expos, 0.75))
        print('kpv', conts1, manu1)
        print('scanner', conts, manu)
        import pdb
        pdb.set_trace()
        # for i in range(len(bpd)):
        #     newdf.append([bpd[i], scanner[i], exposure[i], thick[i]])
        # newdf = pd.DataFrame(newdf, columns=['bpd', 'scanner', 'exposure', 'thickness'])
        # newdf.to_csv('./steato_extra/pdff_ct.csv', index=False)
    elif source == 'dev':
        df1 = pd.read_excel('shengjing_supply_all_data.xlsx')
        df2 = pd.read_excel('轻度.xlsx', sheet_name='患者信息')
        df3 = pd.read_excel('中度.xlsx', sheet_name='患者信息')
        df4 = pd.read_excel('重度.xlsx', sheet_name='患者信息')
        df5 = pd.read_excel('健康对照组.xlsx', sheet_name='患者信息')
        df22 = pd.read_excel('./steato_extra/轻度_image.xlsx')
        df33 = pd.read_excel('./steato_extra/中度_image.xlsx')
        df44 = pd.read_excel('./steato_extra/重度_image.xlsx')
        df55 = pd.read_excel('./steato_extra/健康对照组_image.xlsx')
        bpdli = df2['检查部位,检查方法'].values.tolist() + df3['检查部位,检查方法'].values.tolist() + df4['检查部位,检查方法'].values.tolist() + \
                df5['检查部位,检查方法'].values.tolist()
        thick, bpd = [], []
        for i, row in df1.iterrows():
            zspace = row['spacing'].split(',')[-1]
            zspace = round(float(re.search(r'[-+]?\d*\.\d+|\d+', zspace).group()))
            thick.append(zspace)
        for i in bpdli:
            if '胸部' in i:
                bpd.append('CHEST')
            else:
                bpd.append('ABDOMEN')
        con, itm = np.unique(thick, return_counts=True)
        print('thick', con, itm, itm.sum())
        con, itm = np.unique(bpd, return_counts=True)
        print('BPD', con, itm, itm / itm.sum())
        kpvs, exposures, scanner = {}, {}, {}
        for i, row in df22.iterrows():
            pid = row['anonymize_ID']
            kpvs[pid] = row['KVP']
            exposures[pid] = row['Exposure']
            scanner[pid] = row['Manufacturer']
        for i, row in df33.iterrows():
            pid = row['anonymize_ID']
            kpvs[pid] = row['KVP']
            exposures[pid] = row['Exposure']
            scanner[pid] = row['Manufacturer']
        for i, row in df44.iterrows():
            pid = row['anonymize_ID']
            kpvs[pid] = row['KVP']
            exposures[pid] = row['Exposure']
            scanner[pid] = row['Manufacturer']
        for i, row in df55.iterrows():
            pid = row['anonymize_ID']
            kpvs[pid] = row['KVP']
            exposures[pid] = row['Exposure']
            scanner[pid] = row['Manufacturer']
        fikvp, fiexposure, fixscanner = [], [], []
        for i, row in df1.iterrows():
            pid = row['anonymize_ID']
            fikvp.append(kpvs[pid])
            fiexposure.append(exposures[pid])
            fixscanner.append(scanner[pid])
        conts, manu = np.unique(fixscanner, return_counts=True)
        conts1, manu1 = np.unique(fikvp, return_counts=True)
        print('scanner', conts, manu)
        print('exposure', np.mean(fiexposure), np.quantile(fiexposure, 0.25), np.quantile(fiexposure, 0.75))
        print('kpv', conts1, manu1)
        import pdb
        pdb.set_trace()
        # newdf=[]
        # for i in range(len(bpd)):
        #     newdf.append([bpd[i], scanner[i], fiexposure[i], thick[i]])
        # newdf = pd.DataFrame(newdf, columns=['bpd', 'scanner', 'exposure', 'thickness'])
        # newdf.to_csv('./steato_extra/pdff_ct.csv', index=False)
        # import pdb
        # pdb.set_trace()
    elif source == 'external':
        extnames, extgt = './steato_extra/rocs/mama_boostdistill_last/gulou/names.npy', './steato_extra/rocs/mama_boostdistill_last/gulou/labels.npy'
        zheyinames, zheyigt = './steato_extra/rocs/mama_boostdistill_last/zheyi/names.npy', './steato_extra/rocs/mama_boostdistill_last/zheyi/labels.npy'
        extnames, extgt = np.load(extnames), np.load(extgt)
        zheyinames, zheyigt = np.load(zheyinames), np.load(zheyigt)
        listban = ['ID058', 'ID073']
        exclu = ['ID062_Series_5611.nii.gz', 'ID163_Series_8887.nii.gz', 'ID189_Series_9999.nii.gz',
                 'ID191_Series_5594.nii.gz']
        gulou = []
        for bb in extnames:
            if bb not in exclu:
                if listban[0] not in bb or listban[1] not in bb:
                    if len(bb.split('.')[0].split('_')[-1]) != 4:
                        gulou.append(bb)
        zheyi = []
        for bb in zheyinames:
            zheyi.append(bb)

        df1 = pd.read_excel('./steato_extra/gulou/thicknessstats.xlsx')
        df2 = pd.read_excel('./steato_extra/鼓楼医院数据收集.xlsx', sheet_name='患者信息')
        df21 = pd.read_excel('./steato_extra/鼓楼医院数据收集.xlsx', sheet_name='图像信息')
        thick, bpd, timeint, scanner, kpv, mas = [], [], [], [], [], []
        date_format = '%Y/%m/%d'
        for i, row in df1.iterrows():
            fna = row['fname']
            if fna.split('[')[-1].split(']')[0].split("'")[1] in gulou:
                curfna = fna.split('[')[-1].split(']')[0].split("'")[1]
                cid = curfna.split('_')[0]
                cseries = curfna.split('_')[-1].split('.')[0]
                thick.append(round(row['thickness']))

                pid = int(fna.split('_')[0].split('ID')[-1])
                tarrow = df2.loc[df2['anonymize_ID'] == pid]
                tarrow1 = df21[(df21['anonymize_ID'] == cid) & (df21['series_no'] == cseries)]
                ctdes = tarrow['CT扫描时间'].values[0]
                scanner.append(tarrow1['Manufacturer'].values[0])
                kpv.append(int(tarrow1['KVP']))
                mas.append(int(tarrow1['Exposure']))

                cttime = find_first_timestamp(ctdes)
                cttime = datetime.strptime(cttime, date_format)
                bp = find_all_substrings_containing_phrase(ctdes, '平扫CT')
                if len(bp) == 1:
                    if '胸部' in bp[0]:
                        bpd.append('CHEST')
                    else:
                        bpd.append('ABDOMEN')
                else:
                    bpd.append('ABDOMEN')

                #     bpd.append('CHEST')
                # else:
                #     bpd.append('ABDOMEN')
                histi = tarrow['病理检查时间'].values[0]
                histi = datetime.utcfromtimestamp(histi.astype('O') / 1e9)
                time_interval = histi - cttime
                # Convert the timedelta64 object to an integer (number of days)
                time_interval_days = time_interval.days
                timeint.append(abs(time_interval_days))

        df3 = pd.read_excel('./steato_extra/zheyi_processed.xlsx', sheet_name='im_info')
        thick1, bpd1, scanner1, kpv1, mas1 = [], [], [], [], []
        for i in zheyi:
            fna = i.split('_')[0]
            sern = int(i.split('_')[2].split('.nii.gz')[0])
            subdf = df3.loc[df3['Accession Number'] == fna]
            row = subdf.loc[subdf['Series Number'] == sern]
            thick1.append(round(row['Slice Thickness'].values[0]))
            bp = row['Study Description'].values[0]
            if 'Chest' in bp or 'lung' in bp:
                bpd1.append('CHEST')
            else:
                bpd1.append('ABDOMEN')
            scanner1.append(row['Manufacturer'].values[0])
            kpv1.append(int(row['KVP']))
            mas1.append(int(row['Exposure']))

        thick += thick1
        bpd += bpd1
        scanner += scanner1
        kpv += kpv1
        mas += mas1
        con, itm = np.unique(thick, return_counts=True)
        print('thick', con, itm, itm.sum())
        con, itm = np.unique(bpd, return_counts=True)
        print('BPD', con, itm, itm / itm.sum())
        print('time interval', np.median(timeint), np.percentile(timeint, 25), np.percentile(timeint, 75))
        conts, manu = np.unique(scanner, return_counts=True)
        conts1, manu1 = np.unique(kpv, return_counts=True)
        print('scanner', conts, manu)
        print('exposure', np.mean(mas), np.quantile(mas, 0.25), np.quantile(mas, 0.75))
        print('kpv', conts1, manu1)
        newdf = []
        for i in range(len(bpd)):
            newdf.append([bpd[i], scanner[i], mas[i], thick[i]])
        newdf = pd.DataFrame(newdf, columns=['bpd', 'scanner', 'exposure', 'thickness'])
        newdf.to_csv('./steato_extra/external_ct.csv', index=False)
        import pdb
        pdb.set_trace()

    elif source == "pdff":

        names = np.load('./steato_extra/rocs/mama_boostdistill_first/PDFF/names.npy')

        df1 = pd.read_excel('./steato_extra/pdff/anonymized_results1.xlsx')
        df2 = pd.read_excel('./steato_extra/pdff/anonymized_results2.xlsx')
        df3 = pd.read_excel('./steato_extra/pdff/anonymized_results3.xlsx')
        df4 = pd.read_excel('./steato_extra/pdff/anonymized_results4.xlsx')
        df = pd.read_excel('./steato_extra/pdff/PDFF_CT_gt.xlsx')
        merged_df = pd.concat([df1, df2, df3, df4], ignore_index=True)

        scanmap = {}
        pattern = r'[\u4e00-\u9fff]+'
        thick = []
        gender, age = [], []
        scanner = []
        exposure = []
        kpv = []
        cids = []
        # tarids = []
        for k in names:
            if k == '4093QUJIANBEN2024-04-14-1027178507_series1.nii.gz':
            result = re.findall(pattern, k)
            pid = ''.join(result)
            result1 = re.split(pattern, k)
            ids = int(result1[0])
            if ids < 10:
                newna = "00" + str(ids) + pid
            elif ids >= 10 and ids < 100:
                newna = "0" + str(ids) + pid
            else:
                newna = str(ids) + pid

            fna = k.split('_')[-1]
            matching_rows = merged_df[merged_df['case_id'].str.contains(newna, case=False, na=False)]
            if matching_rows.empty:
                print(k)

            for i, row in matching_rows.iterrows():
                if row['sequence_name'] == fna:
                    cids.append(ids)
                    cids.append(row['case_id'])
                    thick.append(row['Slice Thickness'])
                    if 'M' in row["Patient's Sex"]:
                        gender.append(1)
                    else:
                        gender.append(0)
                    cage = row["Patient's Age"]
                    age.append(int(cage[1:-1]))
                    scanner.append(row['Manufacturer'])
                    exposure.append(int(row['Exposure']))
                    kpv.append(int(row['KVP']))

        conts, manu = np.unique(scanner, return_counts=True)
        conts1, manu1 = np.unique(kpv, return_counts=True)
        print('scanner', conts, manu)
        print('exposure', np.mean(exposure), np.quantile(exposure, 0.25), np.quantile(exposure, 0.75))
        print('kpv', conts1, manu1)
        print('male', sum(gender))
        print('female', 375 - sum(gender))
        print('age', np.mean(age), np.quantile(age, 0.25), np.quantile(age, 0.75))

        con, itm = np.unique(thick, return_counts=True)
        print('thick', con, itm, itm.sum())
        for i, row in df1.iterrows():
            pid = row['case_id']
            # print(pid)
            result = re.findall(pattern, pid)
            pid = ''.join(result)
            bd = row['Body Part Examined']
            scanmap[pid] = bd

        for i, row in df2.iterrows():
            pid = row['case_id']
            # print(pid)
            result = re.findall(pattern, pid)
            pid = ''.join(result)
            bd = row['Body Part Examined']
            scanmap[pid] = bd

        for i, row in df3.iterrows():
            pid = row['case_id']
            # print(pid)
            result = re.findall(pattern, pid)
            pid = ''.join(result)
            bd = row['Body Part Examined']
            scanmap[pid] = bd

        for i, row in df4.iterrows():
            pid = row['case_id']
            # print(pid)
            result = re.findall(pattern, pid)
            pid = ''.join(result)
            bd = row['Body Part Examined']
            scanmap[pid] = bd
        type, timeint = [], []
        abd, che = 0, 0
        s0, s1, s2, s3 = 0, 0, 0, 0
        bpd = []

        for i, row in df.iterrows():
            na = row['name']
            ctdes = row['ct_date']
            histi = row['mr_date']
            cttime = parse_date(ctdes)

            histi = parse_date(histi)
            time_interval = histi - cttime
            time_interval_days = time_interval.days
            timeint.append(abs(time_interval_days))

            type.append(scanmap[na])
            if scanmap[na] == 'ABDOMEN' or scanmap[na] == 'ABDOMEN ':
                abd += 1
                bpd.append('ABDOMEN')
            else:
                che += 1
                bpd.append('CHEST')
            if row['FF'] >= 5 and row['FF'] < 15:
                s1 += 1
            elif row['FF'] >= 15 and row['FF'] < 25:
                s2 += 1
            elif row['FF'] >= 25:
                s3 += 1
            elif row['FF'] < 5:
                s0 += 1
        print('time interval', np.median(timeint), np.percentile(timeint, 25), np.percentile(timeint, 75))
        print('type_scans', abd, che)
        print('stage', s0, s1, s2, s3)
        newdf = []
        for i in range(len(bpd)):
            newdf.append([bpd[i], scanner[i], exposure[i], thick[i]])
        newdf = pd.DataFrame(newdf, columns=['bpd', 'scanner', 'exposure', 'thickness'])
        newdf.to_csv('./steato_extra/pdff_ct.csv', index=False)
        import pdb
        pdb.set_trace()


    elif source == "internal":
        intnames = './steato_extra/rocs/mama_boostdistill_last/ext3/names.npy'
        listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
        intnames = np.load(intnames)
        intli = []
        for i in intnames:
            if i not in listban:
                intli.append(i)
        df1 = pd.read_excel('./steato_extra/脂肪肝img.xlsx')
        df2 = pd.read_excel('./steato_extra/脂肪肝ext1_img.xlsx')
        df3 = pd.read_excel('./steato_extra/脂肪肝ext2_img.xlsx')
        thick, bpd, scanner, kpv, mas = [], [], [], [], []
        for i in intli:
            if 'Patient' in i:
                pid = int(i.split('_')[-1].split('.nii.gz')[0])
                row = df2.loc[df2['anonymize_ID'] == pid]
                thick.append(
                    round(float(re.search(r'[-+]?\d*\.\d+|\d+', row['spacing'].values[0].split(',')[-1]).group())))
                bp = row['BodyPartExamined'].values[0]
                if 'CHEST' in bp:
                    bpd.append('CHEST')
                else:
                    bpd.append('ABDOMEN')

                scanner.append(row['Manufacturer'].values[0])
                kpv.append(int(row['KVP']))
                mas.append(int(row['Exposure']))
            elif 'NC' in i:
                tar = [201, 2, '201_1', '201_2', '201_3']
                pid = int(i.split('_')[0])
                subdf = df1.loc[df1['anonymize_ID'] == pid]
                for _, row in subdf.iterrows():
                    ser = row['series_no']
                    if ser in tar:
                        thick.append(round(
                            float(re.search(r'[-+]?\d*\.\d+|\d+', row['spacing'].split(',')[-1]).group())))
                        bp = row['BodyPartExamined']
                        if 'CHEST' in bp or 'LUNG' in bp:
                            bpd.append('CHEST')
                        else:
                            bpd.append('ABDOMEN')

                if isinstance(row['Manufacturer'], str):
                    scanner.append(row['Manufacturer'])
                else:
                    scanner.append(row['Manufacturer'].values[0])

                kpv.append(int(row['KVP']))
                mas.append(int(row['Exposure']))
            else:
                pid = i.split('.nii.gz')[0][7:]

                row = df3.loc[df3['series_no'] == pid]
                thick.append(
                    round(float(re.search(r'[-+]?\d*\.\d+|\d+', row['spacing'].values[0].split(',')[-1]).group())))
                bp = row['BodyPartExamined'].values[0]
                if 'CHEST' in bp:
                    bpd.append('CHEST')
                else:
                    bpd.append('ABDOMEN')
                scanner.append(row['Manufacturer'].values[0])
                kpv.append(int(row['KVP']))
                mas.append(int(row['Exposure']))

        df4 = pd.read_excel('./steato_extra/脂肪肝ext2.xlsx', sheet_name='病理结果')
        timeint = []
        for i, row in df4.iterrows():
            histtime = row['检查时间']
            cttime = row['ct检查时间']
            time_interval = histtime - cttime
            # Convert the timedelta64 object to an integer (number of days)
            time_interval_days = time_interval.days
            timeint.append(abs(time_interval_days))
        print('time int', np.median(timeint), np.percentile(timeint, 25), np.percentile(timeint, 75))
        con, itm = np.unique(thick, return_counts=True)
        print('thick', con, itm, itm.sum())
        con, itm = np.unique(bpd, return_counts=True)
        print('BPD', con, itm, itm / itm.sum())
        conts, manu = np.unique(scanner, return_counts=True)
        conts1, manu1 = np.unique(kpv, return_counts=True)
        print('scanner', conts, manu)
        print('exposure', np.mean(mas), np.quantile(mas, 0.25), np.quantile(mas, 0.75))
        print('kpv', conts1, manu1)
        newdf = []
        for i in range(len(bpd)):
            newdf.append([bpd[i], scanner[i], mas[i], thick[i]])
        newdf = pd.DataFrame(newdf, columns=['bpd', 'scanner', 'exposure', 'thickness'])
        newdf.to_csv('./steato_extra/internal_ct.csv', index=False)

    elif source == 'cect':
        base_dir = '/nas/yuanwu.gy/multiphasic_NC_processed/'
        all_file = glob.glob(base_dir + '*.nii.gz')
        affna = []
        for fa in all_file:
            affna.append(fa.split('/')[-1])
        tarffna = []
        for i in affna:
            tarffna.append(i.split('_')[0])
        cefna = [int(i) if i.isdigit() else i for i in tarffna]

        excel = './steato_extra/multiphasic.xlsx'
        df = pd.read_excel(excel, sheet_name='ct_pdff_image')
        df1 = pd.read_excel(excel, sheet_name='zheyi_phase2_image')
        df2 = pd.read_excel(excel, sheet_name='zheyi_image')
        df3 = pd.read_excel(excel, sheet_name='gulou_image')
        df4 = pd.read_excel(excel, sheet_name='shengjing_image')
        df5 = pd.read_excel(excel, sheet_name='ext_image')
        kpvs, scanners, exposures = {}, {}, {}
        for i, row in df.iterrows():

            cid = row['CaseID']
            if isinstance(cid, str):
                cid = cid.replace(" ", "")
            if cid in cefna:
                kpvs[cid] = row['KVP']
                scanners[cid] = row['Manufacturer']
                exposures[cid] = row['Exposure']
        for i, row in df1.iterrows():
            cid = row['Accession Number']
            if isinstance(cid, str):
                cid = cid.replace(" ", "")
            if cid in cefna:
                kpvs[cid] = row['KVP']
                scanners[cid] = row['Manufacturer']
                exposures[cid] = row['Exposure']
        for i, row in df2.iterrows():
            cid = row['Accession Number']
            if isinstance(cid, str):
                cid = cid.replace(" ", "")
            if cid in cefna:
                kpvs[cid] = row['KVP']
                scanners[cid] = row['Manufacturer']
                exposures[cid] = row['Exposure']
        for i, row in df3.iterrows():
            cid = row['anonymize_ID']
            if isinstance(cid, str):
                cid = cid.replace(" ", "")
            if cid in cefna:
                kpvs[cid] = row['KVP']
                scanners[cid] = row['Manufacturer']
                exposures[cid] = row['Exposure']

        for i, row in df4.iterrows():
            cid = row['anonymize_ID']
            if isinstance(cid, str):
                cid = cid.replace(" ", "")
            if cid in cefna:
                kpvs[cid] = row['KVP']
                scanners[cid] = row['Manufacturer']
                exposures[cid] = row['Exposure']
        for i, row in df5.iterrows():
            cid = row['anonymize_ID']
            if isinstance(cid, str):
                cid = cid.replace(" ", "")
            if cid in cefna:
                kpvs[cid] = row['KVP']
                scanners[cid] = row['Manufacturer']
                exposures[cid] = row['Exposure']
        for k in cefna:
            if k not in scanners:
                print(k)
        conts, manu = np.unique(list(scanners.values()), return_counts=True)
        conts1, manu1 = np.unique(list(kpvs.values()), return_counts=True)
        mas = []
        for k, v in exposures.items():
            mas.append(float(v))

        print('scanner', conts, manu, sum(manu))
        print('exposure', np.mean(mas), np.quantile(mas, 0.25), np.quantile(mas, 0.75))
        print('kpv', conts1, manu1, sum(manu1))


    elif source == "screen":
        df3 = pd.read_excel('US_血液.xlsx', sheet_name='US+血液')
        ids = df3['No'].tolist()
        df1 = pd.read_excel('./steato_extra/shengjing_all_ctsi1.xlsx')
        # df1 = pd.read_excel('shengjing_all_data.xlsx', sheet_name='image_info')
        df1b = pd.read_excel('shengjing_all_data.xlsx', sheet_name='patient_info')
        df2 = pd.read_csv('shengjing_all_NC.csv')

        thick, bpd, timeint, kpv, expo, scanner = [], [], [], [], [], []
        for pid in ids:
            if pid != 1310:
                tarser = df2.loc[df2['No'] == pid]['series_no'].values[0]
                if tarser.isdigit():
                    tarser = int(tarser)
                subdf = df1.loc[df1['anonymize_ID'] == pid]

                zspace = round(float(re.search(r'[-+]?\d*\.\d+|\d+',
                                               subdf.loc[subdf['series_no'] == tarser]['spacing'].values[0].split(',')[
                                                   -1]).group()))
                scanner.append(subdf.loc[subdf['series_no'] == tarser]['Manufacturer'].values[0])
                expo.append(subdf.loc[subdf['series_no'] == tarser]['Exposure'].values[0])
                kpv.append(subdf.loc[subdf['series_no'] == tarser]['KVP'].values[0])
                row = df1b.loc[df1b['anonymize_ID'] == pid]
                bp = row['CT扫描方法'].values[0]
                timeint.append(row['时间差值'].values[0])
                if '胸部' in bp:
                    bpd.append('CHEST')
                else:
                    bpd.append('ABDOMEN')
                thick.append(zspace)
        con, itm = np.unique(thick, return_counts=True)
        print('thick', con, itm)
        con, itm = np.unique(bpd, return_counts=True)
        print('BPD', con, itm, itm / itm.sum())
        print('time_interval', np.median(timeint), np.percentile(timeint, 25), np.percentile(timeint, 75))
        conts, manu = np.unique(scanner, return_counts=True)
        conts1, manu1 = np.unique(kpv, return_counts=True)
        # print('scanner', conts, manu)
        print('exposure', np.mean(expo), np.quantile(expo, 0.25), np.quantile(expo, 0.75))
        print('kpv', conts1, manu1)
        print('scanner', conts, manu)
        import pdb
        pdb.set_trace()
    elif source == "rw":
        df1 = pd.read_excel('unifesp_hu_samples.xlsx')
        df2 = pd.read_excel('UNIFESP_Image_info.xlsx')
        # df3= pd.read_excel('./steato_extra/rw_dataframe.xlsx')
        df3 = pd.read_excel('./steato_extra/rw_dataframe_image.xlsx')
        # spid_thick, spid_bpd, spid_expo, spid_scan, spid_kpvs=[], [], [], [], []
        # for i, row in df3.iterrows():
        #     spid_thick.append(round(row[4]))
        #     spid_bpd.append(row[2])
        #     spid_expo.append(row['Exposure'])
        #     spid_scan.append(row['Manufacturer'])
        #     spid_kpvs.append(row['KVP'])

        unifesp_thick, unifesp_bpd, unifesp_expo, unifesp_kpvs = [], [], [], []

        newdf = []
        for i, row in df1.iterrows():
            pid = row['fname'].split('_')[0]
            ser = row['fname'].split('_')[-1].split('.nii.gz')[0]
            subdf = df2.loc[df2['anonymize_ID'] == int(pid)]
            trow = subdf.loc[subdf['series_no'] == ser]
            zspace = round(float(re.search(r'[-+]?\d*\.\d+|\d+', trow['spacing'].values[0].split(',')[-1]).group()))
            bp = trow['StudyDescription'].values[0]
            unifesp_thick.append(zspace)
            unifesp_bpd.append(bp)

            unifesp_expo.append(trow['Exposure'].values[0])
            unifesp_kpvs.append(trow['KVP'].values[0])
            newdf.append([row['fname'], 'UNIFESP', bp, row['label']])
        newdf = pd.DataFrame(newdf)
        newdf.to_excel('f5a.xlsx')
        import pdb
        pdb.set_trace()
        final_thick = spid_thick + unifesp_thick
        final_bpd = spid_bpd + unifesp_bpd
        spid_kpvs += unifesp_kpvs
        spid_expo += unifesp_expo

        con, itm = np.unique(final_thick, return_counts=True)
        print('thick', con, itm)
        con, itm = np.unique(final_bpd, return_counts=True)
        print('BPD', con, itm, itm / itm.sum())
        conts, manu = np.unique(spid_scan, return_counts=True)

        print('exposure', np.mean(spid_expo), np.median(spid_expo), np.quantile(spid_expo, 0.25),
              np.quantile(spid_expo, 0.75))

        print('scanner', conts, manu)
        import pdb
        pdb.set_trace()


def get_patient_char():
    df1 = pd.read_excel('all_steatosis_patient_hu_samples.xlsx')
    df2 = pd.read_excel('./steato_extra/脂肪肝.xlsx')
    df3 = pd.read_excel('./steato_extra/脂肪肝ext1.xlsx')
    df4 = pd.read_excel('./steato_extra/脂肪肝ext2.xlsx')
    cliinfo = pd.read_excel('US_血液.xlsx', sheet_name='US+血液')
    ages, sexs, pids = df1['AGE'].tolist(), df1['SEX'].tolist(), df1['anonymize_ID'].tolist()
    ages1, id1, sex1 = df2['PatientAge'].tolist(), df2['anonymize_ID'].tolist(), df2['PatientSex'].tolist()
    ages2, id2, sex2 = df3['PatientAge'].tolist(), df3['anonymize_ID'].tolist(), df3['PatientSex'].tolist()
    ages3, sex3 = df4['年龄'].tolist(), df4['性别'].tolist()
    timeinter = df1['时间差值'].tolist()
    timeinter = list(map(abs, timeinter))
    timeinter = [number for number in timeinter if number <= 90]
    new = {}
    for i, j in zip(ages1, id1):
        if j not in new and j != 68:
            new[j] = int(i[1:3])
    ages += list(new.values())
    new = []
    exc = [30, 34, 68]
    for i, j in zip(ages2, id2):
        if j not in exc:
            new.append(int(i[1:3]))
    ages += new
    new = []
    for i in ages3:
        new.append(int(i[0:2]))
    ages += new
    #############
    ##ages stats#
    #############
    mean, std, mi, ma = statistics.mean(ages), statistics.stdev(ages), min(ages), max(ages)
    print('age', mean, std, mi, ma)
    new = {}
    for i, j in zip(sex1, id1):
        if j not in new and j != 68:
            new[j] = i
    sexs += list(new.values())
    new = []
    exc = [30, 34, 68]
    for i, j in zip(sex2, id2):
        if j not in exc:
            new.append(i)
    #############
    ##sex stats#
    #############
    sexs += new
    sexs += sex3
    male, female = 0, 0
    for i in sexs:
        if i == '男' or i == 'M':
            male += 1
        else:
            female += 1
    print('sex', male, female, male / (male + female), female / (male + female))

    ################
    ##clinicalstats#
    ################
    bmi, ast, alt, ggt, glucose, tg, hdl, ldl, chol, tb = [], [], [], [], [], [], [], [], [], []
    for i, row in cliinfo.iterrows():
        if row['No'] in pids:
            bmi.append(row['BMI'])
            ast.append(row['AST'])
            alt.append(row['ALT'])
            ggt.append(row['GGT'])
            glucose.append(row['GLU0'])
            tg.append(row['TG'])
            hdl.append(row['HDL.C'])
            ldl.append(row['LDL.C'])
            chol.append(row['CHOL'])
            tb.append(row['TBIL'])
    mean, std, mi, ma = statistics.mean(bmi), statistics.stdev(bmi), min(bmi), max(bmi)
    print('bmi', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(ast), statistics.stdev(ast), min(ast), max(ast)
    print('ast', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(alt), statistics.stdev(alt), min(alt), max(alt)
    print('alt', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(ggt), statistics.stdev(ggt), min(ggt), max(ggt)
    print('ggt', mean, std, mi, ma)
    ast_alt_ratio = [a / b for a, b in zip(ast, alt)]
    mean, std, mi, ma = statistics.mean(ast_alt_ratio), statistics.stdev(ast_alt_ratio), min(ast_alt_ratio), max(
        ast_alt_ratio)
    print('ast/alt ratio', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(glucose), statistics.stdev(glucose), min(glucose), max(glucose)
    print('glucose', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(tg), statistics.stdev(tg), min(tg), max(tg)
    print('triglycerides', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(hdl), statistics.stdev(hdl), min(hdl), max(hdl)
    print('hdl', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(ldl), statistics.stdev(ldl), min(ldl), max(ldl)
    print('ldl', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(chol), statistics.stdev(chol), min(chol), max(chol)
    print('chol', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(tb), statistics.stdev(tb), min(tb), max(tb)
    print('tb', mean, std, mi, ma)
    mean, std, mi, ma = statistics.mean(timeinter), statistics.stdev(timeinter), min(timeinter), max(timeinter)
    print('time', mean, std, mi, ma)
    steato = df1['histo_stage'].tolist()
    steato = [3 if number == 4 else number for number in steato]
    pred = './steato_extra/probs.npy'
    label = './steato_extra/labels.npy'
    fnames = './steato_extra/names.npy'
    labelnew = []
    pred = np.load(pred, allow_pickle=True)
    label = np.load(label, allow_pickle=True)
    fnames = np.load(fnames, allow_pickle=True)
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    for kk, vv, bb in zip(pred, label, fnames):
        if bb not in listban:
            labelnew.append(vv)
    final_label = steato + labelnew
    con, it = np.unique(final_label, return_counts=True)
    total = sum(it)
    # Convert each number into a percentage of the total sum
    percentages = [(number / total) * 100 for number in it]
    print('S', percentages)


import math
from datetime import datetime
import SimpleITK as sitk


def load_sitk_vol(im_path):
    if im_path.endswith('.nii') or im_path.endswith('.nii.gz'):
        vol = sitk.ReadImage(im_path)
    else:
        reader = sitk.ImageSeriesReader()
        series = reader.GetGDCMSeriesFileNames(im_path)
        reader.SetFileNames(series)
        vol = reader.Execute()
    return vol





def get_nii_gz_files(directory):
    pattern = os.path.join(directory, '**', '*.nii.gz')
    nii_gz_files = glob.glob(pattern, recursive=True)
    return nii_gz_files


def reshape_cv2(seg, target_dim):
    x, y, z = target_dim
    seg = cv2.resize(seg, dsize=(x, y), interpolation=cv2.INTER_NEAREST)
    seg = seg.swapaxes(0, 2)
    seg = cv2.resize(seg, dsize=(y, z), interpolation=cv2.INTER_NEAREST)
    seg = seg.swapaxes(0, 2)
    return seg


def im_grad_mapping(level=0):
    ####IG versus liver attenuation###
    source = 'combine'
    if source == 'internal':
        cpath = './steato_extra/internal_test/steatoext_roi_abs_mask_inte50_nrt10/ori_res.json.npy'
        apath = './steato_extra/internal_test/steatoext_roi_abs_mask_inte50_nrt10/grad_res.json.npy'
        names = './steato_extra/internal_test/names.npy'
        labels = './steato_extra/internal_test/labels.npy'
    elif source == 'external':
        cpath = './steato_extra/gulou/gulou_roi_abs_mask_inte50_nrt1/ori_res.json.npy'
        apath = './steato_extra/gulou/gulou_roi_abs_mask_inte50_nrt1/grad_res.json.npy'
        names = './steato_extra/gulou/names.npy'
        labels = './steato_extra/gulou/labels.npy'
        cpath1 = './steato_extra/zheyi/zheyi_roi_abs_mask_inte50_nrt1/ori_res.json.npy'
        apath1 = './steato_extra/zheyi/zheyi_roi_abs_mask_inte50_nrt1/grad_res.json.npy'
        names1 = './steato_extra/zheyi/zheyi_roi_abs_mask_inte50_nrt1/names.npy'
        labels1 = './steato_extra/zheyi/zheyi_roi_abs_mask_inte50_nrt1/labels.npy'

    elif source == 'combine':
        cpath = './steato_extra/internal_test/steatoext_roi_abs_mask_inte50_nrt10/ori_res.json.npy'
        apath = './steato_extra/internal_test/steatoext_roi_abs_mask_inte50_nrt10/grad_res.json.npy'
        names = './steato_extra/internal_test/names.npy'
        labels = './steato_extra/internal_test/labels.npy'
        cpath1 = './steato_extra/gulou/gulou_roi_abs_mask_inte50_nrt10/ori_res.json.npy'
        apath1 = './steato_extra/gulou/gulou_roi_abs_mask_inte50_nrt10/grad_res.json.npy'
        names1 = './steato_extra/gulou/names.npy'
        labels1 = './steato_extra/gulou/labels.npy'
        cpath2 = './steato_extra/zheyi/zheyi_roi_abs_mask_inte50_ntr10/ori_res.json.npy'
        apath2 = './steato_extra/zheyi/zheyi_roi_abs_mask_inte50_ntr10/grad_res.json.npy'
        names2 = './steato_extra/zheyi/zheyi_roi_abs_mask_inte50_nrt1/names.npy'
        labels2 = './steato_extra/zheyi/zheyi_roi_abs_mask_inte50_nrt1/labels.npy'

    else:
        cpath = '/Users/scat5837/Documents/liver_data/selectpdff_roi_abs_mask_mama_step50_ntr1/ori_res.json.npy'
        apath = '/Users/scat5837/Documents/liver_data/selectpdff_roi_abs_mask_mama_step50_ntr1/grad_res.json.npy'
        # names = './steato_extra/gulou/names.npy'
        # labels = './steato_extra/gulou/labels.npy'

    df = pd.read_excel('bioclinical_feat.xlsx', sheet_name='bioclifeat')

    if source == 'internal':
        loaded_data = np.load(cpath, allow_pickle=True).item()
        grad = np.load(apath, allow_pickle=True).item()
        fnames, labels = np.load(names), np.load(labels)
        listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    elif source == 'combine':
        loaded_data = np.load(cpath, allow_pickle=True).item()
        grad = np.load(apath, allow_pickle=True).item()
        loaded_data1 = np.load(cpath1, allow_pickle=True).item()
        grad1 = np.load(apath1, allow_pickle=True).item()
        loaded_data2 = np.load(cpath2, allow_pickle=True).item()
        grad2 = np.load(apath2, allow_pickle=True).item()
        fnames, labels = np.load(names), np.load(labels)
        fnames1, labels1 = np.load(names1), np.load(labels1)
        fnames2, labels2 = np.load(names2), np.load(labels2)
        fnames, labels = np.concatenate((fnames, fnames1)), np.concatenate((labels, labels1))
        fnames, labels = np.concatenate((fnames, fnames2)), np.concatenate((labels, labels2))

        loaded_data, grad = {**loaded_data, **loaded_data1, **loaded_data2}, {**grad, **grad1, **grad2}

        listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz', 'ID062_Series_5611.nii.gz',
                   'ID163_Series_8887.nii.gz', 'ID189_Series_9999.nii.gz',
                   'ID191_Series_5594.nii.gz']
        fjson = './steato_extra/zheyi_res.json'
        with open(fjson, 'r') as file:
            zheyidata = json.load(file)
    else:
        loaded_data = np.load(cpath, allow_pickle=True).item()
        grad = np.load(apath, allow_pickle=True).item()
        fnames, labels = np.load(names), np.load(labels)
        # listban = ['ID058', 'ID073']
        listban = ['ID062_Series_5611.nii.gz', 'ID163_Series_8887.nii.gz', 'ID189_Series_9999.nii.gz',
                   'ID191_Series_5594.nii.gz']

    exclu = ['ID062_Series_5611.nii.gz', 'ID163_Series_8887.nii.gz', 'ID189_Series_9999.nii.gz',
             'ID191_Series_5594.nii.gz']
    coords, labelnew = [], []
    if level == 0:
        tarid = 0
        titl = 'Whole Liver Mean'
    elif level == 1:
        tarid = 1
        titl = 'ROI1 Mean'
    elif level == 2:
        tarid = 2
        titl = 'ROI2 Mean'
    else:
        tarid = 3
        titl = 'ROI3 Mean'

    if_norm = False

    for vv, bb in zip(labels, fnames):
        # if bb not in exclu:
        # if listban[0] not in bb or listban[1] not in bb:
        #     if len(bb.split('.')[0].split('_')[-1]) != 4 and source=='gulou':
        #         print(bb, loaded_data[bb])
        #         if loaded_data[bb]!=[]:
        #             labelnew.append(vv)
        #             if if_norm:
        #                 coords.append([loaded_data[bb][tarid], grad[bb][tarid]])
        #             else:
        #                 na= df[df['pid'] == bb].values[0][3:7]
        #                 coords.append([na[tarid], grad[bb][tarid]])
        if bb not in listban:
            if bb in loaded_data:
                print(bb, loaded_data[bb])
                if loaded_data[bb] != []:
                    labelnew.append(vv)
                    if if_norm:
                        coords.append([loaded_data[bb][tarid], grad[bb][tarid]])
                    else:
                        if bb in zheyidata:
                            cval = [zheyidata[bb]['liver_hu'], zheyidata[bb]['liver_roi1'], zheyidata[bb]['liver_roi2'],
                                    zheyidata[bb]['liver_roi3']]
                            coords.append([cval[tarid], grad[bb][tarid]])

                        else:
                            na = df[df['pid'] == bb].values[0][3:7]
                            coords.append([na[tarid], grad[bb][tarid]])

    coords, labelnew = np.array(coords), np.array(labelnew)

    ids = [0, 1, 2, 3]
    head_names = ['None (S0)', 'Mild (S1)', 'Moderate (S2)', 'Severe (S3)']
    colors = ['#7ed3f6', '#92c86b', '#018f52', '#2c3385']
    # colors = ['#DBE5F7', '#BAD2E1', '#96C2D4', '#6CBAD8']
    colormap = {0: '#7ed3f6', 1: '#92c86b', 2: '#018f52', 3: '#2c3385'}

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.set(style="white")
    for i, col, label in zip(ids, colors, head_names):
        ax.scatter(coords[labelnew == i, 0], coords[labelnew == i, 1], c=col, marker='o', label=label)
    newdf = []
    for i in range(coords.shape[0]):
        la = labelnew[i]
        if la == 0:
            lab = 'S0'
        elif la == 1:
            lab = 'S1'
        elif la == 2:
            lab = 'S2'
        else:
            lab = 'S3'

        newdf.append([coords[i, 0], coords[i, 1], lab])
    newdf = pd.DataFrame(newdf)
    newdf.to_excel('f4a.xlsx')

    for label in np.unique(labels):
        # sns.kdeplot(coords[labelnew== label, 0], ax=ax, color=colormap[label], lw=1.5, vertical=False)
        # sns.kdeplot(coords[labelnew == label, 1], ax=ax, color=colormap[label], lw=1.5, vertical=True)
        sns.kdeplot(x=coords[labelnew == label, 0], y=coords[labelnew == label, 1], levels=[0.45], alpha=0.3,
                    linewidths=2, color=colormap[label])
    # plt.title(titl, fontsize=16)
    if if_norm:
        xaxis_name = 'Normalized Liver Attenuation'
    else:
        xaxis_name = 'Liver Attenuation [HU]'
    plt.xlabel(xaxis_name, fontsize=16)
    plt.ylabel('Integrated Gradients Values', fontsize=16)
    le1 = plt.legend(loc='upper left', fontsize=14, title='Histology-proved Setatosis Grades')
    le1.get_title().set_fontsize(14)

    fig, ax = plt.subplots(figsize=(8, 8))
    for label, name in zip(np.unique(labels), head_names):
        sns.kdeplot(coords[labelnew == label, 0], ax=ax, color=colormap[label], vertical=False, fill=True, alpha=.5,
                    linewidth=0, label=name)
        # sns.kdeplot(coords[labelnew == label, 1], ax=ax, color=colormap[label], lw=1.5, vertical=True)
    le2 = plt.legend(loc='upper left', fontsize=14, title='Histology-proved Setatosis Grades')
    le2.get_title().set_fontsize(14)
    plt.xlabel(xaxis_name, fontsize=16)
    plt.ylabel('Density', fontsize=16)
    fig, ax = plt.subplots(figsize=(8, 8))
    for label, name in zip(np.unique(labels), head_names):
        # sns.kdeplot(coords[labelnew == label, 0], ax=ax, color=colormap[label], lw=1.5, vertical=False)
        sns.kdeplot(coords[labelnew == label, 1], ax=ax, color=colormap[label], vertical=False, fill=True, alpha=.5,
                    linewidth=0, label=name)
    le3 = plt.legend(loc='upper left', fontsize=14, title='Histology-proved Setatosis Grades')
    le3.get_title().set_fontsize(14)
    plt.xlabel('Integrated Gradients Values', fontsize=16)
    plt.ylabel('Density', fontsize=16)
    # ori, grads=[], []
    # for k, v in loaded_data.items():
    #     ori.append(v[0])
    #     grads.append(grad[k][0])
    # fig, ax = plt.subplots()
    # plt.scatter(ori,grads)
    plt.show()



import nibabel as nib




def convert_2d_to_percentage_and_round(array_2d):
    """
    Convert each item in the 2D array to a percentage and round to the nearest integer.

    Args:
        array_2d (list of list of float): The input 2D array of floats.

    Returns:
        list of list of int: The 2D array with each item converted to a percentage and rounded to an integer.
    """

    return [round(sublist * 100, 1) for sublist in array_2d]


from matplotlib.lines import Line2D


def barplot_w_woai(precalculate=True):
    # def compute_statistics(bootstrap_results, category):
    #     means = []
    #     std_devs = []
    #
    #     for group in bootstrap_results:
    #         data = bootstrap_results[group][category]
    #         mean = np.mean(data)
    #         std_dev = np.std(data)
    #
    #         means.append(mean)
    #         std_devs.append(std_dev)
    #
    #     return np.array(means), np.array(std_devs)
    if precalculate:
        s1w = np.load('./steato_extra/reader_res/s1w.npy', allow_pickle=True)
        s1wo = np.load('./steato_extra/reader_res/s1wo.npy', allow_pickle=True)
        s2w = np.load('./steato_extra/reader_res/s2w.npy', allow_pickle=True)
        s2wo = np.load('./steato_extra/reader_res/s2wo.npy', allow_pickle=True)
        s3w = np.load('./steato_extra/reader_res/s3w.npy', allow_pickle=True)
        s3wo = np.load('./steato_extra/reader_res/s3wo.npy', allow_pickle=True)
        junior, midsenior = ['r2', 'r8', 'r12', 'r3', 'rchun'], ['r6', 'r9', 'r1', 'r10', 'ryin', 'r5']
        # junior, midsenior = ['r2', 'r8', 'r12', 'r3'], ['r6', 'r9', 'r1', 'r10', 'r5']
        # junior, midsenior = ['r2', 'r8', 'r12', 'r3'], ['r6', 'r9', 'r1', 'r10']

        tovis, cate = 's1', 'specs'
        residmap = {'acc': 1, 'bacc': 2, 'f1': 3, 'specs': 4, 'sens': 5, 'ppvs': 6, 'npvs': 7}

        # 示例数据
        if tovis == 's1':

            wores, wres = s1wo[residmap[cate]], s1w[residmap[cate]]
            meanwo, meanw, juwo, juw, midswo, midsw = [], [], [], [], [], []

            for k, v in wores.items():
                meanwo.append(v[0])
                meanw.append(wres[k][0])
            mean1, mean1w = np.mean(meanwo), np.mean(meanw)
            std1, std1w = np.std(meanwo), np.std(meanw)

            for k, v in wores.items():
                if k in junior:
                    juwo.append(v[0])
                    juw.append(wres[k][0])
            mean2, mean2w = np.mean(juwo), np.mean(juw)
            std2, std2w = np.std(juwo), np.std(juw)

            for k, v in wores.items():

                if k in midsenior:
                    midswo.append(v[0])
                    midsw.append(wres[k][0])
            mean3, mean3w = np.mean(midswo), np.mean(midsw)
            std3, std3w = np.std(midswo), np.std(midsw)

            bootstrap_means = {
                'juniors': {'Unassisted': mean2, 'Assisted': mean2w},
                'mid-seniors': {'Unassisted': mean3, 'Assisted': mean3w},
                'Average': {'Unassisted': mean1, 'Assisted': mean1w}
            }
            bootstrap_stds = {
                'Average': {'Unassisted': std1, 'Assisted': std1w},
                'juniors': {'Unassisted': std2, 'Assisted': std2w},
                'mid-seniors': {'Unassisted': std3, 'Assisted': std3w}
            }


        elif tovis == 's2':
            wores, wres = s2wo[residmap[cate]], s2w[residmap[cate]]
            meanwo, meanw, juwo, juw, midswo, midsw = [], [], [], [], [], []

            for k, v in wores.items():
                meanwo.append(v[0])
                meanw.append(wres[k][0])
            mean1, mean1w = np.mean(meanwo), np.mean(meanw)
            std1, std1w = np.std(meanwo), np.std(meanw)

            for k, v in wores.items():
                if k in junior:
                    juwo.append(v[0])
                    juw.append(wres[k][0])
            mean2, mean2w = np.mean(juwo), np.mean(juw)
            std2, std2w = np.std(juwo), np.std(juw)

            for k, v in wores.items():

                if k in midsenior:
                    midswo.append(v[0])
                    midsw.append(wres[k][0])
            mean3, mean3w = np.mean(midswo), np.mean(midsw)
            std3, std3w = np.std(midswo), np.std(midsw)

            bootstrap_means = {
                'juniors': {'Unassisted': mean2, 'Assisted': mean2w},
                'mid-seniors': {'Unassisted': mean3, 'Assisted': mean3w},
                'Average': {'Unassisted': mean1, 'Assisted': mean1w}
            }
            bootstrap_stds = {
                'Average': {'Unassisted': std1, 'Assisted': std1w},
                'juniors': {'Unassisted': std2, 'Assisted': std2w},
                'mid-seniors': {'Unassisted': std3, 'Assisted': std3w}
            }
        else:

            wores, wres = s3wo[residmap[cate]], s3w[residmap[cate]]
            meanwo, meanw, juwo, juw, midswo, midsw = [], [], [], [], [], []

            for k, v in wores.items():
                meanwo.append(v[0])
                meanw.append(wres[k][0])
            mean1, mean1w = np.mean(meanwo), np.mean(meanw)
            std1, std1w = np.std(meanwo), np.std(meanw)

            for k, v in wores.items():
                if k in junior:
                    juwo.append(v[0])
                    juw.append(wres[k][0])
            mean2, mean2w = np.mean(juwo), np.mean(juw)
            std2, std2w = np.std(juwo), np.std(juw)

            for k, v in wores.items():

                if k in midsenior:
                    midswo.append(v[0])
                    midsw.append(wres[k][0])
            mean3, mean3w = np.mean(midswo), np.mean(midsw)
            std3, std3w = np.std(midswo), np.std(midsw)

            bootstrap_means = {
                'juniors': {'Unassisted': mean2, 'Assisted': mean2w},
                'mid-seniors': {'Unassisted': mean3, 'Assisted': mean3w},
                'Average': {'Unassisted': mean1, 'Assisted': mean1w}
            }
            bootstrap_stds = {
                'juniors': {'Unassisted': std2, 'Assisted': std2w},
                'mid-seniors': {'Unassisted': std3, 'Assisted': std3w},
                'Average': {'Unassisted': std1, 'Assisted': std1w}
            }

        # 创建图形和子图
        aif1 = [0.875313892567, 0.8375856674131144, 0.8917472238979992]
        aibacc = [0.8505633580026652, 0.832893251442655, 0.8546693396835708]
        aisen = [0.8529770695731055, 0.7623300000629725, 0.8133334616354049]
        aispec = [0.8551615000224627, 0.902384239433305, 0.899384479296213]
        aif1 = convert_2d_to_percentage_and_round(aif1)
        aibacc = convert_2d_to_percentage_and_round(aibacc)
        aisen = convert_2d_to_percentage_and_round(aisen)
        aispec = convert_2d_to_percentage_and_round(aispec)
        fig, ax = plt.subplots(figsize=(6, 5))

        categories = ['Unassisted', 'Assisted']
        groups = list(bootstrap_means.keys())

        x = np.arange(len(groups))  # Label locations
        bar_width = 0.35  # Width of the bars

        # 绘制数据
        means, std_devs = np.array([[mean2, mean3, mean1], [mean2w, mean3w, mean1w]]), np.array([[std2, std3, std1],
                                                                                                 [std2w, std3w, std1w]])
        newdf = []
        for i in range(means.shape[1]):
            newdf.append([means[0, i], std_devs[0, i], means[1, i], std_devs[1, i]])
        newdf = pd.DataFrame(newdf)
        newdf.to_excel('fs22a.xlsx')
        import pdb
        pdb.set_trace()
        categories = categories[::-1]
        means = means[::-1]
        std_devs = std_devs[::-1]

        for i, category in enumerate(categories):
            # errors = np.array([lower_bounds, upper_bounds])
            # 设置颜色和图例标签
            color = '#BFE4EE' if category == 'Unassisted' else '#F9C3BF'
            bars = ax.barh(x + i * bar_width, convert_2d_to_percentage_and_round(means[i]), bar_width, align='center',
                           label=category,
                           color=color, xerr=convert_2d_to_percentage_and_round(std_devs[i]), capsize=5,
                           error_kw=dict(ecolor='black', lw=2, capsize=5, capthick=2))

            for j, bar in enumerate(bars):
                # std= std_devs.flatten()[kk]
                # print(std_devs[j])
                width = bar.get_width()
                height = bar.get_height()
                print(bar.get_y(), width)
                ax.text(width + 0.04, bar.get_y() + bar.get_height() / 2.0 + 0.1, f'{width:.1f}',
                        # Slightly right of the bar
                        ha='center', va='center', fontsize=14)
                ax.plot(width + 0.01, bar.get_y() + bar.get_height() / 2.0, 'ko')

        # 设置x轴标签和刻度
        # ax.set_xlabel('Groups')
        if cate == 'specs':
            ax.tick_params(axis='both', which='major', labelsize=14)
            ax.set_xlabel('Specificity (%)', fontsize=14)
            # ax.set_ylim(0.5, 1)
        elif cate == 'bacc':
            ax.tick_params(axis='both', which='major', labelsize=14)
            ax.set_xlabel('Balanced Accuracy (%)', fontsize=14)
            # ax.set_ylim(70, 100)
        elif cate == 'sens':
            ax.tick_params(axis='both', which='major', labelsize=14)
            ax.set_xlabel('Sensitivity (%)', fontsize=14)
            # ax.set_ylim(20, 100)
        elif cate == 'f1':
            ax.tick_params(axis='both', which='major', labelsize=14)
            # ax.set_xticks(fontsize=14)
            ax.set_xlabel('F1 score(%)', fontsize=14)
            # ax.set_ylim(20, 100)
        # ax.set_title('Specificity (%) with 95% Confidence Intervals by Group and Category')
        ax.set_yticks(x)

        ax.set_yticklabels(groups)

        # 添加水平线代表其他模型
        if tovis == 's1':
            if cate == 'f1':
                ax.axvline(x=aif1[0], color='red', linestyle='--', label='MAOSS')
            elif cate == 'bacc':
                ax.axvline(x=aibacc[0], color='red', linestyle='--', label='MAOSS')
            elif cate == 'specs':
                ax.axvline(x=aispec[0], color='red', linestyle='--', label='MAOSS')
            elif cate == 'sens':
                ax.axvline(x=aisen[0], color='red', linestyle='--', label='MAOSS')
        elif tovis == 's2':
            if cate == 'f1':
                ax.axvline(x=aif1[1], color='red', linestyle='--', label='MAOSS')
            elif cate == 'bacc':
                ax.axvline(x=aibacc[1], color='red', linestyle='--', label='MAOSS')
            elif cate == 'specs':
                ax.axvline(x=aispec[1], color='red', linestyle='--', label='MAOSS')
            elif cate == 'sens':
                ax.axvline(x=aisen[1], color='red', linestyle='--', label='MAOSS')
        else:
            if cate == 'f1':
                ax.axvline(x=aif1[2], color='red', linestyle='--', label='MAOSS')
            elif cate == 'bacc':
                ax.axvline(x=aibacc[2], color='red', linestyle='--', label='MAOSS')
            elif cate == 'specs':
                ax.axvline(x=aispec[2], color='red', linestyle='--', label='MAOSS')
            elif cate == 'sens':
                ax.axvline(x=aisen[2], color='red', linestyle='--', label='MAOSS')

        # Adjust layout
        plt.tight_layout()
        # Make space for the legend beneath the plot
        plt.errorbar(x=[20], y=[1], xerr=[2], fmt='o', color='black',
                     capsize=2, label='Mean±SD', markersize=4)
        plt.legend(loc='upper center', bbox_to_anchor=(0.4, -0.05),
                   fancybox=True, shadow=True, ncol=4)

        plt.show()

    else:
        r3, r10, r8, r9, r6, r2, r12, r1_1, r5, yin, chun1 = './steato_extra/r3_1.json', './steato_extra/r10_1.json', './steato_extra/r8_1.json', './steato_extra/r9_1.json', './steato_extra/r6_1.json', './steato_extra/r2_1.json', './steato_extra/r12_1.json', './steato_extra/r1_1.json', './steato_extra/r5_1.json', './steato_extra/yin_1.json', './steato_extra/chun_1.json'
        r32, r102, r82, r92, r62, r22, r122, r1_2, r52, yin2, chun2 = './steato_extra/r3_2.json', './steato_extra/r10_2.json', './steato_extra/r8_2.json', './steato_extra/r9_2.json', './steato_extra/r6_2.json', './steato_extra/r2_2.json', './steato_extra/r12_2.json', './steato_extra/r1_2.json', './steato_extra/r5_2.json', './steato_extra/yin_2.json', './steato_extra/chun_2.json'
        with open(r3, 'r') as f:
            wo3 = json.load(f)
        with open(r10, 'r') as f:
            wo10 = json.load(f)
        with open(r8, 'r') as f:
            wo8 = json.load(f)
        with open(r9, 'r') as f:
            wo9 = json.load(f)
        with open(r6, 'r') as f:
            wo6 = json.load(f)
        with open(r2, 'r') as f:
            wo2 = json.load(f)
        with open(r12, 'r') as f:
            wo12 = json.load(f)
        with open(r1_1, 'r') as f:
            wo1_1 = json.load(f)
        with open(r5, 'r') as f:
            wo5 = json.load(f)
        with open(yin, 'r') as f:
            woyin = json.load(f)
        with open(chun1, 'r') as f:
            wochun1 = json.load(f)
        with open(r32, 'r') as f:
            w3 = json.load(f)
        with open(r102, 'r') as f:
            w10 = json.load(f)
        with open(r82, 'r') as f:
            w8 = json.load(f)
        with open(r92, 'r') as f:
            w9 = json.load(f)
        with open(r62, 'r') as f:
            w6 = json.load(f)
        with open(r22, 'r') as f:
            w2 = json.load(f)
        with open(r122, 'r') as f:
            w12 = json.load(f)
        with open(r1_2, 'r') as f:
            w1_2 = json.load(f)
        with open(r52, 'r') as f:
            w5 = json.load(f)
        with open(yin2, 'r') as f:
            wyin = json.load(f)
        with open(chun2, 'r') as f:
            wchun2 = json.load(f)
        woan3, woan10, woan8, woan9, woan6, woan2, woan12, woan1_1, woan5, woanyin, wochun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        wan3, wan10, wan8, wan9, wan6, wan2, wan12, wan1_2, wanyin, wan5, wchun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}

        cont = 0
        for it in wo3['studyList']:
            pid = it['series'][0]['ossKey']
            woan3[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in wo10['studyList']:
            pid = it['series'][0]['ossKey']
            woan10[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in wo8['studyList']:
            pid = it['series'][0]['ossKey']
            woan8[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in wo9['studyList']:
            pid = it['series'][0]['ossKey']
            woan9[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in wo6['studyList']:
            pid = it['series'][0]['ossKey']
            woan6[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in wo2['studyList']:
            pid = it['series'][0]['ossKey']
            woan2[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in wo12['studyList']:
            pid = it['series'][0]['ossKey']
            woan12[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in wo1_1['studyList']:
            pid = it['series'][0]['ossKey']
            woan1_1[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in woyin['studyList']:
            pid = it['series'][0]['ossKey']
            woanyin[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in wo5['studyList']:
            pid = it['series'][0]['ossKey']
            woan5[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in wochun1['studyList']:
            pid = it['series'][0]['ossKey']
            wochun[pid] = it['series'][0]['annotation'][0]['subTaskData']['remarks']
        for it in w3['studyList']:
            pid = it['series'][0]['ossKey']
            wan3[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in w10['studyList']:
            pid = it['series'][0]['ossKey']
            wan10[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in w8['studyList']:
            pid = it['series'][0]['ossKey']
            wan8[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in w9['studyList']:
            pid = it['series'][0]['ossKey']
            wan9[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in w6['studyList']:
            pid = it['series'][0]['ossKey']
            wan6[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in w2['studyList']:
            pid = it['series'][0]['ossKey']
            wan2[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in w12['studyList']:
            pid = it['series'][0]['ossKey']
            wan12[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in w1_2['studyList']:
            pid = it['series'][0]['ossKey']
            wan1_2[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in w5['studyList']:
            pid = it['series'][0]['ossKey']
            wan5[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in wyin['studyList']:
            pid = it['series'][0]['ossKey']
            wanyin[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']
        for it in wchun2['studyList']:
            pid = it['series'][0]['ossKey']
            wchun[pid] = it['series'][0]['annotation'][1]['subTaskData']['remarks']

        wores3, wores10, wores8, wores9, wores6, wores2, wores12, wores1_1, wores5, woresyin, woreschun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        wres3, wres10, wres8, wres9, wres6, wres2, wres12, wres1_2, wres5, wresyin, wreschun = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        # for k, v in anno.items():
        #     pid = k.split('/')[-1]
        #     res[pid] = int(v[0])

        for k, v in woan3.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            wores3[pid] = pred
        for k, v in woan10.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            wores10[pid] = pred
        for k, v in woan8.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            wores8[pid] = pred
        for k, v in woan9.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            wores9[pid] = pred
        for k, v in woan6.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            wores6[pid] = pred
        for k, v in woan2.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            wores2[pid] = pred
        for k, v in woan12.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            wores12[pid] = pred
        for k, v in woan1_1.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            wores1_1[pid] = pred
        for k, v in woan5.items():
            pid = k.split('/')[-1]
            wores5[pid] = int(v[0])

        for k, v in woanyin.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            elif '，' in v:
                pred = int(v.split('，')[0])
            else:
                pred = int(v.split(',')[0])
            woresyin[pid] = pred
        for k, v in wochun.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            woreschun[pid] = pred

        for k, v in wan3.items():
            pid = k.split('/')[-1]
            if ',' in v:
                pred = int(v.split(',')[0])
            else:
                if '.' in v:
                    pred = int(v.split('.')[0])
                elif ';' in v:
                    pred = int(v.split(';')[0])
                elif '；' in v:
                    pred = int(v.split('；')[0])
                else:
                    pred = int(v.split('，')[0])
            wres3[pid] = pred
        for k, v in wan10.items():
            pid = k.split('/')[-1]
            if ',' in v:
                pred = int(v.split(',')[0])
            else:
                if '.' in v:
                    pred = int(v.split('.')[0])
                elif ';' in v:
                    pred = int(v.split(';')[0])
                elif '；' in v:
                    pred = int(v.split('；')[0])
                else:
                    pred = int(v.split('，')[0])
            wres10[pid] = pred
        for k, v in wan8.items():
            pid = k.split('/')[-1]
            if ',' in v:
                pred = int(v.split(',')[0])
            else:
                if '.' in v:
                    pred = int(v.split('.')[0])
                elif ';' in v:
                    pred = int(v.split(';')[0])
                elif '；' in v:
                    pred = int(v.split('；')[0])
                else:
                    pred = int(v.split('，')[0])
            wres8[pid] = pred
        for k, v in wan9.items():
            pid = k.split('/')[-1]
            if ',' in v:
                pred = int(v.split(',')[0])
            else:
                if '.' in v:
                    pred = int(v.split('.')[0])
                elif ';' in v:
                    pred = int(v.split(';')[0])
                elif '；' in v:
                    pred = int(v.split('；')[0])
                else:
                    pred = int(v.split('，')[0])
            wres9[pid] = pred
        for k, v in wan6.items():
            pid = k.split('/')[-1]
            if ',' in v:
                pred = int(v.split(',')[0])
            else:
                if '.' in v:
                    pred = int(v.split('.')[0])
                elif ';' in v:
                    pred = int(v.split(';')[0])
                elif '；' in v:
                    pred = int(v.split('；')[0])
                else:
                    pred = int(v.split('，')[0])
            wres6[pid] = pred
        for k, v in wan2.items():
            pid = k.split('/')[-1]
            if ',' in v:
                pred = int(v.split(',')[0])
            else:
                if '.' in v:
                    pred = int(v.split('.')[0])
                elif ';' in v:
                    pred = int(v.split(';')[0])
                elif '；' in v:
                    pred = int(v.split('；')[0])
                else:
                    pred = int(v.split('，')[0])
            wres2[pid] = pred
        for k, v in wan12.items():
            pid = k.split('/')[-1]
            if ',' in v:
                pred = int(v.split(',')[0])
            else:
                if '.' in v:
                    pred = int(v.split('.')[0])
                elif ';' in v:
                    pred = int(v.split(';')[0])
                elif '；' in v:
                    pred = int(v.split('；')[0])
                else:
                    pred = int(v.split('，')[0])
            wres12[pid] = pred
        for k, v in wan1_2.items():
            pid = k.split('/')[-1]
            if ',' in v:
                pred = int(v.split(',')[0])
            else:
                if '.' in v:
                    pred = int(v.split('.')[0])
                elif ';' in v:
                    pred = int(v.split(';')[0])
                elif '；' in v:
                    pred = int(v.split('；')[0])
                else:
                    pred = int(v.split('，')[0])
            wres1_2[pid] = pred
        for k, v in wan5.items():
            pid = k.split('/')[-1]
            wres5[pid] = int(v[0])

        for k, v in wanyin.items():
            pid = k.split('/')[-1]
            if ',' in v:
                pred = int(v.split(',')[0])
            else:
                if '.' in v:
                    pred = int(v.split('.')[0])
                elif ';' in v:
                    pred = int(v.split(';')[0])
                elif '；' in v:
                    pred = int(v.split('；')[0])
                else:
                    pred = int(v.split('，')[0])
            wresyin[pid] = pred
        for k, v in wchun.items():
            pid = k.split('/')[-1]
            if isinstance(v, int):
                pred = v
            else:
                pred = int(v.split(',')[0])
            wreschun[pid] = pred

        pred = './steato_extra/internal_test/probs.npy'
        label = './steato_extra/internal_test/labels.npy'
        fnames = './steato_extra/internal_test/names.npy'

        pred = np.load(pred, allow_pickle=True)
        label = np.load(label, allow_pickle=True)
        fnames = np.load(fnames, allow_pickle=True)
        prednew, labelnew, fnamesnew = [], [], []
        listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']

        wopreds3, wopreds10, wopreds8, wopreds9, wopreds6, wopreds2, wopreds12, wopreds1_1, wopreds5, wopredsyin, wopredschun = [], [], [], [], [], [], [], [], [], [], []
        wpreds3, wpreds10, wpreds8, wpreds9, wpreds6, wpreds2, wpreds12, wpreds1_2, wpreds5, wpredsyin, wpredschun = [], [], [], [], [], [], [], [], [], [], []
        for kk, vv, bb in zip(pred, label, fnames):
            if bb not in listban:
                prednew.append(kk.tolist())
                labelnew.append(vv)
                fnamesnew.append(bb)
                wopreds3.append(wores3[bb])
                wpreds3.append(wres3[bb])
                wopreds10.append(wores10[bb])
                wpreds10.append(wres10[bb])
                wopreds8.append(wores8[bb])
                wpreds8.append(wres8[bb])
                wopreds9.append(wores9[bb])
                wpreds9.append(wres9[bb])
                wopreds6.append(wores6[bb])
                wpreds6.append(wres6[bb])
                wopreds2.append(wores2[bb])
                wpreds2.append(wres2[bb])
                wopreds12.append(wores12[bb])
                wpreds12.append(wres12[bb])
                wopreds1_1.append(wores1_1[bb])
                wpreds1_2.append(wres1_2[bb])
                wopreds5.append(wores5[bb])
                wpreds5.append(wres5[bb])
                wopredsyin.append(woresyin[bb])
                wpredsyin.append(wresyin[bb])
                wopredschun.append(woreschun[bb])
                wpredschun.append(wreschun[bb])
        wolist = [wopreds10, wpreds3, wopreds8, wopreds9, wopreds6, wopreds2, wopreds12, wopreds1_1, wopredsyin,
                  wopreds5, wopredschun]
        wlist = [wpreds10, wopreds3, wpreds8, wpreds9, wpreds6, wpreds2, wpreds12, wpreds1_2, wpredsyin, wpreds5,
                 wpredschun]
        idlist = ['r10', 'r3', 'r8', 'r9', 'r6', 'r2', 'r12', 'r1', 'ryin', 'r5', 'rchun']
        aucs1, accs1, bacc1, f1, specs1, sens1, ppvs1, npvs1 = {}, {}, {}, {}, {}, {}, {}, {}
        aucs1w, accs1w, bacc1w, f1w, specs1w, sens1w, ppvs1w, npvs1w = {}, {}, {}, {}, {}, {}, {}, {}
        aucs2, accs2, bacc2, f2, specs2, sens2, ppvs2, npvs2 = {}, {}, {}, {}, {}, {}, {}, {}
        aucs2w, accs2w, bacc2w, f2w, specs2w, sens2w, ppvs2w, npvs2w = {}, {}, {}, {}, {}, {}, {}, {}
        aucs3, accs3, bacc3, f3, specs3, sens3, ppvs3, npvs3 = {}, {}, {}, {}, {}, {}, {}, {}
        aucs3w, accs3w, bacc3w, f3w, specs3w, sens3w, ppvs3w, npvs3w = {}, {}, {}, {}, {}, {}, {}, {}
        labelnew = np.array(labelnew)

        for k, v, z in zip(idlist, wolist, wlist):
            bores, wores = compute_metrics_steatosis(labelnew, np.array(v), 1)


            accs1[k] = wores['accuracy']
            bacc1[k] = wores['balanced_accuracy']
            f1[k] = wores['f1']
            specs1[k] = wores['specificity']
            sens1[k] = wores['sensitivity']
            ppvs1[k] = wores['ppv']
            npvs1[k] = wores['npv']
            bres, wres = compute_metrics_steatosis(labelnew, np.array(z), 1)


            accs1w[k] = wres['accuracy']
            bacc1w[k] = wres['balanced_accuracy']
            f1w[k] = wres['f1']
            specs1w[k] = wres['specificity']
            sens1w[k] = wres['sensitivity']
            ppvs1w[k] = wres['ppv']
            npvs1w[k] = wres['npv']

            bores1, wores1 = compute_metrics_steatosis(labelnew, np.array(v), 2)


            accs2[k] = wores1['accuracy']
            bacc2[k] = wores['balanced_accuracy']
            f2[k] = wores['f1']
            specs2[k] = wores1['specificity']
            sens2[k] = wores1['sensitivity']
            ppvs2[k] = wores1['ppv']
            npvs2[k] = wores1['npv']
            bres1, wres1 = compute_metrics_steatosis(labelnew, np.array(z), 2)


            accs2w[k] = wres1['accuracy']
            bacc2w[k] = wres1['balanced_accuracy']
            f2w[k] = wres1['f1']
            specs2w[k] = wres1['specificity']
            sens2w[k] = wres1['sensitivity']
            ppvs2w[k] = wres1['ppv']
            npvs2w[k] = wres1['npv']
            bores2, wores2 = compute_metrics_steatosis(labelnew, np.array(v), 3)


            accs3[k] = wores2['accuracy']
            bacc3[k] = wores2['balanced_accuracy']
            f3[k] = wores2['f1']
            specs3[k] = wores2['specificity']
            sens3[k] = wores2['sensitivity']
            ppvs3[k] = wores2['ppv']
            npvs3[k] = wores2['npv']
            bres2, wres2 = compute_metrics_steatosis(labelnew, np.array(z), 3)

            accs3w[k] = wres2['accuracy']
            bacc3w[k] = wres2['balanced_accuracy']
            f3w[k] = wres2['f1']
            specs3w[k] = wres2['specificity']
            sens3w[k] = wres2['sensitivity']
            ppvs3w[k] = wres2['ppv']
            npvs3w[k] = wres2['npv']
        s1wo, s1w, s2wo, s2w, s3wo, s3w = [aucs1, accs1, bacc1, f1, specs1, sens1, ppvs1, npvs1], [aucs1w, accs1w,
                                                                                                   bacc1w, f1w, specs1w,
                                                                                                   sens1w,
                                                                                                   ppvs1w, npvs1w], [
                                              aucs2, accs2, bacc2, f2,
                                              specs2, sens2,
                                              ppvs2, npvs2], [
                                              aucs2w, accs2w, bacc2w, f2w, specs2w, sens2w, ppvs2w, npvs2w], [aucs3,
                                                                                                              accs3,
                                                                                                              bacc3, f3,
                                                                                                              specs3,
                                                                                                              sens3,
                                                                                                              ppvs3,
                                                                                                              npvs3], [
                                              aucs3w, accs3w, bacc3w, f3w, specs3w, sens3w, ppvs3w, npvs3w]
        colect_all = [s1wo, s1w, s2wo, s2w, s3wo, s3w]
        zipf = ['s1wo', 's1w', 's2wo', 's2w', 's3wo', 's3w']
        for i, j in zip(colect_all, zipf):
            np.save('./steato_extra/reader_res/' + j + '.npy', i)


import pickle
from collections import defaultdict


def plot_roc_internal():

    input_dir = './steato_extra/rocs/'
    with open(input_dir + 'internal_gt_preds.pkl', 'rb') as file:
        intercol = pickle.load(file)

    mod = ['TE-CAP', 'Unimodal clinical', 'Unimodal Image', 'MAOSS']
    cols = ['green', 'skyblue', 'red', 'cyan']

    TPRs, FPRs = [], []
    TPRs1, FPRs1 = [], []
    TPRs2, FPRs2 = [], []

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    s1gts, s1preds, s2gts, s2preds, s3gts, s3preds = {}, {}, {}, {}, {}, {}
    for j in range(3):
        ax = axes[j]
        if j == 0:

            for co, m in zip(cols, mod):
                # for k ,v in interncol.items():
                gts, preds = intercol['s1gt'][m], intercol['s1pred'][m]
                # s1gts[m], s1preds[m]= gts, preds
                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                # auc1 = metrics.roc_auc_score(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                TPRs.append(tpr)
                FPRs.append(fpr)

                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                # plt.plot(fpr, tpr, label=jj)
                ax.plot(fpr, tpr, color=co,
                        label=m + ", AUC=" + str(auc) + '(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                # plt.title('External Dataset (case-level test)')
                ax.legend(loc=4)

        elif j == 1:

            for co, m in zip(cols, mod):
                # for k ,v in interncol.items():
                gts, preds = intercol['s2gt'][m], intercol['s2pred'][m]
                # s2gts[m], s2preds[m] = gts, preds
                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # auc = metrics.roc_auc_score(gts, preds)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                # plt.plot(fpr, tpr, label=jj)
                ax.plot(fpr, tpr, color=co,
                        label=m + ", AUC=" + str(auc) + '(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
                TPRs1.append(tpr)
                FPRs1.append(fpr)

                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                # plt.title('External Dataset (case-level test)')
                ax.legend(loc=4)
        else:

            for co, m in zip(cols, mod):
                # for k ,v in interncol.items():
                gts, preds = intercol['s3gt'][m], intercol['s3pred'][m]
                # s3gts[m], s3preds[m] = gts, preds

                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # auc = metrics.roc_auc_score(gts, preds)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                TPRs2.append(tpr)
                FPRs2.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                ax.plot(fpr, tpr, color=co,
                        label=m + ", AUC=" + str(auc) + '(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                # plt.title('External Dataset (case-level test)')
                ax.legend(loc=4)
    # newdf=[]
    # for i in range(4):
    #     newdf.append(FPRs[i])
    #     newdf.append(TPRs[i])
    #     newdf.append(FPRs1[i])
    #     newdf.append(TPRs1[i])
    #     newdf.append(FPRs2[i])
    #     newdf.append(TPRs2[i])
    # newdf= pd.DataFrame(newdf).transpose()
    # newdf.to_excel('f2.xlsx')
    # import pdb
    # pdb.set_trace()

    # 调整子图间距
    plt.tight_layout()
    plt.legend(loc=4)


def plot_roc_internal_fibrosis():
    COLOR = ['#06b0ba', '#74bdd4', '#fed06f', '#e76355']

    input_dir = './steato_extra/rocs/'
    # with open(input_dir+'internal_gt_preds.pkl', 'rb') as file:
    #     intercol = pickle.load(file)

    with open(input_dir + 'internal_gt_preds_fibro.pkl', 'rb') as file:
        intercol = pickle.load(file)

    # cols = ['green', 'skyblue', 'pink', 'purple']
    cols = COLOR
    mod = ['TE-LSM', 'clinical_fibro', 'image_fibro', 'mama_boostdistill_first_fibro']
    # mod = ['TE-LSM', 'Unimodal clinical', 'Unimodal Image', 'MAOSS']
    mapping = {'TE-LSM': 'TE-LSM', 'clinical_fibro': 'Unimodal clinical', 'image_fibro': 'Unimodal Image',
               'mama_boostdistill_first_fibro': 'MAOSS'}
    TPRs, FPRs = [], []
    TPRs1, FPRs1 = [], []
    TPRs2, FPRs2 = [], []

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    s1gts, s1preds, s2gts, s2preds, s3gts, s3preds = {}, {}, {}, {}, {}, {}
    for j in range(3):
        ax = axes[j]
        if j == 0:

            for co, m in zip(cols, mod):
                # for k ,v in interncol.items():
                gts, preds = intercol['s1gt'][m], intercol['s1pred'][m]
                s1gts[mapping[m]], s1preds[mapping[m]] = gts, preds
                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                # auc1 = metrics.roc_auc_score(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                TPRs.append(tpr)
                FPRs.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                ax.plot(fpr, tpr, color=co,
                        label=mapping[m] + ", AUC=" + str(auc) + '\n(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate', fontsize=14)
                ax.set_ylabel('True Positive Rate', fontsize=14)
                # plt.title('External Dataset (case-level test)')

                ax.tick_params(axis='both', which='major', labelsize=12)
                ax.legend(loc=4, fontsize=11)

        elif j == 1:

            for co, m in zip(cols, mod):
                # for k ,v in interncol.items():
                gts, preds = intercol['s2gt'][m], intercol['s2pred'][m]
                s2gts[mapping[m]], s2preds[mapping[m]] = gts, preds
                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # auc = metrics.roc_auc_score(gts, preds)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                TPRs1.append(tpr)
                FPRs1.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                ax.plot(fpr, tpr, color=co,
                        label=mapping[m] + ", AUC=" + str(auc) + '\n(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate', fontsize=14)
                ax.set_ylabel('True Positive Rate', fontsize=14)
                # plt.title('External Dataset (case-level test)')

                ax.tick_params(axis='both', which='major', labelsize=12)
                ax.legend(loc=4, fontsize=11)
        else:

            for co, m in zip(cols, mod):
                # for k ,v in interncol.items():
                gts, preds = intercol['s3gt'][m], intercol['s3pred'][m]
                s3gts[mapping[m]], s3preds[mapping[m]] = gts, preds

                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # auc = metrics.roc_auc_score(gts, preds)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                TPRs2.append(tpr)
                FPRs2.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                ax.plot(fpr, tpr, color=co,
                        label=mapping[m] + ", AUC=" + str(auc) + '\n(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate', fontsize=14)
                ax.set_ylabel('True Positive Rate', fontsize=14)
                ax.tick_params(axis='both', which='major', labelsize=12)
                # plt.title('External Dataset (case-level test)')
                ax.legend(loc=4, fontsize=11)

    # 调整子图间距
    plt.tight_layout()
    plt.legend(loc=4)
    newdf = []
    for i in range(4):
        newdf.append(FPRs[i])
        newdf.append(TPRs[i])
        newdf.append(FPRs1[i])
        newdf.append(TPRs1[i])
        newdf.append(FPRs2[i])
        newdf.append(TPRs2[i])
    newdf = pd.DataFrame(newdf).transpose()
    newdf.to_excel('f2.xlsx')
    import pdb
    pdb.set_trace()

    plt.show()
    # plt.savefig('./draw/fig3_roc_internal.pdf', transparent=True)

    ##########
    ##stast test
    ####

    # newdf = []
    # model_name = ['TE-LSM', 'Unimodal clinical', 'Unimodal Image', 'MAOSS']
    # dfnames = ['cas1gts', 'cas1preds', 'cas2gts', 'cas2preds', 'cas3gts', 'cas3preds', 'cli1gts', 'cli1preds',
    #            'cli2gts', 'cli2preds', 'cli3gts', 'cli3preds',
    #            'img1gts', 'img1preds', 'img2gts', 'img2preds', 'img3gts', 'img3preds', 'mao1gts', 'mao1preds',
    #            'mao2gts', 'mao2preds', 'mao3gts', 'mao3preds']
    # for na in model_name:
    #     newdf.append(s1gts[na])
    #     newdf.append(s1preds[na])
    #     newdf.append(s2gts[na])
    #     newdf.append(s2preds[na])
    #     newdf.append(s3gts[na])
    #     newdf.append(s3preds[na])
    # np_matrix = np.array(newdf)
    # transposed_matrix = np_matrix.T
    # newdf = pd.DataFrame(transposed_matrix, columns=dfnames)
    # # Save DataFrame to a CSV file
    # newdf.to_csv('models_for_delong_fibrosis_internal.csv', index=False)


def plot_roc_external_fibrosis():
    COLOR = ['#06b0ba', '#74bdd4', '#fed06f', '#e76355']

    input_dir = './steato_extra/rocs/'
    # with open(input_dir+'internal_gt_preds.pkl', 'rb') as file:
    #     intercol = pickle.load(file)

    with open(input_dir + 'external_gt_preds_fibro1.pkl', 'rb') as file:
        intercol = pickle.load(file)

    # cols = ['green', 'skyblue', 'pink', 'purple']
    cols = COLOR
    mod = ['TE-LSM', 'clinical_fibro', 'image_fibro', 'mama_boostdistill_first_fibro']
    # mod = ['TE-LSM', 'Unimodal clinical', 'Unimodal Image', 'MAOSS']
    mapping = {'TE-LSM': 'TE-LSM', 'clinical_fibro': 'Unimodal clinical', 'image_fibro': 'Unimodal Image',
               'mama_boostdistill_first_fibro': 'MAOSS'}
    TPRs, FPRs = [], []
    TPRs1, FPRs1 = [], []
    TPRs2, FPRs2 = [], []

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    s1gts, s1preds, s2gts, s2preds, s3gts, s3preds = {}, {}, {}, {}, {}, {}
    for j in range(3):
        ax = axes[j]
        if j == 0:

            for co, m in zip(cols, mod):
                # for k ,v in interncol.items():
                gts, preds = intercol['s1gt'][m], intercol['s1pred'][m]
                s1gts[mapping[m]], s1preds[mapping[m]] = gts, preds
                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                # auc1 = metrics.roc_auc_score(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                TPRs.append(tpr)
                FPRs.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                ax.plot(fpr, tpr, color=co,
                        label=mapping[m] + ", AUC=" + str(auc) + '\n(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate', fontsize=14)
                ax.set_ylabel('True Positive Rate', fontsize=14)
                # plt.title('External Dataset (case-level test)')

                ax.tick_params(axis='both', which='major', labelsize=12)
                ax.legend(loc=4, fontsize=11)

        elif j == 1:

            for co, m in zip(cols, mod):
                # for k ,v in interncol.items():
                gts, preds = intercol['s2gt'][m], intercol['s2pred'][m]
                s2gts[mapping[m]], s2preds[mapping[m]] = gts, preds
                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # auc = metrics.roc_auc_score(gts, preds)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                TPRs1.append(tpr)
                FPRs1.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                ax.plot(fpr, tpr, color=co,
                        label=mapping[m] + ", AUC=" + str(auc) + '\n(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate', fontsize=14)
                ax.set_ylabel('True Positive Rate', fontsize=14)
                # plt.title('External Dataset (case-level test)')

                ax.tick_params(axis='both', which='major', labelsize=12)
                ax.legend(loc=4, fontsize=11)
        else:

            for co, m in zip(cols, mod):
                # for k ,v in interncol.items():
                gts, preds = intercol['s3gt'][m], intercol['s3pred'][m]
                s3gts[mapping[m]], s3preds[mapping[m]] = gts, preds

                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # auc = metrics.roc_auc_score(gts, preds)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                TPRs2.append(tpr)
                FPRs2.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                ax.plot(fpr, tpr, color=co,
                        label=mapping[m] + ", AUC=" + str(auc) + '\n(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate', fontsize=14)
                ax.set_ylabel('True Positive Rate', fontsize=14)
                ax.tick_params(axis='both', which='major', labelsize=12)
                # plt.title('External Dataset (case-level test)')
                ax.legend(loc=4, fontsize=11)

    # 调整子图间距
    plt.tight_layout()
    plt.legend(loc=4)
    newdf = []
    for i in range(4):
        newdf.append(FPRs[i])
        newdf.append(TPRs[i])
        newdf.append(FPRs1[i])
        newdf.append(TPRs1[i])
        newdf.append(FPRs2[i])
        newdf.append(TPRs2[i])
    newdf = pd.DataFrame(newdf).transpose()
    newdf.to_excel('f2.xlsx')
    import pdb
    pdb.set_trace()

    plt.show()
    # plt.savefig('./draw/fig3_roc_external.pdf', transparent=True)

    ##########
    ##stast test
    ####

    # newdf=[]
    # model_name = ['TE-LSM', 'Unimodal clinical', 'Unimodal Image', 'MAOSS']
    # dfnames = ['cas1gts', 'cas1preds', 'cas2gts', 'cas2preds','cas3gts','cas3preds','cli1gts', 'cli1preds', 'cli2gts', 'cli2preds','cli3gts','cli3preds',
    #            'img1gts', 'img1preds', 'img2gts', 'img2preds','img3gts','img3preds', 'mao1gts', 'mao1preds', 'mao2gts', 'mao2preds','mao3gts','mao3preds']
    # for na in model_name:
    #     newdf.append(s1gts[na])
    #     newdf.append(s1preds[na])
    #     newdf.append(s2gts[na])
    #     newdf.append(s2preds[na])
    #     newdf.append(s3gts[na])
    #     newdf.append(s3preds[na])
    # np_matrix = np.array(newdf)
    # transposed_matrix = np_matrix.T
    # newdf= pd.DataFrame(transposed_matrix, columns=dfnames)
    # # Save DataFrame to a CSV file
    # newdf.to_csv('models_for_delong_fibrosis_external.csv', index=False)


def compare_with_ctsoc_external():
    label_gulou = np.load('./steato_extra/rocs/mama_boostdistill_first/gulou/labels.npy', allow_pickle=True)
    fnames = np.load('./steato_extra/rocs/mama_boostdistill_first/gulou/names.npy', allow_pickle=True)
    clinicalsheet = pd.read_excel('bioclinical_feat_update.xlsx', sheet_name='imputed')
    hus, lsrs, diffs, lab1 = [], [], [], []
    for fna, la in zip(fnames, label_gulou):
        row = clinicalsheet.loc[clinicalsheet['pid'] == fna]
        if not row.values.tolist():
            print(fna)
        else:
            print(fna, row['liver_mean_hu'])
            hu = row['liver_mean_hu'].values[0]
            # hu = (row['ROI1_hu'].values[0] + row['ROI2_hu'].values[0] + row['ROI3_hu'].values[0]) / 3
            diff = row['liver_spleen_diff'].values[0]
            spleen_hu = hu - diff
            lsr = hu / spleen_hu
            hus.append(hu)
            lsrs.append(lsr)
            diffs.append(diff)
            lab1.append(la)
    label_zheyi = np.load('./steato_extra/rocs/mama_boostdistill_first/zheyi/labels.npy', allow_pickle=True)
    fnames = np.load('./steato_extra/rocs/mama_boostdistill_first/zheyi/names.npy', allow_pickle=True)
    for fna, la in zip(fnames, label_zheyi):
        row = clinicalsheet.loc[clinicalsheet['pid'] == fna]
        if not row.values.tolist():
            print(fna)
        else:
            print(fna, row['liver_mean_hu'])
            hu = row['liver_mean_hu'].values[0]
            diff = row['liver_spleen_diff'].values[0]
            spleen_hu = hu - diff
            lsr = hu / spleen_hu
            hus.append(hu)
            lsrs.append(lsr)
            diffs.append(diff)
            lab1.append(la)

    #########################
    ###########hu aucs######
    ###################

    s1lab = np.array(lab1) >= 1
    s1lab = s1lab.astype(int)
    pres = np.array(hus)
    # pres= np.array(hus)<=40
    # pres= pres.astype(int)
    s2lab = np.array(lab1) >= 2
    s2lab = s2lab.astype(int)
    s3lab = np.array(lab1) >= 3
    s3lab = s3lab.astype(int)
    input_dir = './steato_extra/rocs/'
    with open(input_dir + 'external_gt_preds.pkl', 'rb') as file:
        intercol = pickle.load(file)
    s1preds = intercol['s1pred']['Unimodal Image']
    s2preds = intercol['s2pred']['Unimodal Image']
    s3preds = intercol['s3pred']['Unimodal Image']
    labs, unipreds = [s1lab, s2lab, s3lab], [s1preds, s2preds, s3preds]
    for it, ip in zip(labs, unipreds):
        lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
            it, pres, metrics.roc_auc_score, iterations=1000, ci=95
        )
        auc = np.mean(bootstrap_)
        print(auc, lower_ci, upper_ci)
        z_score, p_value = Delong_test(it, pres, ip)
        print(p_value)

    #########################
    ###########lsr aucs######
    ###################

    # s1lab = np.array(lab1) >= 1
    # s1lab = s1lab.astype(int)
    # pres = np.array(lsrs) <= 0.8
    # pres = pres.astype(int)
    # s2lab = np.array(lab1) >= 2
    # s2lab = s2lab.astype(int)
    # s3lab = np.array(lab1) >= 3
    # s3lab = s3lab.astype(int)
    # input_dir = './steato_extra/rocs/'
    # with open(input_dir + 'external_gt_preds.pkl', 'rb') as file:
    #     intercol = pickle.load(file)
    # s1preds = intercol['s1pred']['Unimodal Image']
    # s2preds = intercol['s2pred']['Unimodal Image']
    # s3preds = intercol['s3pred']['Unimodal Image']
    # labs, unipreds = [s1lab, s2lab, s3lab], [s1preds, s2preds, s3preds]
    # for it, ip in zip(labs, unipreds):
    #     lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #         it, pres, metrics.roc_auc_score, iterations=1000, ci=95
    #     )
    #     auc = np.mean(bootstrap_)
    #     print(auc, lower_ci, upper_ci)
    #     z_score, p_value = Delong_test(it, pres, ip)
    #     print(p_value)

    #########################
    ###########lsd aucs######
    ###################
    # s1lab = np.array(lab1) >= 1
    # s1lab = s1lab.astype(int)
    # pres = np.array(diffs) <= -10
    # pres = pres.astype(int)
    # s2lab = np.array(lab1) >= 2
    # s2lab = s2lab.astype(int)
    # s3lab = np.array(lab1) >= 3
    # s3lab = s3lab.astype(int)
    # input_dir = './steato_extra/rocs/'
    # with open(input_dir + 'external_gt_preds.pkl', 'rb') as file:
    #     intercol = pickle.load(file)
    # s1preds = intercol['s1pred']['Unimodal Image']
    # s2preds = intercol['s2pred']['Unimodal Image']
    # s3preds = intercol['s3pred']['Unimodal Image']
    # labs, unipreds = [s1lab, s2lab, s3lab], [s1preds, s2preds, s3preds]
    # for it, ip in zip(labs, unipreds):
    #     lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #         it, pres, metrics.roc_auc_score, iterations=1000, ci=95
    #     )
    #     auc = np.mean(bootstrap_)
    #     print(auc, lower_ci, upper_ci)
    #     z_score, p_value = Delong_test(it, pres, ip)
    #     print(p_value)

    ###
    ##detailed metrics

    # resamp, bootstrp, tn, fp, fn, tp, a = compute_ai_steatosis(np.array(lab1), np.array(diffs), 1, -10)  # diff
    # print(
    # 'diff', 'sen', tp, "/", tp + fn, 'spec', tn, "/", tn + fp, 'acc', tp + tn, "/", tn + fp + fn + tp, 'ppv', tp, "/",
    # tp + fp, 'npv', tn, "/", tn + fn,)
    # resamp1, bootstrp, tn, fp, fn, tp, a = compute_ai_steatosis(np.array(lab1), np.array(lsrs), 3, 0.8)  # lsr
    # print(
    # 'lsr', 'sen', tp, "/", tp + fn, 'spec', tn, "/", tn + fp, 'acc', tp + tn, "/", tn + fp + fn + tp, 'ppv', tp, "/",
    # tp + fp, 'npv', tn, "/", tn + fn,)
    # resamp2, bootstrp, tn, fp, fn, tp, a = compute_ai_steatosis(np.array(lab1), np.array(hus), 3, 40)  # livhu
    # print(
    # 'livhu', 'sen', tp, "/", tp + fn, 'spec', tn, "/", tn + fp, 'acc', tp + tn, "/", tn + fp + fn + tp, 'ppv', tp, "/",
    # tp + fp, 'npv', tn, "/", tn + fn,)
    import pdb
    pdb.set_trace()


def compare_with_ctsoc_internal():
    label_gulou = np.load('./steato_extra/rocs/mama_boostdistill_first/ext3/labels.npy', allow_pickle=True)
    fnames = np.load('./steato_extra/rocs/mama_boostdistill_first/ext3/names.npy', allow_pickle=True)
    clinicalsheet = pd.read_excel('bioclinical_feat_update.xlsx', sheet_name='imputed')
    hus, lsrs, diffs, lab1 = [], [], [], []
    for fna, la in zip(fnames, label_gulou):
        row = clinicalsheet.loc[clinicalsheet['pid'] == fna]
        if not row.values.tolist():
            print(fna)
        else:
            # print(fna, row['liver_mean_hu'])
            hu = row['liver_mean_hu'].values[0]
            # hu =(row['ROI1_hu'].values[0]+row['ROI2_hu'].values[0]+row['ROI3_hu'].values[0])/3
            diff = row['liver_spleen_diff'].values[0]
            spleen_hu = hu - diff
            lsr = hu / spleen_hu
            hus.append(hu)
            lsrs.append(lsr)
            diffs.append(diff)
            lab1.append(la)

    #########################
    ###########hu aucs######
    ###################

    s1lab = np.array(lab1) >= 1
    s1lab = s1lab.astype(int)
    pres = np.array(hus) <= 40
    pres = pres.astype(int)
    s2lab = np.array(lab1) >= 2
    s2lab = s2lab.astype(int)
    s3lab = np.array(lab1) >= 3
    s3lab = s3lab.astype(int)
    input_dir = './steato_extra/rocs/'
    with open(input_dir + 'internal_gt_preds.pkl', 'rb') as file:
        intercol = pickle.load(file)
    s1preds = intercol['s1pred']['Unimodal Image']
    s2preds = intercol['s2pred']['Unimodal Image']
    s3preds = intercol['s3pred']['Unimodal Image']
    labs, unipreds = [s1lab, s2lab, s3lab], [s1preds, s2preds, s3preds]
    for it, ip in zip(labs, unipreds):
        lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
            it, pres, metrics.roc_auc_score, iterations=1000, ci=95
        )
        auc = np.mean(bootstrap_)
        print(auc, lower_ci, upper_ci)
        z_score, p_value = Delong_test(it, pres, ip)
        print(p_value)

    #########################
    ###########lsr aucs######
    ###################

    # s1lab = np.array(lab1) >= 1
    # s1lab = s1lab.astype(int)
    # pres = np.array(lsrs) <= 0.8
    # pres = pres.astype(int)
    # s2lab = np.array(lab1) >= 2
    # s2lab = s2lab.astype(int)
    # s3lab = np.array(lab1) >= 3
    # s3lab = s3lab.astype(int)
    # input_dir = './steato_extra/rocs/'
    # with open(input_dir + 'internal_gt_preds.pkl', 'rb') as file:
    #     intercol = pickle.load(file)
    # s1preds = intercol['s1pred']['Unimodal Image']
    # s2preds = intercol['s2pred']['Unimodal Image']
    # s3preds = intercol['s3pred']['Unimodal Image']
    # labs, unipreds = [s1lab, s2lab, s3lab], [s1preds, s2preds, s3preds]
    # for it, ip in zip(labs, unipreds):
    #     lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #         it, pres, metrics.roc_auc_score, iterations=1000, ci=95
    #     )
    #     auc = np.mean(bootstrap_)
    #     print(auc, lower_ci, upper_ci)
    #     z_score, p_value = Delong_test(it, pres, ip)
    #     print(p_value)

    #########################
    ###########lsd aucs######
    ###################

    # s1lab = np.array(lab1) >= 1
    # s1lab = s1lab.astype(int)
    # pres = np.array(diffs) <= -10
    # pres = pres.astype(int)
    # s2lab = np.array(lab1) >= 2
    # s2lab = s2lab.astype(int)
    # s3lab = np.array(lab1) >= 3
    # s3lab = s3lab.astype(int)
    # input_dir = './steato_extra/rocs/'
    # with open(input_dir + 'internal_gt_preds.pkl', 'rb') as file:
    #     intercol = pickle.load(file)
    # s1preds = intercol['s1pred']['Unimodal Image']
    # s2preds = intercol['s2pred']['Unimodal Image']
    # s3preds = intercol['s3pred']['Unimodal Image']
    # labs, unipreds = [s1lab, s2lab, s3lab], [s1preds, s2preds, s3preds]
    # for it, ip in zip(labs, unipreds):
    #     lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #         it, pres, metrics.roc_auc_score, iterations=1000, ci=95
    #     )
    #     auc = np.mean(bootstrap_)
    #     print(auc, lower_ci, upper_ci)
    #     z_score, p_value = Delong_test(it, pres, ip)
    #     print(p_value)

    resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(np.array(lab1), np.array(diffs), 1, -10)  # diff
    print(
    'diff', 'sen', tp, "/", tp + fn, 'spec', tn, "/", tn + fp, 'acc', tp + tn, "/", tn + fp + fn + tp, 'ppv', tp, "/",
    tp + fp, 'npv', tn, "/", tn + fn,)
    # resamp1, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(np.array(lab1), np.array(lsrs), 2, 0.8)  # lsr
    # print('lsr', 'sen', tp, "/", tp + fn, 'spec', tn, "/", tn + fp, 'acc', tp + tn, "/", tn + fp + fn + tp, 'ppv', tp, "/",tp + fp, 'npv', tn, "/", tn + fn,)
    # resamp2, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(np.array(lab1), np.array(hus), 2, 40)  # livhu
    # print('livhu','sen', tp, "/", tp + fn, 'spec', tn, "/", tn + fp, 'acc', tp + tn, "/", tn + fp + fn + tp, 'ppv', tp, "/",tp + fp, 'npv', tn, "/", tn + fn,)




def plot_roc_external():
    # label = np.load('./steato_extra/rocs/ori/labels.npy', allow_pickle=True)
    # fnames = np.load('./steato_extra/rocs/ori/names.npy', allow_pickle=True)

    # s1gts, s1preds, s2gts, s2preds, s3gts, s3preds = {}, {}, {}, {}, {}, {}
    # input_dir = './steato_extra/rocs/'
    # with open(input_dir+'external_gt_preds_fibro.pkl', 'rb') as file:
    #     extcol = pickle.load(file)
    # # cols = ['green', 'skyblue', 'pink', 'purple']
    # # mod = ['TE-CAP', 'Unimodal clinical', 'Unimodal Image', 'MAOSS']
    # cols = ['green', 'skyblue', 'red', 'cyan']
    # #mod = ['TE-CAP', 'Unimodal clinical']
    # mod= ['mama_boostdistill_first_fibro', 'image_fibro', 'clinical_fibro', 'TE-LSM']

    input_dir = './steato_extra/rocs/'
    with open(input_dir + 'external_gt_preds.pkl', 'rb') as file:
        extcol = pickle.load(file)

    # cols = ['#2c3385', '#63bce5', '#4bac3f','#ff9c59']
    cols = ['green', 'skyblue', 'pink', 'purple']
    mod = ['TE-CAP', 'Unimodal clinical', 'Unimodal Image', 'MAOSS']

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    s1gts, s1preds, s2gts, s2preds, s3gts, s3preds = {}, {}, {}, {}, {}, {}
    TPRs, FPRs = [], []
    TPRs1, FPRs1 = [], []
    TPRs2, FPRs2 = [], []

    for j in range(3):
        ax = axes[j]
        if j == 0:
            for co, m in zip(cols, mod):
                gts, preds = extcol['s1gt'][m], extcol['s1pred'][m]

                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # auc = metrics.roc_auc_score(gts, preds)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                TPRs.append(tpr)
                FPRs.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                # ax.plot(fpr, tpr,
                #        label=mo + ", AUC=" + str(auc) + '(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                #            round(upper_ci, 3)) + ')')
                ax.plot(fpr, tpr, color=co,
                        label=m + ", AUC=" + str(auc) + '(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                # plt.title('External Dataset (case-level test)')
                ax.legend(loc=4)
        elif j == 1:

            for co, m in zip(cols, mod):
                gts, preds = extcol['s2gt'][m], extcol['s2pred'][m]

                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                auc = metrics.roc_auc_score(gts, preds)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                auc = round(auc, 3)
                TPRs1.append(tpr)
                FPRs1.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                # ax.plot(fpr, tpr, label=mo + ", AUC=" + str(auc) + '(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                #            round(upper_ci, 3)) + ')')
                ax.plot(fpr, tpr, color=co,
                        label=m + ", AUC=" + str(auc) + '(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                # plt.title('External Dataset (case-level test)')
                ax.legend(loc=4)
        else:

            for co, m in zip(cols, mod):
                gts, preds = extcol['s3gt'][m], extcol['s3pred'][m]

                fpr, tpr, thre = metrics.roc_curve(gts, preds)
                lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                    gts, preds, metrics.roc_auc_score, iterations=1000, ci=95
                )
                auc = np.mean(bootstrap_)
                # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
                auc = round(auc, 3)
                TPRs2.append(tpr)
                FPRs2.append(fpr)
                # plt.plot(fpr, tpr, label=jj)
                # ax.plot(fpr, tpr,
                #        label=mo + ", AUC=" + str(auc) + '(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                #            round(upper_ci, 3)) + ')')
                ax.plot(fpr, tpr, color=co,
                        label=m + ", AUC=" + str(auc) + '(95% CI:' + str(round(lower_ci, 3)) + '-' + str(
                            round(upper_ci, 3)) + ')')
                ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')

                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                # plt.title('External Dataset (case-level test)')
                ax.legend(loc=4)

    plt.tight_layout()
    plt.legend(loc=4)
    newdf = []
    for i in range(4):
        newdf.append(FPRs[i])
        newdf.append(TPRs[i])
        newdf.append(FPRs1[i])
        newdf.append(TPRs1[i])
        newdf.append(FPRs2[i])
        newdf.append(TPRs2[i])
    newdf = pd.DataFrame(newdf).transpose()
    newdf.to_excel('f2.xlsx')
    import pdb
    pdb.set_trace()
    plt.show()
    ###
    ##stas test
    # newdf = []
    # model_name = ['TE-CAP', 'Unimodal clinical', 'Unimodal Image', 'MAOSS']
    # dfnames = ['cas1gts', 'cas1preds', 'cas2gts', 'cas2preds', 'cas3gts', 'cas3preds', 'cli1gts', 'cli1preds',
    #            'cli2gts', 'cli2preds', 'cli3gts', 'cli3preds',
    #            'img1gts', 'img1preds', 'img2gts', 'img2preds', 'img3gts', 'img3preds', 'mao1gts', 'mao1preds',
    #            'mao2gts', 'mao2preds', 'mao3gts', 'mao3preds']
    # for na in model_name:
    #     newdf.append(s1gts[na])
    #     newdf.append(s1preds[na])
    #     newdf.append(s2gts[na])
    #     newdf.append(s2preds[na])
    #     newdf.append(s3gts[na])
    #     newdf.append(s3preds[na])
    # np_matrix = np.array(newdf)
    # transposed_matrix = np_matrix.T
    # newdf = pd.DataFrame(transposed_matrix, columns=dfnames)
    # # Save DataFrame to a CSV file
    # newdf.to_csv('models_for_delong_ext.csv', index=False)

    # 显示图形


def compute_ai_steatosis(gt, pred_sum, level, cutoff):
    if gt.dtype == 'float' or gt.dtype == 'int':
        gtall = gt
    else:
        gtall = []
        for k, v in gt.tolist().items():
            gtall.append(v)
        gtall = np.array(gtall)
    # if gt is multilable
    # see if the gt is 0,1 or0,1,2,3
    if 2 in gtall:
        binarized_gt = np.where(gtall >= level, 1, 0)
    else:
        binarized_gt = gt

    binarized_pred = []
    ###binarize prediction
    for i in range(pred_sum.shape[0]):
        if pred_sum[i] >= cutoff:
            # if pred_sum[i] <= cutoff:
            # binarized_pred.append(0)
            binarized_pred.append(1)
        else:
            # binarized_pred.append(1)
            binarized_pred.append(0)
    binarized_pred = np.array(binarized_pred)
    met_cal = [calculate_accuracy, calculate_balanced_accuracy, calculate_sensitivity, calculate_specificity,
               calculate_ppv, calculate_npv, calculate_f1, metrics.roc_auc_score]
    met_name = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "ppv", "npv", "f1", "auc"]

    #############
    ##bootstrap##
    #############
    resmap = {}
    bootres = {}
    for met, na in zip(met_cal, met_name):
        if na == 'auc':
            lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                binarized_gt, pred_sum, metrics.roc_auc_score, iterations=1000, ci=95
            )
            bootres[na] = bootstrap_
            resmap[na] = [np.mean(bootstrap_), lower_ci, upper_ci]
        else:
            lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                binarized_gt, binarized_pred, met, iterations=1000, ci=95
            )
            bootres[na] = bootstrap_
            resmap[na] = [np.mean(bootstrap_), lower_ci, upper_ci]
    # # plt.hist(bootstrap_accuracy, bins=100, alpha=0.5, color='blue', edgecolor='black')
    # # plt.show()

    tn, fp, fn, tp = metrics.confusion_matrix(binarized_gt, binarized_pred).ravel()
    # print(cohen_kappa_score(binarized_pred,binarized_gt))
    # print(confusion_matrix(binarized_gt, binarized_pred))
    elements = np.equal(binarized_gt, binarized_pred)

    PPV = tp / (tp + fp)
    NPV = tn / (tn + fn)
    false_positives = [i for i in range(len(binarized_pred)) if binarized_pred[i] == 1 and binarized_gt[i] == 0]
    false_negatives = [i for i in range(len(binarized_pred)) if binarized_pred[i] == 0 and binarized_gt[i] == 1]

    cls_report = metrics.classification_report(binarized_gt, binarized_pred, digits=3, output_dict=True)
    print(metrics.classification_report(binarized_gt, binarized_pred, digits=3))
    # print(metrics.classification_report(binarized_gt, p1, digits=3))

    acc = metrics.accuracy_score(binarized_gt, binarized_pred)
    bacc = balanced_accuracy_score(binarized_gt, binarized_pred)
    sensitivity = metrics.recall_score(binarized_gt, binarized_pred)
    specificity = tn / (tn + fp)

    fpr, tpr, thresholds = metrics.roc_curve(binarized_gt, pred_sum)
    sens, specs = tpr, 1 - fpr
    sen90_ind = np.where(sens > 0.9)[0][0]
    spe90_ind = np.where(specs > 0.9)[-1][-1]

    youden_ind = sens + specs - 1
    max_youden_ind = np.argmax(youden_ind)  #
    f1 = cls_report['weighted avg']['f1-score']
    print("sensitivity:{}".format(sensitivity), "specificity:{}".format(specificity), "accuracy:{}".format(acc),
          "BACC:{}".format(bacc), "PPV:{}".format(PPV), "NPV:{}".format(NPV), "F1:{}".format(f1),
          "optimum thre:{}".format(thresholds[max_youden_ind]), "90sen thre:{}".format(thresholds[sen90_ind]),
          "90spe_thre:{}".format(thresholds[spe90_ind]))

    # tn, fp, fn, tp = metrics.confusion_matrix(binarized_gt, binarized_pred).ravel()
    # # acc = metrics.accuracy_score(binarized_gt, p1)
    # # bacc = balanced_accuracy_score(binarized_gt, p1)
    # sensitivity = tp/ (tp+fn)
    # print('sensitivity', sensitivity, tp, tp+fn)
    # specificity = tn / (tn + fp)
    # print('specificity', specificity, tn, tn+fp)
    # PPV = tp / (tp + fp)
    # print('ppv', PPV, tp, tp+fp)
    # NPV = tn / (tn + fn)
    # print('NPV', NPV, tn, tn+fn)
    # accuracy= (tp+tn)/(tp+tn+fp+fn)
    # print('acc', accuracy, tp+tn, tp+tn+fp+fn)
    #
    # #print("sensitivity:{}".format(sensitivity), "specificity:{}".format(specificity), "accuracy:{}".format(acc),"BACC:{}".format(bacc), "AUROC:{}".format(auc),
    # #       "PPV:{}".format(PPV), "NPV:{}".format(NPV), "F1:{}".format(f1))

    return resmap, bootres, tn, fp, fn, tp, binarized_gt


def compute_ai_fibrosis(gt, pred_sum, level, cutoff):
    if gt.dtype == 'float' or gt.dtype == 'int':
        gtall = gt
    else:
        gtall = []
        for k, v in gt.tolist().items():
            gtall.append(v)
        gtall = np.array(gtall)
    # if gt is multilable
    # see if the gt is 0,1 or0,1,2,3
    if 2 in gtall:
        binarized_gt = np.where(gtall >= level, 1, 0)
    else:
        binarized_gt = gt

    binarized_pred = []
    ###binarize prediction
    for i in range(pred_sum.shape[0]):
        if pred_sum[i] >= cutoff:
            # if pred_sum[i] <= cutoff:
            binarized_pred.append(1)
        else:
            binarized_pred.append(0)

    binarized_pred = np.array(binarized_pred)
    met_cal = [calculate_accuracy, calculate_balanced_accuracy, calculate_sensitivity, calculate_specificity,
               calculate_ppv, calculate_npv, calculate_f1, metrics.roc_auc_score]
    met_name = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "ppv", "npv", "f1", "auc"]

    #############
    ##bootstrap##
    #############
    resmap = {}
    bootres = {}
    for met, na in zip(met_cal, met_name):
        if na == 'auc':
            lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                binarized_gt, pred_sum, metrics.roc_auc_score, iterations=1000, ci=95
            )
            bootres[na] = bootstrap_
            resmap[na] = [np.mean(bootstrap_), lower_ci, upper_ci]
        else:
            lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
                binarized_gt, binarized_pred, met, iterations=1000, ci=95
            )
            bootres[na] = bootstrap_
            resmap[na] = [np.mean(bootstrap_), lower_ci, upper_ci]
    # # plt.hist(bootstrap_accuracy, bins=100, alpha=0.5, color='blue', edgecolor='black')
    # # plt.show()

    tn, fp, fn, tp = metrics.confusion_matrix(binarized_gt, binarized_pred).ravel()
    # print(cohen_kappa_score(binarized_pred,binarized_gt))
    # print(confusion_matrix(binarized_gt, binarized_pred))
    elements = np.equal(binarized_gt, binarized_pred)

    PPV = tp / (tp + fp)
    NPV = tn / (tn + fn)
    false_positives = [i for i in range(len(binarized_pred)) if binarized_pred[i] == 1 and binarized_gt[i] == 0]
    false_negatives = [i for i in range(len(binarized_pred)) if binarized_pred[i] == 0 and binarized_gt[i] == 1]

    cls_report = metrics.classification_report(binarized_gt, binarized_pred, digits=3, output_dict=True)
    print(metrics.classification_report(binarized_gt, binarized_pred, digits=3))
    # print(metrics.classification_report(binarized_gt, p1, digits=3))

    acc = metrics.accuracy_score(binarized_gt, binarized_pred)
    bacc = balanced_accuracy_score(binarized_gt, binarized_pred)
    sensitivity = metrics.recall_score(binarized_gt, binarized_pred)
    specificity = tn / (tn + fp)

    fpr, tpr, thresholds = metrics.roc_curve(binarized_gt, pred_sum)
    sens, specs = tpr, 1 - fpr
    sen90_ind = np.where(sens > 0.9)[0][0]
    spe90_ind = np.where(specs > 0.9)[-1][-1]

    youden_ind = sens + specs - 1
    max_youden_ind = np.argmax(youden_ind)  #
    f1 = cls_report['weighted avg']['f1-score']
    print("sensitivity:{}".format(sensitivity), "specificity:{}".format(specificity), "accuracy:{}".format(acc),
          "BACC:{}".format(bacc), "PPV:{}".format(PPV), "NPV:{}".format(NPV), "F1:{}".format(f1),
          "optimum thre:{}".format(thresholds[max_youden_ind]), "90sen thre:{}".format(thresholds[sen90_ind]),
          "90spe_thre:{}".format(thresholds[spe90_ind]))

    # tn, fp, fn, tp = metrics.confusion_matrix(binarized_gt, binarized_pred).ravel()
    # # acc = metrics.accuracy_score(binarized_gt, p1)
    # # bacc = balanced_accuracy_score(binarized_gt, p1)
    # sensitivity = tp/ (tp+fn)
    # print('sensitivity', sensitivity, tp, tp+fn)
    # specificity = tn / (tn + fp)
    # print('specificity', specificity, tn, tn+fp)
    # PPV = tp / (tp + fp)
    # print('ppv', PPV, tp, tp+fp)
    # NPV = tn / (tn + fn)
    # print('NPV', NPV, tn, tn+fn)
    # accuracy= (tp+tn)/(tp+tn+fp+fn)
    # print('acc', accuracy, tp+tn, tp+tn+fp+fn)
    #
    # #print("sensitivity:{}".format(sensitivity), "specificity:{}".format(specificity), "accuracy:{}".format(acc),"BACC:{}".format(bacc), "AUROC:{}".format(auc),
    # #       "PPV:{}".format(PPV), "NPV:{}".format(NPV), "F1:{}".format(f1))

    return resmap, bootres, tn, fp, fn, tp, binarized_gt



def plot_int_ext_fig(source):
    if source == 'internal':
        save_path = './steato_extra/internal_test/'
        metrics = np.load(save_path + 'internal_metrics.npy')
        cis = np.load(save_path + 'internal_cis.npy')
    else:
        save_path = './steato_extra/gulou/'
        metrics = np.load(save_path + 'exter_metrics.npy')
        cis = np.load(save_path + 'exter_cis.npy')

    levels = 3

    for le in range(levels):

        # Data
        models = ['BACC', 'F1', 'Sensitivity', 'Specificity']
        cap = metrics[le][0] * 100
        clinical = metrics[le][1] * 100
        imgonly = metrics[le][2] * 100
        maoss = metrics[le][3] * 100  # Add the values for the new model

        cap_CI = cis[le][0] * 100
        clini_CI = cis[le][1] * 100
        imonly_CI = cis[le][2] * 100
        maoss_CI = cis[le][3] * 100
        # p_values = [0.0003, 0.0009, 0.0003, 0.138, 0.015, 0.035, 0.008, 0.333, 0.045, 0.065, 0.032,
        #             0.112]  # Extended p-values for the new model

        # Calculating error bars
        cap_err = [(cap[i] - cap_CI[i][0], cap_CI[i][1] - cap[i]) for i in range(len(cap))]
        clini_err = [(clinical[i] - clini_CI[i][0], clini_CI[i][1] - clinical[i]) for i in range(len(clinical))]
        imgonly_err = [(imgonly[i] - imonly_CI[i][0], imonly_CI[i][1] - imgonly[i]) for i in range(len(imgonly))]
        maoss_err = [(maoss[i] - maoss_CI[i][0], maoss_CI[i][1] - maoss[i]) for i in range(len(maoss))]

        # Convert to proper format
        cap_err = np.array(cap_err).T
        clini_err = np.array(clini_err).T
        imgonly_err = np.array(imgonly_err).T
        maoss_err = np.array(maoss_err).T

        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))

        index = np.arange(len(models))
        bar_width = 0.18  # Adjusted width to fit four bars

        opacity = 0.8
        import pdb
        pdb.set_trace()

        # Bars
        rects1 = ax.bar(index, cap, bar_width,
                        alpha=opacity, color='green',
                        yerr=cap_err,
                        label='TE-CAP', error_kw=dict(ecolor='black', lw=2, capsize=5, capthick=2))

        rects2 = ax.bar(index + bar_width, clinical, bar_width,
                        alpha=opacity, color='skyblue',
                        yerr=clini_err,
                        label='Unimodal Clinical', error_kw=dict(ecolor='black', lw=2, capsize=5, capthick=2))

        rects3 = ax.bar(index + 2 * bar_width, imgonly, bar_width,
                        alpha=opacity, color='pink',
                        yerr=imgonly_err,
                        label='Unimodal Image', error_kw=dict(ecolor='black', lw=2, capsize=5, capthick=2))

        rects4 = ax.bar(index + 3 * bar_width, maoss, bar_width,
                        alpha=opacity, color='purple',
                        yerr=maoss_err,
                        label='MAOSS',
                        error_kw=dict(ecolor='black', lw=2, capsize=5, capthick=2))  # Add the new model bar

        # Labels and title
        ax.set_xlabel('Performance Metrics')
        ax.set_ylabel('Values (%)')
        # ax.set_title('Benign or Malignant diagnosis')
        ax.set_xticks(index + 1.5 * bar_width)
        ax.set_xticklabels(models)
        ax.set_ylim(0, 100)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), fancybox=True, shadow=True, ncol=4)


        for i in range(len(models)):
            ax.text(i, cap[i] - 6.5, f"{cap[i]:.1f} (95% CI: {cap_CI[i][0]:.1f}-{cap_CI[i][1]:.1f})",
                    ha='center', va='top', rotation=270, fontsize=14, color='white')
            ax.plot(i, cap[i], 'ko')
            ax.text(i + bar_width, clinical[i] - 6.5,
                    f"{clinical[i]:.1f} (95% CI:{clini_CI[i][0]:.1f}-{clini_CI[i][1]:.1f})",
                    ha='center', va='top', rotation=270, fontsize=14, color='white')
            ax.plot(i + bar_width, clinical[i], 'ko')
            ax.text(i + 2 * bar_width, imgonly[i] - 6.5,
                    f"{imgonly[i]:.1f} (95% CI:{imonly_CI[i][0]:.1f}-{imonly_CI[i][1]:.1f})",
                    ha='center', va='top', rotation=270, fontsize=14, color='white')
            ax.plot(i + 2 * bar_width, imgonly[i], 'ko')
            ax.text(i + 3 * bar_width, maoss[i] - 6.5,
                    f"{maoss[i]:.1f} (95% CI:{maoss_CI[i][0]:.1f}-{maoss_CI[i][1]:.1f})",
                    ha='center', va='top', rotation=270, fontsize=14, color='white')
            ax.plot(i + 3 * bar_width, maoss[i], 'ko')

    plt.tight_layout()
    plt.show()


def rm_f1(lst):
    after_list = []
    for i, item in enumerate(lst):
        if i == 1:
            continue
        after_list.append(item)

    res = [None, None, None]
    res[0] = after_list[1]
    res[1] = after_list[2]
    res[2] = after_list[0]
    return res


def plot_int_ext_fig_fibrosis(source, levels=3):
    COLOR = ['#06b0ba', '#74bdd4', '#fed06f', '#e76355']
    if source == 'internal':
        save_path = './steato_extra/rocs/'
        metrics = np.load(save_path + 'internal_metrics_optimum.npy')
        cis = np.load(save_path + 'internal_cis_optimum.npy')
    else:
        save_path = './steato_extra/rocs/'
        metrics = np.load(save_path + 'exter_metrics_optimum1.npy')
        cis = np.load(save_path + 'exter_cis_optimum1.npy')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for le in range(levels):
        ax = axes[le]
        # Data
        models = ['BACC', 'F1', 'Sensitivity', 'Specificity']
        # models = ['F1', 'Sensitivity', 'Specificity']
        cap = metrics[le][0] * 100
        clinical = metrics[le][1] * 100
        imgonly = metrics[le][2] * 100
        maoss = metrics[le][3] * 100  # Add the values for the new model

        models = rm_f1(models)
        cap = rm_f1(cap)
        clinical = rm_f1(clinical)
        imgonly = rm_f1(imgonly)
        maoss = rm_f1(maoss)

        cap_CI = cis[le][0] * 100
        clini_CI = cis[le][1] * 100
        imonly_CI = cis[le][2] * 100
        maoss_CI = cis[le][3] * 100

        cap_CI = rm_f1(cap_CI)
        clini_CI = rm_f1(clini_CI)
        imonly_CI = rm_f1(imonly_CI)
        maoss_CI = rm_f1(maoss_CI)


        # Calculating error bars
        cap_err = [(cap[i] - cap_CI[i][0], cap_CI[i][1] - cap[i]) for i in range(len(cap))]
        clini_err = [(clinical[i] - clini_CI[i][0], clini_CI[i][1] - clinical[i]) for i in range(len(clinical))]
        imgonly_err = [(imgonly[i] - imonly_CI[i][0], imonly_CI[i][1] - imgonly[i]) for i in range(len(imgonly))]
        maoss_err = [(maoss[i] - maoss_CI[i][0], maoss_CI[i][1] - maoss[i]) for i in range(len(maoss))]

        # Convert to proper format
        cap_err = np.array(cap_err).T
        clini_err = np.array(clini_err).T
        imgonly_err = np.array(imgonly_err).T
        maoss_err = np.array(maoss_err).T

        index = np.arange(len(models))
        bar_width = 0.18  # Adjusted width to fit four bars

        opacity = 0.8

        # import pdb; pdb.set_trace()
        # Bars

        # error_kw = dict(ecolor='grey', lw=1, capsize=1, capthick=1)
        error_kw = dict(ecolor='grey', lw=1.2, capsize=3, capthick=1.2)

        rects1 = ax.bar(index, cap, bar_width,
                        alpha=opacity, color=COLOR[0],
                        yerr=cap_err,
                        label='TE-LSM', error_kw=error_kw,
                        edgecolor='black', linewidth=1)

        rects2 = ax.bar(index + bar_width, clinical, bar_width,
                        alpha=opacity, color=COLOR[1],
                        yerr=clini_err,
                        label='Unimodal Clinical', error_kw=error_kw,
                        edgecolor='black', linewidth=1)

        rects3 = ax.bar(index + 2 * bar_width, imgonly, bar_width,
                        alpha=opacity, color=COLOR[2],
                        yerr=imgonly_err,
                        label='Unimodal Image', error_kw=error_kw,
                        edgecolor='black', linewidth=1)

        rects4 = ax.bar(index + 3 * bar_width, maoss, bar_width,
                        alpha=opacity, color=COLOR[3],
                        yerr=maoss_err,
                        label='MAOSS', error_kw=error_kw,
                        edgecolor='black', linewidth=1)  # Add the new model bar

        # Labels and title
        ax.set_xlabel('Performance Metrics', fontsize=14)
        ax.set_ylabel('Values (%)', fontsize=14)
        # ax.set_title('Benign or Malignant diagnosis')
        ax.set_xticks(index + 1.5 * bar_width)
        ax.set_xticklabels(models)
        y_start = 45
        ax.set_ylim(y_start, 102)
        ax.tick_params(axis='both', which='major', labelsize=12)

        for i in range(len(models)):

            ax.text(i, y_start + 1, f"{cap[i]:.1f}",
                    ha='center', va='bottom', rotation=90, fontsize=14, color='black')
            # ax.text(i, 0.1, f"{cap[i]:.1f}", ha='center', va='bottom', rotation=90, fontsize=14, color='black')
            ax.text(i + bar_width, y_start + 1,
                    f"{clinical[i]:.1f}",
                    ha='center', va='bottom', rotation=90, fontsize=14, color='black')
            ax.text(i + 2 * bar_width, y_start + 1,
                    f"{imgonly[i]:.1f}",
                    ha='center', va='bottom', rotation=90, fontsize=14, color='black')
            ax.text(i + 3 * bar_width, y_start + 1, f"{maoss[i]:.1f}",
                    ha='center', va='bottom', rotation=90, fontsize=14, color='black')

    plt.tight_layout()
    axes[0].legend(loc='upper left', fontsize=8)
    plt.show()
    # plt.savefig(f'./draw/fig3_bar_{source}.pdf', transparent=True)


def plot_embed_roc(tarmodels, tarind):
    def bootstrap_roc(y_true, y_probs, n_bootstraps=1000):
        bootstrapped_fpr = []
        bootstrapped_tpr = []
        rng = np.random.RandomState(42)
        auccol = []

        for i in range(n_bootstraps):
            indices = rng.randint(0, len(y_true), len(y_true))
            if len(np.unique(y_true[indices])) < 2:
                continue

            fpr_, tpr_, _ = roc_curve(y_true[indices], y_probs[indices])
            singauc = metrics.roc_auc_score(y_true[indices], y_probs[indices])
            bootstrapped_fpr.append(fpr_)
            bootstrapped_tpr.append(tpr_)
            auccol.append(singauc)
        ci = 95
        lower_bound = np.percentile(auccol, (100 - ci) / 2)
        upper_bound = np.percentile(auccol, 100 - (100 - ci) / 2)

        return bootstrapped_fpr, bootstrapped_tpr, lower_bound, upper_bound

    input_dir = './steato_extra/rocs/'
    # npy_files = glob.glob(os.path.join(input_dir, '*.npy'))
    # intercol = ['mama', 'deep', 'bio']
    # tar_ind = [[0, 1], [2, 3], [4, 5]]

    # fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    with open(input_dir + 'internal_gt_preds.pkl', 'rb') as file:
        intercol = pickle.load(file)
    # model_name = []
    #
    # for k, v in interncol.items():
    #     model_name.append(k)
    #     print(k, v.shape)
    # for k, v in extcol.items():
    #     print(k, v.shape)
    # 遍历每个子图，并绘制示例数据

    fig, ax = plt.subplots(figsize=(5, 5))
    fig.subplots_adjust(bottom=0.166)
    fprmap, tprmap = {}, {}
    if tarind == 0:
        t1, t2 = 's1gt', 's1pred'
    elif tarind == 1:
        t1, t2 = 's2gt', 's2pred'
    else:
        t1, t2 = 's3gt', 's3pred'
    mo = tarmodels

    gts, preds = intercol[t1][mo], intercol[t2][mo]

    fpr, tpr, thre = metrics.roc_curve(gts, preds)
    fprmap[mo], tprmap[mo] = fpr, tpr
    auc = metrics.roc_auc_score(gts, preds)

    boot_fpr, boot_tpr, lowb, upb = bootstrap_roc(gts, preds, n_bootstraps=1000)
    lowb, upb = round(lowb, 3), round(upb, 3)
    mean_tpr = np.linspace(0, 1, 100)
    tpr_bootstrap = np.zeros((len(boot_fpr), mean_tpr.shape[0]))
    for i in range(len(boot_fpr)):
        tpr_bootstrap[i] = np.interp(mean_tpr, boot_fpr[i], boot_tpr[i])

    tpr_mean = tpr_bootstrap.mean(axis=0)
    tpr_std = tpr_bootstrap.std(axis=0)

    # Calculate the 95% CI
    tpr_lower = np.percentile(tpr_bootstrap, 2.5, axis=0)
    tpr_upper = np.percentile(tpr_bootstrap, 97.5, axis=0)
    # newdf = []
    # for i in range(fpr.shape[0]):
    #     newdf.append([fpr[i], tpr[i], tpr_lower[i], tpr_upper[i]])
    # newdf = pd.DataFrame(newdf)
    # newdf.to_excel('f6b.xlsx')
    # import pdb
    # pdb.set_trace()

    # roc_df= pd.Dataframe({'FPR':fpr, 'TPR':tpr, 'Thresholds':thre})
    auc = round(auc, 3)
    # plt.plot(fpr, tpr, label=jj)
    ax.plot(fpr, tpr, color='black', label='MAOSS' + ", AUC=" + str(auc))
    # ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    ax.fill_between(mean_tpr, tpr_lower, tpr_upper, color='black', alpha=0.2,
                    label='95% CI: {:.3f}-{:.3f}'.format(lowb, upb))

    ax.set_xlabel('False Positive Rate', fontsize=14)
    ax.set_ylabel('True Positive Rate', fontsize=14)
    # plt.title('External Dataset (case-level test)')

    # 添加内嵌图
    ax_inset = fig.add_axes([0.4, 0.25, 0.45, 0.45])
    ax_inset.set_facecolor('#ffffff')
    ax_inset.plot(fprmap[mo], tprmap[mo], color='black')
    # ax_inset.plot(fprmap[tarmodels[1]], tprmap[tarmodels[1]])
    # ax_inset.plot(fprmap[tarmodels[2]], tprmap[tarmodels[2]])
    ax_inset.set_xlim(-0.01, 0.25)
    ax_inset.set_ylim(0.2, 1.0)
    # ax_inset.set_xlabel('1 - Specificity')
    # ax_inset.set_ylabel('Sensitivity')
    womap, wmap, _, _, _, _ = get_reader_operationpoint()
    wo, wi = [], []
    rids = []
    if tarind == 0:
        tarinds = [0, 1]
    elif tarind == 1:
        tarinds = [2, 3]
    else:
        tarinds = [4, 5]
    for k, v in womap.items():
        wo.append([v[tarinds[0]], 1 - v[tarinds[1]]])
        rids.append(k)
    for k, v in wmap.items():
        wi.append([v[tarinds[0]], 1 - v[tarinds[1]]])

    # 添加标记 (仅在有效范围内)
    markers = ['o', 's', '^']
    # colors = ['#b0bf1a', '#8e3a59', '#ff2400', '#551a8b', '#0000cd', '#fdee00', '#00ffff', '#ff1dce', '#0000ff', '#7fff00', '#458b74']
    colors = ['#f44336', '#744700', '#ce7e00', '#00ffff', '#2986cc', '#16537e', '#6a329f', '#c90076', '#0000ff',
              '#7fff00', '#ff7f00']
    # colors= ['blue', 'red']
    # juni, midseni= ['r2','r8','r12','r3', 'rchun'], ['r10',  'r9', 'r6', 'r1', 'ryin', 'r5']
    juni, mid, seni = ['r2', 'r8', 'r11', 'r3', 'r4'], ['r9', 'r6', 'r1'], ['r10', 'r7', 'r5']
    reorder = ['r2', 'r8', 'r12', 'r3', 'rchun', 'r9', 'r6', 'r1', 'r10', 'ryin', 'r5']
    reo_wo, reo_wi, reo_colors = [], [], []

    for i in reorder:
        where = rids.index(i)
        reo_wo.append(wo[where])
        reo_wi.append(wi[where])
        reo_colors.append(colors[where])

    read = {}
    for ii, jj, ri, co in zip(reo_wo, reo_wi, reorder, reo_colors):
        if ri == 'rchun':
            ri = 'r4'
        elif ri == 'ryin':
            ri = 'r7'
        elif ri == 'r12':
            ri = 'r11'
        if ri in juni:
            mak = markers[0]
        elif ri in mid:
            mak = markers[1]
        else:
            mak = markers[2]
        read[ri] = ii + jj
        #####markers legend
        # ax.plot(ii[1], ii[0], mak, markeredgecolor=co, markerfacecolor='none',markersize=8,
        #         alpha=0.50, label=ri.capitalize())
        # ax.plot(jj[1], jj[0], mak, color=co, markersize=8,
        #         alpha=0.50, label=ri.capitalize()+'*')
        # curves legend

        ax.plot(ii[1], ii[0], mak, markeredgecolor=co, markerfacecolor='none', markersize=8,
                alpha=0.50)
        ax.plot(jj[1], jj[0], mak, color=co, markersize=8,
                alpha=0.50)

        ax_inset.plot(ii[1], ii[0], mak, markeredgecolor=co, markerfacecolor='none', markersize=8,
                      alpha=0.50)
        ax_inset.plot(jj[1], jj[0], mak, color=co, markersize=8,
                      alpha=0.50)
    newdf = []
    for k, v in read.items():
        if k in juni:
            ca = 'junior'
        elif k in mid:
            ca = 'middle'
        else:
            ca = 'Senior'

        newdf.append([k] + v + [ca])
    newdf = pd.DataFrame(newdf)
    newdf.to_excel('f6bb.xlsx')
    # import pdb
    # pdb.set_trace()
    import pdb
    pdb.set_trace()
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.1),
              fancybox=True, shadow=True, ncol=11)

    # 显示图形
    # return probs_col, gt_col
    plt.show()


def plot_contigency_table(source):
    if source == 'ti':
        cm = np.array([[4573, 628],
                       [29, 821]])
        cont = np.array([[850, 5201],
                         [1449, 4602]])
    elif source == 'zy':
        cm = np.array([[2544, 615],
                       [19, 272]])
        cont = np.array([[291, 3159],
                         [887, 2563]])
    elif source == 'mz':
        cm = np.array([[3274, 472],
                       [35, 450]])
        cont = np.array([[485, 3746],
                         [992, 3309]])
    elif source == 'jz':
        cm = np.array([[2985, 876],
                       [53, 632]])
        cont = np.array([[685, 3861],
                         [1508, 3038]])
    elif source == 'unifesp':
        cm = np.array([[75, 22],
                       [16, 186]])
        cont = np.array([[202, 97],
                         [208, 91]])

    # Calculate the percentages
    cm_sum = np.sum(cm, axis=1, keepdims=True)
    cm_perc = cm / cm_sum.astype(float) * 100

    # Combine the counts and percentages
    annot = np.empty_like(cm).astype(str)
    nrows, ncols = cm.shape
    for i in range(nrows):
        for j in range(ncols):
            c = cm[i, j]
            p = cm_perc[i, j]
            s = cm_sum[i, 0]
            # annot[i, j] = f'{c}\n{p:.1f}%\n({c}/{s})'
            annot[i, j] = f'{c}'

    # Create a DataFrame for better seaborn compatibility
    df_cm = pd.DataFrame(cm, index=["Non-HS\n({:d})".format(cont[0, 1]), "HS\n({:d})".format(cont[0, 0])],
                         columns=["Non-HS\n({:d})".format(cont[1, 1]), "HS\n({:d})".format(cont[1, 0])])

    # Plotting the heatmap
    plt.figure(figsize=(10, 10))
    heatmap = sns.heatmap(df_cm, annot=annot, fmt='', cmap='Blues', cbar=False,
                          annot_kws={"size": 36, "fontweight": 'bold'})

    # Adding titles and labels
    # plt.title('Confusion Matrix', fontsize=16)
    # plt.ylabel('Radiologist Reported', fontweight='bold', fontsize=18)
    # plt.xlabel('MAOSS Reported', fontweight='bold', fontsize=18)
    plt.xticks(rotation=0, fontweight='bold', fontsize=20)
    plt.yticks(rotation=0, fontweight='bold', fontsize=20)
    plt.show()


def plot_rwdata_distribute():
    # Sample data
    centers = ['UNIFESP', 'Inpatient', 'Outpatient', 'Emergency', 'Physical\nExamination']
    groups = ['Total', 'Abdomen Scans', 'Chest Scans']
    data = np.array([
        [299, 179, 120],  # unifesp
        [3450, 343, 3107],  # Inpatient
        [4231, 668, 3563],  # mz
        [4546, 1935, 2611],  # jz
        [6051, 65, 5986]  # tj
    ])

    # Number of centers and groups
    n_centers = len(centers)
    n_groups = len(groups)

    # Set the positions for the bars
    bar_width = 0.2  # The width of the bars
    index = np.arange(n_centers)  # The center positions for the bars

    # Create a figure and an axis
    fig, ax = plt.subplots()

    # Plot bars for each group
    co = ['#062565', '#0098B4', '#75D5DF']
    for i in range(n_groups):
        bar_positions = index + i * bar_width
        bars = ax.bar(bar_positions, data[:, i], bar_width, label=groups[i], color=co[i])

        if i == 0:
            for n, bar in enumerate(bars):

                height = bar.get_height()
                if n == 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        height + 10,
                        f'{height}',
                        ha='center', va='bottom',
                        fontsize=10, fontweight='bold'
                    )
                elif n == 1:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        height + 5,
                        f'{height}',
                        ha='center', va='bottom',
                        fontsize=10, fontweight='bold'
                    )
                else:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        height,
                        f'{height}',
                        ha='center', va='bottom',
                        fontsize=10, fontweight='bold'
                    )

        else:
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    f'{height}',
                    ha='center', va='bottom',
                    fontsize=10, fontweight='bold'
                )

    # Add labels for the x ticks
    ax.set_xlabel('Scenarios', fontsize=14, fontweight='bold')
    ax.set_ylabel('Num of Scans', fontsize=14, fontweight='bold')
    ax.set_title('Distribution of NCCT scans', fontsize=16, fontweight='bold')
    ax.set_xticks(index)
    ax.set_xticklabels(centers, rotation=45, fontsize=12, fontweight='bold')

    # Add a legend
    ax.legend(fontsize=12)

    # Show the plot
    plt.tight_layout()
    plt.show()


import numpy.random as rnd


def plot_rw_res():
    # Sample data
    df = pd.read_csv('./steato_extra/rw_result.csv')
    met = 'auc'
    mode = 'single'

    # n = 365
    # df = pd.DataFrame(data={"A": rnd.randn(n),
    #                         "B": rnd.randn(n) + 1,
    #                         "C": rnd.randn(n) + 10,  # will not be plotted
    #                         },
    #                   index=pd.date_range(start="2017-01-01", periods=n, freq="D"))
    # df['month'] = df.index.month
    if mode != 'single':
        custom_palette = ["#0B65AC", "#80ACA7"]
        if met != 'auc':
            df_plot = df.melt(id_vars='center', value_vars=["Abdomen Scans", "Chest Scans"])
            df_plot.rename(columns={'value': 'Cohen\'s Kappa'}, inplace=True)
        else:
            df_plot = df.melt(id_vars='center', value_vars=["Abdomen Scans1", "Chest Scans1"])
            df_plot['variable'] = df_plot['variable'].replace({
                'Abdomen Scans1': 'Abdomen Scans',
                'Chest Scans1': 'Chest Scans'
            })
            df_plot.rename(columns={'value': 'AUROC'}, inplace=True)

        df_plot.rename(columns={'variable': 'Scan Type'}, inplace=True)
        # boxprops = dict(alpha=0.9)
        if met != 'auc':
            sns.boxplot(x='center', y='Cohen\'s Kappa', hue='Scan Type', data=df_plot, palette=custom_palette,
                        flierprops=dict(markerfacecolor='white',
                                        marker='o',
                                        markersize=6,
                                        markeredgecolor='black'))  # Set the edge color of the outlier markers)
        else:
            sns.boxplot(x='center', y='AUROC', hue='Scan Type', data=df_plot, palette=custom_palette,
                        flierprops=dict(markerfacecolor='white',
                                        marker='o',
                                        markersize=6,
                                        markeredgecolor='black')
                        )
        newlab = ['UNIFESP', 'Physical\n Examination', 'Inpatient', 'Emergency', 'Outpatient']
        plt.xticks(ticks=np.arange(len(newlab)), labels=newlab, rotation=45, ha='right', fontsize=12)

        plt.yticks(fontsize=12)
        plt.xlabel('Scenarios', fontsize=14, fontweight='bold')
        ind = [0, 1, 2, 3, 4]
        newdf = []

        for i, j in zip(ind, ['UNIFESP', 'Physical Examination', 'Inpatient', 'Emergency', 'Outpatient']):

            unifesp = df_plot.loc[df_plot['center'] == j]
            abd = unifesp.loc[df_plot['Scan Type'] == 'Abdomen Scans']
            if met != 'auc':
                abd = abd['Cohen\'s Kappa'].values
            else:
                abd = abd['AUROC'].values
            median = np.median(abd)
            iqrupper = np.percentile(abd, 75)
            iqrlower = np.percentile(abd, 25)
            iqr = iqrupper - iqrlower
            # mi = max(abd.min(), iqrlower - 1.5 * iqr)
            # mx = min(abd.max(), iqrupper + 1.5 * iqr)
            lower_fence = iqrlower - 1.5 * iqr
            upper_fence = iqrupper + 1.5 * iqr
            mi = abd[abd >= lower_fence].min()
            mx = abd[abd <= upper_fence].max()
            newdf.append([median, iqrlower, iqrupper, mi, mx])
            if i == 0:
                plt.plot(i - 0.2, median, 'o', color='black', markersize=4, label='median')
                plt.plot(i - 0.2, iqrlower, 'o', color='blue', markersize=4, label='25th percentile')
                plt.plot(i - 0.2, iqrupper, 'o', color='red', markersize=4, label='75th percentile')
                plt.plot(i - 0.2, mi, 'o', color='#00e600', markersize=4, label='lower whisker')
                plt.plot(i - 0.2, mx, 'o', color='#dbbd7d', markersize=4, label='upper whisker')
            else:
                plt.plot(i - 0.2, median, 'o', color='black', markersize=4)
                plt.plot(i - 0.2, iqrlower, 'o', color='blue', markersize=4)
                plt.plot(i - 0.2, iqrupper, 'o', color='red', markersize=4)
                plt.plot(i - 0.2, mi, 'o', color='#00e600', markersize=4)
                plt.plot(i - 0.2, mx, 'o', color='#dbbd7d', markersize=4)

            ches = unifesp.loc[df_plot['Scan Type'] == 'Chest Scans']
            if met != 'auc':
                ches = ches['Cohen\'s Kappa'].values
            else:
                ches = ches['AUROC'].values
            iqrupper = np.percentile(ches, 75)
            iqrlower = np.percentile(ches, 25)
            median = np.median(ches)
            iqr = iqrupper - iqrlower
            # mi = max(ches.min(), iqrlower - 1.5 * iqr)
            # mx = min(ches.max(), iqrupper + 1.5 * iqr)
            lower_fence = iqrlower - 1.5 * iqr
            upper_fence = iqrupper + 1.5 * iqr
            mi = ches[ches >= lower_fence].min()
            mx = ches[ches <= upper_fence].max()
            newdf.append([median, iqrlower, iqrupper, mi, mx])
            plt.plot(i + 0.2, median, 'o', color='black', markersize=4)
            plt.plot(i + 0.2, iqrlower, 'o', color='blue', markersize=4)
            plt.plot(i + 0.2, iqrupper, 'o', color='red', markersize=4)
            plt.plot(i + 0.2, mi, 'o', color='#00e600', markersize=4)
            plt.plot(i + 0.2, mx, 'o', color='#dbbd7d', markersize=4)
        # import pdb
        # pdb.set_trace()
        # plt.plot(0, 0.50, 'o', color='black', markersize=4, label='mean')
        # lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
        # upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
        # meanv = np.mean(pyiscal)
        # import pdb
        # pdb.set_trace()
        newdf = pd.DataFrame(newdf).T
        newdf.to_excel('f5f.xlsx')

        if met == 'auc':
            plt.ylabel('AUROC', fontsize=14, fontweight='bold')
        else:
            plt.ylabel('Cohen\'s Kappa', fontsize=14, fontweight='bold')

        plt.tight_layout()
        if met != 'auc':
            plt.legend(loc='upper right', ncol=2)
        else:
            plt.legend(loc='upper left', ncol=2)
        # plt.set_xticks(rotation=45, fontsize=12, fontweight='bold')
        plt.show()
    else:
        custom_palette = ["#6CBADB"]
        df_plot = df.melt(id_vars='center', value_vars=["AUROC"])
        df_plot.rename(columns={'variable': 'Scan Type'}, inplace=True)
        sns.boxplot(x='center', y='value', hue='Scan Type', data=df_plot, palette=custom_palette,
                    flierprops=dict(markerfacecolor='white',
                                    marker='o',
                                    markersize=6,
                                    markeredgecolor='black'))
        newlab = ['UNIFESP', 'Physical\n Examination', 'Inpatient', 'Emergency', 'Outpatient']

        plt.xticks(ticks=np.arange(len(newlab)), labels=newlab, rotation=45, ha='right', fontsize=12)
        plt.yticks(fontsize=12)
        plt.xlabel('Scenarios', fontsize=14, fontweight='bold')
        ind = [0, 1, 2, 3, 4]
        newdf = []
        for i, j in zip(ind, ['UNIFESP', 'Physical Examination', 'Inpatient', 'Emergency', 'Outpatient']):

            unifesp = df_plot.loc[df_plot['center'] == j]

            abd = unifesp['value'].values

            median = np.median(abd)
            iqrupper = np.percentile(abd, 75)
            iqrlower = np.percentile(abd, 25)
            iqr = iqrupper - iqrlower
            # mi = max(abd.min(), iqrlower - 1.5 * iqr)
            # mx = min(abd.max(), iqrupper + 1.5 * iqr)
            lower_fence = iqrlower - 1.5 * iqr
            upper_fence = iqrupper + 1.5 * iqr
            mi = abd[abd >= lower_fence].min()
            mx = abd[abd <= upper_fence].max()
            newdf.append([median, iqrlower, iqrupper, mi, mx])
            if i == 0:
                plt.plot(i, median, 'o', color='black', markersize=4, label='median')
                plt.plot(i, iqrlower, 'o', color='blue', markersize=4, label='25th percentile')
                plt.plot(i, iqrupper, 'o', color='red', markersize=4, label='75th percentile')
                plt.plot(i, mi, 'o', color='#00e600', markersize=4, label='lower whisker')
                plt.plot(i, mx, 'o', color='#dbbd7d', markersize=4, label='upper whisker')
            else:
                plt.plot(i, median, 'o', color='black', markersize=4)
                plt.plot(i, iqrlower, 'o', color='blue', markersize=4)
                plt.plot(i, iqrupper, 'o', color='red', markersize=4)
                plt.plot(i, mi, 'o', color='#00e600', markersize=4)
                plt.plot(i, mx, 'o', color='#dbbd7d', markersize=4)

        plt.ylabel('AUROC', fontsize=14, fontweight='bold')
        newdf = pd.DataFrame(newdf).T
        newdf.to_excel('f5d.xlsx')
        plt.tight_layout()
        plt.legend(loc='lower right', prop={'size': 8})
        # plt.set_xticks(rotation=45, fontsize=12, fontweight='bold')
        plt.show()


def rw_res_stratify_scanner():
    # df = pd.read_csv('./steato_extra/rw_result.csv')
    # df = pd.read_csv('./steato_extra/rw_result_extra.csv')
    df = pd.read_csv('./steato_extra/rw_result_scanner.csv')

    df_plot = df.melt(id_vars='center', value_vars=["phi_kapa"])
    # pyiscal = df_plot.loc[df_plot['center'] == 'UNIFESP']['value'].values
    # lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    # upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    # meanv = np.mean(pyiscal)
    # print('unifesp', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Physical Examination']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('pysical exam', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Inpatient']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('inpatient', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Outpatient']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('outpatient', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Emergency']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('emergency', meanv, lower_bound, upper_bound)

    df_plot = df.melt(id_vars='center', value_vars=["si_kapa"])
    # pyiscal = df_plot.loc[df_plot['center'] == 'UNIFESP']['value'].values
    # lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    # upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    # meanv = np.mean(pyiscal)
    # print('unifesp', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Physical Examination']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('pysical exam', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Inpatient']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('inpatient', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Outpatient']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('outpatient', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Emergency']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('emergency', meanv, lower_bound, upper_bound)

    df_plot = df.melt(id_vars='center', value_vars=["ot_kapa"])

    pyiscal = df_plot.loc[df_plot['center'] == 'Physical Examination']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('pysical exam', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Inpatient']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('inpatient', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Outpatient']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('outpatient', meanv, lower_bound, upper_bound)
    pyiscal = df_plot.loc[df_plot['center'] == 'Emergency']['value'].values
    lower_bound = np.percentile(pyiscal, (100 - 95) / 2)
    upper_bound = np.percentile(pyiscal, 100 - (100 - 95) / 2)
    meanv = np.mean(pyiscal)
    print('emergency', meanv, lower_bound, upper_bound)
    import pdb
    pdb.set_trace()


def rw_res_stratify():
    # df = pd.read_csv('./steato_extra/rw_result.csv')
    # df = pd.read_csv('./steato_extra/rw_result_agesex.csv')

    with open('./steato_extra/unifesp_gt.json', 'r') as file:
        gts = json.load(file)

    with open('./steato_extra/unifesp_pred.json', 'r') as file:
        preds = json.load(file)

    group = [['abd', 'chest'], ['loex', 'hiex'], ['thin', 'thick'], ['phi', 'si'], ['phi', 'ot'], ['si', 'ot'],
             ['hiage', 'loage'], ['mal', 'fem']]
    names = ['body', 'expo', 'thickness', 'scan1', 'scan2', 'scan3', 'age', 'sex']

    for i, j in zip(group, names):
        gtmal = np.array(gts[i[0]])
        predmal = np.array(preds[i[0]])
        bpredmal = np.where(predmal >= 1.9, 1, 0)
        gtfem = np.array(gts[i[1]])
        predfem = np.array(preds[i[1]])
        bpredfem = np.where(predfem >= 1.9, 1, 0)
        lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(gtmal, predmal,
                                                                                gtfem, predfem)

        lower_ci, upper_ci, p_value_bootstrap1 = bootstrap_kappa_difference_robust(gtmal, bpredmal,
                                                                                   gtfem, bpredfem)
        print(j, p_value_bootstrap, p_value_bootstrap1)

    with open('./steato_extra/chang_gt.json', 'r') as file:
        gts = json.load(file)

    with open('./steato_extra/chang_pred.json', 'r') as file:
        preds = json.load(file)
    for k, v in gts.items():
        src = k
        cgts = gts[k]
        cpreds = preds[k]
        for i, j in zip(group, names):
            gtmal = np.array(cgts[i[0]])
            predmal = np.array(cpreds[i[0]])
            bpredmal = np.where(predmal >= 1.9, 1, 0)
            gtfem = np.array(cgts[i[1]])
            predfem = np.array(cpreds[i[1]])
            bpredfem = np.where(predfem >= 1.9, 1, 0)
            lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(gtmal, predmal,
                                                                                    gtfem, predfem)

            lower_ci, upper_ci, p_value_bootstrap1 = bootstrap_kappa_difference_robust(gtmal, bpredmal,
                                                                                       gtfem, bpredfem)
            print(src, j, p_value_bootstrap, p_value_bootstrap1)
    df = pd.read_csv('./steato_extra/rw_result_extra.csv')

    df_plot = df.melt(id_vars='center', value_vars=["thin_kapa"])
    uni = df_plot.loc[df_plot['center'] == 'UNIFESP']['value'].values
    lower_bound = np.percentile(uni, (100 - 95) / 2)
    upper_bound = np.percentile(uni, 100 - (100 - 95) / 2)
    meanv = np.mean(uni)
    print('unifesp', meanv, lower_bound, upper_bound)
    pe = df_plot.loc[df_plot['center'] == 'Physical Examination']['value'].values
    lower_bound = np.percentile(pe, (100 - 95) / 2)
    upper_bound = np.percentile(pe, 100 - (100 - 95) / 2)
    meanv = np.mean(pe)
    print('pysical exam', meanv, lower_bound, upper_bound)
    inp = df_plot.loc[df_plot['center'] == 'Inpatient']['value'].values
    lower_bound = np.percentile(inp, (100 - 95) / 2)
    upper_bound = np.percentile(inp, 100 - (100 - 95) / 2)
    meanv = np.mean(inp)
    print('inpatient', meanv, lower_bound, upper_bound)
    out = df_plot.loc[df_plot['center'] == 'Outpatient']['value'].values
    lower_bound = np.percentile(out, (100 - 95) / 2)
    upper_bound = np.percentile(out, 100 - (100 - 95) / 2)
    meanv = np.mean(out)
    print('outpatient', meanv, lower_bound, upper_bound)
    em = df_plot.loc[df_plot['center'] == 'Emergency']['value'].values
    lower_bound = np.percentile(em, (100 - 95) / 2)
    upper_bound = np.percentile(em, 100 - (100 - 95) / 2)
    meanv = np.mean(em)
    print('emergency', meanv, lower_bound, upper_bound)

    df_plot = df.melt(id_vars='center', value_vars=["thick_kapa"])
    uni1 = df_plot.loc[df_plot['center'] == 'UNIFESP']['value'].values
    lower_bound = np.percentile(uni1, (100 - 95) / 2)
    upper_bound = np.percentile(uni1, 100 - (100 - 95) / 2)
    meanv = np.mean(uni1)
    print('unifesp', meanv, lower_bound, upper_bound)
    pe1 = df_plot.loc[df_plot['center'] == 'Physical Examination']['value'].values
    lower_bound = np.percentile(pe1, (100 - 95) / 2)
    upper_bound = np.percentile(pe1, 100 - (100 - 95) / 2)
    meanv = np.mean(pe1)
    print('pysical exam', meanv, lower_bound, upper_bound)
    inp1 = df_plot.loc[df_plot['center'] == 'Inpatient']['value'].values
    lower_bound = np.percentile(inp1, (100 - 95) / 2)
    upper_bound = np.percentile(inp1, 100 - (100 - 95) / 2)
    meanv = np.mean(inp1)
    print('inpatient', meanv, lower_bound, upper_bound)
    out1 = df_plot.loc[df_plot['center'] == 'Outpatient']['value'].values
    lower_bound = np.percentile(out1, (100 - 95) / 2)
    upper_bound = np.percentile(out1, 100 - (100 - 95) / 2)
    meanv = np.mean(out1)
    print('outpatient', meanv, lower_bound, upper_bound)
    em1 = df_plot.loc[df_plot['center'] == 'Emergency']['value'].values
    lower_bound = np.percentile(em1, (100 - 95) / 2)
    upper_bound = np.percentile(em1, 100 - (100 - 95) / 2)
    meanv = np.mean(em1)
    print('emergency', meanv, lower_bound, upper_bound)

    res = permutation_test((uni, uni1), statistic, vectorized=False, permutation_type='independent',
                           n_resamples=1000, alternative='two-sided')

    print(res.pvalue)
    res1 = permutation_test((pe, pe1), statistic, vectorized=False, permutation_type='samples',
                            n_resamples=1000, alternative='two-sided')

    print(res1.pvalue)

    res2 = permutation_test((inp, inp1), statistic, vectorized=False, permutation_type='samples',
                            n_resamples=1000, alternative='two-sided')

    print(res2.pvalue)

    res3 = permutation_test((out, out1), statistic, vectorized=False, permutation_type='samples',
                            n_resamples=1000, alternative='two-sided')

    print(res3.pvalue)
    res4 = permutation_test((em, em1), statistic, vectorized=False, permutation_type='samples',
                            n_resamples=1000, alternative='two-sided')
    print(res4.pvalue)



from sklearn.manifold import TSNE



def plot_tsne():
    source = 'pdff'

    n_clusters = 4
    if source == 'int':
        X, x_dist, y, names = np.load('./steato_extra/rocs/mama_boostdistill_first/ext3/feats.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/ext3/distfeats.npy'), np.load(
            './steato_extra/internal_test/labels.npy'), np.load('./steato_extra/internal_test/names.npy')
        # X, x_dist, y, names = np.load('./steato_extra/rocs/hybrid_biocatDist_boost_models/zheyi/feats.npy'), np.load(
        #     './steato_extra/rocs/hybrid_biocatDist_boost_models/zheyi/distfeats.npy'), np.load(
        #     './steato_extra/rocs/hybrid_biocatDist_boost_models/zheyi/labels.npy'), np.load('./steato_extra/rocs/hybrid_biocatDist_boost_models/zheyi/names.npy')
        ###internal
        listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
        # fea, disfea, labelnew, fnamesnew = [], [], [], []
        # for ii, ix,  jj, zz in zip(X, x_dist,y,names):
        #     if zz not in listban:
        #         fea.append(ii)
        #         disfea.append(ix)
        #         labelnew.append(jj)
        #         fnamesnew.append(zz)
        fea, disfea, labelnew, fnamesnew = [], [], [], []
        for ii, ix, jj, zz in zip(X, x_dist, y, names):
            if zz not in listban:
                fea.append(ii)
                disfea.append(ix)
                labelnew.append(jj)
                fnamesnew.append(zz)
    elif source == 'ext':
        X, x_dist, y, names = np.load('./steato_extra/rocs/mama_boostdistill_first/gulou/feats.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/gulou/distfeats.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/gulou/labels.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/gulou/names.npy')
        X1, x_dist1, y1, names1 = np.load('./steato_extra/rocs/mama_boostdistill_first/zheyi/feats.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/zheyi/distfeats.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/zheyi/labels.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/zheyi/names.npy')

        fea, disfea, labelnew, fnamesnew = [], [], [], []
        listban = ['ID058', 'ID073']
        exclu = ['ID062_Series_5611.nii.gz', 'ID163_Series_8887.nii.gz', 'ID189_Series_9999.nii.gz',
                 'ID191_Series_5594.nii.gz']
        for ii, ix, jj, zz in zip(X, x_dist, y, names):
            if zz not in exclu:
                if listban[0] not in zz or listban[1] not in zz:
                    if len(zz.split('.')[0].split('_')[-1]) != 4:
                        fea.append(ii)
                        disfea.append(ix)
                        labelnew.append(jj)
                        fnamesnew.append(zz)
        for ii, ix, jj, zz in zip(X1, x_dist1, y1, names1):
            fea.append(ii)
            disfea.append(ix)
            labelnew.append(jj)
            fnamesnew.append(zz)
    else:
        X, x_dist, y, names = np.load('./steato_extra/rocs/mama_boostdistill_first/PDFF/feats.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/PDFF/distfeats.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/PDFF/labels.npy'), np.load(
            './steato_extra/rocs/mama_boostdistill_first/PDFF/names.npy')
        fea, disfea, labelnew, fnamesnew = [], [], [], []

        for ii, ix, jj, zz in zip(X, x_dist, y, names):
            fea.append(ii)
            disfea.append(ix)
            labelnew.append(jj)
            fnamesnew.append(zz)

    labelnew = np.array(labelnew, dtype='int')

    fea = np.concatenate(np.expand_dims(fea, axis=1), axis=0)
    disfea = np.concatenate(np.expand_dims(disfea, axis=1), axis=0)
    meanfeat = (fea + disfea) / 2

    perp = 15
    tsne_lr = 300

    # Step 2: Compute t-SNE embeddings
    # pca = PCA(n_components=50)
    # X_pca = pca.fit_transform(fea)
    tsne = TSNE(n_components=3, perplexity=perp, learning_rate=tsne_lr, random_state=10)
    X_embedded = tsne.fit_transform(fea)
    dist_embed = tsne.fit_transform(disfea)
    joint_embed = tsne.fit_transform(meanfeat)

    # reducer = umap.UMAP()
    # X_embedded = reducer.fit_transform(X)
    # Create a DataFrame with the t-SNE results and the labels
    # df = pd.DataFrame(X_embedded, columns=['Dimension 1', 'Dimension 2'])
    # df['Cluster'] = np.array(labelnew)

    # Step 3: Plot with seaborn
    # 3D Plotting with Matplotlib
    if source == 'pdff':
        tit = "MRI-PDFF"
    else:
        tit = "Steatosis Grades"
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(X_embedded[:, 0], X_embedded[:, 1], X_embedded[:, 2], c=labelnew, marker='o')

    handles, _ = scatter.legend_elements()
    if source == 'pdff':
        legend_labels = ['$<$5%', '5%-15%', '15%-25%', r'$\geq$25%']
    else:
        legend_labels = ['S0', 'S1', 'S2', 'S3']
    legend = ax.legend(handles, legend_labels, title=tit)
    ax.add_artist(legend)
    plt.title('Ordinal Regression Token- x$_{ord}$')
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(dist_embed[:, 0], dist_embed[:, 1], dist_embed[:, 2], c=labelnew, marker='x')
    handles, _ = scatter.legend_elements()
    legend = ax.legend(handles, legend_labels, title=tit)
    ax.add_artist(legend)
    plt.title('Curated Distllation Token- x$_{dist}$')
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    result_array = np.concatenate((X_embedded, dist_embed), axis=1)

    # scatter2 = ax.scatter(joint_embed[:, 0], joint_embed[:, 1], joint_embed[:, 2], c=labelnew, cmap='viridis', marker='*')

    xa, ya, za = (X_embedded[:, 0] + dist_embed[:, 0]) / 2, (X_embedded[:, 1] + dist_embed[:, 1]) / 2, (
                X_embedded[:, 2] + dist_embed[:, 2]) / 2
    scatter = ax.scatter(xa, ya, za, c=labelnew, cmap='viridis',
                         marker='*')
    result_array = np.concatenate((result_array, (X_embedded + dist_embed) / 2), axis=1)
    result_array = np.concatenate((result_array, np.expand_dims(labelnew, 1)), axis=1)
    newdf = pd.DataFrame(result_array)
    newdf.to_excel('fs6.xlsx')
    handles, _ = scatter.legend_elements()
    legend = ax.legend(handles, legend_labels, title=tit)
    ax.add_artist(legend)
    plt.title(r'Joint Representation- $\frac{1}{2}$(x$_{ord}$+x$_{dist}$)')

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(joint_embed[:, 0], joint_embed[:, 1], joint_embed[:, 2], c=labelnew, cmap='viridis',
                         marker='*')

    handles, _ = scatter.legend_elements()
    legend = ax.legend(handles, legend_labels, title=tit)
    ax.add_artist(legend)
    plt.title('3D t-SNE visualization')

    plt.show()



def risk_stratify_cap():
    df1 = pd.read_excel('bioclinical_feat.xlsx', sheet_name='bioclifeat')
    df2 = pd.read_excel('shengjing_clinical_longitudinal.xlsx')
    df3 = pd.read_excel('US_血液.xlsx', sheet_name='US+血液')
    df4 = pd.read_excel('shengjing_all_data.xlsx')

    ids = df3['No'].tolist()
    patgt = []
    caps = []
    fib4s = []
    lsms = []
    for pid in ids:
        if pid != 1310:
            hgt = df4[df4['anonymize_ID'] == pid]['S分级']
            cap = df3[df3['No'] == pid]['CAP']
            fib4 = df3[df3['No'] == pid]['FIB-4']
            lsm = df3[df3['No'] == pid]['LSM']
            patgt.append(hgt.values[0])
            caps.append(cap.values[0])
            fib4s.append(fib4.values[0])
            lsms.append(lsm.values[0])

    #################
    ##lohi rish GT###
    lowrisk = ['S0', 'S0-1', 'S1', 'S1-2', 'S2', 'S2-3']
    midhighrisk = ['S3', 'S3-4', 'S4']
    lo, hi = {}, {}
    for k, v in zip(ids, patgt):
        if v in lowrisk:
            lo[k] = 0
        else:
            hi[k] = 1

    co, uni = np.unique(patgt, return_counts=True)

    nonsteato, steato, fibhi, fiblo, lsmlo, lsmhi = {}, {}, {}, {}, {}, {}
    for k, v, j, i in zip(ids, caps, fib4s, lsms):
        if v >= 288:
            steato[k] = v
            if j >= 1.3:
                fibhi[k] = j
                if i < 8:
                    lsmlo[k] = i
                else:
                    lsmhi[k] = i

            else:
                fiblo[k] = j
        else:
            nonsteato[k] = v

    ##################
    pred_neg = set(nonsteato.keys()) | set(fiblo.keys()) | set(lsmlo.keys())

    TN, TP, FN, FP = [], [], [], []
    for k, v in lsmhi.items():
        if k in hi:
            TP.append(k)
        else:
            FP.append(k)
    for k in list(pred_neg):
        if k in lo:
            TN.append(k)
        else:
            FN.append(k)
    print(len(TP), len(FP), len(TN), len(FN))
    #######################
    ###connection coutns###
    #######################
    capexTN, capexFN = [], []
    for i in nonsteato.keys():
        if i in TN:
            capexTN.append(i)
        if i in FN:
            capexFN.append(i)
    fibexTN, fibexFN = [], []
    for i in fiblo.keys():
        if i in TN:
            fibexTN.append(i)
        if i in FN:
            fibexFN.append(i)

    lsmexTN, lsmexFN = [], []
    for i in lsmlo.keys():
        if i in TN:
            lsmexTN.append(i)
        if i in FN:
            lsmexFN.append(i)

    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=30,
            line=dict(color="black", width=0.5),
            label=["S0", "S1", "S2", "S3", "NC", "CC", "DC"],
            # label=["capex", "capin", "fibex", "fibin", "lsmex", "lsmin", "TN", "FN", "FP", "TP"],
            color=["blue", "magenta", "cyan", "yellow", "green", "red", "pink"]
            # color=["blue", "orange", "blue", "red", "blue", "blue", "red","red", "red","red"]
        ),
        link=dict(
            source=[0, 1, 0, 1, 2, 3, 0, 1, 2, 3],  # indices correspond to labels, eg A1, A2, A1, B1, ...
            target=[4, 4, 5, 5, 5, 5, 6, 6, 6, 6],
            value=[109, 125, 8, 18, 12, 10, 5, 3, 3, 9]
            # source = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],  # indices correspond to labels, eg A1, A2, A1, B1, ...
            # target = [6, 7, 2, 3, 6, 7, 4, 5, 6, 7, 8, 9],
            # value = [len(capexTN), len(capexFN), len(fiblo), len(fibhi), len(fibexTN), len(fibexFN), len(lsmlo), len(lsmhi), len(lsmexTN), len(lsmexFN) ,len(FP), len(TP)]
        ))])

    fig.update_layout(title_text="Basic Sankey Diagram", font_size=20)
    fig.show()


def FAST(LSM, CAP, AST):
    insi = -1.65 + 1.07 * math.log(LSM) + 2.66 * math.pow(10, -8) * math.pow(CAP, 3) - 63.3 * math.pow(AST, -1)
    nomi = math.exp(insi)
    denomi = 1 + math.exp(insi)
    fast = nomi / denomi
    return fast



def diff_fn(x, y):
    return np.mean(x) - np.mean(y)



def plot_risk_barplot():
    senmoss, losen1, hisen1, npvmoss, lonpv1, hinpv1 = risk_stratify_moss(source='moss_fib_fast', maoss_thre=1.6)
    sencap, losen2, hisen2, npvcap, lonpv2, hinpv2 = risk_stratify_moss(source='cap_fib_lsm', maoss_thre=1.6)

    # pv1 = permutation_test((senmoss, sencap),
    #                       diff_fn, permutation_type='samples')
    # pv2 = permutation_test((npvmoss, npvcap),
    #                        diff_fn, permutation_type='samples')
    # #senp_value = permutation_test((senmoss, sencap))
    # import pdb
    # pdb.set_trace()
    categories = ['Sensitivity', 'Negative Predictive Value']
    initial_diagnosis_means = [np.mean(sencap), np.mean(npvcap)]
    final_diagnosis_means = [np.mean(senmoss), np.mean(npvmoss)]
    initial_diagnosis_cis = [hisen2 - losen2, hinpv2 - lonpv2]  # confidence intervals for initial diagnosis
    final_diagnosis_cis = [hisen1 - losen1, hinpv1 - lonpv1]  # confidence intervals for final diagnosis

    x = np.arange(len(categories))  # the label locations
    width = 0.35  # the width of the bars

    fig, ax = plt.subplots()
    rects1 = ax.bar(x - width / 2, initial_diagnosis_means, width, yerr=initial_diagnosis_cis,
                    label='CAP+FIB-4+LSM', color='#89CFF0', capsize=5)
    rects2 = ax.bar(x + width / 2, final_diagnosis_means, width, yerr=final_diagnosis_cis, label='MAOSS+FIB-4+FAST',
                    color='#FFB6C1', capsize=5)

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_xlabel('Categories')
    ax.set_ylabel('Value')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()

    # Function to annotate bars with their heights
    def autolabel(rects):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom')

    # Adding the data labels
    autolabel(rects1)
    autolabel(rects2)

    plt.show()


def risk_stratify_moss(source, maoss_thre, fib_thre):
    df3 = pd.read_excel('US_血液.xlsx', sheet_name='US+血液')
    df4 = pd.read_excel('shengjing_all_data.xlsx')
    probs = np.load('./steato_extra/shengjing_alldata/probs.npy')
    names = np.load('./steato_extra/shengjing_alldata/names.npy')
    probs1 = np.load('./steato_extra/shengjing_alldata_left/probs.npy')
    names1 = np.load('./steato_extra/shengjing_alldata_left/names.npy')
    probs2 = np.load('./steato_extra/shengjing_alldata_miss/probs.npy')
    names2 = np.load('./steato_extra/shengjing_alldata_miss/names.npy')
    fibprobs = np.load('./steato_extra/shengjing_alldata/all/fibprobs.npy')
    fibnames = np.load('./steato_extra/shengjing_alldata/all/names.npy')

    df = pd.read_excel('all_steatosis_patient_hu_samples.xlsx')
    allids = df['anonymize_ID'].values.tolist()
    allstea = df['histo_stage'].values.tolist()
    map = {}
    for k, v in zip(allids, allstea):
        map[k] = v
    ids = df3['No'].tolist()
    steas, agts, hgts = [], [], []
    allstea, allacti, allfib = {}, {}, {}

    for pid in ids:
        if pid != 1310:
            hgt = df4[df4['anonymize_ID'] == pid]['S分级']
            agt = df4[df4['anonymize_ID'] == pid]['G分级']
            stea = df4[df4['anonymize_ID'] == pid]['脂肪肝']
            if stea.values[0] == 1:
                if pid in map:
                    steas.append(map[pid])
                else:
                    steas.append(stea.values[0])
            else:
                steas.append(0)
            agts.append(agt.values[0])
            hgts.append(hgt.values[0])
            allstea[pid] = stea.values[0]
            allacti[pid] = agt.values[0]
            allfib[pid] = hgt.values[0]
    con, uni = np.unique(hgts, return_counts=True)
    print('fibrosis', con, uni)
    con, uni = np.unique(agts, return_counts=True)
    print('activi', con, uni)
    con, uni = np.unique(steas, return_counts=True)
    print('stea', con, uni)
    steanew, actinew, fibnew = {}, {}, {}  # convert to scale
    # toexcl=[]

    for k, v in allacti.items():

        if v == 'G0-1':
            actinew[k] = 1
        elif v == 'G1' or v == 'G1-2':
            actinew[k] = 2
        elif v == 'G2' or v == 'G2-3':
            actinew[k] = 3
        elif v == 'G3' or v == 'G2-3':
            actinew[k] = 4
        else:
            actinew[k] = 2
            # toexcl.append(k)
    for k, v in allstea.items():
        # if k not in toexcl:
        if v == 0:
            steanew[k] = 0
        elif v == 1:
            steanew[k] = 1
        elif v == 2:
            steanew[k] = 2
        else:
            steanew[k] = 3
    for k, v in allfib.items():
        # if k not in toexcl:
        if v == 'S0' or v == 'S0-1':
            fibnew[k] = 0
        elif v == 'S1' or v == 'S1-2':
            fibnew[k] = 1
        elif v == 'S2' or v == 'S2-3':
            fibnew[k] = 2
        elif v == 'S3' or v == 'S3-4':
            fibnew[k] = 3
        elif v == 'S4':
            fibnew[k] = 4

    # lowrisk = ['S0', 'S0-1', 'S1', 'S1-2', 'S2', 'S2-3']
    # # lowrisk = ['S0', 'S0-1', 'S1', 'S1-2']
    # midhighrisk = ['S2', 'S2-3', 'S3', 'S3-4', 'S4']
    lo, hi = {}, {}
    # for k, v in zip(ids, patgt):
    #     if v in lowrisk:
    #         lo[k] = 0
    #     else:
    #         hi[k] = 1

    #################
    ###>=f2 &NAS>=4##
    #################
    fibhigh = []
    for k, v in fibnew.items():
        if v >= 2:
            fibhigh.append(k)
    for k, v in fibnew.items():
        if v >= 2:
            steaacti = steanew[k] + actinew[k]
            if steaacti >= 4:
                hi[k] = 1
            else:
                lo[k] = 0
        else:
            lo[k] = 0
    #################
    ###>=f3#########
    #################

    # for k, v in fibnew.items():
    #     if v>=4:
    #         hi[k] = 1
    #     else:
    #         lo[k]=0

    # source ='moss_fib_apri'
    # source = 'cap_fib_lsm'
    # source= 'cap'
    # source= 'cap_lsm'
    # source='moss_fib'
    # source= 'lsm'
    source = source

    ids = df3['No'].tolist()
    caps = {}
    fib4s = {}
    lsms = {}
    FASTs = {}
    apris = {}
    for pid in ids:
        if pid != 1310:
            hgt = df4[df4['anonymize_ID'] == pid]['S分级']
            cap = df3[df3['No'] == pid]['CAP']
            fib4 = df3[df3['No'] == pid]['FIB-4']
            lsm = df3[df3['No'] == pid]['LSM']
            ast = df3[df3['No'] == pid]['AST']
            apri = df3[df3['No'] == pid]['APRI']
            fast = FAST(lsm, cap, ast.values[0])
            FASTs[pid] = fast
            apris[pid] = apri.values[0]
            caps[pid] = cap.values[0]
            fib4s[pid] = fib4.values[0]
            lsms[pid] = lsm.values[0]

    patstea = {}
    fibstea = {}
    for i, na in zip(probs, names):
        pid = int(na.split('_')[1])
        if pid in ids:
            patstea[pid] = sum(i)
    for i, na in zip(probs1, names1):
        pid = int(na.split('_')[1])
        if pid in ids:
            patstea[pid] = sum(i)
    for i, na in zip(probs2, names2):
        pid = int(na.split('_')[1])
        if pid in ids:
            patstea[pid] = sum(i)

    for i, na in zip(fibprobs, fibnames):
        pid = int(na.split('_')[1])
        if pid in ids:
            fibstea[pid] = sum(i)

        #################
        ##lohi rish GT###

    if source == 'moss_fib_fast':

        steps, npvs, ppvs, specs, senss = [], [], [], [], []
        # for step in np.arange(0.1,3.7,0.1):
        # print(step)
        step = maoss_thre
        hiris, loris, fibh, fibl, fasth, fastl = [], [], [], [], [], []
        n1, n2, n3, n4, n5, n6 = [], [], [], [], [], []

        for k, v in patstea.items():
            fibscore = fibstea[k]
            # if v+fibscore >= 2.8:
            if v >= step or fibscore >= fib_thre:
                hiris.append(k)
            else:
                loris.append(k)
        print(len(hiris) / 1192, len(loris) / 1192)

        print(len(hiris), len(loris))
        for k in hiris:
            if k in hi:
                n1.append(k)
        for k in loris:
            if k in hi:
                n2.append(k)

        # for i in hiris:
        #     if fib4s[i]>=1.3 and FASTs[i]>=0.35 :
        #         fibh.append(i)
        #     else:
        #         fibl.append(i)
        hrisk = []
        for i in hiris:
            if fib4s[i] >= 1.3 and fib4s[i] <= 2.67:
                fibh.append(i)
            elif fib4s[i] > 2.67:
                hrisk.append(i)
            else:
                fibl.append(i)
        print(len(hrisk), len(fibh), len(fibl))
        for i in fibh:
            if FASTs[i] >= 0.35:
                fasth.append(i)
            else:
                fastl.append(i)
        print(len(fasth))

        for k in fibh:
            if k in hi:
                n3.append(k)
        for k in fibl:
            if k in hi:
                n4.append(k)

        for k in fasth + hrisk:
            if k in hi:
                n5.append(k)
        # print(len(n5))
        for k in fastl:
            if k in hi:
                n6.append(k)
        # print(len(n6))
        # lsmh, lsml= [],[]
        # for i in fith:
        #     if lsms[i]>=8:
        #         lsmh.append(i)
        #     else:
        #         lsml.append(i)

        # TN, TP, FN, FP = [], [], [], []
        # for i in fasth:
        #     if i in hi:
        #         TP.append(i)
        #     else:
        #         FP.append(i)
        pred_pos = []
        for i in fasth + hrisk:
            pred_pos.append(i)
        pred_neg = loris + fibl + fastl
        print(len(pred_neg))

        gts, preds = [], []
        for pid in ids:
            if pid in hi:
                gts.append(1)
            elif pid in lo:
                gts.append(0)
            if pid in pred_pos:
                preds.append(1)
            elif pid in pred_neg:
                preds.append(0)
        tn, fp, fn, tp = metrics.confusion_matrix(np.array(gts), np.array(preds)).ravel()
        print('TN', tn, 'FP', fp, 'FN', fn, 'TP', tp)
        lowspec, highspec, resspec = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_specificity, iterations=1000, ci=95)
        print('SPEC:', np.mean(resspec), lowspec, highspec, tn, '/', tn + fp)
        lowsen, highsen, ressen = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_sensitivity,
                                                                iterations=1000, ci=95)
        print('SEN:', np.mean(ressen), lowsen, highsen, tp, '/', tp + fn)

        lowfpr, highfpr, resfpr = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_fpr,
                                                                iterations=1000, ci=95)
        print('FPR:', np.mean(resfpr), lowfpr, highfpr, fp, '/', fp + tn)

        lowfnr, highfnr, resfnr = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_fnr,
                                                                iterations=1000, ci=95)
        print('FNR:', np.mean(resfnr), lowfnr, highfnr, fn, '/', fn + tp)
        lowppv, highppv, resppv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_ppv,
                                                                iterations=1000, ci=95)
        print('PPV:', np.mean(resppv), lowppv, highppv, tp, '/', tp + fp)
        lownpv, highnpv, resnpv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_npv,
                                                                iterations=1000, ci=95)
        print('NPV:', np.mean(resnpv), lownpv, highnpv, tn, '/', tn + fn)
        lowacc, highacc, resacc = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_accuracy,
                                                                iterations=1000, ci=95)
        print('Accuracy:', np.mean(resacc), lowacc, highacc, tn + tp, '/', tn + tp + fn + fp)
        lowbacc, highbacc, resbacc = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_balanced_accuracy, iterations=1000, ci=95)
        print('BACC:', np.mean(resbacc), lowbacc, highbacc)
        lowf1, highf1, resf1 = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_f1,
                                                             iterations=1000, ci=95)
        print('F1:', np.mean(resf1), lowf1, highf1)

    elif source == 'moss_fib_apri':

        steps, npvs, ppvs, specs, senss = [], [], [], [], []
        # for step in np.arange(0.1,3.7,0.1):
        # print(step)
        step = maoss_thre
        hiris, loris, fibh, fibl, aprih, april = [], [], [], [], [], []
        n1, n2, n3, n4, n5, n6 = 0, 0, 0, 0, 0, 0

        for k, v in patstea.items():
            if v >= step:
                hiris.append(k)

            else:
                loris.append(k)
        print(len(hiris), len(loris))
        # for k in hiris:
        #     if k in hi:
        #         n1+=1
        # for k in loris:
        #     if k in hi:
        #         n2+=1

        # for i in hiris:
        #     if fib4s[i]>=1.3 and FASTs[i]>=0.35 :
        #         fibh.append(i)
        #     else:
        #         fibl.append(i)
        hrisk = []
        for i in hiris:
            if fib4s[i] >= 1.3 and fib4s[i] <= 2.67:
                fibh.append(i)
            elif fib4s[i] > 2.67:
                hrisk.append(i)
            else:
                fibl.append(i)
        print(len(fibh), len(fibl))

        for i in fibh:

            if apris[i] >= 0.5:
                aprih.append(i)
            else:
                april.append(i)

        # for k in fibh:
        #     if k in hi:
        #         n3+=1
        # for k in fibl:
        #     if k in hi:
        #         n4+=1
        # print(n1,n2,n3,n4)

        # for k in aprih:
        #     if k in hi:
        #         n5.append(k)
        # for k in april:
        #     if k in hi:
        #         n6.append(k)
        # lsmh, lsml= [],[]
        # for i in fith:
        #     if lsms[i]>=8:
        #         lsmh.append(i)
        #     else:
        #         lsml.append(i)
        pred_pos = []
        for i in aprih + hrisk:
            pred_pos.append(i)

        TN, TP, FN, FP = [], [], [], []
        for i in aprih:
            if i in hi:
                TP.append(i)
            else:
                FP.append(i)
        pred_neg = loris + fibl + april

        gts, preds = [], []
        for pid in ids:
            if pid in hi:
                gts.append(1)
            elif pid in lo:
                gts.append(0)
            if pid in pred_pos:
                preds.append(1)
            elif pid in pred_neg:
                preds.append(0)
        tn, fp, fn, tp = metrics.confusion_matrix(np.array(gts), np.array(preds)).ravel()
        print('TN', tn, 'FP', fp, 'FN', fn, 'TP', tp)

        lowspec, highspec, resspec = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_specificity, iterations=1000, ci=95)
        print('SPEC:', np.mean(resspec), lowspec, highspec, tn, '/', fp + tn)
        lowsen, highsen, ressen = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_sensitivity,
                                                                iterations=1000, ci=95)
        print('SEN:', np.mean(ressen), lowsen, highsen, tp, '/', tp + fn)
        lowfpr, highfpr, resfpr = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_fpr,
                                                                iterations=1000, ci=95)

        print('FPR:', np.mean(resfpr), lowfpr, highfpr, fp, '/', fp + tn)
        lowppv, highppv, resppv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_ppv,
                                                                iterations=1000, ci=95)
        print('PPV:', np.mean(resppv), lowppv, highppv, tp, '/', tp + fp)
        lownpv, highnpv, resnpv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_npv,
                                                                iterations=1000, ci=95)
        print('NPV:', np.mean(resnpv), lownpv, highnpv, tn, '/', tn + fn)
        lowacc, highacc, resacc = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_accuracy,
                                                                iterations=1000, ci=95)
        print('Accuracy:', np.mean(resacc), lowacc, highacc, tn + tp, '/', tn + tp + fn + fp)
        lowbacc, highbacc, resbacc = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_balanced_accuracy, iterations=1000, ci=95)
        print('BACC:', np.mean(resbacc), lowbacc, highbacc)
        lowf1, highf1, resf1 = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_f1,
                                                             iterations=1000, ci=95)
        print('F1:', np.mean(resf1), lowf1, highf1)



    elif source == 'cap_fib_lsm':

        steps, npvs, ppvs, specs, senss = [], [], [], [], []
        caps = [item for item in caps.values()]
        fib4s = [item for item in fib4s.values()]
        lsms = [item for item in lsms.values()]
        nonsteato, steato, fibhi, fiblo, lsmlo, lsmhi = {}, {}, {}, {}, {}, {}
        n1, n2, n3, n4, n5, n6, n7 = 0, 0, 0, 0, 0, 0, 0

        ###########
        ##fib->te##
        ###########
        for k, v, j, i in zip(ids, caps, fib4s, lsms):
            if v >= 275:
                steato[k] = v
                n1 += 1
                if j > 2.67:
                    lsmhi[k] = j
                    n3 += 1
                else:
                    if j >= 1.3:
                        if k not in fibhi:
                            fibhi[k] = j
                            n4 += 1
                        if i < 8:
                            lsmlo[k] = i
                            n7 += 1
                        else:
                            n6 += 1
                            lsmhi[k] = i

                    else:
                        n5 += 1
                        fiblo[k] = j
            else:
                n2 += 1
                nonsteato[k] = v
        # pred_pos=[]
        # for i in lsmhi.keys():
        #     pred_pos.append(i)
        pred_pos = set(lsmhi.keys())
        ###########
        ##te->fib##
        ###########

        # for k, v, j, i in zip(ids, caps, fib4s, lsms):
        #     if v >= 275:
        #         steato[k] = v
        #         if i >= 8:
        #             lsmhi[k] = i
        #             if j >= 1.3:
        #                 fibhi[k] = j
        #             else:
        #                 fiblo[k] = j
        #         else:
        #             lsmlo[k] = i
        #     else:
        #          nonsteato[k] = v

        ##################
        pred_neg = set(nonsteato.keys()) | set(fiblo.keys()) | set(lsmlo.keys())

        gts, preds = [], []
        for pid in ids:
            if pid in hi:
                gts.append(1)
            elif pid in lo:
                gts.append(0)
            if pid in pred_pos:
                preds.append(1)
            elif pid in pred_neg:
                preds.append(0)

        corr_neg = []
        for i in pred_neg:
            if i in lo:
                corr_neg.append(i)

        tn, fp, fn, tp = metrics.confusion_matrix(np.array(gts), np.array(preds)).ravel()
        print('TN', tn, 'FP', fp, 'FN', fn, 'TP', tp)
        lowspec, highspec, resspec = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_specificity, iterations=1000, ci=95)
        print('SPEC:', np.mean(resspec), lowspec, highspec, tn, '/', fp + tn)
        lowsen, highsen, ressen = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_sensitivity,
                                                                iterations=1000, ci=95)
        print('SEN:', np.mean(ressen), lowsen, highsen, tp, '/', tp + fn)

        lowfpr, highfpr, resfpr = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_fpr,
                                                                iterations=1000, ci=95)
        print('FPR:', np.mean(resfpr), lowfpr, highfpr, fp, '/', fp + tn)
        lowppv, highppv, resppv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_ppv,
                                                                iterations=1000, ci=95)
        print('PPV:', np.mean(resppv), lowppv, highppv, tp, '/', tp + fp)
        lownpv, highnpv, resnpv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_npv,
                                                                iterations=1000, ci=95)
        print('NPV:', np.mean(resnpv), lownpv, highnpv, tn, '/', tn + fn)
        lowacc, highacc, resacc = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_accuracy,
                                                                iterations=1000, ci=95)
        print('Accuracy:', np.mean(resacc), lowacc, highacc, tn + tp, '/', tn + tp + fn + fp)
        lowbacc, highbacc, resbacc = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_balanced_accuracy, iterations=1000, ci=95)
        print('BACC:', np.mean(resbacc), lowbacc, highbacc)
        lowf1, highf1, resf1 = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_f1,
                                                             iterations=1000, ci=95)
        print('F1:', np.mean(resf1), lowf1, highf1)

        # for step in np.arange(100, 376, 5):
        #     print(step)
        #     nonsteato, steato, fibhi, fiblo, lsmlo, lsmhi = {}, {}, {}, {}, {}, {}
        #     for k, v, j, i in zip(ids, caps, fib4s, lsms):
        #         if v >= step:
        #             steato[k] = v
        #             if j >= 1.3:
        #                 fibhi[k] = j
        #                 if i < 8:
        #                     lsmlo[k] = i
        #                 else:
        #                     lsmhi[k] = i
        #
        #             else:
        #                 fiblo[k] = j
        #         else:
        #             nonsteato[k] = v
        #
        #     ##################
        #     pred_neg = set(nonsteato.keys()) | set(fiblo.keys()) | set(lsmlo.keys())
        #
        #     TN, TP, FN, FP = [], [], [], []
        #     for k, v in lsmhi.items():
        #         if k in hi:
        #             TP.append(k)
        #         else:
        #             FP.append(k)
        #     for k in list(pred_neg):
        #         if k in lo:
        #             TN.append(k)
        #         else:
        #             FN.append(k)
        #     print(len(TP), len(FP), len(TN), len(FN))
        #     spec = len(TN) / (len(TN) + len(FP))
        #     sens = len(TP) / (len(TP) + len(FN))
        #     PPV = len(TP) / (len(TP) + len(FP))
        #     NPV = len(TN) / (len(TN) + len(FN))
        #     steps.append(step)
        #     ppvs.append(PPV)
        #     npvs.append(NPV)
        #     specs.append(spec)
        #     senss.append(sens)

    elif source == 'cap_fib':

        steps, npvs, ppvs, specs, senss = [], [], [], [], []
        caps = [item for item in caps.values()]
        fib4s = [item for item in fib4s.values()]
        lsms = [item for item in lsms.values()]
        nonsteato, steato, fibhi, fiblo, lsmlo, lsmhi = {}, {}, {}, {}, {}, {}
        n1, n2, n3, n4, n5, n6 = [], [], [], [], [], []

        ###########
        ##fib->te##
        ###########
        for k, v, j, i in zip(ids, caps, fib4s, lsms):
            if v >= 275:
                steato[k] = v
                if j >= 1.3:
                    fibhi[k] = j

                else:
                    fiblo[k] = j
            else:
                nonsteato[k] = v
        pred_pos = []
        for i in fibhi.keys():
            pred_pos.append(i)
        ###########
        ##te->fib##
        ###########

        # for k, v, j, i in zip(ids, caps, fib4s, lsms):
        #     if v >= 275:
        #         steato[k] = v
        #         if i >= 8:
        #             lsmhi[k] = i
        #             if j >= 1.3:
        #                 fibhi[k] = j
        #             else:
        #                 fiblo[k] = j
        #         else:
        #             lsmlo[k] = i
        #     else:
        #          nonsteato[k] = v

        ##################
        pred_neg = set(nonsteato.keys()) | set(fiblo.keys())
        gts, preds = [], []
        for pid in ids:
            if pid in hi:
                gts.append(1)
            elif pid in lo:
                gts.append(0)
            if pid in pred_pos:
                preds.append(1)
            elif pid in pred_neg:
                preds.append(0)

        corr_neg = []
        for i in pred_neg:
            if i in lo:
                corr_neg.append(i)

        for k in nonsteato.keys():
            if k in hi:
                n1.append(k)
        for k in steato.keys():
            if k in hi:
                n2.append(k)
        for k in fibhi.keys():
            if k in hi:
                n3.append(k)
        for k in fiblo.keys():
            if k in hi:
                n4.append(k)
        for k in lsmhi.keys():
            if k in hi:
                n5.append(k)
        for k in lsmlo.keys():
            if k in hi:
                n6.append(k)
        tn, fp, fn, tp = metrics.confusion_matrix(np.array(gts), np.array(preds)).ravel()
        print('TN', tn, 'FP', fp, 'FN', fn, 'TP', tp)
        lowspec, highspec, resspec = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_specificity, iterations=1000, ci=95)
        print('SPEC:', np.mean(resspec), lowspec, highspec, tn, '/', fp + tn)
        lowsen, highsen, ressen = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_sensitivity,
                                                                iterations=1000, ci=95)
        print('SEN:', np.mean(ressen), lowsen, highsen, tp, '/', tp + fn)

        lowfpr, highfpr, resfpr = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_fpr,
                                                                iterations=1000, ci=95)
        print('FPR:', np.mean(resfpr), lowfpr, highfpr, fp, '/', fp + tn)
        lowppv, highppv, resppv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_ppv,
                                                                iterations=1000, ci=95)
        print('PPV:', np.mean(resppv), lowppv, highppv, tp, '/', tp + fp)
        lownpv, highnpv, resnpv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_npv,
                                                                iterations=1000, ci=95)
        print('NPV:', np.mean(resnpv), lownpv, highnpv, tn, '/', tn + fn)
        lowacc, highacc, resacc = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_accuracy,
                                                                iterations=1000, ci=95)
        print('Accuracy:', np.mean(resacc), lowacc, highacc, tn + tp, '/', tn + tp + fn + fp)
        lowbacc, highbacc, resbacc = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_balanced_accuracy, iterations=1000, ci=95)
        print('BACC:', np.mean(resbacc), lowbacc, highbacc)
        lowf1, highf1, resf1 = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_f1,
                                                             iterations=1000, ci=95)
        print('F1:', np.mean(resf1), lowf1, highf1)


    elif source == 'cap':

        steps, npvs, ppvs, specs, senss = [], [], [], [], []
        caps = [item for item in caps.values()]
        nonsteato, steato = {}, {}
        for k, v in zip(ids, caps):
            if v >= 275:
                steato[k] = v
            else:
                nonsteato[k] = v
        pred_pos = []
        for i in steato.keys():
            pred_pos.append(i)

        ##################
        pred_neg = set(nonsteato.keys())
        gts, preds = [], []
        for pid in ids:
            if pid in hi:
                gts.append(1)
            elif pid in lo:
                gts.append(0)
            if pid in pred_pos:
                preds.append(1)
            elif pid in pred_neg:
                preds.append(0)

        tn, fp, fn, tp = metrics.confusion_matrix(np.array(gts), np.array(preds)).ravel()
        print('TN', tn, 'FP', fp, 'FN', fn, 'TP', tp)
        lowspec, highspec, resspec = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_specificity, iterations=1000, ci=95)
        print('SPEC:', np.mean(resspec), lowspec, highspec, tn, '/', tn + fp)
        lowsen, highsen, ressen = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_sensitivity,
                                                                iterations=1000, ci=95)
        print('SEN:', np.mean(ressen), lowsen, highsen, tp, '/', tp + fn)

        lowfpr, highfpr, resfpr = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_fpr,
                                                                iterations=1000, ci=95)
        print('FPR:', np.mean(resfpr), lowfpr, highfpr, fp, '/', fp + tn)
        lowppv, highppv, resppv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_ppv,
                                                                iterations=1000, ci=95)
        print('PPV:', np.mean(resppv), lowppv, highppv, tp, '/', tp + fp)
        lownpv, highnpv, resnpv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_npv,
                                                                iterations=1000, ci=95)
        print('NPV:', np.mean(resnpv), lownpv, highnpv, tn, '/', tn + fn)
        lowacc, highacc, resacc = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_accuracy,
                                                                iterations=1000, ci=95)
        print('Accuracy:', np.mean(resacc), lowacc, highacc, tn + tp, '/', tn + tp + fn + fp)
        lowbacc, highbacc, resbacc = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_balanced_accuracy, iterations=1000, ci=95)
        print('BACC:', np.mean(resbacc), lowbacc, highbacc)
        lowf1, highf1, resf1 = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_f1,
                                                             iterations=1000, ci=95)
        print('F1:', np.mean(resf1), lowf1, highf1)

    elif source == 'fast':
        ppvs, npvs, steps = [], [], []
        for step in np.arange(0.1, 3.7, 0.1):
            print(step)
            hiris, loris = [], []
            for k, v in patstea.items():
                if v >= step:
                    hiris.append(k)
                else:
                    loris.append(k)
            fasth, fastl = [], []
            for i in hiris:
                if FASTs[i] > 0.35 and fib4s[i] >= 1.3 and lsms[i] > 8:
                    fasth.append(i)
                else:
                    fastl.append(i)

            TN, TP, FN, FP = [], [], [], []
            for i in fasth:
                if i in hi:
                    TP.append(i)
                else:
                    FP.append(i)
            pred_neg = loris + fastl
            for k in list(pred_neg):
                if k in lo:
                    TN.append(k)
                else:
                    FN.append(k)
            print(len(TP), len(FP), len(TN), len(FN))
            spec = len(TN) / (len(TN) + len(FP))
            sens = len(TP) / (len(TP) + len(FN))
            PPV = len(TP) / (len(TP) + len(FP))
            NPV = len(TN) / (len(TN) + len(FN))
            steps.append(step)
            ppvs.append(PPV)
            npvs.append(NPV)
            import pdb
            pdb.set_trace()
    elif source == 'cap_lsm':

        steps, npvs, ppvs, specs, senss = [], [], [], [], []
        caps = [item for item in caps.values()]
        lsms = [item for item in lsms.values()]
        nonsteato, steato, lsmlo, lsmhi = {}, {}, {}, {}

        for k, v, i in zip(ids, caps, lsms):
            if v >= 275:
                steato[k] = v
                if i >= 8:
                    lsmhi[k] = i
                else:
                    lsmlo[k] = i
            else:
                nonsteato[k] = v

        ##################
        pred_neg = set(nonsteato.keys()) | set(lsmlo.keys())

        TN, TP, FN, FP = [], [], [], []
        for k, v in lsmhi.items():
            if k in hi:
                TP.append(k)
            else:
                FP.append(k)
        for k in list(pred_neg):
            if k in lo:
                TN.append(k)
            else:
                FN.append(k)
        FNR = len(FN) / (len(TN) + len(FN))
        NPV = len(TN) / (len(TN) + len(FN))
        PPV = len(TP) / (len(TP) + len(FP))
        FPR = len(FP) / (len(TP) + len(FP))
        SEN = len(TP) / (len(TP) + len(FN))
        SPEC = len(TN) / (len(TN) + len(FP))
        ACC = (len(TN) + len(TP)) / (len(TN) + len(FP) + len(FN) + len(TP))

        print(len(TP), len(FP), len(TN), len(FN))
        print("FNR:", FNR, "NPV", NPV, "PPV", PPV, "FPR", FPR, "SEN", SEN, "SPEC", SPEC, "ACC", ACC)
        import pdb
        pdb.set_trace()
    elif source == 'moss':

        steps, npvs, ppvs, specs, senss = [], [], [], [], []
        # for step in np.arange(0.1,3.7,0.1):
        # print(step)
        step = maoss_thre
        hiris, loris = [], []

        for k, v in patstea.items():
            fibscore = fibstea[k]
            # if v+fibscore >= 2.8:
            if v >= step or fibscore >= fib_thre:
                hiris.append(k)
            else:
                loris.append(k)

        # TN, TP, FN, FP = [], [], [], []
        # for i in hiris:
        #     if i in hi:
        #         TP.append(i)
        #     else:
        #         FP.append(i)
        pred_pos = hiris
        pred_neg = loris
        gts, preds = [], []
        for pid in ids:
            if pid in hi:
                gts.append(1)
            elif pid in lo:
                gts.append(0)
            if pid in pred_pos:
                preds.append(1)
            elif pid in pred_neg:
                preds.append(0)

        tn, fp, fn, tp = metrics.confusion_matrix(np.array(gts), np.array(preds)).ravel()
        print(tn, fp, fn, tp)

        lowspec, highspec, resspec = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_specificity, iterations=1000, ci=95)
        print('SPEC:', np.mean(resspec), lowspec, highspec, tn, '/', fp + tn)
        lowsen, highsen, ressen = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_sensitivity,
                                                                iterations=1000, ci=95)
        print('SEN:', np.mean(ressen), lowsen, highsen, tp, '/', tp + fn)
        lowfpr, highfpr, resfpr = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_fpr,
                                                                iterations=1000, ci=95)

        print('FPR:', np.mean(resfpr), lowfpr, highfpr, fp, '/', fp + tn)
        lowppv, highppv, resppv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_ppv,
                                                                iterations=1000, ci=95)
        print('PPV:', np.mean(resppv), lowppv, highppv, tp, '/', tp + fp)
        lownpv, highnpv, resnpv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_npv,
                                                                iterations=1000, ci=95)
        print('NPV:', np.mean(resnpv), lownpv, highnpv, tn, '/', tn + fn)
        lowacc, highacc, resacc = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_accuracy,
                                                                iterations=1000, ci=95)
        print('Accuracy:', np.mean(resacc), lowacc, highacc, tn + tp, '/', tn + tp + fp + fn)
        lowbacc, highbacc, resbacc = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_balanced_accuracy, iterations=1000, ci=95)
        print('BACC:', np.mean(resbacc), lowbacc, highbacc)
        lowf1, highf1, resf1 = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_f1,
                                                             iterations=1000, ci=95)
        print('F1:', np.mean(resf1), lowf1, highf1)

    elif source == 'moss_fib':

        steps, npvs, ppvs, specs, senss = [], [], [], [], []
        # for step in np.arange(0.1,3.7,0.1):
        # print(step)
        step = maoss_thre
        hiris, loris, fibh, fibl, aprih, april = [], [], [], [], [], []

        for k, v in patstea.items():
            fibscore = fibstea[k]
            # if v+fibscore >= 2.8:
            if v >= step or fibscore >= fib_thre:
                hiris.append(k)
            else:
                loris.append(k)

        for i in hiris:
            if fib4s[i] >= 1.3:
                fibh.append(i)
            else:
                fibl.append(i)

        TN, TP, FN, FP = [], [], [], []
        for i in fibh:
            if i in hi:
                TP.append(i)
            else:
                FP.append(i)
        pred_neg = loris + fibl

        gts, preds = [], []
        for pid in ids:
            if pid in hi:
                gts.append(1)
            elif pid in lo:
                gts.append(0)
            if pid in fibh:
                preds.append(1)
            elif pid in pred_neg:
                preds.append(0)

        # for k in list(pred_neg):
        #     if k in lo:
        #         TN.append(k)
        #     else:
        #         FN.append(k)

        tn, fp, fn, tp = metrics.confusion_matrix(np.array(gts), np.array(preds)).ravel()
        print(tn, fp, fn, tp)

        lowspec, highspec, resspec = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_specificity, iterations=1000, ci=95)
        print('SPEC:', np.mean(resspec), lowspec, highspec, tn, '/', fp + tn)
        lowsen, highsen, ressen = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_sensitivity,
                                                                iterations=1000, ci=95)
        print('SEN:', np.mean(ressen), lowsen, highsen, tp, '/', tp + fn)
        lowfpr, highfpr, resfpr = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_fpr,
                                                                iterations=1000, ci=95)

        print('FPR:', np.mean(resfpr), lowfpr, highfpr, fp, '/', fp + tn)
        lowppv, highppv, resppv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_ppv,
                                                                iterations=1000, ci=95)
        print('PPV:', np.mean(resppv), lowppv, highppv, tp, '/', tp + fp)
        lownpv, highnpv, resnpv = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_npv,
                                                                iterations=1000, ci=95)
        print('NPV:', np.mean(resnpv), lownpv, highnpv, tn, '/', tn + fn)
        lowacc, highacc, resacc = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_accuracy,
                                                                iterations=1000, ci=95)
        print('Accuracy:', np.mean(resacc), lowacc, highacc, tn + tp, '/', tn + tp + fp + fn)
        lowbacc, highbacc, resbacc = bootstrap_confidence_interval(np.array(gts), np.array(preds),
                                                                   calculate_balanced_accuracy, iterations=1000, ci=95)
        print('BACC:', np.mean(resbacc), lowbacc, highbacc)
        lowf1, highf1, resf1 = bootstrap_confidence_interval(np.array(gts), np.array(preds), calculate_f1,
                                                             iterations=1000, ci=95)
        print('F1:', np.mean(resf1), lowf1, highf1)
        # FNR = len(FN) / (len(TN) + len(FN))
        # NPV = len(TN) / (len(TN) + len(FN))
        # PPV = len(TP) / (len(TP) + len(FP))
        # FPR = len(FP) / (len(TP) + len(FP))
        # SEN = len(TP) / (len(TP) + len(FN))
        # SPEC = len(TN) / (len(TN) + len(FP))
        # ACC = (len(TN) + len(TP)) / (len(TN) + len(FP) + len(FN) + len(TP))
        #
        # print(len(TP), len(FP), len(TN), len(FN))
        # print("FNR:",FNR, "NPV", NPV, "PPV", PPV, "FPR", FPR, "SEN", SEN, "SPEC", SPEC, "ACC", ACC)
        #
        # print(len(TP),len(FP),len(TN),len(FN))
    elif source == 'lsm':

        steps, npvs, ppvs, specs, senss = [], [], [], [], []
        lsms = [item for item in lsms.values()]
        nonsteato, steato = {}, {}
        for k, v in zip(ids, lsms):

            if v >= 8:
                steato[k] = v
            else:
                nonsteato[k] = v

        ##################
        pred_neg = set(nonsteato.keys())

        TN, TP, FN, FP = [], [], [], []
        for k, v in steato.items():
            if k in hi:
                TP.append(k)
            else:
                FP.append(k)
        for k in list(pred_neg):
            if k in lo:
                TN.append(k)
            else:
                FN.append(k)
        FNR = len(FN) / (len(TN) + len(FN))
        NPV = len(TN) / (len(TN) + len(FN))
        PPV = len(TP) / (len(TP) + len(FP))
        FPR = len(FP) / (len(TP) + len(FP))
        SEN = len(TP) / (len(TP) + len(FN))
        SPEC = len(TN) / (len(TN) + len(FP))
        ACC = (len(TN) + len(TP)) / (len(TN) + len(FP) + len(FN) + len(TP))

        print(len(TP), len(FP), len(TN), len(FN))
        print("FNR:", FNR, "NPV", NPV, "PPV", PPV, "FPR", FPR, "SEN", SEN, "SPEC", SPEC, "ACC", ACC)

    return ressen, lowsen, highsen, resnpv, lownpv, highnpv



# 定义一个函数来计算中位数及其95%的置信区间
def median_ci(series, confidence=0.95):
    n = len(series)
    median = np.median(series)
    se = stats.sem(series)
    h = se * stats.t.ppf((1 + confidence) / 2., n - 1)
    ci_lower = median - h
    ci_upper = median + h
    return median, ci_lower, ci_upper



def comparison_exp(source='', modelna=None, lev=None):
    input_dir = './steato_extra/rocs'
    npy_files = glob.glob(os.path.join(input_dir, '*.npy'))
    intercol = ['mama', 'deep', 'bio']
    tar_ind = [[0, 1], [2, 3], [4, 5]]
    interncol, extcol, extcol1 = {}, {}, {}
    for na in npy_files:
        if 'sum' in na:
            model = na.split('|')[0].split('/')[-1]
            res = np.load(na)
            if 'ext3' in na:
                interncol[model] = res
            elif 'gulou' in na:
                extcol[model] = res
            else:
                extcol1[model] = res
    lev1lable = extcol['mama_boostdistill_first'][0].tolist() + extcol1['mama_boostdistill_first'][0].tolist()
    lev2lable = extcol['mama_boostdistill_first'][1].tolist() + extcol1['mama_boostdistill_first'][1].tolist()
    lev3lable = extcol['mama_boostdistill_first'][2].tolist() + extcol1['mama_boostdistill_first'][2].tolist()
    lev = lev  ## 1:>=S1, 2:>=S2, 3:S3

    if source == 'internal':
        pred = './steato_extra/rocs/' + modelna + '/ext3/probs.npy'
        label = './steato_extra/rocs/' + modelna + '/ext3/labels.npy'
        fnames = './steato_extra/rocs/' + modelna + '/ext3/names.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/deepten/ext3/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/deepten/ext3/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/deepten/ext3/names.npy'
        # pred = './steato_extra/rocs/deepten/ext3/probs.npy'
        # label = './steato_extra/rocs/deepten/ext3/labels.npy'
        # fnames = './steato_extra/rocs/deepten/ext3/names.npy'
        # pred = './steato_extra/rocs/multiprompt/ext3/probs.npy'
        # label = './steato_extra/rocs/multiprompt/ext3/labels.npy'
        # fnames = './steato_extra/rocs/multiprompt/ext3/names.npy'
        # pred = './steato_extra/rocs/deit/ext3/probs.npy'
        # label = './steato_extra/rocs/deit/ext3/labels.npy'
        # fnames = './steato_extra/rocs/deit/ext3/names.npy'
        # pred = './steato_extra/rocs/deep_bioclinical_impnorm/ext3/probs.npy'
        # label = './steato_extra/rocs/deep_bioclinical_impnorm/ext3/labels.npy'
        # fnames = './steato_extra/rocs/deep_bioclinical_impnorm/ext3/names.npy'

        # pred = './steato_extra/rocs/'+ modelna+ '/ext3/probs.npy'
        # label = './steato_extra/rocs/'+ modelna+ '/ext3/labels.npy'
        # fnames = './steato_extra/rocs/'+ modelna+ '/ext3/names.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/'+ modelna+ '/ext3/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/'+ modelna+ '/ext3/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/'+ modelna+ '/ext3/names.npy'
        pred, label, fnames = np.load(pred), np.load(label), np.load(fnames)
        listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
        prednew, labelnew, fnamesnew = [], [], []
        for kk, vv, bb in zip(pred, label, fnames):
            if bb not in listban:
                prednew.append(kk.tolist())
                labelnew.append(vv)
                fnamesnew.append(bb)
        pred_sum, labelnew = np.sum(prednew, axis=1), np.array(labelnew)
        if lev == 1:
            resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(labelnew, pred_sum, 1, 1.7180789729580286)
        elif lev == 2:
            resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(labelnew, pred_sum, 2, 2.1307576935738326)
        else:
            resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(labelnew, pred_sum, 3, 2.8324039071798324)
    elif source == 'external':
        # pred = './steato_extra/rocs/multiprompt/gulou/probs.npy'
        # label = './steato_extra/rocs/multiprompt/gulou/labels.npy'
        # fnames = './steato_extra/rocs/multiprompt/gulou/names.npy'
        # pred = './steato_extra/rocs/deep_bioclinical_impnorm/gulou/probs.npy'
        # label = './steato_extra/rocs/deep_bioclinical_impnorm/gulou/labels.npy'
        # fnames = './steato_extra/rocs/deep_bioclinical_impnorm/gulou/names.npy'
        # pred = './steato_extra/rocs/deit/gulou/probs.npy'
        # label = './steato_extra/rocs/deit/gulou/labels.npy'
        # fnames = './steato_extra/rocs/deit/gulou/names.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/mama_boostdistill_last/gulou/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/mama_boostdistill_last/gulou/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/mama_boostdistill_last/gulou/names.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/gulou/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/gulou/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/gulou/names.npy'
        # pred = '/disk1/yuanwu.gy/deep_models_steato/gulou/probs.npy'
        # label = '/disk1/yuanwu.gy/deep_models_steato/gulou/labels.npy'
        # fnames = '/disk1/yuanwu.gy/deep_models_steato/gulou/names.npy'
        pred = './steato_extra/rocs/' + modelna + '/gulou/probs.npy'
        label = './steato_extra/rocs/' + modelna + '/gulou/labels.npy'
        fnames = './steato_extra/rocs/' + modelna + '/gulou/names.npy'

        # pred = '/nas/yuanwu.gy/miccai2024/gulou/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/gulou/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/gulou/names.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/gulou/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/gulou/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/gulou/names.npy'
        # pred = './steato_extra/rocs/deepten/gulou/probs.npy'
        # label = './steato_extra/rocs/deepten/gulou/labels.npy'
        # fnames = './steato_extra/rocs/deepten/gulou/names.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/resnet34/gulou/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/resnet34/gulou/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/resnet34/gulou/names.npy'

        pred, label, fnames = np.load(pred), np.load(label), np.load(fnames)
        listban = ['ID058', 'ID073']
        exclu = ['ID062_Series_5611.nii.gz', 'ID163_Series_8887.nii.gz', 'ID189_Series_9999.nii.gz',
                 'ID191_Series_5594.nii.gz']
        prednew, labelnew, fnamesnew = [], [], []
        for kk, vv, bb in zip(pred, label, fnames):
            if bb not in exclu:
                if listban[0] not in bb or listban[1] not in bb:
                    if len(bb.split('.')[0].split('_')[-1]) != 4:
                        prednew.append(kk.tolist())
                        labelnew.append(vv)
                        fnamesnew.append(bb)
        # pred = './steato_extra/rocs/multiprompt/zheyi/probs.npy'
        # label = './steato_extra/rocs/multiprompt/zheyi/labels.npy'
        # fnames = './steato_extra/rocs/multiprompt/zheyi/names.npy'
        # pred = './steato_extra/rocs/deep_bioclinical_knnnorm/zheyi/probs.npy'
        # label = './steato_extra/rocs/deep_bioclinical_knnnorm/zheyi/labels.npy'
        # fnames = './steato_extra/rocs/deep_bioclinical_knnnorm/zheyi/names.npy'
        # pred = './steato_extra/rocs/deit/zheyi/probs.npy'
        # label = './steato_extra/rocs/deit/zheyi/labels.npy'
        # fnames = './steato_extra/rocs/deit/zheyi/names.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/mama_boostdistill_first/zheyi/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/mama_boostdistill_first/zheyi/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/mama_boostdistill_first/zheyi/names.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/zheyi/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/zheyi/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/zheyi/names.npy'
        # pred = '/disk1/yuanwu.gy/deep_models_steato/zheyi/probs.npy'
        # label = '/disk1/yuanwu.gy/deep_models_steato/zheyi/labels.npy'
        # fnames = '/disk1/yuanwu.gy/deep_models_steato/zheyi/names.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/resnet34/zheyi/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/resnet34/zheyi/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/resnet34/zheyi/names.npy'
        # pred = './steato_extra/rocs/deepten/zheyi/probs.npy'
        # label = './steato_extra/rocs/deepten/zheyi/labels.npy'
        # fnames = './steato_extra/rocs/deepten/zheyi/names.npy'

        pred = './steato_extra/rocs/' + modelna + '/zheyi/probs.npy'
        label = './steato_extra/rocs/' + modelna + '/zheyi/labels.npy'
        fnames = './steato_extra/rocs/' + modelna + '/zheyi/names.npy'

        pred, label, fnames = np.load(pred), np.load(label), np.load(fnames)
        for kk, vv, bb in zip(pred, label, fnames):
            prednew.append(kk.tolist())
            labelnew.append(vv)
            fnamesnew.append(bb)
        pred_sum, labelnew = np.sum(prednew, axis=1), np.array(labelnew)

        if lev == 1:
            resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(np.array(lev1lable), pred_sum, 1, 1.9219178624)
        elif lev == 2:
            resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(np.array(lev2lable), pred_sum, 2,
                                                                         2.126199167221785)
        else:
            resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(np.array(lev3lable), pred_sum, 3,
                                                                         2.7719204567372797)
    else:
        prednew, labelnew, fnamesnew, ffcol = [], [], [], []
        # pred = './steato_extra/rocs/mama_boostdistill_last/PDFF/probs.npy'
        # label = './steato_extra/rocs/mama_boostdistill_last/PDFF/labels.npy'
        # fnames = './steato_extra/rocs/mama_boostdistill_last/PDFF/names.npy'
        # ff= './steato_extra/rocs/mama_boostdistill_last/PDFF/ff.npy'
        # pred = './steato_extra/rocs/mama_boostdistill_first/PDFF/probs.npy'
        # label = './steato_extra/rocs/mama_boostdistill_first/PDFF/labels.npy'
        # fnames = './steato_extra/rocs/mama_boostdistill_first/PDFF/names.npy'
        # ff = './steato_extra/rocs/mama_boostdistill_first/PDFF/ff.npy'
        # pred = '/nas/yuanwu.gy/miccai2024/resnet34/pdff/probs.npy'
        # label = '/nas/yuanwu.gy/miccai2024/resnet34/pdff/labels.npy'
        # fnames = '/nas/yuanwu.gy/miccai2024/resnet34/pdff/names.npy'
        # ff = '/nas/yuanwu.gy/miccai2024/resnet34/pdff/ff.npy'
        # pred = './steato_extra/rocs/deep_models_steato/PDFF/probs.npy'
        # label = './steato_extra/rocs/deep_models_steato/PDFF/labels.npy'
        # fnames = './steato_extra/rocs/deep_models_steato/PDFF/names.npy'
        # ff = './steato_extra/rocs/deep_models_steato/PDFF/ff.npy'
        # pred = './steato_extra/rocs/deepten/pdff/probs.npy'
        # label = './steato_extra/rocs/deepten/pdff/labels.npy'
        # fnames = './steato_extra/rocs/deepten/pdff/names.npy'
        # ff = './steato_extra/rocs/deepten/pdff/ff.npy'
        # pred = './steato_extra/rocs/deit/pdff/probs.npy'
        # label = './steato_extra/rocs/deit/pdff/labels.npy'
        # fnames = './steato_extra/rocs/deit/pdff/names.npy'
        # ff = './steato_extra/rocs/deit/pdff/ff.npy'
        # pred = './steato_extra/rocs/multiprompt/pdff/probs.npy'
        # label = './steato_extra/rocs/multiprompt/pdff/labels.npy'
        # fnames = './steato_extra/rocs/multiprompt/pdff/names.npy'
        # ff = './steato_extra/rocs/multiprompt/pdff/ff.npy'

        pred = './steato_extra/rocs/' + modelna + '/pdff/probs.npy'
        label = './steato_extra/rocs/' + modelna + '/pdff/labels.npy'
        fnames = './steato_extra/rocs/' + modelna + '/pdff/names.npy'
        ff = './steato_extra/rocs/' + modelna + '/pdff/ff.npy'
        pred, label, fnames, ffs = np.load(pred), np.load(label), np.load(fnames), np.load(ff)
        for kk, vv, bb, ff in zip(pred, label, fnames, ffs):
            prednew.append(kk.tolist())
            labelnew.append(vv)
            fnamesnew.append(bb)
            ffcol.append(ff)

        pred_sum, labelnew = np.sum(prednew, axis=1), np.array(labelnew)
        newdf = []
        for i, j, k, v in zip(prednew, labelnew, fnamesnew, ffcol):
            newdf.append([k] + i + [j] + [v] + [sum(i)])
        newdf = pd.DataFrame(newdf, columns=['fname', 0, 1, 2, 3, 'gt', 'ff', 'sum'])
        # newdf.to_excel('pdff_res.xlsx')

        if lev == 1:
            resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(labelnew, pred_sum, 1, 1.3906403135770233)
        elif lev == 2:
            resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(labelnew, pred_sum, 2, 2.6517709381878376)
        else:
            resamp, bootstrp, tn, fp, fn, tp, bgt = compute_ai_steatosis(labelnew, pred_sum, 3, 3.5502578020095825)

    return resamp, tn, fp, fn, tp, bgt, pred_sum


from sklearn.linear_model import LinearRegression


def min_max_norm(data):
    # Min-max normalization
    data_min = np.min(data)
    data_max = np.max(data)
    normalized_data = (data - data_min) / (data_max - data_min)
    return normalized_data


def plot_linear_regerssion():
    res = pd.read_excel('pdff_res.xlsx')
    # gts= pd.read_excel('./steato_extra/PDFF_CT_gt.xlsx')
    ffscore = res['ff'].values
    y = ffscore
    # x= min_max_norm(ffscore)
    maoss_score = res['sum'].values
    x = maoss_score
    newx, newy = [], []
    for i, j in zip(x, y):
        newx.append(i)
        newy.append(j)
    x = np.array(newx)
    y = np.array(newy)
    plt.figure()

    plt.scatter(x, y, color='black')

    # Fit linear regression model
    model = LinearRegression()
    model.fit(x.reshape(-1, 1), y)
    line_x = np.linspace(x.min(), x.max(), 100)
    line_y = model.predict(line_x.reshape(-1, 1))

    # Plot line of best fit
    plt.plot(line_x, line_y, color='black', label='Best Fit Line')

    # Plot identity line (y=x)
    # plt.plot(line_x, line_x, color='gray', linestyle='--', label='Identity line (y=x)')

    # Calculate R² value
    r_squared = model.score(x.reshape(-1, 1), y)
    plt.text(0.9 * x.max(), 0.1 * y.max(), f'R² = {r_squared:.2f}', fontsize=12)

    # Labels and legend
    plt.xlabel('MAOSS_score')
    plt.ylabel('MRI-PDFF (%)')
    plt.ylim(0, 6)
    plt.legend()
    plt.grid(True)

    # Show plot
    plt.show()



import scipy.stats as stats
from numpy.polynomial.polynomial import Polynomial
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from scipy.stats import f


def bland_altman_analysis():
    res = pd.read_excel('pdff_res.xlsx')
    # gts= pd.read_excel('./steato_extra/PDFF_CT_gt.xlsx')
    ffscore = res['ff'].values
    y = ffscore
    # x= min_max_norm(ffscore)
    maoss_score = res['sum'].values
    x = maoss_score
    y_new, x_new = [], []
    for i, j in zip(x, y):
        if j < 49:
            x_new.append(i)
            y_new.append(j)

    # Generate x values for plotting
    x_fit = np.linspace(x.min(), x.max(), 100)
    # plt.plot(x_fit, y_fit_2, color='blue', label='Quadratic fit')
    # plt.plot(x_fit, y_fit_3, color='green', label='Cubic fit')

    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_new, y_new)
    y_fit_linear = intercept + slope * x_fit
    meain, lin, upin, meaco, lico, upco = bootstrap_coef_intercept(np.array(x_new), np.array(y_new))

    pred = []
    for i in x_new:
        pred.append(i * slope + intercept)
    pred = np.array(pred)
    means = (y_new + pred) / 2
    # means = [i / 2 for i in y_new]
    # means= y_new/2
    differences = y_new - pred
    newpd = pd.DataFrame(pred)
    newpd.to_excel('fs11.xlsx')
    # error= (y-pred)/y

    mean_diff = np.mean(differences)
    std_diff = np.std(differences)
    print(mean_diff, std_diff)

    plt.figure(figsize=(8, 5))
    plt.scatter(means, differences, color='black', s=30)
    plt.axhline(mean_diff, color='navy', linestyle='--', label=f'Mean Difference')
    plt.axhline(mean_diff + 1.96 * std_diff, color='red', linestyle='--',
                label=f'Upper Limit (+1.96 SD)\n {mean_diff + 1.96 * std_diff:.2f}')
    plt.axhline(mean_diff - 1.96 * std_diff, color='red', linestyle='--',
                label=f'Lower Limit (-1.96 SD)\n {mean_diff - 1.96 * std_diff:.2f}')

    # Adding labels and title
    # plt.title('Bland-Altman Plot')
    plt.xlabel('MRI-PDFF (%)')
    plt.ylabel('Difference between actual and predicted MRI-PDFF (%)')
    plt.legend()
    plt.grid(True)

    plt.figure()

    # Plotting
    plt.scatter(x_new, y_new, color='black')

    plt.plot(x_fit, y_fit_linear, color='red',
             label=f'y={slope:.2f}(95% CI: {lico:.2f}, {upco:.2f})x{intercept:.2f}(95% CI: {lin:.2f}, {upin:.2f})\n(R={r_value:.2f},R²={r_value ** 2:.2f})')

    # Labels and legend
    plt.xlabel('MAOSS_score')
    plt.ylabel('MRI-PDFF (%)')
    plt.legend()
    plt.show()


def f_test(mse_reduced, mse_full, df_reduced, df_full, n_samples):
    """F-test to compare two nested models."""
    numerator = (mse_reduced - mse_full) / (df_full - df_reduced)
    denominator = mse_full / (n_samples - df_full)
    f_value = numerator / denominator
    p_value = 1 - f.cdf(f_value, df_full - df_reduced, n_samples - df_full)
    return f_value, p_value



from sklearn.metrics import roc_auc_score


def bootstrap_auc_difference(true_labels_group1, predicted_probs_group1,
                             true_labels_group2, predicted_probs_group2,
                             n_bootstrap=1000):
    auc_diffs = []
    auc1s, auc2s = [], []
    observed_diff = roc_auc_score(true_labels_group1, predicted_probs_group1) - \
                    roc_auc_score(true_labels_group2, predicted_probs_group2)
    for _ in range(n_bootstrap):
        # Bootstrap resampling for group 1
        indices1 = np.random.choice(len(true_labels_group1), len(true_labels_group1), replace=True)
        boot_true1 = true_labels_group1[indices1]
        boot_prob1 = predicted_probs_group1[indices1]

        # Bootstrap resampling for group 2
        indices2 = np.random.choice(len(true_labels_group2), len(true_labels_group2), replace=True)
        boot_true2 = true_labels_group2[indices2]
        boot_prob2 = predicted_probs_group2[indices2]

        # Calculate AUCs for bootstrap samples
        auc1 = roc_auc_score(boot_true1, boot_prob1)
        auc2 = roc_auc_score(boot_true2, boot_prob2)
        auc1s.append(auc1)
        auc2s.append(auc2)

        auc_diffs.append(auc1 - auc2)

    # Calculate confidence interval and p-value
    # lower_bound = np.percentile(auc_diffs, 2.5)
    # upper_bound = np.percentile(auc_diffs, 97.5)
    lower_bound = np.percentile(auc1s, 2.5)
    upper_bound = np.percentile(auc1s, 97.5)
    meanauc = np.mean(auc1s)

    lower_bound1 = np.percentile(auc2s, 2.5)
    upper_bound1 = np.percentile(auc2s, 97.5)
    meanauc1 = np.mean(auc2s)

    # For p-value, check how many times the difference crosses zero
    p_value = np.sum(np.abs(np.array(auc_diffs)) >= np.abs(observed_diff)) / n_bootstrap  # Two-sided test

    return lower_bound, upper_bound, meanauc, lower_bound1, upper_bound1, meanauc1, p_value


def bootstrap_auc_difference_robust(true_labels_group1, predicted_probs_group1,
                                    true_labels_group2, predicted_probs_group2,
                                    n_bootstrap=1000, oversample_infrequent=True, min_freq=0.02):
    """
    Compares AUCs of two independent subgroups using a robust bootstrap method.
    This function uses stratified oversampling to handle imbalanced data and prevent
    ValueError exceptions during bootstrapping.

    Args:
        true_labels_group1 (np.array): True labels for subgroup 1.
        predicted_probs_group1 (np.array): Predicted probabilities for subgroup 1.
        true_labels_group2 (np.array): True labels for subgroup 2.
        predicted_probs_group2 (np.array): Predicted probabilities for subgroup 2.
        n_bootstrap (int): Number of bootstrap iterations.
        oversample_infrequent (bool): If True, oversample infrequent classes within resamples.
        min_freq (float): Minimum frequency threshold for a class to be considered infrequent.

    Returns:
        tuple: Lower CI, Upper CI, and p-value for the AUC difference.
    """
    auc_diffs = []

    # Calculate observed difference, with handling for initial ValueError
    try:
        observed_auc1 = roc_auc_score(true_labels_group1, predicted_probs_group1)
        observed_auc2 = roc_auc_score(true_labels_group2, predicted_probs_group2)
        observed_diff = observed_auc1 - observed_auc2
    except ValueError as e:
        print(f"Initial AUC calculation failed for one of the groups: {e}")
        return np.nan, np.nan, np.nan

    # --- Stratified Oversampling Setup ---
    def get_stratified_resample_params(y_true):
        indices_class_0 = np.where(y_true == 0)[0]
        indices_class_1 = np.where(y_true == 1)[0]

        n_class_0 = len(indices_class_0)
        n_class_1 = len(indices_class_1)
        n_total = len(y_true)

        if n_class_0 == 0 or n_class_1 == 0:
            raise ValueError("Original data for a group must contain at least one sample from each class.")

        n_resample_0 = n_class_0
        n_resample_1 = n_class_1

        if oversample_infrequent:
            is_class_0_infrequent = (n_class_0 / n_total) < min_freq
            is_class_1_infrequent = (n_class_1 / n_total) < min_freq

            if is_class_0_infrequent and n_class_1 > 0:
                n_resample_0 = max(n_class_0, int(n_class_1 * min_freq))
            if is_class_1_infrequent and n_class_0 > 0:
                n_resample_1 = max(n_class_1, int(n_class_0 * min_freq))

        return indices_class_0, indices_class_1, n_resample_0, n_resample_1

    # Get parameters for both groups
    try:
        idx0_g1, idx1_g1, n0_g1, n1_g1 = get_stratified_resample_params(true_labels_group1)
        idx0_g2, idx1_g2, n0_g2, n1_g2 = get_stratified_resample_params(true_labels_group2)
    except ValueError as e:
        print(f"Error during stratified sampling setup: {e}")
        return np.nan, np.nan, np.nan

    # --- Main Bootstrap Loop with Stratified Sampling ---
    iterations_completed = 0
    while iterations_completed < n_bootstrap:
        # Bootstrap resampling for group 1 (stratified)
        resample_indices_0_g1 = np.random.choice(idx0_g1, size=n0_g1, replace=True)
        resample_indices_1_g1 = np.random.choice(idx1_g1, size=n1_g1, replace=True)
        bootstrap_indices_g1 = np.concatenate([resample_indices_0_g1, resample_indices_1_g1])
        boot_true1 = true_labels_group1[bootstrap_indices_g1]
        boot_prob1 = predicted_probs_group1[bootstrap_indices_g1]

        # Bootstrap resampling for group 2 (stratified)
        resample_indices_0_g2 = np.random.choice(idx0_g2, size=n0_g2, replace=True)
        resample_indices_1_g2 = np.random.choice(idx1_g2, size=n1_g2, replace=True)
        bootstrap_indices_g2 = np.concatenate([resample_indices_0_g2, resample_indices_1_g2])
        boot_true2 = true_labels_group2[bootstrap_indices_g2]
        boot_prob2 = predicted_probs_group2[bootstrap_indices_g2]

        try:
            auc1 = roc_auc_score(boot_true1, boot_prob1)
            auc2 = roc_auc_score(boot_true2, boot_prob2)
            auc_diffs.append(auc1 - auc2)
            iterations_completed += 1
        except ValueError:
            # This should not happen with stratified sampling but is a safeguard
            continue

    if not auc_diffs:
        return np.nan, np.nan, np.nan

    # Calculate confidence interval
    lower_bound = np.percentile(auc_diffs, 2.5)
    upper_bound = np.percentile(auc_diffs, 97.5)

    # Calculate p-value
    p_value = np.sum(np.abs(np.array(auc_diffs)) >= np.abs(observed_diff)) / len(auc_diffs)

    return lower_bound, upper_bound, p_value


from sklearn.metrics import cohen_kappa_score


def bootstrap_kappa_difference_robust(true_labels_group1, predicted_probs_group1,
                                      true_labels_group2, predicted_probs_group2,
                                      n_bootstrap=1000, oversample_infrequent=True, min_freq=0.02):
    """
    Compares AUCs of two independent subgroups using a robust bootstrap method.
    This function uses stratified oversampling to handle imbalanced data and prevent
    ValueError exceptions during bootstrapping.

    Args:
        true_labels_group1 (np.array): True labels for subgroup 1.
        predicted_probs_group1 (np.array): Predicted probabilities for subgroup 1.
        true_labels_group2 (np.array): True labels for subgroup 2.
        predicted_probs_group2 (np.array): Predicted probabilities for subgroup 2.
        n_bootstrap (int): Number of bootstrap iterations.
        oversample_infrequent (bool): If True, oversample infrequent classes within resamples.
        min_freq (float): Minimum frequency threshold for a class to be considered infrequent.

    Returns:
        tuple: Lower CI, Upper CI, and p-value for the AUC difference.
    """
    auc_diffs = []

    # Calculate observed difference, with handling for initial ValueError
    try:
        observed_auc1 = cohen_kappa_score(true_labels_group1, predicted_probs_group1)
        observed_auc2 = cohen_kappa_score(true_labels_group2, predicted_probs_group2)
        observed_diff = observed_auc1 - observed_auc2
    except ValueError as e:
        print(f"Initial AUC calculation failed for one of the groups: {e}")
        return np.nan, np.nan, np.nan

    # --- Stratified Oversampling Setup ---
    def get_stratified_resample_params(y_true):
        indices_class_0 = np.where(y_true == 0)[0]
        indices_class_1 = np.where(y_true == 1)[0]

        n_class_0 = len(indices_class_0)
        n_class_1 = len(indices_class_1)
        n_total = len(y_true)

        if n_class_0 == 0 or n_class_1 == 0:
            raise ValueError("Original data for a group must contain at least one sample from each class.")

        n_resample_0 = n_class_0
        n_resample_1 = n_class_1

        if oversample_infrequent:
            is_class_0_infrequent = (n_class_0 / n_total) < min_freq
            is_class_1_infrequent = (n_class_1 / n_total) < min_freq

            if is_class_0_infrequent and n_class_1 > 0:
                n_resample_0 = max(n_class_0, int(n_class_1 * min_freq))
            if is_class_1_infrequent and n_class_0 > 0:
                n_resample_1 = max(n_class_1, int(n_class_0 * min_freq))

        return indices_class_0, indices_class_1, n_resample_0, n_resample_1

    # Get parameters for both groups
    try:
        idx0_g1, idx1_g1, n0_g1, n1_g1 = get_stratified_resample_params(true_labels_group1)
        idx0_g2, idx1_g2, n0_g2, n1_g2 = get_stratified_resample_params(true_labels_group2)
    except ValueError as e:
        print(f"Error during stratified sampling setup: {e}")
        return np.nan, np.nan, np.nan

    # --- Main Bootstrap Loop with Stratified Sampling ---
    iterations_completed = 0
    while iterations_completed < n_bootstrap:
        # Bootstrap resampling for group 1 (stratified)
        resample_indices_0_g1 = np.random.choice(idx0_g1, size=n0_g1, replace=True)
        resample_indices_1_g1 = np.random.choice(idx1_g1, size=n1_g1, replace=True)
        bootstrap_indices_g1 = np.concatenate([resample_indices_0_g1, resample_indices_1_g1])
        boot_true1 = true_labels_group1[bootstrap_indices_g1]
        boot_prob1 = predicted_probs_group1[bootstrap_indices_g1]

        # Bootstrap resampling for group 2 (stratified)
        resample_indices_0_g2 = np.random.choice(idx0_g2, size=n0_g2, replace=True)
        resample_indices_1_g2 = np.random.choice(idx1_g2, size=n1_g2, replace=True)
        bootstrap_indices_g2 = np.concatenate([resample_indices_0_g2, resample_indices_1_g2])
        boot_true2 = true_labels_group2[bootstrap_indices_g2]
        boot_prob2 = predicted_probs_group2[bootstrap_indices_g2]

        try:
            auc1 = cohen_kappa_score(boot_true1, boot_prob1)
            auc2 = cohen_kappa_score(boot_true2, boot_prob2)
            auc_diffs.append(auc1 - auc2)
            iterations_completed += 1
        except ValueError:
            # This should not happen with stratified sampling but is a safeguard
            continue

    if not auc_diffs:
        return np.nan, np.nan, np.nan

    # Calculate confidence interval
    lower_bound = np.percentile(auc_diffs, 2.5)
    upper_bound = np.percentile(auc_diffs, 97.5)

    # Calculate p-value
    p_value = np.sum(np.abs(np.array(auc_diffs)) >= np.abs(observed_diff)) / len(auc_diffs)

    return lower_bound, upper_bound, p_value


def bootstrap_confidence_interval_robust_oversample(y_true, y_pred, metric_func, iterations=1000, ci=95,
                                                    oversample_infrequent=True, min_freq=0.02):
    """
    Calculates bootstrap confidence interval for a metric, with stratified oversampling
    for infrequent classes to ensure reliable resampling.

    Args:
        y_true (np.array): True labels.
        y_pred (np.array): Predicted probabilities or scores.
        metric_func (callable): The metric function to apply (e.g., roc_auc_score).
        iterations (int): Number of bootstrap iterations.
        ci (int): Confidence interval percentage (e.g., 95).
        oversample_infrequent (bool): If True, oversample infrequent classes.
        min_freq (float): Minimum frequency threshold for a class to be considered infrequent.

    Returns:
        tuple: Lower bound, upper bound, and list of all bootstrap metric values.
    """
    bootstrap_metrics = []

    # Separate samples by class
    indices_class_0 = np.where(y_true == 0)[0]
    indices_class_1 = np.where(y_true == 1)[0]

    n_class_0 = len(indices_class_0)
    n_class_1 = len(indices_class_1)
    n_total = len(y_true)

    if n_class_0 == 0 or n_class_1 == 0:
        raise ValueError("Original data must contain at least one sample from each class.")

    # Determine which class is infrequent
    is_class_0_infrequent = (n_class_0 / n_total) < min_freq
    is_class_1_infrequent = (n_class_1 / n_total) < min_freq

    # Determine resampling sizes
    n_resample_0 = n_class_0
    n_resample_1 = n_class_1

    if oversample_infrequent:
        # Oversample the infrequent class to a more reasonable count for resampling
        if is_class_0_infrequent and n_class_1 > 0:
            n_resample_0 = max(n_class_0, int(n_class_1 * min_freq))
            print(f"Oversampling class 0. New resample size: {n_resample_0}")
        if is_class_1_infrequent and n_class_0 > 0:
            n_resample_1 = max(n_class_1, int(n_class_0 * min_freq))
            print(f"Oversampling class 1. New resample size: {n_resample_1}")

    iterations_completed = 0
    while iterations_completed < iterations:
        try:
            # Stratified sampling with replacement
            resample_indices_0 = np.random.choice(indices_class_0, size=n_resample_0, replace=True)
            resample_indices_1 = np.random.choice(indices_class_1, size=n_resample_1, replace=True)

            # Combine resampled indices and create the bootstrap sample
            bootstrap_indices = np.concatenate([resample_indices_0, resample_indices_1])
            bootstrap_true = y_true[bootstrap_indices]
            bootstrap_pred = y_pred[bootstrap_indices]

            # Calculate the metric, skipping if a ValueError occurs
            metric_value = metric_func(bootstrap_true, bootstrap_pred)
            bootstrap_metrics.append(metric_value)
            iterations_completed += 1
        except ValueError:
            continue

    if not bootstrap_metrics:
        raise ValueError("Could not generate valid bootstrap samples. Data may be too imbalanced.")

    # Calculate the confidence interval
    alpha = (100 - ci) / 2
    lower_bound = np.percentile(bootstrap_metrics, alpha)
    upper_bound = np.percentile(bootstrap_metrics, 100 - alpha)

    return lower_bound, upper_bound, bootstrap_metrics


def statistic(x, y, axis=0):
    return np.mean(x) - np.mean(y)
    # return x-y


def subgroup_int_stea():
    df = pd.read_excel('bioclinical_feat_update.xlsx', sheet_name='imputed')

    pred = './steato_extra/internal_test/probs.npy'
    label = './steato_extra/internal_test/labels.npy'
    fnames = './steato_extra/internal_test/names.npy'
    labelnew = []
    pred = np.load(pred, allow_pickle=True)
    label = np.load(label, allow_pickle=True)
    fnames = np.load(fnames, allow_pickle=True)
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    for kk, vv, bb in zip(pred, label, fnames):
        if bb not in listban:
            labelnew.append(vv)

    subdf = df[680:871]
    female = subdf[subdf['sex'] == 0]
    male = subdf[subdf['sex'] == 1]
    input_dir = './steato_extra/rocs/'
    with open(input_dir + 'internal_gt_preds.pkl', 'rb') as file:
        intercol = pickle.load(file)
    level = 1
    preds = intercol['s{}pred'.format(level)]['MAOSS']
    gts = intercol['s{}gt'.format(level)]['MAOSS']
    names = input_dir + 'mama_boostdistill_first/ext3/names.npy'
    names = np.load(names)
    labels = input_dir + 'mama_boostdistill_first/ext3/labels.npy'
    labels = np.load(labels)
    zer = np.zeros(labels.shape)
    zer[labels >= level] = 1
    # labels = input_dir + 'mama_boostdistill_first/ext3/labels.npy'
    # labels = np.load(labels)
    labmap, predmap = {}, {}
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    namesfi = []
    for i, j in zip(zer, names):
        if j not in listban:
            labmap[j] = i
            namesfi.append(j)
    for i, j in zip(preds, namesfi):
        predmap[j] = i

    ###################
    ####sex subgroups##
    ###################
    femalelist = female['pid'].values.tolist()
    malelist = male['pid'].values.tolist()
    fempred, femgts = [], []
    malepred, malegts = [], []

    for i in femalelist:
        fempred.append(predmap[i])
        femgts.append(labmap[i])

    for i in malelist:
        malegts.append(labmap[i])
        malepred.append(predmap[i])
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(femgts), np.array(fempred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(malegts), np.array(malepred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)

    res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=False,
                           n_resamples=1000, alternative='two-sided')

    print(res.pvalue)
    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, m, lower_ci1, upper_ci1, m1, p_value_bootstrap = bootstrap_auc_difference(np.array(femgts),
                                                                                                  np.array(fempred),
                                                                                                  np.array(malegts),
                                                                                                  np.array(malepred))
    print(p_value_bootstrap)

    #####################
    #####age subgroups###
    #####################
    low = subdf[subdf['age'] < 50]
    mid = subdf[(subdf['age'] >= 40) & (subdf['age'] < 60)]
    high = subdf[subdf['age'] >= 50]
    print(len(low), len(high))

    lowlist = low['pid'].values.tolist()
    midlist = mid['pid'].values.tolist()
    highlist = high['pid'].values.tolist()

    lowpred, lowgts = [], []
    midpred, midgts = [], []
    highpred, highgts = [], []

    for i in lowlist:
        lowpred.append(predmap[i])
        lowgts.append(labmap[i])

    for i in midlist:
        midgts.append(labmap[i])
        midpred.append(predmap[i])

    for i in highlist:
        highgts.append(labmap[i])
        highpred.append(predmap[i])

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(midgts), np.array(midpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)
    print(auc, lower_ci, upper_ci)
    # res = permutation_test((bootstrap_, bootstrap_1), statistic, permutation_type='samples', vectorized=True,
    #                        n_resamples=100, alternative='greater')
    res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
                           n_resamples=1000, alternative='two-sided')

    print(res.pvalue.mean())
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
                                                                            np.array(lowgts), np.array(lowpred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()
    # #########################
    # ########### bmi#########
    # ########################
    # low = subdf[subdf['BMI'] < 30]
    # mid = subdf[(subdf['BMI'] >= 18.5) & (subdf['age'] < 35)]
    # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # for i in midlist:
    #     midgts.append(labmap[i])
    #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    ############################
    ###########diabetes#########
    ############################
    # low = subdf[subdf['GLU0'] < 5.6]
    # high = subdf[subdf['GLU0'] >= 5.6]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    #
    # import pdb
    # pdb.set_trace()
    # ###############################
    # ###########dyslipidemia#########
    # ########################
    # low = subdf[subdf['TG'] < 2.3]
    # #high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # #high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    # high = subdf[(subdf['TG'] >=2.3)]
    # #high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # #midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # ###############################
    # ###########MetS#########
    # ########################

    # femalsubdf= subdf[subdf['sex'] ==0]
    # malsubdf = subdf[subdf['sex'] == 1]
    #
    #
    # #fedf = femalsubdf[(femalsubdf['TG'] >=1.7) & (femalsubdf['GLU0'] >= 5.6) ]
    # fedf1 = femalsubdf[(femalsubdf['TG'] >= 1.7) & (femalsubdf['HDL.C'] < 1.29)]
    # fedf2 = femalsubdf[(femalsubdf['GLU0'] >= 5.6) & (femalsubdf['HDL.C'] < 1.29)]
    # #maldf = malsubdf[(malsubdf['TG'] >= 1.7) & (malsubdf['GLU0'] >= 5.6)]
    # maldf1 = malsubdf[(malsubdf['TG'] >= 1.7) & (malsubdf['HDL.C'] < 1.03)]
    # maldf2 = malsubdf[(malsubdf['GLU0'] >= 5.6) & (malsubdf['HDL.C'] < 1.03)]
    # #df= pd.concat([fedf, maldf], axis=0, ignore_index=True)
    # df1 = pd.concat([fedf1, maldf1], axis=0, ignore_index=True)
    # df2 = pd.concat([fedf2, maldf2], axis=0, ignore_index=True)
    # #intersection_df_df1 = pd.merge(df, df1, how='inner')
    # #Find intersection of the above result with df2
    # #high = pd.merge(intersection_df_df1, df2, how='inner')
    # combined = pd.concat([df1, df2])
    # # Drop duplicates to get the union
    # high = combined.drop_duplicates().reset_index(drop=True)
    # # high=df1
    # merged = subdf.merge(high, how='left',indicator=True)
    # # Filter rows that are only in df (i.e., 'left_only')
    # low = merged[merged['_merge'] == 'left_only'].drop(columns='_merge')
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    # # import pdb
    # # pdb.set_trace()
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # # ###############################
    # # ###########alt#########
    # # ########################
    # low = subdf[subdf['ALT'] <= 40]
    # # high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # # high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    # high = subdf[subdf['ALT'] > 40]
    # # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # ###############################
    # ###########ast#########
    # ########################
    low = subdf[subdf['AST'] <= 40]
    # high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    high = subdf[subdf['AST'] > 40]
    # high = subdf[subdf['BMI'] >= 30]
    print(len(low), len(high))

    lowlist = low['pid'].values.tolist()
    # midlist = mid['pid'].values.tolist()
    highlist = high['pid'].values.tolist()

    lowpred, lowgts = [], []
    midpred, midgts = [], []
    highpred, highgts = [], []

    for i in lowlist:
        lowpred.append(predmap[i])
        lowgts.append(labmap[i])

    # for i in midlist:
    #     midgts.append(labmap[i])
    #     midpred.append(predmap[i])

    for i in highlist:
        highgts.append(labmap[i])
        highpred.append(predmap[i])

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
                                                                            np.array(lowgts), np.array(lowpred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()


def subgroup_int_fibro():
    df = pd.read_excel('bioclinical_feat_update.xlsx', sheet_name='imputed')
    pred = './steato_extra/internal_test/probs.npy'
    label = './steato_extra/internal_test/labels.npy'
    fnames = './steato_extra/internal_test/names.npy'
    labelnew = []
    pred = np.load(pred, allow_pickle=True)
    label = np.load(label, allow_pickle=True)
    fnames = np.load(fnames, allow_pickle=True)
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    for kk, vv, bb in zip(pred, label, fnames):
        if bb not in listban:
            labelnew.append(vv)
    subdf = df[680:871]
    female = subdf[subdf['sex'] == 0]
    male = subdf[subdf['sex'] == 1]
    input_dir = './steato_extra/rocs/'
    with open(input_dir + 'internal_gt_preds_fibro.pkl', 'rb') as file:
        intercol = pickle.load(file)
    level = 3
    preds = intercol['s{}pred'.format(level)]['mama_boostdistill_first_fibro']
    names = input_dir + 'mama_boostdistill_first_fibro/ext/names.npy'
    names = np.load(names)
    labels = input_dir + 'mama_boostdistill_first_fibro/ext/fiblabels.npy'
    labels = np.load(labels)
    zer = np.zeros(labels.shape)
    zer[labels >= level] = 1
    # labels = input_dir + 'mama_boostdistill_first/ext3/labels.npy'
    # labels = np.load(labels)
    labmap, predmap = {}, {}
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    namesfi = []
    for i, j in zip(zer, names):
        if j not in listban:
            labmap[j] = i
            namesfi.append(j)
    for i, j in zip(preds, namesfi):
        predmap[j] = i

    ###################
    ####sex subgroups##
    ###################
    # femalelist=female['pid'].values.tolist()
    # malelist= male['pid'].values.tolist()
    # fempred,femgts=[], []
    # malepred, malegts = [], []
    #
    # for i in femalelist:
    #     fempred.append(predmap[i])
    #     femgts.append(labmap[i])
    #
    # for i in malelist:
    #     malegts.append(labmap[i])
    #     malepred.append(predmap[i])
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(femgts), np.array(fempred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(malegts), np.array(malepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference(np.array(femgts), np.array(fempred),
    #                                                                  np.array(malegts), np.array(malepred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    #####################
    #####age subgroups###
    #####################
    # low= subdf[subdf['age']< 50]
    # mid = subdf[(subdf['age'] >= 40) & (subdf['age'] < 60)]
    # high= subdf[subdf['age'] >= 50]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # midlist = mid['pid'].values.tolist()
    # highlist= high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # for i in midlist:
    #     midgts.append(labmap[i])
    #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(midgts), np.array(midpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                  np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # #########################
    # ########### bmi#########
    # ########################
    # low = subdf[subdf['BMI'] < 30]
    # mid = subdf[(subdf['BMI'] >= 18.5) & (subdf['age'] < 35)]
    # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    #
    # lowlist = low['pid'].values.tolist()
    # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # for i in midlist:
    #     midgts.append(labmap[i])
    #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    ############################
    ###########diabetes#########
    ############################
    # low = subdf[subdf['GLU0'] < 5.6]
    # high = subdf[subdf['GLU0'] >= 5.6]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    #
    # import pdb
    # pdb.set_trace()
    # # ###############################
    # # ###########dyslipidemia#########
    # # ########################
    # low = subdf[subdf['TG'] < 2.3]
    # # high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # # high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    # high = subdf[(subdf['TG'] >= 2.3)]
    # # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # ###############################
    # ###########MetS#########
    # ########################

    # femalsubdf = subdf[subdf['sex'] == 0]
    # malsubdf = subdf[subdf['sex'] == 1]
    #
    # # fedf = femalsubdf[(femalsubdf['TG'] >=1.7) & (femalsubdf['GLU0'] >= 5.6) ]
    # fedf1 = femalsubdf[(femalsubdf['TG'] >= 1.7) & (femalsubdf['HDL.C'] < 1.29)]
    # fedf2 = femalsubdf[(femalsubdf['GLU0'] >= 5.6) & (femalsubdf['HDL.C'] < 1.29)]
    # # maldf = malsubdf[(malsubdf['TG'] >= 1.7) & (malsubdf['GLU0'] >= 5.6)]
    # maldf1 = malsubdf[(malsubdf['TG'] >= 1.7) & (malsubdf['HDL.C'] < 1.03)]
    # maldf2 = malsubdf[(malsubdf['GLU0'] >= 5.6) & (malsubdf['HDL.C'] < 1.03)]
    # # df= pd.concat([fedf, maldf], axis=0, ignore_index=True)
    # df1 = pd.concat([fedf1, maldf1], axis=0, ignore_index=True)
    # df2 = pd.concat([fedf2, maldf2], axis=0, ignore_index=True)
    # # intersection_df_df1 = pd.merge(df, df1, how='inner')
    # # Find intersection of the above result with df2
    # # high = pd.merge(intersection_df_df1, df2, how='inner')
    # combined = pd.concat([df1, df2])
    # # Drop duplicates to get the union
    # high = combined.drop_duplicates().reset_index(drop=True)
    # # high=df1
    # merged = subdf.merge(high, how='left', indicator=True)
    # # Filter rows that are only in df (i.e., 'left_only')
    # low = merged[merged['_merge'] == 'left_only'].drop(columns='_merge')
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    # # import pdb
    # # pdb.set_trace()
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # ###############################
    # ###########alt#########
    # ########################
    # low = subdf[subdf['ALT'] <=40]
    # # high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # # high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    # high = subdf[subdf['ALT'] > 40]
    # # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # ###############################
    # ###########ast#########
    # ########################
    low = subdf[subdf['AST'] <= 40]
    # high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    high = subdf[subdf['AST'] > 40]
    # high = subdf[subdf['BMI'] >= 30]
    print(len(low), len(high))

    lowlist = low['pid'].values.tolist()
    # midlist = mid['pid'].values.tolist()
    highlist = high['pid'].values.tolist()

    lowpred, lowgts = [], []
    midpred, midgts = [], []
    highpred, highgts = [], []

    for i in lowlist:
        lowpred.append(predmap[i])
        lowgts.append(labmap[i])

    # for i in midlist:
    #     midgts.append(labmap[i])
    #     midpred.append(predmap[i])

    for i in highlist:
        highgts.append(labmap[i])
        highpred.append(predmap[i])

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
                                                                            np.array(lowgts), np.array(lowpred))
    print(p_value_bootstrap)


def subgroup_ext_stea():
    df = pd.read_excel('bioclinical_feat_update.xlsx', sheet_name='imputed')

    subdf = df[871:]
    extids = subdf['pid'].values.tolist()

    input_dir = './steato_extra/rocs/'

    with open(input_dir + 'external_gt_preds.pkl', 'rb') as file:
        extercol = pickle.load(file)

    level = 1
    preds = extercol['s{}pred'.format(level)]['MAOSS']
    gts = extercol['s{}gt'.format(level)]['MAOSS']

    labmap, predmap = {}, {}
    namesfi = []
    for i, j in zip(gts, extids):
        labmap[j] = i
        namesfi.append(j)
    for i, j in zip(preds, namesfi):
        predmap[j] = i

    female = subdf.loc[subdf['sex'] == 0]
    male = subdf.loc[subdf['sex'] == 1]

    ###################
    ####sex subgroups##
    ###################
    # femalelist=female['pid'].values.tolist()
    # malelist= male['pid'].values.tolist()
    # fempred,femgts=[], []
    # malepred, malegts = [], []
    # print(len(female), len(male))
    #
    # nco = 0
    # col=[]
    # for k, v in labmap.items():
    #     if v == 0:
    #         col.append(k)
    #         nco += 1
    # print(nco)
    # for i in male['pid'].values:
    #     if i in col:
    #         print(i)
    #
    # for i in femalelist:
    #     fempred.append(predmap[i])
    #     femgts.append(labmap[i])
    #
    # for i in malelist:
    #     malegts.append(labmap[i])
    #     malepred.append(predmap[i])
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(femgts), np.array(fempred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(malegts), np.array(malepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(femgts), np.array(fempred),
    #                                                                   np.array(malegts), np.array(malepred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    #####################
    #####age subgroups###
    #####################
    # low= subdf[subdf['age']< 50]
    # high= subdf[subdf['age'] >= 50]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # highlist= high['pid'].values.tolist()
    #
    # tar=[]
    # mal= male['pid'].values.tolist()
    # fem= female['pid'].values.tolist()
    # for key in low['pid'].values:
    #     #lab= labmap[key]
    #     #if lab==0:
    #     if key in mal:
    #         tar.append(key)
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(midgts), np.array(midpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                  np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # #########################
    # ########### bmi#########
    # ########################
    # low = subdf[subdf['BMI'] < 30]
    # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # tar=[]
    # mal= male['pid'].values.tolist()
    # fem= female['pid'].values.tolist()
    # for key in low['pid'].values:
    #     #lab= labmap[key]
    #     #if lab==0:
    #     if key in mal:
    #         tar.append(key)
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    ############################
    ###########diabetes#########
    ############################
    low = subdf[subdf['GLU0'] < 5.6]
    high = subdf[subdf['GLU0'] >= 5.6]
    print(len(low), len(high))
    # nco=0
    # for k, v in labmap.items():
    #     if v==0:
    #         print(k)
    #         nco+=1
    # print(nco)

    lowlist = low['pid'].values.tolist()
    highlist = high['pid'].values.tolist()

    lowpred, lowgts = [], []
    highpred, highgts = [], []

    for i in lowlist:
        lowpred.append(predmap[i])
        lowgts.append(labmap[i])

    for i in highlist:
        highgts.append(labmap[i])
        highpred.append(predmap[i])

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
                                                                            np.array(lowgts), np.array(lowpred))
    print(p_value_bootstrap)

    import pdb
    pdb.set_trace()
    # ###############################
    # ###########dyslipidemia#########
    # ########################
    # low = subdf[subdf['TG'] < 2.3]
    # #high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # #high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    # high = subdf[(subdf['TG'] >=2.3)]
    # #high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # #midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # ###############################
    # ###########MetS#########
    # ########################

    # femalsubdf= subdf[subdf['sex'] ==0]
    # malsubdf = subdf[subdf['sex'] == 1]
    #
    #
    # #fedf = femalsubdf[(femalsubdf['TG'] >=1.7) & (femalsubdf['GLU0'] >= 5.6) ]
    # fedf1 = femalsubdf[(femalsubdf['TG'] >= 1.7) & (femalsubdf['HDL.C'] < 1.29)]
    # fedf2 = femalsubdf[(femalsubdf['GLU0'] >= 5.6) & (femalsubdf['HDL.C'] < 1.29)]
    # #maldf = malsubdf[(malsubdf['TG'] >= 1.7) & (malsubdf['GLU0'] >= 5.6)]
    # maldf1 = malsubdf[(malsubdf['TG'] >= 1.7) & (malsubdf['HDL.C'] < 1.03)]
    # maldf2 = malsubdf[(malsubdf['GLU0'] >= 5.6) & (malsubdf['HDL.C'] < 1.03)]
    # #df= pd.concat([fedf, maldf], axis=0, ignore_index=True)
    # df1 = pd.concat([fedf1, maldf1], axis=0, ignore_index=True)
    # df2 = pd.concat([fedf2, maldf2], axis=0, ignore_index=True)
    # #intersection_df_df1 = pd.merge(df, df1, how='inner')
    # #Find intersection of the above result with df2
    # #high = pd.merge(intersection_df_df1, df2, how='inner')
    # combined = pd.concat([df1, df2])
    # # Drop duplicates to get the union
    # high = combined.drop_duplicates().reset_index(drop=True)
    # # high=df1
    # merged = subdf.merge(high, how='left',indicator=True)
    # # Filter rows that are only in df (i.e., 'left_only')
    # low = merged[merged['_merge'] == 'left_only'].drop(columns='_merge')
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    ###############################
    ###########alt#########
    ########################
    # low = subdf[subdf['ALT'] <= 40]
    # # high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # # high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    # high = subdf[subdf['ALT'] > 40]
    # # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # ###############################
    # ###########ast#########
    # ########################
    # low = subdf[subdf['AST'] <=40]
    # # high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # # high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    # high = subdf[subdf['AST'] >40]
    # # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()


random_seed = 1234


def subgroup_int_ct_stea():
    input_dir = './steato_extra/rocs/'
    with open(input_dir + 'internal_gt_preds.pkl', 'rb') as file:
        intercol = pickle.load(file)
    level = 1
    preds = intercol['s{}pred'.format(level)]['MAOSS']
    gts = intercol['s{}gt'.format(level)]['MAOSS']
    names = input_dir + 'mama_boostdistill_first/ext3/names.npy'
    names = np.load(names)
    labels = input_dir + 'mama_boostdistill_first/ext3/labels.npy'
    labels = np.load(labels)
    zer = np.zeros(labels.shape)
    zer[labels >= level] = 1
    # labels = input_dir + 'mama_boostdistill_first/ext3/labels.npy'
    # labels = np.load(labels)
    labmap, predmap = {}, {}
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    namesfi = []
    for i, j in zip(zer, names):
        if j not in listban:
            labmap[j] = i
            namesfi.append(j)
    for i, j in zip(preds, namesfi):
        predmap[j] = i

    intnames = './steato_extra/rocs/mama_boostdistill_last/ext3/names.npy'
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    intnames = np.load(intnames)
    intli = []
    for i in intnames:
        if i not in listban:
            intli.append(i)
    df1 = pd.read_excel('./steato_extra/脂肪肝img.xlsx')
    df2 = pd.read_excel('./steato_extra/脂肪肝ext1_img.xlsx')
    df3 = pd.read_excel('./steato_extra/脂肪肝ext2_img.xlsx')
    thick14, thick5, chest, abd, timeint, philp, others, lokpv, hikpv, lomas, himas = [], [], [], [], [], [], [], [], [], [], []
    for i in intli:
        if 'Patient' in i:
            pid = int(i.split('_')[-1].split('.nii.gz')[0])
            row = df2.loc[df2['anonymize_ID'] == pid]
            thi = round(float(re.search(r'[-+]?\d*\.\d+|\d+', row['spacing'].values[0].split(',')[-1]).group()))
            if thi <= 4:
                thick14.append(i)
            else:
                thick5.append(i)
            bp = row['BodyPartExamined'].values[0]
            if 'CHEST' in bp:
                chest.append(i)
            else:
                abd.append(i)
            if int(row['KVP']) <= 120:
                lokpv.append(i)
            else:
                hikpv.append(i)
            if int(row['Exposure']) <= 154:
                lomas.append(i)
            else:
                himas.append(i)
            if isinstance(row['Manufacturer'], str):
                if row['Manufacturer'] == 'Philips':
                    philp.append(i)
                else:
                    others.append(i)
            else:
                if row['Manufacturer'].values[0] == 'Philips':
                    philp.append(i)
                else:
                    others.append(i)
        elif 'NC' in i:
            tar = [201, 2, '201_1', '201_2', '201_3']
            pid = int(i.split('_')[0])
            subdf = df1.loc[df1['anonymize_ID'] == pid]
            for _, row in subdf.iterrows():
                ser = row['series_no']
                if ser in tar:
                    thi = round(
                        float(re.search(r'[-+]?\d*\.\d+|\d+', row['spacing'].split(',')[-1]).group()))
                    if thi <= 4:
                        thick14.append(i)
                    else:
                        thick5.append(i)
                    bp = row['BodyPartExamined']
                    if 'CHEST' in bp or 'LUNG' in bp:
                        chest.append(i)
                    else:
                        abd.append(i)

                    if isinstance(row['Manufacturer'], str):
                        if row['Manufacturer'] == 'Philips':
                            philp.append(i)
                        else:
                            others.append(i)
                    else:
                        if row['Manufacturer'].values[0] == 'Philips':
                            philp.append(i)
                        else:
                            others.append(i)

                    if int(row['KVP']) <= 120:
                        lokpv.append(i)
                    else:
                        hikpv.append(i)
                    if int(row['Exposure']) <= 154:
                        lomas.append(i)
                    else:
                        himas.append(i)
        else:
            pid = i.split('.nii.gz')[0][7:]

            row = df3.loc[df3['series_no'] == pid]
            thi = round(float(re.search(r'[-+]?\d*\.\d+|\d+', row['spacing'].values[0].split(',')[-1]).group()))
            if thi <= 4:
                thick14.append(i)
            else:
                thick5.append(i)
            bp = row['BodyPartExamined'].values[0]
            if 'CHEST' in bp or 'LUNG' in bp:
                chest.append(i)
            else:
                abd.append(i)
            if isinstance(row['Manufacturer'], str):
                if row['Manufacturer'] == 'Philips':
                    philp.append(i)
                else:
                    others.append(i)
            else:
                if row['Manufacturer'].values[0] == 'Philips':
                    philp.append(i)
                else:
                    others.append(i)

            if int(row['KVP']) <= 120:
                lokpv.append(i)
            else:
                hikpv.append(i)
            if int(row['Exposure']) <= 154:
                lomas.append(i)
            else:
                himas.append(i)

    #########################
    ####body part subgroups##
    #########################
    # chespred,chesgts=[], []
    # abdpred, abdgts = [], []
    #
    # for i in chest:
    #     chespred.append(predmap[i])
    #     chesgts.append(labmap[i])
    #
    # for i in abd:
    #     abdgts.append(labmap[i])
    #     abdpred.append(predmap[i])
    #     if labmap[i]==0:
    #         print(i)
    # print(len(chesgts), len(abdpred))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(chesgts), np.array(chespred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(abdgts), np.array(abdpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    # #
    # # print(res.pvalue)
    #
    # # newdf=[]
    # # for i, j in zip(bootstrap_, bootstrap_1):
    # #     newdf.append([i,j])
    # # newdf=pd.DataFrame(newdf, columns=['ma', 'mb'])
    # # newdf.to_excel('./steato_extra/subgroups.xlsx')
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(chesgts), np.array(chespred),
    #                                                                   np.array(abdgts), np.array(abdpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    ####################
    ####slice thickness subgroups###
    ####################
    thinpred, thingts = [], []
    thickpred, thickgts = [], []

    for i in thick14:
        thinpred.append(predmap[i])
        thingts.append(labmap[i])

    for i in thick5:
        thickgts.append(labmap[i])
        thickpred.append(predmap[i])
    print(len(thingts), len(thickgts))

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(thingts), np.array(thinpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(thickgts), np.array(thickpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)
    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=30, permutation_type='samples', random_state=random_seed)
    #
    # print(res.pvalue)
    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(thingts), np.array(thinpred),
                                                                            np.array(thickgts), np.array(thickpred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()

    #########################
    ###########scanner#########
    ########################
    # gepred,gegts=[], []
    # opred, ogts = [], []
    # col=[]
    #
    # for i in philp:
    #     gepred.append(predmap[i])
    #     gegts.append(labmap[i])
    #     if i in abd:
    #         col.append(i)
    #     # if labmap[i]==0:
    #     #     print(i)
    #
    # for i in others:
    #     ogts.append(labmap[i])
    #     opred.append(predmap[i])
    # # import pdb
    # # pdb.set_trace()
    # print(len(gegts), len(ogts))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=False,
    # #                        n_resamples=1000, permutation_type='samples', random_state=random_seed)
    # #
    # # print(res.pvalue)
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
    #                                                                   np.array(ogts), np.array(opred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    #########################
    ##########exposure#########
    ########################
    gepred, gegts = [], []
    opred, ogts = [], []
    col = []

    for i in lomas:
        gepred.append(predmap[i])
        gegts.append(labmap[i])

    for i in himas:
        ogts.append(labmap[i])
        opred.append(predmap[i])

    print(len(gegts), len(ogts))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)

    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)

    # print(res.pvalue)

    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
                                                                            np.array(ogts), np.array(opred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()

    #########################
    ##########kvp#########
    ########################
    gepred, gegts = [], []
    opred, ogts = [], []
    col = []

    for i in lokpv:
        gepred.append(predmap[i])
        gegts.append(labmap[i])
        if i in abd:
            col.append(i)
        # if labmap[i]==0:
        #     print(i)

    for i in hikpv:
        ogts.append(labmap[i])
        opred.append(predmap[i])

    print(len(gegts), len(ogts))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)

    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)

    # print(res.pvalue)

    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
    #                                                                         np.array(ogts), np.array(opred))
    # print(p_value_bootstrap)
    import pdb
    pdb.set_trace()


def subgroup_int_ct_fibro():
    input_dir = './steato_extra/rocs/'
    with open(input_dir + 'internal_gt_preds_fibro.pkl', 'rb') as file:
        intercol = pickle.load(file)
    level = 3
    preds = intercol['s{}pred'.format(level)]['mama_boostdistill_first_fibro']
    gts = intercol['s{}gt'.format(level)]['mama_boostdistill_first_fibro']
    names = input_dir + 'mama_boostdistill_first_fibro/ext/names.npy'
    names = np.load(names)
    labels = input_dir + 'mama_boostdistill_first_fibro/ext/fiblabels.npy'
    labels = np.load(labels)
    zer = np.zeros(labels.shape)
    zer[labels >= level] = 1
    # labels = input_dir + 'mama_boostdistill_first/ext3/labels.npy'
    # labels = np.load(labels)
    labmap, predmap = {}, {}
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    namesfi = []
    for i, j in zip(zer, names):
        if j not in listban:
            labmap[j] = i
            namesfi.append(j)
    for i, j in zip(preds, namesfi):
        predmap[j] = i

    intnames = './steato_extra/rocs/mama_boostdistill_last/ext3/names.npy'
    listban = ['Patient_030.nii.gz', 'Patient_034.nii.gz', 'Patient_068.nii.gz']
    intnames = np.load(intnames)
    intli = []
    for i in intnames:
        if i not in listban:
            intli.append(i)
    df1 = pd.read_excel('./steato_extra/脂肪肝img.xlsx')
    df2 = pd.read_excel('./steato_extra/脂肪肝ext1_img.xlsx')
    df3 = pd.read_excel('./steato_extra/脂肪肝ext2_img.xlsx')
    thick14, thick5, chest, abd, timeint, philp, others, lokpv, hikpv, lomas, himas = [], [], [], [], [], [], [], [], [], [], []
    for i in intli:
        if 'Patient' in i:
            pid = int(i.split('_')[-1].split('.nii.gz')[0])
            row = df2.loc[df2['anonymize_ID'] == pid]
            thi = round(float(re.search(r'[-+]?\d*\.\d+|\d+', row['spacing'].values[0].split(',')[-1]).group()))
            if thi <= 4:
                thick14.append(i)
            else:
                thick5.append(i)
            bp = row['BodyPartExamined'].values[0]
            if 'CHEST' in bp:
                chest.append(i)
            else:
                abd.append(i)
            if int(row['KVP']) <= 120:
                lokpv.append(i)
            else:
                hikpv.append(i)
            if int(row['Exposure']) <= 154:
                lomas.append(i)
            else:
                himas.append(i)
            if isinstance(row['Manufacturer'], str):
                if row['Manufacturer'] == 'Philips':
                    philp.append(i)
                else:
                    others.append(i)
            else:
                if row['Manufacturer'].values[0] == 'Philips':
                    philp.append(i)
                else:
                    others.append(i)
        elif 'NC' in i:
            tar = [201, 2, '201_1', '201_2', '201_3']
            pid = int(i.split('_')[0])
            subdf = df1.loc[df1['anonymize_ID'] == pid]
            for _, row in subdf.iterrows():
                ser = row['series_no']
                if ser in tar:
                    thi = round(
                        float(re.search(r'[-+]?\d*\.\d+|\d+', row['spacing'].split(',')[-1]).group()))
                    if thi <= 4:
                        thick14.append(i)
                    else:
                        thick5.append(i)
                    bp = row['BodyPartExamined']
                    if 'CHEST' in bp or 'LUNG' in bp:
                        chest.append(i)
                    else:
                        abd.append(i)

                    if isinstance(row['Manufacturer'], str):
                        if row['Manufacturer'] == 'Philips':
                            philp.append(i)
                        else:
                            others.append(i)
                    else:
                        if row['Manufacturer'].values[0] == 'Philips':
                            philp.append(i)
                        else:
                            others.append(i)

                    if int(row['KVP']) <= 120:
                        lokpv.append(i)
                    else:
                        hikpv.append(i)
                    if int(row['Exposure']) <= 154:
                        lomas.append(i)
                    else:
                        himas.append(i)
        else:
            pid = i.split('.nii.gz')[0][7:]

            row = df3.loc[df3['series_no'] == pid]
            thi = round(float(re.search(r'[-+]?\d*\.\d+|\d+', row['spacing'].values[0].split(',')[-1]).group()))
            if thi <= 4:
                thick14.append(i)
            else:
                thick5.append(i)
            bp = row['BodyPartExamined'].values[0]
            if 'CHEST' in bp or 'LUNG' in bp:
                chest.append(i)
            else:
                abd.append(i)
            if isinstance(row['Manufacturer'], str):
                if row['Manufacturer'] == 'Philips':
                    philp.append(i)
                else:
                    others.append(i)
            else:
                if row['Manufacturer'].values[0] == 'Philips':
                    philp.append(i)
                else:
                    others.append(i)

            if int(row['KVP']) <= 120:
                lokpv.append(i)
            else:
                hikpv.append(i)
            if int(row['Exposure']) <= 154:
                lomas.append(i)
            else:
                himas.append(i)

    #########################
    ####body part subgroups##
    #########################
    # chespred,chesgts=[], []
    # abdpred, abdgts = [], []
    #
    # for i in chest:
    #     chespred.append(predmap[i])
    #     chesgts.append(labmap[i])
    #
    # for i in abd:
    #     abdgts.append(labmap[i])
    #     abdpred.append(predmap[i])
    #     # if labmap[i]==0:
    #     #     print(i)
    # print(len(chesgts), len(abdpred))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(chesgts), np.array(chespred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(abdgts), np.array(abdpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    # #
    # # print(res.pvalue)
    #
    # # newdf=[]
    # # for i, j in zip(bootstrap_, bootstrap_1):
    # #     newdf.append([i,j])
    # # newdf=pd.DataFrame(newdf, columns=['ma', 'mb'])
    # # newdf.to_excel('./steato_extra/subgroups.xlsx')
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(chesgts), np.array(chespred),
    #                                                                   np.array(abdgts), np.array(abdpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    ####################
    ####slice thickness subgroups###
    ####################
    thinpred, thingts = [], []
    thickpred, thickgts = [], []

    for i in thick14:
        thinpred.append(predmap[i])
        thingts.append(labmap[i])

    for i in thick5:
        thickgts.append(labmap[i])
        thickpred.append(predmap[i])
    print(len(thingts), len(thickgts))

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(thingts), np.array(thinpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(thickgts), np.array(thickpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)
    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=30, permutation_type='samples', random_state=random_seed)
    #
    # print(res.pvalue)
    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(thingts), np.array(thinpred),
                                                                            np.array(thickgts), np.array(thickpred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()
    #########################
    ###########scanner#########
    ########################
    # gepred,gegts=[], []
    # opred, ogts = [], []
    # col=[]
    #
    # for i in philp:
    #     gepred.append(predmap[i])
    #     gegts.append(labmap[i])
    #     if i in abd:
    #         col.append(i)
    #     # if labmap[i]==0:
    #     #     print(i)
    #
    # for i in others:
    #     ogts.append(labmap[i])
    #     opred.append(predmap[i])
    # # import pdb
    # # pdb.set_trace()
    # print(len(gegts), len(ogts))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    #
    # #print(res.pvalue)
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
    #                                                                   np.array(ogts), np.array(opred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    #########################
    ##########exposure#########
    ########################
    # gepred, gegts = [], []
    # opred, ogts = [], []
    # col = []
    #
    # for i in lomas:
    #     gepred.append(predmap[i])
    #     gegts.append(labmap[i])
    #
    # for i in himas:
    #     ogts.append(labmap[i])
    #     opred.append(predmap[i])
    #
    # print(len(gegts), len(ogts))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    #
    # # print(res.pvalue)
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
    #                                                                         np.array(ogts), np.array(opred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    #########################
    ##########kvp#########
    ########################
    gepred, gegts = [], []
    opred, ogts = [], []
    col = []

    for i in lokpv:
        gepred.append(predmap[i])
        gegts.append(labmap[i])
        if i in abd:
            col.append(i)
        # if labmap[i]==0:
        #     print(i)

    for i in hikpv:
        ogts.append(labmap[i])
        opred.append(predmap[i])

    print(len(gegts), len(ogts))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    #
    # # print(res.pvalue)
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
    #                                                                         np.array(ogts), np.array(opred))
    # print(p_value_bootstrap)
    import pdb
    pdb.set_trace()


def subgroup_ext_ct_stea():
    df = pd.read_excel('bioclinical_feat_update.xlsx', sheet_name='imputed')

    subdf = df[871:]
    extids = subdf['pid'].values.tolist()

    input_dir = './steato_extra/rocs/'

    with open(input_dir + 'external_gt_preds.pkl', 'rb') as file:
        extercol = pickle.load(file)

    level = 1
    preds = extercol['s{}pred'.format(level)]['MAOSS']
    gts = extercol['s{}gt'.format(level)]['MAOSS']

    labmap, predmap = {}, {}
    namesfi = []
    for i, j in zip(gts, extids):
        labmap[j] = i
        namesfi.append(j)
    for i, j in zip(preds, namesfi):
        predmap[j] = i

    extnames, extgt = './steato_extra/rocs/mama_boostdistill_last/gulou/names.npy', './steato_extra/rocs/mama_boostdistill_last/gulou/labels.npy'
    zheyinames, zheyigt = './steato_extra/rocs/mama_boostdistill_last/zheyi/names.npy', './steato_extra/rocs/mama_boostdistill_last/zheyi/labels.npy'
    extnames, extgt = np.load(extnames), np.load(extgt)
    zheyinames, zheyigt = np.load(zheyinames), np.load(zheyigt)
    listban = ['ID058', 'ID073']
    exclu = ['ID062_Series_5611.nii.gz', 'ID163_Series_8887.nii.gz', 'ID189_Series_9999.nii.gz',
             'ID191_Series_5594.nii.gz']
    gulou = []
    for bb in extnames:
        if bb not in exclu:
            if listban[0] not in bb or listban[1] not in bb:
                if len(bb.split('.')[0].split('_')[-1]) != 4:
                    gulou.append(bb)
    zheyi = []
    for bb in zheyinames:
        zheyi.append(bb)

    df1 = pd.read_excel('./steato_extra/gulou/thicknessstats.xlsx')
    df2 = pd.read_excel('./steato_extra/鼓楼医院数据收集.xlsx', sheet_name='患者信息')
    df21 = pd.read_excel('./steato_extra/鼓楼医院数据收集.xlsx', sheet_name='图像信息')
    thick14, thick5, chest, abd, timeint, GE, others, lokpv, hikpv, lomas, himas = [], [], [], [], [], [], [], [], [], [], []
    date_format = '%Y/%m/%d'
    for i, row in df1.iterrows():
        fna = row['fname']
        if fna.split('[')[-1].split(']')[0].split("'")[1] in gulou:
            curfna = fna.split('[')[-1].split(']')[0].split("'")[1]
            cid = curfna.split('_')[0]
            cseries = curfna.split('_')[-1].split('.')[0]
            if round(row['thickness']) <= 4:
                thick14.append(curfna)
            else:
                thick5.append(curfna)

            pid = int(fna.split('_')[0].split('ID')[-1])
            tarrow = df2.loc[df2['anonymize_ID'] == pid]
            tarrow1 = df21[(df21['anonymize_ID'] == cid) & (df21['series_no'] == cseries)]
            ctdes = tarrow['CT扫描时间'].values[0]
            if tarrow1['Manufacturer'].values[0] == 'GE MEDICAL SYSTEMS':
                GE.append(curfna)
            else:
                others.append(curfna)
            if int(tarrow1['KVP']) <= 120:
                lokpv.append(curfna)
            else:
                hikpv.append(curfna)

            if int(tarrow1['Exposure']) <= 196:
                lomas.append(curfna)
            else:
                himas.append(curfna)

            cttime = find_first_timestamp(ctdes)
            cttime = datetime.strptime(cttime, date_format)
            bp = find_all_substrings_containing_phrase(ctdes, '平扫CT')
            if len(bp) == 1:
                if '胸部' in bp[0]:
                    chest.append(curfna)
                else:
                    abd.append(curfna)
            else:
                abd.append(curfna)

    df3 = pd.read_excel('./steato_extra/zheyi_processed.xlsx', sheet_name='im_info')
    thick_14, thick_5, chest1, abd1, GE1, others1, lokpv1, hikpv1, lomas1, himas1 = [], [], [], [], [], [], [], [], [], []
    for i in zheyi:
        fna = i.split('_')[0]
        sern = int(i.split('_')[2].split('.nii.gz')[0])
        subdf = df3.loc[df3['Accession Number'] == fna]
        row = subdf.loc[subdf['Series Number'] == sern]
        if round(row['Slice Thickness'].values[0]) <= 4:
            thick_14.append(i)
        else:
            thick_5.append(i)
        bp = row['Study Description'].values[0]
        if 'Chest' in bp or 'lung' in bp:
            chest1.append(i)
        else:
            abd1.append(i)
        if row['Manufacturer'].values[0] == 'GE MEDICAL SYSTEMS':
            GE1.append(i)
        else:
            others1.append(i)
        if int(row['KVP']) <= 120:
            lokpv1.append(i)
        else:
            hikpv1.append(i)
        if int(row['Exposure']) <= 196:
            lomas.append(i)
        else:
            himas.append(i)

    thick14 += thick_14
    thick5 += thick_5
    chest += chest1
    abd += abd1
    GE += GE1
    others += others1
    lomas += lomas1
    himas += himas1
    lokpv += lokpv1
    hikpv += hikpv1
    #########################
    ####body part subgroups##
    #########################
    chespred, chesgts = [], []
    abdpred, abdgts = [], []

    for i in chest:
        chespred.append(predmap[i])
        chesgts.append(labmap[i])

    for i in abd:
        abdgts.append(labmap[i])
        abdpred.append(predmap[i])
        if labmap[i] == 0:
            print(i)
    print(len(chesgts), len(abdpred))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(chesgts), np.array(chespred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(abdgts), np.array(abdpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)

    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    #
    # print(res.pvalue)

    # newdf=[]
    # for i, j in zip(bootstrap_, bootstrap_1):
    #     newdf.append([i,j])
    # newdf=pd.DataFrame(newdf, columns=['ma', 'mb'])
    # newdf.to_excel('./steato_extra/subgroups.xlsx')

    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(chesgts), np.array(chespred),
                                                                            np.array(abdgts), np.array(abdpred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()

    ####################
    ####slice thickness subgroups###
    ####################
    # thinpred,thingts=[], []
    # thickpred, thickgts = [], []
    #
    # for i in thick14:
    #     thinpred.append(predmap[i])
    #     thingts.append(labmap[i])
    #
    # for i in thick5:
    #     thickgts.append(labmap[i])
    #     thickpred.append(predmap[i])
    # print(len(thingts), len(thickgts))
    #
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(thingts), np.array(thinpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(thickgts), np.array(thickpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=30, permutation_type='samples', random_state=random_seed)
    # #
    # # print(res.pvalue)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(thingts), np.array(thinpred),
    #                                                                         np.array(thickgts), np.array(thickpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    #########################
    ###########scanner#########
    ########################
    # gepred,gegts=[], []
    # opred, ogts = [], []
    # col=[]
    #
    # for i in GE:
    #     gepred.append(predmap[i])
    #     gegts.append(labmap[i])
    #     if i in abd:
    #         col.append(i)
    #     # if labmap[i]==0:
    #     #     print(i)
    #
    # for i in others:
    #     ogts.append(labmap[i])
    #     opred.append(predmap[i])
    # # import pdb
    # # pdb.set_trace()
    # print(len(gegts), len(ogts))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    #
    # #print(res.pvalue)
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
    #                                                                   np.array(ogts), np.array(opred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    #########################
    ##########exposure#########
    ########################
    # gepred, gegts = [], []
    # opred, ogts = [], []
    # col = []
    #
    # for i in lomas:
    #     gepred.append(predmap[i])
    #     gegts.append(labmap[i])
    #     if i in abd:
    #         col.append(i)
    #     # if labmap[i]==0:
    #     #     print(i)
    #
    # for i in himas:
    #     ogts.append(labmap[i])
    #     opred.append(predmap[i])
    #
    # print(len(gegts), len(ogts))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    #
    # # print(res.pvalue)
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
    #                                                                         np.array(ogts), np.array(opred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    #########################
    ##########kvp#########
    ########################
    gepred, gegts = [], []
    opred, ogts = [], []
    col = []

    for i in lokpv:
        gepred.append(predmap[i])
        gegts.append(labmap[i])
        if i in abd:
            col.append(i)
        # if labmap[i]==0:
        #     print(i)

    for i in hikpv:
        ogts.append(labmap[i])
        opred.append(predmap[i])

    print(len(gegts), len(ogts))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)

    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)

    # print(res.pvalue)

    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
                                                                            np.array(ogts), np.array(opred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()


def subgroup_pdff_ct_stea():
    pred = './steato_extra/rocs/mama_boostdistill_first/PDFF/probs.npy'
    label = './steato_extra/rocs/mama_boostdistill_first/PDFF/labels.npy'
    fnames = './steato_extra/rocs/mama_boostdistill_first/PDFF/names.npy'
    # ff = './steato_extar/rocs/mama_boostdistill_first/PDFF/ff.npy'
    pred, label, fnames = np.load(pred), np.load(label), np.load(fnames)
    prednew, labelnew, fnamesnew, ffcol = [], [], [], []
    for kk, vv, bb in zip(pred, label, fnames):
        prednew.append(kk.tolist())
        labelnew.append(vv)
        fnamesnew.append(bb)

    level = 3
    pred_sum, labelnew = np.sum(prednew, axis=1), np.array(labelnew)
    npze = np.zeros(labelnew.shape)
    npze[np.where(labelnew >= level)] = 1

    labmap, predmap = {}, {}
    namesfi = []
    for i, j in zip(npze, fnamesnew):
        labmap[j] = i
        namesfi.append(j)
    for i, j in zip(pred_sum, fnamesnew):
        predmap[j] = i
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(npze), np.array(pred_sum), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    scanmap = {}
    pattern = r'[\u4e00-\u9fff]+'
    thick = []
    gender, age = [], []
    scanner = []
    exposure = []
    kpv = []
    cids = []
    # tarids = []
    df1 = pd.read_excel('./steato_extra/pdff/anonymized_results1.xlsx')
    df2 = pd.read_excel('./steato_extra/pdff/anonymized_results2.xlsx')
    df3 = pd.read_excel('./steato_extra/pdff/anonymized_results3.xlsx')
    df4 = pd.read_excel('./steato_extra/pdff/anonymized_results4.xlsx')
    df = pd.read_excel('./steato_extra/pdff/PDFF_CT_gt.xlsx')

    for i, row in df1.iterrows():
        pid = row['case_id']
        # print(pid)
        result = re.findall(pattern, pid)
        pid = ''.join(result)
        bd = row['Body Part Examined']
        scanmap[pid] = bd

    for i, row in df2.iterrows():
        pid = row['case_id']
        # print(pid)
        result = re.findall(pattern, pid)
        pid = ''.join(result)
        bd = row['Body Part Examined']
        scanmap[pid] = bd

    for i, row in df3.iterrows():
        pid = row['case_id']
        # print(pid)
        result = re.findall(pattern, pid)
        pid = ''.join(result)
        bd = row['Body Part Examined']
        scanmap[pid] = bd

    for i, row in df4.iterrows():
        pid = row['case_id']
        # print(pid)
        result = re.findall(pattern, pid)
        pid = ''.join(result)
        bd = row['Body Part Examined']
        scanmap[pid] = bd
    merged_df = pd.concat([df1, df2, df3, df4], ignore_index=True)
    thick14, thick5, chest, abd, timeint, phil, others, lokpv, hikpv, lomas, himas = [], [], [], [], [], [], [], [], [], [], []
    for k in fnamesnew:
        if k == '4093QUJIANBEN2024-04-14-1027178507_series1.nii.gz':
            k = '4093秋检本2024-04-14-1027178507_series1.nii.gz'
            orik = '4093QUJIANBEN2024-04-14-1027178507_series1.nii.gz'
        else:
            orik = k
        result = re.findall(pattern, k)
        pid = ''.join(result)
        result1 = re.split(pattern, k)
        ids = int(result1[0])
        if ids < 10:
            newna = "00" + str(ids) + pid
        elif ids >= 10 and ids < 100:
            newna = "0" + str(ids) + pid
        else:
            newna = str(ids) + pid

        fna = k.split('_')[-1]
        matching_rows = merged_df[merged_df['case_id'].str.contains(newna, case=False, na=False)]
        if matching_rows.empty:
            print(k)

        for i, row in matching_rows.iterrows():
            if row['sequence_name'] == fna:
                cids.append(ids)
                cids.append(row['case_id'])
                if round(float(row['Slice Thickness'])) <= 4:
                    thick14.append(orik)
                else:
                    thick5.append(orik)
                if row['Manufacturer'] == 'Philips ':
                    phil.append(orik)
                else:
                    others.append(orik)
                exposure.append(orik)
                kpv.append(int(row['KVP']))

                if int(row['KVP']) <= 120:
                    lokpv.append(orik)
                else:
                    hikpv.append(orik)

                if int(row['Exposure']) <= 196:
                    lomas.append(orik)
                else:
                    himas.append(orik)
                if scanmap[pid] == 'CHEST ':
                    chest.append(orik)
                else:
                    abd.append(orik)

    #########################
    ####body part subgroups##
    #########################
    chespred, chesgts = [], []
    abdpred, abdgts = [], []

    for i in chest:
        chespred.append(predmap[i])
        chesgts.append(labmap[i])

    for i in abd:
        abdgts.append(labmap[i])
        abdpred.append(predmap[i])
        # if labmap[i]==0:
        #     print(i)
    print(len(chesgts), len(abdpred))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(chesgts), np.array(chespred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(abdgts), np.array(abdpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)

    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    #
    # print(res.pvalue)

    # newdf=[]
    # for i, j in zip(bootstrap_, bootstrap_1):
    #     newdf.append([i,j])
    # newdf=pd.DataFrame(newdf, columns=['ma', 'mb'])
    # newdf.to_excel('./steato_extra/subgroups.xlsx')

    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(chesgts), np.array(chespred),
                                                                            np.array(abdgts), np.array(abdpred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()

    ####################
    ####slice thickness subgroups###
    ####################
    # thinpred,thingts=[], []
    # thickpred, thickgts = [], []
    #
    # for i in thick14:
    #     thinpred.append(predmap[i])
    #     thingts.append(labmap[i])
    #
    # for i in thick5:
    #     thickgts.append(labmap[i])
    #     thickpred.append(predmap[i])
    # print(len(thingts), len(thickgts))
    #
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(thingts), np.array(thinpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(thickgts), np.array(thickpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=30, permutation_type='samples', random_state=random_seed)
    # #
    # # print(res.pvalue)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(thingts), np.array(thinpred),
    #                                                                         np.array(thickgts), np.array(thickpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    #########################
    ###########scanner#########
    ########################
    # gepred,gegts=[], []
    # opred, ogts = [], []
    # col=[]
    #
    # for i in phil:
    #     gepred.append(predmap[i])
    #     gegts.append(labmap[i])
    #     if i in abd:
    #         col.append(i)
    #     # if labmap[i]==0:
    #     #     print(i)
    #
    # for i in others:
    #     ogts.append(labmap[i])
    #     opred.append(predmap[i])
    # # import pdb
    # # pdb.set_trace()
    # print(len(gegts), len(ogts))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    #
    # #print(res.pvalue)
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
    #                                                                   np.array(ogts), np.array(opred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    #########################
    ##########exposure#########
    ########################
    gepred, gegts = [], []
    opred, ogts = [], []
    col = []

    for i in lomas:
        gepred.append(predmap[i])
        gegts.append(labmap[i])
        if i in abd:
            col.append(i)
        # if labmap[i]==0:
        #     print(i)

    for i in himas:
        ogts.append(labmap[i])
        opred.append(predmap[i])

    print(len(gegts), len(ogts))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)

    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)

    # print(res.pvalue)

    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
                                                                            np.array(ogts), np.array(opred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()

    #########################
    ##########kvp#########
    ########################
    gepred, gegts = [], []
    opred, ogts = [], []
    col = []

    for i in lokpv:
        gepred.append(predmap[i])
        gegts.append(labmap[i])
        if i in abd:
            col.append(i)
        # if labmap[i]==0:
        #     print(i)

    for i in hikpv:
        ogts.append(labmap[i])
        opred.append(predmap[i])

    print(len(gegts), len(ogts))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)

    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)

    # print(res.pvalue)

    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
                                                                            np.array(ogts), np.array(opred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()


def subgroup_ext_ct_fibro():
    df = pd.read_excel('bioclinical_feat_update.xlsx', sheet_name='imputed')

    subdf = df[871:]
    extids = subdf['pid'].values.tolist()

    input_dir = './steato_extra/rocs/'

    with open(input_dir + 'external_gt_preds_fibro1.pkl', 'rb') as file:
        extercol = pickle.load(file)

    level = 3
    preds = extercol['s{}pred'.format(level)]['mama_boostdistill_first_fibro']
    gts = extercol['s{}gt'.format(level)]['mama_boostdistill_first_fibro']

    labmap, predmap = {}, {}
    namesfi = []
    for i, j in zip(gts, extids):
        labmap[j] = i
        namesfi.append(j)
    for i, j in zip(preds, namesfi):
        predmap[j] = i

    extnames, extgt = './steato_extra/rocs/mama_boostdistill_last/gulou/names.npy', './steato_extra/rocs/mama_boostdistill_last/gulou/labels.npy'
    zheyinames, zheyigt = './steato_extra/rocs/mama_boostdistill_last/zheyi/names.npy', './steato_extra/rocs/mama_boostdistill_last/zheyi/labels.npy'
    extnames, extgt = np.load(extnames), np.load(extgt)
    zheyinames, zheyigt = np.load(zheyinames), np.load(zheyigt)
    listban = ['ID058', 'ID073']
    exclu = ['ID062_Series_5611.nii.gz', 'ID163_Series_8887.nii.gz', 'ID189_Series_9999.nii.gz',
             'ID191_Series_5594.nii.gz']
    gulou = []
    for bb in extnames:
        if bb not in exclu:
            if listban[0] not in bb or listban[1] not in bb:
                if len(bb.split('.')[0].split('_')[-1]) != 4:
                    gulou.append(bb)
    zheyi = []
    for bb in zheyinames:
        zheyi.append(bb)

    df1 = pd.read_excel('./steato_extra/gulou/thicknessstats.xlsx')
    df2 = pd.read_excel('./steato_extra/鼓楼医院数据收集.xlsx', sheet_name='患者信息')
    df21 = pd.read_excel('./steato_extra/鼓楼医院数据收集.xlsx', sheet_name='图像信息')
    thick14, thick5, chest, abd, timeint, GE, others, lokpv, hikpv, lomas, himas = [], [], [], [], [], [], [], [], [], [], []
    date_format = '%Y/%m/%d'
    for i, row in df1.iterrows():
        fna = row['fname']
        if fna.split('[')[-1].split(']')[0].split("'")[1] in gulou:
            curfna = fna.split('[')[-1].split(']')[0].split("'")[1]
            cid = curfna.split('_')[0]
            cseries = curfna.split('_')[-1].split('.')[0]
            if round(row['thickness']) <= 4:
                thick14.append(curfna)
            else:
                thick5.append(curfna)

            pid = int(fna.split('_')[0].split('ID')[-1])
            tarrow = df2.loc[df2['anonymize_ID'] == pid]
            tarrow1 = df21[(df21['anonymize_ID'] == cid) & (df21['series_no'] == cseries)]
            ctdes = tarrow['CT扫描时间'].values[0]
            if tarrow1['Manufacturer'].values[0] == 'GE MEDICAL SYSTEMS':
                GE.append(curfna)
            else:
                others.append(curfna)
            if int(tarrow1['KVP']) <= 120:
                lokpv.append(curfna)
            else:
                hikpv.append(curfna)

            if int(tarrow1['Exposure']) <= 196:
                lomas.append(curfna)
            else:
                himas.append(curfna)

            cttime = find_first_timestamp(ctdes)
            cttime = datetime.strptime(cttime, date_format)
            bp = find_all_substrings_containing_phrase(ctdes, '平扫CT')
            if len(bp) == 1:
                if '胸部' in bp[0]:
                    chest.append(curfna)
                else:
                    abd.append(curfna)
            else:
                abd.append(curfna)

    df3 = pd.read_excel('./steato_extra/zheyi_processed.xlsx', sheet_name='im_info')
    thick_14, thick_5, chest1, abd1, GE1, others1, lokpv1, hikpv1, lomas1, himas1 = [], [], [], [], [], [], [], [], [], []
    for i in zheyi:
        fna = i.split('_')[0]
        sern = int(i.split('_')[2].split('.nii.gz')[0])
        subdf = df3.loc[df3['Accession Number'] == fna]
        row = subdf.loc[subdf['Series Number'] == sern]
        if round(row['Slice Thickness'].values[0]) <= 4:
            thick_14.append(i)
        else:
            thick_5.append(i)
        bp = row['Study Description'].values[0]
        if 'Chest' in bp or 'lung' in bp:
            chest1.append(i)
        else:
            abd1.append(i)
        if row['Manufacturer'].values[0] == 'GE MEDICAL SYSTEMS':
            GE1.append(i)
        else:
            others1.append(i)
        if int(row['KVP']) <= 120:
            lokpv1.append(i)
        else:
            hikpv1.append(i)
        if int(row['Exposure']) <= 196:
            lomas.append(i)
        else:
            himas.append(i)

    thick14 += thick_14
    thick5 += thick_5
    chest += chest1
    abd += abd1
    GE += GE1
    others += others1
    lomas += lomas1
    himas += himas1
    lokpv += lokpv1
    hikpv += hikpv1

    #########################
    ####body part subgroups##
    #########################
    # chespred,chesgts=[], []
    # abdpred, abdgts = [], []
    #
    # for i in chest:
    #     chespred.append(predmap[i])
    #     chesgts.append(labmap[i])
    #
    # for i in abd:
    #     abdgts.append(labmap[i])
    #     abdpred.append(predmap[i])
    #     if labmap[i]==0:
    #         print(i)
    # print(len(chesgts), len(abdpred))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(chesgts), np.array(chespred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(abdgts), np.array(abdpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    # #
    # # print(res.pvalue)
    # # newdf=[]
    # # for i, j in zip(bootstrap_, bootstrap_1):
    # #     newdf.append([i,j])
    # # newdf=pd.DataFrame(newdf, columns=['ma', 'mb'])
    # # newdf.to_excel('./steato_extra/subgroups.xlsx')
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(chesgts), np.array(chespred),
    #                                                                   np.array(abdgts), np.array(abdpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    ####################
    ####slice thickness subgroups###
    ####################
    # thinpred,thingts=[], []
    # thickpred, thickgts = [], []
    #
    # for i in thick14:
    #     thinpred.append(predmap[i])
    #     thingts.append(labmap[i])
    #
    # for i in thick5:
    #     thickgts.append(labmap[i])
    #     thickpred.append(predmap[i])
    # print(len(thingts), len(thickgts))
    #
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(thingts), np.array(thinpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(thickgts), np.array(thickpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=30, permutation_type='samples', random_state=random_seed)
    # #
    # # print(res.pvalue)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(thingts), np.array(thinpred),
    #                                                                         np.array(thickgts), np.array(thickpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    #########################
    ###########scanner#########
    ########################
    # gepred,gegts=[], []
    # opred, ogts = [], []
    # col=[]
    #
    # for i in GE:
    #     gepred.append(predmap[i])
    #     gegts.append(labmap[i])
    #     if i in abd:
    #         col.append(i)
    #     # if labmap[i]==0:
    #     #     print(i)
    #
    # for i in others:
    #     ogts.append(labmap[i])
    #     opred.append(predmap[i])
    # # import pdb
    # # pdb.set_trace()
    # print(len(gegts), len(ogts))
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    #
    # lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
    #     np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_1)
    #
    # # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    # #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)
    #
    # #print(res.pvalue)
    #
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
    #                                                                   np.array(ogts), np.array(opred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    #########################
    ##########exposure#########
    ########################
    gepred, gegts = [], []
    opred, ogts = [], []
    col = []

    for i in lomas:
        gepred.append(predmap[i])
        gegts.append(labmap[i])
        if i in abd:
            col.append(i)
        # if labmap[i]==0:
        #     print(i)

    for i in himas:
        ogts.append(labmap[i])
        opred.append(predmap[i])

    print(len(gegts), len(ogts))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)

    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)

    # print(res.pvalue)

    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
                                                                            np.array(ogts), np.array(opred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()

    #########################
    ##########kvp#########
    ########################
    gepred, gegts = [], []
    opred, ogts = [], []
    col = []

    for i in lokpv:
        gepred.append(predmap[i])
        gegts.append(labmap[i])
        if i in abd:
            col.append(i)
        # if labmap[i]==0:
        #     print(i)

    for i in hikpv:
        ogts.append(labmap[i])
        opred.append(predmap[i])

    print(len(gegts), len(ogts))
    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(gegts), np.array(gepred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_1 = bootstrap_confidence_interval_robust_oversample(
        np.array(ogts), np.array(opred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_1)

    # res = permutation_test((bootstrap_, bootstrap_1), statistic, vectorized=True,
    #                        n_resamples=10000, permutation_type='samples', random_state=random_seed)

    # print(res.pvalue)

    print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(gegts), np.array(gepred),
                                                                            np.array(ogts), np.array(opred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()




def subgroup_ext_fibro():
    df = pd.read_excel('bioclinical_feat_update.xlsx', sheet_name='imputed')
    subdf = df[871:]
    extids = subdf['pid'].values.tolist()

    input_dir = './steato_extra/rocs/'

    with open(input_dir + 'external_gt_preds_fibro1.pkl', 'rb') as file:
        extercol = pickle.load(file)

    level = 2
    preds = extercol['s{}pred'.format(level)]['mama_boostdistill_first_fibro']
    gts = extercol['s{}gt'.format(level)]['mama_boostdistill_first_fibro']

    labmap, predmap = {}, {}
    namesfi = []
    for i, j in zip(gts, extids):
        labmap[j] = i
        namesfi.append(j)
    for i, j in zip(preds, namesfi):
        predmap[j] = i

    female = subdf.loc[subdf['sex'] == 0]
    male = subdf.loc[subdf['sex'] == 1]

    ###################
    ####sex subgroups##
    ###################
    # femalelist = female['pid'].values.tolist()
    # malelist = male['pid'].values.tolist()
    # fempred, femgts = [], []
    # malepred, malegts = [], []
    # print(len(female), len(male))
    #
    # for i in femalelist:
    #     fempred.append(predmap[i])
    #     femgts.append(labmap[i])
    #
    # for i in malelist:
    #     malegts.append(labmap[i])
    #     malepred.append(predmap[i])
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(femgts), np.array(fempred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(malegts), np.array(malepred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(femgts), np.array(fempred),
    #                                                                         np.array(malegts), np.array(malepred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    #####################
    #####age subgroups###
    #####################
    # low= subdf[subdf['age']< 50]
    # mid = subdf[(subdf['age'] >= 40) & (subdf['age'] < 60)]
    # high= subdf[subdf['age'] >= 50]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # #midlist = mid['pid'].values.tolist()
    # highlist= high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # tar=[]
    # mal= male['pid'].values.tolist()
    # fem= female['pid'].values.tolist()
    # for key in high['pid'].values:
    #     #lab= labmap[key]
    #     #if lab==0:
    #     if key in fem:
    #         tar.append(key)
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(midgts), np.array(midpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                  np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # #########################
    # ########### bmi#########
    # ########################
    # low = subdf[subdf['BMI'] < 30]
    # mid = subdf[(subdf['BMI'] >= 18.5) & (subdf['age'] < 35)]
    # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # for i in midlist:
    #     midgts.append(labmap[i])
    #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()

    ############################
    ###########diabetes#########
    ############################
    low = subdf[subdf['GLU0'] < 5.6]
    high = subdf[subdf['GLU0'] >= 5.6]
    print(len(low), len(high))

    lowlist = low['pid'].values.tolist()
    highlist = high['pid'].values.tolist()

    lowpred, lowgts = [], []
    highpred, highgts = [], []

    for i in lowlist:
        lowpred.append(predmap[i])
        lowgts.append(labmap[i])

    for i in highlist:
        highgts.append(labmap[i])
        highpred.append(predmap[i])

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
                                                                            np.array(lowgts), np.array(lowpred))
    print(p_value_bootstrap)

    import pdb
    pdb.set_trace()
    # ###############################
    # ###########dyslipidemia#########
    # ########################
    # low = subdf[subdf['TG'] < 2.3]
    # #high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # #high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    # high = subdf[(subdf['TG'] >=2.3)]
    # #high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    # # tar=[]
    # # mal= male['pid'].values.tolist()
    # # fem= female['pid'].values.tolist()
    # # for key in low['pid'].values:
    # #     #lab= labmap[key]
    # #     #if lab==0:
    # #     if key not in fem and key in mal:
    # #         tar.append(key)
    #
    #
    # lowlist = low['pid'].values.tolist()
    # #midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # ###############################
    # ###########MetS#########
    # ########################

    # femalsubdf= subdf[subdf['sex'] ==0]
    # malsubdf = subdf[subdf['sex'] == 1]
    #
    #
    # #fedf = femalsubdf[(femalsubdf['TG'] >=1.7) & (femalsubdf['GLU0'] >= 5.6) ]
    # fedf1 = femalsubdf[(femalsubdf['TG'] >= 1.7) & (femalsubdf['HDL.C'] < 1.29)]
    # fedf2 = femalsubdf[(femalsubdf['GLU0'] >= 5.6) & (femalsubdf['HDL.C'] < 1.29)]
    # #maldf = malsubdf[(malsubdf['TG'] >= 1.7) & (malsubdf['GLU0'] >= 5.6)]
    # maldf1 = malsubdf[(malsubdf['TG'] >= 1.7) & (malsubdf['HDL.C'] < 1.03)]
    # maldf2 = malsubdf[(malsubdf['GLU0'] >= 5.6) & (malsubdf['HDL.C'] < 1.03)]
    # #df= pd.concat([fedf, maldf], axis=0, ignore_index=True)
    # df1 = pd.concat([fedf1, maldf1], axis=0, ignore_index=True)
    # df2 = pd.concat([fedf2, maldf2], axis=0, ignore_index=True)
    # #intersection_df_df1 = pd.merge(df, df1, how='inner')
    # #Find intersection of the above result with df2
    # #high = pd.merge(intersection_df_df1, df2, how='inner')
    # combined = pd.concat([df1, df2])
    # # Drop duplicates to get the union
    # high = combined.drop_duplicates().reset_index(drop=True)
    # # high=df1
    # merged = subdf.merge(high, how='left',indicator=True)
    # # Filter rows that are only in df (i.e., 'left_only')
    # low = merged[merged['_merge'] == 'left_only'].drop(columns='_merge')
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    # # import pdb
    # # pdb.set_trace()
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # # ###############################
    # # ###########alt#########
    # # ########################
    # low = subdf[subdf['ALT'] <= 40]
    # # high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # # high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    # high = subdf[subdf['ALT'] > 40]
    # # high = subdf[subdf['BMI'] >= 30]
    # print(len(low), len(high))
    #
    # lowlist = low['pid'].values.tolist()
    # # midlist = mid['pid'].values.tolist()
    # highlist = high['pid'].values.tolist()
    #
    # lowpred, lowgts = [], []
    # midpred, midgts = [], []
    # highpred, highgts = [], []
    #
    # for i in lowlist:
    #     lowpred.append(predmap[i])
    #     lowgts.append(labmap[i])
    #
    # # for i in midlist:
    # #     midgts.append(labmap[i])
    # #     midpred.append(predmap[i])
    #
    # for i in highlist:
    #     highgts.append(labmap[i])
    #     highpred.append(predmap[i])
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    #
    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    #
    # # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    # #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # # )
    # # auc = np.mean(bootstrap_)
    # # print(auc, lower_ci, upper_ci)
    # lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
    #                                                                         np.array(lowgts), np.array(lowpred))
    # print(p_value_bootstrap)
    # import pdb
    # pdb.set_trace()
    # ###############################
    # ###########ast#########
    # ########################
    low = subdf[subdf['AST'] <= 40]
    # high = subdf[(subdf['CHOL'] >=6.2) & (subdf['TG'] >= 2.3) & (subdf['HDL.C'] < 1)& (subdf['LDL.C'] >= 4.2)]
    # high = subdf[(subdf['HDL.C'] < 1) & (subdf['LDL.C'] >= 4.2)]
    high = subdf[subdf['AST'] > 40]
    # high = subdf[subdf['BMI'] >= 30]
    print(len(low), len(high))

    lowlist = low['pid'].values.tolist()
    # midlist = mid['pid'].values.tolist()
    highlist = high['pid'].values.tolist()

    lowpred, lowgts = [], []
    midpred, midgts = [], []
    highpred, highgts = [], []

    for i in lowlist:
        lowpred.append(predmap[i])
        lowgts.append(labmap[i])

    # for i in midlist:
    #     midgts.append(labmap[i])
    #     midpred.append(predmap[i])

    for i in highlist:
        highgts.append(labmap[i])
        highpred.append(predmap[i])

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(lowgts), np.array(lowpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)

    lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval_robust_oversample(
        np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    )
    auc = np.mean(bootstrap_)
    print(auc, lower_ci, upper_ci)

    # lower_ci, upper_ci, bootstrap_ = bootstrap_confidence_interval(
    #     np.array(highgts), np.array(highpred), metrics.roc_auc_score, iterations=1000, ci=95
    # )
    # auc = np.mean(bootstrap_)
    # print(auc, lower_ci, upper_ci)
    lower_ci, upper_ci, p_value_bootstrap = bootstrap_auc_difference_robust(np.array(highgts), np.array(highpred),
                                                                            np.array(lowgts), np.array(lowpred))
    print(p_value_bootstrap)
    import pdb
    pdb.set_trace()



if __name__ == "__main__":


    #############################
    ####comparison stota models##
    ############################
    ####int###
    resmp,tn, fp, fn, tp, bgt, pred= comparison_exp(source='internal', modelna='multiprompt', lev=1)
    resmp1, tn1, fp1, fn1, tp1, bgt1, pred1 = comparison_exp(source='internal', modelna='mama_boostdistill_first', lev=1)
    z_score, p_value  = Delong_test(bgt, pred, pred1)
    #####ext###
    # resmp,tn, fp, fn, tp, bgt, pred= comparison_exp(source='external', modelna='multiprompt', lev=1)
    # resmp1, tn1, fp1, fn1, tp1, bgt1, pred1 = comparison_exp(source='external', modelna='mama_boostdistill_first', lev=1)
    # z_score, p_value  = Delong_test(bgt, pred, pred1)
    # print(p_value)
    #####pdff###
    # resmp,tn, fp, fn, tp, bgt, pred= comparison_exp(source='pdff', modelna='multiprompt', lev=1)
    # resmp1, tn1, fp1, fn1, tp1, bgt1, pred1 = comparison_exp(source='pdff', modelna='mama_boostdistill_first', lev=1)
    # z_score, p_value  = Delong_test(bgt, pred, pred1)
    # print(resmp)
    # print(p_value)

    #########################
    ######maoss vs pdff######
    #########################
    # plot_linear_regerssion()
    # bland_altman_analysis()

    #######################
    ####PLOT ROCS&metrics##
    #######################
    # plot_int_ext_fig_fibrosis(source='internal')
    # plot_int_ext_fig_fibrosis(source='external')
    # plot_int_ext_fig(source='external')
    # plot_roc_external_fibrosis()
    # plot_roc_internal_fibrosis()
    # plot_roc_internal()
    # plot_roc_external()
    # subgroup_int_stea()
    # subgroup_ext_stea()
    # subgroup_int_fibro()
    # subgroup_ext_fibro()
    # get_ct_char() ####get ct characteristics
    # subgroup_int_ct_stea()
    # subgroup_int_ct_fibro()
    # subgroup_ext_ct_stea()
    # subgroup_pdff_ct_stea()
    # subgroup_ext_ct_fibro()
    ############################
    ####single markers metrics##
    ############################
    # compare_with_ctsoc_internal()
    # compare_with_ctsoc_external()

    # ########################
    # ###plot reader roc #####
    # ########################
    ##mean metric##
    ##mwores, mwres = w_wo_ai(enable_mean=True)
    ###all metric##
    # _, _, _, _, _, _= get_reader_operationpoint()
    # wores, wres, wores1, wres1,  wores2,  wres2= w_wo_ai(enable_mean=False)
    # tarind=2 # 0:>=s1, 1:>=s2, 2: s3
    # plot_embed_roc('MAOSS', tarind)
    # plot_individual_reader_bar(level=3)
    # plot_individual_triangle(level=1)
    # get_MCMR_dataframe()
    # barplot_w_woai()

    ####MAPPING ROIs####
    # im_grad_mapping()
    ###############
    ####plot tsne##
    ###############
    # plot_tsne()

    #####################
    ##plot real-world####
    #####################
    # plot_rwdata_distribute()
    # plot_rw_res()
    # rw_res_stratify()
    # rw_res_stratify_scanner()
    # plot_contigency_table('jz')

    #####################
    ##risk stratify######
    #####################
    # risk_stratify_cap()
    # sen, ppv, fpr, npv= risk_stratify_moss(source='cap', maoss_thre=1.6)
    # sen, ppv, fpr, npv= risk_stratify_moss(source='cap_fib', maoss_thre=1.6)
    # sen, ppv, fpr, npv= risk_stratify_moss(source='cap_fib_lsm', maoss_thre=1.6)
    # sen, ppv, fpr, npv= risk_stratify_moss(source='cap_fib_lsm', maoss_thre=1.6)
    # sen, ppv, fpr, npv = risk_stratify_moss(source='moss', maoss_thre=1.6)
    # sen, ppv, fpr, npv = risk_stratify_moss(source='moss', maoss_thre=1.6,fib_thre=1.7)
    # sen1, ppv1, fpr1, npv1 = risk_stratify_moss(source='moss_fib', maoss_thre=1.6,fib_thre=1.7)
    # sen1, ppv1, fpr1, npv1 = risk_stratify_moss(source='moss_fib_fast', maoss_thre=1.6, fib_thre=1.7)
    # plot_risk_barplot()










