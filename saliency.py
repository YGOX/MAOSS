from torch import nn
import torch
import numpy as np
import os
from models import mama_biodist
from datasets.dataset_custom import test_maoss
from torch.utils.data import DataLoader
import argparse
import cv2
import SimpleITK as sitk
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()

parser.add_argument('--test_path', type=str,
                    default='../data/', help='path to test CT processed')
parser.add_argument('--ctbio_path', type=str,
                    default='../data/res.json', help='path to json containg extracted CT biomarkers')
parser.add_argument('--labo_path', type=str,
                    default='../data/test_dataset.xlsx', help='path to json containg laborotary results')
parser.add_argument('--roi_path', type=str,
                    default='../data/roi/', help='path to npy files containing liver ROI and masks')
parser.add_argument('--model_path', type=str,
                    default=[
                        '../data/models/fold_0.pth',
                        '../data/models/fold_1.pth',
                        '../data/models/fold_2.pth',
                        '../data/models/fold_3.pth',
                        '../data/models/fold_4.pth'], help='xvalidated models')
parser.add_argument('--res_path', type=str,
                    default='../results/', help='result save to the path')
parser.add_argument('--saliency_type', type=str,
                    default='integrate', help='interagted gradients or single backward grads')
args = parser.parse_args()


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


def calculate_outputs_and_gradients_singleback(inputs, biofeats, miss_batch, model, target_label_idx, mode='max',
                                               cuda=False):
    # do the pre-processing
    predict_idx = None
    gradients = []
    outputs = []

    inputs.requires_grad_()
    # output = model(inputs, 0)
    age, sex, lab = biofeats[:, 0].unsqueeze(1).unsqueeze(2), biofeats[:, 1].unsqueeze(1).unsqueeze(
        2), biofeats[:, 2:].unsqueeze(2)
    output = model(inputs, lab, sex, age, miss_batch)
    pred_prob = output[0].detach().cpu().numpy()

    if mode == 'max':
        for i in range(pred_prob.shape[0]):
            aa = np.expand_dims(pred_prob[i], axis=0)
            target_label_idx = prediction2label(aa, 0.9)
        output = output[0]
        outputs.append(output.tolist())
        # output = F.softmax(output[0], dim=1)
        # if target_label_idx is None:
        #     target_label_idx = torch.argmax(output, 1).item()
        index = np.ones((output.size()[0], 1)) * target_label_idx
        index = torch.tensor(index, dtype=torch.int64)
        if cuda:
            # index = index.cuda()
            index = index.cuda(device='cuda:1', non_blocking=True)
        output = output.gather(1, index)

    else:
        output = output[0].sum()
    # clear grad
    model.zero_grad()
    output.backward()
    gradients = inputs.grad.detach().cpu().numpy()[0]

    return gradients, pred_prob


def calculate_outputs_and_gradients(inputs, biofeats, miss_batch, model, target_label_idx, cuda=False):
    # do the pre-processing
    predict_idx = None
    gradients = []
    outputs = []
    for input in inputs:

        input.requires_grad_()
        # output = model(input, 0)
        age, sex, lab = biofeats[:, 0].unsqueeze(1).unsqueeze(2), biofeats[:, 1].unsqueeze(1).unsqueeze(
            2), biofeats[:, 2:].unsqueeze(2)
        output = model(input, lab, sex, age, miss_batch)
        pred_prob = output[0].detach().cpu().numpy()

        for i in range(pred_prob.shape[0]):
            aa = np.expand_dims(pred_prob[i], axis=0)
            target_label_idx = prediction2label(aa, 0.9)
        output = output[0]
        outputs.append(output.tolist())
        # output = F.softmax(output[0], dim=1)
        # if target_label_idx is None:
        #     target_label_idx = torch.argmax(output, 1).item()
        index = np.ones((output.size()[0], 1)) * target_label_idx
        index = torch.tensor(index, dtype=torch.int64)
        if cuda:
            index = index.cuda()
        # output = output.gather(1, index)
        output = output[0].sum()
        # clear grad
        model.zero_grad()
        output.backward()
        gradient = input.grad.detach().cpu().numpy()[0]
        gradients.append(gradient)
    gradients = np.array(gradients)
    finaoutput = np.array(outputs).mean(0)
    return gradients, target_label_idx, finaoutput


def integrated_gradients(inputs, biofeats, miss_batch, model, target_label_idx, predict_and_gradients, baseline,
                         steps=50, cuda=False):
    if baseline is None:
        baseline = 0 * inputs
    baseline = torch.tensor(baseline).to(torch.float32).cuda(non_blocking=True)
    # scale inputs and compute gradients
    scaled_inputs = [baseline + (float(i) / steps) * (inputs - baseline) for i in range(0, steps + 1)]
    grads, _, outs = predict_and_gradients(scaled_inputs, biofeats, miss_batch, model, target_label_idx, cuda)
    avg_grads = np.average(grads[:-1], axis=0)
    # avg_grads = np.transpose(avg_grads, (1, 2, 0))

    delta_X = (inputs - baseline).detach().squeeze(0).cpu().numpy()
    # delta_X = np.transpose(delta_X, (1, 2, 0))
    integrated_grad = delta_X * avg_grads
    return integrated_grad, outs


def random_baseline_integrated_gradients(inputs, biofeats, miss_batch, model, target_label_idx, predict_and_gradients,
                                         steps, num_random_trials, cuda):
    all_intgrads = []
    outputs = []
    for i in range(num_random_trials):
        integrated_grad, outs = integrated_gradients(inputs, biofeats, miss_batch, model, target_label_idx,
                                                     predict_and_gradients, baseline=np.random.random(inputs.shape),
                                                     steps=steps, cuda=cuda)
        all_intgrads.append(integrated_grad)
        outputs.append(outs.tolist()[0])
        print('the trial number is: {}'.format(i))
    avg_intgrads = np.average(np.array(all_intgrads), axis=0)
    avg_outs = np.average(np.array(outputs), axis=0)
    return avg_intgrads, avg_outs


def get_saliency():
    test_data = test_maoss(base_dir=args.test_path, is_train=False, json_dir=args.ctbio_path,
                           excel_dir=args.labo_path)

    test_loader = DataLoader(test_data, batch_size=1, shuffle=False, num_workers=2)

    model_col = args.model_path
    actimaps = []
    preds = []
    lossall = []

    for p in model_col:
        args.teacher_path = p
        print(p)
        model = mama_biodist(pretrained=False, arguments=args)
        checkpoint = torch.load(
            p,
            map_location="cpu"
        )
        model.load_state_dict(checkpoint)
        num_gpus = torch.cuda.device_count()
        device = torch.device("cuda:0")
        model.to(device)
        model.eval()
        pred = []
        label = []
        name = []
        maps = []
        lossfold = []

        for i_batch, sampled_batch in enumerate(test_loader):

            image_batch, label_batch, biofeats, miss_batch, case_name = sampled_batch['image'], sampled_batch['label'], \
                sampled_batch['bio'], sampled_batch['miss'], \
                sampled_batch['fname']

            image_batch, label_batch, biofeats, miss_batch = image_batch.to(torch.float32).cuda(
                non_blocking=True), label_batch.to(torch.float32).cuda(non_blocking=True), biofeats.to(
                torch.float32).cuda(
                non_blocking=True), miss_batch.to(torch.float32).cuda(non_blocking=True)

            image_batch, biofeats, miss_batch = image_batch.to(torch.float32).cuda(device='cuda:0',
                                                                                   non_blocking=True), biofeats.to(
                torch.float32).cuda(device='cuda:0', non_blocking=True), miss_batch.to(torch.float32).cuda(
                device='cuda:0', non_blocking=True)

            if args.saliency_type == 'integrate':
                grad, output = random_baseline_integrated_gradients(image_batch, biofeats, miss_batch, model, None,
                                                                    calculate_outputs_and_gradients, steps=50,
                                                                    num_random_trials=10, cuda=True)

            else:
                grad, output = calculate_outputs_and_gradients_singleback(image_batch, biofeats, miss_batch, model,
                                                                          None, mode='sum', cuda=True)

            activation_map = grad

            maps.append(activation_map)
            output0 = output.tolist()
            pred += output0
            name += case_name
        actimaps.append(maps)
        preds.append(pred)

    probs = np.array(preds).mean(axis=0)
    actimaps = np.array(actimaps).mean(axis=0)
    lossall = np.array(lossall).mean(axis=0)

    if not os.path.exists(args.res_path):
        os.makedirs(args.res_path)

    np.save(args.res_path + 'grad_probs.npy', probs)
    np.save(args.res_path + 'names.npy', name)
    np.save(args.res_path + 'grad_mean.npy', actimaps)


def visulize_saliency():
    saliency = np.load(args.res_path + 'grad_mean.npy')
    probs = np.load(args.res_path + 'grad_probs.npy')
    names = np.load(args.res_path + 'names.npy')

    ctpath = args.test_path
    save_img = args.res_path + 'inte_step50_nrt10_maoss/'
    if not os.path.exists(save_img):
        os.mkdir(save_img)
    fig, ax = plt.subplots()
    fig.tight_layout()

    newdf = []

    for pat in range(names.shape[0]):
        vol = load_sitk_vol(os.path.join(ctpath, names[pat]))
        image = sitk.GetArrayFromImage(vol)
        attn = saliency[pat, 0]
        posgrad = np.where(attn > 0, attn, 0)
        neggrad = np.abs(np.where(attn < 0, attn, 0))

        spacing = vol.GetSpacing()
        origin = vol.GetOrigin()
        direc = vol.GetDirection()
        new_image = sitk.GetImageFromArray(attn)

        new_image.SetSpacing(spacing)
        new_image.SetOrigin(origin)
        new_image.SetDirection(direc)
        output_file_path = save_img + names[pat]

        sitk.WriteImage(new_image, output_file_path)


def overlay_heatmap_image():
    cpath = args.test_path
    apath = args.res_path + 'inte_step50_nrt10_maoss/'
    outpath = args.res_path
    nii_gz_files = get_nii_gz_files(cpath)

    for fi in nii_gz_files:

        fname = fi.split('/')[-1]
        roi_mask = args.roi_path + +fname + '.npy'
        roimask = np.load(roi_mask, allow_pickle=True)
        attn = load_sitk_vol(os.path.join(os.path.join(apath, fname)))
        attn = sitk.GetArrayFromImage(attn)
        attn = np.abs(attn)
        tar_axis = 1
        fnapre = {0: 'axis', 1: 'cor', 2: 'segi'}
        savepath = outpath + fname + '/'
        if not os.path.exists(savepath):
            os.mkdir(savepath)
        fig, ax = plt.subplots()
        fig.tight_layout()

        for i in range(roimask.shape[tar_axis + 1]):
            if tar_axis == 0:
                oriim = roimask[1, i, :, :]
                cim = roimask[0, i, :, :].astype(np.uint8) * 255
            elif tar_axis == 1:
                oriim = roimask[1, :, i, :]
                cim = roimask[0, :, i, :].astype(np.uint8) * 255
            else:
                oriim = roimask[1, :, :, i]
                cim = roimask[0, :, :, i].astype(np.uint8) * 255

            # gaussian smoothing liver roi boundary（kernel_size adjustable）
            blurred_image = cv2.GaussianBlur(cim, (5, 5), 0)

            # canny edge detector
            edges = cv2.Canny(blurred_image, 100, 200)

            # dilation edges to fill jagged gaps
            kernel = np.ones((5, 5), np.uint8)
            dilated_edges = cv2.dilate(edges, kernel, iterations=1)
            result_image = np.where(cv2.bitwise_or(blurred_image, dilated_edges) > 1, 1, 0)
            # apply to liver image make the liver boundary smooth
            result_img = oriim * result_image

            ax.imshow(result_img, cmap='gray', vmin=0.4, vmax=0.6, aspect='auto')
            if tar_axis == 0:
                im = ax.imshow(oriim * attn[i, :, :], aspect='auto', cmap='jet', alpha=0.4)
            elif tar_axis == 1:
                im = ax.imshow(oriim * attn[:, i, :], aspect='auto', cmap='jet', alpha=0.4)
            else:
                im = ax.imshow(oriim * attn[:, :, i], aspect='auto', cmap='jet', alpha=0.4)
            ax.axis('off')
            fig.savefig(os.path.join(savepath, 'mask{}_{}.jpg'.format(fnapre[tar_axis], i)), bbox_inches='tight')
            print(savepath, i)


if __name__ == "__main__":
    #########################################
    ##step1: calculate integrated gradients##
    #########################################
    get_saliency()
    #############################
    ##step2: visualize saliency##
    #############################
    visulize_saliency()
    ################################
    ##step3: overlay saliency maps##
    ################################
    overlay_heatmap_image()

