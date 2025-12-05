from torch import nn
import torch
import numpy as np
import os
from models import mama_biodist, mama_biodist_v2
from datasets.dataset_custom import test_maoss, test_maoss_V2
from torch.utils.data import DataLoader
import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--test_path', type=str,
                    default='../data/', help='path to test CT processed')
parser.add_argument('--ctbio_path', type=str,
                    default='../data/res.json', help='path to json containg extracted CT biomarkers')
parser.add_argument('--labo_path', type=str,
                    default='../data/test_dataset.xlsx', help='path to json containg laborotary results')

parser.add_argument('--model_path', type=str,
                    default=[
                        '../data/model_v2/fold_0.pth',
                        '../data/model_v2/fold_1.pth',
                        '../data/model_v2/fold_2.pth',
                        '../data/model_v2/fold_3.pth',
                        '../data/model_v2/fold_4.pth'], help='xvalidated models')
parser.add_argument('--res_path', type=str,
                    default='../results/', help='result save to the path')
parser.add_argument('--with_dist', type=bool, default=True, help='result save to the path')
args = parser.parse_args()

random_seed = 12345


def test_models():
    test_data = test_maoss_V2(base_dir=args.test_path, is_train=False, json_dir=args.ctbio_path,
                              excel_dir=args.labo_path)

    test_loader = DataLoader(test_data, batch_size=1, shuffle=False, num_workers=2)

    model_col = args.model_path
    stea_preds, fibro_preds = [], []

    FEAT = []
    if args.with_dist:
        DFEAT = []

    for p in model_col:
        model = mama_biodist_v2(pretrained=False, arguments=args)
        checkpoint = torch.load(
            p,
            map_location="cpu"
        )
        model.load_state_dict(checkpoint)
        num_gpus = torch.cuda.device_count()
        model = nn.DataParallel(model, device_ids=list(range(num_gpus))).cuda()
        model.eval()
        stea_pred, fibro_pred = [], []
        label = []
        name = []
        feats = []
        if args.with_dist:
            distfeats = []

        for i_batch, sampled_batch in enumerate(test_loader):

            image_batch, label_batch, biofeats, miss_batch, case_name, fiblabel_batch = sampled_batch['image'], \
            sampled_batch['label'], sampled_batch['bio'], sampled_batch['miss'], sampled_batch['fname'], sampled_batch[
                'fiblabel']
            image_batch, label_batch, fiblabel_batch, biofeats = image_batch.to(torch.float32).cuda(
                non_blocking=True), label_batch.cuda(non_blocking=True), fiblabel_batch.cuda(
                non_blocking=True), biofeats.to(torch.float32).cuda(non_blocking=True)

            age, sex, lab = biofeats[:, 0].unsqueeze(1).unsqueeze(2), biofeats[:, 1].unsqueeze(1).unsqueeze(
                2), biofeats[:, 2:].unsqueeze(2)

            output = model(image_batch, lab, sex, age, miss_batch)
            output0 = output[0].data.cpu().numpy().tolist()
            output1 = output[1].data.cpu().numpy().tolist()

            feats.append(output[2].data.cpu().numpy())
            if args.with_dist:
                distfeats.append(output[2].data.cpu().numpy())
            label += label_batch.cpu().numpy().tolist()
            stea_pred += output0
            fibro_pred += output1
            name += case_name

        stea_preds.append(stea_pred)
        fibro_preds.append(fibro_pred)
        FEAT.append(np.concatenate(np.array(feats), axis=0))
        if args.with_dist:
            DFEAT.append(np.concatenate(np.array(distfeats), axis=0))

    probs = np.array(stea_preds).mean(axis=0)
    maoss_scores = probs.sum(axis=1)

    probs1 = np.array(fibro_preds).mean(axis=0)
    fibro_scores = probs1.sum(axis=1)
    print('MAOSS scores')
    for i, j in zip(name, maoss_scores):
        print(i, j)
    print('FIBRO scores')
    for i, j in zip(name, fibro_scores):
        print(i, j)
    FEAT = np.array(FEAT).mean(axis=0)
    if args.with_dist:
        DFEAT = np.array(DFEAT).mean(axis=0)

    if not os.path.exists(args.res_path):
        os.makedirs(args.res_path)

    # np.save(args.res_path + 'all_probs.npy', np.array(preds))
    np.save(args.res_path + 'feats.npy', FEAT)
    if args.with_dist:
        np.save(args.res_path + 'distfeats.npy', DFEAT)
    np.save(args.res_path + 'steaprobs.npy', probs)
    np.save(args.res_path + 'fibroprobs.npy', probs1)
    np.save(args.res_path + 'labels.npy', label)
    np.save(args.res_path + 'names.npy', name)


if __name__ == "__main__":
    test_models()