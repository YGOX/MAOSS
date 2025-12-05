import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset
import SimpleITK as sitk
import numbers
import pandas as pd
import glob
import math
from scipy.ndimage.filters import gaussian_filter
from scipy.ndimage import (
    rotate
)
import json

def contains_nan(values_list):
    # Convert the list to a NumPy array
    array = np.array(values_list)
    # Check for any NaN values
    return np.isnan(array).any()

def min_max_normalize(data_dict):
    normalized_dict = {}

    for key, values_list in data_dict.items():
        # Find the min and max of the current list
        min_value = min(values_list)
        max_value = max(values_list)

        # Apply min-max normalization
        normalized_values = [
            (value - min_value) / (max_value - min_value) if max_value != min_value else 0
            for value in values_list
        ]

        # Store the normalized list in the new dictionary
        normalized_dict[key] = normalized_values

    return normalized_dict

def load_sitk_vol(im_path):
    if im_path.endswith('.nii') or im_path.endswith('.nii.gz'):
        vol = sitk.ReadImage(im_path)
    else:
        reader = sitk.ImageSeriesReader()
        series = reader.GetGDCMSeriesFileNames(im_path)
        reader.SetFileNames(series)
        vol = reader.Execute()
    return vol


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size, is_multi=False):
        self.output_size = output_size
        self.is_multi = is_multi

    def __call__(self, sample):
        if not self.is_multi:
            # image, fib_label = sample['image'], sample['label']
            image, label, biofeat, misstype = sample['image'], sample['label'], sample['bio'], sample['miss']
        else:
            image, fib_label, stea_label = sample['image'], sample['fib_label'], sample['stea_label']

        selection = np.random.randint(0, 5)
        rotato3d = RandomRotation3D((15, 30))
        shift3d = RandomShift3D((5, 5, 5))
        flip3d = RandomFlip3D(axes=(1, 2), p=1.0)
        Gaussian3d = GaussianDenoising()
        if selection == 0:
            image = np.expand_dims(image, 0)
        elif selection == 1:
            image = rotato3d(image)
        elif selection == 2:
            image = Gaussian3d(image)
        elif selection == 3:
            image = flip3d(image)
        else:
            image = shift3d(image)

        if not self.is_multi:
            sample = {'image': image, 'label': label, 'bio': biofeat, 'miss': misstype}
        else:
            sample = {'image': image, 'fib_label': fib_label, 'stea_label': stea_label}

        return sample


class GaussianDenoising(object):

    def __init__(self, sigma_range=(0, 2)):
        self.sigma_range = sigma_range

    @staticmethod
    def get_params(sigma_range=(0, 2)):
        return np.random.random() * np.random.randint(*sigma_range)

    def __call__(self, sample):
        input_data = sample.squeeze()
        sigma = GaussianDenoising.get_params(self.sigma_range)
        input_data = gaussian_filter(input_data, sigma)
        return np.array([input_data])


class RandomFlip3D(object):

    def __init__(self, axes=(0, 1, 2), p=0.5):
        self.axes = axes
        if (type(p) == list or type(p) == tuple) and len(p) == len(axes):
            self.p = list(p)
        elif type(p) == float:
            self.p = [p] * len(axes)
        else:
            raise ValueError()

    @staticmethod
    def get_params(axes=(0, 1, 2), p=0.5):
        params = []
        for axis, p in zip(axes, p):
            if np.random.random() < p:
                params.append([axis, True])
            else:
                params.append([axis, False])
        return params

    def __call__(self, sample):
        input_data = sample.squeeze()
        params = RandomFlip3D.get_params(self.axes, self.p)
        for axis, p in params:
            if p:
                input_data = np.flip(input_data, axis=axis).copy()
        return np.array([input_data])


class RandomRotation3D(object):
    """Make a rotation of the volume's values.

    :param degrees: Maximum rotation's degrees.
    :param axis: Axis of the rotation.
    """

    def __init__(self, degrees, axis=0):
        if isinstance(degrees, numbers.Number):
            if degrees < 0:
                raise ValueError(
                    "If degrees is a single number, it must be positive.")
            self.degrees = (-degrees, degrees)
        else:
            if len(degrees) != 2:
                raise ValueError(
                    "If degrees is a sequence, it must be of len 2.")
            self.degrees = degrees
        self.axis = axis

    @staticmethod
    def get_params(degrees):
        angle = np.random.uniform(degrees[0], degrees[1])
        return angle

    def __call__(self, sample):
        sample = sample.squeeze()
        if len(sample.shape) != 3:
            raise ValueError(
                "Input of RandomRotation3D should be a 3 dimensionnal tensor.")

        angle = RandomRotation3D.get_params(self.degrees)
        axes = [0, 1, 2]
        axes.remove(self.axis)
        return np.array([rotate(sample, angle, axes=axes, reshape=False)])


class RandomShift3D(object):
    """Make a shifting of selected axes.
    shift_range and axes must be paired, that is len(shift_range) == len(axes)
    """

    def __init__(self, shift_range=(10, 10, 10), axes=(0, 1, 2)):
        self.axes = axes
        self.shift_range = shift_range
        assert len(shift_range) == len(axes)

    @staticmethod
    def get_params(shift_range=(10, 10, 10), axes=(0, 1, 2)):
        paddings = []
        for shift, axis in zip(shift_range, axes):
            shifting = np.random.randint(-shift, shift)
            padding = [(0, 0), (0, 0), (0, 0)]
            padding[axis] = (-shifting, 0) if shifting < 0 else (0, shifting)
            paddings.append((axis, shifting, padding))
        return paddings

    def __call__(self, sample):
        input_data = sample.squeeze()
        params = RandomShift3D.get_params(self.shift_range, self.axes)
        for axis, shifting, padding in params:
            input_data = np.pad(input_data, padding, mode='constant')
            indices = np.arange(0, sample.squeeze().shape[axis]) if shifting < 0 else np.arange(shifting,
                                                                                                input_data.shape[axis])
            input_data = np.take(input_data, indices, axis=axis)
        return np.array([input_data])



class PadSequence_bio:
    def __call__(self, batch):
        sorted_batch = sorted(batch, key=lambda x: x['image'].shape[0], reverse=True)
        sequences = [torch.from_numpy(x['image']) for x in sorted_batch]
        sequences_padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        # sequences_padded = sequences_padded.to('cuda:1')
        # lengths = torch.LongTensor([len(x) for x in sequences])
        labels = [x['label'] for x in sorted_batch]
        labels = torch.tensor(np.array(labels))
        biofeats = [x['bio'] for x in sorted_batch]
        biofeats = torch.tensor(np.array(biofeats))
        mistype = [x['miss'] for x in sorted_batch]
        mistype = torch.tensor(np.array(mistype))
        # return sequences_padded, labels

        return sequences_padded, labels, biofeats, mistype


class Steatosis_dataset(Dataset):
    def __init__(self, base_dir, anno_dir, is_train=False, transform=None):
        self.transform = transform  # using transform in torch!

        self.data_dir = base_dir
        self.is_train = is_train
        self.df = pd.read_excel('bioclinical_feat.xlsx', sheet_name='bioclifeat', engine='openpyxl')

        self.all_files = glob.glob(base_dir + '*.nii.gz')
        self.mapping = {}
        self.miss_type = {}
        for index, row in self.df.iterrows():

            if index < 680:

                pid = row.values.tolist()[0]
                if pid < 100:
                    fname = 'Steatosis_0' + str(int(pid)) + '_0000.nii.gz'
                else:
                    fname = 'Steatosis_' + str(int(pid)) + '_0000.nii.gz'
                feats = row.values.tolist()[1:8]
                spleen_hu = feats[2] - feats[-1]
                lsr = feats[2] / spleen_hu
                feats += [spleen_hu, lsr]
                if np.isnan(row[8]):
                    self.mapping[fname] = feats + np.ones(57).tolist()
                    self.miss_type[fname] = 1
                else:
                    self.miss_type[fname] = 0
                    self.mapping[fname] = feats + row.values.tolist()[8:]

        with open(anno_dir, 'r') as f:
            self.imgs = list(map(lambda line: line.strip().rsplit(', ', 1), f))

    def __len__(self):
        return len(self.imgs)

    def load_sitk_vol(self, im_path):
        if im_path.endswith('.nii') or im_path.endswith('.nii.gz'):
            vol = sitk.ReadImage(im_path)
        else:
            reader = sitk.ImageSeriesReader()
            series = reader.GetGDCMSeriesFileNames(im_path)
            reader.SetFileNames(series)
            vol = reader.Execute()
        return vol

    def __getitem__(self, idx):

        img_file, label = self.imgs[idx]
        img_file = self.data_dir + img_file.split('/')[-1]
        label = int(label)

        image = self.load_sitk_vol(img_file)
        image = sitk.GetArrayFromImage(image)

        biofeats = np.array(self.mapping[img_file.split('/')[-1]], dtype=np.float32)
        miss_type = self.miss_type[img_file.split('/')[-1]]

        if self.transform and self.is_train == True:
            sample = {'image': image, 'label': label, 'bio': biofeats, 'miss': miss_type}
            sample = self.transform(sample)

        else:
            image = np.expand_dims(image, axis=0)
            sample = {'image': image, 'label': label, 'fname': img_file.split('/')[-1], 'bio': biofeats,
                      'miss': miss_type}

        return sample

class test_maoss(Dataset):
    def __init__(self, base_dir, is_train=False, json_dir=None, excel_dir= None, transform=None):
        self.transform = transform  # using transform in torch!

        self.data_dir = base_dir
        self.is_train = is_train
        self.imgs = []
        all_file= glob.glob(base_dir+'*.nii.gz')
        print(all_file)

        filmap={}
        for i in all_file:
            aid = int(i.split('/')[-1][0])
            fna = i.split('/')[-1]
            filmap[str(aid)] = fna

        with open(json_dir, 'r') as file:
            # Read the JSON data and convert it to a Python dictionary
            part= json.load(file)
        df= pd.read_excel(excel_dir, sheet_name='patinfo')
        df1= pd.read_excel(excel_dir, sheet_name='clinical_info')

        biomap = {}
        for k, v in part.items():
            if v != 0:
                biomap[k] = [v['age'], v['gender'], v['liver_hu'], v['liver_roi1'], v['liver_roi2'], v['liver_roi3'],
                                 v['liv_spl_diff'], v['spleen_hu'], v['liv_spl_ratio']]

        mapping, self.misstype= {}, {}
        for k,v in biomap.items():
            if k in filmap:
                pid= int(k)
                trow = df1.loc[df1['anonymize_ID'] == pid].values
                clifeat= trow.tolist()[0][1:]
                if contains_nan(clifeat):
                    self.misstype[k]=1
                else:
                    self.misstype[k]=0
                clifeat_new = [1 if math.isnan(x) else x for x in clifeat]
                mapping[k] = biomap[k] + clifeat_new

        labcol={}
        for k,v in filmap.items():
            pid=int(k)
            trow = df.loc[df['anonymize_ID'] == pid]
            gt=trow['S (steatosis grade)'].values[0]
            labcol[k]=gt

        for i in all_file:
            fna= i.split('/')[-1]
            pid= fna[0]
            self.imgs.append([fna, mapping[pid], labcol[pid], self.misstype[pid]])

        self.misstype = np.ones(len(self.imgs)).tolist()

    def __len__(self):
        return len(self.imgs)

    def load_sitk_vol(self, im_path):
        if im_path.endswith('.nii') or im_path.endswith('.nii.gz'):
            vol = sitk.ReadImage(im_path)
        else:
            reader = sitk.ImageSeriesReader()
            series = reader.GetGDCMSeriesFileNames(im_path)
            reader.SetFileNames(series)
            vol = reader.Execute()
        return vol

    def __getitem__(self, idx):

        img_file, biofeat, label, misstype= self.imgs[idx]
        miss_type = misstype
        img_file = self.data_dir+ img_file

        image= self.load_sitk_vol(img_file)
        image = sitk.GetArrayFromImage(image)

        biofeat= np.array(biofeat, dtype=np.float32)
        #biofeat = np.expand_dims(biofeat, axis=0)

        if self.transform and self.is_train == True:
            sample = {'image': image, 'label': label, 'bio': biofeat, 'miss': miss_type}
            sample = self.transform(sample)

        else:
            image = np.expand_dims(image, axis=0)
            sample = {'image': image, 'label': label, 'bio': biofeat, 'miss': miss_type,
                      'fname': img_file.split('/')[-1]}

        return sample


class test_maoss_V2(Dataset):
    def __init__(self, base_dir, is_train=False, json_dir=None, excel_dir= None, transform=None):
        self.transform = transform  # using transform in torch!

        self.data_dir = base_dir
        self.is_train = is_train
        self.imgs = []
        all_file= glob.glob(base_dir+'*.nii.gz')
        print(all_file)

        filmap={}
        for i in all_file:
            aid = int(i.split('/')[-1][0])
            fna = i.split('/')[-1]
            filmap[str(aid)] = fna

        with open(json_dir, 'r') as file:
            # Read the JSON data and convert it to a Python dictionary
            part= json.load(file)
        df= pd.read_excel(excel_dir, sheet_name='patinfo')
        df1= pd.read_excel(excel_dir, sheet_name='clinical_info')

        biomap = {}
        for k, v in part.items():
            if v != 0:
                biomap[k] = [v['age'], v['gender'], v['liver_hu'], v['liver_roi1'], v['liver_roi2'], v['liver_roi3'],
                                 v['liv_spl_diff'], v['spleen_hu'], v['liv_spl_ratio'], v['LSN'], v['LSVR'], v['SPLEEN_V']]

        mapping= {}
        for k,v in biomap.items():
            if k in filmap:
                pid= int(k)
                trow = df1.loc[df1['anonymize_ID'] == pid].values
                clifeat= trow.tolist()[0][3:]
                #clifeat_new = [1 if math.isnan(x) else x for x in clifeat]
                mapping[k] = biomap[k] + clifeat
        norm_mapping = min_max_normalize(mapping)
        #print(norm_mapping)

        final_mapping, self.misstype={}, {}
        for k,v in norm_mapping.items():
            if k in filmap:
                final_mapping[k] = norm_mapping[k]
                if contains_nan(norm_mapping[k]):
                    final_mapping[k] = [1 if math.isnan(x) else x for x in norm_mapping[k]]
                    self.misstype[k]=1
                else:
                    final_mapping[k] = norm_mapping[k]
                    self.misstype[k]=0

        labcol,fib_labcol={}, {}
        for k,v in filmap.items():
            pid=int(k)
            trow = df.loc[df['anonymize_ID'] == pid]
            gt=trow['S (steatosis grade)'].values[0]
            labcol[k]=gt
            fib_labcol[k]= trow['F (fibrosis grade)'].values[0]

        for i in all_file:
            fna= i.split('/')[-1]
            pid= fna[0]
            self.imgs.append([fna, final_mapping[pid], labcol[pid], fib_labcol[pid], self.misstype[pid]])

        #self.misstype = np.ones(len(self.imgs)).tolist()

    def __len__(self):
        return len(self.imgs)

    def load_sitk_vol(self, im_path):
        if im_path.endswith('.nii') or im_path.endswith('.nii.gz'):
            vol = sitk.ReadImage(im_path)
        else:
            reader = sitk.ImageSeriesReader()
            series = reader.GetGDCMSeriesFileNames(im_path)
            reader.SetFileNames(series)
            vol = reader.Execute()
        return vol

    def __getitem__(self, idx):

        img_file, biofeat, label, fiblabel, misstype= self.imgs[idx]
        miss_type = misstype
        img_file = self.data_dir+ img_file

        image= self.load_sitk_vol(img_file)
        image = sitk.GetArrayFromImage(image)

        biofeat= np.array(biofeat, dtype=np.float32)
        #biofeat = np.expand_dims(biofeat, axis=0)

        if self.transform and self.is_train == True:
            sample = {'image': image, 'label': label, 'fiblabel': fiblabel, 'bio': biofeat, 'miss': miss_type}
            sample = self.transform(sample)

        else:
            image = np.expand_dims(image, axis=0)
            sample = {'image': image, 'label': label, 'bio': biofeat, 'fiblabel': fiblabel, 'miss': miss_type,
                      'fname': img_file.split('/')[-1]}

        return sample

class steatosis_test(Dataset):
    def __init__(self, base_dir, is_train=False, json_dir=None, excel_dir=None, transform=None):
        exclu = [58, 73]
        self.transform = transform  # using transform in torch!

        self.data_dir = base_dir
        self.is_train = is_train
        self.imgs = []
        all_file = glob.glob(base_dir + '*.nii.gz')
        filmap = {}
        for i in all_file:
            aid = int(i.split('/')[-1][:5][2:])
            if aid not in exclu:
                fna = i.split('/')[-1]
                filmap[fna] = aid

        with open(json_dir, 'r') as file:
            # Read the JSON data and convert it to a Python dictionary
            part = json.load(file)
        df = pd.read_excel(excel_dir, sheet_name='patinfo')
        df1 = pd.read_excel(excel_dir, sheet_name='clinical_info')

        biomap = {}
        for k, v in part.items():
            if v != 0:
                biomap[k] = [v['age'], v['gender'], v['liver_hu'], v['liver_roi1'], v['liver_roi2'], v['liver_roi3'],
                             v['liv_spl_diff'], v['spleen_hu'], v['liv_spl_ratio']]

        mapping = {}
        for k, v in biomap.items():
            if k in filmap:
                pid = filmap[k]

                trow = df1.loc[df1['anonymize_ID'] == pid].values
                clifeat = trow.tolist()[0][2:]
                clifeat_new = [1 if math.isnan(x) else x for x in clifeat]

                mapping[k] = biomap[k] + clifeat_new

        labcol = {}
        for k, v in filmap.items():
            pid = v
            if pid not in exclu:
                trow = df.loc[df['anonymize_ID'] == pid].values
                gt = trow.tolist()[0][-3]
                if gt == 4:
                    labcol[k] = 3
                else:
                    labcol[k] = gt

        for i in all_file:
            fna = i.split('/')[-1]
            if fna in labcol and fna in biomap:
                self.imgs.append([fna, mapping[fna], labcol[fna]])
            else:
                print(fna)

        self.misstype = np.ones(len(self.imgs)).tolist()

    def __len__(self):
        return len(self.imgs)

    def load_sitk_vol(self, im_path):
        if im_path.endswith('.nii') or im_path.endswith('.nii.gz'):
            vol = sitk.ReadImage(im_path)
        else:
            reader = sitk.ImageSeriesReader()
            series = reader.GetGDCMSeriesFileNames(im_path)
            reader.SetFileNames(series)
            vol = reader.Execute()
        return vol

    def __getitem__(self, idx):

        img_file, biofeat, label = self.imgs[idx]
        miss_type = self.misstype[idx]
        img_file = self.data_dir + img_file

        image = self.load_sitk_vol(img_file)
        image = sitk.GetArrayFromImage(image)

        biofeat = np.array(biofeat, dtype=np.float32)

        if self.transform and self.is_train == True:
            sample = {'image': image, 'label': label, 'bio': biofeat, 'miss': miss_type}
            sample = self.transform(sample)

        else:
            image = np.expand_dims(image, axis=0)
            sample = {'image': image, 'label': label, 'bio': biofeat, 'miss': miss_type,
                      'fname': img_file.split('/')[-1]}

        return sample


class nongold_dataset(Dataset):
    def __init__(self, base_dir, anno_dir, is_train=False, transform=None):
        self.transform = transform  # using transform in torch!

        self.data_dir = base_dir
        self.is_train = is_train
        f = open('all_supply_res.json')
        features = json.load(f)
        pids = []
        self.all_files = glob.glob(base_dir + '*.nii.gz')
        pid_fname = {}
        for i in self.all_files:
            pids.append(int(i.split('/')[-1].split('_')[0]))
            pid_fname[int(i.split('/')[-1].split('_')[0])] = i.split('/')[-1]
        anno_file = pd.read_excel(anno_dir, sheet_name='imaging info', engine='openpyxl')

        hl = pd.read_excel('nonsteatosis.xlsx', sheet_name='Patient_info',
                           engine='openpyxl')

        mi = pd.read_excel('mild.xlsx', sheet_name='Patient_info', engine='openpyxl')
        mod = pd.read_excel('moderate.xlsx', sheet_name='Patient_info',
                            engine='openpyxl')
        sev = pd.read_excel('severe.xlsx', sheet_name='Patient_info',
                            engine='openpyxl')
        pid_age, pid_sex = {}, {}
        for i in [hl, mi, mod, sev]:
            ages, sexs, pidall = self.get_age_sex(i)
            for x, y, z in zip(pidall, ages, sexs):
                if x in pids:
                    if isinstance(y, str):
                        pid_age[x] = int(y.split('Y')[0])
                    else:
                        print(x, y)
                        pid_age[x] = np.random.randint(30, 60)

                    if z == 'M':
                        pid_sex[x] = 1
                    else:
                        pid_sex[x] = 0

        pid = anno_file['anonymize_ID'].tolist()
        tag = anno_file['disease'].tolist()
        tag_map = {'severe': 3, 'non': 0, 'mod': 2, 'mild': 1}
        pid_tag = {}

        for i, j in zip(pid, tag):
            if i in pids:
                pid_tag[pid_fname[i]] = tag_map[j]

        all_data = []
        for k, v in features.items():
            # print(k,v)
            curr_id = k
            curr_val = v
            all_data.append([int(curr_id)] + curr_val)

        X1 = np.array(all_data)
        sort_X1 = []
        for r in range(X1.shape[1]):
            sort_X1.append(X1[:, r].tolist())
        ser_name = sort_X1[0]
        sort_X1 = [sort_X1[1], sort_X1[3], sort_X1[4], sort_X1[5], sort_X1[6], sort_X1[2], sort_X1[7]]
        sort_X1 = np.array(sort_X1, dtype='float')
        sort_X1 = np.transpose(sort_X1).tolist()

        self.mapping = {}
        self.miss_type = {}
        for k, v in zip(ser_name, sort_X1):
            self.mapping[pid_fname[int(k)]] = [pid_age[int(k)], pid_sex[int(k)]] + v + np.ones(57).tolist()
            self.miss_type[pid_fname[int(k)]] = 1

        self.imgs = []
        for k, v in pid_tag.items():
            self.imgs.append([k, v])

    def __len__(self):
        return len(self.imgs)

    def load_sitk_vol(self, im_path):
        if im_path.endswith('.nii') or im_path.endswith('.nii.gz'):
            vol = sitk.ReadImage(im_path)
        else:
            reader = sitk.ImageSeriesReader()
            series = reader.GetGDCMSeriesFileNames(im_path)
            reader.SetFileNames(series)
            vol = reader.Execute()
        return vol

    def get_age_sex(self, df):
        ages = df['PatientAge'].values.tolist()
        sexs = df['PatientSex'].values.tolist()
        pids = df['anonymize_ID'].values.tolist()

        return ages, sexs, pids

    def __getitem__(self, idx):

        img_file, label = self.imgs[idx]
        img_file = self.data_dir + img_file.split('/')[-1]
        label = int(label)

        image = self.load_sitk_vol(img_file)
        image = sitk.GetArrayFromImage(image)

        biofeats = np.array(self.mapping[img_file.split('/')[-1]], dtype=np.float32)
        miss_type = self.miss_type[img_file.split('/')[-1]]

        if self.transform and self.is_train == True:
            sample = {'image': image, 'label': label, 'bio': biofeats, 'miss': miss_type}
            sample = self.transform(sample)

        else:
            image = np.expand_dims(image, axis=0)
            sample = {'image': image, 'label': label, 'fname': img_file.split('/')[-1], 'bio': biofeats,
                      'miss': miss_type}

        return sample


