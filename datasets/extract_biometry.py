import numpy as np
import cv2
from skimage.transform import resize
from scipy.interpolate import griddata
import time
import cupy as cp
from cupyx.scipy.ndimage import binary_erosion as cupy_binary_erosion
import glob
import os
import nibabel as nib
import json
import pynvml

gpu_index = 3
def softtissue_window(img):
    img[img > 240] = 240
    img[img < -160] = -160
    img = (img + 160.0) * 255 / 400
    return img

extended_kernel = np.zeros([11, 11, 11], dtype=int)

# Calculate the center index
center = 11 // 2

# Set the center and its face neighbors to 1
# Center
extended_kernel[center, center, center] = 1
# Face neighbors
extended_kernel[center - 1, center, center] = 1
extended_kernel[center + 1, center, center] = 1
extended_kernel[center, center - 1, center] = 1
extended_kernel[center, center + 1, center] = 1
extended_kernel[center, center, center - 1] = 1
extended_kernel[center, center, center + 1] = 1
extended_kernel= cp.asarray(extended_kernel)


class liver_biometry:
    """
    perform liver-spleen biometry
    """
    def __init__(self, ero_lim=100):
        self.ero_lim = ero_lim

    # @staticmethod
    # @jit(nopython=True)
    def erode3d(self, seg):
        with cp.cuda.Device(gpu_index):

            image_gpu = cp.asarray(seg)
            # Perform erosion
            eroded_image_gpu = cupy_binary_erosion(image_gpu, structure=extended_kernel)
            # Transfer the result back to CPU memory if needed
            eroded_image = cp.asnumpy(eroded_image_gpu)

        return eroded_image

    def plot_and_save(self, seg_3d, img_3d, seg, output_dir):
        means = []
        # save seg file
        #im = nib.Nifti1Image(img_3d, affine=img_3d.affine, header=img_3d.header)
        r = nib.Nifti1Image(seg, affine=seg_3d.affine, header=seg_3d.header)
        nib.save(r, os.path.join(output_dir, 'eroded_seg.nii.gz'))
        nib.save(img_3d, os.path.join(output_dir, 'images.nii.gz'))

        return means

    def reshape_cv2(self, seg, target_dim):
        x, y, z = target_dim
        seg = cv2.resize(seg, dsize=(x, y), interpolation=cv2.INTER_NEAREST)
        seg = seg.swapaxes(0, 2)
        seg = cv2.resize(seg, dsize=(y, z), interpolation=cv2.INTER_NEAREST)
        seg = seg.swapaxes(0, 2)
        return seg

    def reshape_skimage(self, seg, target_dim):

        seg = resize(seg, target_dim, order=0, preserve_range=True, mode='constant', anti_aliasing=False)
        seg = seg.astype(np.int64)
        return seg

    def softtissue_window(self, img):
        img[img > 240] = 240
        img[img < -160] = -160
        img = (img + 160.0) * 255 / 400
        return img

    def resample_two_img(self, seg_ori, seg_target, ori_voldim, target_voldim):
        ori_size = np.array(seg_ori.shape)
        target_size = np.array(seg_target.shape)

        mx = np.array(range(0, ori_size[0])) * ori_voldim[0]
        my = np.array(range(0, ori_size[1])) * ori_voldim[1]
        mz = np.array(range(0, ori_size[2])) * ori_voldim[2]
        [Xa, Ya, Za] = np.meshgrid(mx, my, mz)
        points = np.array((Xa.reshape(-1), Ya.reshape(-1), Za.reshape(-1))).T
        values = seg_ori.reshape(-1, 1)

        tx = np.array(range(0, target_size[0])) * target_voldim[0]
        ty = np.array(range(0, target_size[1])) * target_voldim[1]
        tz = np.array(range(0, target_size[2])) * target_voldim[2]
        [Xb, Yb, Zb] = np.meshgrid(tx, ty, tz)

        seg_target = griddata(points, values, (Xb, Yb, Zb), method='nearest')
        seg_target = np.squeeze(seg_target)
        return seg_target

    # calculate stats and save plots
    def roi_stats(self, img, seg, splseg):
        means = []
        stds=[]
        meds=[]
        # separate three rois
        for i in range(1, 4):
            li = img[seg == i]  # onto mask
            mean = np.mean(li)
            std = np.std(li)
            median = np.median(li)
            means.append(mean)
            stds.append(std)
            meds.append(median)
            # if i ==3:
            #     sp= img[splseg==3]
            #     means.append(np.mean(sp))

        return means

    def whole_stats(self, img, livseg, splseg, spacing):

        liver_mask= livseg
        num_voxels1 = liver_mask.sum()
        liver_vol = img * liver_mask

        spleen_mask = splseg
        num_voxels2 = spleen_mask.sum()
        spleen_vol = img * spleen_mask

        liver_hu= liver_vol.sum() / num_voxels1
        spleen_hu= spleen_vol.sum() / num_voxels2
        liver_vol= spacing[0]*spacing[1]*spacing[2]*num_voxels1/1000
        spleen_vol= spacing[0]*spacing[1]*spacing[2]*num_voxels2/1000

        return liver_hu, spleen_hu, liver_vol, spleen_vol

    def forward(self, data, seg, spacing):

        start_time = time.time()
        seg_3d= seg
        img_3d= data

        img=data.get_fdata()
        seg= seg_3d.get_fdata()
        liv_seg = (seg == 1).astype(int)
        spl_seg = (seg == 3).astype(int)

        orig_voldim = spacing
        target_dim = (1, 1, 1)

        ori_size = np.array(liv_seg.shape)
        target_size = np.int32(np.ceil((ori_size - 1) * (np.array(orig_voldim) / np.array(target_dim))) + 1)

        try:
            seg_iso = self.reshape_cv2(liv_seg, target_size)
        except:
            seg_iso = self.reshape_skimage(liv_seg, target_size)

        end_time = time.time()
        load_time = end_time - start_time

        # Optimize erosion by using cupy
        seg_erode = seg_iso.copy()
        if seg_erode.sum()!=0:
            start_time = time.time()

            while np.count_nonzero(seg_erode) > 100:
                erode_last = seg_erode
                seg_erode = self.erode3d(seg_erode)

            end_time = time.time()
            erodet = end_time - start_time

            if seg_erode.sum() == 0:
                seg_erode = erode_last

            single = np.argwhere(seg_erode)
            single = single[int(len(single) / 2)]
            newmask = np.zeros_like(seg_iso)

            # Vectorize the edge detection of the liver
            start_time = time.time()
            edge_x = np.argmax(seg_iso[:, single[1], single[2]] == 1)

            edge_y = np.argmax(seg_iso[single[0], :, single[2]] == 1)
            edge_y_reverse = seg_iso.shape[1] - np.argmax(seg_iso[single[0], ::-1, single[2]] == 1) - 1

            def draw_rois(mask, center, radius=7, value=1):
                a, b, c= np.ogrid[-radius:radius + 1, -radius:radius + 1, -radius:radius + 1]
                mask_outer = a ** 2 + b ** 2 + c **2<= radius ** 2
                mask_slice = np.zeros_like(mask)
                mask_slice[center[0] - radius:center[0] + radius + 1,
                center[1] - radius:center[1] + radius + 1, center[2] - radius:center[2] + radius + 1] = mask_outer
                mask_slice *= value
                mask |= mask_slice.astype(mask.dtype)

            # Use the draw_circle function to create ROI masks
            midptr = (edge_x + int((single[0] - edge_x) / 3), single[1], single[-1])
            draw_rois(newmask, midptr)


            midptr = (single[0], edge_y + int((single[1] - edge_y) / 3), single[-1])
            draw_rois(newmask, midptr, value=2)

            midptr = (single[0], edge_y_reverse - int((edge_y_reverse - single[1]) / 3), single[-1])
            draw_rois(newmask, midptr, value=3)


            seg_ori = self.reshape_cv2(newmask, ori_size) if np.all(ori_size <= newmask.shape) else self.reshape_skimage(newmask, ori_size)
            end_time = time.time()
            roit = end_time - start_time

            self.plot_and_save(seg_3d, img_3d, seg_ori, output_dir)

            #start_time = time.time()
            r1_range= np.where(seg_ori == 1)
            r2_range= np.where(seg_ori == 2)
            r3_range= np.where(seg_ori == 3)

            x1, y1= r1_range[0][int(len(r1_range[0])/2)], r1_range[1][int(len(r1_range[1])/2)]
            x2, y2 = r2_range[0][int(len(r2_range[0]) / 2)], r2_range[1][int(len(r2_range[1]) / 2)]
            x3, y3 = r3_range[0][int(len(r3_range[0]) / 2)], r3_range[1][int(len(r3_range[1]) / 2)]

            nslice = np.argwhere(seg_ori)
            nslice = nslice[int(len(nslice) / 2)]
            nslice = nslice[-1]

            for i in range(seg_ori.shape[-1]):
                if (i != nslice):
                    seg_ori[:, :, i].fill(0)

            # calling plot_and_save
            res_dict={}
            roi_means = self.roi_stats(img, seg_ori, [])
            liver_hu, spleen_hu, liver_vol, spleen_vol = self.whole_stats(img,liv_seg, spl_seg, spacing)

            res_dict['liver_vol']= liver_vol
            res_dict['roi1_cen'] = [x1,y1]
            res_dict['roi2_cen'] = [x2,y2]
            res_dict['roi3_cen'] = [x3,y3]
            res_dict['liver_hu']= liver_hu
            res_dict['spleen_hu']= spleen_hu

            res_dict['liv_slice'] = nslice
            res_dict['liver_roi1'] = roi_means[0]
            res_dict['liver_roi2'] = roi_means[1]
            res_dict['liver_roi3'] = roi_means[2]

            res_dict['liv_spl_diff'] = liver_hu- spleen_hu
            res_dict['liv_spl_ratio'] = liver_hu /spleen_hu
            res_dict['erode_time'] = erodet
            res_dict['roi_time'] = roit
            res_dict['load_time'] = load_time
            end_time = time.time()
            total_time = end_time - start_time + load_time
            res_dict['total_time'] = total_time

            return res_dict
        else:
            return 0

class NumpyEncoder(json.JSONEncoder):
    """Custom encoder for numpy data types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return super(NumpyEncoder, self).default(obj)


if __name__ == '__main__':
    #######################################
    ###extract liver-spleen CT biomarkers##
    ########supplimentary Section3########
    #####################################

    seg_path = '/root/all_data_seg/'
    data_path = '/root/all_data/'
    out= '/root/extracted_biomarkers/'
    json_path = os.path.join(out, 'ext_res.json')
    seg_files = glob.glob(seg_path + '*.nii.gz')
    model = liver_biometry()

    res_dict = {}
    pynvml.nvmlInit()

    for id in seg_files:
        fname = id.split('/')[-1]
        pid= fname.split('_')[0]

        img_file = os.path.join(data_path, fname)
        seg_file = os.path.join(seg_path, fname)
        output_dir = os.path.join(out, pid)

        if not (os.path.exists(output_dir)):
            os.makedirs(output_dir)
        img_3d = nib.load(img_file)
        seg_3d = nib.load(seg_file)
        orig_voldim = seg_3d.header.get_zooms()

        res= model.forward(img_3d, seg_3d, orig_voldim)

        res_dict[pid]= res

    with open(json_path, "w") as file:
        json.dump(res_dict, file, indent=4, cls=NumpyEncoder)





