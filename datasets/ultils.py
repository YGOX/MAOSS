import SimpleITK as sitk
import glob
import numpy as np
from med_base.utils.resample import resample_itkimage_withsize
from med_base.utils.utils import convert_itktruncted_value, get_bbox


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


def load_sitk_vol(im_path):
    if im_path.endswith('.nii') or im_path.endswith('.nii.gz'):
        vol = sitk.ReadImage(im_path)
    else:
        reader = sitk.ImageSeriesReader()
        series = reader.GetGDCMSeriesFileNames(im_path)
        reader.SetFileNames(series)
        vol = reader.Execute()
    return vol


def get_liver_bimask(orimask):
    zeros_mask = np.zeros(orimask.shape, dtype=np.float32)
    zeros_mask[np.where(orimask == 1)] = 1

    return zeros_mask


def preprocess_liver_roi(sitk_volume, sitk_liver_mask, target_shape):
    # crop、resize and normalization
    # 1、get bounding box
    # liver_mask = sitk.GetArrayFromImage(sitk_liver_mask)
    bbox = get_bbox(sitk_liver_mask)

    # 2、 crop the volume
    image = sitk.GetArrayFromImage(sitk_volume)
    # image= image*sitk_liver_mask
    sitk_roi_image = sitk.GetImageFromArray(
        image[
        max(bbox[0][0] - 10, 0): bbox[0][1] + 10,
        max(bbox[1][0] - 30, 0): min(512, bbox[1][1] + 30),
        max(bbox[2][0] - 30, 0): min(512, bbox[2][1] + 30)
        ]
    )

    roi_mask = sitk_liver_mask[max(bbox[0][0] - 10, 0): bbox[0][1] + 10,
               max(bbox[1][0] - 30, 0): min(512, bbox[1][1] + 30),
               max(bbox[2][0] - 30, 0): min(512, bbox[2][1] + 30)]

    roi_mask_image = sitk.GetImageFromArray(roi_mask)

    sitk_roi_image.SetOrigin(sitk_volume.GetOrigin())
    sitk_roi_image.SetSpacing(sitk_volume.GetSpacing())
    sitk_roi_image.SetDirection(sitk_volume.GetDirection())

    roi_mask_image.SetOrigin(sitk_volume.GetOrigin())
    roi_mask_image.SetSpacing(sitk_volume.GetSpacing())
    roi_mask_image.SetDirection(sitk_volume.GetDirection())

    # 3、normalization
    sitk_roi_resampled_image = resample_itkimage_withsize(sitk_roi_image, target_shape, "linear", pad_value=-1024)
    sitk_roi_mask = resample_itkimage_withsize(roi_mask_image, target_shape, "linear")

    sitk_roi_resampled_image = convert_itktruncted_value(sitk_roi_resampled_image, 275, -175, True)
    sitk_roi_resampled_image = sitk.RescaleIntensity(sitk_roi_resampled_image, 0.0, 1.0)

    resampled_roi_mask = sitk.GetArrayFromImage(sitk_roi_mask)

    # do segmentation
    roi_resampled_image = sitk.GetArrayFromImage(sitk_roi_resampled_image)
    resampled_roi_mask = np.where(resampled_roi_mask > 0.001, 1, 0)
    roi_resampled_image = roi_resampled_image * resampled_roi_mask

    roi_resampled_image = sitk.GetImageFromArray(roi_resampled_image)

    # return sitk_roi_resampled_image
    roi_resampled_image.SetOrigin(sitk_roi_resampled_image.GetOrigin())
    roi_resampled_image.SetSpacing(sitk_roi_resampled_image.GetSpacing())
    roi_resampled_image.SetDirection(sitk_roi_resampled_image.GetDirection())
    return roi_resampled_image


if __name__ == '__main__':
    ##############################################
    #############extract 3D liver image###########
    # ############################################
    output_file = '/root/CT_processed/'  # cropped 3D liver image path
    data = '/root/all_data/*.nii.gz'  # original CT .nii.gz files
    seg = '/root/all_data_seg/*.nii.gz'  # organ segmentation masks

    ims = glob.glob(data)
    segs = glob.glob(seg)
    x, y, z = [], [], []

    for im, se in zip(ims, segs):

        se, para = read_image(se)
        vol = load_sitk_vol(im)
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

        seg = get_liver_bimask(se)
        roi = preprocess_liver_roi(vol, seg, target_shape=(256, 384, 64))
        sitk.WriteImage(roi, output_file + im.split('/')[-1])
        print(im.split('/')[-1])
















