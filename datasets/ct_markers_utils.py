import numpy as np
import SimpleITK as sitk
import glob
import os
import json
import skimage as ski
import pandas as pd
def calculate_segment_volume(segmentation_mask):
    """Calculates the volume of a segmented region."""
    segment_array = sitk.GetArrayFromImage(segmentation_mask)
    segment_voxels = np.sum(segment_array)
    spacing = segmentation_mask.GetSpacing()
    volume_mm3 = segment_voxels * spacing[0] * spacing[1] * spacing[2]  # Handles non-isotropic spacing.
    return volume_mm3


def calculate_lsvr(segmentation_file_path):
    """Calculates LSVR from a single multi-label segmentation file."""
    try:
        segmentation_image = sitk.ReadImage(segmentation_file_path, sitk.sitkUInt8)
    except RuntimeError as e:
        print(f"Error loading image: {e}")
        return None

    segment_1_3_mask = segmentation_image == 1
    for i in range(2, 4):
        segment_1_3_mask = segment_1_3_mask + (segmentation_image == i)

    segment_4_8_mask = segmentation_image == 4
    for i in range(5, 9):
        segment_4_8_mask = segment_4_8_mask + (segmentation_image == i)

    volume_1_3 = calculate_segment_volume(segment_1_3_mask)
    volume_4_8 = calculate_segment_volume(segment_4_8_mask)

    if volume_4_8 <= 0:
        return None

    lsvr = volume_1_3 / volume_4_8
    return lsvr


def process_folder(folder_path):
    """Calculates LSVR for each .nii.gz file in a folder and stores in a dictionary.

    Args:
        folder_path: Path to the folder containing .nii.gz segmentation files.

    Returns:
        dict: A dictionary with filename as key and LSVR as value.
    """
    lsvr_dict = {}
    for filename in os.listdir(folder_path):
        if filename.endswith(".nii.gz"):

            #if 'NC_z3' in filename or 'NC_z5' in filename or 'ERROR_z3' in filename or 'ERROR_z5' in filename:
            file_path = os.path.join(folder_path, filename)
            lsvr = calculate_lsvr(file_path)
            pid = filename.split('_')[0]

            if lsvr is not None:
                lsvr_dict[pid] = lsvr
            else:
                lsvr_dict[pid]= 'error'  # Report the failed file.

    return lsvr_dict


from scipy.interpolate import interp1d
def load_nifti_image(file_path):
    """Loads a NIfTI image from the given path."""
    return sitk.ReadImage(file_path)

def extract_liver_surface(liver_mask):
    """Extracts the liver surface from the segmented mask."""
    mask_array = sitk.GetArrayFromImage(liver_mask)

    new_array= np.zeros(mask_array.shape)
    new_array[np.where(mask_array==1)]=1
    contours = ski.measure.find_contours(new_array.max(axis=0), level=0.5)
    largest_contour = max(contours, key=len) if contours else None
    if largest_contour is not None:
        surface_points = np.array(largest_contour)
        return surface_points
    return None

def calculate_lsn(surface_points):
    """Calculates the Liver Surface Nodularity (LSN)."""
    if surface_points is None:
        return None

    x = surface_points[:, 0]
    y = surface_points[:, 1]
    t = np.arange(x.size)
    num_points = 100
    interp_x = interp1d(t, x, kind='cubic')
    interp_y = interp1d(t, y, kind='cubic')
    t_smooth = np.linspace(0, t[-1], num=num_points)
    x_smooth = interp_x(t_smooth)
    y_smooth = interp_y(t_smooth)
    smoothed_surface = np.array(list(zip(x_smooth, y_smooth)))

    distances = []
    for point in surface_points:
      closest_point_index = np.argmin(np.sum((smoothed_surface - point)**2, axis=1))
      closest_smoothed_point = smoothed_surface[closest_point_index]
      distance = np.sqrt(np.sum((point-closest_smoothed_point)**2))
      distances.append(distance)

    lsn_score = np.mean(distances) if distances else 0
    return lsn_score

def calculate_lsn_for_images(image_dir, mask_dir, process_dir):
    """
    Calculates LSN scores for all image and mask pairs in the given directories.
    Returns a dictionary of {filename: lsn_score} and error dictionary.
    """
    lsn_scores = {}
    errors = {}

    image_files = glob.glob(os.path.join(image_dir, "*.nii.gz"))

    #allfiles=glob.glob(os.path.join(process_dir,"*.nii.gz"))
    # maskmap={}
    # for fi in allfiles:
    #     pid=int(fi.split('/')[-1].split('_')[1])
    #     maskmap[pid]= fi.split('/')[-1]


    for image_file in image_files:
        try:
            file_name = os.path.basename(image_file)
            print(file_name)
            pid= image_file.split('/')[-1].split('_')[0]
            mask_file = os.path.join(mask_dir, pid+'_segs.nii.gz')
            #mask_file = os.path.join(mask_dir, file_name) # assumes masks have same nam

            if not os.path.exists(mask_file):
                errors[file_name] = "Mask file not found."
                continue

            image = load_nifti_image(os.path.join(image_dir, file_name))
            mask = load_nifti_image(mask_file)

            # Ensure the images have the same dimensions and spacing
            if image.GetSize() != mask.GetSize() or image.GetSpacing() != mask.GetSpacing():
              errors[file_name] = "Image and mask dimensions or spacing mismatch."
              continue

            surface_points = extract_liver_surface(mask)
            lsn_score = calculate_lsn(surface_points)

            if lsn_score is not None:
                lsn_scores[file_name] = lsn_score
            else:
                errors[file_name] = "LSN could not be calculated."

        except Exception as e:
             errors[file_name] = f"Error processing image: {str(e)}"

    return lsn_scores, errors


def save_results_as_json(results, output_path):
    """Saves the results dictionary to a JSON file."""
    with open(output_path, 'w') as json_file:
        json.dump(results, json_file, indent=4)

import nibabel as nib
def calculate_spleen_volume(mask_path):
    """
    Calculates the volume of a spleen from a NIfTI mask.

    Args:
        mask_path (str): The path to the .nii.gz mask file.

    Returns:
        float: The spleen volume in cubic centimeters (cm^3), or None if there's an error.
    """
    try:
        # 1. Load the NIfTI image
        mask_img = nib.load(mask_path)
        mask_data = mask_img.get_fdata()

        new_mask=np.zeros(mask_data.shape)
        new_mask[np.where(mask_data==3)]=1

        # 2. Get voxel dimensions (in mm)
        voxel_dims = mask_img.header.get_zooms()
        voxel_volume_mm3 = np.prod(voxel_dims)

        # 3. Count the number of voxels that are part of the spleen
        spleen_voxels = np.count_nonzero(new_mask)

        # 4. Calculate the spleen volume (mm^3)
        spleen_volume_mm3 = spleen_voxels * voxel_volume_mm3

        # Convert volume from mm^3 to cm^3
        spleen_volume_cm3 = spleen_volume_mm3 / 1000.0

        return spleen_volume_cm3

    except Exception as e:
        print(f"Error: Could not calculate the spleen volume. {e}")
        return None


def calculate_spleen_hu(mask_path, imgae_path):
    """
    Calculates the volume of a spleen from a NIfTI mask.

    Args:
        mask_path (str): The path to the .nii.gz mask file.

    Returns:
        float: The spleen volume in cubic centimeters (cm^3), or None if there's an error.
    """

    try:
        # 1. Load the NIfTI image
        mask_img = nib.load(mask_path)
        mask_data = mask_img.get_fdata()

        img = nib.load(imgae_path)
        img_data = img.get_fdata()


        #new_mask=np.zeros(mask_data.shape)
        meanhu= np.mean(img_data[np.where(mask_data==3)])

        return meanhu

    except Exception as e:
        print(f"Error: Could not calculate the spleen volume. {e}")
        return None

def calculate_couinaud_hu(mask_path, imgae_path):
    try:
        # 1. Load the NIfTI image
        mask_img = nib.load(mask_path)
        mask_data = mask_img.get_fdata()

        img = nib.load(imgae_path)
        img_data = img.get_fdata()


        #new_mask=np.zeros(mask_data.shape)
        hli= []
        for i in range(8):

            hli.append(np.mean(img_data[np.where(mask_data==i+1)]))


        return hli, np.mean(hli)

    except Exception as e:
        print(f"Error: Could not calculate the spleen volume. {e}")
        return None


from pathlib import Path
def find_contrast_cts():
    source_dir= '/nas/yuanwu.gy/shengjing_postcontrast_phase_registed/'
    df= 'shengjing_all_data.xlsx'
    df1='all_steatosis_patient_steato_fibro.xlsx'
    dataframe= pd.read_excel(df)
    df1= pd.read_excel(df1)
    ids= df1['anonymize_ID'].tolist()
    folder_column='anonymize_ID'

    # List all folders in the source directory
    folder_paths = [f for f in Path(source_dir).iterdir() if f.is_dir()]

    newdf=[]
    for folder_path in folder_paths:
        folder_name = folder_path.name
        if int(folder_name) not in ids:
            # Find the row in DataFrame with the folder name
            matching_row = dataframe[dataframe[folder_column] == int(folder_name)]
            newdf.append(matching_row.values[0].tolist())
    newdf= pd.DataFrame(newdf, columns= dataframe.columns)
    newdf.to_excel('shengjing_contrast_data.xlsx', index=False)
    import pdb
    pdb.set_trace()

import random
def rest_data_markers():
    df = pd.read_excel('all_steatosis_patient_steato_fibro.xlsx')
    df1= pd.read_excel('bioclinical_feat.xlsx')
    df2= pd.read_excel('all_biofeat.xlsx')
    df3= pd.read_excel('US_血液.xlsx', sheet_name='US+血液')
    tarids= df1['pid'].tolist()[:680]
    srcids= df['anonymize_ID'].tolist()
    with open('all_spleen_hu.json', 'r') as json_file:
        spleenhu = json.load(json_file)

    newdf=[]

    for ids in srcids:
        if ids not in tarids:
            row1= df2.loc[df2['pid']==ids].values.tolist()[0]
            hulist=row1[15:22]
            meanhu= np.mean(row1[14:22])
            selected_items = random.sample(hulist, 3)
            row2=df3.loc[df3['No'] == ids].values

            if row2.shape[0] !=0:
                crow = df3.loc[df3['No'] == ids].values.tolist()[0][4:]
            else:
                crow=[]

            row3= df.loc[df['anonymize_ID']==ids]
            age=row3['AGE'].values[0]
            sex= row3['SEX'].values[0]
            if sex=='男':
                sex=1
            else:
                sex=0
            splhu= spleenhu[str(ids)]
            newdf.append([ids, age, sex, meanhu]+selected_items+[meanhu-splhu]+crow)
    newdf=pd.DataFrame(newdf, columns=df1.columns)
    newdf.to_excel('added_contrast_data_biofeat.xlsx', index=False)




if __name__ == '__main__':
    #rest_data_markers()
    #find_contrast_cts()
    ##########################
    # calculated couinaud hu##
    #########################
    # img_path = '/nas/yuanwu.gy/multiphasic_nc_toprocess/'
    # seg_path = '/nas/yuanwu.gy/multiphasic_nc_couinaud/'
    # mask_files = glob.glob(os.path.join(seg_path, '*.nii.gz'))
    # results = {}
    # if not mask_files:
    #     print(f"Error: No .nii.gz files found in directory: {mask_files}")
    # else:
    #     for mask_file_path in mask_files:
    #
    #         imgpath = os.path.join(img_path, mask_file_path.split('/')[-1])
    #
    #         # mask_file_path= os.path.join(directory_path, mask_file_path.split('/')[-1])
    #         huli, lihu = calculate_couinaud_hu(mask_file_path, imgpath)
    #
    #         # pid= int(mask_file_path.split('/')[-1].split('_')[1])
    #         if lihu is not None:
    #             results[mask_file_path.split('/')[-1]] = huli+[lihu]
    #             print(f"Estimated spleen volume for {os.path.basename(mask_file_path)}: {lihu:.2f} ")
    #         else:
    #             results[mask_file_path.split('/')[-1]] = 0
    #
    # output_json_path = './st_fib_ann/multiphasic_couinaud_volumes.json'  # Specify desired output path
    # with open(output_json_path, 'w') as json_file:
    #     json.dump(results, json_file, indent=4)  # You can format JSON for readability with indent=4
    #
    # print(f"Results saved to {output_json_path}")
    # import pdb
    #
    # pdb.set_trace()
    ##########################
    # calculated spleen hu##
    #########################
    # img_path = '/nas/yuanwu.gy/multiphasic_nc_toprocess'
    # seg_path='/nas/yuanwu.gy/multiphasic_allsegs'
    # mask_files = glob.glob(os.path.join(seg_path, '*.nii.gz'))
    # results={}
    # if not mask_files:
    #     print(f"Error: No .nii.gz files found in directory: {mask_files}")
    # else:
    #     for mask_file_path in mask_files:

    #         imgpath= os.path.join(img_path,  mask_file_path.split('/')[-1])

    #         #mask_file_path= os.path.join(directory_path, mask_file_path.split('/')[-1])
    #         spleen_hu = calculate_spleen_hu(mask_file_path, imgpath)

    #         #pid= int(mask_file_path.split('/')[-1].split('_')[1])
    #         if spleen_hu is not None:
    #             results[mask_file_path.split('/')[-1]] = spleen_hu
    #             print(f"Estimated spleen volume for {os.path.basename(mask_file_path)}: {spleen_hu:.2f} ")
    #         else:
    #             results[mask_file_path.split('/')[-1]]=0

    # output_json_path = './st_fib_ann/multiphasic_spleen_hu.json'  # Specify desired output path
    # with open(output_json_path, 'w') as json_file:
    #     json.dump(results, json_file, indent=4)  # You can format JSON for readability with indent=4

    # print(f"Results saved to {output_json_path}")
    # import pdb
    # pdb.set_trace()



    ##########################
    # calculated spleen vol##
    #########################
    # jsonpa= 'supply_lsvr_results.json'
    # with open(jsonpa, 'r') as file:
    #     # Load the JSON data
    #     data = json.load(file)
    # di= list(data.values())
    # import pdb
    # pdb.set_trace()



    # directory_path = '/nas/yuanwu.gy/tmp/masks/'  # Replace with the actual path to your directory
    # #processed_dir = '/disk3/yuanwu.gy/shengjing_supply_processed'
    # # Use glob to get all .nii.gz files in the directory
    # mask_files = glob.glob(os.path.join(directory_path, '*.nii.gz'))
    # results = {}

    # if not mask_files:
    #     print(f"Error: No .nii.gz files found in directory: {directory_path}")
    # else:
    #     for mask_file_path in mask_files:

    #         mask_file_path= os.path.join(directory_path, mask_file_path.split('/')[-1])
    #         spleen_volume = calculate_spleen_volume(mask_file_path)

    #         pid= mask_file_path.split('/')[-1]
    #         if spleen_volume is not None:
    #             results[pid] = spleen_volume
    #             print(f"Estimated spleen volume for {os.path.basename(mask_file_path)}: {spleen_volume:.2f} cm³")
    # output_json_path = '/nas/yuanwu.gy/tmp/spleen_volumes.json'  # Specify desired output path
    # os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    # with open(output_json_path, 'w') as json_file:
    #     json.dump(results, json_file, indent=4)  # You can format JSON for readability with indent=4

    # print(f"Results saved to {output_json_path}")
    # import pdb
    # pdb.set_trace()


    ###################
    # calculated lsvr##
    ###################

    # image_path='/nas/yuanwu.gy/tmp/images/'
    # couinaud_path= '/nas/yuanwu.gy/tmp/couinaud/'
    # lsvr_json_path = '/nas/yuanwu.gy/tmp/lsvr.json'
    # if not os.path.exists(couinaud_path):
    #     print(f"Error: folder '{couinaud_path}' not found.")
    # else:
    #     lsvr_results = process_folder(couinaud_path)

    #     if lsvr_results:
    #         # Save the dictionary to a JSON file
    #         with open(lsvr_json_path, 'w') as json_file:
    #             json.dump(lsvr_results, json_file, indent=4)
    #         print(f"LSVR results saved to '{lsvr_json_path}'")
    #     else:
    #         print("No valid LSVR results to save.")
    # import pdb
    # pdb.set_trace()

    ###################
    # calculated LSN###
    ###################
    image_directory = "/nas/yuanwu.gy/tmp/images/"
    mask_directory = "/nas/yuanwu.gy/tmp/masks/"
    #processed_dir='/disk3/yuanwu.gy/shengjing_supply_processed'
    processed_dir=[]
    output_json_path = "/nas/yuanwu.gy/tmp/lsn.json"

    lsn_results, errors = calculate_lsn_for_images(image_directory, mask_directory, processed_dir)

    if lsn_results:
        save_results_as_json(lsn_results, output_json_path)
        print(f"LSN scores saved to {output_json_path}")
    else:
        print("No LSN scores calculated")

    if errors:
        print("Errors encountered:")
        for filename, error in errors.items():
            print(f"{filename}: {error}")

