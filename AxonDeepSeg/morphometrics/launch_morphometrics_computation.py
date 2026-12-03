# coding: utf-8

from pathlib import Path
import argparse
from argparse import RawTextHelpFormatter
from matplotlib import image
import sys
import os
from tqdm import tqdm
from loguru import logger

# Scientific modules imports
import numpy as np
import pandas as pd

# AxonDeepSeg imports
import AxonDeepSeg
from AxonDeepSeg.ads_utils import convert_path
from AxonDeepSeg.morphometrics.compute_morphometrics import (
    get_axon_morphometrics,
    save_axon_morphometrics,
    draw_axon_diameter,
    save_map_of_axon_diameters,
    get_aggregate_morphometrics,
    write_aggregate_morphometrics,
    save_nerve_morphometrics_to_json,
    remove_outside_nerve,
    compute_axon_density
)
import AxonDeepSeg.ads_utils as ads
from AxonDeepSeg import postprocessing, params
from AxonDeepSeg.params import (
    axon_suffix, myelin_suffix, axonmyelin_suffix,
    index_suffix, axonmyelin_index_suffix,
    morph_suffix, unmyelinated_morph_suffix, 
    instance_im_suffix, instance_suffix, 
    unmyelinated_suffix, unmyelinated_index_suffix,
    nerve_suffix, nerve_morph_suffix, nerve_index_suffix,
    diameter_overlay_suffix, axonmyelin_split_suffix, unassigned_myelin_suffix,
    unassigned_myelin_boundary_suffix, unassigned_myelin_nonboundary_suffix,
)
from AxonDeepSeg.morphometrics.fiber_split import myelin_split_masks


def launch_morphometrics_computation(path_img, path_prediction, axon_shape="circle", allow_large_images=False):
    """
    This function is equivalent to the morphometrics_extraction notebook of AxonDeepSeg.
    It automatically performs all steps (computations, savings, displays,...) of the
    morphometrics extraction of a given sample.
    :param path_img: path of the input image (microscopy sample)
    :param path_prediction: path of the segmented image (output of AxonDeepSeg)
    :param axon_shape: str: shape of the axon, can either be either be circle or an ellipse.
                            if shape of axon = 'circle', equivalent diameter is the diameter of the axon.
                            if shape of axon = 'ellipse', ellipse minor axis is the diameter of the axon.
    :param allow_large_images: bool: if True, allow reading images exceeding PIL's default
                            decompression bomb pixel limit.
    :return: none.
    """

    # If string, convert to Path objects
    path_img = convert_path(path_img)
    path_prediction = convert_path(path_prediction)

    try:
        # Read image
        img = ads.imread(path_img, allow_large_images=allow_large_images)

        # Read prediction
        pred = ads.imread(path_prediction, allow_large_images=allow_large_images)
    except (IOError, OSError) as e:
        print(("launch_morphometrics_computation: " + str(e)))
        raise
    else:

        # Get axon and myelin masks
        pred_axon = pred > 200
        pred_myelin = np.logical_and(pred >= 50, pred <= 200)

        # Get folder path
        path_folder = path_img.parent

        # Compute and save axon morphometrics
        stats_dataframe = get_axon_morphometrics(pred_axon, path_folder, axon_shape=axon_shape)
        save_axon_morphometrics(path_folder / "morphometrics.pkl", stats_dataframe)

        # Generate and save displays of axon morphometrics
        fig = draw_axon_diameter(img, path_prediction, pred_axon, pred_myelin, axon_shape=axon_shape)
        save_map_of_axon_diameters(path_folder, fig)

        # Compute and save aggregate morphometrics
        aggregate_metrics = get_aggregate_morphometrics(
            pred_axon, pred_myelin, path_folder, axon_shape=axon_shape
        )
        write_aggregate_morphometrics(path_folder, aggregate_metrics)


def save_myelin_split_masks(path_target, im_axon, im_myelin, labels):
    """
    Save the masks of the myelin split next to the image (the inference masks are not changed):
    '_seg-axonmyelin-split.png' (axonmyelin without the removed myelin: no two fibers touch),
    '_seg-myelin-unassigned.png' (all removed myelin), '_seg-myelin-unassigned-boundary.png'
    (boundaries between touching fibers) and '_seg-myelin-unassigned-nonboundary.png' (myelin no
    fiber can own). '_seg-axonmyelin-split.png' + '_seg-myelin-unassigned.png' = '_seg-axonmyelin.png'.

    :param path_target: path of the image
    :param im_axon: axon mask
    :param im_myelin: myelin mask (as predicted)
    :param labels: fiber label map from get_thickness_curvature_segmentation(im_axon, im_myelin)
    :return: dict of the saved masks (see fiber_split.myelin_split_masks)
    """
    masks = myelin_split_masks(im_axon, im_myelin, labels)
    base = str(Path(path_target).with_suffix(""))
    binary = lambda m: m.astype(np.uint8) * params.intensity['binary']
    axonmyelin = np.zeros(masks['myelin'].shape, np.uint8)
    axonmyelin[masks['myelin']] = params.intensity['myelin']
    axonmyelin[np.asarray(im_axon) > 0] = params.intensity['axon']
    ads.imwrite(base + str(axonmyelin_split_suffix), axonmyelin)
    ads.imwrite(base + str(unassigned_myelin_suffix), binary(masks['unassigned']))
    ads.imwrite(base + str(unassigned_myelin_boundary_suffix), binary(masks['boundary']))
    ads.imwrite(base + str(unassigned_myelin_nonboundary_suffix), binary(masks['nonboundary']))
    n_myelin = max(int(masks['myelin'].sum() + masks['unassigned'].sum()), 1)
    pct = lambda m: 100 * int(m.sum()) / n_myelin
    logger.info(f"Myelin split masks saved: {int(masks['unassigned'].sum())} myelin pixels removed "
                f"({pct(masks['unassigned']):.2f}%): {int(masks['nonboundary'].sum())} unassigned "
                f"({pct(masks['nonboundary']):.2f}%), {int(masks['boundary'].sum())} on boundaries "
                f"between fibers ({pct(masks['boundary']):.2f}%).")
    return masks


def load_mask(current_path_target: Path, semantic_class: str, suffix: str, allow_large_images: bool = False):
    """
    This function loads a mask based on the provided suffix. Will stop execution
    with exit code 3 if the mask is not found.

    :param current_path_target: Path of the target image
    :param semantic_class: Semantic class of the mask to load ('axon', 'myelin' or 'unmyelinated axon')
    :param suffix: Suffix to determine which mask to load
    :param allow_large_images: bool: if True, allow reading masks exceeding PIL's default
                            decompression bomb pixel limit.
    :return: Loaded mask image
    """
    mask_path = Path(str(current_path_target.with_suffix("")) + str(suffix))
    if mask_path.exists():
        return ads.imread(str(mask_path), allow_large_images=allow_large_images)
    else:
        msg = f"ERROR: Segmented {semantic_class} mask for image: `{str(current_path_target)}` " \
            f"is not present in the image folder. Please check that the {semantic_class} mask is " \
            " located in the image folder. If it is not present, perform segmentation of the " \
            "image first using ADS.\n"
        logger.error(msg)
        sys.exit(3)
    
def main(argv=None):
    ap = argparse.ArgumentParser(formatter_class=RawTextHelpFormatter)

    # Setting the arguments of the saving the morphometrics in excel file
    ap.add_argument(
        '-s', '--sizepixel',
        required=False,
        help='Pixel size of the image(s) to compute morphometrics, in micrometers. \n'
            + 'If no pixel size is specified, a pixel_size_in_micrometer.txt \n'
            + 'file needs to be added to the image folder path. The pixel size \n'
            + 'in that file will be used for the morphometrics computation.',
        default=None
    )
    ap.add_argument(
        '-i', '--imgpath',
        required=True,
        nargs='+',
        help='Path to the image.'
    )
    ap.add_argument(
        '-f', '--filename',
        required=False,
        help='Name of the excel file in which the morphometrics will be stored',
        default=morph_suffix
    )
    ap.add_argument(
        '-a', '--axonshape',
        required=False,
        help='Axon shape: circle \n\t    ellipse \n'
            + 'For computing morphometrics, axon shape can either be a circle or an ellipse',
        default="circle"
    )
    ap.add_argument(
        '-c', '--colorize',
        required=False,
        action='store_true',
        help='To save the instance segmentation image.'
    )
    ap.add_argument(
        '-u', '--unmyelinated',
        required=False,
        action='store_true',
        help='Toggles morphometrics for unmyelinated axons. This will only process masks with \n'
            +f'the "{unmyelinated_suffix}" suffix.'
    )
    ap.add_argument(
        '-n', '--nerve',
        required=False,
        action='store_true',
        help='Toggles morphometrics for nerve sections. This will only process masks with \n'
            +f'the "{nerve_suffix}" suffix, and compute axon density inside the nerve area.'
    )
    ap.add_argument(
        '-d', '--diameter-overlay',
        required=False,
        action='store_true',
        help='Generate a diameter overlay image with concentric shapes for each axon. \n'
            +'Works for myelinated axons with axon_shape="circle" or axon_shape="ellipse". \n'
            +'Skipped for unmyelinated and nerve modes.'
    )
    ap.add_argument(
        "--allow-large-images",
        dest="allow_large_images",
        required=False,
        action='store_true',
        default=False,
        help='Allow morphometrics computation on images exceeding PIL\'s default decompression bomb limit '
             f'(~178 Mpx). \nUse this for large microscopy acquisitions.',
    )
    ap.add_argument(
        "--myelin-split",
        dest="myelin_split",
        required=False,
        choices=['thickness_curvature', 'watershed'],
        default='thickness_curvature',
        help='How myelin is split between touching fibers to measure each fiber. \n'
             'thickness_curvature (default): thickness-aware, curvature-regularized split; myelin no fiber \n'
             '    can own is left unassigned and reported per fiber in the unassigned_myelin_* columns. \n'
             'watershed: legacy centroid-seeded watershed (nearest-axon split), as in earlier versions.',
    )
    ap.add_argument(
        "--no-split-masks",
        dest="split_masks",
        required=False,
        action='store_false',
        default=True,
        help='Do not save the masks of the myelin split. By default (with --myelin-split \n'
             f'thickness_curvature), "{axonmyelin_split_suffix}" (no two fibers touch), \n'
             f'"{unassigned_myelin_suffix}" (all removed myelin) and its "-boundary" and \n'
             '"-nonboundary" parts are saved next to the image. The inference masks are not changed.',
    )

    # Processing the arguments
    args = vars(ap.parse_args(argv))
    path_target_list = [Path(p) for p in args["imgpath"]]
    filename = str(args["filename"])
    axon_shape = str(args["axonshape"])
    colorization_flag = args["colorize"]
    unmyelinated_mode = args["unmyelinated"]
    nerve_mode = args["nerve"]
    diameter_overlay_flag = args["diameter_overlay"]
    allow_large_images = args["allow_large_images"]
    myelin_split = args["myelin_split"]
    split_masks_flag = args["split_masks"] and myelin_split == 'thickness_curvature'
    if nerve_mode:
        morphometrics_mode = 'nerve'
        target_suffix = nerve_suffix
        target_index_suffix = nerve_index_suffix
        colorization_flag = False
        if filename is str(morph_suffix):
            # change to appropriate morphometrics output filename
            filename = str(nerve_morph_suffix)
    elif unmyelinated_mode:
        morphometrics_mode = 'unmyelinated'
        target_suffix = unmyelinated_suffix
        target_index_suffix = unmyelinated_index_suffix
        if filename is str(morph_suffix):
            filename = str(unmyelinated_morph_suffix)
        if colorization_flag:
            logger.warning("Colorization not supported for unmyelinated axons. Ignoring the -c flag.")
            colorization_flag = False
    else:
        morphometrics_mode = 'myelinated'
        target_suffix = axonmyelin_suffix
        target_index_suffix = axonmyelin_index_suffix

    # Tuple of valid file extensions
    validExtensions = (
                        ".jpeg",
                        ".jpg",
                        ".tif",
                        ".tiff",
                        ".png"
                        )

    flag_morp_batch = False # True, if batch morphometrics is to be computed else False
    target_list = []        # list of image paths for batch morphometrics computations

    logger.add("axondeepseg.log", level='DEBUG', enqueue=True)
    logger.info(f'Logging initialized for morphometrics in "{os.getcwd()}".')
    logger.info(AxonDeepSeg.__version_string__)
    logger.info(f'Arguments: {args}')

    def check_mask_exists(path_target, mask_suffix, search_dir):
        return (Path(path_target).stem + str(mask_suffix)) in os.listdir(search_dir)

    for dir_iter in path_target_list:
        if dir_iter.is_dir(): # batch morphometrics
            flag_morp_batch = True
            # identify the images; ignore masks but make sure they are present
            target_list += [
                Path(dir_iter / path_target) 
                for path_target in os.listdir(dir_iter) if (
                    Path(path_target).suffix.lower() in validExtensions 
                    and not path_target.endswith(str(axon_suffix))
                    and not path_target.endswith(str(myelin_suffix))
                    and not path_target.endswith(str(axonmyelin_suffix))
                    and not path_target.endswith(str(unmyelinated_suffix))
                    and not path_target.endswith(str(nerve_suffix))
                    and (
                        check_mask_exists(path_target, target_suffix, dir_iter)
                    )
                )
            ]

    if flag_morp_batch: # If flag_morph_batch = True, set the path_target_list to target_list.
        path_target_list = target_list

    for current_path_target in tqdm(path_target_list):
        if current_path_target.suffix.lower() in validExtensions:

            match morphometrics_mode:
                case 'myelinated':
                    # load the axon and myelin masks
                    pred_axon = load_mask(current_path_target, 'axon', axon_suffix, allow_large_images=allow_large_images)
                    pred_myelin = load_mask(current_path_target, 'myelin', myelin_suffix, allow_large_images=allow_large_images)
                case 'unmyelinated':
                    # load the unmyelinated axon mask
                    pred_uaxon = load_mask(current_path_target, 'unmyelinated axon', unmyelinated_suffix, allow_large_images=allow_large_images)
                case 'nerve':
                    # load the nerve mask
                    pred_nerve = load_mask(current_path_target, 'nerve', nerve_suffix, allow_large_images=allow_large_images)
                    # also load axon and myelin masks for removal process
                    pred_axon = load_mask(current_path_target, 'axon', axon_suffix, allow_large_images=allow_large_images)
                    pred_myelin = load_mask(current_path_target, 'myelin', myelin_suffix, allow_large_images=allow_large_images)


            if args["sizepixel"] is not None:
                psm = float(args["sizepixel"])
            else:  # Handle cases if no resolution is provided on the CLI

                # Check if a pixel size file exists, if so read it.
                if (current_path_target.parent / 'pixel_size_in_micrometer.txt').exists():

                    resolution_file = open(current_path_target.parent / 'pixel_size_in_micrometer.txt', 'r')

                    psm = float(resolution_file.read())
                else:

                    msg = "ERROR: No pixel size is provided, and there is no pixel_size_in_micrometer.txt file for " \
                        f"image: `{str(current_path_target)}` in the image folder. Please provide a pixel size (using " \
                        "argument -s), or add a pixel_size_in_micrometer.txt file containing the pixel size value.\n"
                    logger.error(msg)
                    sys.exit(3)

            # Compute statistics
            
            match morphometrics_mode:
                case 'myelinated':
                    arg1 = pred_axon
                    arg2 = pred_myelin
                case 'unmyelinated':
                    arg1 = pred_uaxon
                    arg2 = None
                case 'nerve':
                    arg1 = pred_nerve
                    arg2 = None
            save_split_masks = split_masks_flag and morphometrics_mode == 'myelinated'

            morph_output = get_axon_morphometrics(
                im_axon=arg1, 
                im_myelin=arg2, 
                pixel_size=psm, 
                axon_shape=axon_shape, 
                return_index_image=True,
                return_border_info=True,
                return_instance_seg=colorization_flag,
                return_im_axonmyelin_label=colorization_flag or save_split_masks,
                myelin_split=myelin_split,
            )
            # unpack the morphometrics output
            stats_dataframe, index_image_array = morph_output[0:2]
            extra_outputs = list(morph_output[2:])
            if colorization_flag:
                instance_seg_image = extra_outputs.pop(0)
            if colorization_flag or save_split_masks:
                instance_map = extra_outputs.pop(0)
            if save_split_masks:
                save_myelin_split_masks(current_path_target, pred_axon, pred_myelin, instance_map)

            morph_filename = current_path_target.stem + "_" + filename

            if morphometrics_mode == 'nerve':
                save_nerve_morphometrics_to_json(stats_dataframe, current_path_target.parent / morph_filename)

            # save the current contents in the file
            if not (morph_filename.lower().endswith((".xlsx", ".csv", ".json"))):  # If the user didn't add the extension, add it here
                morph_filename = morph_filename + '.xlsx'

            try:
                if not morphometrics_mode == 'nerve':
                    save_axon_morphometrics(current_path_target.parent / morph_filename, stats_dataframe)

                # Generate the index image
                if str(current_path_target) == str(current_path_target.parts[-1]):
                    outfile_basename = str(current_path_target.parent / str(current_path_target.with_suffix("")))
                else:
                    # in case current_path_target already contains the parent directory
                    outfile_basename = str(current_path_target.with_suffix(""))
                
                if morphometrics_mode == 'myelinated':
                    ads.imwrite(outfile_basename + str(index_suffix), index_image_array)

                # Generate the colored image
                bg_image_path = str(current_path_target.with_suffix("")) + str(target_suffix)
                index_overlay_fname = outfile_basename + str(target_index_suffix)
                postprocessing.generate_and_save_colored_image_with_index_numbers(
                    filename=index_overlay_fname,
                    axonmyelin_image_path=bg_image_path,
                    index_image_array=index_image_array,
                    allow_large_images=allow_large_images,
                )
                
                if colorization_flag:
                    # Save instance segmentation
                    ads.imwrite(outfile_basename + str(instance_im_suffix), instance_seg_image)
                    instance_map = instance_map.astype(np.uint16)
                    ads.imwrite(outfile_basename + str(instance_suffix), instance_map, use_16bit=True)

                # Generate diameter overlay if requested (myelinated mode only, circle or ellipse axon shape)
                if diameter_overlay_flag and morphometrics_mode == 'myelinated':
                    overlay_array = postprocessing.generate_diameter_overlay(
                        stats_dataframe, 
                        pred_axon.shape, 
                        psm,
                        axon_shape=axon_shape
                    )
                    if overlay_array is not None:
                        overlay_fname = outfile_basename + str(diameter_overlay_suffix)
                        postprocessing.save_diameter_overlay(overlay_array, overlay_fname)

                logger.info("Morphometrics file: {} has been saved in the {} directory",
                    morph_filename,
                    str(current_path_target.parent.absolute()),
                )
            except IOError:
                logger.warning(f"Cannot save morphometrics data or associated index images for file {morph_filename}.")

            # in nerve mode, edit the segmentation masks to remove outside of nerve section
            if morphometrics_mode == 'nerve':
                new_pred_axon, new_pred_myelin = remove_outside_nerve(pred_axon, pred_myelin, pred_nerve)

                # re-trigger axon morph computation on updated masks
                logger.warning(f"Recomputing axon morphometrics to exclude axons outside the nerve fascicles in {current_path_target / morph_filename}")
                morph_output = get_axon_morphometrics(
                    im_axon=new_pred_axon, 
                    im_myelin=new_pred_myelin, 
                    pixel_size=psm, 
                    axon_shape=axon_shape, 
                    return_index_image=True,
                    return_border_info=True,
                    return_instance_seg=colorization_flag,
                    myelin_split=myelin_split,
                )
                stats_dataframe, index_image_array = morph_output[0:2]
                axon_morph_filename = current_path_target.stem + "_" + str(morph_suffix)
                cleaned_axon_morph_fname = current_path_target.parent / axon_morph_filename
                save_axon_morphometrics(cleaned_axon_morph_fname, stats_dataframe)
        
                # count the number of axons in the axon_morphometrics.xlsx file, print density
                nerve_morph_fname = current_path_target.parent / morph_filename
                nerve_seg_fname = current_path_target.parent / (current_path_target.stem + str(nerve_suffix))
                compute_axon_density(
                    cleaned_axon_morph_fname,
                    nerve_morph_fname,
                    nerve_seg_fname,
                    allow_large_images=allow_large_images
                )

        else:
            logger.warning("The path(s) specified is/are not image(s). Please update the input path(s) and try again.")
            break
    sys.exit(0)


# Calling the script
if __name__ == '__main__':
    with logger.catch():
        main()
