from pathlib import Path
import os
import numpy as np
from skimage import measure
import torch
from PIL import Image
from loguru import logger
from typing import List, Literal, NoReturn

# AxonDeepSeg imports
from AxonDeepSeg.visualization.merge_masks import merge_masks
from AxonDeepSeg import ads_utils
from AxonDeepSeg.ads_utils import _LARGE_IMAGE_PIXEL_LIMIT
from AxonDeepSeg.params import nnunet_suffix, intensity, myelin_suffix, unassigned_myelin_suffix
from AxonDeepSeg.morphometrics.fiber_split import get_thickness_curvature_segmentation

os.environ['nnUNet_raw'] = 'UNDEFINED'
os.environ['nnUNet_results'] = 'UNDEFINED'
os.environ['nnUNet_preprocessed'] = 'UNDEFINED'
from AxonDeepSeg.fast_predictor import AdsPredictor

def get_checkpoint_name(checkpoint_folder_path: Path) -> str:
    '''
    Get the name of the checkpoint file in the given folder, with priority for 
    best validation checkpoint.

    Parameters
    ----------
    checkpoint_folder_path : pathlib.Path
        Path to the folder containing the .pth checkpoint file.

    Returns
    -------
    str
        Name of the checkpoint file, e.g. 'checkpoint_best.pth'.
    '''
    if (checkpoint_folder_path / 'checkpoint_best.pth').exists():
        return 'checkpoint_best.pth'
    elif (checkpoint_folder_path / 'checkpoint_final.pth').exists():
        return 'checkpoint_final.pth'
    else:
        # Return checkpoint with most recent modification time
        checkpoints_namesorted=sorted(checkpoint_folder_path.glob('*.pth'))
        return checkpoints_namesorted[-1].name


def extract_from_nnunet_prediction(pred, pred_path, class_name, class_value) -> str:
    '''
    Extracts the given class from the nnunet raw prediction, saves it in a 
    separate mask and return the path of the extracted mask.

    Parameters
    ----------
    pred : np.ndarray
        The raw prediction from nnunet with values 0, 1, 2, ...
    pred_path : pathlib.Path
        Path to the raw prediction file; We expect its filename to end 
        with '_seg-nnunet.png'
    class_name : str
        Name of the class to extract. e.g. 'axon', 'myelin', etc.
    class_value : int
        Value of the class in the raw prediction.

    Errors
    ------
    ValueError
        If the class value is not found in the raw prediction.
    ValueError
        If the raw nnunet prediction file does not end with '_seg-nnunet.png'.

    Returns
    -------
    new_fname : str
        Path to the extracted class mask saved.
    '''

    pred_path = ads_utils.convert_path(pred_path)

    if not np.any(pred == class_value):
        logger.warning(f'Class value {class_value} not found in the raw prediction.')
    
    if not pred_path.name.endswith(str(nnunet_suffix)):
        raise NameError(f'Raw nnunet pred file does not end with "{nnunet_suffix}".')
    
    extraction = np.zeros_like(pred)
    extraction[pred == class_value] = intensity['binary']
    new_fname = str(pred_path).replace(str(nnunet_suffix), f'_seg-{class_name}.png')
    ads_utils.imwrite(new_fname, extraction)

    return new_fname

def remove_unassigned_myelin(path_axon, path_myelin, allow_large_images: bool=False) -> int:
    '''
    Split the myelin between fibers (thickness-aware, curvature-regularized; see
    morphometrics/fiber_split.py) and move the myelin that no fiber can plausibly own
    (mostly filler at multi-fiber junctions, and thin flaps) out of the myelin mask and
    into a separate '_seg-myelin-unassigned.png' mask next to it. The myelin mask is
    overwritten. Myelin in components that contain no axon is left untouched.

    Parameters
    ----------
    path_axon : str or pathlib.Path
        Path to the axon mask.
    path_myelin : str or pathlib.Path
        Path to the myelin mask; must end with '_seg-myelin.png'. Overwritten.
    allow_large_images : bool, optional
        Allow reading masks exceeding PIL's default decompression bomb limit.

    Returns
    -------
    n_unassigned : int
        Number of myelin pixels moved to the unassigned mask.
    '''
    path_axon = ads_utils.convert_path(path_axon)
    path_myelin = ads_utils.convert_path(path_myelin)
    if not path_myelin.name.endswith(str(myelin_suffix)):
        raise NameError(f'Myelin mask file does not end with "{myelin_suffix}".')
    path_unassigned = path_myelin.with_name(
        path_myelin.name.replace(str(myelin_suffix), str(unassigned_myelin_suffix))
    )

    axon = ads_utils.imread(path_axon, allow_large_images=allow_large_images) > 0
    myelin = ads_utils.imread(path_myelin, allow_large_images=allow_large_images) > 0
    myelin &= ~axon

    labels = get_thickness_curvature_segmentation(axon, myelin)
    # only myelin the split actually set aside: components holding at least one axon
    components = measure.label(axon | myelin, connectivity=1)
    with_axon = np.zeros(components.max() + 1, bool)
    with_axon[np.unique(components[axon])] = True
    with_axon[0] = False
    unassigned = myelin & (labels == 0) & with_axon[components]

    ads_utils.imwrite(path_myelin, (myelin & ~unassigned).astype(np.uint8) * intensity['binary'])
    ads_utils.imwrite(path_unassigned, unassigned.astype(np.uint8) * intensity['binary'])
    n_unassigned = int(unassigned.sum())
    logger.info(f'Moved {n_unassigned} unassigned myelin pixels '
                f'({100 * n_unassigned / max(int(myelin.sum()), 1):.2f}% of myelin) to {path_unassigned.name}.')
    return n_unassigned


def find_folds(
            path_model: Path,
            model_type: Literal['light', 'ensemble']='light',
            ) -> List:
    '''
    For a given model, find the folders containing the folds

    Parameters
    ----------
    path_model : pathlib.Path
        Path to the folder model
    model_type :  Literal['light', 'ensemble'], optional
        Type of model, by default 'light'.       

    Returns
    -------
    List
        List of paths to the folds folders.
    '''
    
    if model_type == 'light':
        folds_avail = ['all']
    else:
        folds_avail = [str(f).split('_')[-1] for f in path_model.glob('fold_*')]

    return folds_avail

def axon_segmentation(
                    path_inputs: List[Path],
                    path_model: Path,
                    model_type: Literal['light', 'ensemble']='light',
                    gpu_id: int=-1,
                    verbosity_level: int=0,
                    allow_large_images: bool=False,
                    backend: str='auto',
                    tile_step_size: float=0.5,
                    split_myelin: bool=True,
                    ) -> NoReturn:
    '''
    Segment images by applying a nnU-Net pretrained model.

    Parameters
    ----------
    path_inputs : List[pathlib.Path]
        List of images to segment. We assume they all exist and are already in
        the correct format expected by the model (nb of channels, image format).
    path_model : pathlib.Path
        Path to the folder of the nnU-Net pretrained model. We assume it exists.
    model_type : Literal['light', 'ensemble'], optional
        Type of model, by default 'light'.
    gpu_id : int, optional
        GPU ID to use for cuda acceleration. -1 to use CPU, by default -1.
    verbosity_level : int, optional
        Level of verbosity, by default 0.
    backend : str, optional
        Execution backend for the forward pass: 'auto', 'torch', 'torch-fp16' or
        'coreml'. By default 'auto', which picks the fastest one available.
    tile_step_size : float, optional
        Sliding-window overlap, by default 0.5. Larger means fewer, less
        overlapping tiles: faster and slightly less accurate.
    split_myelin : bool, optional
        For axon+myelin models, split the myelin between touching fibers and move myelin
        no fiber can own from '_seg-myelin.png' to '_seg-myelin-unassigned.png' before
        building '_seg-axonmyelin.png'. By default True.
    '''
    # Raise PIL's pixel limit before nnUNet spawns its workers so that large images
    # can be read during preprocessing. On Linux (fork), workers inherit the parent's
    # module state. On macOS (spawn), workers start fresh but inherit env vars — the
    # ads_pil_patch.pth hook in site-packages checks this var at startup.
    if allow_large_images:
        Image.MAX_IMAGE_PIXELS = _LARGE_IMAGE_PIXEL_LIMIT
        os.environ["ADS_ALLOW_LARGE_IMAGES"] = "1"

    # find all available folds
    folds_avail = find_folds(path_model, model_type)

    if torch.cuda.is_available() and gpu_id >= 0:
        device = torch.device('cuda', gpu_id)
    elif torch.backends.mps.is_available():
        logger.info('MPS device detected. Using MPS for inference.')
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    # instantiate predictor
    predictor = AdsPredictor(
        backend=backend,
        tile_step_size=tile_step_size,
        perform_everything_on_device=True if device.type == 'cuda' else False,
        device=device,
    )
    logger.info('Running inference on device: {}'.format(predictor.device))

    # find checkpoint name (identical for all folds)
    chkpt_name = get_checkpoint_name(path_model / f'fold_{folds_avail[0]}')
    # init network architecture and load checkpoint
    predictor.initialize_from_trained_model_folder(
        str(path_model),
        use_folds=folds_avail,
        checkpoint_name=chkpt_name,
    )
    logger.info('Model successfully loaded.')

    # create input list
    input_list = [ [str(p)] for p in path_inputs]
    target_suffix = str(nnunet_suffix.with_suffix(''))
    data_format = predictor.dataset_json['file_ending'] # e.g. '.png'
    output_list = [ str(p).replace(data_format, target_suffix) for p in path_inputs ]

    # nnU-Net's pooled path spawns 8 export workers plus a 3-worker preprocessing
    # iterator, and never parallelises the forward pass. Measured on an M5 it lost
    # at every batch size tried (9, 15 and 64 images) while producing byte-identical
    # output, so AxonDeepSeg always takes the sequential path.
    # Note: predict_from_files_sequential is an internal nnunetv2 method; verify it
    # still exists when bumping the nnunetv2==2.8.1 pin in pyproject.toml.
    predictor.predict_from_files_sequential(
        list_of_lists_or_source_folder=input_list,
        output_folder_or_list_of_truncated_output_files=output_list,
        save_probabilities=False,
        overwrite=True,
    )

    # Clean up env var so it doesn't leak to unrelated subprocesses later
    os.environ.pop("ADS_ALLOW_LARGE_IMAGES", None)

    output_structure = predictor.dataset_json['labels']
    output_classes = sorted(list(output_structure.keys()))
    output_classes.remove('background')
    has_axonmyelin_seg = {'axon', 'myelin'} <= set(output_classes)

    # nnUNet outputs a single file will all classes mapped to consecutive ints
    for pred_path in output_list:
        fname = pred_path + data_format
        raw_pred = ads_utils.imread(fname)
        new_masks = {}

        for c in output_classes:
            class_value = output_structure[c]
            new_masks[c] = extract_from_nnunet_prediction(raw_pred, fname, c, class_value)
        logger.info(f'Successfully saved masks for classes: {output_classes}.')

        if has_axonmyelin_seg:
            if split_myelin:
                remove_unassigned_myelin(new_masks['axon'], new_masks['myelin'],
                                         allow_large_images=allow_large_images)
            merge_masks(new_masks['axon'], new_masks['myelin'])

        Path(fname).unlink()