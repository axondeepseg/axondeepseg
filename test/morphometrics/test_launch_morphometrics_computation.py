# coding: utf-8

from pathlib import Path
import random
import string
import pytest
import shutil
import glob
import sys

import AxonDeepSeg
import AxonDeepSeg.ads_utils as ads
from AxonDeepSeg.morphometrics.launch_morphometrics_computation import launch_morphometrics_computation
from AxonDeepSeg.morphometrics.compute_morphometrics import load_axon_morphometrics
from AxonDeepSeg.params import (
    axonmyelin_suffix, axon_suffix, myelin_suffix, morph_suffix,
    index_suffix, axonmyelin_index_suffix, instance_suffix, instance_im_suffix,
    unmyelinated_suffix, unmyelinated_morph_suffix, diameter_overlay_suffix,
    unassigned_myelin_suffix, axonmyelin_split_suffix,
    unassigned_myelin_boundary_suffix, unassigned_myelin_nonboundary_suffix,
)
import numpy as np
import pandas as pd


class TestCore(object):
    def setup_method(self):
        # Get the directory where this current file is saved
        self.fullPath = Path(__file__).resolve().parent
        # Move up to the test directory, "test/"
        self.testPath = self.fullPath.parent
        self.dataPath = self.testPath / '__test_files__' / '__test_demo_files__'

        self.morphometricsFile =  "image" + "_" + str(morph_suffix)
        self.axon_shape = "ellipse"         # axon shape is set to ellipse
        self.morphometricsPath = self.dataPath / self.morphometricsFile
        self.nerve_test_file = (
            self.testPath /
            '__test_files__' /
            '__test_aggregate__' / 
            'all_subjects' /
            'subject 1' /
            'image.png'
            )

    def teardown_method(self):

        if self.morphometricsPath.exists():
            self.morphometricsPath.unlink()

        # myelin split masks saved by default next to the demo image
        for suffix in (axonmyelin_split_suffix, unassigned_myelin_suffix,
                       unassigned_myelin_boundary_suffix, unassigned_myelin_nonboundary_suffix):
            (self.dataPath / f'image{suffix}').unlink(missing_ok=True)

        logfile = self.testPath / 'axondeepseg.log'
        if logfile.exists():
            logfile.unlink()
        
        if (self.dataPath / f'image{instance_suffix}').exists():
            (self.dataPath / f'image{instance_suffix}').unlink()

        if (self.dataPath / f'image{instance_im_suffix}').exists():
            (self.dataPath / f'image{instance_im_suffix}').unlink()

        if (self.nerve_test_file.parent / 'image_nerve_index.png').exists():
            (self.nerve_test_file.parent / 'image_nerve_index.png').unlink()
        if (self.nerve_test_file.parent / 'image_nerve_morphometrics.json').exists():
            (self.nerve_test_file.parent / 'image_nerve_morphometrics.json').unlink()

        overlay_path = self.dataPath / f'image{diameter_overlay_suffix}'
        if overlay_path.exists():
            overlay_path.unlink()

    # --------------launch_morphometrics_computation tests-------------- #
    @pytest.mark.unit
    def test_launch_morphometrics_computation_saves_expected_files(self):
        expectedFiles = {'aggregate_morphometrics.txt',
                         'AxonDeepSeg_map-axondiameter.png',
                         'morphometrics.pkl'
                         }

        pathImg = self.dataPath / 'image.png'
        pathPrediction = self.dataPath / ('image' + str(axonmyelin_suffix))

        launch_morphometrics_computation(str(pathImg), str(pathPrediction))

        for fileName in expectedFiles:
            fullFilePath = self.dataPath / fileName
            assert fullFilePath.is_file()
            fullFilePath.unlink()

    @pytest.mark.unit
    def test_launch_morphometrics_computation_saves_expected_files_with_axon_as_ellipse(self):
        expectedFiles = {'aggregate_morphometrics.txt',
                         'AxonDeepSeg_map-axondiameter.png',
                         'morphometrics.pkl'
                         }

        pathImg = self.dataPath / 'image.png'
        pathPrediction = self.dataPath / ('image' + str(axonmyelin_suffix))

        launch_morphometrics_computation(str(pathImg), str(pathPrediction), axon_shape=self.axon_shape)

        for fileName in expectedFiles:
            fullFilePath = self.dataPath / fileName
            assert fullFilePath.is_file()
            fullFilePath.unlink()

    @pytest.mark.unit
    def test_launch_morphometrics_computation_errors_for_missing_file(self):
        nonExistingFile = ''.join(random.choice(string.ascii_lowercase) for i in range(16))
        pathPrediction = self.dataPath / ('image' + str(axonmyelin_suffix))

        with pytest.raises((IOError, OSError)):
            launch_morphometrics_computation(str(nonExistingFile), str(pathPrediction))

    # --------------load_mask tests-------------- #
    @pytest.mark.unit
    def test_load_mask_forwards_allow_large_images_true_to_imread(self, monkeypatch):
        pathImg = self.dataPath / 'image.png'

        captured = {}
        original_imread = ads.imread
        def fake_imread(filename, *args, **kwargs):
            captured['allow_large_images'] = kwargs.get('allow_large_images')
            return original_imread(filename)
        monkeypatch.setattr(ads, 'imread', fake_imread)

        AxonDeepSeg.morphometrics.launch_morphometrics_computation.load_mask(
            pathImg, 'axon', axon_suffix, allow_large_images=True
        )

        assert captured['allow_large_images'] is True

    @pytest.mark.unit
    def test_load_mask_defaults_to_disallowing_large_images(self, monkeypatch):
        pathImg = self.dataPath / 'image.png'

        captured = {}
        original_imread = ads.imread
        def fake_imread(filename, *args, **kwargs):
            captured['allow_large_images'] = kwargs.get('allow_large_images')
            return original_imread(filename)
        monkeypatch.setattr(ads, 'imread', fake_imread)

        AxonDeepSeg.morphometrics.launch_morphometrics_computation.load_mask(
            pathImg, 'axon', axon_suffix
        )

        assert captured['allow_large_images'] is False

    # --------------main (cli) tests-------------- #
    @pytest.mark.unit
    def test_main_cli_runs_successfully_with_valid_inputs(self):
        pathImg = self.dataPath / 'image.png'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-s", "0.07", "-i", str(pathImg), "-f", str(morph_suffix)])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0) and self.morphometricsPath.exists()
    
    @pytest.mark.unit
    def test_main_cli_runs_successfully_with_valid_inputs_for_folder_input_with_pixel_size_file(self):
        pathImg = self.dataPath / 'image.png'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg)])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0) and self.morphometricsPath.exists()

    @pytest.mark.unit
    def test_main_cli_runs_successfully_with_valid_inputs_for_save_morphometrics_as_csv(self):
        pathImg = self.dataPath / 'image.png'

        self.morphometricsFile = pathImg.stem + "_" + morph_suffix.stem + ".csv"
        self.morphometricsPath = self.dataPath / self.morphometricsFile

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), '-f', (morph_suffix.stem + '.csv')])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0) and self.morphometricsPath.exists()

    @pytest.mark.unit
    def test_main_cli_runs_successfully_with_valid_inputs_in_unmyelinated_mode(self):
        pathImg = self.dataPath / 'image.png'

        self.uMorphometricsFile = pathImg.stem + "_" + unmyelinated_morph_suffix.stem + ".csv"
        self.uMorphometricsPath = self.dataPath / self.uMorphometricsFile

        # copy axon pred to simulate unmyelinated axon mask
        axonMaskPath = self.dataPath / ('image' + str(axon_suffix))
        uAxonMaskPath = self.dataPath / ('image' + str(unmyelinated_suffix))
        shutil.copy(axonMaskPath, uAxonMaskPath)

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), "-f", (unmyelinated_morph_suffix.stem + '.csv'), "-u"])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0) and self.uMorphometricsPath.exists()

        # unlink simulated unmyelinated axon mask
        uAxonMaskPath.unlink()

    @pytest.mark.unit
    def test_main_cli_successfully_outputs_index_and_colored_image(self):
        expected_outut_images_filenames = \
            [self.dataPath / ("image" + str(index_suffix)), self.dataPath / ("image" + str(axonmyelin_index_suffix))]
        pathImg = self.dataPath / 'image.png'

        self.morphometricsFile = "axon_morphometrics.csv"
        self.morphometricsPath = self.dataPath / self.morphometricsFile

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), '-f', 'axon_morphometrics.csv'])

        assert expected_outut_images_filenames[0].exists() and expected_outut_images_filenames[1].exists()

    @pytest.mark.unit
    def test_main_cli_runs_successfully_with_valid_inputs_for_custom_morphometrics_file_name(self):
        pathImg = self.dataPath / 'image.png'
        self.morphometricsFile = 'test_morphometrics.xlsx'
        self.morphometricsPath = self.dataPath / (pathImg.stem + '_' + self.morphometricsFile)

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), "-f", "test_morphometrics.xlsx"])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0) and self.morphometricsPath.exists()

        # unlink the morphometrics file
        self.morphometricsPath.unlink()
    
    @pytest.mark.unit
    def test_main_cli_runs_successfully_with_valid_inputs_with_axon_shape_as_ellipse(self):
        pathImg = self.dataPath / 'image.png'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), "-a", "ellipse"])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0) and self.morphometricsPath.exists()
    
    @pytest.mark.unit
    def test_main_cli_runs_successfully_with_valid_inputs_with_axon_shape_as_circle(self):
        pathImg = self.dataPath / 'image.png'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), "-a", "circle"])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0) and self.morphometricsPath.exists()

    @pytest.mark.unit
    def test_main_cli_runs_successfully_for_generating_morphometrics_multiple_images(self):
        pathImg = self.dataPath / 'image.png'
        
        # path of `__test_demo_files__` directory
        pathDirCopy = self.dataPath.parent / '__test_demo_files_copy__'

        if not pathDirCopy.exists():
            # Make a copy of `__test_demo_files__` directory
            shutil.copytree(self.dataPath, pathDirCopy, copy_function=shutil.copy)
        pathImgCopy = self.dataPath.parent / '__test_demo_files_copy__' / 'image.png'
        morphometricsPathCopy = self.dataPath.parent / '__test_demo_files_copy__' / self.morphometricsFile

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), str(pathImgCopy)])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0) and self.morphometricsPath.exists() and morphometricsPathCopy.exists()
        
        # unlink the morphometrics file
        morphometricsPathCopy.unlink() 

    @pytest.mark.unit
    def test_main_cli_runs_successfully_for_batch_morphometrics_multiple_images(self):
        
        # path of `__test_demo_files__` directory
        pathDirCopy = self.dataPath.parent / '__test_demo_files_copy__'

        if not pathDirCopy.exists():
            # Make a copy of `__test_demo_files__` directory
            shutil.copytree(self.dataPath, pathDirCopy, copy_function=shutil.copy)
        
        list_images = glob.glob(str(pathDirCopy / 'image*.png'))

        for image in list_images:
            img = image.replace("image", "img") 
            shutil.copy(pathDirCopy / Path(image), pathDirCopy / Path(img)) # duplicate the images to test batch morphometrics CLI command

        morphometricsImagePathCopy = self.dataPath.parent / '__test_demo_files_copy__' / self.morphometricsFile # morphometrics file of `image.png` image
        morphometricsImgPathCopy = self.dataPath.parent / '__test_demo_files_copy__' / ('img' + '_' + str(morph_suffix)) # morphometrics file of `img.png` image
        indexImagePathCopy = self.dataPath.parent / '__test_demo_files_copy__' / ('image_axonmyelin_index.png') # index image
        indexImgPathCopy = self.dataPath.parent / '__test_demo_files_copy__' / ('img_axonmyelin_index.png') # index image

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathDirCopy)])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0) and morphometricsImagePathCopy.exists() and morphometricsImgPathCopy.exists()
        
        # Assert that the index images are created.
        assert indexImagePathCopy.exists()
        assert indexImgPathCopy.exists()

        # unlink the morphometrics file
        morphometricsImagePathCopy.unlink() 
        morphometricsImgPathCopy.unlink() 

        # remove the duplicated images
        list_images = glob.glob(str(pathDirCopy / 'img*.png')) # list of duplicated images
        for image in list_images:
            if  Path(image).exists():
                Path(image).unlink()

    @pytest.mark.exceptionhandling
    def test_main_cli_handles_exception_if_image_is_not_segmented(self):
        self.dataPath = self.testPath / '__test_files__' / '__test_segment_files__'
        pathImg = self.dataPath / 'image.png'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg)])

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 3)
    
    @pytest.mark.exceptionhandling
    def test_main_cli_handles_exception_for_myelin_mask_not_present(self):
        pathImg = self.dataPath / 'image.png'

        # myelin mask path
        pathMyelin = self.dataPath / ('image' + str(myelin_suffix))

        # Read the myelin mask
        myelinMask = ads.imread(str(pathMyelin))

        # Delete the myelin mask for exception
        if pathMyelin.exists():
            pathMyelin.unlink()

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg)])

        # Save the myelin mask back to the `__test_demo_files__`
        ads.imwrite(str(pathMyelin), myelinMask)

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 3)

    @pytest.mark.exceptionhandling
    def test_main_cli_handles_exception_for_axon_mask_not_present(self):
        pathImg = self.dataPath / 'image.png'
        
        # axon mask path
        pathAxon = self.dataPath / ('image' + str(axon_suffix))

        # Read the axon mask
        axonMask = ads.imread(str(pathAxon))

        if pathAxon.exists():
            pathAxon.unlink()

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg)])

        # Save the axon mask back to the `__test_demo_files__`
        ads.imwrite(str(pathAxon), axonMask)

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 3)

    @pytest.mark.exceptionhandling
    def test_main_cli_handles_exception_for_uaxon_mask_not_present(self):
        pathImg = self.dataPath / 'image.png'
        
        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), "-u"])
        
        assert (pytest_wrapped_e.type == SystemExit)

    @pytest.mark.integration
    def test_main_cli_creates_logfile(self):
        pathImg = self.dataPath / 'image.png'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-s", "0.07", "-i", str(pathImg), "-f", str(morph_suffix)])

        assert Path('axondeepseg.log').exists()

    @pytest.mark.integration
    def test_main_cli_successfully_outputs_colorized_image_and_16b_instance_map(self):
        pathImg = self.dataPath / 'image.png'
        colorized_im_filename = self.dataPath / f'image{instance_im_suffix}'
        instance_seg_filename = self.dataPath / f'image{instance_suffix}'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), "-c"])
        
        assert colorized_im_filename.exists()
        assert instance_seg_filename.exists()
        # Check if the instance map is saved as a 16-bit image
        instance_map = ads.imread(str(instance_seg_filename), use_16bit=True)
        assert instance_map.dtype == 'uint16'

    @pytest.mark.integration
    def test_main_cli_gives_consistent_morphometrics_and_instance_map(self):
        pathImg = self.dataPath / 'image.png'
        instance_seg_filename = self.dataPath / f'image{instance_suffix}'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(pathImg), "-c"])

        # Check if the instance map is consistent with the morphometrics file
        morphometrics_df = load_axon_morphometrics(self.dataPath / f'image_{morph_suffix}')
        instance_map = ads.imread(str(instance_seg_filename), use_16bit=True)

        n_axons = len(morphometrics_df)
        # all lines that contain a NaN = invalid axons for which no myelin was found
        n_invalid_axons = morphometrics_df.isna().any(axis=1).sum() # should be 0 for this test image

        unique_instance_ids = set(instance_map.flatten())
        n_axons_in_instance_map = len(unique_instance_ids) - 1  # -1 to exclude background (0)
    
        assert (n_axons - n_invalid_axons) == n_axons_in_instance_map

    @pytest.mark.integration
    def test_main_cli_runs_successfully_with_valid_inputs_in_nerve_mode(self):
        path_img = self.nerve_test_file
        expected = path_img.parent / 'image_nerve_morphometrics_expected.json'

        output_nerve_morphometrics = path_img.parent / 'image_nerve_morphometrics.json'
        output_nerve_index = path_img.parent / 'image_nerve_index.png'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(path_img), "-n", "-s", "0.00236"])

        assert output_nerve_morphometrics.exists()
        assert output_nerve_index.exists()
        assert output_nerve_morphometrics.read_text() == expected.read_text()

    @pytest.mark.integration
    def test_main_cli_creates_diameter_overlay_in_circle_mode(self):
        pathImg = self.dataPath / 'image.png'
        overlay_path = self.dataPath / f'image{diameter_overlay_suffix}'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(
                ["-i", str(pathImg), "-a", "circle", "-d"]
            )

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0)
        assert overlay_path.exists(), f"Expected diameter overlay at {overlay_path}"

    @pytest.mark.integration
    def test_main_cli_creates_diameter_overlay_in_ellipse_mode(self):
        pathImg = self.dataPath / 'image.png'
        overlay_path = self.dataPath / f'image{diameter_overlay_suffix}'

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(
                ["-i", str(pathImg), "-a", "ellipse", "-d"]
            )

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 0)
        assert overlay_path.exists(), f"Expected diameter overlay at {overlay_path}"

    @pytest.mark.integration
    def test_main_cli_throws_error_if_nerve_mode_without_axon_mask(self):
        path_img = self.nerve_test_file
        axon_mask = path_img.parent / (path_img.stem + str(axon_suffix))

        # rename axon mask to simulate missing file
        tmp_axon = axon_mask.with_suffix('.old')
        axon_mask.rename(tmp_axon)

        with pytest.raises(SystemExit) as pytest_wrapped_e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(path_img), "-n", "-s", "0.00236"])

        # rename masks back to their original names
        tmp_axon.rename(axon_mask)

        assert (pytest_wrapped_e.type == SystemExit) and (pytest_wrapped_e.value.code == 3)

    def _copy_demo(self, folder):
        folder.mkdir()
        for f in ['image.png', 'image_seg-axon.png', 'image_seg-myelin.png', 'image_seg-axonmyelin.png',
                  'pixel_size_in_micrometer.txt']:
            shutil.copy(self.dataPath / f, folder / f)
        return folder / 'image.png'

    @pytest.mark.unit
    def test_main_cli_saves_myelin_split_masks_by_default(self, tmp_path):
        img = self._copy_demo(tmp_path / 'demo')
        inference = {f: ads.imread(img.parent / f) for f in
                     ['image_seg-axon.png', 'image_seg-myelin.png', 'image_seg-axonmyelin.png']}

        with pytest.raises(SystemExit) as e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(img)])
        assert e.value.code == 0

        # inference masks untouched
        for f, before in inference.items():
            assert np.array_equal(ads.imread(img.parent / f), before)
        read = lambda suffix: ads.imread(img.parent / f'image{suffix}')
        split = read(axonmyelin_split_suffix)
        removed, boundary, nonboundary = (read(sfx) > 0 for sfx in
            (unassigned_myelin_suffix, unassigned_myelin_boundary_suffix, unassigned_myelin_nonboundary_suffix))
        raw = inference['image_seg-axonmyelin.png']
        # split axonmyelin + removed myelin = inference axonmyelin
        assert np.array_equal(split == 255, raw == 255)
        assert np.array_equal((split == 127) | removed, raw == 127)
        assert not ((split == 127) & removed).any()
        assert np.array_equal(removed, boundary | nonboundary) and not (boundary & nonboundary).any()
        assert boundary.any() and nonboundary.any()
        # the per-fiber columns report the non-boundary pixels
        df = load_axon_morphometrics(img.parent / f'image_{morph_suffix}')
        assert df['unassigned_myelin_area'].sum() == pytest.approx(nonboundary.sum() * 0.07 ** 2, rel=1e-6)

    @pytest.mark.unit
    @pytest.mark.parametrize('flags', [['--no-split-masks'], ['--myelin-split', 'watershed']])
    def test_main_cli_does_not_save_split_masks_when_disabled(self, tmp_path, flags):
        img = self._copy_demo(tmp_path / 'demo')
        with pytest.raises(SystemExit) as e:
            AxonDeepSeg.morphometrics.launch_morphometrics_computation.main(["-i", str(img)] + flags)
        assert e.value.code == 0
        for suffix in (axonmyelin_split_suffix, unassigned_myelin_suffix,
                       unassigned_myelin_boundary_suffix, unassigned_myelin_nonboundary_suffix):
            assert not (img.parent / f'image{suffix}').exists()
