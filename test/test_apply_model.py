# coding: utf-8

from pathlib import Path
import pytest

from AxonDeepSeg.apply_model import (
    axon_segmentation,
    get_checkpoint_name, 
    extract_from_nnunet_prediction,
    find_folds,
    remove_unassigned_myelin,
    cut_fiber_boundaries,
)

from AxonDeepSeg import ads_utils
from AxonDeepSeg.params import nnunet_suffix

import numpy as np

class TestCore(object):
    def setup_method(self):
        # Get the directory where this current file is saved
        self.testPath = Path(__file__).resolve().parent
        self.projectPath = self.testPath.parent

        self.checkpointFolder = (
            self.projectPath /
            'test' /
            '__test_files__' /
            '__test_checkpoint_files__'
            )

        self.nnunetFolder = (
            self.projectPath /
            'test' /
            '__test_files__' /
            '__test_nnunet_files__'
            )
        
        self.nnunetFile = (
            self.nnunetFolder /
            'image_seg-nnunet.png'
        )

        self.nnunetModelLight = (
            self.projectPath /
            'AxonDeepSeg' /
            'models' /
            'model_seg_generalist_light'
        )

        self.nnunetModelEmptyEnsemble = (
            self.projectPath /
            'test' /
            '__test_files__' /
            '__test_model__' /
            'models' / 
            'model_empty_ensemble'
            )


        self.temp_files = []

    def teardown_method(self):
        for files in self.temp_files:
            files.unlink()

    # --------------get_checkpoint_name tests-------------- #
    @pytest.mark.unit
    def test_get_checkpoint_name_case1(self):
        assert get_checkpoint_name(self.checkpointFolder / "case1") == 'checkpoint_best.pth'
       
    @pytest.mark.unit
    def test_get_checkpoint_name_case2(self):
        assert get_checkpoint_name(self.checkpointFolder / "case2") == 'checkpoint_final.pth'

    @pytest.mark.unit
    def test_get_checkpoint_name_case3(self):
        assert get_checkpoint_name(self.checkpointFolder / "case3") == 'checkpoint_2.pth'

    # --------------extract_from_nnunet_prediction tests-------------- #
    @pytest.mark.unit
    def test_extract_from_nnunet_prediction_does_not_throws_value_error_for_class(self):
        pred_path = self.nnunetFile
        pred = ads_utils.imread(pred_path)
        class_name = 'TestClass'
        class_value = 123 # Not a class (pixel value) in the nnunet file (image)
        try:
            extract_from_nnunet_prediction(pred, pred_path, class_name, class_value)
        except ValueError:
            pytest.fail('Case must not throw error, only warning')
        else:
            pass

    @pytest.mark.unit
    def test_extract_from_nnunet_prediction_throws_name_error_for_nnunet_file(self):
        pred_path = 'filename.png' # doesn't have the suffix, check next:
        assert str(nnunet_suffix) not in str(pred_path)

        pred = np.ones(1)
        class_name = 'TestClass'
        class_value = 1 
        try:
            extract_from_nnunet_prediction(pred, pred_path, class_name, class_value)
        except NameError:
            pass
        else:
            pytest.fail('Excepted filename not to have ' + nnunet_suffix + ' in filename')

    @pytest.mark.unit
    def test_extract_from_nnunet_prediction_returns_expected_filename(self):
        pred_path = self.nnunetFile
        pred = ads_utils.imread(pred_path)
        class_name = 'axon'
        class_value = 2
        
        output_filename = extract_from_nnunet_prediction(pred, pred_path, class_name, class_value)
        self.temp_files.append(Path(output_filename))

        expected_filename = 'image_seg-axon.png'
        assert Path(output_filename).name == expected_filename

    # --------------extract_from_nnunet_prediction tests-------------- #
    @pytest.mark.unit
    def test_find_folds_light(self):
        path_model = self.nnunetModelLight
        model_type = 'light'

        folds_avail = find_folds(path_model, model_type)

        expected_folds_avail = ['all']

        assert folds_avail == expected_folds_avail

    @pytest.mark.unit
    def test_find_folds_else_light(self):
        path_model = self.nnunetModelLight
        model_type = 'fake_light' # Just use the light model folder 
                                  # already downloaded to probe the else case, 
                                  # should still give ['all']

        folds_avail = find_folds(path_model, model_type)

        expected_folds_avail = ['all']

        assert folds_avail == expected_folds_avail


    @pytest.mark.unit
    def test_find_folds_else_ensemble(self):
        path_model = self.nnunetModelEmptyEnsemble
        model_type = 'ensemble'

        folds_avail = find_folds(path_model, model_type)
        folds_avail.sort()

        expected_folds_avail = ['0', '1', '2', '3', '4']

        assert folds_avail == expected_folds_avail

    @pytest.mark.unit
    @pytest.mark.parametrize('split_myelin', [True, False])
    @pytest.mark.parametrize('separate_fibers', [False, True])
    def test_axon_segmentation_creates_axonmyelin_for_three_classes(
        self, tmp_path, monkeypatch, split_myelin, separate_fibers
    ):
        input_path = tmp_path / 'image.png'
        input_path.touch()

        class FakePredictor:
            device = 'cpu'
            dataset_json = {
                'file_ending': '.png',
                'labels': {
                    'background': 0,
                    'axon': 1,
                    'other': 2,
                    'myelin': 3,
                },
            }

            def initialize_from_trained_model_folder(
                self,
                model_training_output_dir,
                use_folds,
                checkpoint_name,
            ):
                pass

            def predict_from_files_sequential(
                self,
                list_of_lists_or_source_folder,
                output_folder_or_list_of_truncated_output_files,
                **kwargs,
            ):
                output_path = (
                    Path(output_folder_or_list_of_truncated_output_files[0])
                    .with_suffix('.png')
                )
                ads_utils.imwrite(output_path, np.array([[0, 1, 2, 3]], dtype=np.uint8))

        monkeypatch.setattr(
            'AxonDeepSeg.apply_model.AdsPredictor',
            lambda **kwargs: FakePredictor(),
        )
        monkeypatch.setattr(
            'AxonDeepSeg.apply_model.get_checkpoint_name',
            lambda path: 'checkpoint_best.pth',
        )

        axon_segmentation(
            [input_path],
            tmp_path,
            model_type='light',
            backend='torch',
            split_myelin=split_myelin,
            separate_fibers=separate_fibers,
        )

        assert (tmp_path / 'image_seg-axonmyelin.png').is_file()
        assert (tmp_path / 'image_seg-myelin-unassigned.png').is_file() == split_myelin

    @staticmethod
    def _write_three_fibers_with_junction(folder, with_axons=True):
        from skimage.draw import polygon
        shape = (220, 220)
        centers, r_axon, t_myelin = [(70, 70), (70, 150), (139, 110)], 24, 9
        yy, xx = np.ogrid[:shape[0], :shape[1]]
        disk = lambda c, r: (yy - c[0]) ** 2 + (xx - c[1]) ** 2 <= r ** 2
        axon = np.zeros(shape, bool)
        fiber = np.zeros(shape, bool)
        for c in centers:
            axon |= disk(c, r_axon)
            fiber |= disk(c, r_axon + t_myelin)
        rr, cc = polygon([c[0] for c in centers], [c[1] for c in centers], shape)
        fiber[rr, cc] = True  # myelin filling the gap between the three fibers
        orphan = disk((200, 25), 8)  # myelin blob with no axon
        fiber |= orphan
        myelin = fiber & ~axon
        if not with_axons:
            axon[:] = False
        path_axon, path_myelin = folder / 'img_seg-axon.png', folder / 'img_seg-myelin.png'
        ads_utils.imwrite(path_axon, axon.astype(np.uint8) * 255)
        ads_utils.imwrite(path_myelin, myelin.astype(np.uint8) * 255)
        junction = (int(np.mean([c[0] for c in centers])), int(np.mean([c[1] for c in centers])))
        return path_axon, path_myelin, myelin, orphan, junction

    @pytest.mark.unit
    def test_remove_unassigned_myelin_moves_junction_filler(self, tmp_path):
        path_axon, path_myelin, myelin, orphan, junction = self._write_three_fibers_with_junction(tmp_path)
        n = remove_unassigned_myelin(path_axon, path_myelin)

        cleaned = ads_utils.imread(path_myelin) > 0
        unassigned = ads_utils.imread(tmp_path / 'img_seg-myelin-unassigned.png') > 0
        assert n == unassigned.sum() > 0
        # the two masks partition the original myelin
        assert np.array_equal(cleaned | unassigned, myelin)
        assert not (cleaned & unassigned).any()
        assert unassigned[junction]
        # myelin with no axon in its component is left alone
        assert cleaned[orphan].all()

    @pytest.mark.unit
    def test_remove_unassigned_myelin_without_axons_keeps_myelin(self, tmp_path):
        path_axon, path_myelin, myelin, _, _ = self._write_three_fibers_with_junction(tmp_path, with_axons=False)
        assert remove_unassigned_myelin(path_axon, path_myelin) == 0
        assert np.array_equal(ads_utils.imread(path_myelin) > 0, myelin)
        assert not (ads_utils.imread(tmp_path / 'img_seg-myelin-unassigned.png') > 0).any()

    @pytest.mark.unit
    def test_cut_fiber_boundaries_separates_fibers_in_axonmyelin_only(self, tmp_path):
        from skimage import measure
        from AxonDeepSeg.visualization.merge_masks import merge_masks
        path_axon, path_myelin, myelin, orphan, _ = self._write_three_fibers_with_junction(tmp_path)
        _, labels = remove_unassigned_myelin(path_axon, path_myelin, return_labels=True)
        merge_masks(path_axon, path_myelin)
        path_axonmyelin = tmp_path / 'img_seg-axonmyelin.png'
        before = ads_utils.imread(path_axonmyelin)
        myelin_mask_before = ads_utils.imread(path_myelin)
        assert measure.label(before > 0, connectivity=2).max() == 2  # 3 fused fibers + orphan blob

        n_cut = cut_fiber_boundaries(path_axonmyelin, labels)

        after = ads_utils.imread(path_axonmyelin)
        assert n_cut > 0
        assert measure.label(after > 0, connectivity=2).max() == 4  # 3 separate fibers + orphan blob
        assert np.array_equal(after == 255, before == 255)  # axons untouched
        assert np.array_equal(ads_utils.imread(path_myelin), myelin_mask_before)  # myelin mask untouched

    @pytest.mark.unit
    def test_remove_unassigned_myelin_rejects_wrong_filename(self, tmp_path):
        with pytest.raises(NameError):
            remove_unassigned_myelin(tmp_path / 'a_seg-axon.png', tmp_path / 'a_mask.png')
