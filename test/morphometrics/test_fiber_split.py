# coding: utf-8

import numpy as np
import pytest
from skimage import measure

from AxonDeepSeg.morphometrics.fiber_split import (
    get_thickness_curvature_segmentation, fiber_boundaries, myelin_split_masks,
)
from AxonDeepSeg.morphometrics.compute_morphometrics import get_watershed_segmentation


def _disk(shape, center, radius):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2


@pytest.fixture
def touching_thick_thin():
    """A thick-myelin fiber touching a thin-myelin fiber, with their myelin fused at the contact."""
    shape = (200, 260)
    big_c, big_ra, big_t = (100, 90), 30, 14   # big axon radius 30 px, myelin 14 px
    # small axon radius 10 px, myelin 4 px; axon-to-axon gap 16 px < big myelin 14 + small myelin 4, so the
    # nearest-axon midline (8 px) cuts deep into the big fiber's sheath
    small_c, small_ra, small_t = (100, 146), 10, 4
    # place the small fiber so the two outer boundaries overlap by a few px (fused myelin)
    axon = _disk(shape, big_c, big_ra) | _disk(shape, small_c, small_ra)
    fiber = _disk(shape, big_c, big_ra + big_t) | _disk(shape, small_c, small_ra + small_t)
    myelin = fiber & ~axon
    return dict(axon=axon.astype(np.uint8), myelin=myelin.astype(np.uint8),
                big=(big_c, big_ra, big_t), small=(small_c, small_ra, small_t))


class TestFiberSplit:

    @pytest.mark.unit
    def test_labels_align_with_axon_labels(self, touching_thick_thin):
        axon, myelin = touching_thick_thin['axon'], touching_thick_thin['myelin']
        labels = get_thickness_curvature_segmentation(axon, myelin)
        axon_label = measure.label(axon, connectivity=2)
        assert labels.dtype == np.int32
        assert np.array_equal(labels[axon_label > 0], axon_label[axon_label > 0])
        assert not labels[(axon + myelin) == 0].any()

    @pytest.mark.unit
    def test_thin_fiber_does_not_eat_thick_neighbour(self, touching_thick_thin):
        axon, myelin = touching_thick_thin['axon'], touching_thick_thin['myelin']
        _, small_ra, small_t = touching_thick_thin['small']
        axon_label = measure.label(axon, connectivity=2)
        props = measure.regionprops(axon_label)
        small_id = min(props, key=lambda p: p.area).label
        centroids = ([int(p.centroid[0]) for p in props], [int(p.centroid[1]) for p in props])

        legacy = get_watershed_segmentation(axon, myelin, centroids)
        labels, info = get_thickness_curvature_segmentation(axon, myelin, return_info=True)

        big_id = 3 - small_id
        _, big_ra, big_t = touching_thick_thin['big']
        ideal_small_area = np.pi * (small_ra + small_t) ** 2
        ideal_big_area = np.pi * (big_ra + big_t) ** 2
        # nearest-axon split hands the small fiber part of the big fiber's sheath (~+14% here); the new split doesn't
        assert (legacy == small_id).sum() > 1.1 * ideal_small_area
        assert (labels == small_id).sum() == pytest.approx(ideal_small_area, rel=0.05)
        assert (labels == big_id).sum() == pytest.approx(ideal_big_area, rel=0.02)
        # thickness estimated on free edges
        assert info['t'][small_id - 1] == pytest.approx(small_t, abs=1)
        assert info['t'][big_id - 1] == pytest.approx(big_t, abs=1)

    @pytest.mark.unit
    def test_fill_unassigned_assigns_all_myelin(self, touching_thick_thin):
        axon, myelin = touching_thick_thin['axon'], touching_thick_thin['myelin']
        labels = get_thickness_curvature_segmentation(axon, myelin, fill_unassigned=True)
        assert labels[(axon + myelin) > 0].min() > 0

    @pytest.mark.unit
    def test_fiber_cut_by_image_border_keeps_its_myelin(self):
        # Fiber A is centered outside the image: only a 6 px sliver of its axon is visible at the left edge.
        # Its sheath touches fiber B. The image edge must not be treated as background when regularizing,
        # otherwise A's crescent of myelin gets disconnected from the sliver and dropped as unassigned.
        shape = (140, 160)
        a_c, a_ra, a_t = (70, -18), 24, 12
        b_c, b_ra, b_t = (70, 42), 16, 8
        axon = _disk(shape, a_c, a_ra) | _disk(shape, b_c, b_ra)
        fiber = _disk(shape, a_c, a_ra + a_t) | _disk(shape, b_c, b_ra + b_t)
        for c in [(20, 110), (120, 110), (70, 130)]:  # a few free fibers for the thickness fit
            axon |= _disk(shape, c, 10)
            fiber |= _disk(shape, c, 15)
        myelin = fiber & ~axon
        axon_label = measure.label(axon, connectivity=2)
        a_id = axon_label[70, 0]

        labels = get_thickness_curvature_segmentation(axon, myelin)

        a_only_myelin = myelin & _disk(shape, a_c, a_ra + a_t) & ~_disk(shape, b_c, b_ra + b_t)
        assert (labels[a_only_myelin] == a_id).mean() > 0.95

    @pytest.mark.unit
    def test_fiber_boundaries_leave_no_touching_fibers(self, touching_thick_thin):
        axon, myelin = touching_thick_thin['axon'], touching_thick_thin['myelin']
        fiber = (axon + myelin) > 0
        assert measure.label(fiber, connectivity=2).max() == 1  # the two fibers are fused

        labels = get_thickness_curvature_segmentation(axon, myelin)
        cut = fiber_boundaries(labels)

        assert cut.any() and not cut[~fiber].any()
        assert measure.label(fiber & ~cut, connectivity=2).max() == 2
        # only pixels on the interface are cut: a thin line, not whole regions
        assert cut.sum() < 0.05 * myelin.sum()

    @pytest.mark.unit
    def test_myelin_split_masks_add_up_and_separate_fibers(self, touching_thick_thin):
        axon, myelin = touching_thick_thin['axon'] > 0, touching_thick_thin['myelin'] > 0
        labels = get_thickness_curvature_segmentation(axon, myelin)
        m = myelin_split_masks(axon, myelin, labels)
        assert np.array_equal(m['myelin'] | m['unassigned'], myelin)
        assert not (m['myelin'] & m['unassigned']).any()
        assert np.array_equal(m['unassigned'], m['boundary'] | m['nonboundary'])
        assert not (m['boundary'] & m['nonboundary']).any()
        assert m['boundary'].any()
        assert measure.label(axon | m['myelin'], connectivity=2).max() == 2  # the two fibers no longer touch

    @pytest.mark.unit
    def test_empty_axon_mask(self):
        z = np.zeros((32, 32), np.uint8)
        labels, info = get_thickness_curvature_segmentation(z, z, return_info=True)
        assert not labels.any() and len(info['t']) == 0
