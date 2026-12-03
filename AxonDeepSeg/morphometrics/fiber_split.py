# coding: utf-8
"""
Thickness-aware, curvature-regularized splitting of fused myelin between touching fibers.

Motivation
----------
The default instance segmentation (``compute_morphometrics.get_watershed_segmentation``) floods the
axonmyelin mask from axon centroids over ``-EDT(axon)``. Because every axon interior is a basin below the
(flat, zero-valued) myelin, it behaves like a nearest-axon (city-block) split of the myelin. When a fiber with
thick myelin touches one with thin myelin, the interface lands at the midline of the fused myelin, so the thin
fiber "eats" part of its neighbour's sheath (beaks, wedges, tongues at the contact).

Method
------
1. Baseline split: whole axons as markers, flat landscape -> breadth-first nearest-axon split (equivalent to the
   default watershed up to tie-breaking).
2. Per-fiber myelin thickness ``t_i`` = median distance-to-own-axon over the fiber's *free* outer edge
   (myelin touching background, not another fiber). Fibers with too little free edge get ``t`` from a linear
   thickness-vs-axon-diameter fit on the reliable fibers, clipped to the observed [5, 95] percentile range.
3. Thickness-aware split: myelin pixel p goes to ``argmin_i d_i(p) / t_i`` (multiplicatively weighted
   Voronoi), restricted to the same connected component of the fiber mask, capped at ``cap * t_i``.
4. Max-curvature regularization: each fiber region (axon + myelin) is opened with a disk of radius
   ``kappa * t_i``. An ideal fiber (axon dilated by t_i) has outer radius of curvature >= t_i everywhere and is
   therefore invariant to this opening, so only unsupported wedges/spikes/tongues are removed. Removed pixels are
   offered to neighbouring fibers (BFS) and re-opened, for a few iterations.
5. Pieces that no fiber can hold are left unassigned (label 0), *except* pieces that touch no fiber other than
   their original owner (free-edge bumps / pixel staircase), which are given back. In practice what stays
   unassigned is myelin filling 3-fiber junctions and segmentation flaps (~1-2% of myelin on test images).

Possible extensions (prototyped, not included)
-----------------------------------------------
* Axon-informed curvature bound: use a per-pixel opening radius ``R(p) = kappa * (LT_axon(q) + t_i)`` where q is
  the nearest axon pixel and LT is the axon local thickness (radius of the largest inscribed disk containing q;
  computed as max r such that q is in opening(axon, disk(r))), implemented with a few binned-radius openings.
  This is the exact outer curvature of an ideal constant-thickness sheath. On test images it was visually on par
  with the constant ``kappa * t_i`` bound (slightly better on small "beaks"), ~2x slower, and too strict for large
  axons whose real sheath thickens at the contact (it dropped real myelin). A softer blend
  ``R = kappa * (t_i + lam * LT)`` with lam ~0.3-0.5 is a natural middle ground to evaluate.
* Angularly varying thickness: estimate t_i(theta) along the free edge and interpolate across the contact
  instead of using a single t_i per fiber. Targets the remaining failure mode (real thickness variation at
  contacts).
* Optionally assign the remaining unassigned junction myelin (``fill_unassigned=True`` does a BFS fill after the
  shapes are regularized) -- whether junction filler should count as myelin is a modelling choice.
* Image-driven interfaces (e.g. geodesic distance or watershed on the raw image gradient restricted to the fused
  myelin) could complement the geometric prior where the contact line is visible.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from skimage.segmentation import watershed


def _crop(bbox, margin, shape):
    y0, x0, y1, x1 = bbox
    return (slice(max(y0 - margin, 0), min(y1 + margin, shape[0])),
            slice(max(x0 - margin, 0), min(x1 + margin, shape[1])))


def _neighbour_any(lab, cond):
    """Boolean map of pixels whose 4-neighbourhood satisfies cond(neighbour, own). lab must be zero-padded."""
    out = np.zeros(lab.shape, bool)
    for shift in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        out |= cond(np.roll(lab, shift, axis=(0, 1)), lab)
    return out


def _open_disk(mask, r):
    """Binary opening with a Euclidean disk of radius r, via distance transforms."""
    if r < 1:
        return mask
    eroded = ndi.distance_transform_edt(mask) > r
    return ndi.distance_transform_edt(~eroded) <= r


def estimate_myelin_thickness(labels, im_axon_label, axon_props, im_myelin, fiber):
    """
    Per-fiber myelin thickness estimated on the free (non-contact) outer edge.
    :return: (t, reliable): thickness in px for each fiber (index k <-> label k+1) and a mask of fibers whose
             estimate comes from their own free edge (others use a diameter-based fit).
    """
    n = len(axon_props)
    free = _neighbour_any(np.pad(fiber.astype(np.int32), 1, constant_values=1),
                          lambda nb, own: nb == 0)[1:-1, 1:-1]
    contact = _neighbour_any(np.pad(labels, 1),
                             lambda nb, own: (nb > 0) & (nb != own))[1:-1, 1:-1]
    free &= (labels > 0) & (im_myelin > 0) & ~contact

    t_free = np.full(n, np.nan)
    n_free = np.zeros(n, int)
    for k, prop in enumerate(axon_props):
        i = k + 1
        sl = _crop(prop.bbox, 80, labels.shape)
        dist = ndi.distance_transform_edt(im_axon_label[sl] != i)
        edge = free[sl] & (labels[sl] == i)
        n_free[k] = edge.sum()
        if n_free[k]:
            t_free[k] = np.median(dist[edge])

    perimeter = np.array([p.perimeter for p in axon_props])
    diameter = np.array([p.equivalent_diameter_area for p in axon_props])
    reliable = (n_free >= 10) & (n_free >= 0.15 * perimeter) & np.isfinite(t_free)
    if reliable.sum() > 5:
        slope, intercept = np.polyfit(diameter[reliable], t_free[reliable], 1)
        lo, hi = np.percentile(t_free[reliable], [5, 95])
        fallback = np.clip(intercept + slope * diameter, lo, hi)
    else:
        fallback = np.full(n, np.nanmedian(t_free) if np.isfinite(t_free).any() else 1.0)
    t = np.where(reliable, t_free, fallback)
    return np.maximum(t, 1.0), reliable


def _keep_connected_to_axon(labels, im_axon_label, axon_props, margins):
    keep = np.zeros(labels.shape, bool)
    for k, prop in enumerate(axon_props):
        i = k + 1
        sl = _crop(prop.bbox, margins[k], labels.shape)
        cc = measure.label(labels[sl] == i, connectivity=1)
        ids = np.unique(cc[im_axon_label[sl] == i])
        keep[sl] |= np.isin(cc, ids[ids > 0])
    return keep


def thickness_aware_split(im_axon_label, axon_props, fiber, t, cap=2.0):
    """Assign fiber-mask pixels to argmin_i dist_to_axon_i / t_i (same connected component, <= cap * t_i)."""
    components = measure.label(fiber, connectivity=1)
    best = np.full(fiber.shape, np.inf)
    labels = np.zeros(fiber.shape, np.int32)
    margins = [int(np.ceil(cap * tk)) + 3 for tk in t]
    for k, prop in enumerate(axon_props):
        i = k + 1
        sl = _crop(prop.bbox, margins[k], fiber.shape)
        score = ndi.distance_transform_edt(im_axon_label[sl] != i) / t[k]
        comp = components[tuple(prop.coords[0])]
        better = (components[sl] == comp) & (score < best[sl]) & (score <= cap)
        best[sl][better] = score[better]
        labels[sl][better] = i
    axon = im_axon_label > 0
    labels[axon] = im_axon_label[axon]
    labels[~fiber] = 0
    labels[~_keep_connected_to_axon(labels, im_axon_label, axon_props, margins)] = 0
    return watershed(np.zeros(fiber.shape), labels, mask=fiber)  # fill leftovers by BFS


def curvature_regularize(labels, im_axon_label, axon_props, fiber, t, kappa=0.8, iters=4):
    """Open each fiber with disk(kappa * t_i); offer removed pixels to neighbours; repeat. Leftovers -> 0."""
    labels = labels.copy()
    radii = np.maximum(kappa * np.asarray(t), 1.0)
    for it in range(iters):
        removed = np.zeros(labels.shape, bool)
        for k, prop in enumerate(axon_props):
            i = k + 1
            r = radii[k]
            sl = _crop(prop.bbox, int(np.ceil(3 * t[k] + 2 * r)) + 3, labels.shape)
            # Pad by edge replication: inside the image the crop margin keeps the fiber away from the crop
            # edge (so this pads with False), but at the image border the fiber continues out of frame and
            # must not be eroded from that side (zero padding would treat the image edge as background).
            pad = int(r) + 2
            opened = _open_disk(np.pad(labels[sl] == i, pad, mode="edge"), r)[pad:-pad, pad:-pad]
            own_axon = im_axon_label[sl] == i
            opened |= own_axon
            cc = measure.label(opened, connectivity=1)
            ids = np.unique(cc[own_axon])
            opened = np.isin(cc, ids[ids > 0])
            removed[sl] |= (labels[sl] == i) & ~opened
        if not removed.any():
            break
        labels[removed] = 0
        if it < iters - 1:
            labels = watershed(np.zeros(labels.shape), labels, mask=fiber & ((labels > 0) | removed))
    return labels


def restore_single_owner(labels_before, labels_after, im_myelin):
    """Give back unassigned pieces that touch no fiber other than their original owner."""
    labels = labels_after.copy()
    cc = measure.label((labels == 0) & (im_myelin > 0) & (labels_before > 0), connectivity=1)
    for region in measure.regionprops(cc):
        sl = _crop(region.bbox, 1, labels.shape)
        piece = cc[sl] == region.label
        ring = ndi.binary_dilation(piece) & ~piece
        neighbours = np.unique(labels[sl][ring])
        neighbours = neighbours[neighbours > 0]
        owner = np.unique(labels_before[sl][piece])
        if len(owner) == 1 and set(neighbours.tolist()) <= {owner[0]}:
            labels[sl][piece] = owner[0]
    return labels


def fiber_boundaries(labels):
    """
    Pixels of a fiber that 8-touch a different fiber: both sides of every interface between touching fibers
    (a ~2 px wide line). Removing them from the fiber mask leaves no two fibers touching, even 8-connected
    (diagonal contacts, e.g. across an unassigned pixel, are cut too).
    :param labels: int label map (0 = no fiber), e.g. from get_thickness_curvature_segmentation
    :return: bool mask of the boundary pixels
    """
    h, w = labels.shape
    p = np.pad(labels, 1)
    own = p[1:-1, 1:-1]
    out = np.zeros(labels.shape, bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if (dy, dx) != (1, 1):
                nb = p[dy:dy + h, dx:dx + w]
                out |= (own > 0) & (nb > 0) & (nb != own)
    return out


def myelin_split_masks(im_axon, im_myelin, labels):
    """
    Masks of the myelin a split removes, for saving next to the inference masks.
    :param im_axon: Array: axon binary mask
    :param im_myelin: Array: myelin binary mask (as predicted)
    :param labels: fiber label map of im_axon/im_myelin from get_thickness_curvature_segmentation
    :return: dict of bool masks:
             'nonboundary': myelin no fiber can own (label 0), in components that contain an axon
             'boundary': myelin on the boundaries between touching fibers (see fiber_boundaries)
             'unassigned': nonboundary | boundary (all removed myelin)
             'myelin': the myelin that is kept; myelin | unassigned is the input myelin, and no two
                       fibers touch in axon | myelin
    """
    axon = np.asarray(im_axon) > 0
    myelin = (np.asarray(im_myelin) > 0) & ~axon
    components = measure.label(axon | myelin, connectivity=1)
    with_axon = np.zeros(components.max() + 1, bool)
    with_axon[np.unique(components[axon])] = True
    with_axon[0] = False
    nonboundary = myelin & (labels == 0) & with_axon[components]
    boundary = myelin & fiber_boundaries(labels) & ~nonboundary
    unassigned = nonboundary | boundary
    return {"myelin": myelin & ~unassigned, "unassigned": unassigned,
            "boundary": boundary, "nonboundary": nonboundary}


def get_thickness_curvature_segmentation(im_axon, im_myelin, kappa=0.8, cap=2.0, iters=4,
                                         fill_unassigned=False, return_info=False):
    """
    Instance segmentation of the axonmyelin mask with thickness-aware, curvature-regularized interfaces
    between touching fibers. See module docstring for the method.

    :param im_axon: Array: axon binary mask
    :param im_myelin: Array: myelin binary mask
    :param kappa: opening radius as a fraction of each fiber's myelin thickness (max outer curvature
                  1 / (kappa * t_i)). Lower = gentler regularization.
    :param cap: a fiber can't claim myelin farther than cap * t_i from its axon in the thickness-aware split.
    :param iters: number of open / reassign iterations.
    :param fill_unassigned: if True, BFS-fill myelin left unassigned (junction filler) instead of leaving it 0.
    :param return_info: if True, also return a dict with per-fiber thickness ``t`` (px) and ``reliable`` mask.
    :return: int32 label map; label k+1 is the fiber of the k-th object of measure.label(im_axon, connectivity=2).
    """
    im_axon = np.asarray(im_axon) > 0
    im_myelin = (np.asarray(im_myelin) > 0) & ~im_axon
    fiber = im_axon | im_myelin
    im_axon_label = measure.label(im_axon, connectivity=2)
    axon_props = measure.regionprops(im_axon_label)

    if not axon_props:
        labels = np.zeros(im_axon.shape, np.int32)
        return (labels, {"t": np.array([]), "reliable": np.array([], bool)}) if return_info else labels

    baseline = watershed(np.zeros(im_axon.shape), im_axon_label, mask=fiber)
    t, reliable = estimate_myelin_thickness(baseline, im_axon_label, axon_props, im_myelin, fiber)
    split = thickness_aware_split(im_axon_label, axon_props, fiber, t, cap=cap)
    regularized = curvature_regularize(split, im_axon_label, axon_props, fiber, t, kappa=kappa, iters=iters)
    labels = restore_single_owner(split, regularized, im_myelin)
    if fill_unassigned:
        labels = watershed(np.zeros(im_axon.shape), labels, mask=fiber)
    labels = labels.astype(np.int32)
    return (labels, {"t": t, "reliable": reliable}) if return_info else labels
