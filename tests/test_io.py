"""NIfTI files whose axes are not exactly perpendicular: ITK refuses them, the loader falls back to nibabel."""

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from nninteractive_agent.core.io import load_image, save_mask

RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0])


def _rotated_affine(degrees=18.35, spacing=(1.5, 0.8, 2.0), origin=(-251.3, 82.5, 93.1)):
    t = np.radians(degrees)
    rot = np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]])
    a = np.eye(4)
    a[:3, :3] = rot * np.array(spacing)
    a[:3, 3] = origin
    return a


def _save(path, data, affine):
    nib.save(nib.Nifti1Image(data, affine), str(path))  # sform only, as nibabel writes by default
    return path


def _data(shape=(8, 9, 10)):
    return np.arange(np.prod(shape), dtype=np.int16).reshape(shape)


def test_rounding_error_in_the_affine_loads(tmp_path):
    clean = _rotated_affine()
    rounded = clean.copy()
    rounded[1, 2] += 0.0003  # 0.01 degrees off perpendicular, as in many real files
    data = _data()
    with pytest.raises(RuntimeError, match="orthonormal"):
        sitk.ReadImage(str(_save(tmp_path / "rounded.nii.gz", data, rounded)))
    ref = load_image(_save(tmp_path / "clean.nii.gz", data, clean))  # ITK reads this one
    img = load_image(tmp_path / "rounded.nii.gz")
    assert ref.nifti_header is None and img.nifti_header is not None
    assert np.array_equal(img.data, ref.data) and np.array_equal(img.data, data.transpose(2, 1, 0))
    assert img.data.dtype == ref.data.dtype
    assert np.allclose(img.spacing, ref.spacing, atol=1e-6)
    assert img.orientation == ref.orientation
    a, b = img.sitk_reference, ref.sitk_reference
    assert np.allclose(a.GetOrigin(), b.GetOrigin()) and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-6)
    d = np.array(a.GetDirection()).reshape(3, 3)
    assert np.allclose(d.T @ d, np.eye(3))  # perpendicular
    assert np.allclose(d, np.array(b.GetDirection()).reshape(3, 3), atol=2e-4)  # and the file's direction
    assert np.allclose(d, RAS_TO_LPS @ clean[:3, :3] / np.array([1.5, 0.8, 2.0]), atol=2e-4)
    assert img.notes == []  # a rounding error needs no note


def test_mask_of_such_an_image_keeps_its_header(tmp_path):
    affine = _rotated_affine()
    affine[1, 2] += 0.0003
    src = _save(tmp_path / "image.nii.gz", _data(), affine)
    img = load_image(src)
    mask = np.zeros(img.shape, np.uint8)
    mask[2, 3, 4] = 1
    mask[7, 8, 5] = 2
    out = nib.load(str(save_mask(mask, tmp_path / "mask.nii.gz", img)))
    orig = nib.load(str(src))
    assert np.array_equal(out.affine, orig.affine)
    assert out.header.get_sform(coded=True)[1] == orig.header.get_sform(coded=True)[1]
    assert out.header.get_qform(coded=True)[1] == orig.header.get_qform(coded=True)[1]
    assert out.get_data_dtype() == np.uint8
    assert np.array_equal(np.asarray(out.dataobj), mask.transpose(2, 1, 0))
    assert np.array_equal(load_image(tmp_path / "mask.nii.gz").data, mask)  # and it reads back the same way


def test_clean_files_still_load_and_save_with_itk(tmp_path):
    src = _save(tmp_path / "clean.nii.gz", _data(), _rotated_affine())
    img = load_image(src)
    assert img.nifti_header is None
    mask = np.zeros(img.shape, np.uint8)
    mask[1, 2, 3] = 1
    out = sitk.ReadImage(str(save_mask(mask, tmp_path / "mask.nii.gz", img)))
    assert np.allclose(out.GetDirection(), img.sitk_reference.GetDirection())


def test_scaled_values_and_a_singleton_time_axis(tmp_path):
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[0, 1] = 0.001
    nii = nib.Nifti1Image(_data()[..., None], affine)
    nii.header.set_slope_inter(0.5, -1024)
    nib.save(nii, str(tmp_path / "scaled.nii.gz"))
    img = load_image(tmp_path / "scaled.nii.gz")
    assert img.nifti_header is not None and img.data.dtype == np.float32
    assert np.allclose(img.data, (_data() * 0.5 - 1024).transpose(2, 1, 0))


def test_a_sheared_grid_gets_a_note(tmp_path):
    affine = np.diag([0.7, 0.7, 2.5, 1.0])
    affine[1, 2] = 2.5 * np.tan(np.radians(15))  # a CT acquired with a 15 degree gantry tilt
    img = load_image(_save(tmp_path / "tilted.nii.gz", _data(), affine))
    assert img.nifti_header is not None
    assert len(img.notes) == 1 and "15 degrees off perpendicular" in img.notes[0]
