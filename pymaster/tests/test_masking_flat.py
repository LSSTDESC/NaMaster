import pytest
import numpy as np
import pymaster as nmt


class MaskingTesterFlat(object):
    def __init__(self):
        self.nx = self.ny = 200
        self.lx = self.ly = np.radians(10.)
        self.msk = np.zeros([self.ny, self.nx])
        self.msk[:self.ny//2, :] = 1.
        self.aposize = 1.
        self.inv_xthr = 1./np.radians(self.aposize)
        self.ioff = self.ny//2-int(np.radians(self.aposize)/(self.ly/self.ny))


MT = MaskingTesterFlat()


def test_mask_flat_errors():
    with pytest.raises(ValueError):  # Badly shaped input
        nmt.mask_apodization_flat(MT.msk[0], MT.lx,
                                  MT.ly, MT.aposize,
                                  apotype="C1")
    with pytest.raises(RuntimeError):  # Negative apodization
        nmt.mask_apodization_flat(MT.msk, MT.lx, MT.ly,
                                  -MT.aposize, apotype="C1")
    with pytest.raises(RuntimeError):  # Wrong apodization type
        nmt.mask_apodization_flat(MT.msk, MT.lx, MT.ly,
                                  MT.aposize, apotype="C3")


def test_mask_flat_c1():
    msk_apo = nmt.mask_apodization_flat(MT.msk, MT.lx, MT.ly,
                                        MT.aposize, apotype="C1")
    # Below transition
    assert (msk_apo[MT.ny//2:, :] < 1E-10).all()
    # Above transition
    assert (np.fabs(msk_apo[:MT.ioff, :]-1.) < 1E-10).all()
    # Within transition
    ind_transition = np.arange(MT.ioff, MT.ny//2, dtype=int)
    x = MT.inv_xthr*np.fabs((MT.ny/2.-ind_transition)*MT.ly/MT.ny)
    f = x-np.sin(x*2*np.pi)/(2*np.pi)
    assert (np.fabs(msk_apo[ind_transition, :] - f[:, None])
            < 1E-10).all()


def test_mask_flat_c2():
    msk_apo = nmt.mask_apodization_flat(MT.msk, MT.lx,
                                        MT.ly, MT.aposize,
                                        apotype="C2")
    # Below transition
    assert (msk_apo[MT.ny//2:, :] < 1E-10).all()
    # Above transition
    assert (np.fabs(msk_apo[:MT.ioff, :]-1.) < 1E-10).all()
    # Within transition
    ind_transition = np.arange(MT.ioff, MT.ny//2, dtype=int)
    x = MT.inv_xthr*np.fabs((MT.ny/2.-ind_transition)*MT.ly/MT.ny)
    f = 0.5*(1-np.cos(x*np.pi))
    assert (np.fabs(msk_apo[ind_transition, :] -
                    f[:, None]) < 1E-10).all()


@pytest.mark.parametrize('aposize', [0.15, 0.5, 2.])
@pytest.mark.parametrize("aspect", [1., 2.])
def test_mask_flat_brute_force(aposize, aspect):
    # Compare with the distance to all masked pixels
    nx, ny, pix = 40, 30, 0.1
    rng = np.random.default_rng(1234)
    msk = rng.uniform(0.5, 1, (ny, nx))*(rng.uniform(size=(ny, nx)) > 0.01)
    iy, ix = np.mgrid[:ny, :nx]
    jy, jx = np.where(msk == 0)
    r = pix*np.min(np.hypot(aspect*(iy[:, :, None]-jy), ix[:, :, None]-jx),
                   axis=-1)
    x = np.clip(r/aposize, 0, 1)
    for apotype, f in [('C1', x-np.sin(2*np.pi*x)/(2*np.pi)),
                       ('C2', 0.5*(1-np.cos(np.pi*x)))]:
        msk_apo = nmt.mask_apodization_flat(msk, np.radians(nx*pix),
                                            np.radians(ny*pix*aspect), aposize,
                                            apotype=apotype)
        assert np.amax(np.fabs(msk_apo-msk*f)) < 1E-10


@pytest.mark.parametrize('nx,ny', [(20, 20), (6, 40)])
@pytest.mark.parametrize('apotype', ['C1', 'C2', 'Smooth'])
def test_mask_flat_large_scale(nx, ny, apotype):
    # Apodization scales larger than the patch
    lx, ly = np.radians(nx*0.1), np.radians(ny*0.1)
    aposize = nx*0.1*2
    # Nothing masked
    msk = np.ones((ny, nx))
    msk_apo = nmt.mask_apodization_flat(msk, lx, ly, aposize, apotype=apotype)
    assert np.amax(np.fabs(msk_apo-1)) < 1E-10
    # One masked pixel
    if apotype != 'Smooth':
        msk[0, 0] = 0
        iy, ix = np.mgrid[:ny, :nx]
        x = np.clip(0.1*np.sqrt(ix**2+iy**2)/aposize, 0, 1)
        f = (x-np.sin(2*np.pi*x)/(2*np.pi) if apotype == 'C1'
             else 0.5*(1-np.cos(np.pi*x)))
        msk_apo = nmt.mask_apodization_flat(msk, lx, ly, aposize,
                                            apotype=apotype)
        assert np.amax(np.fabs(msk_apo-f)) < 1E-10
