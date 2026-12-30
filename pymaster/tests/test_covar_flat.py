import pytest
import os
import fitsio
import numpy as np
import pymaster as nmt
from .utils import read_flat_map


class CovarTester(object):
    def __init__(self):
        wcs, msk = read_flat_map("test/benchmarks/msk_flat.fits")
        (ny, nx) = msk.shape
        lx = np.radians(np.fabs(nx*wcs.wcs.cdelt[0]))
        ly = np.radians(np.fabs(ny*wcs.wcs.cdelt[1]))
        mps = np.array([read_flat_map("test/benchmarks/mps_flat.fits",
                                      i_map=i)[1] for i in range(3)])

        d_ell = 20
        lmax = 500.
        ledges = np.arange(int(lmax/d_ell)+1)*d_ell+2
        self.b = nmt.NmtBinFlat(ledges[:-1], ledges[1:])
        ledges_half = ledges[:len(ledges)//2]
        self.b_half = nmt.NmtBinFlat(ledges_half[:-1], ledges_half[1:])
        self.f0 = nmt.NmtFieldFlat(lx, ly, msk, [mps[0]])
        self.f2 = nmt.NmtFieldFlat(lx, ly, msk, [mps[1], mps[2]])
        self.f0_half = nmt.NmtFieldFlat(lx, ly, msk[:ny//2, :nx//2],
                                        [mps[0, :ny//2, :nx//2]])
        self.w = nmt.NmtWorkspaceFlat.from_file(
            "test/benchmarks/bm_f_nc_np_w00.fits")
        self.w02 = nmt.NmtWorkspaceFlat.from_file(
            "test/benchmarks/bm_f_nc_np_w02.fits")
        self.w22 = nmt.NmtWorkspaceFlat.from_file(
            "test/benchmarks/bm_f_nc_np_w22.fits")

        cls = np.loadtxt("test/benchmarks/cls_lss.txt", unpack=True)
        l, cltt, clee, clbb, clte, nltt, nlee, nlbb, nlte = cls
        self.ll = l
        self.cltt = cltt+nltt
        self.clee = clee+nlee
        self.clbb = clbb+nlbb
        self.clte = clte


CT = CovarTester()


def test_workspace_covar_flat_benchmark():
    def compare_covars(c, cb):
        # Check first and second diagonals
        for k in [0, 1]:
            d = np.diag(c, k=k)
            db = np.diag(cb, k=k)
            assert (np.fabs(d-db) <=
                    np.fmin(np.fabs(d),
                            np.fabs(db))*1E-4).all()

    cw = nmt.NmtCovarianceWorkspaceFlat.from_fields(
        CT.f0, CT.f0, CT.b)

    # [0,0 ; 0,0]
    covar = cw.gaussian_covariance(0, 0, 0, 0, CT.ll,
                                   [CT.cltt], [CT.cltt],
                                   [CT.cltt], [CT.cltt],
                                   CT.w)
    covar_bench = np.loadtxt("test/benchmarks/bm_f_nc_np_cov.txt",
                             unpack=True)
    compare_covars(covar, covar_bench)
    # [0,2 ; 0,2]
    covar = cw.gaussian_covariance(0, 2, 0, 2, CT.ll,
                                   [CT.cltt],
                                   [CT.clte, 0*CT.clte],
                                   [CT.clte, 0*CT.clte],
                                   [CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   CT.w02, wb=CT.w02)
    covar_bench = np.loadtxt("test/benchmarks/bm_f_nc_np_cov0202.txt")
    compare_covars(covar, covar_bench)
    # [0,0 ; 0,2]
    covar = cw.gaussian_covariance(0, 0, 0, 2, CT.ll,
                                   [CT.cltt],
                                   [CT.clte, 0*CT.clte],
                                   [CT.cltt],
                                   [CT.clte, 0*CT.clte],
                                   CT.w, wb=CT.w02)
    covar_bench = np.loadtxt("test/benchmarks/bm_f_nc_np_cov0002.txt")
    compare_covars(covar, covar_bench)
    # [0,0 ; 2,2]
    covar = cw.gaussian_covariance(0, 0, 2, 2, CT.ll,
                                   [CT.clte, 0*CT.clte],
                                   [CT.clte, 0*CT.clte],
                                   [CT.clte, 0*CT.clte],
                                   [CT.clte, 0*CT.clte],
                                   CT.w, wb=CT.w22)
    covar_bench = np.loadtxt("test/benchmarks/bm_f_nc_np_cov0022.txt")
    compare_covars(covar, covar_bench)
    # [2,2 ; 2,2]
    covar = cw.gaussian_covariance(2, 2, 2, 2, CT.ll,
                                   [CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   [CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   [CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   [CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   CT.w22, wb=CT.w22)
    covar_bench = np.loadtxt("test/benchmarks/bm_f_nc_np_cov2222.txt")
    compare_covars(covar, covar_bench)


def test_workspace_covar_flat_errors():
    cw = nmt.NmtCovarianceWorkspaceFlat()

    with pytest.raises(ValueError):  # Write uninitialized
        cw.write_to("wsp.fits")

    cw = nmt.NmtCovarianceWorkspaceFlat.from_fields(
        CT.f0, CT.f0, CT.b)  # All good
    assert cw.wsp.bin.n_bands == CT.w.wsp.bin.n_bands

    with pytest.raises(OSError):  # Wrong file name
        cw.write_to("tests/wsp.fits")

    cw.read_from('test/benchmarks/bm_f_nc_np_cw00.fits')  # Correct reading
    assert cw.wsp.bin.n_bands == CT.w.wsp.bin.n_bands

    # Test you can write and read
    cw.write_to("test/cwsp.fits")
    cw = nmt.NmtCovarianceWorkspaceFlat.from_file("test/cwsp.fits")
    assert cw.wsp.bin.n_bands == CT.w.wsp.bin.n_bands
    os.system("rm -f test/cwsp.fits")

    # gaussian_covariance
    with pytest.raises(ValueError):  # Wrong input power spectra
        cw = nmt.NmtCovarianceWorkspaceFlat.from_fields(
            CT.f0, CT.f0, CT.b)
        cw.gaussian_covariance(0, 0, 0, 0, CT.ll,
                               [CT.cltt], [CT.cltt],
                               [CT.cltt], [CT.cltt[:15]],
                               CT.w)
    with pytest.raises(ValueError):  # Wrong input power shapes
        cw = nmt.NmtCovarianceWorkspaceFlat.from_fields(
            CT.f0, CT.f0, CT.b)
        cw.gaussian_covariance(0, 0, 0, 0, CT.ll,
                               [CT.cltt, CT.cltt],
                               [CT.cltt], [CT.cltt],
                               [CT.cltt[:15]], CT.w)
    with pytest.raises(ValueError):  # Wrong input spins
        cw = nmt.NmtCovarianceWorkspaceFlat.from_fields(
            CT.f0, CT.f0, CT.b)
        cw.gaussian_covariance(0, 0, 0, 2, CT.ll,
                               [CT.cltt], [CT.cltt],
                               [CT.cltt], [CT.cltt],
                               CT.w)

    with pytest.raises(OSError):  # Incorrect reading
        cw.read_from('none')
    with pytest.raises(ValueError):  # Incompatible resolutions
        cw.compute_coupling_coefficients(CT.f0, CT.f0_half, CT.b)
    with pytest.raises(RuntimeError):  # Incompatible bandpowers
        cw.compute_coupling_coefficients(CT.f0, CT.f0, CT.b,
                                         CT.f0, CT.f0, CT.b_half)


def test_covar_flat_geometry():
    mask = np.ones((10, 12))
    f = nmt.NmtFieldFlat(1., 1., mask, [mask])
    g = nmt.NmtFieldFlat(2., 1., mask, [mask])
    b = nmt.NmtBinFlat([0., 20.], [20., 40.])
    other = nmt.NmtBinFlat([0., 21.], [21., 40.])
    with pytest.raises(RuntimeError):
        nmt.NmtCovarianceWorkspaceFlat.from_fields(f, g, b)
    with pytest.raises(RuntimeError):
        nmt.NmtCovarianceWorkspaceFlat.from_fields(f, f, b, bin_b=other)
    cw = nmt.NmtCovarianceWorkspaceFlat.from_fields(f, f, b)
    w = nmt.NmtWorkspaceFlat.from_fields(f, f, other)
    cl = np.ones((1, 50))
    with pytest.raises(RuntimeError):
        cw.gaussian_covariance(0, 0, 0, 0, np.arange(50), cl, cl, cl, cl, w)


def test_covar_deprecated():
    cw = nmt.NmtCovarianceWorkspaceFlat.from_fields(
        CT.f0, CT.f0, CT.b)

    covar1 = cw.gaussian_covariance(0, 0, 0, 0, CT.ll,
                                    [CT.cltt], [CT.cltt],
                                    [CT.cltt], [CT.cltt],
                                    CT.w)
    covar2 = nmt.gaussian_covariance_flat(cw, 0, 0, 0, 0, CT.ll,
                                          [CT.cltt], [CT.cltt],
                                          [CT.cltt], [CT.cltt],
                                          CT.w)
    assert np.all((covar1 == covar2).flatten())


@pytest.mark.parametrize("ny", [9, 10])
def test_covar_flat_direct_sum(tmp_path, ny):
    # Include both Nyquist axes on the even grid. Otherwise isotropic
    # averages can hide the error from reflecting only one Fourier axis.
    nx = 12
    lx, ly = np.radians(10.), np.radians(8.)
    x = (np.arange(nx)+0.5)/nx
    y = (np.arange(ny)+0.5)/ny
    # Non-separable masks test reflection of both Fourier axes.
    masks = [np.outer(y**i*(1-y), x*(1-x)**i)*(1+np.sin(5*(x+y[:, None])))
             for i in range(1, 5)]
    fs = [nmt.NmtFieldFlat(lx, ly, m, [m]) for m in masks]
    edges = np.arange(0, 351 if ny == 10 else 260, 50.)
    b = nmt.NmtBinFlat(edges[:-1], edges[1:])
    cw = nmt.NmtCovarianceWorkspaceFlat.from_fields(fs[0], fs[1], b,
                                                    fs[2], fs[3], b)
    fname = str(tmp_path/"cw.fits")
    cw.write_to(fname)
    f = fitsio.FITS(fname)

    iy, ix = [i.flatten() for i in np.mgrid[:ny, :nx]]
    ky = np.where(2*iy <= ny, iy, iy-ny)*2*np.pi/ly
    kx = np.where(2*ix <= nx, ix, ix-nx)*2*np.pi/lx
    k = np.sqrt(kx**2+ky**2)
    dphi = 2*(np.arctan2(ky, kx)[:, None]-np.arctan2(ky, kx))
    bn = ((k >= edges[:-1, None]) & (k < edges[1:, None])).astype(float)
    bn /= np.sum(bn, axis=1)[:, None]
    for wick, (i, j, m, n) in [('1122', (0, 2, 1, 3)),
                               ('1221', (0, 3, 1, 2))]:
        pcl = np.real(np.fft.fft2(masks[i]*masks[j]) *
                      np.conj(np.fft.fft2(masks[m]*masks[n])))/(nx*ny)**2
        pcl = pcl[(iy[:, None]-iy) % ny, (ix[:, None]-ix) % nx]
        for name, fac in [('00', 1), ('02', np.cos(dphi)),
                          ('22P', np.cos(dphi)**2),
                          ('22M', np.sin(dphi)**2)]:
            xi = bn @ (pcl*fac) @ bn.T
            xi2 = f[f'XI{name}_{wick}'].read()
            assert np.amax(np.abs(xi2-xi)) < 1E-10*np.amax(np.abs(xi))
    f.close()


def test_covar_flat_large_band():
    # The product of the mode counts overflows a 32-bit integer.
    mask = np.ones((256, 256))
    f = nmt.NmtFieldFlat(1, 1, mask, [mask])
    b = nmt.NmtBinFlat(np.array([0.]), np.array([2000.]))
    cw = nmt.NmtCovarianceWorkspaceFlat.from_fields(f, f, b)
    xi = nmt.nmtlib.cwsp_flat_get_xi(cw.wsp, 0, 1)
    assert np.allclose(xi, 1/mask.size, rtol=1E-11, atol=0)
