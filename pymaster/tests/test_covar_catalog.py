import numpy as np
import healpy as hp
import pymaster as nmt
from astropy.io import fits
from astropy.wcs import WCS
import os


def get_cl_in(lmax=300):
    ls = np.arange(lmax+1)
    cls = 1/(10+ls)
    return ls, cls


def get_cat(ncat=100000, seed=1234, get_field=False, lmax=300):
    np.random.seed(seed)
    phis = 2*np.pi*np.random.rand(ncat)
    thetas = np.arccos(-1 + 2*np.random.rand(ncat))
    pos = np.array([thetas, phis], dtype=np.float64)
    w = np.ones(ncat)
    alm = hp.synalm(get_cl_in(lmax=lmax)[1])
    f = nmt.utils._alm2catalog_ducc0(alm, pos, spin=0, lmax=lmax)

    if not get_field:
        return pos, w, f
    else:
        fld = nmt.NmtFieldCatalog(pos, w, f,
                                  lmax=lmax, retain_catalog=True)
        return fld


def test_io():
    # Create a covariance workspace
    f = get_cat(seed=1234, get_field=True)
    b = nmt.NmtBin.from_lmax_linear(lmax=f.ainfo_mask.lmax, nlb=10)
    w = nmt.NmtWorkspace.from_fields(f, f, b)
    cw = nmt.NmtCovarianceWorkspace.from_fields(f, f, f, f)
    cl_guess = np.atleast_2d(get_cl_in()[1])
    cl_inka = nmt.get_iNKA_cell(f, f, cl_guess=cl_guess)
    cov = cw.gaussian_covariance(cl_inka, cl_inka, cl_inka, cl_inka,
                                 wa=w, wb=w)

    # Write to file
    cw.write_to("test_cov.fits")

    # Read from file and check that the covariance is the same
    cw2 = nmt.NmtCovarianceWorkspace.from_file("test_cov.fits")
    cov2 = cw2.gaussian_covariance(cl_inka, cl_inka,
                                   cl_inka, cl_inka, wa=w, wb=w)
    assert np.allclose(cov, cov2)
    # Read again to check that the workspaces are deleted before
    # being read again
    cw2._read_from("test_cov.fits")
    cov3 = cw2.gaussian_covariance(cl_inka, cl_inka,
                                   cl_inka, cl_inka, wa=w, wb=w)
    assert np.allclose(cov, cov3)

    os.system("rm -f test_cov.fits")


def test_iNKA_Cls():
    cl_guess = np.atleast_2d(get_cl_in()[1])
    fc = get_cat(seed=1234, get_field=True)
    lmax = fc.ainfo_mask.lmax
    mp = hp.synfast(cl_guess[0], nside=128)
    fm = nmt.NmtField(np.ones_like(mp), [mp],
                      lmax=lmax, lmax_mask=lmax)
    cl_inka_cc = nmt.get_iNKA_cell(fc, fc, cl_guess=cl_guess)
    cl_inka_cm = nmt.get_iNKA_cell(fc, fm, cl_guess=cl_guess)
    cl_inka_mm = nmt.get_iNKA_cell(fm, fm, cl_guess=cl_guess)

    # Test map-map
    assert np.allclose(cl_inka_mm, cl_guess)

    # Test map-cat and cat-cat
    b = nmt.NmtBin.from_lmax_linear(lmax=lmax, nlb=10)
    wcc = nmt.NmtWorkspace.from_fields(fc, fc, b)
    pcl_cc = wcc.couple_cell(cl_guess)
    wlm_c = fc.get_mask_alms()
    theta_cloud = fc.get_theta_cloud()
    ls = np.arange(lmax+1)
    phi = np.exp(-0.5*ls*(ls+1)*theta_cloud**2)
    cl_ww_cc = (hp.alm2cl(wlm_c, wlm_c)-fc._Nw)*phi**2
    fsky_cc = np.sum((2*ls+1)*cl_ww_cc/(4*np.pi))
    cl_inka_cc_approx = pcl_cc/fsky_cc

    wcm = nmt.NmtWorkspace.from_fields(fc, fm, b)
    pcl_cm = wcm.couple_cell(cl_guess)
    wlm_m = hp.map2alm(np.ones_like(mp), lmax=lmax, mmax=lmax)
    cl_ww_cm = hp.alm2cl(wlm_c, wlm_m)*phi
    fsky_cm = np.sum((2*ls+1)*cl_ww_cm/(4*np.pi))
    cl_inka_cm_approx = pcl_cm/fsky_cm
    assert np.allclose(cl_inka_cc, cl_inka_cc_approx)
    assert np.allclose(cl_inka_cm, cl_inka_cm_approx)


def test_allsame():
    f = get_cat(seed=1234, get_field=True)
    b = nmt.NmtBin.from_lmax_linear(lmax=f.ainfo_mask.lmax, nlb=10)
    w = nmt.NmtWorkspace.from_fields(f, f, b)
    cw = nmt.NmtCovarianceWorkspace.from_fields(f, f, f, f)
    cl_guess = np.atleast_2d(get_cl_in()[1])
    cl_inka = nmt.get_iNKA_cell(f, f, cl_guess=cl_guess)
    cw.gaussian_covariance(cl_inka, cl_inka, cl_inka, cl_inka,
                           wa=w, wb=w, coupled=True)
    cw.gaussian_covariance(cl_inka, cl_inka, cl_inka, cl_inka,
                           wa=w, wb=w)


def test_alldiff():
    f1 = get_cat(seed=1001, get_field=True)
    f2 = get_cat(seed=1002, get_field=True)
    f3 = get_cat(seed=1003, get_field=True)
    f4 = get_cat(seed=1004, get_field=True)
    b = nmt.NmtBin.from_lmax_linear(lmax=f1.ainfo_mask.lmax, nlb=10)
    wa = nmt.NmtWorkspace.from_fields(f1, f2, b)
    wb = nmt.NmtWorkspace.from_fields(f3, f4, b)
    cw = nmt.NmtCovarianceWorkspace.from_fields(f1, f2, f3, f4)
    cl_guess = np.atleast_2d(get_cl_in()[1])
    cl13_inka = nmt.get_iNKA_cell(f1, f3, cl_guess=cl_guess)
    cl14_inka = nmt.get_iNKA_cell(f1, f4, cl_guess=cl_guess)
    cl23_inka = nmt.get_iNKA_cell(f2, f3, cl_guess=cl_guess)
    cl24_inka = nmt.get_iNKA_cell(f2, f4, cl_guess=cl_guess)
    cov = cw.gaussian_covariance(cl13_inka, cl14_inka, cl23_inka, cl24_inka,
                                 wa=wa, wb=wb, coupled=True)

    # Hand-made covariance and compare
    lmax = f1.ainfo_mask.lmax
    ls = np.arange(lmax+1)
    wlms = [hp.almxfl(f.get_mask_alms(),
                      np.exp(-0.5*ls*(ls+1)*f.get_theta_cloud()**2))
            for f in [f1, f2, f3, f4]]
    wmaps = [hp.alm2map(wlm, nside=128) for wlm in wlms]
    cl_w13_w24 = hp.alm2cl(hp.map2alm(wmaps[0]*wmaps[2], lmax=lmax, mmax=lmax),
                           hp.map2alm(wmaps[1]*wmaps[3], lmax=lmax, mmax=lmax))
    cl_w14_w23 = hp.alm2cl(hp.map2alm(wmaps[0]*wmaps[3], lmax=lmax, mmax=lmax),
                           hp.map2alm(wmaps[1]*wmaps[2], lmax=lmax, mmax=lmax))
    xi_13_24 = nmt.get_general_coupling_matrix(cl_w13_w24,
                                               0, 0, 0, 0)/(2*ls+1)[None, :]
    xi_14_23 = nmt.get_general_coupling_matrix(cl_w14_w23,
                                               0, 0, 0, 0)/(2*ls+1)[None, :]
    cl_13_24 = 0.5*(cl13_inka[:, :, None]*cl24_inka[:, None, :] +
                    cl24_inka[:, :, None]*cl13_inka[:, None, :]).squeeze()
    cl_14_23 = 0.5*(cl14_inka[:, :, None]*cl23_inka[:, None, :] +
                    cl23_inka[:, :, None]*cl14_inka[:, None, :]).squeeze()
    cov_mine = (cl_13_24 * xi_13_24 + cl_14_23 * xi_14_23)
    assert np.allclose(cov, cov_mine)


def test_cat_map_mixed():
    cl_guess = np.atleast_2d(get_cl_in()[1])
    fc = get_cat(seed=1234, get_field=True)
    lmax = fc.ainfo_mask.lmax
    # Healpix map
    mp = hp.synfast(cl_guess[0], nside=128)
    fm1 = nmt.NmtField(np.ones_like(mp), [mp],
                       lmax=lmax, lmax_mask=lmax)
    # Healpix map with a different nside
    mp = hp.synfast(cl_guess[0], nside=256)
    fm2 = nmt.NmtField(np.ones_like(mp), [mp],
                       lmax=lmax, lmax_mask=lmax)
    nmt.NmtCovarianceWorkspace.from_fields(fc, fm1, fc, fm2)
    hdul = fits.open("test/benchmarks/car_wrap.fits")
    wcs = WCS(hdul[0].header)
    m = hdul[0].data
    fm3 = nmt.NmtField(m[0], [m[0]], wcs=wcs, lmax=lmax, lmax_mask=lmax)
    nmt.NmtCovarianceWorkspace.from_fields(fc, fm1, fc, fm3)


def test_direct_binning():
    # Binned covariances with noise terms are the same with or without
    # calculating coupling matrices
    f = get_cat(seed=1234, get_field=True)
    f2 = get_cat(seed=1235, get_field=True)
    b = nmt.NmtBin.from_lmax_linear(lmax=f.ainfo_mask.lmax, nlb=10)
    cl = np.atleast_2d(get_cl_in()[1])
    for fs in [(f, f, f, f), (f, f2, f, f2), (f, f2, f2, f)]:
        wa = nmt.NmtWorkspace.from_fields(fs[0], fs[1], b)
        wb = nmt.NmtWorkspace.from_fields(fs[2], fs[3], b)
        cw = nmt.NmtCovarianceWorkspace.from_fields(*fs)
        assert np.any(cw.has_NN)
        covar = cw.gaussian_covariance(cl, cl, cl, cl, wa=wa, wb=wb)
        assert not cw._xis
        cw._bin_terms_direct = lambda *args: None
        covar2 = cw.gaussian_covariance(cl, cl, cl, cl, wa=wa, wb=wb)
        assert cw._xis
        assert np.amax(np.abs(covar-covar2)) < 1E-11*np.amax(covar2)


def test_catalog_covar_io(tmp_path):
    # Only one of the Wick contractions has noise terms
    f = get_cat(seed=1234, get_field=True)
    f2 = get_cat(seed=1235, get_field=True)
    cw = nmt.NmtCovarianceWorkspace.from_fields(f, f2, f, f2)
    fname = str(tmp_path / 'cw.fits')
    cw.write_to(fname)
    cw2 = nmt.NmtCovarianceWorkspace.from_file(fname)
    for name in ['has_SN', 'has_NS', 'has_NN']:
        assert np.array_equal(getattr(cw, name), getattr(cw2, name))


def test_field_order():
    # Covariances shouldn't depend on the order of the fields, including
    # noise terms, whether or not mask products are reused.
    fc = get_cat(seed=1234, get_field=True)
    lmax = fc.ainfo_mask.lmax
    nside = 64
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    fm = nmt.NmtField(np.clip(1.5+0.2*np.sin(ph)-th, 0, 1), None, spin=0,
                      lmax=lmax, lmax_mask=lmax)
    b = nmt.NmtBin.from_lmax_linear(lmax=lmax, nlb=10)
    cl = np.atleast_2d(get_cl_in()[1])
    for lmx in [None, lmax//2]:
        mp = nmt.NmtMaskProducts(lmax=lmx)
        covs = []
        for fs in [(fc, fm, fc, fm), (fc, fm, fm, fc),
                   (fm, fc, fc, fm), (fm, fc, fm, fc)]:
            wa = nmt.NmtWorkspace.from_fields(fs[0], fs[1], b)
            wb = nmt.NmtWorkspace.from_fields(fs[2], fs[3], b)
            for m in [mp, nmt.NmtMaskProducts(lmax=lmx)]:
                cw = nmt.NmtCovarianceWorkspace.from_fields(
                    *fs, mask_products=m)
                covs.append(cw.gaussian_covariance(cl, cl, cl, cl, wa, wb))
        for cov in covs[1:]:
            assert np.amax(np.abs(cov-covs[0])) < 1E-10*np.amax(covs[0])
        assert len(mp._alms) == 3


def test_reuse_catalog_noise(monkeypatch):
    f = get_cat(ncat=10000, lmax=31, get_field=True)
    mp = nmt.NmtMaskProducts(lmax=17)
    cw = nmt.NmtCovarianceWorkspace.from_fields(f, f, mask_products=mp)
    var = f.get_catalog_variance_alm()
    var = hp.resize_alm(var, 31, 31, 17, 17)
    corr = np.sum(f.field[0]**4)/(4*np.pi)
    assert np.allclose(cw._mask_pcls['NN'][0], hp.alm2cl(var)-corr)
    assert np.allclose(cw._mask_pcls['NS'][0],
                       hp.alm2cl(var, mp.get_alm(f, f)))
    monkeypatch.setattr(f, 'get_catalog_variance_alm', None)
    cw2 = nmt.NmtCovarianceWorkspace.from_fields(f, f, mask_products=mp)
    for name in ['SS', 'SN', 'NS', 'NN']:
        assert cw._mask_pcls[name][0] is cw2._mask_pcls[name][1]
