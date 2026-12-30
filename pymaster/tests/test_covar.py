import pytest
import numpy as np
import healpy as hp
import pymaster as nmt
import pickle
import warnings
import sys


class CovarTester(object):
    def __init__(self):
        # This is to avoid showing an ugly warning
        # that has nothing to do with pymaster
        if (sys.version_info > (3, 1)):
            warnings.simplefilter("ignore", ResourceWarning)

        self.nside = 64
        self.lmax = 3*self.nside-1
        self.nlb = 16
        self.npix = hp.nside2npix(self.nside)
        msk = hp.read_map("test/benchmarks/msk.fits",
                          dtype=float)
        mps = np.array(hp.read_map("test/benchmarks/mps.fits",
                                   field=[0, 1, 2],
                                   dtype=float))
        self.b = nmt.NmtBin.from_nside_linear(self.nside, self.nlb)
        self.f0 = nmt.NmtField(msk, [mps[0]])
        self.f1 = nmt.NmtField(msk, [mps[1], mps[2]], spin=1)
        self.f2 = nmt.NmtField(msk, [mps[1], mps[2]])
        self.f0_half = nmt.NmtField(msk[:self.npix//4],
                                    [mps[0, :self.npix//4]])  # Half nside
        self.w = nmt.NmtWorkspace.from_file(
            "test/benchmarks/bm_nc_np_w00.fits")
        self.w02 = nmt.NmtWorkspace.from_file(
            "test/benchmarks/bm_nc_np_w02.fits")
        self.w22 = nmt.NmtWorkspace.from_file(
            "test/benchmarks/bm_nc_np_w22.fits")

        cls = np.loadtxt("test/benchmarks/cls_lss.txt", unpack=True)
        l, cltt, clee, clbb, clte, nltt, nlee, nlbb, nlte = cls
        self.ll = l[:3*self.nside]
        self.cltt = cltt[:3*self.nside]+nltt[:3*self.nside]
        self.clee = clee[:3*self.nside]+nlee[:3*self.nside]
        self.clbb = clbb[:3*self.nside]+nlbb[:3*self.nside]
        self.clte = clte[:3*self.nside]


CT = CovarTester()


def test_workspace_covar_benchmark():
    def compare_covars(c, cb):
        # Check first and second diagonals
        for k in [0, 1]:
            d = np.diag(c, k=k)
            db = np.diag(cb, k=k)
            assert (np.fabs(d-db) <=
                    np.fmin(np.fabs(d),
                            np.fabs(db))*1E-4).all()

    # Check against a benchmark
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0)

    # [0,0 ; 0,0]
    covar = cw.gaussian_covariance([CT.cltt], [CT.cltt],
                                   [CT.cltt], [CT.cltt],
                                   CT.w)
    covar_bench = np.loadtxt("test/benchmarks/bm_nc_np_cov.txt",
                             unpack=True)
    compare_covars(covar, covar_bench)

    # Check coupled
    covar_rc = cw.gaussian_covariance([CT.cltt], [CT.cltt],
                                      [CT.cltt], [CT.cltt],
                                      CT.w, coupled=True)  # [nl, nl]
    covar_c = np.array([CT.w.decouple_cell([row])[0]
                        for row in covar_rc])  # [nl, nbpw]
    covar = np.array([CT.w.decouple_cell([col])[0]
                      for col in covar_c.T]).T  # [nbpw, nbpw]
    compare_covars(covar, covar_bench)

    # [0,2 ; 0,2]
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f2)
    covar = cw.gaussian_covariance([CT.cltt],
                                   [CT.clte, 0*CT.clte],
                                   [CT.clte, 0*CT.clte],
                                   [CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   CT.w02, wb=CT.w02)
    covar_bench = np.loadtxt("test/benchmarks/bm_nc_np_cov0202.txt")
    compare_covars(covar, covar_bench)

    # [0,0 ; 0,2]
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0,
                                                CT.f0, CT.f2)
    covar = cw.gaussian_covariance([CT.cltt],
                                   [CT.clte, 0*CT.clte],
                                   [CT.cltt],
                                   [CT.clte, 0*CT.clte],
                                   CT.w, wb=CT.w02)
    covar_bench = np.loadtxt("test/benchmarks/bm_nc_np_cov0002.txt")
    compare_covars(covar, covar_bench)

    # [0,0 ; 2,2]
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0,
                                                CT.f2, CT.f2)
    covar = cw.gaussian_covariance([CT.clte, 0*CT.clte],
                                   [CT.clte, 0*CT.clte],
                                   [CT.clte, 0*CT.clte],
                                   [CT.clte, 0*CT.clte],
                                   CT.w, wb=CT.w22)
    covar_bench = np.loadtxt("test/benchmarks/bm_nc_np_cov0022.txt")
    compare_covars(covar, covar_bench)

    # [2,2 ; 2,2]
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f2, CT.f2)
    covar = cw.gaussian_covariance([CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   [CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   [CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   [CT.clee, 0*CT.clee,
                                    0*CT.clee, CT.clbb],
                                   CT.w22, wb=CT.w22)
    covar_bench = np.loadtxt("test/benchmarks/bm_nc_np_cov2222.txt")
    compare_covars(covar, covar_bench)


def test_workspace_covar_io():
    import os
    fname = 'tmp.fits'

    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0)
    cw.write_to(fname)
    cw = nmt.NmtCovarianceWorkspace.from_file(fname)
    assert cw.spin_a1 == 0
    assert cw.spin_a2 == 0
    assert cw.spin_b1 == 0
    assert cw.spin_b2 == 0
    os.system('rm ' + fname)

    cw = nmt.NmtCovarianceWorkspace.from_file(
        'test/benchmarks/bm_nc_np_cw00.fits')  # Correct reading
    assert cw.spin_a1 == 0


def test_workspace_covar_errors():
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0)  # All good
    assert cw.lmax == CT.w.lmax
    assert cw.lmax == CT.w.lmax
    cw.gaussian_covariance([CT.cltt], [CT.cltt],
                           [CT.cltt], [CT.cltt],
                           CT.w)  # Also fine
    # But this should fail, since only some spin combinations
    # have been calculated
    with pytest.raises(ValueError):  # Wrong input cl size
        cw.gaussian_covariance([CT.clee, 0*CT.clee,
                                0*CT.clee, CT.clbb],
                               [CT.clee, 0*CT.clee,
                                0*CT.clee, CT.clbb],
                               [CT.clee, 0*CT.clee,
                                0*CT.clee, CT.clbb],
                               [CT.clee, 0*CT.clee,
                                0*CT.clee, CT.clbb],
                               CT.w22, wb=CT.w22)

    with pytest.raises(ValueError):  # Covariances only for spin = 0, 2
        cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0,
                                                    CT.f0, CT.f1)
    cw = nmt.NmtCovarianceWorkspace.from_file(
        'test/benchmarks/bm_nc_np_cw00.fits')  # Correct reading
    # Test that old files are read correctly
    assert cw.lmax == CT.w.lmax
    assert cw.lmax_mask == CT.w.lmax_mask

    # Check that it can be updated via file
    cw._read_from("test/benchmarks/bm_nc_np_cw00.fits")
    # or via new fields
    cw._compute_coupling_coefficients(CT.f0, CT.f0,
                                      CT.f0, CT.f0)

    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0)
    # gaussian_covariance
    with pytest.raises(ValueError):  # Wrong input cl size
        cw.gaussian_covariance([CT.cltt], [CT.cltt],
                               [CT.cltt], [CT.cltt[:15]],
                               CT.w)
    with pytest.raises(ValueError):  # Wrong input cl shapes
        cw.gaussian_covariance([CT.cltt], [CT.cltt],
                               [CT.cltt], [CT.cltt, CT.cltt],
                               CT.w)
    with pytest.raises(ValueError):  # Wrong input spins
        cwp = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f2,
                                                     CT.f0, CT.f0)
        cwp.gaussian_covariance([CT.cltt], [CT.cltt],
                                [CT.cltt], [CT.cltt, CT.cltt],
                                CT.w)

    with pytest.raises(OSError):  # Incorrect reading
        cw.from_file('none')

    with pytest.raises(ValueError):  # Incompatible resolutions
        nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0_half)

    with pytest.raises(ValueError):  # Incompatible fields
        nmt.get_iNKA_cell(CT.f0, CT.f0_half)


def test_covar_rectangular():
    nside = 64
    cl = np.ones(3*nside)
    npix = hp.nside2npix(nside)
    msk = np.ones(npix)
    f = nmt.NmtField(msk, None, spin=0)
    b1 = nmt.NmtBin.from_nside_linear(nside, nlb=4)
    b2 = nmt.NmtBin.from_nside_linear(nside, nlb=6)
    w1 = nmt.NmtWorkspace.from_fields(f, f, b1)
    w2 = nmt.NmtWorkspace.from_fields(f, f, b2)
    cw = nmt.NmtCovarianceWorkspace.from_fields(f, f, f, f)
    cov = cw.gaussian_covariance([cl], [cl], [cl], [cl],
                                 w1, wb=w2)
    n1, n2 = cov.shape
    assert n1 == b1.get_n_bands()
    assert n2 == b2.get_n_bands()


def test_covar_inka_car():
    from astropy.wcs import WCS

    # A 21 by 21 degree equatorial patch, with pixels centred on degrees.
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---CAR', 'DEC--CAR']
    wcs.wcs.crpix = [11, 11]
    wcs.wcs.cdelt = [1., 1.]
    f = nmt.NmtField(np.ones((21, 21)), None, spin=0, wcs=wcs, lmax=8)
    cl = np.ones((1, 9))
    w = nmt.NmtWorkspace.from_fields(f, f, nmt.NmtBin.from_lmax_linear(8, 2))
    fsky = (21./360)*np.sin(np.radians(10.5))
    np.testing.assert_allclose(nmt.get_iNKA_cell(f, f, cl_guess=cl),
                               w.couple_cell(cl)/fsky, rtol=2E-5)


def test_covar_inka_cl():
    ls = np.arange(CT.lmax+1)
    cl = 1/(10+ls)
    w = nmt.NmtWorkspace.from_fields(CT.f0, CT.f0, CT.b)
    msk = CT.f0.get_mask()
    pcl_d = nmt.compute_coupled_cell(CT.f0, CT.f0)
    pcl_t = w.couple_cell(np.array([cl]))
    cl_inka_d = pcl_d/np.mean(msk**2)
    cl_inka_t = pcl_t/np.mean(msk**2)

    # Data-based, compatible fields
    cld = nmt.get_iNKA_cell(CT.f0, CT.f0)
    assert np.all(np.fabs(cl_inka_d/cld-1) < 1E-4)

    # Theory-based, no workspace
    clt = nmt.get_iNKA_cell(CT.f0, CT.f0,
                            cl_guess=np.array([cl]))
    assert np.all(np.fabs(cl_inka_t/clt-1) < 1E-4)

    # Theory-based, with workspace
    clt = nmt.get_iNKA_cell(CT.f0, CT.f0,
                            cl_guess=np.array([cl]), w=w)
    assert np.all(np.fabs(cl_inka_t/clt-1) < 1E-4)

    # Data-based, incompatible fields
    nside_hi = 2*CT.nside
    msk_hi = hp.ud_grade(msk, nside_out=nside_hi)
    m = np.random.randn(CT.npix)
    m_hi = hp.ud_grade(m, nside_out=nside_hi)
    f = nmt.NmtField(msk, [m], lmax=CT.lmax, lmax_mask=CT.lmax)
    f_hi = nmt.NmtField(msk_hi, [m_hi],
                        lmax=CT.lmax, lmax_mask=CT.lmax)
    pcl_d = nmt.compute_coupled_cell(f, f_hi)
    cl_inka_d = pcl_d/np.mean(msk**2)
    cld = nmt.get_iNKA_cell(f, f_hi)
    assert np.all(np.fabs(cl_inka_d/cld-1) < 1E-4)


def test_covar_deprecated():
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0)

    covar1 = cw.gaussian_covariance([CT.cltt], [CT.cltt],
                                    [CT.cltt], [CT.cltt],
                                    CT.w)
    covar2 = nmt.gaussian_covariance(cw, 0, 0, 0, 0,
                                     [CT.cltt], [CT.cltt],
                                     [CT.cltt], [CT.cltt],
                                     CT.w)
    with pytest.raises(ValueError):  # Spins different from cw
        nmt.gaussian_covariance(cw, 0, 0, 0, 2,
                                [CT.cltt],
                                [CT.cltt, CT.cltt],
                                [CT.cltt, CT.cltt],
                                [CT.cltt], CT.w)
    assert np.all((covar1 == covar2).flatten())


@pytest.mark.parametrize('spins', [(0, 0, 0, 0), (0, 2, 2, 2), (2, 2, 0, 2),
                                   (2, 2, 2, 2)])
def test_gaussian_covariance_direct_sum(spins):
    # Compare the covariance of binned power spectra with the
    # one for all multipoles
    nside = 16
    lmax = 3*nside-1
    rng = np.random.default_rng(1234)
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    masks = [np.clip(1.5+0.1*i*np.sin(ph)-th, 0, 1) for i in range(4)]
    fs = [nmt.NmtField(m, None, spin=s) for m, s in zip(masks, spins)]
    ells = np.arange(2, lmax-2)
    b = nmt.NmtBin(bpws=(ells-2)//5, ells=ells, lmax=lmax,
                   weights=2*ells+1., f_ell=ells*(ells+1.))
    wa = nmt.NmtWorkspace.from_fields(fs[0], fs[1], b)
    wb = nmt.NmtWorkspace.from_fields(fs[2], fs[3], b)
    cw = nmt.NmtCovarianceWorkspace.from_fields(*fs)
    cls = [rng.uniform(size=(fs[i].nmaps*fs[j].nmaps, lmax+1))
           for i, j in [(0, 2), (0, 3), (1, 2), (1, 3)]]

    covar_l = cw.gaussian_covariance(*cls, wa, wb, coupled=True)
    # These can be calculated directly for scalar fields
    if spins == (0, 0, 0, 0):
        c02, c03, c12, c13 = [c[0] for c in cls]
        c1 = np.outer(c02, c13)
        c2 = np.outer(c03, c12)
        assert np.allclose(covar_l, 0.5*((c1+c1.T)*cw.xiSS[0]['00'] +
                                         (c2+c2.T)*cw.xiSS[1]['00']),
                           rtol=1E-12, atol=0)

    covar = covar_l.reshape([lmax+1, wa.ncls, lmax+1, wb.ncls])
    bm = np.array([b.bin_cell(row) for row in np.eye(lmax+1)])
    covar = np.einsum('ij,iakb,kl->jalb', bm, covar, bm)
    covar = covar.reshape([wa.ncls*wa.nbands, wb.ncls*wb.nbands])
    covar = (np.linalg.inv(wa.mcm_binned) @ covar @
             np.linalg.inv(wb.mcm_binned).T)
    covar2 = cw.gaussian_covariance(*cls, wa, wb)
    assert np.amax(np.abs(covar-covar2)) < 1E-10*np.amax(np.abs(covar))


def test_covar_repeated_masks():
    # Products of the same masks are only transformed once
    nside = 16
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    m1 = np.clip(1.5-th, 0, 1)
    m2 = np.clip(1.7+0.2*np.sin(ph)-th, 0, 1)
    f1, f1b, f2 = [nmt.NmtField(m, None, spin=0) for m in [m1, m1, m2]]
    # Slightly different from m1
    f1c = nmt.NmtField(m1*(1+1E-14*(th < 1)), None, spin=0)
    for (a, b, c, d), (e, f, g, h) in [
            ((f1, f1, f1, f1), (f1, f1b, f1c, f1c)),
            ((f1, f2, f1b, f2), (f1, f2, f1c, f2)),
            ((f1, f2, f2, f1b), (f1, f2, f2, f1c))]:
        cw = nmt.NmtCovarianceWorkspace.from_fields(a, b, c, d)
        cw2 = nmt.NmtCovarianceWorkspace.from_fields(e, f, g, h)
        for i in range(2):
            assert np.allclose(cw.xiSS[i]['00'], cw2.xiSS[i]['00'],
                               rtol=1E-10, atol=1E-17)


def _bin_covar(covar, wa, wb):
    # Bin and decouple the covariance of all multipoles
    nl = wa.lmax+1
    covar = covar.reshape([nl, wa.ncls, nl, wb.ncls])
    bma, bmb = [np.array([w.bins.bin_cell(row) for row in np.eye(nl)])
                for w in [wa, wb]]
    covar = np.einsum('ij,iakb,kl->jalb', bma, covar, bmb)
    covar = covar.reshape([wa.ncls*wa.nbands, wb.ncls*wb.nbands])
    return (np.linalg.inv(wa.mcm_binned) @ covar @
            np.linalg.inv(wb.mcm_binned).T)


@pytest.mark.parametrize('spins', [(0, 0, 0, 0), (0, 2, 0, 2), (2, 0, 0, 2),
                                   (0, 0, 2, 2), (2, 2, 2, 0), (2, 2, 2, 2)])
@pytest.mark.parametrize('lmax,lmax_mask', [(40, 40), (31, 47), (40, 11)])
def test_covar_from_correlation(spins, lmax, lmax_mask, monkeypatch):
    # Binned covariances calculated without coupling matrices, for two
    # different binnings.
    nside = 16
    rng = np.random.default_rng(1234)
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    fs = [nmt.NmtField(np.clip(1.5+0.1*i*np.sin(ph)-th, 0, 1), None, spin=s,
                       lmax=lmax, lmax_mask=lmax_mask)
          for i, s in enumerate(spins)]
    # Bands with gaps and interleaved multipoles
    ells = np.arange(2, lmax-2)
    ba = nmt.NmtBin(bpws=(ells-2)//5, ells=ells, lmax=lmax,
                    weights=2*ells+1., f_ell=ells*(ells+1.))
    ells = np.concatenate([np.arange(3, 11), np.arange(14, lmax+1)])
    bb = nmt.NmtBin(bpws=(ells//8)*2+ells % 2, ells=ells, lmax=lmax)
    wa = nmt.NmtWorkspace.from_fields(fs[0], fs[1], ba)
    wb = nmt.NmtWorkspace.from_fields(fs[2], fs[3], bb)
    cls = [rng.normal(size=(fs[i].nmaps*fs[j].nmaps, lmax+1))
           for i, j in [(0, 2), (0, 3), (1, 2), (1, 3)]]
    cls[0][-1] = 0

    cw = nmt.NmtCovarianceWorkspace.from_fields(*fs)
    for w1, w2 in [(wa, wb), (wb, wa), (wb, wb)]:
        if w1.ncls*w2.ncls != wa.ncls*wb.ncls or w1.ncls != wa.ncls:
            continue
        covar = cw.gaussian_covariance(*cls, w1, w2)
        assert not cw._xis  # No matrices calculated
        # Splitting into chunks makes no difference
        monkeypatch.setattr(nmt.covariance, '_MAX_BYTES_THETA', 1)
        covar2 = cw.gaussian_covariance(*cls, w1, w2)
        monkeypatch.undo()
        covar_l = cw.gaussian_covariance(*cls, w1, w2, coupled=True)
        cw._xis = {}
        covar_l = _bin_covar(covar_l, w1, w2)
        tol = 1E-11*np.amax(np.abs(covar_l))
        assert np.amax(np.abs(covar-covar_l)) < tol
        assert np.amax(np.abs(covar2-covar)) < tol


def test_covar_needs_matrices(tmp_path):
    # Cases where the coupling matrices are always needed
    args = [[CT.clee, 0*CT.clee, 0*CT.clee, CT.clbb]]*4
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f2, CT.f2)
    covar = cw.gaussian_covariance(*args, CT.w22)
    assert not cw._xis

    # Read from file
    fname = str(tmp_path / 'cw.fits')
    cw.write_to(fname)
    cw2 = nmt.NmtCovarianceWorkspace.from_file(fname)
    covar2 = cw2.gaussian_covariance(*args, CT.w22)
    assert np.amax(np.abs(covar-covar2)) < 1E-11*np.amax(covar)

    # Toeplitz approximation
    cw = nmt.NmtCovarianceWorkspace.from_fields(
        CT.f2, CT.f2, l_toeplitz=CT.lmax//2, l_exact=CT.lmax//4, dl_band=20)
    covar2 = cw.gaussian_covariance(*args, CT.w22)
    assert cw._xis
    covar_l = _bin_covar(cw.gaussian_covariance(*args, CT.w22, coupled=True),
                         CT.w22, CT.w22)
    assert np.amax(np.abs(covar_l-covar2)) < 1E-11*np.amax(covar)


def test_mask_products():
    nside = 32
    th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    m1 = np.clip(1.5-th, 0, 1)
    m2 = np.clip(1.7+0.2*np.sin(ph)-th, 0, 1)
    fs = [nmt.NmtField(m, None, spin=s)
          for m, s in [(m1, 0), (m1.copy(), 2), (m2, 0)]]
    ls = np.arange(3*nside)
    cl = 1/(ls+10.)**2
    b = nmt.NmtBin.from_nside_linear(nside, 8)
    ws = {}
    mp = nmt.NmtMaskProducts()
    mp0 = nmt.NmtMaskProducts(n_iter=0)
    pairs = [(0, 0), (0, 1), (0, 2), (1, 2)]
    for p1 in pairs:
        ws[p1] = nmt.NmtWorkspace.from_fields(fs[p1[0]], fs[p1[1]], b)
        for p2 in pairs:
            if p2 not in ws:
                continue
            ff = [fs[i] for i in p1+p2]
            cls = [np.array([cl]*(ff[i].nmaps*ff[j].nmaps))
                   for i, j in [(0, 2), (0, 3), (1, 2), (1, 3)]]
            cv, cv1, cv0 = [
                nmt.NmtCovarianceWorkspace.from_fields(
                    *ff, mask_products=m).gaussian_covariance(
                        *cls, ws[p1], ws[p2])
                for m in [None, mp, mp0]]
            assert np.amax(np.abs(cv-cv1)) < 1E-12*np.amax(np.abs(cv))
            assert np.amax(np.abs(cv-cv0)) < 1E-3*np.amax(np.abs(cv))
    # Only 3 different products of 2 different masks
    assert len(mp._masks) == 2
    assert len(mp._alms) == 3

    # Lower lmax
    mp = nmt.NmtMaskProducts(n_iter=0, lmax=20)
    cw = nmt.NmtCovarianceWorkspace.from_fields(*fs[:2], mask_products=mp)
    cw2 = nmt.NmtCovarianceWorkspace.from_fields(*fs[:2],
                                                 mask_products=mp0)
    pcl = np.concatenate([mp.get_pcl(fs[0], fs[0], fs[1], fs[1]),
                          np.zeros(3*nside-21)])
    assert np.allclose(pcl[:21], cw2._mask_pcls['SS'][0][:21],
                       rtol=0, atol=1E-14*pcl[0])
    cw2._set_mask_pcls('SS', pcl, pcl)
    assert np.allclose(cw.xiSS[0]['0s'], cw2.xiSS[0]['0s'],
                       rtol=0, atol=1E-14*pcl[0])

    # Copies
    mp2 = pickle.loads(pickle.dumps(mp))
    assert mp2._get_mask_index(fs[1]) == 0
    assert np.all(mp2.get_pcl(*[fs[0]]*4) == pcl[:21])
    assert len(mp2._alms) == 1

    for args in [{'n_iter': -1}, {'lmax': -1}]:
        with pytest.raises(ValueError):
            nmt.NmtMaskProducts(**args)

    # Masks are only the same if transformed in the same way
    mp = nmt.NmtMaskProducts()
    mp._get_mask_index(fs[0])
    f = nmt.NmtField(m1, None, spin=0, n_iter_mask=1)
    assert mp._get_mask_index(f) == 1
    # Masks different in a single pixel
    m3 = m1.copy()
    m3[1] *= 0.5
    assert mp._get_mask_index(nmt.NmtField(m3, None, spin=0)) == 2
    assert mp0._get_mask_index(f) == 0


def test_mask_products_pixelizations():
    # The product of masks with different pixelizations depends on the order
    lmax = 40
    fs = []
    for nside in [16, 32]:
        th, ph = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
        fs.append(nmt.NmtField(np.clip(1.5+0.2*np.sin(ph)-th, 0, 1), None,
                               spin=0, lmax=lmax, lmax_mask=lmax))
    mp = nmt.NmtMaskProducts()
    for f1, f2 in [fs, fs[::-1]]:
        alm = nmt.NmtMaskProducts().get_alm(f1, f2)
        assert np.array_equal(mp.get_alm(f1, f2), alm)
    assert len(mp._alms) == 2


def test_covar_different_bins_same_number():
    # Different binnings with the same number of bands
    lmax = CT.lmax
    ells = np.arange(lmax+1)
    cl = [1/(ells+10.)]
    b1 = nmt.NmtBin(bpws=ells//32, ells=ells, lmax=lmax)
    b2 = nmt.NmtBin(bpws=ells//32, ells=ells, lmax=lmax, weights=1.+ells)
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0)
    ws = [nmt.NmtWorkspace.from_fields(CT.f0, CT.f0, b) for b in [b1, b2]]
    covar = cw.gaussian_covariance(cl, cl, cl, cl, *ws)
    covar_l = cw.gaussian_covariance(cl, cl, cl, cl, *ws, coupled=True)
    covar_l = _bin_covar(covar_l, *ws)
    assert np.amax(np.abs(covar-covar_l)) < 1E-11*np.amax(covar)


def test_covar_xi_read_only():
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0)
    with pytest.raises(ValueError):
        cw.xiSS[0]['00'][:] = 0


def test_high_ell_dipole(monkeypatch):
    # For a dipole mask spectrum only l'=l (odd) and l'=l+-1 (even)
    # contribute. Use singleton bands to check both, without dense matrices.
    lmax = 8000
    ls = np.array([2, 3, 7999, 8000], dtype=float)
    band = np.full(lmax+1, -1, dtype=np.int32)
    band[ls.astype(int)] = np.arange(len(ls))
    bins = (band, np.ones(lmax+1))
    cl = np.ones((1, lmax+1))
    coeff = {'pp': np.array([1., 0.]).reshape(2, 1, 1, 1),
             'mm': np.array([0., 1.]).reshape(2, 1, 1, 1)}
    terms = [(np.array([0., 4*np.pi/3]), cl, cl, coeff)]
    # Force several chunks, including an incomplete block at the equator.
    monkeypatch.setattr(nmt.covariance, '_MAX_BYTES_THETA', 2**17)
    pp, mm = nmt.covariance._bin_covar_terms(
        terms, lmax, 4, 4, bins, bins)[:, 0]
    ell = ls[1::2]
    even = (ell**2-4)/(ell*(2*ell-1)*(2*ell+1))
    odd = 4/(ls*(ls+1)*(2*ls+1))
    assert np.allclose(pp[[0, 2], [1, 3]], even, rtol=1E-12, atol=0)
    assert np.allclose(mm.diagonal(), odd, rtol=1E-7, atol=0)
    assert np.max(np.abs(pp.diagonal())) < 1E-14
    assert np.max(np.abs(mm[:2, 2:])) < 1E-14


def test_cached_masks_and_xis(tmp_path):
    mp = nmt.NmtMaskProducts(lmax=12)
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f2, CT.f2,
                                                mask_products=mp)
    assert np.shares_memory(cw.xiSS[0]['pp'], cw.xiSS[1]['pp'])
    assert not mp.get_pcl(*[CT.f2]*4).flags.writeable
    assert not mp.get_alm(CT.f2, CT.f2).flags.writeable
    fname = str(tmp_path / 'reduced.fits')
    cw.write_to(fname)
    other = nmt.NmtCovarianceWorkspace.from_file(fname)
    assert other.lmax_mask == 12
    assert not other.xiSS[0]['pp'].flags.writeable
    assert np.array_equal(cw.xiSS[1]['mm'], other.xiSS[1]['mm'])


def test_unbinned_read_only_output():
    out = np.zeros(4)
    out.flags.writeable = False
    cl = np.ones((1, 2))
    with pytest.raises(ValueError):
        nmt.nmtlib.add_unbinned_covar(1, 1, np.eye(2), cl, cl, out)


def test_pickle_covar():
    cw = nmt.NmtCovarianceWorkspace.from_fields(CT.f0, CT.f0)
    # Before lazy evaluation the matrices were stored as attributes.
    state = cw.__dict__.copy()
    del state['_xis'], state['_mask_pcls']
    for name in ['xiSS', 'xiSN', 'xiNS', 'xiNN']:
        state[name] = getattr(cw, name)
    old = object.__new__(type(cw))
    old.__dict__.update(state)
    for obj in (cw, old):
        other = pickle.loads(pickle.dumps(obj))
        assert np.array_equal(cw.xiSS[0]['00'], other.xiSS[0]['00'])
        assert not other.xiSS[0]['00'].flags.writeable
