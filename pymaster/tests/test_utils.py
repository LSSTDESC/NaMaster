import healpy as hp
import numpy as np
import pytest
import pymaster as nmt


def test_params_set_get():
    # SHT calculator
    bak = nmt.get_default_params()['sht_calculator']
    nmt.set_sht_calculator('healpy')
    assert nmt.get_default_params()['sht_calculator'] == 'healpy'
    nmt.set_sht_calculator(bak)

    # n_iter
    bak = nmt.get_default_params()['n_iter_default']
    nmt.set_n_iter_default(5)
    assert nmt.get_default_params()['n_iter_default'] == 5
    nmt.set_n_iter_default(bak)

    # n_iter_mask
    bak = nmt.get_default_params()['n_iter_mask_default']
    nmt.set_n_iter_default(5, mask=True)
    assert nmt.get_default_params()['n_iter_mask_default'] == 5
    nmt.set_n_iter_default(bak, mask=True)

    # tol_pinv
    bak = nmt.get_default_params()['tol_pinv_default']
    nmt.set_tol_pinv_default(1E-3)
    assert nmt.get_default_params()['tol_pinv_default'] == 1E-3
    nmt.set_tol_pinv_default(bak)

    # Wrong SHT calculator
    with pytest.raises(KeyError):
        nmt.set_sht_calculator('healpyy')

    # Fake us not having ducc
    nmt.utils.HAVE_DUCC = False
    with pytest.raises(ValueError):
        nmt.set_sht_calculator('ducc')
    nmt.utils.HAVE_DUCC = True
    nmt.set_sht_calculator('ducc')

    # Negative n_iter
    with pytest.raises(ValueError):
        nmt.set_n_iter_default(-1)

    # Wrong tolerance
    with pytest.raises(ValueError):
        nmt.set_tol_pinv_default(2)


def test_moore_penrose_pinv():
    # Unit vector
    v = np.random.rand(3)
    v /= np.sqrt(np.dot(v, v))

    # Matrix with single eigenvalue
    m = np.outer(v, v)
    # Pseudo-inverse
    im = nmt.utils.moore_penrose_pinvh(m, 1E-4)
    # Diagonalise
    w, e = np.linalg.eigh(im)
    # Pick up largest eigval
    e = e[:, w > 0.1].squeeze()
    # Should only have two non-zero eigvals
    assert np.sum(np.fabs(w) < 1E-15) == 2
    # Check e is parallel to v
    assert np.isclose(np.fabs(np.dot(e, v)),
                      np.sqrt(np.dot(e, e)))

    # For invertible matrix, we just get
    # the inverse
    w = np.array([1, 2, 3])
    m = np.diag(w)
    im = nmt.utils.moore_penrose_pinvh(m, None)
    imb = np.diag(1/w)
    assert np.allclose(im, imb)


def test_ducc_catalog2alm():
    import pymaster.utils as ut
    import numpy as np
    import healpy as hp

    nside = 128
    npix = int(hp.nside2npix(nside))
    pixel_area = np.pi*4./npix
    lmax = 128

    # input alms
    alm_in = np.zeros((3, hp.Alm.getidx(lmax, lmax, lmax)+1), dtype="complex")
    alm_in[0, hp.Alm.getidx(lmax, 2, 2)] = 2.
    alm_in[1, hp.Alm.getidx(lmax, 2, 0)] = 1.
    alm_in[2, hp.Alm.getidx(lmax, 3, 1)] = 2.

    map = hp.alm2map(alm_in, nside, lmax=lmax, mmax=lmax)
    th, ph = hp.pix2ang(nside, np.arange(npix))

    # spin 0
    alm_cat_0 = pixel_area*ut._catalog2alm_ducc0(
        map[0], np.array([th, ph]), 0, lmax
    )
    # spin 2
    alm_cat_2 = pixel_area*ut._catalog2alm_ducc0(
        map[1:3], np.array([th, ph]), 2, lmax
    )

    assert np.all(np.absolute(alm_cat_0[0] - alm_in[0]) < 1E-4)
    assert np.all(np.absolute(alm_cat_2[:2] - alm_in[1:3]) < 1E-4)


@pytest.mark.parametrize('spin', [0, 2])
def test_map2alm_empty_rings(spin):
    # Rings where the map is zero are skipped
    nside = 32
    npix = hp.nside2npix(nside)
    th, _ = hp.pix2ang(nside, np.arange(npix))
    minfo = nmt.NmtMapInfo(None, [npix])
    ainfo = nmt.NmtAlmInfo(3*nside-1)
    mp = np.random.default_rng(1).normal(size=(2 if spin else 1, npix))
    # Sum of two maps with different empty rings
    alm = nmt.utils.map2alm(mp, spin, minfo, ainfo, n_iter=0)
    alm2 = sum(nmt.utils.map2alm(mp*sel, spin, minfo, ainfo, n_iter=0)
               for sel in [th < 1, (th >= 1) & (th < 2), th >= 2])
    assert np.amax(np.abs(alm-alm2)) < 1E-12*np.amax(np.abs(alm))
    alm = nmt.utils.map2alm(mp*0, spin, minfo, ainfo, n_iter=0)
    assert np.all(alm == 0)


@pytest.mark.parametrize('lmax', [0, 1, 50, 513])
def test_alm2cl(lmax):
    rng = np.random.default_rng(1234)
    n = hp.Alm.getsize(lmax)
    alms = rng.normal(size=(2, n))+1j*rng.normal(size=(2, n))
    alms[:, :lmax+1] = alms[:, :lmax+1].real
    cl = nmt.utils._alm2cl(*alms, lmax)
    assert np.array_equal(cl, nmt.utils._alm2cl(*alms, lmax))
    assert np.allclose(cl,
                       hp.alm2cl(*alms, lmax=lmax), rtol=1E-13, atol=1E-15)


def test_binned_wigner_d():
    lmax = 30
    theta = np.linspace(0, np.pi/2, 20)
    c = np.cos(theta)
    band = np.full(lmax+1, -1, dtype=np.int32)
    band[[3, 7]] = 0
    band[2] = 1
    cl = np.random.default_rng(1234).normal(size=(2, lmax+1))

    def get(s1, s2):
        return nmt.nmtlib.binned_wigner_d(
            s1, s2, theta, cl, 2, band,
            2*2*2*len(theta)).reshape([2, 2, 2, -1])

    p = np.array([np.polynomial.legendre.Legendre.basis(ell)(c)
                  for ell in range(8)])
    d = get(0, 0)
    for i in range(2):
        band0 = cl[i, 3]*p[3]+cl[i, 7]*p[7]
        assert np.allclose(d[i, 0], [band0, -band0], atol=1E-14)
        assert np.allclose(d[i, 1], [cl[i, 2]*p[2]]*2, atol=1E-14)
        assert np.allclose(get(2, 0)[i, 1, 0],
                           cl[i, 2]*np.sqrt(6)/4*(1-c**2), atol=1E-14)
        assert np.allclose(get(2, 2)[i, 1, 0],
                           cl[i, 2]*(1+c)**2/4, atol=1E-14)
        assert np.allclose(get(2, -2)[i, 1, 0],
                           cl[i, 2]*(1-c)**2/4, atol=1E-14)
        assert np.allclose(get(2, -2)[i, 0, 0],
                           cl[i, 3]*(1-c)**2/4*(3*c+2) +
                           cl[i, 7]*_wigner_d7(c), atol=1E-13)
    with pytest.raises(RuntimeError):
        get(1, 2)


def _wigner_d7(c):
    # d^7_{2,-2} in terms of Jacobi polynomials
    from scipy.special import eval_jacobi
    return ((1-c)/2)**2*eval_jacobi(5, 4, 0, c)
