from fractions import Fraction
import math
import numpy as np
import os
import pymaster as nmt
import healpy as hp
import warnings
import pytest
import sys


class WorkspaceTester(object):
    def __init__(self):
        # This is to avoid showing an ugly warning that
        # has nothing to do with pymaster
        if (sys.version_info > (3, 1)):
            warnings.simplefilter("ignore", ResourceWarning)

        self.nside = 64
        self.nlb = 16
        self.lmax = 3*self.nside-1
        self.npix = int(hp.nside2npix(self.nside))
        self.msk = hp.read_map("test/benchmarks/msk.fits",
                               dtype=float)
        self.mps = np.array(hp.read_map("test/benchmarks/mps.fits",
                                        field=[0, 1, 2], dtype=float))
        self.mps_s1 = np.array(hp.read_map("test/benchmarks/mps_sp1.fits",
                                           field=[0, 1, 2], dtype=float))
        self.tmp = np.array(hp.read_map("test/benchmarks/tmp.fits",
                                        field=[0, 1, 2], dtype=float))
        self.b = nmt.NmtBin.from_nside_linear(self.nside, self.nlb)
        self.f0 = nmt.NmtField(self.msk,
                               [self.mps[0]])  # Original nside
        self.f2 = nmt.NmtField(self.msk,
                               [self.mps[1], self.mps[2]])
        # Half nside
        self.f0_half = nmt.NmtField(self.msk[:self.npix//4],
                                    [self.mps[0, :self.npix//4]])
        # Small-nside bandpowers
        self.b_half = nmt.NmtBin.from_nside_linear(self.nside//2,
                                                   self.nlb)
        # Large-nside bandposers
        self.b_doub = nmt.NmtBin.from_nside_linear(2*self.nside,
                                                   self.nlb)
        self.n_good = np.zeros([1, 3*self.nside])
        self.n_bad = np.zeros([2, 3*self.nside])
        self.n_half = np.zeros([1, 3*(self.nside//2)])

        dd = np.loadtxt("test/benchmarks/cls_lss.txt", unpack=True)
        l, cltt, clee, clbb, clte, nltt, nlee, nlbb, nlte = dd
        self.ll = l[:3*self.nside]
        self.cltt = cltt[:3*self.nside]
        self.clee = clee[:3*self.nside]
        self.clbb = clbb[:3*self.nside]
        self.clte = clte[:3*self.nside]
        self.nltt = nltt[:3*self.nside]
        self.nlee = nlee[:3*self.nside]
        self.nlbb = nlbb[:3*self.nside]
        self.nlte = nlte[:3*self.nside]


WT = WorkspaceTester()


def test_get_master_coeff():
    lmax = 100
    pcl_mask = np.zeros(lmax+1)
    pcl_mask[0] = 1.0
    xid = nmt.get_master_coefficients(pcl_mask, lmax, 0, 0)
    assert xid['spins'] == (0, 0)
    for xi in ['0s', 'pp', 'mm']:
        assert xid[xi] is None
    assert xid['00'].shape == (lmax+1, lmax+1)
    xidiag = np.diag(xid['00'])
    # Test analytical result
    assert np.allclose(xidiag, 1/(4*np.pi*(2*np.arange(lmax+1)+1)))

    with pytest.raises(ValueError):  # Wrong spins for TEB
        xid = nmt.get_master_coefficients(pcl_mask, lmax,
                                          0, 0, is_teb=True)
    xid = nmt.get_master_coefficients(pcl_mask, lmax,
                                      0, 2, is_teb=True)
    for xi in ['00', '0s', 'pp', 'mm']:
        assert xid[xi] is not None

    with pytest.raises(ValueError):  # Purification only for spin-2
        xid = nmt.get_master_coefficients(pcl_mask, lmax,
                                          0, 1, pure_any=True)


def wigner3j(l1, l2, m1, m2):
    # (l1 l2 L ; m1 m2 -m1-m2) for L from 0 to l1+l2, from exact integers
    def fac(*args):
        return math.prod(math.factorial(a) for a in args)

    w = np.zeros(l1+l2+1)
    m3 = -m1-m2
    if abs(m1) > l1 or abs(m2) > l2:
        return w
    for L in range(max(abs(l1-l2), abs(m3)), l1+l2+1):
        kmin = max(0, l2-L-m1, l1-L+m2)
        kmax = min(l1+l2-L, l1-m1, l2+m2)
        total = sum(Fraction((-1)**k, fac(k, l1+l2-L-k, l1-m1-k, l2+m2-k,
                                          L-l2+m1+k, L-l1-m2+k))
                    for k in range(kmin, kmax+1))
        sq = Fraction(fac(l1+l2-L, l1-l2+L, -l1+l2+L), fac(l1+l2+L+1))
        sq *= total**2 * fac(l1+m1, l1-m1, l2+m2, l2-m2, L+m3, L-m3)
        sign = (-1)**(l1-l2-m3) * (1 if total > 0 else -1)
        w[L] = sign * math.sqrt(sq)
    return w


def direct_mcm(pcl_mask, lmax, func):
    # Sum over L of the product of two functions returned by func(l1, l2)
    wl = np.zeros(2*lmax+1)
    n = min(len(pcl_mask), len(wl))
    wl[:n] = (pcl_mask*(2*np.arange(len(pcl_mask))+1)/(4*np.pi))[:n]
    mat = np.zeros([2, lmax+1, lmax+1])
    for l1 in range(lmax+1):
        for l2 in range(lmax+1):
            w1, w2 = func(l1, l2)
            terms = wl[:l1+l2+1]*w1*w2
            odd = (np.arange(l1+l2+1)+l1+l2) % 2
            mat[0, l1, l2] = np.sum(terms[odd == 0])
            mat[1, l1, l2] = np.sum(terms[odd == 1])
    return mat


@pytest.mark.parametrize('lmax,lmax_mask', [(0, 2), (1, 1), (2, 0), (3, 8),
                                            (12, 5), (12, 12), (12, 40)])
def test_master_coeff_direct(lmax, lmax_mask):
    rng = np.random.default_rng(1234)
    # Sign-changing spectra, as we can get from e.g. noise-subtracted masks
    pcls = rng.normal(size=(2, lmax_mask+1))
    tol = 1E-13*np.amax(np.fabs(pcls))*(lmax_mask+1)

    def test(xi, s1, s2, i_mask, parity):
        mat = direct_mcm(pcls[i_mask], lmax,
                         lambda l1, l2: (wigner3j(l1, l2, s1, -s1),
                                         wigner3j(l1, l2, s2, -s2)))
        assert np.all(np.fabs(xi[i_mask]-mat[parity]) < tol)

    for s in [1, 2, 3]:
        xi = nmt.get_master_coefficients(pcls, lmax, 0, s, is_teb=True)
        for im in range(2):
            test(xi['00'], 0, 0, im, 0)
            test(xi['0s'][0], 0, s, im, 0)
            test(xi['pp'][0], s, s, im, 0)
            test(xi['mm'][0], s, s, im, 1)
    xi = nmt.get_master_coefficients(pcls, lmax, 1, 3)
    test(xi['pp'][0], 1, 3, 0, 0)
    test(xi['mm'][0], 1, 3, 0, 1)


@pytest.mark.parametrize('spins', [(2, 2, 2, 2), (2, -2, 2, 2),
                                   (-2, 2, 2, 2), (-2, -2, 2, 2),
                                   (0, -2, 0, 2), (1, -1, 2, 0),
                                   (3, 1, -2, 2)])
def test_general_mcm_direct(spins):
    s1, s2, n1, n2 = spins
    lmax = 11
    pcl = np.random.default_rng(1234).normal(size=lmax+1)
    mat = direct_mcm(pcl, lmax,
                     lambda l1, l2: (wigner3j(l1, l2, n1, -s1),
                                     wigner3j(l1, l2, n2, -s2)))
    mat *= 2*np.arange(lmax+1)+1
    lmin = max(spins)
    mat[:, :lmin] = 0
    mat[:, :, :lmin] = 0
    xi = nmt.get_general_coupling_matrix(pcl, *spins, parity='both')
    assert np.allclose(xi, mat, rtol=0, atol=1E-12)
    for parity, m in [('all', mat[0]+mat[1]), ('even', mat[0]),
                      ('odd', mat[1])]:
        xi = nmt.get_general_coupling_matrix(pcl, *spins, parity=parity)
        assert np.allclose(xi, m, rtol=0, atol=1E-12)


@pytest.mark.parametrize('spins', [(0, 2), (2, 2), (1, 4), (3, 3),
                                   (12, 7), (20, 20)])
def test_master_coeff_direct_high_l(spins):
    # Some elements at larger l, where the recursions are restarted
    lmax = 90
    pcl = np.random.default_rng(1234).normal(size=2*lmax+1)
    wl = pcl*(2*np.arange(2*lmax+1)+1)/(4*np.pi)
    xi = nmt.get_master_coefficients(pcl, lmax, *spins)
    for l1, l2 in [(20, 21), (30, 90), (90, 30), (89, 89), (60, 77)]:
        w = wigner3j(l1, l2, spins[0], -spins[0])
        w = w*wigner3j(l1, l2, spins[1], -spins[1])*wl[:l1+l2+1]
        par = (l1+l2) % 2
        if 0 in spins:
            res = [(xi['0s'][0], par)]
        else:
            res = [(xi['pp'][0], par), (xi['mm'][0], 1-par)]
        for mat, start in res:
            assert np.fabs(mat[l1, l2]-np.sum(w[start::2])) < 1E-10


def test_master_coeff_pure():
    lmax = 10
    pcl = 1/(1+np.arange(2*lmax+1.))

    def w_pure(l1, l2):
        w = wigner3j(l1, l2, 2, -2)
        if l1 >= 2:
            L = np.arange(l1+l2+1)
            f1 = 2*np.sqrt(L*(L+1)/((l1+2)*(l1-1)))
            f2 = np.sqrt((L+2)*(L+1)*L*np.fabs(L-1) /
                         ((l1+2)*(l1+1)*l1*(l1-1)))
            w += f1*wigner3j(l1, l2, 1, -2)+f2*wigner3j(l1, l2, 0, -2)
        return w

    def test(xi, func):
        assert np.allclose(xi, direct_mcm(pcl, lmax, func)[0],
                           rtol=1E-11, atol=1E-14)

    xi = nmt.get_master_coefficients(pcl, lmax, 0, 2, is_teb=True,
                                     pure_any=True)
    xi02 = nmt.get_master_coefficients(pcl, lmax, 0, 2, pure_any=True)
    xi22 = nmt.get_master_coefficients(pcl, lmax, 2, 2, pure_any=True)
    assert np.array_equal(xi['0s'], xi02['0s'])
    assert np.array_equal(xi['pp'], xi22['pp'])
    test(xi['0s'][0], lambda l1, l2: (wigner3j(l1, l2, 0, 0),
                                      wigner3j(l1, l2, 2, -2)))
    test(xi['0s'][1], lambda l1, l2: (wigner3j(l1, l2, 0, 0),
                                      w_pure(l1, l2)))
    test(xi['pp'][1], lambda l1, l2: (wigner3j(l1, l2, 2, -2),
                                      w_pure(l1, l2)))
    test(xi['pp'][2], lambda l1, l2: (w_pure(l1, l2), w_pure(l1, l2)))
    # No E-B mixing with purification
    assert np.all(xi['mm'][1:] == 0)

    # Only one of the fields can be purified here. Order doesn't matter.
    for spins in [(1, 2), (2, 1)]:
        xi = nmt.get_master_coefficients(pcl, lmax, *spins, pure_any=True)
        test(xi['pp'][1], lambda l1, l2: (wigner3j(l1, l2, 1, -1),
                                          w_pure(l1, l2)))
        assert np.all(xi['mm'][1] == 0)


def test_master_coeff_high_l():
    # For a white mask the sums over L are given by the
    # orthogonality of the 3j symbols, for any l.
    lmax = 600
    pcl = np.full(2*lmax+1, 4*np.pi)
    one = np.ones([lmax+1, lmax+1])
    one[:, :2] = 0
    one[:2, :] = 0
    xi = nmt.get_master_coefficients(pcl, lmax, 0, 2, is_teb=True)
    assert np.allclose(xi['00'], 1, rtol=0, atol=1E-10)
    assert np.allclose(xi['0s'][0], 0, rtol=0, atol=1E-10)
    assert np.allclose(xi['pp'][0]+xi['mm'][0], one, rtol=0, atol=1E-10)
    for s in [4, 10, 30]:
        xi = nmt.get_master_coefficients(pcl, lmax, s, s)
        assert np.allclose((xi['pp'][0]+xi['mm'][0])[s:, s:], 1,
                           rtol=0, atol=1E-10)


def test_toeplitz_raises():
    fp = nmt.NmtField(WT.msk, [WT.mps[1], WT.mps[2]],
                      purify_b=True)
    # No Toeplitz with purification
    with pytest.raises(ValueError):
        nmt.NmtWorkspace.from_fields(
            fp, fp, WT.b,
            l_toeplitz=WT.nside,
            l_exact=WT.nside//2,
            dl_band=10)
    # l_exact is zero
    with pytest.raises(ValueError):
        nmt.NmtWorkspace.from_fields(
            WT.f2, WT.f2, WT.b,
            l_toeplitz=WT.nside,
            l_exact=0,
            dl_band=10)
    # dl_band is negative
    with pytest.raises(ValueError):
        nmt.NmtWorkspace.from_fields(
            WT.f2, WT.f2, WT.b,
            l_toeplitz=WT.nside,
            l_exact=WT.nside//2,
            dl_band=-1)
    # l_exact > l_toeplitz
    with pytest.raises(ValueError):
        nmt.NmtWorkspace.from_fields(
            WT.f2, WT.f2, WT.b,
            l_toeplitz=WT.nside,
            l_exact=WT.nside+1,
            dl_band=10)
    # l_toeplitz > lmax
    with pytest.raises(ValueError):
        nmt.NmtWorkspace.from_fields(
            WT.f2, WT.f2, WT.b,
            l_toeplitz=3*WT.nside,
            l_exact=WT.nside//2,
            dl_band=10)
    # dl_band > lmax
    with pytest.raises(ValueError):
        nmt.NmtWorkspace.from_fields(
            WT.f2, WT.f2, WT.b,
            l_toeplitz=WT.nside,
            l_exact=WT.nside//2,
            dl_band=3*WT.nside)


def compare_toeplitz(ce, ct, l_toeplitz, l_exact, dl_band):
    from scipy.linalg import toeplitz

    lmaxp1 = 3*WT.nside
    ls = np.arange(lmaxp1)
    ce = ce / (2*ls[None, :]+1.)
    ct = ct / (2*ls[None, :]+1.)
    de = np.diag(ce)

    # Construct Toeplitz form exact
    # First, pure Toeplitz
    xi = np.divide(ce,
                   np.sqrt(de[:, None]*de[None, :]),
                   out=np.zeros([lmaxp1, lmaxp1]),
                   where=de[:, None]*de[None, :] > 0)
    ind = (np.arange(lmaxp1)+l_toeplitz) % lmaxp1
    rb = toeplitz(xi[ind, l_toeplitz])
    c_toe = rb * np.sqrt(de[:, None]*de[None, :])
    cb = c_toe.copy()
    # Add exact band
    cb[:, :l_exact+1] = ce[:, :l_exact+1]
    # Add diagonals
    for i in range(dl_band+1):
        ind = np.diag_indices(lmaxp1-i)
        cb[i:, :lmaxp1-i][ind] = np.diag(ce, i)
    # Annoying triangle
    xi_col = np.divide(ce[:, l_exact],
                       np.sqrt(de*ce[l_exact, l_exact]),
                       out=np.zeros(lmaxp1), where=de > 0)
    for i in range(l_toeplitz-l_exact):
        ii = i + l_exact
        x = xi_col[lmaxp1-1-l_toeplitz+l_exact:lmaxp1-i]
        d = de[lmaxp1-1-l_toeplitz+ii:]
        di = de[ii]
        cb[lmaxp1-1-l_toeplitz+ii:, ii] = x * np.sqrt(di*d)
    # Correct high-ell box back to toeplitz
    cb[l_toeplitz:, l_toeplitz:] = c_toe[l_toeplitz:, l_toeplitz:]
    # Symmetrize
    ind = np.triu_indices(lmaxp1, k=1)
    cb[ind] = 0
    cb = cb + cb.T - np.diag(np.diag(cb))

    assert (np.sum(np.fabs(cb-ct)) < 1E-10)


def test_toeplitz_00():
    l_toeplitz = WT.nside
    l_exact = WT.nside // 2
    dl_band = WT.nside // 4

    we = nmt.NmtWorkspace.from_fields(WT.f0, WT.f0, WT.b)
    ce = we.get_coupling_matrix()

    wt = nmt.NmtWorkspace.from_fields(WT.f0, WT.f0, WT.b,
                                      l_toeplitz=l_toeplitz,
                                      l_exact=l_exact,
                                      dl_band=dl_band)
    ct = wt.get_coupling_matrix()

    # Check that the approximate matrix is constructed
    # as expected.
    compare_toeplitz(ce, ct,
                     l_toeplitz, l_exact, dl_band)
    # Check that it's not a bad approximation (0.5% for these ells)
    cle = we.decouple_cell(nmt.compute_coupled_cell(WT.f0, WT.f0))
    clt = wt.decouple_cell(nmt.compute_coupled_cell(WT.f0, WT.f0))
    assert np.all(np.fabs(clt[0]/cle[0]-1) < 5E-3)


def test_toeplitz_02():
    l_toeplitz = WT.nside
    l_exact = WT.nside // 2
    dl_band = WT.nside // 4

    we = nmt.NmtWorkspace.from_fields(WT.f0, WT.f2, WT.b)
    ce = we.get_coupling_matrix().reshape([3*WT.nside, 2,
                                           3*WT.nside, 2])
    ce = ce[:, 0, :, 0]

    wt = nmt.NmtWorkspace.from_fields(WT.f0, WT.f2, WT.b,
                                      l_toeplitz=l_toeplitz,
                                      l_exact=l_exact,
                                      dl_band=dl_band)
    ct = wt.get_coupling_matrix().reshape([3*WT.nside, 2,
                                           3*WT.nside, 2])
    ct = ct[:, 0, :, 0]

    # Check that the approximate matrix is constructed
    # as expected.
    compare_toeplitz(ce, ct,
                     l_toeplitz, l_exact, dl_band)
    # Check that it's not a bad approximation (0.5% for these ells)
    cle = we.decouple_cell(nmt.compute_coupled_cell(WT.f0, WT.f2))
    clt = wt.decouple_cell(nmt.compute_coupled_cell(WT.f0, WT.f2))
    assert np.all(np.fabs(clt[0]/cle[0]-1) < 5E-3)


def test_toeplitz_22():
    l_toeplitz = WT.nside
    l_exact = WT.nside // 2
    dl_band = WT.nside // 4

    we = nmt.NmtWorkspace.from_fields(WT.f2, WT.f2, WT.b)
    ce = we.get_coupling_matrix().reshape([3*WT.nside, 4,
                                           3*WT.nside, 4])
    ce_pp = ce[:, 0, :, 0]
    ce_mm = ce[:, 0, :, 3]

    wt = nmt.NmtWorkspace.from_fields(WT.f2, WT.f2, WT.b,
                                      l_toeplitz=l_toeplitz,
                                      l_exact=l_exact,
                                      dl_band=dl_band)
    ct = wt.get_coupling_matrix().reshape([3*WT.nside, 4,
                                           3*WT.nside, 4])
    ct_pp = ct[:, 0, :, 0]
    ct_mm = ct[:, 0, :, 3]

    # Check that the approximate matrix is constructed
    # as expected.
    compare_toeplitz(ce_pp, ct_pp,
                     l_toeplitz, l_exact, dl_band)
    compare_toeplitz(ce_mm, ct_mm,
                     l_toeplitz, l_exact, dl_band)
    # Check that it's not a bad approximation (0.5% for these ells)
    cle = we.decouple_cell(nmt.compute_coupled_cell(WT.f2, WT.f2))
    clt = wt.decouple_cell(nmt.compute_coupled_cell(WT.f2, WT.f2))
    assert np.all(np.fabs(clt[0]/cle[0]-1) < 5E-3)


def test_lite_pure():
    f0 = nmt.NmtField(WT.msk, [WT.mps[0]])
    f2l = nmt.NmtField(WT.msk, [WT.mps[1], WT.mps[2]],
                       purify_b=True, lite=True)
    f2e = nmt.NmtField(WT.msk, None, purify_b=True,
                       lite=True, spin=2)
    nlth = np.array([WT.nlte, 0*WT.nlte])
    w = nmt.NmtWorkspace.from_fields(f0, f2e, WT.b)
    clb = nlth
    cl = w.decouple_cell(nmt.compute_coupled_cell(f0, f2l),
                         cl_bias=clb)
    tl = np.loadtxt("test/benchmarks/bm_nc_yp_c02.txt",
                    unpack=True)[1:, :]
    assert (np.fabs(cl-tl) <= np.fmin(np.fabs(cl),
                                      np.fabs(tl))*1E-5).all()


def test_lite_cont():
    f0 = nmt.NmtField(WT.msk, [WT.mps[0]], templates=[[WT.tmp[0]]])
    f2 = nmt.NmtField(WT.msk, [WT.mps[1], WT.mps[2]],
                      templates=[[WT.tmp[1], WT.tmp[2]]])
    f2l = nmt.NmtField(WT.msk, [WT.mps[1], WT.mps[2]],
                       templates=[[WT.tmp[1], WT.tmp[2]]])
    f2e = nmt.NmtField(WT.msk, None, lite=True, spin=2)
    clth = np.array([WT.clte, 0*WT.clte])
    nlth = np.array([WT.nlte, 0*WT.nlte])
    w = nmt.NmtWorkspace.from_fields(f0, f2e, WT.b)
    clb = nlth
    dlb = nmt.deprojection_bias(f0, f2, clth+nlth)
    clb += dlb
    cl = w.decouple_cell(nmt.compute_coupled_cell(f0, f2l),
                         cl_bias=clb)
    tl = np.loadtxt("test/benchmarks/bm_yc_np_c02.txt",
                    unpack=True)[1:, :]
    tlb = np.loadtxt("test/benchmarks/bm_yc_np_cb02.txt",
                     unpack=True)[1:, :]
    assert (np.fabs(dlb-tlb) <= np.fmin(np.fabs(dlb),
                                        np.fabs(tlb))*1E-5).all()
    assert (np.fabs(cl-tl) <= np.fmin(np.fabs(cl),
                                      np.fabs(tl))*1E-5).all()


def test_spin1():
    prefix = "test/benchmarks/bm_sp1"
    f0 = nmt.NmtField(WT.msk, [WT.mps_s1[0]])
    f1 = nmt.NmtField(WT.msk,
                      [WT.mps_s1[1], WT.mps_s1[2]],
                      spin=1)
    f = [f0, f1]

    for ip1 in range(2):
        for ip2 in range(ip1, 2):
            w = nmt.NmtWorkspace.from_fields(f[ip1], f[ip2], WT.b)
            cl = w.decouple_cell(nmt.compute_coupled_cell(f[ip1],
                                                          f[ip2]))[0]
            tl = np.loadtxt(prefix+'_c%d%d.txt' % (ip1, ip2),
                            unpack=True)[1]
            assert (np.fabs(cl-tl) <= np.fmin(np.fabs(cl),
                                              np.fabs(tl))*1E-5).all()


def mastest(wtemp, wpure, do_teb=False, use_healpy=False):
    if use_healpy:
        nmt.set_sht_calculator('healpy')
    prefix = "test/benchmarks/bm"
    if wtemp:
        prefix += "_yc"
        f0 = nmt.NmtField(WT.msk, [WT.mps[0]],
                          templates=[[WT.tmp[0]]])
        f2 = nmt.NmtField(WT.msk, [WT.mps[1], WT.mps[2]],
                          templates=[[WT.tmp[1], WT.tmp[2]]],
                          purify_b=wpure)
    else:
        prefix += "_nc"
        f0 = nmt.NmtField(WT.msk, [WT.mps[0]])
        f2 = nmt.NmtField(WT.msk,
                          [WT.mps[1], WT.mps[2]],
                          purify_b=wpure)
    f = [f0, f2]

    if wpure:
        prefix += "_yp"
    else:
        prefix += "_np"

    for ip1 in range(2):
        for ip2 in range(ip1, 2):
            if ip1 == ip2 == 0:
                clth = np.array([WT.cltt])
                nlth = np.array([WT.nltt])
            elif ip1 == ip2 == 1:
                clth = np.array([WT.clee, 0*WT.clee,
                                 0*WT.clbb, WT.clbb])
                nlth = np.array([WT.nlee, 0*WT.nlee,
                                 0*WT.nlbb, WT.nlbb])
            else:
                clth = np.array([WT.clte, 0*WT.clte])
                nlth = np.array([WT.nlte, 0*WT.nlte])
            w = nmt.NmtWorkspace.from_fields(f[ip1], f[ip2], WT.b)
            clb = nlth
            if wtemp:
                dlb = nmt.deprojection_bias(f[ip1], f[ip2],
                                            clth+nlth)
                tlb = np.loadtxt(prefix+'_cb%d%d.txt' % (2*ip1, 2*ip2),
                                 unpack=True)[1:, :]
                assert ((np.fabs(dlb-tlb) <=
                         np.fmin(np.fabs(dlb),
                                 np.fabs(tlb))*1E-5).all())
                clb += dlb
            cl = w.decouple_cell(nmt.compute_coupled_cell(f[ip1],
                                                          f[ip2]),
                                 cl_bias=clb)
            tl = np.loadtxt(prefix+'_c%d%d.txt' % (2*ip1, 2*ip2),
                            unpack=True)[1:, :]
            assert ((np.fabs(cl-tl) <=
                     np.fmin(np.fabs(cl),
                             np.fabs(tl))*1E-5).all())

    # TEB
    if do_teb:
        clth = np.array([WT.cltt, WT.clte, 0*WT.clte,
                         WT.clee, 0*WT.clee, 0*WT.clbb,
                         WT.clbb])
        nlth = np.array([WT.nltt, WT.nlte, 0*WT.nlte,
                         WT.nlee, 0*WT.nlee, 0*WT.nlbb,
                         WT.nlbb])
        w = nmt.NmtWorkspace.from_fields(f[0], f[1], WT.b, is_teb=True)
        c00 = nmt.compute_coupled_cell(f[0], f[0])
        c02 = nmt.compute_coupled_cell(f[0], f[1])
        c22 = nmt.compute_coupled_cell(f[1], f[1])
        cl = np.array([c00[0], c02[0], c02[1], c22[0],
                       c22[1], c22[2], c22[3]])
        t00 = np.loadtxt(prefix+'_c00.txt', unpack=True)[1:, :]
        t02 = np.loadtxt(prefix+'_c02.txt', unpack=True)[1:, :]
        t22 = np.loadtxt(prefix+'_c22.txt', unpack=True)[1:, :]
        tl = np.array([t00[0], t02[0], t02[1], t22[0],
                       t22[1], t22[2], t22[3]])
        cl = w.decouple_cell(cl, cl_bias=nlth)
        assert ((np.fabs(cl-tl) <=
                 np.fmin(np.fabs(cl),
                         np.fabs(tl))*1E-5).all())
    if use_healpy:
        nmt.set_sht_calculator('ducc')


@pytest.mark.parametrize("wtemp,wpure,do_teb",
                         [(False, False, True),
                          (False, True, True),
                          (False, False, False),
                          (True, False, False),
                          (False, True, False),
                          (True, True, False)])
def test_workspace_master_teb_np(wtemp, wpure, do_teb):
    mastest(wtemp, wpure, do_teb=do_teb)


def test_workspace_master_healpy():
    mastest(False, False, do_teb=False, use_healpy=True)
    assert nmt.get_default_params()['sht_calculator'] == 'ducc'


def test_workspace_shorten():
    # OK read
    w = nmt.NmtWorkspace.from_file("test/benchmarks/bm_yc_yp_w02.fits")
    lmax = w.lmax
    larr = np.arange(lmax + 1)
    larr_long = np.arange(2 * lmax + 1)
    cls = 100. / (larr + 10.)
    cls_long = 100. / (larr_long + 10.)

    cls_c = w.couple_cell([cls, cls])
    cls_c_long = w.couple_cell([cls_long, cls_long])
    assert np.all(cls_c == cls_c_long)


def test_workspace_rebeam():
    # OK read
    w = nmt.NmtWorkspace.from_file("test/benchmarks/bm_yc_yp_w02.fits")
    lmax = w.lmax
    b = np.ones(lmax+1)*2.
    w.update_beams(b, b)  # All good
    b2 = np.ones(lmax//2+1)*2.  # Too short
    with pytest.raises(ValueError):
        w.update_beams(b, b2)
    b2 = 1.  # Not array
    with pytest.raises(ValueError):
        w.update_beams(b, b2)


def test_workspace_rebin():
    b4 = nmt.NmtBin.from_nside_linear(WT.nside, 4)
    # OK read
    w = nmt.NmtWorkspace.from_file("test/benchmarks/bm_yc_yp_w02.fits")
    w.update_bins(b4)
    assert (w.nbands == b4.get_n_bands())
    b4 = nmt.NmtBin.from_nside_linear(WT.nside//2, 4)
    with pytest.raises(ValueError):  # Wrong lmax
        w.update_bins(b4)

    # Uninitialised
    with pytest.raises(AttributeError):
        b4.bin = None
        w.update_bins(b4)


def test_workspace_io():
    with pytest.raises(AttributeError):  # Uninitialised
        w = nmt.NmtWorkspace.from_fields(WT.f0, WT.f0, WT.b)
        w.update_coupling_matrix(None)
    with pytest.raises(TypeError):  # Invalid writing
        w = nmt.NmtWorkspace()
        w.write_to("test/wspc.fits")

    # OK read
    w = nmt.NmtWorkspace.from_file("test/benchmarks/bm_yc_yp_w02.fits")
    assert w.lmax == 3*64-1
    w.get_coupling_matrix()  # Read mode coupling matrix
    # OK write
    w.write_to("test/wspc.fits")
    # ... and then read again
    w = nmt.NmtWorkspace.from_file("test/wspc.fits")
    assert w.lmax == 3*64-1
    os.system('rm -f test/wspc.fits')
    # Updating mode-coupling matrix
    # 1. Wrong update
    with pytest.raises(ValueError):  # Uninitialised
        mcm_new = np.identity(3)
        w.update_coupling_matrix(mcm_new)
    # 2. Right update
    mcm_new = np.identity(2*(w.lmax+1))
    w.update_coupling_matrix(mcm_new)
    # Retireve MCM and check it's correct
    mcm_back = w.get_coupling_matrix()
    assert (np.fabs(np.sum(np.diagonal(mcm_back)) -
                    2*(w.lmax+1)) <= 1E-16)
    with pytest.raises(OSError):  # Can't write on that file
        w.write_to("tests/wspc.fits")
    with pytest.raises(OSError):  # File doesn't exist
        w.read_from("none")


def test_workspace_bandpower_windows():
    # This tests the bandpower window functions returned by NaMaster
    # Compute MCMs
    w00 = nmt.NmtWorkspace.from_fields(WT.f0, WT.f0, WT.b)
    w02 = nmt.NmtWorkspace.from_fields(WT.f0, WT.f2, WT.b)
    w22 = nmt.NmtWorkspace.from_fields(WT.f2, WT.f2, WT.b)

    # Create some random theory power spectra
    larr = np.arange(3*WT.nside)
    cltt = (larr+1.)**-0.8
    clee = cltt.copy()
    clbb = 0.1*clee
    clte = np.sqrt(cltt)*0.01
    cltb = 0.1*clte
    cleb = 0.01*clbb

    # For each spin combination,  test that decouple-couple is the
    # same as bandpass-convolutions.
    def compare_bpw_convolution(cl_th, w):
        cl_dec_a = w.decouple_cell(w.couple_cell(cl_th))
        bpws = w.get_bandpower_windows()
        cl_dec_b = np.einsum('ijkl, kl', bpws, cl_th)
        assert (np.amax(np.fabs(cl_dec_a-cl_dec_b)) <= 1E-10)

    # 00
    compare_bpw_convolution(np.array([cltt]),  w00)
    compare_bpw_convolution(np.array([clte, cltb]),  w02)
    compare_bpw_convolution(np.array([clee, cleb, cleb, clbb]),  w22)


def test_lite_errors():
    f0 = nmt.NmtField(WT.msk, [WT.mps[0]], n_iter=0)
    fl = nmt.NmtField(WT.msk, [WT.mps[0]],
                      templates=[[WT.tmp[0]]], n_iter=0,
                      lite=True)
    with pytest.raises(ValueError):  # Needs spin
        nmt.NmtField(WT.msk, None)
    fe = nmt.NmtField(WT.msk, None, spin=0)

    with pytest.raises(ValueError):  # No deprojection bias
        nmt.deprojection_bias(f0, fl, np.zeros([1, 3*WT.nside]))
    with pytest.raises(ValueError):  # No deprojection bias
        nmt.uncorr_noise_deprojection_bias(fl, WT.mps[0])
    with pytest.raises(ValueError):  # No C_l without maps
        nmt.compute_coupled_cell(f0, fe)


def test_workspace_methods():
    # OK init
    w = nmt.NmtWorkspace.from_fields(WT.f0, WT.f0, WT.b)
    assert w.lmax == 3*64-1
    with pytest.raises(ValueError):  # Incompatible bandpowers
        w.compute_coupling_matrix(WT.f0, WT.f0, WT.b_doub)
    with pytest.raises(ValueError):  # Incompatible resolutions
        w.compute_coupling_matrix(WT.f0, WT.f0_half, WT.b)
    with pytest.raises(ValueError):  # Wrong fields for TEB
        w.compute_coupling_matrix(WT.f0, WT.f0, WT.b, is_teb=True)

    w.compute_coupling_matrix(WT.f0, WT.f0, WT.b)

    # Test couple_cell
    c = w.couple_cell(WT.n_good)
    assert c.shape == (1, w.lmax+1)
    with pytest.raises(ValueError):
        w.couple_cell(WT.n_bad)
    with pytest.raises(ValueError):
        w.couple_cell(WT.n_half)

    # Test decouple_cell
    c = w.decouple_cell(WT.n_good)
    assert c.shape == (1, WT.b.get_n_bands())
    with pytest.raises(ValueError):
        w.decouple_cell(WT.n_bad)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.n_half)
    c = w.decouple_cell(WT.n_good, cl_bias=WT.n_good,
                        cl_noise=WT.n_good)
    assert c.shape == (1, WT.b.bin.n_bands)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.n_good, cl_bias=WT.n_good,
                        cl_noise=WT.n_bad)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.n_good, cl_bias=WT.n_good,
                        cl_noise=WT.n_half)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.n_good, cl_bias=WT.n_bad,
                        cl_noise=WT.n_good)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.n_good, cl_bias=WT.n_half,
                        cl_noise=WT.n_good)


def test_workspace_full_master():
    # Test compute_full_master
    w = nmt.NmtWorkspace.from_fields(WT.f0, WT.f0, WT.b)

    c = nmt.compute_full_master(WT.f0, WT.f0, WT.b)
    assert c.shape == (1, WT.b.bin.n_bands)

    c = nmt.compute_full_master(WT.f0, WT.f0, WT.b,
                                cl_noise=WT.n_good,
                                cl_guess=WT.n_good)
    assert c.shape == (1, WT.b.bin.n_bands)
    with pytest.raises(SyntaxError):  # Incompatible bandpowers
        nmt.compute_full_master(WT.f0, WT.f0)
    with pytest.raises(ValueError):  # Incompatible bandpowers
        nmt.compute_full_master(WT.f0, WT.f0, WT.b_doub)
    with pytest.raises(ValueError):  # Incompatible resolutions
        nmt.compute_full_master(WT.f0, WT.f0_half, WT.b)
    # Passing correct input workspace
    w.compute_coupling_matrix(WT.f0, WT.f0, WT.b)
    # Computing from correct workspace
    c = nmt.compute_full_master(WT.f0, WT.f0, WT.b,
                                workspace=w)
    assert c.shape == (1, WT.b.bin.n_bands)
    with pytest.raises(ValueError):  # Inconsistent workspace
        nmt.compute_full_master(WT.f0_half, WT.f0_half,
                                WT.b_half, workspace=w)
    # Incorrect input spectra
    with pytest.raises(ValueError):
        nmt.compute_full_master(WT.f0, WT.f0, WT.b,
                                cl_noise=WT.n_bad)
    with pytest.raises(ValueError):
        nmt.compute_full_master(WT.f0, WT.f0, WT.b,
                                cl_guess=WT.n_bad)
    with pytest.raises(ValueError):
        nmt.compute_full_master(WT.f0, WT.f0, WT.b,
                                cl_noise=WT.n_half)
    with pytest.raises(ValueError):
        nmt.compute_full_master(WT.f0, WT.f0, WT.b,
                                cl_guess=WT.n_half)


def test_workspace_deprojection_bias():
    # Test deprojection_bias
    c = nmt.deprojection_bias(WT.f0, WT.f0, WT.n_good)
    assert c.shape == (1, WT.f0.ainfo.lmax+1)
    with pytest.raises(ValueError):
        nmt.deprojection_bias(WT.f0, WT.f0, WT.n_bad)
    with pytest.raises(ValueError):
        nmt.deprojection_bias(WT.f0, WT.f0, WT.n_half)
    with pytest.raises(ValueError):
        nmt.deprojection_bias(WT.f0, WT.f0_half, WT.n_good)


def test_workspace_uncorr_noise_deprojection_bias():
    # Test uncorr_noise_deprojection_bias
    # Smoke
    c = nmt.uncorr_noise_deprojection_bias(WT.f0, np.zeros(WT.npix))
    assert c.shape == (1, WT.f0.ainfo.lmax+1)

    # Errors
    with pytest.raises(ValueError):
        nmt.uncorr_noise_deprojection_bias(WT.f0, WT.n_good)

    # Actual test
    f = nmt.NmtField(WT.msk, [WT.mps[1], WT.mps[2]],
                     templates=[[WT.tmp[1], WT.tmp[2]]])
    sig2 = np.ones(WT.npix)
    c = nmt.uncorr_noise_deprojection_bias(f, sig2)
    b = np.loadtxt("test/benchmarks/bm_uncorr_noise_dp.txt",
                   unpack=True)
    assert np.all(np.fabs(c-b) <= 1E-5*np.fabs(b))


def test_workspace_compute_coupled_cell():
    # Test compute_coupled_cell
    c = nmt.compute_coupled_cell(WT.f0, WT.f0)
    assert c.shape == (1, WT.f0.ainfo.lmax+1)
    with pytest.raises(ValueError):  # Different resolutions
        nmt.compute_coupled_cell(WT.f0, WT.f0_half)


def test_fkp_normalization():
    # Create disc mask
    nside = 256
    npix = hp.nside2npix(nside)
    mask = np.zeros(npix)
    mask[hp.query_disc(nside, [1, 0, 0], np.radians(30))] = 1

    # Construct bandpower window functions
    f = nmt.NmtField(mask, None, spin=0)
    b = nmt.NmtBin.from_nside_linear(nside, nlb=10)
    w = nmt.NmtWorkspace.from_fields(f, f, b, normalization='FKP')
    bpw = w.get_bandpower_windows().squeeze()

    # Now construct them by hand from MCM
    mcm = w.get_coupling_matrix()
    mcm_binned = np.array([b.bin_cell(row) for row in mcm.T]).T
    # FKP normalisation
    w2 = np.mean(mask**2)
    bpw_r = mcm_binned/w2

    # Compare bandpowers
    assert np.all(np.fabs(bpw-bpw_r) < 1E-10)

    # Verify that a white power spectrum conserves amplitude
    nl = np.pi*np.ones([1, npix])
    nlc = w.decouple_cell(w.couple_cell(nl))
    nlc = nlc.squeeze()[b.get_effective_ells() < 2*nside]
    assert np.all(np.fabs(nlc/np.pi-1) < 1E-2)


def test_fkp_normalization_catalog():
    # Create random catalog
    nside = 256  # Just to guide the lmax
    nsrc = 100000
    phi = 2*np.pi*np.random.rand(nsrc)
    theta = np.arccos(-1+2*np.random.rand(nsrc))
    weight = np.ones(nsrc)+(-0.05 + 0.1*np.random.rand(nsrc))
    fval = np.random.randn(nsrc)
    lmax = 3*nside-1

    # Construct bandpower window functions
    f = nmt.NmtFieldCatalog([theta, phi], weight, fval, lmax)
    b = nmt.NmtBin.from_nside_linear(nside, nlb=100)
    w = nmt.NmtWorkspace.from_fields(f, f, b, normalization='FKP')
    bpw = w.get_bandpower_windows().squeeze()

    # Now construct them by hand from MCM
    mcm = w.get_coupling_matrix()
    mcm_binned = np.array([b.bin_cell(row) for row in mcm.T]).T
    # FKP normalisation
    w2 = np.sum(weight**2)/(4*np.pi)
    bpw_r = mcm_binned/w2

    # Compare bandpowers
    assert np.all(np.fabs(bpw-bpw_r) < 1E-10)


def test_fkp_normalization_errors():
    # Dummy fields and binning
    nside = 256
    npix = hp.nside2npix(nside)
    mask = np.zeros(npix)
    fm = nmt.NmtField(mask, None, spin=0)
    nsrc = 100000
    phi = 2*np.pi*np.random.rand(nsrc)
    theta = np.arccos(-1+2*np.random.rand(nsrc))
    weight = np.ones(nsrc)+(-0.05 + 0.1*np.random.rand(nsrc))
    fval = np.random.randn(nsrc)
    lmax = 3*nside-1
    fc = nmt.NmtFieldCatalog([theta, phi], weight, fval, lmax)
    fcb = nmt.NmtFieldCatalog([theta, phi], weight, fval, lmax)
    b = nmt.NmtBin.from_nside_linear(nside, nlb=100)

    # Wrong normalization type
    with pytest.raises(ValueError):
        nmt.NmtWorkspace.from_fields(fm, fm, b, normalization='FKPP')

    # Mixing catalog and map fields
    with pytest.raises(ValueError):
        nmt.NmtWorkspace.from_fields(fm, fc, b, normalization='FKP')

    # Two potentially different catalog fields
    with pytest.raises(ValueError):
        nmt.NmtWorkspace.from_fields(fc, fcb, b, normalization='FKP')


def test_general_mcm():
    # Create disc mask
    nside = 256
    nell = 3*nside
    npix = hp.nside2npix(nside)
    mask = np.zeros(npix)
    mask[hp.query_disc(nside, [1, 0, 0], np.radians(30))] = 1

    f0 = nmt.NmtField(mask, None, spin=0)
    f2 = nmt.NmtField(mask, None, spin=2)
    b = nmt.NmtBin.from_nside_linear(nside, nlb=10)
    w00 = nmt.NmtWorkspace.from_fields(f0, f0, b)
    w02 = nmt.NmtWorkspace.from_fields(f0, f2, b)
    w22 = nmt.NmtWorkspace.from_fields(f2, f2, b)

    mcm00 = w00.get_coupling_matrix()
    mcm02 = w02.get_coupling_matrix().reshape([nell, 2, nell, 2])
    mcm02 = mcm02[:, 0, :, 0]
    mcm22 = w22.get_coupling_matrix().reshape([nell, 4, nell, 4])
    mcmee_ee = mcm22[:, 0, :, 0]
    mcmee_bb = mcm22[:, 0, :, 3]
    mcm22 = mcmee_ee + mcmee_bb

    pclm = hp.anafast(mask)
    m00 = nmt.get_general_coupling_matrix(pclm, 0, 0, 0, 0)
    m02 = nmt.get_general_coupling_matrix(pclm, 0, 2, 0, 2)
    m22 = nmt.get_general_coupling_matrix(pclm, 2, 2, 2, 2)
    mee_ee = nmt.get_general_coupling_matrix(pclm, 2, 2, 2, 2, parity='even')
    mee_bb = nmt.get_general_coupling_matrix(pclm, 2, 2, 2, 2, parity='odd')

    assert np.amax(np.fabs(m00-mcm00)/np.amax(mcm00)) < 1E-10
    assert np.amax(np.fabs(m02-mcm02)/np.amax(mcm02)) < 1E-10
    assert np.amax(np.fabs(m22-mcm22)/np.amax(mcm22)) < 1E-10
    assert np.amax(np.fabs(mee_ee-mcmee_ee)/np.amax(mcmee_ee)) < 1E-10
    assert np.amax(np.fabs(mee_bb-mcmee_bb)/np.amax(mcmee_ee)) < 1E-10


def test_general_mcm_error():
    pclm = np.zeros(100)
    pclm[0] = 1.0

    # Only "all", "even" and "odd" allowed
    with pytest.raises(ValueError):
        nmt.get_general_coupling_matrix(pclm, 2, 2, 2, 2, parity='seven')


@pytest.mark.parametrize('spin1,spin2', [(0, 0), (0, 2), (2, 2)])
def test_deprojection_bias_direct_sum(spin1, spin2):
    # Compare with sums over all pairs of templates
    nside = 16
    lmax = 3*nside-1
    npix = hp.nside2npix(nside)
    rng = np.random.default_rng(1234)
    th, ph = hp.pix2ang(nside, np.arange(npix))
    masks = [np.clip(1.5-th, 0, 1), np.clip(1.7+0.2*np.sin(ph)-th, 0, 1)]
    f1, f2 = [nmt.NmtField(m, rng.normal(size=(2 if s else 1, npix)), spin=s,
                           templates=rng.normal(size=(n, 2 if s else 1, npix)),
                           n_iter=0)
              for m, s, n in zip(masks, [spin1, spin2], [2, 3])]
    clg = rng.uniform(size=(f1.nmaps, f2.nmaps, lmax+1))

    def filter_map(fa, fb, t, cl):
        # Multiply by mask, transform, multiply by C_l, transform back
        alm = nmt.utils.map2alm(t*fa.mask, fa.spin, fa.minfo, fa.ainfo,
                                n_iter=0)
        alm = np.array([sum(hp.almxfl(alm[i], cl[i, j])
                            for i in range(fa.nmaps))
                        for j in range(fb.nmaps)])
        return fb.mask*nmt.utils.alm2map(alm, fb.spin, fb.minfo, fb.ainfo)

    def pcl(alm1, alm2):
        return np.array([[hp.alm2cl(a, b) for b in alm2] for a in alm1])

    def sht(f, m):
        return nmt.utils.map2alm(m, f.spin, f.minfo, f.ainfo, n_iter=0)

    clb = np.zeros_like(clg)
    maps1 = [filter_map(f1, f2, t, clg) for t in f1.temp]
    maps2 = [filter_map(f2, f1, t, np.swapaxes(clg, 0, 1)) for t in f2.temp]
    prod = np.array([[np.sum(t*m)*4*np.pi/npix for m in maps2]
                     for t in f1.temp])
    for i in range(2):
        for j in range(2):
            clb -= f1.iM[i, j]*pcl(f1.alm_temp[i], sht(f2, maps1[j]))
    for i in range(3):
        for j in range(3):
            clb -= f2.iM[i, j]*pcl(sht(f1, maps2[j]), f2.alm_temp[i])
    coeff = f1.iM @ prod @ f2.iM
    for i in range(2):
        for j in range(3):
            clb += coeff[i, j]*pcl(f1.alm_temp[i], f2.alm_temp[j])
    clb = clb.reshape([-1, lmax+1])
    clb2 = nmt.deprojection_bias(f1, f2, clg.reshape([-1, lmax+1]), n_iter=0)
    assert np.amax(np.abs(clb-clb2)) < 1E-10*np.amax(np.abs(clb))


@pytest.mark.parametrize('lmax_mask', [12, 47])
def test_workspace_mask_bandlimit(tmp_path, lmax_mask):
    mask = np.ones(12*16**2)
    f = nmt.NmtField(mask, None, spin=2, lmax=31, lmax_mask=lmax_mask)
    b = nmt.NmtBin.from_lmax_linear(31, 5)
    w = nmt.NmtWorkspace.from_fields(f, f, b)
    fname = str(tmp_path / 'w.fits')
    w.write_to(fname)
    w2 = nmt.NmtWorkspace.from_file(fname)
    assert np.array_equal(w2.pcl_mask, w.pcl_mask)
    assert np.array_equal(w2.mcm, w.mcm)
    # An anisotropic weight with no actual anisotropy.
    fa = nmt.NmtField(mask, None, spin=2, lmax=31, lmax_mask=lmax_mask,
                      mask_22=mask, mask_12=0*mask)
    wa = nmt.NmtWorkspace.from_fields(fa, fa, b)
    assert np.allclose(wa.mcm, w.mcm, rtol=1E-13, atol=1E-15)


def test_master_bad_parameters():
    with pytest.raises(ValueError):
        nmt.get_master_coefficients(np.ones(16), 15, 0, 0, l_toeplitz=9)
    with pytest.raises(RuntimeError):
        nmt.NmtBin(ells=np.arange(-1, 4), bpws=np.zeros(5))


def test_master_toeplitz_limits():
    pcl = 1/(1.+np.arange(16))**2

    def xi(**kwargs):
        return nmt.get_master_coefficients(pcl, 15, 0, 0, **kwargs)['00']

    # Negative values of dl_band (including the default) are equivalent to 0
    assert np.array_equal(xi(l_toeplitz=9, l_exact=3),
                          xi(l_toeplitz=9, l_exact=3, dl_band=0))
    # No approximation if l_exact covers all multipoles
    assert np.array_equal(xi(l_toeplitz=9, l_exact=15), xi())
    with pytest.raises(ValueError):
        xi(l_toeplitz=16, l_exact=3)
