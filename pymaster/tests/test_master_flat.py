import pytest
import os
import numpy as np
import pymaster as nmt
import warnings
import sys
from .utils import read_flat_map


class WorkspaceTesterFlat(object):
    def __init__(self):
        # This is to avoid showing an ugly warning
        # that has nothing to do with pymaster
        if (sys.version_info > (3,  1)):
            warnings.simplefilter("ignore",  ResourceWarning)

        self.wcs, self.msk = read_flat_map("test/benchmarks/msk_flat.fits")
        (self.ny, self.nx) = self.msk.shape
        self.lx = np.radians(np.fabs(self.nx*self.wcs.wcs.cdelt[0]))
        self.ly = np.radians(np.fabs(self.ny*self.wcs.wcs.cdelt[1]))
        self.mps = np.array([read_flat_map("test/benchmarks/mps_flat.fits",
                                           i_map=i)[1] for i in range(3)])
        self.mps_s1 = np.array([read_flat_map("test/benchmarks/"
                                              "mps_sp1_flat.fits",
                                              i_map=i)[1] for i in range(3)])
        self.tmp = np.array([read_flat_map("test/benchmarks/tmp_flat.fits",
                                           i_map=i)[1] for i in range(3)])
        self.d_ell = 20
        self.lmax = 500.
        ledges = np.arange(int(self.lmax/self.d_ell)+1)*self.d_ell+2
        self.b = nmt.NmtBinFlat(ledges[:-1], ledges[1:])
        self.leff = self.b.get_effective_ells()
        self.f0 = nmt.NmtFieldFlat(self.lx, self.ly, self.msk,
                                   [self.mps[0]])
        self.f0_half = nmt.NmtFieldFlat(self.lx, self.ly,
                                        self.msk[:self.ny//2,
                                                 :self.nx//2],
                                        [self.mps[0,
                                                  :self.ny//2,
                                                  :self.nx//2]])
        ledges_half = ledges[:len(ledges)//2]
        self.b_half = nmt.NmtBinFlat(ledges_half[:-1],
                                     ledges_half[1:])

        dd = np.loadtxt("test/benchmarks/cls_lss.txt",
                        unpack=True)
        l, cltt, clee, clbb, clte, nltt, nlee, nlbb, nlte = dd
        self.ll = l[:]
        self.cltt = cltt[:]
        self.clee = clee[:]
        self.clbb = clbb[:]
        self.clte = clte[:]
        self.nltt = nltt[:]
        self.nlee = nlee[:]
        self.nlbb = nlbb[:]
        self.nlte = nlte[:]
        self.n_good = np.zeros([1, len(l)])
        self.n_bad = np.zeros([2, len(l)])
        self.nb_good = np.zeros([1, self.b.bin.n_bands])
        self.nb_bad = np.zeros([2, self.b.bin.n_bands])


WT = WorkspaceTesterFlat()


def test_lite_pure():
    f0 = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                          [WT.mps[0]])
    f2l = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                           [WT.mps[1], WT.mps[2]],
                           purify_b=True, lite=True)
    f2e = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                           None, purify_b=True,
                           lite=True, spin=2)
    nlth = np.array([WT.nlte, 0*WT.nlte])
    w = nmt.NmtWorkspaceFlat.from_fields(f0, f2e, WT.b)
    clb = w.couple_cell(WT.ll, nlth)
    cl = w.decouple_cell(nmt.compute_coupled_cell_flat(f0,
                                                       f2l,
                                                       WT.b),
                         cl_bias=clb)
    tl = np.loadtxt("test/benchmarks/bm_f_nc_yp_c02.txt",
                    unpack=True)[1:, :]
    assert (np.fabs(cl-tl) <=
            np.fmin(np.fabs(cl),
                    np.fabs(tl))*1E-5).all()


def test_lite_cont():
    f0 = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                          [WT.mps[0]],
                          templates=[[WT.tmp[0]]])
    tmps = [[WT.tmp[1], WT.tmp[2]]]
    f2 = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                          [WT.mps[1], WT.mps[2]],
                          templates=tmps)
    f2l = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                           [WT.mps[1], WT.mps[2]],
                           templates=tmps, lite=True)
    f2e = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                           None, lite=True, spin=2)
    clth = np.array([WT.clte, 0*WT.clte])
    nlth = np.array([WT.nlte, 0*WT.nlte])
    w = nmt.NmtWorkspaceFlat.from_fields(f0, f2e, WT.b)
    clb = w.couple_cell(WT.ll, nlth)
    dlb = nmt.deprojection_bias_flat(f0, f2,
                                     WT.b, WT.ll,
                                     clth+nlth)
    clb += dlb
    cl = w.decouple_cell(nmt.compute_coupled_cell_flat(f0,
                                                       f2l,
                                                       WT.b),
                         cl_bias=clb)
    tl = np.loadtxt("test/benchmarks/bm_f_yc_np_c02.txt",
                    unpack=True)[1:, :]
    tlb = np.loadtxt("test/benchmarks/bm_f_yc_np_cb02.txt",
                     unpack=True)[1:, :]
    assert (np.fabs(dlb-tlb) <=
            np.fmin(np.fabs(dlb),
                    np.fabs(tlb))*1E-5).all()
    assert (np.fabs(cl-tl) <=
            np.fmin(np.fabs(cl),
                    np.fabs(tl))*1E-5).all()


def test_spin1():
    prefix = "test/benchmarks/bm_f_sp1"
    f0 = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                          [WT.mps_s1[0]])
    f1 = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                          [WT.mps_s1[1], WT.mps_s1[2]],
                          spin=1)
    f = [f0, f1]

    for ip1 in range(2):
        for ip2 in range(ip1, 2):
            w = nmt.NmtWorkspaceFlat.from_fields(f[ip1], f[ip2], WT.b)
            cl = w.decouple_cell(nmt.compute_coupled_cell_flat(f[ip1],
                                                               f[ip2],
                                                               WT.b))[0]
            tl = np.loadtxt(prefix+'_c%d%d.txt' % (ip1, ip2),
                            unpack=True)[1]
            assert (np.fabs(cl-tl) <=
                    np.fmin(np.fabs(cl),
                            np.fabs(tl))*1E-5).all()


def mastest(wtemp, wpure, do_teb=False):
    prefix = "test/benchmarks/bm_f"
    if wtemp:
        prefix += "_yc"
        f0 = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                              [WT.mps[0]],
                              templates=[[WT.tmp[0]]])
        f2 = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                              [WT.mps[1], WT.mps[2]],
                              templates=[[WT.tmp[1],
                                          WT.tmp[2]]],
                              purify_b=wpure)
    else:
        prefix += "_nc"
        f0 = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
                              [WT.mps[0]])
        f2 = nmt.NmtFieldFlat(WT.lx, WT.ly, WT.msk,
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
            w = nmt.NmtWorkspaceFlat.from_fields(f[ip1], f[ip2], WT.b)
            clb = w.couple_cell(WT.ll, nlth)
            if wtemp:
                dlb = nmt.deprojection_bias_flat(f[ip1], f[ip2],
                                                 WT.b, WT.ll,
                                                 clth+nlth)
                tlb = np.loadtxt(prefix+'_cb%d%d.txt' % (2*ip1, 2*ip2),
                                 unpack=True)[1:, :]
                assert (np.fabs(dlb-tlb) <=
                        np.fmin(np.fabs(dlb),
                                np.fabs(tlb))*1E-5).all()
                clb += dlb
            cl = w.decouple_cell(nmt.compute_coupled_cell_flat(f[ip1],
                                                               f[ip2],
                                                               WT.b),
                                 cl_bias=clb)
            tl = np.loadtxt(prefix+'_c%d%d.txt' % (2*ip1, 2*ip2),
                            unpack=True)[1:, :]
            assert (np.fabs(cl-tl) <=
                    np.fmin(np.fabs(cl),
                            np.fabs(tl))*1E-5).all()

    # TEB
    if do_teb:
        clth = np.array([WT.cltt, WT.clte, 0*WT.clte, WT.clee,
                         0*WT.clee, 0*WT.clbb, WT.clbb])
        nlth = np.array([WT.nltt, WT.nlte, 0*WT.nlte, WT.nlee,
                         0*WT.nlee, 0*WT.nlbb, WT.nlbb])
        w = nmt.NmtWorkspaceFlat.from_fields(f[0], f[1], WT.b,
                                             is_teb=True)
        c00 = nmt.compute_coupled_cell_flat(f[0], f[0], WT.b)
        c02 = nmt.compute_coupled_cell_flat(f[0], f[1], WT.b)
        c22 = nmt.compute_coupled_cell_flat(f[1], f[1], WT.b)
        cl = np.array([c00[0], c02[0], c02[1], c22[0],
                       c22[1], c22[2], c22[3]])
        t00 = np.loadtxt(prefix+'_c00.txt', unpack=True)[1:, :]
        t02 = np.loadtxt(prefix+'_c02.txt', unpack=True)[1:, :]
        t22 = np.loadtxt(prefix+'_c22.txt', unpack=True)[1:, :]
        tl = np.array([t00[0], t02[0], t02[1], t22[0],
                       t22[1], t22[2], t22[3]])
        cl = w.decouple_cell(cl, cl_bias=w.couple_cell(WT.ll, nlth))
        assert (np.fabs(cl-tl) <=
                np.fmin(np.fabs(cl),
                        np.fabs(tl))*1E-5).all()


@pytest.mark.parametrize('wtemp,wpure,do_teb',
                         [(False, False, True),
                          (False, True, True),
                          (False, False, False),
                          (True, False, False),
                          (False, True, False),
                          (True, True, False)])
def test_workspace_flat_master_teb_np(wtemp, wpure, do_teb):
    mastest(wtemp, wpure, do_teb=do_teb)


def test_workspace_flat_io():
    w = nmt.NmtWorkspaceFlat()
    with pytest.raises(RuntimeError):  # Invalid writing
        w.write_to("test/wspc.fits")
    w.read_from("test/benchmarks/bm_f_yc_yp_w02.fits")  # OK read
    assert WT.msk.shape == (w.wsp.fs.ny, w.wsp.fs.nx)

    # Write and read again
    w.write_to("test/wspc.fits")
    w = nmt.NmtWorkspaceFlat.from_file(
        "test/benchmarks/bm_f_yc_yp_w02.fits")  # OK read
    assert WT.msk.shape == (w.wsp.fs.ny, w.wsp.fs.nx)
    os.system('rm -f test/wspc.fits')

    with pytest.raises(OSError):  # Can't write on that file
        w.write_to("tests/wspc.fits")
    with pytest.raises(OSError):  # File doesn't exist
        w.read_from("none")


def test_workspace_flat_methods():
    w = nmt.NmtWorkspaceFlat.from_fields(WT.f0, WT.f0,
                                         WT.b)  # OK init
    assert WT.msk.shape == (w.wsp.fs.ny, w.wsp.fs.nx)
    with pytest.raises(RuntimeError):  # Incompatible resolutions
        w.compute_coupling_matrix(WT.f0, WT.f0_half, WT.b)
    with pytest.raises(RuntimeError):  # Wrong fields for TEB
        w.compute_coupling_matrix(WT.f0, WT.f0, WT.b, is_teb=True)

    w.compute_coupling_matrix(WT.f0, WT.f0, WT.b)

    # Test couple_cell
    c = w.couple_cell(WT.ll, WT.n_good)
    assert c.shape == (1, WT.b.bin.n_bands)
    with pytest.raises(ValueError):
        w.couple_cell(WT.ll, WT.n_bad)
    with pytest.raises(ValueError):
        w.couple_cell(WT.ll, WT.n_good[:, :len(WT.ll)//2])

    # Test decouple_cell
    c = w.decouple_cell(WT.nb_good, WT.nb_good, WT.nb_good)
    assert c.shape == (1, WT.b.bin.n_bands)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.nb_bad)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.n_good)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.nb_good, cl_bias=WT.nb_bad)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.nb_good, cl_bias=WT.n_good)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.nb_good, cl_noise=WT.nb_bad)
    with pytest.raises(ValueError):
        w.decouple_cell(WT.nb_good, cl_noise=WT.n_good)


def test_workspace_flat_full_master():
    w = nmt.NmtWorkspaceFlat.from_fields(WT.f0, WT.f0, WT.b)
    w_half = nmt.NmtWorkspaceFlat.from_fields(
        WT.f0_half, WT.f0_half, WT.b_half)

    c = nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b)
    assert c.shape == (1, WT.b.bin.n_bands)

    c = nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b,
                                     ells_guess=np.arange(1000),
                                     cl_guess=np.zeros([1, 1000]))
    assert c.shape == (1, WT.b.bin.n_bands)

    with pytest.raises(ValueError):  # Incompatible resolutions
        nmt.compute_full_master_flat(WT.f0, WT.f0_half, WT.b)
    c = nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b_half)
    # Passing correct input workspace
    # Computing from correct wsp
    c = nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b,
                                     workspace=w)
    assert c.shape == (1, WT.b.bin.n_bands)
    with pytest.raises(RuntimeError):  # Incompatible bandpowers
        nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b_half,
                                     workspace=w)
    with pytest.raises(RuntimeError):  # Incompatible workspace
        nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b,
                                     workspace=w_half)
    # Incorrect input spectra
    with pytest.raises(ValueError):
        nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b,
                                     cl_noise=WT.nb_bad, workspace=w)
    with pytest.raises(ValueError):
        nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b,
                                     cl_noise=WT.n_good, workspace=w)
    with pytest.raises(ValueError):  # Non ell-values
        nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b,
                                     cl_noise=WT.nb_good,
                                     cl_guess=WT.n_good, workspace=w)
    with pytest.raises(ValueError):  # Wrong cl_guess
        nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b,
                                     cl_noise=WT.nb_good,
                                     cl_guess=WT.n_bad,
                                     ells_guess=WT.ll, workspace=w)
    with pytest.raises(ValueError):  # Wrong cl_guess
        nmt.compute_full_master_flat(WT.f0, WT.f0, WT.b,
                                     cl_noise=WT.nb_good,
                                     cl_guess=WT.nb_good,
                                     ells_guess=WT.ll, workspace=w)


def test_workspace_flat_deprojection_bias():
    # Test derojection_bias_flat
    c = nmt.deprojection_bias_flat(WT.f0, WT.f0, WT.b,
                                   WT.ll, WT.n_good)
    assert c.shape == (1, WT.b.bin.n_bands)
    with pytest.raises(ValueError):  # Wrong cl_guess
        nmt.deprojection_bias_flat(WT.f0, WT.f0, WT.b,
                                   WT.ll, WT.n_bad)
    with pytest.raises(ValueError):  # Wrong cl_guess
        nmt.deprojection_bias_flat(WT.f0, WT.f0, WT.b,
                                   WT.ll, WT.nb_good)
    with pytest.raises(RuntimeError):  # Incompatible resolutions
        nmt.deprojection_bias_flat(WT.f0, WT.f0_half,
                                   WT.b, WT.ll, WT.n_good)


def test_workspace_flat_compute_coupled_cell():
    # Test compute_coupled_cell_flat
    c = nmt.compute_coupled_cell_flat(WT.f0, WT.f0, WT.b)
    assert c.shape == (1, WT.b.bin.n_bands)
    with pytest.raises(ValueError):  # Different resolutions
        nmt.compute_coupled_cell_flat(WT.f0, WT.f0_half, WT.b)


def _direct_mcm_flat(mask1, mask2, lx, ly, spins, pures, beam2, i1, n1,
                     i2, n2):
    # Direct sum over all pairs of wavevectors, binned according to the band
    # indices i1 (for the first one) and i2. The masks must be products of
    # functions of x and y, so their power spectra are symmetric.
    ny, nx = mask1.shape
    kx, ky, k = _get_k_flat(nx, ny, lx, ly)
    phi = np.arctan2(ky, kx)
    iy, ix = [i.flatten() for i in np.mgrid[:ny, :nx]]
    pcl = np.real(np.fft.fft2(mask1)*np.conj(np.fft.fft2(mask2)))/(nx*ny)**2
    pcl = pcl[(iy[:, None]-iy) % ny, (ix[:, None]-ix) % nx]*beam2

    def coupling(spin, pure):
        # Coupling between polarizations p1 and p2
        if spin == 0:
            return np.ones([1, 1, nx*ny, nx*ny])
        dphi = spin*(phi[:, None]-phi)
        c = np.array([[np.cos(dphi), -np.sin(dphi)],
                      [np.sin(dphi), np.cos(dphi)]])
        for p in range(2):
            if pure[p]:
                with np.errstate(divide='ignore', invalid='ignore'):
                    kr = (k/k[:, None])**2
                kr[k == 0] = (k == 0)
                c[p, p] = kr
                c[p, 1-p] = 0
        return c

    m = np.einsum('abij,cdij,ij->acbdij', coupling(spins[0], pures[0]),
                  coupling(spins[1], pures[1]), pcl)
    b1 = (i1 == np.arange(n1)[:, None]).astype(float)
    b1 /= np.maximum(np.sum(b1, axis=1), 1)[:, None]
    b2 = (i2 == np.arange(n2)[:, None]).astype(float)
    m = np.transpose(b1 @ m @ b2.T, [4, 0, 1, 5, 2, 3])
    return m.reshape([n1*m.shape[1]*m.shape[2], -1])


def _get_k_flat(nx, ny, lx, ly):
    iy, ix = [i.flatten() for i in np.mgrid[:ny, :nx]]
    ky = np.where(2*iy <= ny, iy, iy-ny)*(2*np.pi/ly)
    kx = np.where(2*ix <= nx, ix, ix-nx)*(2*np.pi/lx)
    return kx, ky, np.sqrt(kx**2+ky**2)


@pytest.mark.parametrize('spins,pures',
                         [((0, 0), (0, 0)), ((0, 2), (0, 0)), ((1, 0), (0, 0)),
                          ((0, 2), (0, 2)), ((2, 2), (0, 0)), ((1, 3), (0, 0)),
                          ((2, 2), (1, 2)), ((2, 2), (3, 0)), ((3, 2), (0, 3)),
                          ((2, 2), (3, 3))])
@pytest.mark.parametrize('lmin,cut_x', [(0, [1., -1.]), (50, [-60., 60.])])
def test_workspace_flat_direct_sum(spins, pures, lmin, cut_x):
    # Compare with a direct sum over all pairs of pixels.
    # pures: 1 -> purify E, 2 -> purify B, 3 -> both
    nx, ny = 12, 9
    lx, ly = np.radians(10.), np.radians(8.)
    x = (np.arange(nx)+0.5)/nx
    y = (np.arange(ny)+0.5)/ny
    mask1 = np.outer(np.sin(np.pi*y), x*(1-x)**2)
    mask2 = np.outer(y*(1-y), np.sin(np.pi*x)**2)
    pures = [(p & 1, p >> 1) for p in pures]
    # Linear beam, so the interpolation is exact
    ls = np.arange(2000.)
    f0, f1, f2 = [nmt.NmtFieldFlat(lx, ly, m, np.ones([2 if s else 1, ny, nx]),
                                   spin=s, beam=[ls, 1-ls/3000],
                                   purify_e=bool(p[0]), purify_b=bool(p[1]))
                  for m, s, p in [(mask1, 0, (0, 0)),
                                  (mask1, spins[0], pures[0]),
                                  (mask2, spins[1], pures[1])]]
    edges = np.arange(lmin, 260, 50.)
    b = nmt.NmtBinFlat(edges[:-1], edges[1:])
    nb = len(edges)-1

    kx, _, k = _get_k_flat(nx, ny, lx, ly)
    i2 = np.digitize(k, edges)-1
    i1 = np.where((kx >= cut_x[0]) & (kx <= cut_x[1]), -1, i2)

    def direct(spins, pures, i2, n2):
        return _direct_mcm_flat(mask1, mask2, lx, ly, spins, pures,
                                (1-k/3000)**2, i1, nb, i2, n2)

    w = nmt.NmtWorkspaceFlat.from_fields(f1, f2, b, ell_cut_x=cut_x)
    nc = w.wsp.ncls
    # Both wavevectors binned
    mcm = nmt.nmtlib.wsp_flat_get_mcm(w.wsp, 0, 0, (nc*nb)**2)
    mcm_d = direct(spins, pures, i2, nb).flatten()
    assert np.amax(np.abs(mcm-mcm_d)) < 1E-11*np.amax(np.abs(mcm_d))
    # Second wavevector in rings
    n_ell = w.wsp.fs.n_ell
    mcm = nmt.nmtlib.wsp_flat_get_mcm(w.wsp, 1, 0, nc**2*nb*n_ell)
    mcm_d = direct(spins, pures, (k*w.wsp.fs.i_dell).astype(int),
                   n_ell).flatten()
    assert np.amax(np.abs(mcm-mcm_d)) < 1E-11*np.amax(np.abs(mcm_d))

    # All spectra at the same time
    if spins[1] == 2:
        w = nmt.NmtWorkspaceFlat.from_fields(f0, f2, b, is_teb=True,
                                             ell_cut_x=cut_x)
        mcm = nmt.nmtlib.wsp_flat_get_mcm(w.wsp, 0, 0, (7*nb)**2)
        mcm_d = np.zeros([nb, 7, nb, 7])
        for i0, nc, sp in [(0, 1, (0, 0)), (1, 2, (0, 2)), (3, 4, (2, 2))]:
            mcm_d[:, i0:i0+nc, :, i0:i0+nc] = direct(
                sp, (pures[1], pures[1]), i2, nb).reshape([nb, nc, nb, nc])
        assert (np.amax(np.abs(mcm-mcm_d.flatten())) <
                1E-11*np.amax(np.abs(mcm_d)))
