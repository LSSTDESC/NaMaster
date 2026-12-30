import weakref
import numpy as np
import healpy as hp
from pymaster import nmtlib as lib
import pymaster.utils as ut
import pymaster.master as mt
from pymaster import (compute_coupled_cell, NmtBin, NmtWorkspace,
                      NmtFieldCatalog)
import warnings


def _get_mask_prod_alm(f1, f2, n_iter=None, lmax=None):
    # If we have catalog and map, make sure catalog goes
    # first
    fa, fb = (f1, f2) if _is_mask_catalog(f1) else (f2, f1)

    # Check they have the same lmax_mask
    if not f1.is_compatible(f2, strict=False):
        raise ValueError("Fields have incompatible pixelizations.")

    # Check which case we are dealing with
    if _is_mask_catalog(fa):
        if _is_mask_catalog(fb):
            option = 'cat_cat'
        else:
            option = 'cat_map'
    else:
        option = 'map_map'

    if option == 'map_map':
        minfo = fa.minfo
        if fa.is_compatible(fb):
            mask_p = fa.get_mask()*fb.get_mask()
        else:
            mask_a = fa.get_mask()
            if minfo.is_healpix and fb.minfo.is_healpix:
                mask_b = hp.ud_grade(fb.get_mask(), nside_out=minfo.nside)
            else:
                wlm_b = fb.get_mask_alms()
                mask_b = ut.alm2map(np.array([wlm_b]), 0,
                                    minfo, fb.ainfo_mask).squeeze()
            mask_p = mask_a * mask_b
    else:
        # The first field is a catalog
        mask_a, nside_a = fa.get_catalog_mask_map()
        minfo = ut.NmtMapInfo(None, [len(mask_a)])
        if option == 'cat_map':
            if fb.minfo.is_healpix:
                mask_b = hp.ud_grade(fb.get_mask(), nside_out=nside_a)
            else:  # Need to reproject CAR into healpix
                wlm_b = fb.get_mask_alms()
                mask_b = ut.alm2map(np.array([wlm_b]), 0, minfo,
                                    fb.ainfo_mask).squeeze()
            mask_p = mask_a * mask_b
        else:  # cat-cat
            auto = fa is fb
            if auto:
                mask_b, nside_b = mask_a, nside_a
            else:
                mask_b, nside_b = fb.get_catalog_mask_map()
            assert nside_a == nside_b
            mask_p = mask_a * mask_b
            if auto:  # Subtract self-pair contribution
                mask2_a, nside2_a = fa.get_catalog_mask_squared_map()
                assert nside_a == nside2_a
                mask_p -= mask2_a
    if n_iter is None:
        n_iter = fa.n_iter_mask
    ainfo = fa.ainfo_mask if lmax is None else ut.NmtAlmInfo(lmax)
    mask_p_alm = ut.map2alm(np.array([mask_p]), 0,
                            minfo, ainfo,
                            n_iter=n_iter)[0]
    return mask_p_alm, minfo


def _same_mask(f1, f2):
    """ Returns ``True`` if two fields have the same mask. Catalog-based
    fields are only the same as themselves.
    """
    if f1 is f2:
        return True
    if (_is_catalog(f1) or _is_catalog(f2) or
            not f1.is_compatible(f2) or
            f1.ainfo_mask.lmax != f2.ainfo_mask.lmax):
        return False
    m1, m2 = f1.get_mask(), f2.get_mask()
    # Most different masks can be told apart quickly
    return (np.array_equal(m1[::1009], m2[::1009]) and
            np.array_equal(m1, m2))


class NmtMaskProducts(object):
    """ :obj:`NmtMaskProducts` objects calculate and store the spherical
    harmonic transforms of products of the masks of different fields, and
    the power spectra of these products. These determine the coupling
    coefficients of Gaussian covariances, and transforming them is by far
    the slowest step to obtain them.

    The covariance matrix of many power spectra only involves a few
    different mask products, so it can be calculated much faster if the same
    :obj:`NmtMaskProducts` object is used for all of its blocks, via the
    ``mask_products`` argument of
    :meth:`NmtCovarianceWorkspace.from_fields`. Fields with identical masks
    are recognised automatically.

    .. note::
        The harmonic coefficients of all products are kept in memory
        for as long as this object exists (about
        :math:`8\\ell_{\\rm max}^2` bytes for each), as well as one field for
        each different mask.

    Args:
        n_iter (:obj:`int`): Number of iterations when computing the
            :math:`a_{\\ell m}` s of the mask products. If ``None``, the
            ``n_iter_mask`` of the fields is used. Setting this to 0 is much
            faster (by a factor of 7 compared to 3 iterations), and the
            effect on the covariance is usually far below the accuracy of
            the approximations used to calculate it: for binary or apodized
            masks and ``nside>=256`` relative changes are typically about
            :math:`10^{-5}` or less, except for the much smaller terms from
            the mixing of E and B modes, which are less accurate. Errors
            are larger for masks with pixel-scale noise.
        lmax (:obj:`int`): Maximum multipole of the mask products. If
            ``None``, the maximum multipole of the masks of the fields is
            used. Smaller values are faster and use less memory, but neglect
            the power of the mask products on smaller scales. This is
            useful for smooth masks if :math:`\\ell_{\\rm max}` is large,
            but the accuracy should be checked. It is best used with
            ``n_iter=0``, since iterations are less accurate if there is
            power on smaller scales.
    """
    def __init__(self, n_iter=None, lmax=None):
        if (n_iter is not None) and (n_iter < 0):
            raise ValueError("`n_iter` can't be negative")
        if (lmax is not None) and (lmax < 0):
            raise ValueError("`lmax` can't be negative")
        self.n_iter = n_iter
        self.lmax = lmax
        self._masks = []  # One field for each different mask
        self._mask_index = weakref.WeakKeyDictionary()
        self._prod_index = {}
        self._alms = []
        self._pcls = {}

    def __getstate__(self):
        # The weak references can't be stored. Fields will be recognised
        # from their masks if needed.
        state = self.__dict__.copy()
        del state['_mask_index']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._mask_index = weakref.WeakKeyDictionary()

    def _get_lmax(self, field):
        lmax = field.ainfo_mask.lmax
        return lmax if self.lmax is None else min(self.lmax, lmax)

    def _is_symmetric(self, f1, f2):
        # Whether the product of masks is independent of their order
        is_cat = [_is_mask_catalog(f) for f in [f1, f2]]
        if is_cat[0] != is_cat[1]:  # Always done with the catalog first
            return True
        return ((all(is_cat) or f1.is_compatible(f2)) and
                (self.n_iter is not None or
                 f1.n_iter_mask == f2.n_iter_mask))

    def _get_mask_index(self, field):
        index = self._mask_index.get(field)
        if index is None:
            for index, f in enumerate(self._masks):
                if (_same_mask(f, field) and
                        (self.n_iter is not None or
                         f.n_iter_mask == field.n_iter_mask)):
                    break
            else:
                index = len(self._masks)
                self._masks.append(field)
            self._mask_index[field] = index
        return index

    def _get_prod_index(self, f1, f2):
        pair = self._get_mask_index(f1), self._get_mask_index(f2)
        if pair not in self._prod_index:
            alm, _ = _get_mask_prod_alm(f1, f2, self.n_iter,
                                        self._get_lmax(f1))
            self._alms.append(alm)
            self._prod_index[pair] = len(self._alms)-1
            if self._is_symmetric(f1, f2):
                self._prod_index[pair[::-1]] = len(self._alms)-1
        return self._prod_index[pair]

    def get_alm(self, f1, f2):
        """ Returns the harmonic coefficients of the product of the masks
        of two fields.

        Args:
            f1 (:class:`~pymaster.field.NmtField`): First field.
            f2 (:class:`~pymaster.field.NmtField`): Second field.

        Returns:
            (`array`): Spherical harmonic coefficients.
        """
        return self._alms[self._get_prod_index(f1, f2)]

    def get_pcl(self, f1, f2, f3, f4):
        """ Returns the cross-power spectrum of the product of the masks of
        ``f1`` and ``f2``, and the product of those of ``f3`` and ``f4``.

        Args:
            f1 (:class:`~pymaster.field.NmtField`): First field of the
                first product.
            f2 (:class:`~pymaster.field.NmtField`): Second field of the
                first product.
            f3 (:class:`~pymaster.field.NmtField`): First field of the
                second product.
            f4 (:class:`~pymaster.field.NmtField`): Second field of the
                second product.

        Returns:
            (`array`): Power spectrum.
        """
        if not all(f1.is_compatible(f, strict=False) for f in [f2, f3, f4]):
            raise ValueError("Fields have incompatible pixelizations.")
        i1 = self._get_prod_index(f1, f2)
        i2 = self._get_prod_index(f3, f4)
        key = (min(i1, i2), max(i1, i2))
        if key not in self._pcls:
            self._pcls[key] = ut._alm2cl(self._alms[i1], self._alms[i2],
                                         self._get_lmax(f1))
        return self._pcls[key]


class _NmtCovIdxHandler(object):
    _xi_comb = {(0, 0, 0, 0): [(0, 0), (0, 0)],
                (0, 0, 0, 2): [(0, 0), (0, 0)],
                (0, 0, 2, 0): [(0, 0), (0, 0)],
                (0, 0, 2, 2): [(0, 0), (0, 0)],
                (0, 2, 0, 0): [(0, 0), (0, 0)],
                (0, 2, 0, 2): [(0, 2), (0, 0)],
                (0, 2, 2, 0): [(0, 0), (0, 2)],
                (0, 2, 2, 2): [(0, 2), (0, 2)],
                (2, 0, 0, 0): [(0, 0), (0, 0)],
                (2, 0, 0, 2): [(0, 0), (0, 2)],
                (2, 0, 2, 0): [(0, 2), (0, 0)],
                (2, 0, 2, 2): [(0, 2), (0, 2)],
                (2, 2, 0, 0): [(0, 0), (0, 0)],
                (2, 2, 0, 2): [(0, 2), (0, 2)],
                (2, 2, 2, 0): [(0, 2), (0, 2)],
                (2, 2, 2, 2): [(2, 2), (2, 2)]}
    _icoup_spin2 = ['+', '--', '-+', 'Z',
                    '-+', '+', 'Z', '-+',
                    '--', 'Z', '+', '--',
                    'Z', '--', '-+', '+']

    def _coupling_index_signal(self, nma, nmb,
                               ia1, ib1, ia2, ib2):
        if nma == 1:
            if nmb == 1:  # TT,TT
                return '0'
            else:  # TX,TY
                if ib1 == ib2:  # TE,TE or TB,TB
                    return '0'
                else:
                    return 'Z'
        else:
            if nmb == 1:  # XT,YT
                if ia1 == ia2:  # ET,ET or BT,BT
                    return '0'
                else:
                    return 'Z'
            else:  # XY,WZ
                iclp = ib2+2*ia2+4*(ib1+2*ia1)
                return self._icoup_spin2[iclp]

    def _coupling_index_noise(self, nma, nmb, ia, ib):
        if nma != nmb:
            return 'Z'
        if nma == 1:
            return '0'
        return ['+', '-+', '--', '+'][ib+2*ia]

    def _pair_xi_index(self, ind1, ind2):
        xi = None
        sign = 1
        if (ind1, ind2) == ('0', '0'):
            xi = '00'
        elif (ind1, ind2) in [('0', '+'), ('+', '0')]:
            xi = '0s'
        elif (ind1, ind2) == ('+', '+'):
            xi = 'pp'
        elif (ind1, ind2) in [('-+', '-+'), ('--', '--')]:
            xi = 'mm'
            sign = -1
        elif (ind1, ind2) in [('-+', '--'), ('--', '-+')]:
            xi = 'mm'
        return sign, xi

    def _get_covar_terms_NN(self, ia, ib, ic, id, wick0):
        if wick0:
            ind1 = self._coupling_index_noise(
                self.nmaps[0], self.nmaps[2], ia, ic)
            ind2 = self._coupling_index_noise(
                self.nmaps[1], self.nmaps[3], ib, id)
        else:
            ind1 = self._coupling_index_noise(
                self.nmaps[0], self.nmaps[3], ia, id)
            ind2 = self._coupling_index_noise(
                self.nmaps[1], self.nmaps[2], ib, ic)
        sign, xi = self._pair_xi_index(ind1, ind2)
        return xi, sign

    def _get_covar_terms_SN(self, ia, ib, ic, id,
                            wick0, is_NS=False):
        indices = []
        xis = []
        signs = []
        if is_NS:
            iA, iB = ib, ia
            nmpA, nmpB = self.nmaps[1], self.nmaps[0]
        else:
            iA, iB = ia, ib
            nmpA, nmpB = self.nmaps[0], self.nmaps[1]
        if wick0:
            nmpx, nmpy = self.nmaps[2], self.nmaps[3]
            ix, iy = ic, id
        else:
            nmpx, nmpy = self.nmaps[3], self.nmaps[2]
            ix, iy = id, ic
        for iA2 in range(nmpA):
            for ix2 in range(nmpx):
                ind1 = self._coupling_index_signal(
                    nmpA, nmpx, iA, ix, iA2, ix2)
                ind2 = self._coupling_index_noise(
                    nmpB, nmpy, iB, iy)
                sign, xi = self._pair_xi_index(ind1, ind2)
                if xi is not None:
                    indices.append(ix2+nmpx*iA2)
                    xis.append(xi)
                    signs.append(sign)
        indices = np.array(indices, dtype=int)
        signs = np.array(signs)
        return indices, xis, signs

    def _get_covar_terms_SS(self,
                            ia, ib, ic, id, wick0):
        indices = []
        xis = []
        signs = []
        for ia2 in range(self.nmaps[0]):
            for ib2 in range(self.nmaps[1]):
                for ic2 in range(self.nmaps[2]):
                    for id2 in range(self.nmaps[3]):
                        if wick0:
                            ind1 = self._coupling_index_signal(
                                self.nmaps[0], self.nmaps[2],
                                ia, ic, ia2, ic2)
                            ind2 = self._coupling_index_signal(
                                self.nmaps[1], self.nmaps[3],
                                ib, id, ib2, id2)
                        else:
                            ind1 = self._coupling_index_signal(
                                self.nmaps[0], self.nmaps[3],
                                ia, id, ia2, id2)
                            ind2 = self._coupling_index_signal(
                                self.nmaps[1], self.nmaps[2],
                                ib, ic, ib2, ic2)
                        sign, xi = self._pair_xi_index(ind1, ind2)
                        if xi is not None:
                            if wick0:
                                indices.append([ic2+self.nmaps[2]*ia2,
                                                id2+self.nmaps[3]*ib2])
                            else:
                                indices.append([id2+self.nmaps[3]*ia2,
                                                ic2+self.nmaps[2]*ib2])
                            xis.append(xi)
                            signs.append(sign)
        indices = np.array(indices, dtype=int)
        signs = np.array(signs)
        return indices, xis, signs

    def __init__(self, sa1, sa2, sb1, sb2):
        self.spins = (sa1, sa2, sb1, sb2)
        self.nmaps = [2 if s > 0 else 1 for s in self.spins]
        if not (set(self.spins) <= set((0, 2))):
            raise ValueError("Covariance matrix estimation is only "
                             "implemented for spin-0 and spin-2 fields.")
        # List of spin combinations for which MASTER coefficients
        # are needed
        self.xi_sp_combs = self._xi_comb.get(self.spins)

        # Precalculate all combinations needed
        # for the signal-signal covariance
        self.info_SS_1122 = []
        self.info_SS_1221 = []
        self.info_SN_1122 = []
        self.info_SN_1221 = []
        self.info_NS_1122 = []
        self.info_NS_1221 = []
        self.info_NN_1122 = []
        self.info_NN_1221 = []
        for ia in range(self.nmaps[0]):
            for ib in range(self.nmaps[1]):
                inf1122_SS = []
                inf1221_SS = []
                inf1122_SN = []
                inf1221_SN = []
                inf1122_NS = []
                inf1221_NS = []
                inf1122_NN = []
                inf1221_NN = []
                for ic in range(self.nmaps[2]):
                    for id in range(self.nmaps[3]):
                        # SS
                        ids, xs, sgns = self._get_covar_terms_SS(
                            ia, ib, ic, id, wick0=True)
                        inf1122_SS.append([ids, sgns, xs])
                        ids, xs, sgns = self._get_covar_terms_SS(
                            ia, ib, ic, id, wick0=False)
                        inf1221_SS.append([ids, sgns, xs])
                        # SN
                        ids, xs, sgns = self._get_covar_terms_SN(
                            ia, ib, ic, id, wick0=True, is_NS=False)
                        inf1122_SN.append([ids, sgns, xs])
                        ids, xs, sgns = self._get_covar_terms_SN(
                            ia, ib, ic, id, wick0=False, is_NS=False)
                        inf1221_SN.append([ids, sgns, xs])
                        # NS
                        ids, xs, sgns = self._get_covar_terms_SN(
                            ia, ib, ic, id, wick0=True, is_NS=True)
                        inf1122_NS.append([ids, sgns, xs])
                        ids, xs, sgns = self._get_covar_terms_SN(
                            ia, ib, ic, id, wick0=False, is_NS=True)
                        inf1221_NS.append([ids, sgns, xs])
                        # NN
                        xi, sgn = self._get_covar_terms_NN(
                            ia, ib, ic, id, wick0=True)
                        inf1122_NN.append([sgn, xi])
                        xi, sgn = self._get_covar_terms_NN(
                            ia, ib, ic, id, wick0=False)
                        inf1221_NN.append([sgn, xi])
                self.info_SS_1122.append(inf1122_SS)
                self.info_SS_1221.append(inf1221_SS)
                self.info_SN_1122.append(inf1122_SN)
                self.info_SN_1221.append(inf1221_SN)
                self.info_NS_1122.append(inf1122_NS)
                self.info_NS_1221.append(inf1221_NS)
                self.info_NN_1122.append(inf1122_NN)
                self.info_NN_1221.append(inf1221_NN)


def _sqz(d, k, i):
    x = d.get(k)
    if x is not None:
        if k == '00':
            assert x.ndim == 3
            return x[i]
        else:
            assert x.ndim == 4
            return x[0][i]
    return None


def _bin_both_sides(xi, cl1, cl2, bins1, bins2):
    """ Bins ``cl1[i, l1]*xi[l1, l2]*cl2[j, l2]`` over ``l1`` and ``l2``
    for all ``i`` and ``j``. The output has shape
    ``(len(cl1), nbands1, len(cl2), nbands2)``.
    """
    half = np.zeros([bins1.get_n_bands(), len(cl1), xi.shape[1]])
    for b, hb in enumerate(half):
        ls = bins1.get_ell_list(b)
        ws = bins1.get_weight_list(b)*bins1.get_fell_list(b)
        np.dot(cl1[:, ls]*ws, xi[ls], out=hb)
    half = np.transpose(half, axes=[1, 0, 2])
    out = np.zeros([len(cl1), bins1.get_n_bands(),
                    len(cl2), bins2.get_n_bands()])
    for b in range(bins2.get_n_bands()):
        ls = bins2.get_ell_list(b)
        ws = bins2.get_weight_list(b)*bins2.get_fell_list(b)
        out[:, :, :, b] = np.dot(half[:, :, ls], (cl2[:, ls]*ws).T)
    return out


def _get_band_weights(bins, lmax):
    """ Returns the band index of each multipole (-1 if none), and its
    total weight. Returns ``None`` if any multipole is in several bands.
    """
    band = np.full(lmax+1, -1, dtype=np.int32)
    weight = np.zeros(lmax+1)
    for b in range(bins.get_n_bands()):
        ls = bins.get_ell_list(b)
        if np.any(band[ls] >= 0) or len(np.unique(ls)) != len(ls):
            return None
        band[ls] = b
        weight[ls] = bins.get_weight_list(b)*bins.get_fell_list(b)
    return band, weight


def _binned_wigner_d(s1, s2, theta, cls, nband, band):
    """ Returns the sums over the multipoles of each band of ``cls`` times
    the Wigner functions with spins ``s1`` and ``s2`` at angle ``theta``, and
    those with ``s1`` and ``-s2`` at ``pi-theta``. The output has shape
    ``(len(cls), nband, 2, len(theta))``.
    """
    return lib.binned_wigner_d(
        int(s1), int(s2), theta, cls, int(nband), band,
        int(2*len(cls)*nband*len(theta))).reshape([len(cls), nband, 2, -1])


def _get_covar_functions(cls, theta, bands):
    """ Returns a dictionary with the binned sums of power spectra times
    Wigner functions for each pair of spins used by covariances, at
    ``theta`` followed by ``pi-theta``. For each of them, this is a list with
    one array for each binning, with shape ``(len(cl), nband, 2*len(theta))``.
    """
    funcs = {}
    for (s1, s2), cl in cls.items():
        plus = [_binned_wigner_d(s1, s2, theta, c, nb, band)
                for c, (nb, band, _) in zip(cl, bands)]
        if s2 == 0:
            funcs[s1, s2] = plus
        else:
            minus = [_binned_wigner_d(s1, -s2, theta, c, nb, band)
                     for c, (nb, band, _) in zip(cl, bands)]
            # Those at pi-theta have the opposite sign of s2
            funcs[2, 2] = [np.stack([p[:, :, 0], m[:, :, 1]], axis=2)
                           for p, m in zip(plus, minus)]
            funcs[2, -2] = [np.stack([m[:, :, 0], p[:, :, 1]], axis=2)
                            for p, m in zip(plus, minus)]
    return {s: [f.reshape([*f.shape[:2], -1]) for f in fs]
            for s, fs in funcs.items()}


# Approximate memory used for functions of angle by _bin_covar_terms
_MAX_BYTES_THETA = 2**28


def _bin_covar_terms(terms, lmax, nba, nbb, band_a, band_b):
    """ Calculates the sum over terms of
    ``coeff[a, b, i, j]*xi[l1, l2]*(clf[i, l1]*clg[j, l2] +
    clf[i, l2]*clg[j, l1])/2``, binned over ``l1`` and ``l2``, without
    calculating ``xi`` explicitly.

    All ``xi`` are integrals over angle of the product of the correlation
    function of the masks and two Wigner functions for each of ``l1`` and
    ``l2``. Hence, the Wigner functions can be binned (separately for ``l1``
    and ``l2``) before multiplying and integrating them. The integrand is a
    polynomial, so Gauss-Legendre integration is exact.

    Args:
        terms: list of ``(pcl_mask, clf, clg, coeffs)``, where ``coeffs`` is
            a dictionary with keys ``'00'``, ``'0s'``, ``'pp'``, ``'mm'``.
        lmax: maximum multipole.
        nba, nbb: number of bands for ``l1`` and ``l2``.
        band_a, band_b: result of :meth:`_get_band_weights` for ``l1`` and
            ``l2``.

    Returns:
        Array with shape ``(ncls_a, ncls_b, nba, nbb)``.
    """
    same_bins = band_a is band_b
    bands = [(nba, *band_a)] if same_bins else [(nba, *band_a),
                                                (nbb, *band_b)]

    # Write everything in terms of products of a single Wigner function for
    # each l. 'pp' and 'mm' are half the sum and difference of the ones with
    # spins (2,2) and (2,-2).
    pcls = []
    rows = {}  # Power spectra needed for each (s1, |s2|)
    todo = {}  # Coefficients for each (i_pcl, spins, rows of f, rows of g)

    def add_rows(spins, cl):
        # Index of each power spectrum in the ones for these spins
        lst = rows.setdefault((spins[0], abs(spins[1])), [])
        ids = []
        for c in cl:
            for i, c2 in enumerate(lst):
                if np.array_equal(c, c2):
                    break
            else:
                i = len(lst)
                lst.append(c)
            ids.append(i)
        return ids

    for pcl, clf, clg, coeffs in terms:
        for ip, p in enumerate(pcls):
            if p is pcl or np.array_equal(p, pcl):
                break
        else:
            ip = len(pcls)
            pcls.append(pcl)
        spin_coeffs = {}
        if '00' in coeffs:
            spin_coeffs[0, 0] = coeffs['00']
        if '0s' in coeffs:
            spin_coeffs[2, 0] = coeffs['0s']
        cp, cm = coeffs.get('pp'), coeffs.get('mm')
        if (cp is not None) or (cm is not None):
            cp = 0 if cp is None else cp
            cm = 0 if cm is None else cm
            spin_coeffs[2, 2] = 0.5*(cp+cm)
            spin_coeffs[2, -2] = 0.5*(cp-cm)
        for spins, coeff in spin_coeffs.items():
            # Keep only power spectra that contribute
            nonzero = np.any(coeff != 0, axis=(0, 1))
            nonzero = (nonzero & np.any(clf != 0, axis=1)[:, None] &
                       np.any(clg != 0, axis=1)[None, :])
            i_f = np.nonzero(np.any(nonzero, axis=1))[0]
            i_g = np.nonzero(np.any(nonzero, axis=0))[0]
            if len(i_f) == 0:
                continue
            coeff = coeff[:, :, i_f][:, :, :, i_g]
            # Add up terms for the same power spectra
            r_f, inv_f = np.unique(add_rows(spins, clf[i_f]),
                                   return_inverse=True)
            r_g, inv_g = np.unique(add_rows(spins, clg[i_g]),
                                   return_inverse=True)
            coeff = np.einsum('abij,ik,jl->abkl', coeff,
                              np.eye(len(r_f))[inv_f], np.eye(len(r_g))[inv_g])
            key = (ip, spins, tuple(r_f), tuple(r_g))
            if key in todo:
                todo[key] = todo[key]+coeff
            elif (ip, spins, key[3], key[2]) in todo:
                key = (ip, spins, key[3], key[2])
                todo[key] = todo[key]+np.transpose(coeff, (0, 1, 3, 2))
            else:
                todo[key] = coeff

    ncls_a, ncls_b = next(iter(terms[0][3].values())).shape[:2]
    covar = np.zeros([ncls_a, ncls_b, nba, nbb])
    if len(todo) == 0:
        return covar

    todo = [(i_pcl, spins, coeff, np.array(i_f), np.array(i_g))
            for (i_pcl, spins, i_f, i_g), coeff in todo.items()]
    ls = np.arange(len(pcls[0]))
    pcls = np.array(pcls)*(2*ls+1)/(4*np.pi)
    # Power spectra times weights for each binning
    rows = {spins: [np.array(cl)*weight for _, _, weight in bands]
            for spins, cl in rows.items()}
    # Matrices integrated over angle for each term: f(l1)*g(l2) and, if it's
    # not the transpose of that, g(l1)*f(l2).
    sums = [[0, 0] for _ in todo]

    # Highest degree of the integrand is 2*lmax+lmax_mask, but mask multipoles
    # above 2*lmax don't contribute.
    pcls = pcls[:, :2*lmax+1]
    ntheta = (2*lmax+pcls.shape[1]-1)//2+1
    nhalf = (ntheta+1)//2
    thetas = ut.ducc0.misc.GL_thetas(ntheta)[:nhalf]
    weights = ut.ducc0.misc.GL_weights(ntheta, 1)[:nhalf]/(4*np.pi)
    if ntheta % 2:  # theta=pi/2 is included twice
        weights[-1] *= 0.5
    no_band = np.zeros(pcls.shape[1], dtype=np.int32)
    # Split into chunks of angles to limit memory use
    nfunc = len(pcls) + sum((2 if s2 else 1)*len(cl)*nb
                            for (_, s2), cls in rows.items()
                            for cl, (nb, _, _) in zip(cls, bands))
    nchunk = max(64, _MAX_BYTES_THETA//(16*nfunc))
    for i0 in range(0, nhalf, nchunk):
        chunk = slice(i0, i0+nchunk)
        theta = thetas[chunk]
        xi = _binned_wigner_d(0, 0, theta, pcls, 1, no_band)*weights[chunk]
        xi = xi.reshape([len(pcls), -1])
        # Shape [icl, band, theta]
        funcs = _get_covar_functions(rows, theta, bands)
        for tot, (i_pcl, spins, _, i_f, i_g) in zip(sums, todo):
            func_a, func_b = funcs[spins][0], funcs[spins][-1]
            nth = 2*len(theta)
            tot[0] += np.dot(
                (func_a[i_f]*xi[i_pcl]).reshape([-1, nth]),
                func_b[i_g].reshape([-1, nth]).T)
            if not same_bins:
                tot[1] += np.dot(
                    (func_a[i_g]*xi[i_pcl]).reshape([-1, nth]),
                    func_b[i_f].reshape([-1, nth]).T)

    for tot, (_, _, coeff, i_f, i_g) in zip(sums, todo):
        fg = tot[0].reshape([len(i_f), nba, len(i_g), nbb])
        covar += 0.5*np.einsum('abij,ipjq->abpq', coeff, fg)
        if same_bins:
            covar += 0.5*np.einsum('abij,iqjp->abpq', coeff, fg)
        else:
            gf = tot[1].reshape([len(i_g), nba, len(i_f), nbb])
            covar += 0.5*np.einsum('abij,jpiq->abpq', coeff, gf)
    return covar


class NmtCovarianceWorkspace(object):
    """ :obj:`NmtCovarianceWorkspace` objects are used to compute and
    store the coupling coefficients needed to calculate the Gaussian
    covariance matrix of angular power spectra under the approximations
    described in in `Garcia-Garcia et al. 2019
    <https://arxiv.org/abs/1906.11765>`_ (see also
    `Efstathiou et al. 2003 <https://arxiv.org/abs/astro-ph/0307515>`_,
    and `Couchot et al. 2016 <https://arxiv.org/abs/1609.09730>`_).

    :obj:`NmtCovarianceWorkspace` objects may be constructed from a set
    of :obj:`~pymaster.field.NmtField` objects, describing the masks
    of the fields being correlated, or may be read from a file.
    We recommend using the class methods :meth:`from_fields` and
    :meth:`from_file` to create new :obj:`NmtCovarianceWorkspace` objects,
    rather than using the main constructor.

    Args:
        fla1 (:class:`~pymaster.field.NmtField`): First field contributing
            to the first power spectrum whose covariance you want to
            compute.
        fla2 (:class:`~pymaster.field.NmtField`): Second field contributing
            to the first power spectrum whose covariance you want to
            compute.
        flb1 (:class:`~pymaster.field.NmtField`): As ``fla1`` for the
            second power spectrum. If ``None``, it will be set to
            ``fla1``.
        flb2 (:class:`~pymaster.field.NmtField`): As ``fla2`` for the
            second power spectrum. If ``None``, it will be set to
            ``fla2``.
        l_toeplitz (:obj:`int`): If a positive number, the Toeplitz
            approximation described in `Louis et al. 2020
            <https://arxiv.org/abs/2010.14344>`_ will be used.
            In that case, this quantity corresponds to
            :math:`\\ell_{\\rm toeplitz}` in Fig. 3 of that paper.
        l_exact (:obj:`int`): If ``l_toeplitz>0``, it corresponds to
            :math:`\\ell_{\\rm exact}` in Fig. 3 of the paper.
            Ignored if ``l_toeplitz<=0``.
        dl_band (:obj:`int`): If ``l_toeplitz>0``, this quantity
            corresponds to :math:`\\Delta \\ell_{\\rm band}` in Fig.
            3 of the paper. Ignored if ``l_toeplitz<=0``.
        fname (:obj:`str`): Input file name. If not `None`, the values of
            all input fields will be ignored, and all mode-coupling
            coefficients will be read from file.
        mask_products (:class:`NmtMaskProducts`): Object used to calculate
            the transforms of mask products. Use the same one to calculate
            many covariances for fields that share some masks much faster.
    """
    def __init__(self, fla1, fla2, flb1=None, flb2=None,
                 l_toeplitz=-1, l_exact=-1,
                 dl_band=-1, fname=None, mask_products=None):
        if (fname is not None):
            self._read_from(fname)
            self._post_init()
            return

        if flb1 is None:
            flb1 = fla1
        if flb2 is None:
            flb2 = fla2

        self.spin_a1 = fla1.spin
        self.spin_a2 = fla2.spin
        self.spin_b1 = flb1.spin
        self.spin_b2 = flb2.spin
        self.lmax = fla1.ainfo.lmax
        self.lmax_mask = fla1.ainfo_mask.lmax
        self.l_toeplitz = l_toeplitz
        self.l_exact = l_exact
        self.dl_band = dl_band

        self._post_init()
        self._compute_coupling_coefficients(fla1, fla2, flb1, flb2,
                                            mask_products=mask_products)

    def _set_mask_pcls(self, name, pcl_1122=None, pcl_1221=None):
        self._mask_pcls[name] = [pcl_1122, pcl_1221]
        self._xis.pop(name, None)

    def _get_xis(self, name):
        """ Returns matrices of coupling coefficients. They are only
        calculated when needed for the first time.
        """
        if name not in self._xis:
            pcls = self._mask_pcls[name]
            self._xis[name] = self._get_covariance_xis(
                pcl_1122=pcls[0], pcl_1221=pcls[1])
            # Changes would be ignored when these aren't used
            for xis in self._xis[name]:
                for xi in xis.values():
                    if xi is not None:
                        xi.flags.writeable = False
        return self._xis[name]

    @property
    def xiSS(self):
        """ Signal-signal coupling coefficients."""
        return self._get_xis('SS')

    @property
    def xiSN(self):
        """ Signal-noise coupling coefficients."""
        return self._get_xis('SN')

    @property
    def xiNS(self):
        """ Noise-signal coupling coefficients."""
        return self._get_xis('NS')

    @property
    def xiNN(self):
        """ Noise-noise coupling coefficients."""
        return self._get_xis('NN')

    def _post_init(self):
        self._idxh = _NmtCovIdxHandler(self.spin_a1, self.spin_a2,
                                       self.spin_b1, self.spin_b2)
        self.nclsa = self._idxh.nmaps[0] * self._idxh.nmaps[1]
        self.nclsb = self._idxh.nmaps[2] * self._idxh.nmaps[3]

    def _get_covariance_xis(self, *, pcl_1122=None, pcl_1221=None):
        has_1122 = pcl_1122 is not None
        has_1221 = pcl_1221 is not None

        sp_comb = self._idxh.xi_sp_combs
        if sp_comb is None:
            raise ValueError("Invalid combination of spins: "
                             f"({self.spin_a1}, {self.spin_a2},"
                             f"{self.spin_b1}, {self.spin_b2})")
        xi_eq = sp_comb[0] == sp_comb[1]
        i_1122, i_1221 = -1, -1
        if has_1122:
            i_1122 = 0
            if has_1221:
                i_1221 = 1
        elif has_1221:
            i_1221 = 0

        # Compute all MASTER coefficients needed for the covariance matrix
        xis = [{k: None for k in ['00', '0s', 'pp', 'mm']} for _ in range(2)]
        if not (has_1122 or has_1221):
            return xis
        if xi_eq:  # Both 1122 and 1221 require the same MASTER coefficients
            pcls = []
            if has_1122:
                pcls.append(pcl_1122)
            if has_1221:
                pcls.append(pcl_1221)
            pcls = np.array(pcls)
            d = mt.get_master_coefficients(
                pcls, self.lmax, sp_comb[0][0], sp_comb[0][1],
                is_teb=False, pure_any=False,
                l_toeplitz=self.l_toeplitz, l_exact=self.l_exact,
                dl_band=self.dl_band)
            if has_1122:
                xis[0] = {k: _sqz(d, k, i_1122)
                          for k in ['00', '0s', 'pp', 'mm']}
            if has_1221:
                xis[1] = {k: _sqz(d, k, i_1221)
                          for k in ['00', '0s', 'pp', 'mm']}
        else:  # Different coefficients needed for 1122 and 1221
            if has_1122:
                d = mt.get_master_coefficients(
                    pcl_1122[None, :], self.lmax, sp_comb[0][0], sp_comb[0][1],
                    is_teb=False, pure_any=False,
                    l_toeplitz=self.l_toeplitz, l_exact=self.l_exact,
                    dl_band=self.dl_band)
                xis[0] = {k: _sqz(d, k, 0) for k in ['00', '0s', 'pp', 'mm']}
            if has_1221:
                d = mt.get_master_coefficients(
                    pcl_1221[None, :], self.lmax, sp_comb[1][0], sp_comb[1][1],
                    is_teb=False, pure_any=False,
                    l_toeplitz=self.l_toeplitz, l_exact=self.l_exact,
                    dl_band=self.dl_band)
                xis[1] = {k: _sqz(d, k, 0) for k in ['00', '0s', 'pp', 'mm']}

        return xis

    @classmethod
    def from_fields(cls, fla1, fla2, flb1=None, flb2=None, *,
                    l_toeplitz=-1, l_exact=-1, dl_band=-1,
                    mask_products=None):
        """ Creates an :obj:`NmtCovarianceWorkspace` object containing the
        mode-coupling coefficients of the Gaussian covariance
        between the power spectra of two pairs of
        :class:`~pymaster.field.NmtField` objects (``fla1``, ``fla2``,
        ``flb1``, and ``flb2``). Note that you can reuse this
        workspace for the covariance of power spectra between any
        pairs of fields as long as the fields have the same masks
        as those passed to this function, and as long as the binning
        schemes used are also the same.

        Args:
            fla1 (:class:`~pymaster.field.NmtField`): First field contributing
                to the first power spectrum whose covariance you want to
                compute.
            fla2 (:class:`~pymaster.field.NmtField`): Second field contributing
                to the first power spectrum whose covariance you want to
                compute.
            flb1 (:class:`~pymaster.field.NmtField`): As ``fla1`` for the
                second power spectrum. If ``None``, it will be set to
                ``fla1``.
            flb2 (:class:`~pymaster.field.NmtField`): As ``fla2`` for the
                second power spectrum. If ``None``, it will be set to
                ``fla2``.
            l_toeplitz (:obj:`int`): If a positive number, the Toeplitz
                approximation described in `Louis et al. 2020
                <https://arxiv.org/abs/2010.14344>`_ will be used.
                In that case, this quantity corresponds to
                :math:`\\ell_{\\rm toeplitz}` in Fig. 3 of that paper.
            l_exact (:obj:`int`): If ``l_toeplitz>0``, it corresponds to
                :math:`\\ell_{\\rm exact}` in Fig. 3 of the paper.
                Ignored if ``l_toeplitz<=0``.
            dl_band (:obj:`int`): If ``l_toeplitz>0``, this quantity
                corresponds to :math:`\\Delta \\ell_{\\rm band}` in Fig.
                3 of the paper. Ignored if ``l_toeplitz<=0``.
            mask_products (:class:`NmtMaskProducts`): Object used to
                calculate the transforms of mask products. Use the same one
                to calculate many covariances for fields that share some
                masks much faster.
        """
        return cls(fla1=fla1, fla2=fla2, flb1=flb1, flb2=flb2,
                   l_toeplitz=l_toeplitz, l_exact=l_exact, dl_band=dl_band,
                   mask_products=mask_products)

    @classmethod
    def from_file(cls, fname):
        """ Creates an :obj:`NmtCovarianceWorkspace` object from the
        mode-coupling coefficients stored in a FITS file.
        See :meth:`write_to`.

        Args:
            fname (:obj:`str`): Input file name."""
        return cls(None, None, fname=fname)

    def _read_from(self, fname):
        """ Reads the contents of an :obj:`NmtCovarianceWorkspace`
        object from a FITS file.

        Args:
            fname (:obj:`str`): Input file name."""
        import fitsio as fts

        f = fts.FITS(fname)
        h = f['CWSP_PRIMARY'].read_header()
        self.lmax = h['LMAX']
        self.lmax_mask = h['LMAX_MASK'] if 'LMAX_MASK' in h else self.lmax
        self.spin_a1 = h.get('SPIN_A1', 0)
        self.spin_a2 = h.get('SPIN_A2', 0)
        self.spin_b1 = h.get('SPIN_B1', 0)
        self.spin_b2 = h.get('SPIN_B2', 0)
        self.l_toeplitz = h['L_TOEPLITZ'] if 'L_TOEPLITZ' in h else -1
        self.l_exact = h['L_EXACT'] if 'L_EXACT' in h else -1
        self.dl_band = h['DL_BAND'] if 'DL_BAND' in h else -1
        self.has_SN = np.array([False, False])
        self.has_NS = np.array([False, False])
        self.has_NN = np.array([False, False])

        self._mask_pcls = {}  # Only the matrices are stored
        self._xis = {name: [{}, {}] for name in ['SS', 'SN', 'NS', 'NN']}

        for xilist, xiname in zip([self.xiSS, self.xiSN, self.xiNS, self.xiNN],
                                  ['', 'SN', 'NS', 'NN']):
            for n1, n2 in zip(['00', '0s', 'pp', 'mm'],
                              ['00', '02', '22P', '22M']):
                for i, wick in enumerate(['1122', '1221']):
                    name = 'XI'+xiname+n2+'_'+wick
                    xilist[i][n1] = None
                    if name in f:
                        xi = f[name].read()
                        if xi.shape != (self.lmax+1, self.lmax+1):
                            raise ValueError(
                                f"{name} shape "
                                "does not match expected dimensions")
                        xilist[i][n1] = xi
        f.close()
        self.has_SN = [np.any([self.xiSN[i][k] is not None
                               for k in ['00', '0s', 'pp', 'mm']])
                       for i in range(2)]
        self.has_SN = np.array(self.has_SN)
        self.has_NS = [np.any([self.xiNS[i][k] is not None
                               for k in ['00', '0s', 'pp', 'mm']])
                       for i in range(2)]
        self.has_NS = np.array(self.has_NS)
        self.has_NN = [np.any([self.xiNN[i][k] is not None
                               for k in ['00', '0s', 'pp', 'mm']])
                       for i in range(2)]
        self.has_NN = np.array(self.has_NN)

    def _compute_coupling_coefficients(self, fla1, fla2, flb1, flb2,
                                       mask_products=None):
        """ Computes coupling coefficients of the Gaussian covariance
        between the power spectra of two pairs of
        :class:`~pymaster.field.NmtField` objects (``fla1``, ``fla2``,
        ``flb1``, and ``flb2``). Note that you can reuse this
        workspace for the covariance of power spectra between any
        pairs of fields as long as the fields have the same masks
        as those passed to this function, and as long as the binning
        schemes used are also the same.

        Args:
            fla1 (:class:`~pymaster.field.NmtField`): First field contributing
                to the first power spectrum whose covariance you want to
                compute.
            fla2 (:class:`~pymaster.field.NmtField`): Second field contributing
                to the first power spectrum whose covariance you want to
                compute.
            flb1 (:class:`~pymaster.field.NmtField`): As ``fla1`` for the
                second power spectrum.
            flb2 (:class:`~pymaster.field.NmtField`): As ``fla2`` for the
                second power spectrum.
            mask_products (:class:`NmtMaskProducts`): Object used to
                calculate the transforms of mask products.
        """
        self._mask_pcls = {name: [None, None]
                           for name in ['SS', 'SN', 'NS', 'NN']}
        self._xis = {}
        self.has_SN = np.array([False, False])
        self.has_NS = np.array([False, False])
        self.has_NN = np.array([False, False])
        if np.any([fla1.anisotropic_mask, fla2.anisotropic_mask,
                   flb1.anisotropic_mask, flb2.anisotropic_mask]):
            raise NotImplementedError("Covariance matrix estimation not "
                                      "implemented for anisotropic weights.")

        lmax = fla1.ainfo.lmax
        lmax_mask = fla1.ainfo_mask.lmax
        self.lmax = lmax
        self.lmax_mask = lmax_mask
        ut._toeplitz_sanity(self.l_toeplitz, self.l_exact, self.dl_band,
                            lmax, fla1, flb1)

        if mask_products is None:
            mask_products = NmtMaskProducts()
        self._set_mask_pcls(
            'SS',
            pcl_1122=mask_products.get_pcl(fla1, flb1, fla2, flb2),
            pcl_1221=mask_products.get_pcl(fla1, flb2, fla2, flb1))

        # Compute coupling coefficients for catalog-based field combinations
        is_catalog_any = (_is_catalog(fla1) or _is_catalog(fla2) or
                          _is_catalog(flb1) or _is_catalog(flb2))
        if not is_catalog_any:
            return
        s11_lm = mask_products.get_alm(fla1, flb1)
        s22_lm = mask_products.get_alm(fla2, flb2)
        s12_lm = mask_products.get_alm(fla1, flb2)
        s21_lm = mask_products.get_alm(fla2, flb1)

        has_1122_NS = has_1221_NS = has_1122_SN = has_1221_SN = False
        has_1122_NN = has_1221_NN = False
        pcl_mask_N11_S22 = None
        pcl_mask_N12_S21 = None
        pcl_mask_S11_N22 = None
        pcl_mask_S12_N21 = None
        pcl_mask_N11_N22 = None
        pcl_mask_N12_N21 = None

        lmx = mask_products._get_lmax(fla1)

        def get_variance_alm(field):
            lmax_f = field.ainfo_mask.lmax
            return hp.resize_alm(field.get_catalog_variance_alm(),
                                 lmax_f, lmax_f, lmx, lmx)

        n11_lm = None
        n22_lm = None

        if ((fla1 is flb1) or (fla1 is flb2)) and _is_catalog(fla1):
            n11_lm = get_variance_alm(fla1)
        if ((fla2 is flb1) or (fla2 is flb2)) and _is_catalog(fla2):
            if (n11_lm is not None) and (fla2 is fla1):
                n22_lm = n11_lm
            else:
                n22_lm = get_variance_alm(fla2)

        # Here's some horrible combinatorics
        if fla1 is flb1 and _is_catalog(fla1) and _is_catalog(flb1):
            has_1122_NS = True
            # Calculate pcl_mask_N11_S22
            pcl_mask_N11_S22 = hp.alm2cl(n11_lm, s22_lm, lmax=lmx)
            if fla2 is flb2 and _is_catalog(fla2) and _is_catalog(flb2):
                has_1122_NN = True
                # Calculate pcl_mask_N11_N22
                pcl_mask_N11_N22 = hp.alm2cl(n11_lm, n22_lm, lmax=lmx)
                if fla1 is fla2 and not fla1.is_clustering:
                    # Correct the four-point cumulant
                    prefac = 1/(4*np.pi)
                    corr_noise = prefac * np.sum(
                        (np.sum(fla1.field**2,
                                axis=0)/fla1.nmaps)**2
                        )
                    pcl_mask_N11_N22 = pcl_mask_N11_N22 - corr_noise
        if fla2 is flb2 and _is_catalog(fla2) and _is_catalog(flb2):
            has_1122_SN = True
            # Calculate pcl_mask_S11_N22
            pcl_mask_S11_N22 = hp.alm2cl(s11_lm, n22_lm)
        if fla1 is flb2 and _is_catalog(fla1) and _is_catalog(flb2):
            has_1221_NS = True
            # Calculate pcl_mask_N12_S21
            pcl_mask_N12_S21 = hp.alm2cl(n11_lm, s21_lm, lmax=lmx)
            if fla2 is flb1 and _is_catalog(fla2) and _is_catalog(flb1):
                has_1221_NN = True
                # Calcuate pcl_mask_N12_N21
                pcl_mask_N12_N21 = hp.alm2cl(n11_lm, n22_lm, lmax=lmx)
                if fla1 is fla2 and not fla1.is_clustering:
                    # Correct the four-point cumulant
                    prefac = 1/(4*np.pi)
                    corr_noise = prefac * np.sum(
                        (np.sum(fla1.field**2,
                                axis=0)/fla1.nmaps)**2
                        )
                    pcl_mask_N12_N21 = pcl_mask_N12_N21 - corr_noise
        if fla2 is flb1 and _is_catalog(fla2) and _is_catalog(flb1):
            has_1221_SN = True
            # Calculate pcl_mask_S12_N21
            pcl_mask_S12_N21 = hp.alm2cl(s12_lm, n22_lm)

        self.has_NS = np.array([has_1122_NS, has_1221_NS])
        self.has_SN = np.array([has_1122_SN, has_1221_SN])
        self.has_NN = np.array([has_1122_NN, has_1221_NN])

        # TODO: we are not taking advantage of cases
        # when fla1=fla2 or flb1=flb2
        if self.has_NS.any():
            self._set_mask_pcls(
                'NS', pcl_1122=pcl_mask_N11_S22, pcl_1221=pcl_mask_N12_S21)
        if self.has_SN.any():
            self._set_mask_pcls(
                'SN', pcl_1122=pcl_mask_S11_N22, pcl_1221=pcl_mask_S12_N21)
        if self.has_NN.any():
            self._set_mask_pcls(
                'NN', pcl_1122=pcl_mask_N11_N22, pcl_1221=pcl_mask_N12_N21)

    def write_to(self, fname):
        """ Writes the contents of an :obj:`NmtCovarianceWorkspace`
        object to a FITS file.

        Args:
            fname (:obj:`str`): Output file name."""
        import fitsio as fts

        # Write header with global information
        f = fts.FITS(fname, 'rw', clobber=True)
        h = {'LMAX': self.lmax,
             'LMAX_MASK': self.lmax_mask,
             'SPIN_A1': self.spin_a1,
             'SPIN_A2': self.spin_a2,
             'SPIN_B1': self.spin_b1,
             'SPIN_B2': self.spin_b2,
             'L_TOEPLITZ': self.l_toeplitz,
             'L_EXACT': self.l_exact,
             'DL_BAND': self.dl_band}
        f.write(np.ones((1, 1)), header=h, extname='CWSP_PRIMARY')

        def write_xi(w, prefix):
            # This function writes the coupling coefficients of a
            # workspace to a FITS HDU.
            if w is None:
                return
            for n1, n2 in zip(['00', '0s', 'pp', 'mm'],
                              ['00', '02', '22P', '22M']):
                for i, wick in enumerate(['1122', '1221']):
                    xi = w[i][n1]
                    if xi is not None:
                        f.write(xi.reshape((self.lmax+1, self.lmax+1)),
                                extname=f'XI{prefix + n2}_{wick}')

        # Write the coupling coefficients of all workspaces to the FITS file
        write_xi(self.xiSS, '')
        write_xi(self.xiSN, 'SN')
        write_xi(self.xiNS, 'NS')
        write_xi(self.xiNN, 'NN')

        f.close()

    def gaussian_covariance(self, cla1b1, cla1b2, cla2b1, cla2b2,
                            wa, wb=None, coupled=False):
        """ Computes the Gaussian covariance matrix for power spectra
        using the information precomputed in this
        :class:`NmtCovarianceWorkspace` object). Let us call the four
        fields used to initialise this workspace `a1`, `a2`, `b1`, and
        `b2`, corresponding to the two pairs of fields whose power
        spectra we want the covariance of. These power spectra should
        have been computed using two
        :class:`~pymaster.workspaces.NmtWorkspace` objects, ``wa`` and
        ``wb``, which must be passed as arguments of this method (the
        power spectrum for fields `a1` and `a2` was computed with ``wa``,
        and that of `b1` and `b2` with ``wb``). Using the same notation,
        ``clXnYm`` should be a prediction for the power spectrum between
        fields `Xn` and `Ym`. These predicted input power spectra should
        be defined for all multipoles :math:`\\ell` up to the
        :math:`\\ell_{\\rm max}` with which all fields were constructed.

        .. note::
            Note that, as suggested in
            `Nicola et al. 2020 <https://arxiv.org/abs/2010.09717>`_
            (the so-called "improved narrow-kernel approximation" - iNKA),
            an optimal choice for the input power spectra would be the
            mode-coupled version of the true power spectra of the
            corresponding fields divided by the average of the product
            of the associated masks across the sky (Eq. 2.36 in the paper).
            Often, a good substitute for this can be obtained as the
            pseudo-:math:`C_\\ell` of the associated maps (e.g. computed via
            :meth:`~pymaster.workspaces.compute_coupled_cell`), divided
            by the same mean mask product. The convenience function
            :meth:`get_iNKA_cell` may be used to calculate this
            spectrum under the iNKA.

        Args:
            cla1b1 (`array`): Prediction for the cross-power spectrum
                between fields `a1` and `b1`.
            cla1b2 (`array`): As `cla1b1` for fields `a1` and `b2`.
            cla2b1 (`array`): As `cla1b1` for fields `a2` and `b1`.
            cla2b2 (`array`): As `cla1b1` for fields `a2` and `b2`.
            wa (:class:`~pymaster.workspaces.NmtWorkspace`): Workspace
                containing the mode-coupling matrix for the first power
                spectrum (that of fields `a1` and `a2`).
            wb (:class:`~pymaster.workspaces.NmtWorkspace`): As ``wa``
                for the second power spectrum (that of fields `b1` and
                `b2`). If ``None``, ``wa`` will be used instead.
            coupled (:obj:`bool`): If ``True``, the covariance matrix
                of the mode-coupled pseudo-:math:`C_\\ell` s will be
                computed. Otherwise it'll be the covariance of
                mode-decoupled bandpowers.
        """
        nm_a1, nm_a2, nm_b1, nm_b2 = self._idxh.nmaps

        if wb is None:
            wb = wa

        if (wa.ncls != nm_a1*nm_a2) or (wb.ncls != nm_b1*nm_b2):
            raise ValueError("Field spins do not match input workspaces")

        if (len(cla1b1) != nm_a1*nm_b1) or \
           (len(cla1b2) != nm_a1*nm_b2) or \
           (len(cla2b1) != nm_a2*nm_b1) or \
           (len(cla2b2) != nm_a2*nm_b2):
            raise ValueError("Field spins do not match input power"
                             "spectrum shapes")

        if (len(cla1b1[0]) < self.lmax + 1) or \
           (len(cla1b2[0]) < self.lmax + 1) or \
           (len(cla2b1[0]) < self.lmax + 1) or \
           (len(cla2b2[0]) < self.lmax + 1):
            raise ValueError("Input C_ls have a weird length. "
                             f"Expected {self.lmax+1}, but got "
                             f"({len(cla1b1[0])}, {len(cla1b2[0])}, "
                             f"{len(cla2b1[0])}, {len(cla2b2[0])}).")
        if (wa.lmax != self.lmax) or (wb.lmax != self.lmax):
            raise ValueError("Input workspaces have a different lmax "
                             "than the covariance workspace."
                             f" Expected {self.lmax}, but got ({wa.lmax}, {wb.lmax}).")  # noqa: E501

        nl = self.lmax+1
        cls = [[np.array(cl)[:, :nl] for cl in cl_pair]
               for cl_pair in [(cla1b1, cla2b2), (cla1b2, cla2b1)]]
        one = np.ones([1, nl])
        nba, nbb = wa.nbands, wb.nbands

        # All terms contributing to the covariance, as
        # [name, i_wick, clf, clg, coeffs]
        terms = []
        for iw in range(2):  # Loop over Wick contractions (1122 and 1221)
            clf, clg = cls[iw]
            wick = ['1122', '1221'][iw]
            for name, has, cf, cg in [('SS', True, clf, clg),
                                      ('SN', self.has_SN[iw], clf, one),
                                      ('NS', self.has_NS[iw], one, clg),
                                      ('NN', self.has_NN[iw], one, one)]:
                if has:
                    info = getattr(self._idxh, f'info_{name}_{wick}')
                    terms.append((name, iw, cf, cg,
                                  self._get_term_coeffs(info, cf, cg)))

        if coupled:
            covar = np.zeros(nl**2*self.nclsa*self.nclsb)
            for name, iw, cf, cg, coeffs in terms:
                self._add_unbinned_terms(covar, self._get_xis(name)[iw],
                                         cf, cg, coeffs)
            return covar.reshape([nl*self.nclsa, nl*self.nclsb])

        covar = self._bin_terms_direct(terms, wa.bins, wb.bins)
        if covar is None:  # Use coupling matrices
            covar = np.zeros([self.nclsa, self.nclsb, nba, nbb])
            for name, iw, cf, cg, coeffs in terms:
                self._add_covar_terms(covar, self._get_xis(name)[iw], cf, cg,
                                      coeffs, wa.bins, wb.bins)

        # [Nl, Np, Nl, Np]
        covar = np.transpose(covar, axes=[2, 0, 3, 1])
        # Flatten both sides
        covar = covar.reshape([wa.ncls * nba, wb.ncls * nbb])
        # Decouple
        covar = np.linalg.solve(wa.mcm_binned, covar)
        covar = np.linalg.solve(wb.mcm_binned, covar.T).T
        return covar

    def _get_term_coeffs(self, info, clf, clg):
        """ Collects the coefficients of all terms involving each matrix of
        coupling coefficients, as ``coeffs[xi][ia, ib, i, j]``, where ``i``
        and ``j`` are indices of ``clf`` and ``clg``.
        """
        coeffs = {}
        for ia in range(self.nclsa):
            for ib in range(self.nclsb):
                if isinstance(info[ia][ib][0], np.ndarray):
                    terms = zip(*info[ia][ib])
                else:  # Noise-noise: a single term with no indices
                    sign, sxi = info[ia][ib]
                    terms = [] if sxi is None else [((0, 0), sign, sxi)]
                for ids, sign, sxi in terms:
                    if np.ndim(ids) == 0:
                        # Signal-noise or noise-signal. In both cases one of
                        # clf and clg has a single element.
                        ids = np.unravel_index(ids, (len(clf), len(clg)))
                    if sxi not in coeffs:
                        coeffs[sxi] = np.zeros([self.nclsa, self.nclsb,
                                                len(clf), len(clg)])
                    coeffs[sxi][ia, ib, ids[0], ids[1]] += sign
        return coeffs

    def _bin_terms_direct(self, terms, bins_a, bins_b):
        """ Calculates the binned covariance from the correlation functions of
        the masks, without using matrices of coupling coefficients.
        Returns ``None`` if this isn't possible.
        """
        if ((not self._mask_pcls) or self.l_toeplitz > 0 or
                not ut.HAVE_DUCC):
            return None
        band_a = _get_band_weights(bins_a, self.lmax)
        if bins_b is bins_a:
            band_b = band_a
        else:
            band_b = _get_band_weights(bins_b, self.lmax)
        if (band_a is None) or (band_b is None):
            return None
        nba, nbb = bins_a.get_n_bands(), bins_b.get_n_bands()
        if nba == nbb and all(map(np.array_equal, band_a, band_b)):
            band_b = band_a
        return _bin_covar_terms(
            [(self._mask_pcls[name][iw], cf, cg, coeffs)
             for name, iw, cf, cg, coeffs in terms],
            self.lmax, nba, nbb, band_a, band_b)

    def _add_unbinned_terms(self, covar, xis, clf, clg, coeffs):
        """ Adds to ``covar`` all terms of the form
        ``s*xi[l1, l2]*(clf[i, l1]*clg[j, l2]+clf[i, l2]*clg[j, l1])/2``.
        ``covar`` is a flattened array with shape
        ``(lmax+1, nclsa, lmax+1, nclsb)``.
        """
        cols = np.concatenate([clg, clf])
        for sxi, coeff in coeffs.items():
            # Functions of l1 multiplying each function of l2 in cols
            rows = 0.5*np.concatenate(
                [np.einsum('abij,il->abjl', coeff, clf),
                 np.einsum('abij,jl->abil', coeff, clg)], axis=2)
            rows[:, :, ~np.any(cols, axis=1)] = 0
            lib.add_unbinned_covar(self.nclsa, self.nclsb, xis[sxi],
                                   rows.reshape([-1, self.lmax+1]), cols,
                                   covar)

    def _add_covar_terms(self, covar, xis, clf, clg, coeffs, bins_a, bins_b):
        """ Adds to ``covar`` all terms of the form
        ``s*xi[l1, l2]*(clf[i, l1]*clg[j, l2]+clf[i, l2]*clg[j, l1])/2``,
        binned over ``l1`` and ``l2``.
        """
        for sxi, coeff in coeffs.items():
            xi = xis[sxi]
            # The binned matrices have shape (nf, nba, ng, nbb)
            cov = _bin_both_sides(xi, clf, clg, bins_a, bins_b)
            covar += 0.5*np.einsum('abij,ipjq->abpq', coeff, cov)
            cov = _bin_both_sides(xi, clg, clf, bins_a, bins_b)
            covar += 0.5*np.einsum('abij,jpiq->abpq', coeff, cov)


class NmtCovarianceWorkspaceFlat(object):
    """ :obj:`NmtCovarianceWorkspaceFlat` objects are used to compute and
    store the coupling coefficients needed to calculate the Gaussian
    covariance matrix of angular power spectra using a flat-sky version
    of the approximations described in `Garcia-Garcia et al. 2019
    <https://arxiv.org/abs/1906.11765>`_. When initialized, this object
    is practically empty. The information describing the coupling
    coefficients must be computed or read from a file afterwards.


    Args:
        fla1 (:class:`~pymaster.field.NmtFieldFlat`): First field
            contributing to the first power spectrum whose covariance
            you want to compute.
        fla2 (:class:`~pymaster.field.NmtFieldFlat`): Second field
            contributing to the first power spectrum whose covariance
            you want to compute.
        bin_a (:class:`~pymaster.bins.NmtBinFlat`): Binning scheme for the
            first power spectrum.
        flb1 (:class:`~pymaster.field.NmtFieldFlat`): As ``fla1`` for the
            second power spectrum. If ``None``, it will be set to
            ``fla1``.
        flb2 (:class:`~pymaster.field.NmtFieldFlat`): As ``fla2`` for the
            second power spectrum. If ``None``, it will be set to
            ``fla2``.
        bin_b (:class:`~pymaster.bins.NmtBinFlat`): Binning scheme for the
            second power spectrum. If ``None``, ``bin_a`` will be used.
        fname (:obj:`str`): Input file name. If not `None`, the values of
            all input fields will be ignored, and all mode-coupling
            coefficients will be read from file.
    """
    def __init__(self, fla1=None, fla2=None, bin_a=None,
                 flb1=None, flb2=None, bin_b=None, fname=None):
        self.wsp = None
        if (fname is not None):
            self.read_from(fname)
            return

        if (((fla1 is None) or (fla2 is None) or (bin_a is None)) and
                (fname is None)):
            warnings.warn("The bare constructor for "
                          "`NmtCovarianceWorkspaceFlat` "
                          "objects is deprecated and will be removed "
                          "in future versions of NaMaster. Consider "
                          "using the class methods "
                          "`from_fields` and `from_file`, or pass "
                          "the necessary arguments to the constructor.",
                          category=DeprecationWarning)
            return

        self.compute_coupling_coefficients(fla1, fla2, bin_a,
                                           flb1=flb1, flb2=flb2, bin_b=bin_b)

    @classmethod
    def from_fields(cls, fla1, fla2, bin_a, flb1=None, flb2=None, bin_b=None):
        """ Creates an :obj:`NmtCovarianceWorkspaceFlat` containing the
        coupling coefficients of the Gaussian covariance between the power
        spectra of two pairs of :class:`~pymaster.field.NmtFieldFlat` objects
        (``fla1``, ``fla2``, ``flb1``, and ``flb2``). Note that you can reuse
        this workspace for the covariance of power spectra between any pairs
        of fields as long as the fields have the same masks as those passed
        to this function, and as long as the binning schemes used are also
        the same.

        Args:
            fla1 (:class:`~pymaster.field.NmtFieldFlat`): First field
                contributing to the first power spectrum whose covariance
                you want to compute.
            fla2 (:class:`~pymaster.field.NmtFieldFlat`): Second field
                contributing to the first power spectrum whose covariance
                you want to compute.
            bin_a (:class:`~pymaster.bins.NmtBinFlat`): Binning scheme for the
                first power spectrum.
            flb1 (:class:`~pymaster.field.NmtFieldFlat`): As ``fla1`` for the
                second power spectrum. If ``None``, it will be set to
                ``fla1``.
            flb2 (:class:`~pymaster.field.NmtFieldFlat`): As ``fla2`` for the
                second power spectrum. If ``None``, it will be set to
                ``fla2``.
            bin_b (:class:`~pymaster.bins.NmtBinFlat`): Binning scheme for the
                second power spectrum. If ``None``, ``bin_a`` will be used.
        """
        return cls(fla1, fla2, bin_a, flb1=flb1, flb2=flb2, bin_b=bin_b)

    @classmethod
    def from_file(cls, fname):
        """ Creates an :obj:`NmtCovarianceWorkspaceFlat` object from the
        mode-coupling coefficients stored in a FITS file.
        See :meth:`write_to`.

        Args:
            fname (:obj:`str`): Input file name."""
        return cls(None, None, fname=fname)

    def __del__(self):
        if self.wsp is not None:
            if lib.covar_workspace_flat_free is not None:
                lib.covar_workspace_flat_free(self.wsp)
            self.wsp = None

    def read_from(self, fname):
        """ Reads the contents of an :obj:`NmtCovarianceWorkspaceFlat`
        object from a FITS file.

        Args:
            fname (:obj:`str`): Input file name.
        """
        if self.wsp is not None:
            lib.covar_workspace_flat_free(self.wsp)
            self.wsp = None

        import fitsio as fts
        f = fts.FITS(fname)

        # Binning
        d = f['BINS_SUMMARY'].read()
        ell_0 = d['ELL_0']
        ell_f = d['ELL_F']

        # Read coefficients
        x00_1122 = f['XI00_1122'].read()
        x00_1221 = f['XI00_1221'].read()
        x02_1122 = f['XI02_1122'].read()
        x02_1221 = f['XI02_1221'].read()
        x22P_1122 = f['XI22P_1122'].read()
        x22P_1221 = f['XI22P_1221'].read()
        x22M_1122 = f['XI22M_1122'].read()
        x22M_1221 = f['XI22M_1221'].read()
        f.close()

        self.wsp = lib.covar_workspace_flat_from_data(
            ell_0.astype(np.float64), ell_f.astype(np.float64),
            x00_1122.astype(np.float64),
            x00_1221.astype(np.float64),
            x02_1122.astype(np.float64),
            x02_1221.astype(np.float64),
            x22P_1122.astype(np.float64),
            x22P_1221.astype(np.float64),
            x22M_1122.astype(np.float64),
            x22M_1221.astype(np.float64))

    def compute_coupling_coefficients(self, fla1, fla2, bin_a,
                                      flb1=None, flb2=None, bin_b=None):
        """ Computes coupling coefficients of the Gaussian covariance
        between the power spectra of two pairs of
        :class:`~pymaster.field.NmtFieldFlat` objects (``fla1``, ``fla2``,
        ``flb1``, and ``flb2``). Note that you can reuse this
        workspace for the covariance of power spectra between any
        pairs of fields as long as the fields have the same masks
        as those passed to this function, and as long as the binning
        schemes used are also the same.

        Args:
            fla1 (:class:`~pymaster.field.NmtFieldFlat`): First field
                contributing to the first power spectrum whose covariance
                you want to compute.
            fla2 (:class:`~pymaster.field.NmtFieldFlat`): Second field
                contributing to the first power spectrum whose covariance
                you want to compute.
            bin_a (:class:`~pymaster.bins.NmtBinFlat`): Binning scheme for the
                first power spectrum.
            flb1 (:class:`~pymaster.field.NmtFieldFlat`): As ``fla1`` for the
                second power spectrum. If ``None``, it will be set to
                ``fla1``.
            flb2 (:class:`~pymaster.field.NmtFieldFlat`): As ``fla2`` for the
                second power spectrum. If ``None``, it will be set to
                ``fla2``.
            bin_b (:class:`~pymaster.bins.NmtBinFlat`): Binning scheme for the
                second power spectrum. If ``None``, ``bin_a`` will be used.
        """
        if flb1 is None:
            flb1 = fla1
        if flb2 is None:
            flb2 = fla2
        if bin_b is None:
            bin_b = bin_a

        if (fla1.fl.fs.nx != fla2.fl.fs.nx) or \
           (fla1.fl.fs.ny != fla2.fl.fs.ny) or \
           (fla1.fl.fs.nx != flb1.fl.fs.nx) or \
           (fla1.fl.fs.ny != flb1.fl.fs.ny) or \
           (fla1.fl.fs.nx != flb2.fl.fs.nx) or \
           (fla1.fl.fs.ny != flb2.fl.fs.ny):
            raise ValueError("Everything should have the same resolution!")

        if self.wsp is not None:
            lib.covar_workspace_flat_free(self.wsp)
            self.wsp = None
        self.wsp = lib.covar_workspace_flat_init_py(fla1.fl, fla2.fl,
                                                    bin_a.bin,
                                                    flb1.fl, flb2.fl,
                                                    bin_b.bin)

    def write_to(self, fname):
        """ Writes the contents of an :obj:`NmtCovarianceWorkspaceFlat` object
        to a FITS file.

        Args:
            fname (:obj:`str`): Output file name.
        """
        if self.wsp is None:
            raise ValueError("Must initialize workspace before writing")

        import fitsio as fts
        nbands = self.wsp.bin.n_bands
        xis = ['00_1122', '00_1221', '02_1122', '02_1221',
               '22P_1122', '22P_1221', '22M_1122', '22M_1221']

        f = fts.FITS(fname, 'rw', clobber=True)
        f.write(np.array([[0.0]], dtype=np.float64),
                extname='CWSP_PRIMARY')
        ell_0, ell_f = lib.bins_flat_get_ls(
            self.wsp.bin, 2*nbands).reshape([2, -1])
        f.write([ell_0, ell_f], names=['ELL_0', 'ELL_F'],
                extname='BINS_SUMMARY')

        for i, name in enumerate(xis):
            xi = lib.cwsp_flat_get_xi(
                self.wsp, int(i), nbands**2).reshape([nbands, nbands])
            f.write(xi, extname='XI'+name)
        f.close()

    def gaussian_covariance(self,
                            spin_a1, spin_a2, spin_b1, spin_b2, larr,
                            cla1b1, cla1b2, cla2b1, cla2b2, wa, wb=None):
        """ As :meth:`NmtCovarianceWorkspace.gaussian_covariance` but for the
        flat-sky versions of all quantities involved. The only difference with
        is that all power spectra must have been sampled at the input
        multipoles ``larr``, and the spins of all fields must be specified.
        """
        nm_a1 = 2 if spin_a1 else 1
        nm_a2 = 2 if spin_a2 else 1
        nm_b1 = 2 if spin_b1 else 1
        nm_b2 = 2 if spin_b2 else 1

        if wb is None:
            wb = wa

        if (wa.wsp.ncls != nm_a1*nm_a2) or (wb.wsp.ncls != nm_b1*nm_b2):
            raise ValueError("Input spins do not match input workspaces")

        if (len(cla1b1) != nm_a1*nm_b1) or \
           (len(cla1b2) != nm_a1*nm_b2) or \
           (len(cla2b1) != nm_a2*nm_b1) or \
           (len(cla2b2) != nm_a2*nm_b2):
            raise ValueError("Input spins do not match input power"
                             "spectrum shapes")

        if (
            (len(cla1b1[0]) != len(larr))
            or (len(cla1b2[0]) != len(larr))
            or (len(cla2b1[0]) != len(larr))
            or (len(cla2b2[0]) != len(larr))
        ):
            raise ValueError("Input C_ls have a weird length. "
                             f"Expected {len(larr)}, but got "
                             f"({len(cla1b1[0])}, {len(cla1b2[0])}, "
                             f"{len(cla2b1[0])}, {len(cla2b2[0])}).")
        len_a = wa.wsp.ncls * self.wsp.bin.n_bands
        len_b = wb.wsp.ncls * self.wsp.bin.n_bands

        covar1d = lib.comp_gaussian_covariance_flat(
            self.wsp, spin_a1, spin_a2, spin_b1, spin_b2,
            wa.wsp, wb.wsp, larr, cla1b1, cla1b2, cla2b1, cla2b2,
            len_a * len_b)

        covar = np.reshape(covar1d, [len_a, len_b])
        return covar


def gaussian_covariance(cw, spin_a1, spin_a2, spin_b1, spin_b2,
                        cla1b1, cla1b2, cla2b1, cla2b2, wa, wb=None,
                        coupled=False):
    """ Computes the Gaussian covariance matrix for power spectra using the
    information precomputed in cw (a :class:`NmtCovarianceWorkspace`
    object). ``cw`` should have been initialized using four
    :class:`~pymaster.field.NmtField` objects (let's call them `a1`,
    `a2`, `b1`, and `b2`), corresponding to the two pairs of fields
    whose power spectra we want the covariance of. These power spectra
    should have been computed using two
    :class:`~pymaster.workspaces.NmtWorkspace` objects, ``wa`` and
    ``wb``, which must be passed as arguments of this function (the
    power spectrum for fields `a1` and `a2` was computed with ``wa``,
    and that of `b1` and `b2` with ``wb``). Using the same notation,
    ``clXnYm`` should be a prediction for the power spectrum between
    fields `Xn` and `Ym`. These predicted input power spectra should
    be defined for all multipoles :math:`\\ell` up to the
    :math:`\\ell_{\\rm max}` with which all fields were constructed.

    .. warning::
        This function is deprecated and will be removed in a future
        version of NaMaster. Use the
        :meth:`NmtCovarianceWorkspace.gaussian_covariance` method
        instead.

    Args:
        cw (:obj:`NmtCovarianceWorkspace`): Workspace containing the
            precomputed coupling coefficients.
        spin_a1 (:obj:`int`): Spin of field `a1`.
        spin_a2 (:obj:`int`): Spin of field `a2`.
        spin_b1 (:obj:`int`): Spin of field `b1`.
        spin_b2 (:obj:`int`): Spin of field `b2`.
        cla1b1 (`array`): Prediction for the cross-power spectrum
            between fields `a1` and `b1`.
        cla1b2 (`array`): As `cla1b1` for fields `a1` and `b2`.
        cla2b1 (`array`): As `cla1b1` for fields `a2` and `b1`.
        cla2b2 (`array`): As `cla1b1` for fields `a2` and `b2`.
        wa (:class:`~pymaster.workspaces.NmtWorkspace`): Workspace
            containing the mode-coupling matrix for the first power
            spectrum (that of fields `a1` and `a2`).
        wb (:class:`~pymaster.workspaces.NmtWorkspace`): As ``wa``
            for the second power spectrum (that of fields `b1` and
            `b2`). If ``None``, ``wa`` will be used instead.
        coupled (:obj:`bool`): If ``True``, the covariance matrix
            of the mode-coupled pseudo-:math:`C_\\ell` s will be
            computed. Otherwise it'll be the covariance of
            mode-decoupled bandpowers.
    """
    if ((spin_a1 != cw.spin_a1) or (spin_a2 != cw.spin_a2) or
            (spin_b1 != cw.spin_b1) or (spin_b2 != cw.spin_b2)):
        raise ValueError("Requested spins do not match those used "
                         "to initialize the workspace")
    return cw.gaussian_covariance(cla1b1, cla1b2, cla2b1, cla2b2,
                                  wa, wb=wb, coupled=coupled)


def gaussian_covariance_flat(cw, spin_a1, spin_a2, spin_b1, spin_b2, larr,
                             cla1b1, cla1b2, cla2b1, cla2b2, wa, wb=None):
    """ As :meth:`gaussian_covariance` but for the flat-sky versions of all
    quantities involved. The only difference with :meth:`gaussian_covariance`
    is that all power spectra must have been sampled at the input
    multipoles ``larr``.

    .. warning::
        This function is deprecated and will be removed in a future
        version of NaMaster. Use the
        :meth:`NmtCovarianceWorkspaceFlat.gaussian_covariance` method
        instead.
    """
    return cw.gaussian_covariance(spin_a1, spin_a2, spin_b1, spin_b2,
                                  larr, cla1b1, cla1b2, cla2b1, cla2b2,
                                  wa, wb=wb)


def _is_catalog(f):
    return isinstance(f, NmtFieldCatalog)


def _is_mask_catalog(f):
    if isinstance(f, NmtFieldCatalog):
        if f.mask is not None:
            return False
        return True
    return False


def get_iNKA_cell(fla, flb, cl_guess=None, w=None):
    """ Returns the power spectrum that should be used in the
    calculation of the Gaussian covariance matrix according to the
    improved Narrow-Kernel Approximation (iNKA) of
    `Nicola et al. 2020 <https://arxiv.org/abs/2010.09717>`_. This
    can then be used, for instance, as input for
    :meth:`NmtCovarianceWorkspace.gaussian_covariance`.

    The two fields whose power spectra we need must be compatible.
    This means that, at least, they must be represented in harmonic
    space up to the same maximum multipole. If they are also
    compatible at the map level, the effective sky fraction used in
    the iNKA will be calculated from the product of their masks.
    Otherwise, their harmonic-space spectrum will be used.

    Args:
        fla (:class:`~pymaster.field.NmtField`): First field whose
            power spectrum we want to calculate.
        flb (:class:`~pymaster.field.NmtField`): Second field whose
            power spectrum we want to calculate.
        cl_guess (`array`): A guess for the true power spectra between
            ``fla`` and ``flb``. The number of power spectra must
            correspond to the spins of the two fields in question. If
            ``None``, the pseudo-:math:`C_\\ell` between the two fields
            will be used instead.
        w (:class:`~pymaster.workspaces.NmtWorkspace`): Workspace
            containing the mode-coupling matrix for these two fields.
            This is only required if ``cl_guess`` is not ``None``.
            If needed but ``None``, the mode-coupling matrix will be
            calculated on the fly.

    Returns:
        (`array`): power spectrum to be used in covariance calculations.
    """
    if not fla.is_compatible(flb, strict=False):
        raise ValueError("Fields have incompatible pixelizations")

    # 1. Compute fsky as the mean of the mask product.

    # If both fields are compatible at the map level, just take
    # the product of their maps and average. Otherwise use
    # Parseval's theorem and do it from their harmonic spectrum.
    use_map_product = fla.is_compatible(flb)

    if use_map_product:
        wawb = np.mean(fla.get_mask()*flb.get_mask())
    else:
        lmax = fla.ainfo_mask.lmax
        walm = fla.get_mask_alms()
        wblm = flb.get_mask_alms()
        clw = hp.alm2cl(walm, wblm, lmax=lmax)
        ls = np.arange(lmax+1)
        # Correct for catalogs
        if _is_catalog(fla) and _is_catalog(flb):
            phi_a = 1 if fla.mask is not None else fla.get_cloud_kernel(lmax)
            phi_b = 1 if flb.mask is not None else flb.get_cloud_kernel(lmax)
            # Subtract shot noise
            if fla is flb:
                clw = clw - fla.Nw
            # Multiply by kernels
            clw = clw * phi_a * phi_b
        wawb = np.sum((2*ls+1)*clw)/(4*np.pi)

    # 2. Compute pseudo-Cl

    # If no guess Cl is provided, compute it from the data.
    if cl_guess is None:
        pcl_ab = compute_coupled_cell(fla, flb)
        # Note that we don't need to worry abot catalogs
        # here, since the function above already subtracts
        # the shot-noise contribution.
    else:
        # We'll need to calculate the MCM if not available
        if w is None:
            # Just some token bins that go to the right lmax
            b = NmtBin.from_lmax_linear(
                fla.ainfo.lmax, nlb=int(fla.ainfo.lmax//10))
            w = NmtWorkspace.from_fields(fla, flb, b)
        pcl_ab = w.couple_cell(cl_guess)

    # 3. Return ratio
    return pcl_ab / wawb
