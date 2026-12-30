# Unreleased
- Fast exact calculation of all curved-sky mode-coupling coefficients, scaling as lmax^2
- Removed the unused `lfac` member of `nmt_master_calculator`. C clients using this structure must be recompiled
- Fixed purification when `lmax_mask` differs from `lmax`
- Fixed mode-coupling coefficients of spin-s fields (s different from 0 or 2) with purified spin-2 ones when the latter is the second field
- The mask power spectrum can be shorter than lmax. General coupling matrices accept an optional output `lmax`, and workspace FITS files preserve the mask band limit
- Fixed the spin sign for the B component of an anisotropic mask on the first field
- Reduced peak memory by writing MASTER coefficients directly into NumPy arrays
- Much faster Gaussian covariances (`NmtCovarianceWorkspace.gaussian_covariance`), using less memory
- Binned Gaussian covariances are calculated directly from the correlation functions of the masks, without computing or storing any coupling matrices. These are only calculated when needed (for `coupled=True`, with the Toeplitz approximation, or to write them to file). The attributes `xiSS`, `xiSN`, `xiNS` and `xiNN` of `NmtCovarianceWorkspace` are now read-only
- Fixed the sky fraction used by `get_iNKA_cell` on CAR maps and its automatic workspace for `lmax < 10`
- Faster unbinned Gaussian covariances (`coupled=True`)
- Added `NmtMaskProducts`, to share transforms of mask products and catalog noise between all the blocks of a covariance matrix, and optionally do them without iterations or up to a lower multipole
- Fixed missing noise terms in covariances where the second field is a catalog and also the third one, but the first one is not a catalog
- Fixed error when writing covariance workspaces for catalogs with noise terms in only one of the Wick contractions
- Flat-sky mode-coupling matrices and covariance coupling coefficients calculated with FFTs rather than sums over all pairs of pixels
- Fixed flat-sky mode-coupling matrices of spin fields for masks that aren't symmetric (negative frequencies were reflected incorrectly). This also affects spin covariance coefficients for bands including Nyquist modes on both axes
- Fixed assignment of Fourier modes in gaps between flat-sky bands. Flat-sky covariances now reject mismatched band edges and patch sizes
- Fixed flat-sky covariances for bands with many wavevectors (integer overflow)
- Fixed flat-sky mask apodization for pixels that aren't square, and for scales larger than the patch
- Fixed out-of-bounds memory access for invalid Toeplitz parameters and negative multipoles
- Faster mask apodization. This also fixes pixels near the poles missed by the "Smooth" apodization, and errors for some apodization scales close to the pixel size
- Faster contaminant deprojection with many templates
- Faster binning of mode-coupling matrices
- Transforms of maps to harmonic coefficients skip rings where the map is zero
- Fixed out-of-bounds read when reading flat-sky workspaces from file

# v3.0
- Implemented covariances for catalog-based fields (#247)
- Implemented method to calculate C_ells needed in the iNKA covariance (#246)
- Simplification of internal processes to get covariance coupling coefficients (#245)
- CatalogClustering fields inherit from CatalogMomentum (#244)
- Deprojection for momentum fields (#244)
- Code cleanup (#244, #245, #245, #247)

# v2.7
- Generalisation of momentum fields to arbitrary spins (#242)

# v2.6
- Catalog-based momentum fields (#241)

# v2.5.1
- Various bugfixes. Parallelisation of catalog-based SHTs (#238, #239)

# v2.5
- Implementation of mode deprojection for catalog fields complete (#236)

# v2.4
- Mode deprojection enabled for `NmtFieldCatalogClustering` fields (#227)

# v2.3.1
- Fixed docstrings (#224)

# v2.3.2
- Fixed azimuth wrapping issue in CAR (#222)

# v2.3.1
- Fixed API-breaking change in ducc0 (#220)

# v2.3
- Support for anisotropically-weighted fields (#217)

# v2.2.3
- Bugfix: saving `norm_type` in workspace fits files (#212)

# v2.2.2
- Improved bug fix (#204)

# v2.2.1
- Fixed small bug due to floating point error in CAR initialisation (#204)

# v2.2
- More convenient constructors for workspaces and FKP normalisation (#201)

# v2.1
- Catalog-based pseudo-C_ells (#184)
- Tutorial notebooks and improved documentation (#192, #195, #196, #197)
- Unit tests for mac-OS (#194)

# v2.0
- Improved error messages (#187)
- Migrated to ducc from libsharp (#183)

# v1.6
- Bugfix: sign of Wigner 3j symbols (#180)
- Faster method for spin-0 Wigner 3j symbols (#178)
- No deprojection bias for lite fields (#177)
- Bugfix for rectangular covariances (#175)

# v1.5.1
- Bugfix in Toeplitz calculation (#169)
- Bugfix for rectangular covariances (#175)

# v1.5
- Compilation refactor (#158, #162)
- Updated installation instructions for NERSC (#160)
- Ensure correct mask endianness (#161)

# v1.4
- Option to read only the binned MCM (#151)

# v1.3
- Spin-0-only covariance workspaces (#147)
- Added functionality to return field mask (#142)
- Fixed a couple of bugs (#147, #144, #140)

# v1.2
- Uses most recent version of libsharp (libsharp2) (#121)
- Various bug fixes (#123, #124, #126)
- Added functionality to return the field's alms (#131)
- Migrated tests to pytest and github actions (#132)

# v1.1
- Faster MCM via symmetry (thanks to Thibaut Louis) (#111)
- Covariance calculable for coupled spectra (#113)
- Arbitrary spins (#115)
- Additional binning functionality (thanks to Joe Zuntz) (#116)
- Lightweight and map-less fields (#117)

# v1.0.2 changes
- Pip-installable (#95).
- Installation instructions on rtd (#95).

# v1.0.1 changes
- Input maps and templates can be masked (#93).
- Input theory power spectra are culled to lmax automatically (#90).
- Libsharp, HEALPix and libnmt automatically installed (#84).
- Code is now PEP8 compliant (#86).
- Workspaces are now stored as FITS files (which should make them easier to read externally) (#83).
- More convenient NmtBin constructors (#80).
- Lmax_mask, lmax_sht, lmax_bins (#74).
- Parallelized Gaussian covariance (#73).
- Ability to recover bandpower window functions easily (#55)


# v1.0 changes
- Support for rectangular pixelizations (CAR pixelization with Clenshaw-Curtis separation).
- Support for spin-0 and spin-2 covariance matrices.
- Convenience functions to recover bandpower windows and the unbinned mode-coupling matrix.
- Arbitrary ell-weighting (e.g. can compute D_l = l*(l+1)*C_l/2pi).
- Simultaneous calculation of the MCM for all spin-0 and spin-2 combinations.
