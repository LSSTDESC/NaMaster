Example 10: The Toeplitz approximation
======================================

This sample script shows how to compute mode-coupling coefficients using the Toeplitz approximation of `Louis et al. 2020 <https://arxiv.org/abs/2010.14344>`_.

.. note::
   This approximation no longer makes calculations faster. NaMaster now calculates exact mode-coupling matrices just as fast, and Gaussian covariances are faster without it.

.. literalinclude:: ../../test/sample_toeplitz.py
   :language: python

The result of running this is:

.. image:: ../figs/mcms_tpltz.png
   :width: 700
   :alt: Mode-coupling matrices

.. image:: ../figs/cls_tpltz.png
   :width: 500
   :alt: Power spectra and errors
