#include "config.h"
#include "utils.h"

static int toeplitz_wrap(int il, int lmaxp1)
{
  if(il<0)
    return il+lmaxp1;
  else if(il>=lmaxp1)
    return il-lmaxp1;
  else
    return il;
}

static int lend_toeplitz(int l2, int l_toeplitz, int l_exact, int dl_band, int lmax)
{
  int l_end;

  if(l_toeplitz > 0) {
    if(l2<=l_exact)
      l_end = lmax;
    else if(l2<=l_toeplitz)
      l_end = l2+NMT_MAX(dl_band,0);
    else
      l_end = l2;
  }
  else
    l_end = lmax;

  return fmin(l_end, lmax);
}

// Replaces the elements of an exact symmetric matrix not covered by lend_toeplitz with the
// Toeplitz approximation of Louis et al. 2020 (arXiv:2010.14344).
static void apply_toeplitz(int lmax, flouble **mat, int l_toeplitz, int l_exact, int dl_band)
{
  int l2,l3;
  double *diag=my_malloc((lmax+1)*sizeof(double));
  double *col=my_malloc((lmax+1)*sizeof(double));

  //Take absolute value of the diagonal to avoid sqrt(-1) later
  for(l2=0;l2<=lmax;l2++)
    diag[l2]=fabs(mat[l2][l2]);

  //Compute column correlation coefficient
  for(l2=0;l2<=lmax;l2++) {
    if((diag[l2]>0) && (diag[l_toeplitz]>0))
      col[l2]=mat[l2][l_toeplitz]/sqrt(diag[l2]*diag[l_toeplitz]);
    else
      col[l2]=0;
  }

#pragma omp parallel for schedule(dynamic) private(l3)
  for(l2=0;l2<=lmax;l2++) {
    for(l3=lend_toeplitz(l2, l_toeplitz, l_exact, dl_band, lmax)+1;l3<=lmax;l3++) {
      int il=toeplitz_wrap(l3+l_toeplitz-l2,lmax+1);
      mat[l2][l3]=col[il]*sqrt(diag[l2]*diag[l3]);
      mat[l3][l2]=mat[l2][l3];
    }
  } //end omp parallel for

  // Fill out lower triangle
  for(l2=lmax+l_exact-l_toeplitz;l2<=lmax;l2++) {
    for(l3=l_exact;l3<=l2+l_toeplitz-lmax;l3++) {
      double m=0;
      int lx=l_exact+l2-l3;
      if((diag[lx]>0) && (diag[l_exact]>0))
        m=mat[lx][l_exact]*sqrt(diag[l2]*diag[l3]/(diag[lx]*diag[l_exact]));
      mat[l2][l3]=m;
      mat[l3][l2]=m;
    }
  }

  free(diag);
  free(col);
}

// Matrix elements for a purified field from those with spin-0 for the same field.
//
// The spin-2 3j symbol is replaced by the combination
//   (l l' L; 2 -2 0) + 2*sqrt[L(L+1)/((l-1)(l+2))] (l l' L; 1 -2 1)
//                    + sqrt[(L+2)!(l-2)!/((L-2)!(l+2)!)] (l l' L; 0 -2 2)
// from the mask and its first and second derivatives. Integrating by parts, so that both derivatives act
// on the l' harmonic function instead of the mask and the l one, this is the same as
//   sqrt[(l'+2)!(l-2)!/((l'-2)!(l+2)!)] (l l' L; 0 0 0).
// In particular, this vanishes for odd l+l'+L. Elements below lmin (>=2) are set to zero.
static void purify(int lmin, int lmax, flouble **mat_in, flouble **mat_out)
{
  int l2,l3;
  double *fac=my_malloc((lmax+1)*sizeof(double));

  for(l2=0;l2<=lmax;l2++) // sqrt[(l+2)!/(l-2)!]
    fac[l2] = l2<lmin ? 0 : sqrt((l2+2.)*(l2+1.)*l2*(l2-1.));

#pragma omp parallel for private(l3)
  for(l2=0;l2<=lmax;l2++) {
    double ifac = l2<lmin ? 0 : 1./fac[l2];
    for(l3=0;l3<=lmax;l3++)
      mat_out[l2][l3]=mat_in[l2][l3]*fac[l3]*ifac;
  } //end omp parallel for

  free(fac);
}

nmt_master_calculator *nmt_compute_master_coefficients(int lmax, int lmax_mask,
                                                       int npcl, flouble **pcl_masks,
                                                       int s1, int s2, int pure_any,
                                                       int do_teb, int l_toeplitz,
                                                       int l_exact, int dl_band)
{
  return nmt_compute_master_coefficients_into(lmax,lmax_mask,npcl,pcl_masks,s1,s2,pure_any,
                                              do_teb,l_toeplitz,l_exact,dl_band,NULL,0);
}

// Each matrix is contiguous. In Python the matrices are views into the NumPy output array.
static flouble **matrix_rows(long nl,flouble *out,long index)
{
  int l;
  flouble **rows=my_malloc(nl*sizeof(flouble *));
  rows[0]=out ? out+index*nl*nl : my_calloc(nl*nl,sizeof(flouble));
  for(l=1;l<nl;l++)
    rows[l]=rows[0]+l*nl;
  return rows;
}

static void free_calculator(nmt_master_calculator *c,int free_data);

nmt_master_calculator *nmt_compute_master_coefficients_into(
    int lmax,int lmax_mask,int npcl,flouble **pcl_masks,int s1,int s2,int pure_any,
    int do_teb,int l_toeplitz,int l_exact,int dl_band,flouble *out,long nout)
{
  int ic,ip;
  if((lmax<0) || (lmax_mask<0) || (npcl<1))
    report_error(NMT_ERROR_VALUE,"Invalid multipole range or number of masks\n");
  if((!pure_any || (!s1 && !s2)) && (l_toeplitz>0) &&
     ((l_toeplitz>lmax) || (l_exact<0) || (l_exact>l_toeplitz) || (dl_band<0) || (dl_band>lmax)))
    report_error(NMT_ERROR_VALUE,"Invalid Toeplitz parameters\n");
  nmt_master_calculator *c=my_malloc(sizeof(nmt_master_calculator));
  c->pure_any=pure_any && ((s1!=0) || (s2!=0)); //Nothing to purify for two scalars
  c->npcl=npcl;
  c->lmax=lmax;
  c->lmax_mask=lmax_mask;
  c->has_00=0;
  c->has_0s=0;
  c->has_ss=0;
  c->xi_00=NULL;
  c->xi_0s=NULL;
  c->xi_pp=NULL;
  c->xi_mm=NULL;
  if(c->pure_any) {
    c->npure_0s=2;
    c->npure_ss=3;
  }
  else {
    c->npure_0s=1;
    c->npure_ss=1;
  }

  if(s1==0) {
    if(s2==0) {
      c->s1=0; c->s2=0;
    }
    else {
      c->s1=s2; c->s2=0;
    }
  }
  else {
    c->s1=s1;
    c->s2=s2;
  }

  if(do_teb) {
    c->has_00=1;
    c->has_0s=1;
    c->has_ss=1;
  }
  else {
    c->has_00 = (c->s1==0) && (c->s2==0);
    c->has_0s = ((c->s1==0) && (c->s2!=0)) || ((c->s1!=0) && (c->s2==0));
    c->has_ss = (c->s1!=0) && (c->s2!=0);
  }

  long nl=lmax+1L;
  long start_0s=c->has_00*npcl;
  long start_pp=start_0s+c->has_0s*c->npure_0s*npcl;
  long start_mm=start_pp+c->has_ss*c->npure_ss*npcl;
  if(out) {
    if(nout!=(start_mm+c->has_ss*c->npure_ss*npcl)*nl*nl) {
      free(c);
      report_error(NMT_ERROR_INCONSISTENT,"Wrong size for MASTER output\n");
    }
    // Spin-forbidden rows and columns and purified odd terms must stay zero.
#pragma omp parallel for
    for(long i=0;i<nout;i+=nl)
      memset(out+i,0,nl*sizeof(flouble));
  }
  if(c->has_00) {
    c->xi_00=my_malloc(npcl*sizeof(flouble **));
    for(ic=0;ic<npcl;ic++)
      c->xi_00[ic]=matrix_rows(nl,out,ic);
  }
  if(c->has_0s) {
    c->xi_0s=my_malloc(npcl*sizeof(flouble ***));
    for(ic=0;ic<npcl;ic++) {
      c->xi_0s[ic]=my_malloc(c->npure_0s*sizeof(flouble **));
      for(ip=0;ip<c->npure_0s;ip++)
        c->xi_0s[ic][ip]=matrix_rows(nl,out,start_0s+ip*npcl+ic);
    }
  }
  if(c->has_ss) {
    c->xi_pp=my_malloc(npcl*sizeof(flouble ***));
    c->xi_mm=my_malloc(npcl*sizeof(flouble ***));
    for(ic=0;ic<npcl;ic++) {
      c->xi_pp[ic]=my_malloc(c->npure_ss*sizeof(flouble **));
      c->xi_mm[ic]=my_malloc(c->npure_ss*sizeof(flouble **));
      for(ip=0;ip<c->npure_ss;ip++) {
        c->xi_pp[ic][ip]=matrix_rows(nl,out,start_pp+ip*npcl+ic);
        c->xi_mm[ic][ip]=matrix_rows(nl,out,start_mm+ip*npcl+ic);
      }
    }
  }

  // Compute all matrices needed. With purification, those for the purified fields follow from
  // the ones where they have spin 0, which are stored in place of the final ones if they
  // aren't part of the output.
  int spin_a, spin_b, ndef=0;
  nmt_coupling_def defs[3];
  flouble ***xi_00=NULL, ***xi_0s=NULL;
  if(c->pure_any) {
    xi_00=my_malloc(c->npcl*sizeof(flouble **));
    xi_0s=my_malloc(c->npcl*sizeof(flouble **));
  }
  flouble ***xi_0s_std=my_malloc(c->npcl*sizeof(flouble **));
  flouble ***xi_pp_std=my_malloc(c->npcl*sizeof(flouble **));
  flouble ***xi_mm_std=my_malloc(c->npcl*sizeof(flouble **));
  for(ic=0;ic<c->npcl;ic++) {
    xi_0s_std[ic] = c->has_0s ? c->xi_0s[ic][0] : NULL;
    xi_pp_std[ic] = c->has_ss ? c->xi_pp[ic][0] : NULL;
    xi_mm_std[ic] = c->has_ss ? c->xi_mm[ic][0] : NULL;
    if(c->pure_any) {
      if(c->has_00)
        xi_00[ic]=c->xi_00[ic];
      else
        xi_00[ic]=c->has_0s ? c->xi_0s[ic][1] : c->xi_pp[ic][2];
      xi_0s[ic]=c->has_0s ? c->xi_0s[ic][0] : c->xi_pp[ic][1];
    }
  }

  // Spins of the 3js in the 0-s (spin_a) and s-s (both) matrices
  spin_a=c->s1;
  spin_b=do_teb ? c->s1 : c->s2;
  if(c->pure_any && (!(c->has_0s)) && (spin_a==2)) // The purified field is the spin-2 one
    spin_a=c->s2;

  if(c->has_00 || c->pure_any)
    defs[ndef++]=(nmt_coupling_def){0, 0, 0, 0, c->npcl, pcl_masks,
                                    c->pure_any ? xi_00 : c->xi_00, NULL};
  if(c->has_0s || c->pure_any)
    defs[ndef++]=(nmt_coupling_def){spin_a, 0, spin_a, 0, c->npcl, pcl_masks,
                                    c->pure_any ? xi_0s : xi_0s_std, NULL};
  if(c->has_ss)
    defs[ndef++]=(nmt_coupling_def){c->s1, spin_b, c->s1, spin_b, c->npcl, pcl_masks,
                                    xi_pp_std, xi_mm_std};
  nmt_compute_couplings(c->lmax, c->lmax_mask, ndef, defs);

  if(c->pure_any) {
    // xi_mm is zero if any field is purified
    int lmin=NMT_MAX(c->s1, c->s2);
    for(ic=0;ic<c->npcl;ic++) {
      if(c->has_ss) {
        purify(lmin, c->lmax, xi_0s[ic], c->xi_pp[ic][1]);
        purify(lmin, c->lmax, xi_00[ic], c->xi_pp[ic][2]);
        purify(lmin, c->lmax, c->xi_pp[ic][2], c->xi_pp[ic][2]);
      }
      if(c->has_0s)
        purify(lmin, c->lmax, xi_00[ic], c->xi_0s[ic][1]);
    }
  }
  else if(l_toeplitz>0) {
    for(ic=0;ic<c->npcl;ic++) {
      if(c->has_00)
        apply_toeplitz(c->lmax, c->xi_00[ic], l_toeplitz, l_exact, dl_band);
      if(c->has_0s)
        apply_toeplitz(c->lmax, c->xi_0s[ic][0], l_toeplitz, l_exact, dl_band);
      if(c->has_ss) {
        apply_toeplitz(c->lmax, c->xi_pp[ic][0], l_toeplitz, l_exact, dl_band);
        apply_toeplitz(c->lmax, c->xi_mm[ic][0], l_toeplitz, l_exact, dl_band);
      }
    }
  }

  free(xi_00);
  free(xi_0s);
  free(xi_0s_std);
  free(xi_pp_std);
  free(xi_mm_std);

  if(out) {
    free_calculator(c,0);
    return NULL;
  }
  return c;
}

void nmt_compute_general_coupling_matrix(int lmax,
					 flouble *pcl_mask,
					 int s1, int s2,
					 int n1, int n2,
					 int parity,
					 flouble *xi_out)
{
  nmt_compute_general_coupling_matrix_mask(lmax,lmax,pcl_mask,s1,s2,n1,n2,parity,xi_out);
}

void nmt_compute_general_coupling_matrix_mask(int lmax,int lmax_mask,flouble *pcl_mask,
                                              int s1,int s2,int n1,int n2,int parity,flouble *xi_out)
{
  int l2,l3,ip,npar=(parity==2) ? 2 : 1;
  long nls=lmax+1;
  int lstart=NMT_MAX((NMT_MAX(n1, n2)), (NMT_MAX(s1, s2)));
  flouble *wl_mask=my_malloc((lmax_mask+1L)*sizeof(flouble));
  flouble **xi_even=my_malloc(nls*sizeof(flouble *));
  flouble **xi_odd=my_malloc(nls*sizeof(flouble *));
  flouble *xi_extra=NULL;

  for(l2=0;l2<=lmax_mask;l2++)
    wl_mask[l2]=pcl_mask[l2]*(2*l2+1)/(4*M_PI);

  // The recursion skips forbidden multipoles and identically zero parities.
  memset(xi_out,0,npar*nls*nls*sizeof(flouble));
  if(parity==0) //The odd part will be added to the even one
    xi_extra=my_calloc(nls*nls,sizeof(flouble));
  for(l2=0;l2<=lmax;l2++) {
    xi_even[l2]=&(xi_out[nls*l2]);
    if(parity==0)
      xi_odd[l2]=&(xi_extra[nls*l2]);
    else if(parity==2)
      xi_odd[l2]=&(xi_out[nls*(nls+l2)]);
    else
      xi_odd[l2]=&(xi_out[nls*l2]);
  }

  nmt_coupling_def def={n1, n2, s1, s2, 1, &wl_mask,
                        (parity==-1) ? NULL : &xi_even,
                        (parity==1) ? NULL : &xi_odd};
  nmt_compute_couplings(lmax,lmax_mask,1,&def);

#pragma omp parallel for private(l3,ip)
  for(l2=0;l2<=lmax;l2++) {
    for(l3=0;l3<=lmax;l3++) {
      if(parity==0)
        xi_even[l2][l3]+=xi_odd[l2][l3];
      for(ip=0;ip<npar;ip++) {
        if((l2<lstart) || (l3<lstart))
          xi_out[nls*(nls*ip+l2)+l3]=0;
        else
          xi_out[nls*(nls*ip+l2)+l3]*=2*l3+1.;
      }
    }
  } //end omp parallel for

  free(wl_mask);
  free(xi_even);
  free(xi_odd);
  free(xi_extra);
}

void nmt_master_calculator_free(nmt_master_calculator *c)
{
  free_calculator(c,1);
}

static void free_calculator(nmt_master_calculator *c,int free_data)
{
  int ip, ic;

  if(c->has_00) {
    for(ic=0;ic<c->npcl;ic++) {
      if(free_data)
        free(c->xi_00[ic][0]);
      free(c->xi_00[ic]);
    }
    free(c->xi_00);
  }
  if(c->has_0s) {
    for(ic=0;ic<c->npcl;ic++) {
      for(ip=0;ip<c->npure_0s;ip++) {
        if(free_data)
          free(c->xi_0s[ic][ip][0]);
        free(c->xi_0s[ic][ip]);
      }
      free(c->xi_0s[ic]);
    }
    free(c->xi_0s);
  }
  if(c->has_ss) {
    for(ic=0;ic<c->npcl;ic++) {
      for(ip=0;ip<c->npure_ss;ip++) {
        if(free_data) {
          free(c->xi_pp[ic][ip][0]);
          free(c->xi_mm[ic][ip][0]);
        }
        free(c->xi_pp[ic][ip]);
        free(c->xi_mm[ic][ip]);
      }
      free(c->xi_pp[ic]);
      free(c->xi_mm[ic]);
    }
    free(c->xi_pp);
    free(c->xi_mm);
  }
  free(c);
}
