#include "config.h"
#include "utils.h"

void nmt_bins_free(nmt_binning_scheme *bins)
{
  int ii;
  if(bins!=NULL) {
    free(bins->nell_list);
    for(ii=0;ii<bins->n_bands;ii++) {
      free(bins->ell_list[ii]);
      free(bins->w_list[ii]);
      free(bins->f_ell[ii]);
    }
    free(bins->ell_list);
    free(bins->w_list);
    free(bins->f_ell);
    free(bins);
  }
}

nmt_binning_scheme *nmt_bins_constant(int nlb,int lmax,int is_l2)
{
  int ii;
  int nband_max=(lmax-1)/nlb;
  flouble w0=1./nlb;

  nmt_binning_scheme *bins=my_malloc(sizeof(nmt_binning_scheme));
  bins->ell_max=lmax;
  bins->n_bands=nband_max;
  bins->nell_list=my_calloc(nband_max,sizeof(int));
  bins->ell_list=my_malloc(nband_max*sizeof(int *));
  bins->w_list=my_malloc(nband_max*sizeof(flouble *));
  bins->f_ell=my_malloc(nband_max*sizeof(flouble *));

  for(ii=0;ii<nband_max;ii++) {
    int jj;
    bins->nell_list[ii]=nlb;
    bins->ell_list[ii]=my_malloc(nlb*sizeof(int));
    bins->w_list[ii]=my_malloc(nlb*sizeof(flouble));
    bins->f_ell[ii]=my_malloc(nlb*sizeof(flouble));
    for(jj=0;jj<nlb;jj++) {
      int ell=2+ii*nlb+jj;
      bins->ell_list[ii][jj]=ell;
      bins->w_list[ii][jj]=w0;
      if(is_l2)
	bins->f_ell[ii][jj]=ell*(ell+1.)/(2*M_PI);
      else
	bins->f_ell[ii][jj]=1;
    }
  }

  return bins;
}

nmt_binning_scheme *nmt_bins_create(int nell,int *bpws,int *ells,flouble *weights,
				    flouble *f_ell,int lmax)
{
  nmt_binning_scheme *bins;
  int ii,nband_max=0;

  for(ii=0;ii<nell;ii++) {
    if((ells[ii]<0) && (bpws[ii]>=0))
      report_error(NMT_ERROR_VALUE,"Multipoles must be non-negative\n");
    if(ells[ii]<=lmax) {
      if(bpws[ii]>nband_max)
	nband_max=bpws[ii];
    }
  }
  nband_max++;

  bins=my_malloc(sizeof(nmt_binning_scheme));
  bins->ell_max=lmax;
  bins->n_bands=nband_max;
  bins->nell_list=my_calloc(nband_max,sizeof(int));
  bins->ell_list=my_malloc(nband_max*sizeof(int *));
  bins->w_list=my_malloc(nband_max*sizeof(flouble *));
  bins->f_ell=my_malloc(nband_max*sizeof(flouble *));

  for(ii=0;ii<nell;ii++) {
    if(ells[ii]<=lmax) {
      if(bpws[ii]>=0)
	bins->nell_list[bpws[ii]]++;
    }
  }

  for(ii=0;ii<nband_max;ii++) {
    bins->ell_list[ii]=my_malloc(bins->nell_list[ii]*sizeof(int));
    bins->w_list[ii]=my_malloc(bins->nell_list[ii]*sizeof(flouble));
    bins->f_ell[ii]=my_malloc(bins->nell_list[ii]*sizeof(flouble));
  }

  for(ii=0;ii<nband_max;ii++)
    bins->nell_list[ii]=0;

  for(ii=0;ii<nell;ii++) {
    flouble f;
    int l=ells[ii];
    int b=bpws[ii];
    flouble w=weights[ii];
    if(f_ell==NULL)
      f=1;
    else
      f=f_ell[ii];

    if(l<=lmax) {
      if(b>=0) {
	bins->ell_list[b][bins->nell_list[b]]=l;
	bins->w_list[b][bins->nell_list[b]]=w;
	if(f<=0) //Prevent division by zero later on
	  bins->f_ell[b][bins->nell_list[b]]=1;
	else
	  bins->f_ell[b][bins->nell_list[b]]=f;
	bins->nell_list[b]++;
      }
    }
  }

  for(ii=0;ii<nband_max;ii++) {
    int jj;
    flouble norm=0;
    for(jj=0;jj<bins->nell_list[ii];jj++)
      norm+=bins->w_list[ii][jj];
    if(norm<=0)
      report_error(NMT_ERROR_BWEIGHT,"Weights in band %d are wrong\n",ii);
    for(jj=0;jj<bins->nell_list[ii];jj++)
      bins->w_list[ii][jj]/=norm;
  }

  return bins;
}

// Bins one row of the output of nmt_bin_mcm_oneside, before multiplying by the beams.
static void bin_mcm_row(nmt_binning_scheme *bin,int ncls,flouble *mcm_in,
			int ib,int icl,flouble *row)
{
  int i1;
  long jj;
  long nrow=((long)ncls)*(bin->ell_max+1);

  memset(row,0,nrow*sizeof(flouble));
  for(i1=0;i1<bin->nell_list[ib];i1++) {
    flouble wf=bin->f_ell[ib][i1]*bin->w_list[ib][i1];
    flouble *mcm_row=&(mcm_in[(((long)ncls)*bin->ell_list[ib][i1]+icl)*nrow]);
    for(jj=0;jj<nrow;jj++)
      row[jj]+=wf*mcm_row[jj];
  }
}

void nmt_bin_mcm_oneside(nmt_binning_scheme *bin,
			 int ncls,
			 flouble *mcm_in,
			 flouble *mcm_out,
			 flouble *beam1,
			 flouble *beam2)
{
#pragma omp parallel default(none)		\
  shared(bin,ncls,mcm_in,mcm_out,beam1,beam2)
  {
    int irow;
    int nls=bin->ell_max+1;

#pragma omp for schedule(dynamic)
    for(irow=0;irow<ncls*bin->n_bands;irow++) {
      int l2,icl2;
      flouble *row=&(mcm_out[((long)irow)*ncls*nls]);
      bin_mcm_row(bin,ncls,mcm_in,irow/ncls,irow%ncls,row);
      for(l2=0;l2<nls;l2++) {
	flouble beams=beam1[l2]*beam2[l2];
	for(icl2=0;icl2<ncls;icl2++)
	  row[l2*ncls+icl2]*=beams;
      }
    } //end omp for
  } //end omp parallel
}

void nmt_bin_mcm(nmt_binning_scheme *bin,
		 int ncls,
		 flouble *mcm_in,
		 flouble *mcm_out,
		 int norm_type,
		 flouble w2,
		 flouble *beam1,
		 flouble *beam2)
{
  int nout=ncls*bin->n_bands;
  memset(mcm_out,0,((long)nout)*nout*sizeof(flouble));

  if(norm_type!=0) { //FKP normalisation
    long ii;
    for(ii=0;ii<nout;ii++)
      mcm_out[ii*(nout+1)]=w2;
    return;
  }

  //Usual normalisation
#pragma omp parallel default(none)		\
  shared(bin,ncls,mcm_in,mcm_out,nout)		\
  shared(beam1,beam2)
  {
    int irow;
    flouble *row=my_malloc(((long)ncls)*(bin->ell_max+1)*sizeof(flouble));

#pragma omp for schedule(dynamic)
    for(irow=0;irow<nout;irow++) {
      int ib3,i3,icl;
      bin_mcm_row(bin,ncls,mcm_in,irow/ncls,irow%ncls,row);
      for(ib3=0;ib3<bin->n_bands;ib3++) {
	flouble *out=&(mcm_out[((long)irow)*nout+ib3*ncls]);
	for(i3=0;i3<bin->nell_list[ib3];i3++) {
	  int l3=bin->ell_list[ib3][i3];
	  flouble bf=beam1[l3]*beam2[l3]/bin->f_ell[ib3][i3];
	  for(icl=0;icl<ncls;icl++)
	    out[icl]+=row[l3*ncls+icl]*bf;
	}
      }
    } //end omp for
    free(row);
  } //end omp parallel
}

// Minimum size of the arrays for which it's worth starting several threads. Starting them for
// small arrays also slows down any subsequent multi-threaded linear algebra.
#define NMT_BIN_MIN_PARALLEL 100000

void nmt_bin_cls(nmt_binning_scheme *bin,int ncls,flouble *cls_in,flouble *cls_out)
{
  memset(cls_out,0,ncls*bin->n_bands*sizeof(flouble));

#pragma omp parallel default(none) \
  shared(bin,ncls,cls_in,cls_out) \
  if(((long)ncls)*(bin->ell_max+1)>NMT_BIN_MIN_PARALLEL)
  {
    int ib;

#pragma omp for schedule(dynamic)
    for(ib=0;ib<bin->n_bands;ib++) {
      int icl;
      for(icl=0;icl<ncls;icl++) {
	int il;
	int iband=ib*ncls+icl;
	cls_out[iband]=0;
	for(il=0;il<bin->nell_list[ib];il++) {
	  int l=bin->ell_list[ib][il];
	  flouble w=bin->w_list[ib][il];
	  flouble f=bin->f_ell[ib][il];
	  cls_out[iband]+=w*f*cls_in[l*ncls+icl];
	}
      }
    }
  } // end omp for
} // end omp parallel

void nmt_unbin_cls(nmt_binning_scheme *bin,int ncls,flouble *cls_in,flouble *cls_out)
{
  memset(cls_out,0,ncls*(bin->ell_max+1)*sizeof(flouble));

#pragma omp parallel default(none)		\
  shared(bin,ncls,cls_in,cls_out)		\
  if(((long)ncls)*(bin->ell_max+1)>NMT_BIN_MIN_PARALLEL)
  {
    int icl;
    int nls=bin->ell_max+1;

#pragma omp for schedule(dynamic)
    for(icl=0;icl<ncls;icl++) {
      int ib;
      for(ib=0;ib<bin->n_bands;ib++) {
	int il;
	flouble clb=cls_in[ib*ncls+icl];
	for(il=0;il<bin->nell_list[ib];il++) {
	  int l=bin->ell_list[ib][il];
	  cls_out[l*ncls+icl]=clb/bin->f_ell[ib][il];
	}
      }
    }
  } // end omp for
} // end omp parallel

void nmt_ell_eff(nmt_binning_scheme *bin,flouble *larr)
{
#pragma omp parallel default(none) \
  shared(bin,larr) if(bin->ell_max>NMT_BIN_MIN_PARALLEL)
  {
    int ib;

#pragma omp for schedule(dynamic)
    for(ib=0;ib<bin->n_bands;ib++) {
      int il;
      larr[ib]=0;
      for(il=0;il<bin->nell_list[ib];il++)
	larr[ib]+=bin->ell_list[ib][il]*bin->w_list[ib][il];
    }
  } // end omp for
} // end omp parallel
