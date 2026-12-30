#include "config.h"
#include "utils.h"

static void purify_generic_flat(nmt_field_flat *fl,flouble *mask,fcomplex **walm0,flouble **maps_in,fcomplex **alms_out)
{
  if(fl->pure_b || fl->pure_e) {
    nmt_purify_flat(fl,mask,walm0,maps_in,maps_in,alms_out);
  }
  else {
    int im1;
    for(im1=0;im1<fl->nmaps;im1++)
      fs_map_product(fl->fs,maps_in[im1],mask,maps_in[im1]);
    fs_map2alm(fl->fs,1,fl->spin,maps_in,alms_out);
  }
}

void nmt_workspace_flat_free(nmt_workspace_flat *w)
{
  int ii;
  gsl_permutation_free(w->coupling_matrix_perm);
  gsl_matrix_free(w->coupling_matrix_binned_gsl);
  for(ii=0;ii<w->ncls*w->bin->n_bands;ii++)
    free(w->coupling_matrix_unbinned[ii]);
  free(w->coupling_matrix_unbinned);
  for(ii=0;ii<w->ncls*w->bin->n_bands;ii++)
    free(w->coupling_matrix_binned[ii]);
  free(w->coupling_matrix_binned);
  free(w->n_cells);
  nmt_bins_flat_free(w->bin);
  nmt_flatsky_info_free(w->fs);
  free(w);
}

static nmt_workspace_flat *nmt_workspace_flat_new(int ncls,nmt_flatsky_info *fs,
						  nmt_binning_scheme_flat *bin,
						  flouble lmn_x,flouble lmx_x,
						  flouble lmn_y,flouble lmx_y,int is_teb)
{
  int ii;
  nmt_workspace_flat *w=my_malloc(sizeof(nmt_workspace_flat));
  w->is_teb=is_teb;
  w->ncls=ncls;

  w->ellcut_x[0]=lmn_x;
  w->ellcut_x[1]=lmx_x;
  w->ellcut_y[0]=lmn_y;
  w->ellcut_y[1]=lmx_y;

  w->bin=nmt_bins_flat_create(bin->n_bands,bin->ell_0_list,bin->ell_f_list);
  w->lmax=w->bin->ell_f_list[w->bin->n_bands-1];

  w->fs=nmt_flatsky_info_alloc(fs->nx,fs->ny,fs->lx,fs->ly);

  w->n_cells=my_calloc(w->bin->n_bands,sizeof(int));

  w->coupling_matrix_unbinned=my_malloc(w->ncls*w->bin->n_bands*sizeof(flouble *));
  for(ii=0;ii<w->ncls*w->bin->n_bands;ii++)
    w->coupling_matrix_unbinned[ii]=my_calloc(w->ncls*w->fs->n_ell,sizeof(flouble));

  w->coupling_matrix_binned=my_malloc(w->ncls*w->bin->n_bands*sizeof(flouble *));
  for(ii=0;ii<w->ncls*w->bin->n_bands;ii++)
    w->coupling_matrix_binned[ii]=my_calloc(w->ncls*w->bin->n_bands,sizeof(flouble));

  w->coupling_matrix_binned_gsl=gsl_matrix_alloc(w->ncls*w->bin->n_bands,w->ncls*w->bin->n_bands);
  w->coupling_matrix_perm=gsl_permutation_alloc(w->ncls*w->bin->n_bands);

  return w;
}

static int check_flatsky_infos(nmt_flatsky_info *fs1,nmt_flatsky_info *fs2)
{
  if(fs1->nx!=fs2->nx) return 1;
  if(fs1->ny!=fs2->ny) return 1;
  if(fs1->lx!=fs2->lx) return 1;
  if(fs1->ly!=fs2->ly) return 1;
  return 0;
}

nmt_workspace_flat *nmt_compute_coupling_matrix_flat(nmt_field_flat *fl1,nmt_field_flat *fl2,
						     nmt_binning_scheme_flat *bin,
						     flouble lmn_x,flouble lmx_x,
						     flouble lmn_y,flouble lmx_y,int is_teb)
{
  if(check_flatsky_infos(fl1->fs,fl2->fs))
    report_error(NMT_ERROR_CONSISTENT_RESO,"Can only correlate fields defined on the same pixels!\n");

  int n_cl=fl1->nmaps*fl2->nmaps;
  if(is_teb) {
    if(!((fl1->spin==0) && (fl2->spin!=0)))
      report_error(NMT_ERROR_INCONSISTENT,"For T-E-B MCM the first input field must be spin-0 and the second spin-!=0\n");
    n_cl=7;
  }

  int spin_1, spin_2;
  if(fl1->spin==0) {
    if(fl2->spin==0) {
      spin_1=0; spin_2=0;
    }
    else {
      spin_1=fl2->spin; spin_2=0;
    }
  }
  else {
    spin_1=fl1->spin;
    spin_2=fl2->spin;
  }
  if(n_cl==7)
    spin_2=spin_1;

  int ii;
  nmt_workspace_flat *w=nmt_workspace_flat_new(n_cl,fl1->fs,bin,
					       lmn_x,lmx_x,lmn_y,lmx_y,is_teb);
  nmt_flatsky_info *fs=fl1->fs;
  w->pe1=fl1->pure_e;
  w->pe2=fl2->pure_e;
  w->pb1=fl1->pure_b;
  w->pb2=fl2->pure_b;

  fcomplex *cmask1,*cmask2;
  flouble *maskprod,*beamprod;
  flouble *cosarr1=NULL,*sinarr1=NULL,*cosarr2=NULL,*sinarr2=NULL,*kmodarr;
  int *i_band,*i_band_nocut,*i_ring;
  cmask1=dftw_malloc(fs->ny*(fs->nx/2+1)*sizeof(fcomplex));
  fs_map2alm(fl1->fs,1,0,&(fl1->mask),&cmask1);
  if(fl1==fl2)
    cmask2=cmask1;
  else {
    cmask2=dftw_malloc(fs->ny*(fs->nx/2+1)*sizeof(fcomplex));
    fs_map2alm(fl2->fs,1,0,&(fl2->mask),&cmask2);
  }
  i_ring=my_malloc(w->fs->npix*sizeof(int));
  i_band=my_malloc(w->fs->npix*sizeof(int));
  maskprod=my_malloc(w->fs->npix*sizeof(flouble));
  i_band_nocut=my_malloc(w->fs->npix*sizeof(int));
  kmodarr=dftw_malloc(w->fs->npix*sizeof(flouble));
  beamprod=dftw_malloc(w->fs->npix*sizeof(flouble));
  if(w->ncls>1) {
    cosarr1=dftw_malloc(w->fs->npix*sizeof(flouble));
    sinarr1=dftw_malloc(w->fs->npix*sizeof(flouble));
    cosarr2=dftw_malloc(w->fs->npix*sizeof(flouble));
    sinarr2=dftw_malloc(w->fs->npix*sizeof(flouble));
  }

  int *x_out_range,*y_out_range;
  x_out_range=my_calloc(fs->nx,sizeof(int));
  y_out_range=my_calloc(fs->ny,sizeof(int));
  for(ii=0;ii<fs->nx;ii++) {
    flouble k;
    if(2*ii<=fs->nx) k=ii*2*M_PI/fs->lx;
    else k=-(fs->nx-ii)*2*M_PI/fs->lx;
    if((k<=w->ellcut_x[1]) && (k>=w->ellcut_x[0]))
      x_out_range[ii]=1;
  }
  for(ii=0;ii<fs->ny;ii++) {
    flouble k;
    if(2*ii<=fs->ny) k=ii*2*M_PI/fs->ly;
    else k=-(fs->ny-ii)*2*M_PI/fs->ly;
    if((k<=w->ellcut_y[1]) && (k>=w->ellcut_y[0]))
      y_out_range[ii]=1;
  }

#pragma omp parallel default(none)				\
  shared(fl1,fl2,fs,cmask1,cmask2,w,i_ring,i_band,i_band_nocut)	\
  shared(cosarr1,sinarr1,cosarr2,sinarr2,kmodarr,spin_1,spin_2) \
  shared(beamprod,maskprod,x_out_range,y_out_range)
  {
    flouble dkx=2*M_PI/fs->lx;
    flouble dky=2*M_PI/fs->ly;
    int iy1,ix1;
    int *n_cells_thr=my_calloc(w->bin->n_bands,sizeof(int));
    gsl_interp_accel *intacc_beam=gsl_interp_accel_alloc();

#pragma omp for
    for(iy1=0;iy1<fs->ny;iy1++) {
      flouble ky;
      int ik=0;
      if(2*iy1<=fs->ny)
	ky=iy1*dky;
      else
	ky=-(fs->ny-iy1)*dky;
      for(ix1=0;ix1<fs->nx;ix1++) {
	flouble kx,kmod,beam1,beam2;
	int ix_here,index_here,index;
	index=ix1+fs->nx*iy1;
	if(2*ix1<=fs->nx) {
	  kx=ix1*dkx;
	  ix_here=ix1;
	}
	else {
	  kx=-(fs->nx-ix1)*dkx;
	  ix_here=fs->nx-ix1;
	}
	// The real FFT stores only kx>=0. For negative kx reflect both axes.
	int iy_here=(ix_here==ix1 || iy1==0) ? iy1 : fs->ny-iy1;
	index_here=ix_here+(fs->nx/2+1)*iy_here;
	
	maskprod[index]=(creal(cmask1[index_here])*creal(cmask2[index_here])+
			 cimag(cmask1[index_here])*cimag(cmask2[index_here]));

	kmod=sqrt(kx*kx+ky*ky);
	beam1=nmt_k_function_eval(fl1->beam,kmod,intacc_beam);
	beam2=nmt_k_function_eval(fl2->beam,kmod,intacc_beam);	
	kmodarr[index]=kmod;
	beamprod[index]=beam1*beam2;
	ik=nmt_bins_flat_search_fast(w->bin,kmod,ik);
	
	if(y_out_range[iy1] || x_out_range[ix1])
	  i_band[index]=-1;
	else {
	  if(ik>=0) {
	    i_band[index]=ik;
	    n_cells_thr[ik]++;
	  }
	  else
	    i_band[index]=-1;
	}
	i_band_nocut[index]=ik;
	i_ring[index]=(int)(kmod*w->fs->i_dell);
	if((i_ring[index]<0) || (i_ring[index]>=w->fs->n_ell))
	  i_ring[index]=-1;
	if(w->ncls>1) {
          int spin;
	  flouble c,s,csphi,ssphi;
	  if(kmod>0) {
	    c=kx/kmod;
	    s=ky/kmod;
	  }
	  else {
	    c=1.;
	    s=0.;
	  }

          spin=0; csphi=1; ssphi=0;
          while(spin<spin_1) {
            flouble c2=csphi*c-ssphi*s;
            flouble s2=ssphi*c+csphi*s;
            csphi=c2;
            ssphi=s2;
            spin++;
          }
	  cosarr1[index]=csphi;
	  sinarr1[index]=ssphi;

          if(spin_2 != spin_1) {
            spin=0; csphi=1; ssphi=0;
            while(spin<spin_2) {
              flouble c2=csphi*c-ssphi*s;
              flouble s2=ssphi*c+csphi*s;
              csphi=c2;
              ssphi=s2;
              spin++;
            }
            cosarr2[index]=csphi;
            sinarr2[index]=ssphi;
          }
          else {
            cosarr2[index]=cosarr1[index];
            sinarr2[index]=sinarr1[index];
          }
	}
      }
    } //end omp for

#pragma omp critical
    {
      for(iy1=0;iy1<w->bin->n_bands;iy1++)
	w->n_cells[iy1]+=n_cells_thr[iy1];
    } //end omp critical
    free(n_cells_thr);
    gsl_interp_accel_free(intacc_beam);
  } //end omp parallel
  free(x_out_range);
  free(y_out_range);

  //Factors multiplying the mask power spectrum for each field: [is_pure]
  int fcos[2]={NMT_FLAT_COS,NMT_FLAT_PURE};
  int fsin[2]={NMT_FLAT_SIN,NMT_FLAT_ZERO};
  int nel=0,icl1[49],icl2[49];
  nmt_flat_element el[49];
#define ADD_ELEMENT(i1,i2,t1,t2,sgn) {					\
    icl1[nel]=i1; icl2[nel]=i2;						\
    el[nel].type1=t1; el[nel].type2=t2; el[nel].sign=sgn; nel++;	\
  }
  if((w->ncls==1) || (w->ncls==7))
    ADD_ELEMENT(0,0,NMT_FLAT_ONE,NMT_FLAT_ONE,1); //TT,TT
  if((w->ncls==2) || (w->ncls==7)) {
    int i0=(w->ncls==7) ? 1 : 0;
    int pe=w->pe1+w->pe2,pb=w->pb1+w->pb2;
    ADD_ELEMENT(i0+0,i0+0,fcos[pe],NMT_FLAT_ONE,1); //TE,TE
    ADD_ELEMENT(i0+0,i0+1,fsin[pe],NMT_FLAT_ONE,-1); //TE,TB
    ADD_ELEMENT(i0+1,i0+0,fsin[pb],NMT_FLAT_ONE,1); //TB,TE
    ADD_ELEMENT(i0+1,i0+1,fcos[pb],NMT_FLAT_ONE,1); //TB,TB
  }
  if((w->ncls==4) || (w->ncls==7)) {
    int i0=(w->ncls==7) ? 3 : 0;
    int ip1,ip2,iq1,iq2;
    int pure1[2]={w->pe1,w->pb1},pure2[2]={w->pe2,w->pb2};
    if(w->ncls==7) {
      pure1[0]=w->pe2; pure1[1]=w->pb2;
    }
    //For each field, the coupling between polarizations p and q is cos for p=q,
    //-sin for E,B, and sin for B,E.
    for(ip1=0;ip1<2;ip1++) {
      for(ip2=0;ip2<2;ip2++) {
	for(iq1=0;iq1<2;iq1++) {
	  for(iq2=0;iq2<2;iq2++) {
	    int t1=(ip1==iq1) ? fcos[pure1[ip1]] : fsin[pure1[ip1]];
	    int t2=(ip2==iq2) ? fcos[pure2[ip2]] : fsin[pure2[ip2]];
	    int sgn=((ip1<iq1) ? -1 : 1)*((ip2<iq2) ? -1 : 1);
	    ADD_ELEMENT(i0+2*ip1+ip2,i0+2*iq1+iq2,t1,t2,sgn);
	  }
	}
      }
    }
  }
#undef ADD_ELEMENT

  flouble *cs1[2]={cosarr1,sinarr1},*cs2[2]={cosarr2,sinarr2};
  int nb2[2]={w->fs->n_ell,w->bin->n_bands};
  int *i_b2[2]={i_ring,i_band_nocut};
  flouble *coup[2],**coup_p=coup;
  for(ii=0;ii<2;ii++)
    coup[ii]=my_calloc(((long)nel)*w->bin->n_bands*nb2[ii],sizeof(flouble));
  nmt_compute_couplings_flat(fs,1,&maskprod,cs1,cs2,spin_1==spin_2,kmodarr,beamprod,
			     w->bin->n_bands,i_band,2,nb2,i_b2,nel,el,&coup_p);

  for(ii=0;ii<nel;ii++) {
    int ib1,ib2;
    for(ib1=0;ib1<w->bin->n_bands;ib1++) {
      long i0=((long)ii)*w->bin->n_bands+ib1;
      for(ib2=0;ib2<nb2[0];ib2++)
	w->coupling_matrix_unbinned[w->ncls*ib1+icl1[ii]][w->ncls*ib2+icl2[ii]]=coup[0][i0*nb2[0]+ib2];
      for(ib2=0;ib2<nb2[1];ib2++)
	w->coupling_matrix_binned[w->ncls*ib1+icl1[ii]][w->ncls*ib2+icl2[ii]]=coup[1][i0*nb2[1]+ib2];
    }
  }
  free(coup[0]);
  free(coup[1]);

#pragma omp parallel default(none) \
  shared(w,fs)
  {
    int il1;
    flouble fac_norm=4*M_PI*M_PI/(fs->lx*fs->lx*fs->ly*fs->ly);

#pragma omp for
    for(il1=0;il1<w->bin->n_bands;il1++) {
      int icl1;
      flouble norm;
      if(w->n_cells[il1]>0)
	norm=fac_norm/w->n_cells[il1];
      else
	norm=0;
      for(icl1=0;icl1<w->ncls;icl1++) {
	int il2;
	for(il2=0;il2<w->fs->n_ell;il2++) {
	  int icl2;
	  for(icl2=0;icl2<w->ncls;icl2++)
	    w->coupling_matrix_unbinned[w->ncls*il1+icl1][w->ncls*il2+icl2]*=norm;
	}
	for(il2=0;il2<w->bin->n_bands;il2++) {
	  int icl2;
	  for(icl2=0;icl2<w->ncls;icl2++)
	    w->coupling_matrix_binned[w->ncls*il1+icl1][w->ncls*il2+icl2]*=norm;
	}
      }
    } //end omp for
  } //end omp parallel

  int icl_a,icl_b,ib2,ib3,sig;
  for(icl_a=0;icl_a<w->ncls;icl_a++) {
    for(icl_b=0;icl_b<w->ncls;icl_b++) {
      for(ib2=0;ib2<w->bin->n_bands;ib2++) {
	for(ib3=0;ib3<w->bin->n_bands;ib3++) {
	  gsl_matrix_set(w->coupling_matrix_binned_gsl,w->ncls*ib2+icl_a,w->ncls*ib3+icl_b,
			 w->coupling_matrix_binned[w->ncls*ib2+icl_a][w->ncls*ib3+icl_b]);
	}
      }
    }
  }
  gsl_linalg_LU_decomp(w->coupling_matrix_binned_gsl,w->coupling_matrix_perm,&sig);

  dftw_free(cmask1);
  if(fl1!=fl2)
    dftw_free(cmask2);
  free(i_ring);
  free(i_band);
  free(i_band_nocut);
  dftw_free(kmodarr);
  dftw_free(beamprod);
  free(maskprod);
  if(w->ncls>1) {
    dftw_free(cosarr1);
    dftw_free(sinarr1);
    dftw_free(cosarr2);
    dftw_free(sinarr2);
  }

  return w;
}

// Linear combination of the Fourier coefficients of a set of templates
static void combine_templates_flat(nmt_field_flat *fl,double *coeffs,fcomplex **alm_out)
{
  int it,im;
  long ip,nmodes=fl->fs->ny*((long)(fl->fs->nx/2+1));
  for(im=0;im<fl->nmaps;im++) {
    fs_zero_alm(fl->fs,alm_out[im]);
    for(it=0;it<fl->ntemp;it++) {
      flouble c=coeffs[it];
      fcomplex *alm=fl->a_temp[it][im];
#pragma omp parallel for
      for(ip=0;ip<nmodes;ip++)
	alm_out[im][ip]+=c*alm[ip];
    }
  }
}

void nmt_compute_deprojection_bias_flat(nmt_field_flat *fl1,nmt_field_flat *fl2,
					nmt_binning_scheme_flat *bin,
					flouble lmn_x,flouble lmx_x,flouble lmn_y,flouble lmx_y,
					int nl_prop,flouble *l_prop,flouble **cl_proposal,
					flouble **cl_bias)
{
  if(fl1->lite || fl2->lite)
    report_error(NMT_ERROR_LITE,"No deprojection bias for lightweight fields!\n");

  //Placeholder
  int ii;
  long ip;
  int nspec=fl1->nmaps*fl2->nmaps;
  flouble **cl_dum=my_malloc(nspec*sizeof(flouble *));
  nmt_k_function **cl_proposal_f=my_malloc(nspec*sizeof(nmt_k_function *));
  for(ii=0;ii<nspec;ii++) {
    cl_dum[ii]=my_calloc(bin->n_bands,sizeof(flouble));
    cl_proposal_f[ii]=nmt_k_function_alloc(nl_prop,l_prop,cl_proposal[ii],cl_proposal[ii][0],0,0);
    for(ip=0;ip<bin->n_bands;ip++)
      cl_bias[ii][ip]=0;
  }

  if(check_flatsky_infos(fl1->fs,fl2->fs))
    report_error(NMT_ERROR_CONSISTENT_RESO,"Can only correlate fields defined on the same pixels!\n");

  //TODO: if fl1=fl2 F2=F3
  //Allocate dummy maps and alms
  flouble **map_1_dum=my_malloc(fl1->nmaps*sizeof(flouble *));
  fcomplex **alm_1_dum=my_malloc(fl1->nmaps*sizeof(fcomplex *));
  for(ii=0;ii<fl1->nmaps;ii++) {
    map_1_dum[ii]=dftw_malloc(fl1->npix*sizeof(flouble));
    alm_1_dum[ii]=dftw_malloc(fl1->fs->ny*(fl1->fs->nx/2+1)*sizeof(fcomplex));
  }
  flouble **map_2_dum=my_malloc(fl2->nmaps*sizeof(flouble *));
  fcomplex **alm_2_dum=my_malloc(fl2->nmaps*sizeof(fcomplex *));
  for(ii=0;ii<fl2->nmaps;ii++) {
    map_2_dum[ii]=dftw_malloc(fl2->npix*sizeof(flouble));
    alm_2_dum[ii]=dftw_malloc(fl2->fs->ny*(fl2->fs->nx/2+1)*sizeof(fcomplex));
  }

  //Combinations of templates
  fcomplex **alm_1_comb=my_malloc(fl1->nmaps*sizeof(fcomplex *));
  for(ii=0;ii<fl1->nmaps;ii++)
    alm_1_comb[ii]=dftw_malloc(fl1->fs->ny*(fl1->fs->nx/2+1)*sizeof(fcomplex));
  fcomplex **alm_2_comb=my_malloc(fl2->nmaps*sizeof(fcomplex *));
  for(ii=0;ii<fl2->nmaps;ii++)
    alm_2_comb[ii]=dftw_malloc(fl2->fs->ny*(fl2->fs->nx/2+1)*sizeof(fcomplex));
  double *coeffs=my_malloc((NMT_MAX(fl1->ntemp,fl2->ntemp)+1)*sizeof(double));

  int iti,itj,im1,im2;
  flouble *mat_prod=NULL; //Int[f^iT*v*DFT^-1[C^ab*DFT[w*g^j]]]
  if((fl1->ntemp>0) && (fl2->ntemp>0))
    mat_prod=my_calloc(fl1->ntemp*fl2->ntemp,sizeof(flouble));

  for(itj=0;itj<fl2->ntemp;itj++) {
    //w*g^j
    for(im2=0;im2<fl2->nmaps;im2++)
      fs_map_product(fl2->fs,fl2->temp[itj][im2],fl2->mask,map_2_dum[im2]);
    //DFT[w*g^j]
    fs_map2alm(fl2->fs,1,fl2->spin,map_2_dum,alm_2_dum);
    //C^ab*DFT[w*g^j]
    for(im1=0;im1<fl1->nmaps;im1++) {
      fs_zero_alm(fl1->fs,alm_1_dum[im1]);
      for(im2=0;im2<fl2->nmaps;im2++)
	fs_alter_alm(fl2->fs,-1.,alm_2_dum[im2],alm_1_dum[im1],cl_proposal_f[im1*fl2->nmaps+im2],1);
    }
    //DFT^-1[C^ab*DFT[w*g^j]]
    fs_alm2map(fl1->fs,1,fl1->spin,map_1_dum,alm_1_dum);
    if(mat_prod!=NULL) {
      flouble *map_prod=dftw_malloc(fl1->npix*sizeof(flouble));
      for(im1=0;im1<fl1->nmaps;im1++) {
	fs_map_product(fl1->fs,map_1_dum[im1],fl1->mask,map_prod);
	for(iti=0;iti<fl1->ntemp;iti++)
	  mat_prod[iti*fl2->ntemp+itj]+=fs_map_dot(fl1->fs,map_prod,fl1->temp[iti][im1]);
      }
      dftw_free(map_prod);
    }
    //DFT[v*DFT^-1[C^ab*DFT[w*g^j]]]
    purify_generic_flat(fl1,fl1->mask,fl1->a_mask,map_1_dum,alm_1_dum);
    //Sum_im(DFT[v*DFT^-1[C^ab*DFT[w*g^j]]]*N_ij*g^i*)/(2l+1)
    for(iti=0;iti<fl2->ntemp;iti++)
      coeffs[iti]=gsl_matrix_get(fl2->matrix_M,iti,itj);
    combine_templates_flat(fl2,coeffs,alm_2_comb);
    fs_alm2cl(fl1->fs,bin,alm_1_dum,alm_2_comb,fl1->spin,fl2->spin,cl_dum,
	      lmn_x,lmx_x,lmn_y,lmx_y);
    for(im1=0;im1<nspec;im1++) {
      for(ip=0;ip<bin->n_bands;ip++)
	cl_bias[im1][ip]-=cl_dum[im1][ip];
    }
  }

  for(itj=0;itj<fl1->ntemp;itj++) {
    //v*f^j
    for(im1=0;im1<fl1->nmaps;im1++)
      fs_map_product(fl1->fs,fl1->temp[itj][im1],fl1->mask,map_1_dum[im1]);
    //DFT[v*f^j]
    fs_map2alm(fl1->fs,1,fl1->spin,map_1_dum,alm_1_dum);
    //C^abT*DFT[v*f^j]
    for(im2=0;im2<fl2->nmaps;im2++) {
      fs_zero_alm(fl2->fs,alm_2_dum[im2]);
      for(im1=0;im1<fl1->nmaps;im1++)
	fs_alter_alm(fl1->fs,-1.,alm_1_dum[im1],alm_2_dum[im2],cl_proposal_f[im1*fl2->nmaps+im2],1);
    }
    //DFT^-1[C^abT*DFT[v*f^j]]
    fs_alm2map(fl2->fs,1,fl2->spin,map_2_dum,alm_2_dum);
    //DFT[w*DFT^-1[C^abT*DFT[v*f^j]]]
    purify_generic_flat(fl2,fl2->mask,fl2->a_mask,map_2_dum,alm_2_dum);
    //Sum_im(M_ij*f^i*DFT[w*DFT^-1[C^abT*DFT[v*f^j]]]^*)/(2l+1)
    for(iti=0;iti<fl1->ntemp;iti++)
      coeffs[iti]=gsl_matrix_get(fl1->matrix_M,iti,itj);
    combine_templates_flat(fl1,coeffs,alm_1_comb);
    fs_alm2cl(fl1->fs,bin,alm_1_comb,alm_2_dum,fl1->spin,fl2->spin,cl_dum,
	      lmn_x,lmx_x,lmn_y,lmx_y);
    for(im1=0;im1<nspec;im1++) {
      for(ip=0;ip<bin->n_bands;ip++)
	cl_bias[im1][ip]-=cl_dum[im1][ip];
    }
  }

  if(mat_prod!=NULL) {
    int itp,itq;
    for(itp=0;itp<fl2->ntemp;itp++) {
      //Sum_im(Sum_jq(M_ij*prod_jq*N_qp)*f^i*g^p*)/(2l+1)
      for(iti=0;iti<fl1->ntemp;iti++) {
	coeffs[iti]=0;
	for(itj=0;itj<fl1->ntemp;itj++) {
	  double mij=gsl_matrix_get(fl1->matrix_M,iti,itj);
	  for(itq=0;itq<fl2->ntemp;itq++)
	    coeffs[iti]+=mij*mat_prod[itj*fl2->ntemp+itq]*gsl_matrix_get(fl2->matrix_M,itp,itq);
	}
      }
      combine_templates_flat(fl1,coeffs,alm_1_comb);
      fs_alm2cl(fl1->fs,bin,alm_1_comb,fl2->a_temp[itp],fl1->spin,fl2->spin,cl_dum,
		lmn_x,lmx_x,lmn_y,lmx_y);
      for(im1=0;im1<nspec;im1++) {
	for(ip=0;ip<bin->n_bands;ip++)
	  cl_bias[im1][ip]+=cl_dum[im1][ip];
      }
    }
    free(mat_prod);
  }

  free(coeffs);
  for(ii=0;ii<fl1->nmaps;ii++)
    dftw_free(alm_1_comb[ii]);
  free(alm_1_comb);
  for(ii=0;ii<fl2->nmaps;ii++)
    dftw_free(alm_2_comb[ii]);
  free(alm_2_comb);
  for(ii=0;ii<fl1->nmaps;ii++) {
    dftw_free(map_1_dum[ii]);
    dftw_free(alm_1_dum[ii]);
  }
  free(map_1_dum);
  free(alm_1_dum);
  for(ii=0;ii<fl2->nmaps;ii++) {
    dftw_free(map_2_dum[ii]);
    dftw_free(alm_2_dum[ii]);
  }
  free(map_2_dum);
  free(alm_2_dum);
  for(ii=0;ii<nspec;ii++) {
    free(cl_dum[ii]);
    nmt_k_function_free(cl_proposal_f[ii]);
  }
  free(cl_proposal_f);
  free(cl_dum);

  return;
}

void nmt_couple_cl_l_flat_fast(nmt_workspace_flat *w,int nl,flouble *larr,flouble **cl_in,flouble **cl_out)
{
  int ii;
  flouble *cl_in_rings=my_calloc(w->ncls*w->fs->n_ell,sizeof(flouble));
  int *n_cells=my_calloc(w->fs->n_ell,sizeof(int));
  nmt_k_function **fcl=my_malloc(w->ncls*sizeof(nmt_k_function *));

  for(ii=0;ii<w->ncls;ii++)
    fcl[ii]=nmt_k_function_alloc(nl,larr,cl_in[ii],cl_in[ii][0],0.,0);

  //Interpolate input power spectrum onto grid and bin into rings
#pragma omp parallel default(none)		\
  shared(w,fcl,cl_in_rings,n_cells)
  {
    int iy1,ix1;
    flouble dkx=2*M_PI/w->fs->lx;
    flouble dky=2*M_PI/w->fs->ly;
    flouble *cl_in_rings_thr=my_calloc(w->ncls*w->fs->n_ell,sizeof(flouble));
    int *n_cells_thr=my_calloc(w->fs->n_ell,sizeof(int));
    gsl_interp_accel *intacc=gsl_interp_accel_alloc();

#pragma omp for
    for(iy1=0;iy1<w->fs->ny;iy1++) {
      flouble ky;
      if(2*iy1<=w->fs->ny)
	ky=iy1*dky;
      else
	ky=-(w->fs->ny-iy1)*dky;
      for(ix1=0;ix1<w->fs->nx;ix1++) {
	flouble kx,kmod;
	int ir;
	if(2*ix1<=w->fs->nx)
	  kx=ix1*dkx;
	else
	  kx=-(w->fs->nx-ix1)*dkx;
	kmod=sqrt(kx*kx+ky*ky);
	ir=(int)(kmod*w->fs->i_dell);
	if(ir<w->fs->n_ell) {
	  int ic,ind0=ir*w->ncls;
	  n_cells_thr[ir]++;
	  for(ic=0;ic<w->ncls;ic++)
	    cl_in_rings_thr[ind0+ic]+=nmt_k_function_eval(fcl[ic],kmod,intacc);
	}
      }
    } //end omp for

#pragma omp critical
    {
      for(iy1=0;iy1<w->fs->n_ell;iy1++)
	n_cells[iy1]+=n_cells_thr[iy1];
      for(iy1=0;iy1<w->fs->n_ell*w->ncls;iy1++)
	cl_in_rings[iy1]+=cl_in_rings_thr[iy1];
    } //end omp critical
    
    free(cl_in_rings_thr);
    free(n_cells_thr);
    gsl_interp_accel_free(intacc);
  } //end omp parallel

  for(ii=0;ii<w->fs->n_ell;ii++) {
    int ic;
    for(ic=0;ic<w->ncls;ic++) {
      if(n_cells[ii]>0) 
	cl_in_rings[ii*w->ncls+ic]/=n_cells[ii];
    }
  }

  //Convolve with mode-coupling matrix
  for(ii=0;ii<w->ncls;ii++) {
    int i1;
    for(i1=0;i1<w->bin->n_bands;i1++) {
      int ind2,ind1=i1*w->ncls+ii;
      cl_out[ii][i1]=0;
      for(ind2=0;ind2<w->ncls*w->fs->n_ell;ind2++)
	cl_out[ii][i1]+=w->coupling_matrix_unbinned[ind1][ind2]*cl_in_rings[ind2];
    }
  }

  //Free up
  free(cl_in_rings);
  free(n_cells);
  for(ii=0;ii<w->ncls;ii++)
    nmt_k_function_free(fcl[ii]);
  free(fcl);
}

void nmt_decouple_cl_l_flat(nmt_workspace_flat *w,flouble **cl_in,flouble **cl_noise_in,
			    flouble **cl_bias,flouble **cl_out)
{
  int icl,ib2;
  gsl_vector *dl_map_bad_b=gsl_vector_alloc(w->ncls*w->bin->n_bands);
  gsl_vector *dl_map_good_b=gsl_vector_alloc(w->ncls*w->bin->n_bands);

  //Bin coupled power spectrum
  for(icl=0;icl<w->ncls;icl++) {
    for(ib2=0;ib2<w->bin->n_bands;ib2++) {
      gsl_vector_set(dl_map_bad_b,w->ncls*ib2+icl,
		     cl_in[icl][ib2]-cl_noise_in[icl][ib2]-cl_bias[icl][ib2]);
    }
  }
  
  gsl_linalg_LU_solve(w->coupling_matrix_binned_gsl,w->coupling_matrix_perm,dl_map_bad_b,dl_map_good_b);
  for(icl=0;icl<w->ncls;icl++) {
    for(ib2=0;ib2<w->bin->n_bands;ib2++)
      cl_out[icl][ib2]=gsl_vector_get(dl_map_good_b,w->ncls*ib2+icl);
  }

  gsl_vector_free(dl_map_bad_b);
  gsl_vector_free(dl_map_good_b);
}

void nmt_compute_coupled_cell_flat(nmt_field_flat *fl1,nmt_field_flat *fl2,
				   nmt_binning_scheme_flat *bin,flouble **cl_out,
				   flouble lmn_x,flouble lmx_x,flouble lmn_y,flouble lmx_y)
{
  if(fl1->mask_only || fl2->mask_only)
    report_error(NMT_ERROR_LITE,"Can't correlate mapless fields!\n");

  if(check_flatsky_infos(fl1->fs,fl2->fs))
    report_error(NMT_ERROR_CONSISTENT_RESO,"Can only correlate fields defined on the same pixels!\n");
  fs_alm2cl(fl1->fs,bin,fl1->alms,fl2->alms,fl1->spin,fl2->spin,cl_out,lmn_x,lmx_x,lmn_y,lmx_y);
}

nmt_workspace_flat *nmt_compute_power_spectra_flat(nmt_field_flat *fl1,nmt_field_flat *fl2,
						   nmt_binning_scheme_flat *bin,
						   flouble lmn_x,flouble lmx_x,
						   flouble lmn_y,flouble lmx_y,
						   nmt_workspace_flat *w0,flouble **cl_noise,
						   int nl_prop,flouble *l_prop,flouble **cl_prop,
						   flouble **cl_out)
{
  int ii;
  flouble **cl_bias,**cl_data;
  nmt_workspace_flat *w;

  if(w0==NULL)
    w=nmt_compute_coupling_matrix_flat(fl1,fl2,bin,lmn_x,lmx_x,lmn_y,lmx_y,0);
  else {
    w=w0;
    if((check_flatsky_infos(fl1->fs,w->fs)) || (check_flatsky_infos(fl2->fs,w->fs)))
      report_error(NMT_ERROR_CONSISTENT_RESO,"Input workspace has different pixels!\n");
    if(bin->n_bands!=w->bin->n_bands)
      report_error(NMT_ERROR_CONSISTENT_RESO,"Input workspace has different bandpowers!\n");
  }

  cl_bias=my_malloc(w->ncls*sizeof(flouble *));
  cl_data=my_malloc(w->ncls*sizeof(flouble *));
  for(ii=0;ii<w->ncls;ii++) {
    cl_bias[ii]=my_calloc(w->bin->n_bands,sizeof(flouble));
    cl_data[ii]=my_calloc(w->bin->n_bands,sizeof(flouble));
  }
  nmt_compute_coupled_cell_flat(fl1,fl2,bin,cl_data,lmn_x,lmx_x,lmn_y,lmx_y);
  nmt_compute_deprojection_bias_flat(fl1,fl2,bin,lmn_x,lmx_x,lmn_y,lmx_y,
				     nl_prop,l_prop,cl_prop,cl_bias);
  nmt_decouple_cl_l_flat(w,cl_data,cl_noise,cl_bias,cl_out);
  for(ii=0;ii<w->ncls;ii++) {
    free(cl_bias[ii]);
    free(cl_data[ii]);
  }
  free(cl_bias);
  free(cl_data);

  return w;
}
