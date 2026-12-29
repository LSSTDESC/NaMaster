#include "config.h"
#include "utils.h"

/*
 * Flat-sky mode-coupling coefficients. These are sums of the form
 *
 *   sum_{k1 in b1} sum_{k2 in b2} M(k1-k2) T_1(k1,k2) T_2(k1,k2) W(k2)
 *
 * where M is the mask power spectrum, and the T_i are 1, cos(s_i*(phi_1-phi_2)),
 * sin(s_i*(phi_1-phi_2)) or, for purified fields, (k2/k1)^2. Each T_i is a sum of products of
 * a function of k1 and a function of k2. For each b1, the sum over k1 is therefore a
 * convolution that can be done with FFTs, instead of summing over all pairs of pixels.
 *
 * The rounding errors of the FFTs are relative to the largest elements. For purified fields they
 * are also multiplied by (k2/k1)^2 for each field, so tiny elements with k2>>k1 aren't accurate.
 */

#ifdef _SPREC
#define FFTW(name) fftwf_ ## name
#else //_SPREC
#define FFTW(name) fftw_ ## name
#endif //_SPREC

// Basis functions. The products f(k1)*g(k2) needed are cos*cos, sin*sin, sin*cos and cos*sin,
// k1^-2*k2^2, and 1*1.
enum {F_COS,F_SIN,F_K2,F_ONE,N_F};

// Expands T(k1,k2) as sum_i coeff[i]*f_{f1[i]}(k1)*f_{f2[i]}(k2). Returns number of terms.
static int expand_factor(int type,int *f1,int *f2,int *coeff)
{
  switch(type) {
  case NMT_FLAT_ONE:
    f1[0]=F_ONE; f2[0]=F_ONE; coeff[0]=1;
    return 1;
  case NMT_FLAT_PURE:
    f1[0]=F_K2; f2[0]=F_K2; coeff[0]=1;
    return 1;
  case NMT_FLAT_COS:
    f1[0]=F_COS; f2[0]=F_COS; coeff[0]=1;
    f1[1]=F_SIN; f2[1]=F_SIN; coeff[1]=1;
    return 2;
  case NMT_FLAT_SIN:
    f1[0]=F_SIN; f2[0]=F_COS; coeff[0]=1;
    f1[1]=F_COS; f2[1]=F_SIN; coeff[1]=-1;
    return 2;
  default: //NMT_FLAT_ZERO
    return 0;
  }
}

// Value of f(k1) at a given pixel
static inline flouble fun_1(int f,flouble **cs,flouble *kmod,long ip)
{
  switch(f) {
  case F_COS: return cs[0][ip];
  case F_SIN: return cs[1][ip];
  case F_K2: return kmod[ip]>0 ? 1./(kmod[ip]*kmod[ip]) : 0;
  default: return 1;
  }
}

// Value of f(k2) at a given pixel
static inline flouble fun_2(int f,flouble **cs,flouble *kmod,long ip)
{
  switch(f) {
  case F_COS: return cs[0][ip];
  case F_SIN: return cs[1][ip];
  case F_K2: return kmod[ip]*kmod[ip];
  default: return 1;
  }
}

void nmt_compute_couplings_flat(nmt_flatsky_info *fs,int nkernel,flouble **kernel,
				flouble **cs1,flouble **cs2,int same_spin,
				flouble *kmod,flouble *weight,
				int nb1,int *i_b1,int nbin2,int *nb2,int **i_b2,
				int nel,nmt_flat_element *el,flouble ***out)
{
  long npix=fs->npix;
  long nmodes=fs->ny*((long)(fs->nx/2+1));
  int ii,ib1;

  //Find out which products of functions are needed.
  //conv_needed[a][b] -> convolution of f_a(k1)*f_b(k1)
  //prod_needed[a][b][c][d] -> sum over k2 of that times f_c(k2)*f_d(k2)
  int conv_needed[N_F][N_F]={{0}};
  int prod_needed[N_F][N_F][N_F][N_F]={{{{0}}}};
  for(ii=0;ii<nel;ii++) {
    int i1,i2,f11[2],f12[2],c1[2],f21[2],f22[2],c2[2];
    int n1=expand_factor(el[ii].type1,f11,f12,c1);
    int n2=expand_factor(el[ii].type2,f21,f22,c2);
    for(i1=0;i1<n1;i1++) {
      for(i2=0;i2<n2;i2++) {
	conv_needed[f11[i1]][f21[i2]]=1;
	prod_needed[f11[i1]][f21[i2]][f12[i1]][f22[i2]]=1;
      }
    }
  }
  if(same_spin) { //The two sets of functions are the same -> f_a*f_b=f_b*f_a
    int a,b,c,d;
    for(a=0;a<N_F;a++) {
      for(b=a+1;b<N_F;b++) {
	conv_needed[a][b]|=conv_needed[b][a];
	conv_needed[b][a]=0;
	for(c=0;c<N_F;c++) {
	  for(d=0;d<N_F;d++) {
	    prod_needed[a][b][c][d]|=prod_needed[b][a][d][c];
	    prod_needed[b][a][d][c]=0;
	  }
	}
      }
    }
  }

  //Lists of pixels in each band
  long *i0_b1=my_calloc(nb1+1,sizeof(long));
  int *pix_b1=my_malloc(npix*sizeof(int));
  long ip;
  for(ip=0;ip<npix;ip++) {
    if(i_b1[ip]>=0)
      i0_b1[i_b1[ip]+1]++;
  }
  for(ib1=0;ib1<nb1;ib1++)
    i0_b1[ib1+1]+=i0_b1[ib1];
  long *i_now=my_malloc((nb1+1)*sizeof(long));
  memcpy(i_now,i0_b1,(nb1+1)*sizeof(long));
  for(ip=0;ip<npix;ip++) {
    if(i_b1[ip]>=0)
      pix_b1[i_now[i_b1[ip]]++]=ip;
  }
  free(i_now);

  //Fourier transforms of the mask power spectra
  flouble *map_dum=dftw_malloc(npix*sizeof(flouble));
  fcomplex *ft_dum=dftw_malloc(nmodes*sizeof(fcomplex));
  FFTW(plan) plan_f=FFTW(plan_dft_r2c_2d)(fs->ny,fs->nx,map_dum,ft_dum,FFTW_ESTIMATE);
  FFTW(plan) plan_b=FFTW(plan_dft_c2r_2d)(fs->ny,fs->nx,ft_dum,map_dum,FFTW_ESTIMATE);
  fcomplex **ft_kernel=my_malloc(nkernel*sizeof(fcomplex *));
  for(ii=0;ii<nkernel;ii++) {
    ft_kernel[ii]=dftw_malloc(nmodes*sizeof(fcomplex));
    memcpy(map_dum,kernel[ii],npix*sizeof(flouble));
    FFTW(execute_dft_r2c)(plan_f,map_dum,ft_kernel[ii]);
    for(ip=0;ip<nmodes;ip++)
      ft_kernel[ii][ip]=conj(ft_kernel[ii][ip])/npix;
  }
  dftw_free(map_dum);
  dftw_free(ft_dum);

#pragma omp parallel default(none)				\
  shared(fs,npix,nmodes,nkernel,kernel,cs1,cs2,same_spin,kmod)	\
  shared(weight,nb1,i_b1,nbin2,nb2,i_b2,nel,el,out)		\
  shared(conv_needed,prod_needed,i0_b1,pix_b1)			\
  shared(plan_f,plan_b,ft_kernel)
  {
    int ib,a,b,c,d,ik,ibin,iel;
    long jp;
    flouble *map=dftw_malloc(npix*sizeof(flouble));
    fcomplex *ft_in=dftw_malloc(nmodes*sizeof(fcomplex));
    fcomplex *ft_out=dftw_malloc(nmodes*sizeof(fcomplex));

#pragma omp for schedule(dynamic)
    for(ib=0;ib<nb1;ib++) {
      if(i0_b1[ib]==i0_b1[ib+1])
	continue;

      for(a=0;a<N_F;a++) {
	for(b=0;b<N_F;b++) {
	  if(!conv_needed[a][b])
	    continue;

	  memset(map,0,npix*sizeof(flouble));
	  for(jp=i0_b1[ib];jp<i0_b1[ib+1];jp++)
	    map[pix_b1[jp]]=fun_1(a,cs1,kmod,pix_b1[jp])*fun_1(b,cs2,kmod,pix_b1[jp]);
	  FFTW(execute_dft_r2c)(plan_f,map,ft_in);

	  for(ik=0;ik<nkernel;ik++) {
	    for(jp=0;jp<nmodes;jp++)
	      ft_out[jp]=ft_in[jp]*ft_kernel[ik][jp];
	    FFTW(execute_dft_c2r)(plan_b,ft_out,map);
	    if(weight!=NULL) {
	      for(jp=0;jp<npix;jp++)
		map[jp]*=weight[jp];
	    }

	    for(c=0;c<N_F;c++) {
	      for(d=0;d<N_F;d++) {
		if(!prod_needed[a][b][c][d])
		  continue;
		for(ibin=0;ibin<nbin2;ibin++) {
		  int n2=nb2[ibin],*i2=i_b2[ibin];
		  double *sum=my_calloc(n2,sizeof(double));
		  for(jp=0;jp<npix;jp++) {
		    if(i2[jp]>=0)
		      sum[i2[jp]]+=map[jp]*fun_2(c,cs1,kmod,jp)*fun_2(d,cs2,kmod,jp);
		  }

		  //Add to all elements containing this product
		  for(iel=0;iel<nel;iel++) {
		    int i1,i2,jb,f11[2],f12[2],c1[2],f21[2],f22[2],c2[2];
		    int nt1=expand_factor(el[iel].type1,f11,f12,c1);
		    int nt2=expand_factor(el[iel].type2,f21,f22,c2);
		    int coeff=0;
		    for(i1=0;i1<nt1;i1++) {
		      for(i2=0;i2<nt2;i2++) {
			int this_one=(f11[i1]==a) && (f21[i2]==b) && (f12[i1]==c) && (f22[i2]==d);
			if(same_spin && (a!=b))
			  this_one|=(f11[i1]==b) && (f21[i2]==a) && (f12[i1]==d) && (f22[i2]==c);
			if(this_one)
			  coeff+=c1[i1]*c2[i2]*el[iel].sign;
		      }
		    }
		    if(coeff!=0) {
		      for(jb=0;jb<n2;jb++)
			out[ik][ibin][(((long)iel)*nb1+ib)*n2+jb]+=coeff*sum[jb];
		    }
		  }
		  free(sum);
		}
	      }
	    }
	  }
	}
      }

      //(k2/k1)^2 is defined to be 1 if k1=k2=0
      if(i_b1[0]==ib) {
	for(iel=0;iel<nel;iel++) {
	  int t1=el[iel].type1,t2=el[iel].type2;
	  if((t1!=NMT_FLAT_PURE) && (t2!=NMT_FLAT_PURE))
	    continue;
	  if((t1==NMT_FLAT_SIN) || (t2==NMT_FLAT_SIN) ||
	     (t1==NMT_FLAT_ZERO) || (t2==NMT_FLAT_ZERO))
	    continue;
	  for(ik=0;ik<nkernel;ik++) {
	    for(ibin=0;ibin<nbin2;ibin++) {
	      int jb=i_b2[ibin][0];
	      if(jb>=0)
		out[ik][ibin][(((long)iel)*nb1+ib)*nb2[ibin]+jb]+=
		  el[iel].sign*kernel[ik][0]*(weight==NULL ? 1 : weight[0]);
	    }
	  }
	}
      }
    } //end omp for

    dftw_free(map);
    dftw_free(ft_in);
    dftw_free(ft_out);
  } //end omp parallel

  FFTW(destroy_plan)(plan_f);
  FFTW(destroy_plan)(plan_b);
  for(ii=0;ii<nkernel;ii++)
    dftw_free(ft_kernel[ii]);
  free(ft_kernel);
  free(i0_b1);
  free(pix_b1);
}
