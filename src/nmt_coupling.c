#include "config.h"
#include "utils.h"

// Exact calculation of mode-coupling matrices with O(lmax^2) operations.
//
// All mode-coupling matrices have the form
//   M(l,l') = sum_L W_L (l  l' L ; n1 -s1 s1-n1) (l  l' L ; n2 -s2 s2-n2),
// i.e. they are the matrix elements of a function of an angle, theta, between the Wigner
// functions d^l_{n1,n2}(theta) and d^l'_{s1,s2}(theta). Multiplying by cos(theta) before or
// after that function makes no difference, and multiplying d^l by cos(theta) only gives
// d^{l-1}, d^l and d^{l+1}. Hence, for any W_L,
//   [c_n(l+1) M(l+1,l') + c_n(l) M(l-1,l')]/(2l+1) + b_n(l) M(l,l') =
//   [c_s(l'+1) M(l,l'+1) + c_s(l') M(l,l'-1)]/(2l'+1) + b_s(l') M(l,l'),
// where c_n(l) = sqrt[(l^2-n1^2)(l^2-n2^2)]/l and b_n(l) = n1 n2/[l(l+1)].
//
// This gives M for one value of the smaller multipole (called lb below, for all values of
// the larger one, la) from the previous two, without calculating any Wigner 3j symbols.
// Since changing the sign of n2 and s2 is the same as multiplying by (-1)^(l+l'+L), the
// contributions with even and odd l+l'+L are half the sum and difference of two such
// matrices, and can be propagated together as coupled recursions.
//
// Rounding errors grow as a power of lb/lb_start that is set by the spins of lb, so the
// recursion is restarted at a few values of lb from an explicit sum over 3j symbols. The
// ranges of lb between these can also be done in parallel.

// Number of values of lb stored before writing out to a transposed matrix, and block size
// used to symmetrise.
#define NMT_COUPLING_BLOCK 32

// Half of a matrix, with la >= lb
typedef struct {
  nmt_coupling_def *def;
  int sb1,sb2; //Spins associated with lb
  int sa1,sa2; //Spins associated with la
  int transpose; //1 if lb is the second index of the matrix instead of the first one
  int lb_min,la_min; //Smallest multipoles allowed by the spins
  int has_odd; //Whether we need the l+l'+L=odd part
  int nstart; //Number of starting points
  int *lstart; //Starting points, in decreasing order
  double *start; //Values for lb=lstart-1 and lb=lstart
} nmt_coupling_half;

typedef struct {
  int ihalf,istart,imask;
} nmt_coupling_task;

// Pointer to starting values as a function of la.
// parity is 0 (1) for even (odd) l+l'+L. ib is 0 for lb=lstart-1 and 1 for lb=lstart
static double *get_start(nmt_coupling_half *h,int lmax,int istart,int imask,int parity,int ib)
{
  long n=2*lmax+3;
  return &(h->start[n*(ib+2*(parity+(1+h->has_odd)*(imask+(long)(h->def->nmask)*istart)))]);
}

static void init_half(nmt_coupling_half *h,nmt_coupling_def *def,int transpose,int lmax)
{
  int l,power,first,zero_odd;
  double ratio;

  h->def=def;
  h->transpose=transpose;
  h->sb1 = transpose ? def->s1 : def->n1;
  h->sb2 = transpose ? def->s2 : def->n2;
  h->sa1 = transpose ? def->n1 : def->s1;
  h->sa2 = transpose ? def->n2 : def->s2;
  h->lb_min=NMT_MAX(abs(h->sb1),abs(h->sb2));
  h->la_min=NMT_MAX(abs(h->sa1),abs(h->sa2));
  h->nstart=0;
  h->lstart=NULL;
  h->start=NULL;

  //If either 3j has no spins it is zero for odd l+l'+L. Otherwise, the odd part is needed
  //if requested, or if it's coupled to the even one.
  zero_odd=((h->sb1==0) && (h->sa1==0)) || ((h->sb2==0) && (h->sa2==0));
  h->has_odd=(!zero_odd) &&
    ((def->xi_odd!=NULL) || (h->sb1*h->sb2!=0) || (h->sa1*h->sa2!=0));

  if((h->lb_min>lmax) || (h->la_min>lmax))
    return;

  //Errors grow like (lb/lb_start)^power. Limit this to about 2^12 for any spin.
  power=abs(h->sb1)+abs(h->sb2);
  ratio=NMT_MIN(8.,pow(2.,12./NMT_MAX(power,1)));

  first=NMT_MAX(h->lb_min,1);
  h->lstart=my_malloc((lmax+2)*sizeof(int));
  l=(int)(lmax/ratio);
  while(l>first) {
    h->lstart[h->nstart++]=l;
    l=NMT_MIN(l-1,(int)(l/ratio));
  }
  h->lstart[h->nstart++]=first;
  h->start=my_calloc((size_t)(2*lmax+3)*2*(1+h->has_odd)*def->nmask*h->nstart,sizeof(double));
}

// Starting values from a direct sum over 3j symbols.
// w1 and w2 must have space for 2*lb+1 elements.
static void direct_sum(nmt_coupling_half *h,int lmax,int lmax_mask,int istart,int ib,int la,
		       double *w1,double *w2)
{
  int im,parity,lmin1,lmin2,lmx;
  int lb=h->lstart[istart]-1+ib;
  double *w2_use=w2;

  drc3jj(lb,la,h->sb1,-h->sa1,&lmin1,&lmx,w1,2*lb+1);
  if((h->sb1==h->sb2) && (h->sa1==h->sa2)) {
    w2_use=w1;
    lmin2=lmin1;
  }
  else
    drc3jj(lb,la,h->sb2,-h->sa2,&lmin2,&lmx,w2,2*lb+1);

  int lmin=NMT_MAX(lmin1,lmin2);
  lmx=NMT_MIN(la+lb,lmax_mask);
  for(im=0;im<h->def->nmask;im++) {
    flouble *wl=h->def->wl[im];
    for(parity=0;parity<=h->has_odd;parity++) {
      int l;
      double sum=0;
      for(l=lmin+((lmin+la+lb+parity)&1);l<=lmx;l+=2)
	sum+=wl[l]*w1[l-lmin1]*w2_use[l-lmin2];
      get_start(h,lmax,istart,im,parity,ib)[la]=sum;
    }
  }
}

// Coefficients of the product of cos(theta) and a Wigner function
static double coeff_c(int l,int s1,int s2)
{
  if((l<=abs(s1)) || (l<=abs(s2)))
    return 0;
  return sqrt((((double)(l-s1))*(l+s1))*(((double)(l-s2))*(l+s2)))/l;
}

static double coeff_b(int l,int s1,int s2)
{
  if(l==0)
    return 0;
  return ((double)(s1*s2))/(((double)l)*(l+1));
}

// Copies results for nb values of lb, starting at lb0, into the output matrix
static void write_out(nmt_coupling_half *h,int lmax,flouble **xi,double *buf,int lb0,int nb)
{
  int ib,la;

  if(h->transpose) {
    for(la=NMT_MAX(lb0+1,h->la_min);la<=lmax;la++) {
      for(ib=0;(ib<nb) && (lb0+ib<la);ib++) //Diagonal is done by the other half
	xi[la][lb0+ib]=buf[ib*(lmax+1)+la];
    }
  }
  else {
    for(ib=0;ib<nb;ib++) {
      for(la=NMT_MAX(lb0+ib,h->la_min);la<=lmax;la++)
	xi[lb0+ib][la]=buf[ib*(lmax+1)+la];
    }
  }
}

// Fills the matrix between one starting point and the next one
static void run_recursion(nmt_coupling_half *h,int lmax,int lmax_mask,int istart,int imask)
{
  int la,lb,ip,nbuf=0;
  int np=1+h->has_odd;
  int first=h->lstart[istart];
  int last=(istart==0) ? lmax : h->lstart[istart-1]-1;
  flouble **xi[2]={NULL,NULL};
  double *x_old[2],*x_new[2],*buf[2];
  double *up=my_malloc((2*lmax+2)*sizeof(double));
  double *down=my_malloc((2*lmax+2)*sizeof(double));
  double *diag=my_malloc((2*lmax+2)*sizeof(double));

  if(h->def->xi_even!=NULL)
    xi[0]=h->def->xi_even[imask];
  if((h->def->xi_odd!=NULL) && h->has_odd)
    xi[1]=h->def->xi_odd[imask];
  for(ip=0;ip<np;ip++) {
    x_new[ip]=get_start(h,lmax,istart,imask,ip,0);
    x_old[ip]=get_start(h,lmax,istart,imask,ip,1);
    buf[ip]=my_malloc(NMT_COUPLING_BLOCK*(lmax+1)*sizeof(double));
  }
  for(la=0;la<2*lmax+2;la++) {
    up[la]=coeff_c(la+1,h->sa1,h->sa2)/(2*la+1);
    down[la]=coeff_c(la,h->sa1,h->sa2)/(2*la+1);
    diag[la]=coeff_b(la,h->sa1,h->sa2);
  }

  //lb=0 is only available as the value before lb=1
  if((h->lb_min==0) && (first==1)) {
    for(ip=0;ip<np;ip++) {
      if(xi[ip]!=NULL)
	write_out(h,lmax,xi[ip],x_new[ip],0,1);
    }
  }

  for(lb=first;lb<=last;lb++) {
    for(ip=0;ip<np;ip++)
      memcpy(&(buf[ip][nbuf*(lmax+1)]),x_old[ip],(lmax+1)*sizeof(double));
    nbuf++;
    if((nbuf==NMT_COUPLING_BLOCK) || (lb==last)) {
      for(ip=0;ip<np;ip++) {
	if(xi[ip]!=NULL)
	  write_out(h,lmax,xi[ip],buf[ip],lb-nbuf+1,nbuf);
      }
      nbuf=0;
    }
    if(lb==last)
      break;

    //Get lb+1. Elements with la-lb>lmax_mask are zero.
    double c1=coeff_c(lb+1,h->sb1,h->sb2);
    double f=(2*lb+1)/c1;
    double g=coeff_c(lb,h->sb1,h->sb2)/c1;
    double db=coeff_b(lb,h->sb1,h->sb2);
    int la0=NMT_MAX(lb+1,h->la_min);
    int la1=NMT_MIN(2*lmax-lb-1,lb+1+NMT_MIN(lmax_mask,2*lmax));
    if(h->has_odd) {
      double *restrict e_new=x_new[0];
      double *restrict o_new=x_new[1];
      const double *restrict e=x_old[0];
      const double *restrict o=x_old[1];
      for(la=la0;la<=la1;la++) {
	double d=diag[la]-db;
	e_new[la]=f*(up[la]*e[la+1]+down[la]*e[la-1]+d*o[la])-g*e_new[la];
	o_new[la]=f*(up[la]*o[la+1]+down[la]*o[la-1]+d*e[la])-g*o_new[la];
      }
    }
    else {
      double *restrict e_new=x_new[0];
      const double *restrict e=x_old[0];
      for(la=la0;la<=la1;la++)
	e_new[la]=f*(up[la]*e[la+1]+down[la]*e[la-1])-g*e_new[la];
    }
    for(ip=0;ip<np;ip++) {
      double *tmp=x_old[ip];
      x_old[ip]=x_new[ip];
      x_new[ip]=tmp;
    }
  }

  for(ip=0;ip<np;ip++)
    free(buf[ip]);
  free(up);
  free(down);
  free(diag);
}

static void symmetrise(int lmax,flouble **xi)
{
  int i0;

#pragma omp parallel for schedule(dynamic)
  for(i0=0;i0<=lmax;i0+=NMT_COUPLING_BLOCK) {
    int j0,i,j;
    for(j0=0;j0<=i0;j0+=NMT_COUPLING_BLOCK) {
      for(i=i0;i<=NMT_MIN(i0+NMT_COUPLING_BLOCK-1,lmax);i++) {
	for(j=j0;j<NMT_MIN(j0+NMT_COUPLING_BLOCK,i);j++)
	  xi[i][j]=xi[j][i];
      }
    }
  }
}

void nmt_compute_couplings(int lmax,int lmax_mask,int ndef,nmt_coupling_def *defs)
{
  int id,ih,is,im,nhalf=0,ntask=0,nstart_max=0;
  nmt_coupling_half *halves=my_malloc(2*ndef*sizeof(nmt_coupling_half));

  for(id=0;id<ndef;id++) {
    nmt_coupling_def *d=&(defs[id]);
    init_half(&(halves[nhalf++]),d,0,lmax);
    if((d->n1!=d->s1) || (d->n2!=d->s2)) //Otherwise it's symmetric
      init_half(&(halves[nhalf++]),d,1,lmax);
  }

  //Starting values
  for(ih=0;ih<nhalf;ih++) {
    nmt_coupling_half *h=&(halves[ih]);
    nstart_max=NMT_MAX(nstart_max,h->nstart);
    ntask+=h->nstart*h->def->nmask;
    for(is=0;is<h->nstart;is++) {
#pragma omp parallel default(shared)
      {
	int la,ib;
	double *w1=my_malloc((2*h->lstart[is]+1)*sizeof(double));
	double *w2=my_malloc((2*h->lstart[is]+1)*sizeof(double));

#pragma omp for schedule(dynamic,16)
	for(la=h->la_min;la<=2*lmax;la++) {
	  for(ib=0;ib<2;ib++) {
	    int lb=h->lstart[is]-1+ib;
	    if((lb>=h->lb_min) && (la>=lb) && (la<=2*lmax-lb) && (la-lb<=lmax_mask))
	      direct_sum(h,lmax,lmax_mask,is,ib,la,w1,w2);
	  }
	} //end omp for
	free(w1);
	free(w2);
      } //end omp parallel
    }
  }

  //Recursions, starting with the longest ones
  int it=0;
  nmt_coupling_task *tasks=my_malloc(NMT_MAX(ntask,1)*sizeof(nmt_coupling_task));
  for(is=0;is<nstart_max;is++) {
    for(ih=0;ih<nhalf;ih++) {
      if(is<halves[ih].nstart) {
	for(im=0;im<halves[ih].def->nmask;im++) {
	  tasks[it].ihalf=ih;
	  tasks[it].istart=is;
	  tasks[it].imask=im;
	  it++;
	}
      }
    }
  }
#pragma omp parallel for schedule(dynamic)
  for(it=0;it<ntask;it++)
    run_recursion(&(halves[tasks[it].ihalf]),lmax,lmax_mask,tasks[it].istart,tasks[it].imask);

  for(id=0;id<ndef;id++) {
    nmt_coupling_def *d=&(defs[id]);
    if((d->n1==d->s1) && (d->n2==d->s2)) {
      for(im=0;im<d->nmask;im++) {
	if(d->xi_even!=NULL)
	  symmetrise(lmax,d->xi_even[im]);
	if(d->xi_odd!=NULL)
	  symmetrise(lmax,d->xi_odd[im]);
      }
    }
  }

  for(ih=0;ih<nhalf;ih++) {
    free(halves[ih].lstart);
    free(halves[ih].start);
  }
  free(halves);
  free(tasks);
}

// l-coeff_c(l) for l>=max(|s1|,|s2|), without cancellations
static double coeff_l_minus_c(int l,int s1,int s2)
{
  if(l==0)
    return 0;
  double l2=((double)l)*l;
  double a=s1*s1/l2,b=s2*s2/l2;
  return l*(a+b-a*b)/(1+sqrt((1-a)*(1-b)));
}

// Number of angles done at a time by nmt_binned_wigner_d
#define NMT_WIGNER_BLOCK 64

// The recursion is done for the differences between consecutive multipoles, as a function of
// cos(theta)-1. This avoids losing precision for small angles at high l.
// Contribution to nmt_binned_wigner_d from a set of nth<=NMT_WIGNER_BLOCK angles.
// rec contains the lmax+1 values of the three coefficients of the recursion.
static void binned_wigner_d_block(int lmax,int s1,int s2,const double *restrict rec,
				  double pref,int nth,const double *theta,
				  int ncl,const double *cls,
				  int nband,const int *band,
				  long ntheta,double *out)
{
  int l,it,icl,ib;
  double x[NMT_WIGNER_BLOCK],buf1[NMT_WIGNER_BLOCK],buf2[NMT_WIGNER_BLOCK];
  double *restrict d=buf1,*restrict e=buf2; //Value for l, and difference with l-1

  for(it=0;it<nth;it++) {
    x[it]=-2*pow(sin(0.5*theta[it]),2); //cos(theta)-1
    d[it]=pref*pow(cos(0.5*theta[it]),s1+s2)*pow(sin(0.5*theta[it]),s1-s2);
    e[it]=d[it];
  }

  for(l=s1;l<=lmax;l++) {
    if(band[l]>=0) {
      for(icl=0;icl<ncl;icl++) {
	double cl=cls[icl*(lmax+1L)+l];
	//Even multipoles in the first half and odd ones in the second one
	double *restrict o=&(out[(2*(icl*(long)nband+band[l])+(l&1))*ntheta]);
	if(cl!=0) {
	  for(it=0;it<nth;it++)
	    o[it]+=cl*d[it];
	}
      }
    }
    if(l<lmax) {
      double a=rec[3*l],b=rec[3*l+1],c=rec[3*l+2];
      for(it=0;it<nth;it++) {
	e[it]=(a*x[it]+b)*d[it]+c*e[it];
	d[it]+=e[it];
      }
    }
  }

  for(ib=0;ib<ncl*nband;ib++) {
    double *restrict o1=&(out[2*ib*ntheta]);
    double *restrict o2=&(out[(2*ib+1)*ntheta]);
    for(it=0;it<nth;it++) {
      double even=o1[it],odd=o2[it];
      o1[it]=even+odd;
      o2[it]=even-odd;
    }
  }
}

void nmt_binned_wigner_d(int lmax,int s1,int s2,int ntheta,double *theta,
			 int ncl,double *cls,int nband,int *band,double *out)
{
  int l,it0;

  if((s1<0) || (s2 < -s1) || (s2>s1))
    report_error(NMT_ERROR_VALUE,"Spins must fulfil s1>=|s2|\n");

  double *rec=my_malloc(3*(lmax+1L)*sizeof(double));
  // lgamma may update the global signgam. Evaluate it outside the parallel region.
  double pref=exp(0.5*(lgamma(2.*s1+1)-lgamma(s1+1.+s2)-lgamma(s1+1.-s2)));
  for(l=s1;l<=lmax;l++) {
    double c1=coeff_c(l+1,s1,s2);
    rec[3*l]=(2*l+1)/c1;
    rec[3*l+1]=(coeff_l_minus_c(l,s1,s2)+coeff_l_minus_c(l+1,s1,s2)-
		(2*l+1)*coeff_b(l,s1,s2))/c1;
    rec[3*l+2]=coeff_c(l,s1,s2)/c1;
  }

  memset(out,0,((size_t)ncl)*nband*2*ntheta*sizeof(double));
#pragma omp parallel for schedule(dynamic)
  for(it0=0;it0<ntheta;it0+=NMT_WIGNER_BLOCK) {
    binned_wigner_d_block(lmax,s1,s2,rec,pref,NMT_MIN(NMT_WIGNER_BLOCK,ntheta-it0),
			  &(theta[it0]),ncl,cls,nband,band,ntheta,&(out[it0]));
  } //end omp parallel for

  free(rec);
}
