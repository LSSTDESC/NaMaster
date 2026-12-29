#include "config.h"
#include "utils.h"

/*
 * Both types of apodization need all pixels within some distance of any masked pixel. This is done
 * ring by ring: on any ring, the pixels within a given distance of a point are a single interval,
 * and the closest masked pixel is one of the two on either side of that point.
 */

typedef struct {
  long ip0; //First pixel
  int npix; //Number of pixels
  double shift; //Offset of the first pixel, in units of the pixel separation
  double cth,sth;
  int ir_min,ir_max; //Rings reached by discs around the pixels in this ring
} ring_info;

static double pix_phi(long nside,long ip)
{
  double v[3],phi;
  he_pix2vec_ring(nside,ip,v);
  phi=atan2(v[1],v[0]);
  return phi<0 ? phi+2*M_PI : phi;
}

// All rings (starting from 1), including the range of rings intersected by a disc of a given radius.
static ring_info *get_rings(long nside,double radius)
{
  int ir,nr=4*nside-1;
  long ip=0;
  ring_info *rings=my_malloc((nr+1)*sizeof(ring_info));
  for(ir=1;ir<=nr;ir++) {
    double v[3],lat,zmin,zmax;
    ring_info *r=&(rings[ir]);
    r->ip0=ip;
    if((ir>=nside) && (ir<=3*nside)) {
      r->npix=4*nside;
      r->shift=0.5*((ir-nside+1)%2);
    }
    else {
      r->npix=4*NMT_MIN(ir,4*nside-ir);
      r->shift=0.5;
    }
    ip+=r->npix;
    he_pix2vec_ring(nside,r->ip0,v);
    r->cth=v[2];
    r->sth=sqrt(v[0]*v[0]+v[1]*v[1]);

    lat=asin(r->cth);
    zmax=(lat+radius>=0.5*M_PI) ? 1 : sin(lat+radius);
    zmin=(lat-radius<=-0.5*M_PI) ? -1 : sin(lat-radius);
    r->ir_min=NMT_MAX(he_ring_num(nside,zmax)-1,1);
    r->ir_max=NMT_MIN(he_ring_num(nside,zmin)+1,nr);
  }
  return rings;
}

static int nearest_int(double x)
{
  return x>0 ? (int)(x+0.5) : (int)(x-0.5);
}

static int wrap_int(int i,int n)
{
  i%=n;
  return i<0 ? i+n : i;
}

// First or last pixel (sgn=-1 or 1) of a ring within an angle dphi of phi.
static int ring_edge(ring_info *r,double phi,double dphi,int sgn)
{
  double ph=phi+sgn*dphi;
  ph-=(int)(ph/(2*M_PI))*2*M_PI;
  return wrap_int(nearest_int(r->npix*ph/(2*M_PI)-r->shift),r->npix);
}

// Adds all pixels in a ring with phi0-dphi<phi<phi1+dphi, including partially covered ones.
// The number of ranges containing pixel i is then the sum of delta up to i.
static void add_range(int *delta,ring_info *r,double phi0,double phi1,double dphi)
{
  int i0,i1;
  if((phi1-phi0+2*dphi)*r->npix>=2*M_PI*(r->npix-1)) { //Covers all pixels
    i0=0;
    i1=r->npix-1;
  }
  else {
    i0=ring_edge(r,phi0,dphi,-1);
    i1=ring_edge(r,phi1,dphi,1);
  }
  if(i0>i1) { //Goes through phi=0
    delta[0]++;
    delta[i1+1]--;
    i1=r->npix-1;
  }
  delta[i0]++;
  delta[i1+1]--;
}

// Finds all pixels in the discs of a given radius around all masked pixels, including pixels that
// are only partially covered.
static char *get_discs(long nside,flouble *mask,double radius_in)
{
  int ir,nr=4*nside-1;
  long npix=he_nside2npix(nside);
  //The same margin used by he_query_disc
  double radius=radius_in+1.071*M_PI/(4*nside);
  double cosrad=cos(radius);
  char *in_disc=my_calloc(npix,sizeof(char));
  ring_info *rings=get_rings(nside,radius);

  //Find all sets of consecutive masked pixels in each ring
  int *nrun=my_calloc(nr+1,sizeof(int));
  int **runs=my_calloc(nr+1,sizeof(int *)); //First and last pixel in each set
  double **phis=my_calloc(nr+1,sizeof(double *)); //phi at each of them
#pragma omp parallel for schedule(dynamic)
  for(ir=1;ir<=nr;ir++) {
    int ii,pass;
    ring_info *r=&(rings[ir]);
    flouble *m=&(mask[r->ip0]);
    for(pass=0;pass<2;pass++) {
      int n=0;
      for(ii=0;ii<r->npix;ii++) {
	if(m[ii]>0) continue;
	if((ii==0) || (m[ii-1]>0)) {
	  if(pass) runs[ir][2*n]=ii;
	  n++;
	}
	if(pass) runs[ir][2*n-1]=ii;
      }
      if(n==0) break;
      if(pass==0) {
	nrun[ir]=n;
	runs[ir]=my_malloc(2*n*sizeof(int));
	phis[ir]=my_malloc(2*n*sizeof(double));
      }
      else {
	for(ii=0;ii<2*n;ii++)
	  phis[ir][ii]=pix_phi(nside,r->ip0+runs[ir][ii]);
      }
    }
  } //end omp parallel for

#pragma omp parallel
  {
    int *delta=my_malloc((4*nside+1)*sizeof(int));

#pragma omp for schedule(dynamic)
    for(ir=1;ir<=nr;ir++) {
      int jr,ii,sum;
      ring_info *r=&(rings[ir]);
      memset(delta,0,(r->npix+1)*sizeof(int));

      for(jr=1;jr<=nr;jr++) {
	ring_info *q=&(rings[jr]);
	double cosdphi,dphi,dphi_pix=2*M_PI/q->npix;
	if((nrun[jr]==0) || (ir<q->ir_min) || (ir>q->ir_max))
	  continue;

	//Discs around all pixels in ring q cover the same range of phi in ring r
	cosdphi=(cosrad-r->cth*q->cth)/(r->sth*q->sth);
	if(cosdphi>1)
	  continue;
	dphi=(cosdphi<-1) ? M_PI : acos(cosdphi);
	for(ii=0;ii<nrun[jr];ii++) {
	  int i0=runs[jr][2*ii],i1=runs[jr][2*ii+1];
	  double phi0=phis[jr][2*ii],phi1=phis[jr][2*ii+1];
	  if((i0==i1) || (2*dphi>=dphi_pix)) //The ranges for consecutive pixels overlap
	    add_range(delta,r,phi0,phi1,dphi);
	  else {
	    int jj;
	    for(jj=i0;jj<=i1;jj++) {
	      double phi=pix_phi(nside,q->ip0+jj);
	      add_range(delta,r,phi,phi,dphi);
	    }
	  }
	}
      }

      sum=0;
      for(ii=0;ii<r->npix;ii++) {
	sum+=delta[ii];
	in_disc[r->ip0+ii]=(sum>0);
      }
    } //end omp for
    free(delta);
  } //end omp parallel

  for(ir=1;ir<=nr;ir++) {
    free(runs[ir]);
    free(phis[ir]);
  }
  free(runs);
  free(phis);
  free(nrun);
  free(rings);

  return in_disc;
}

static void apodize_mask_CX(long nside,flouble *mask_in,flouble *mask_out,flouble aposize,char *apotype)
{
  long npix=he_nside2npix(nside);
  double aporad=aposize*M_PI/180;
  double x2_thr=1-cos(aporad);
  double inv_x2_thr=1./x2_thr;
  int apotyp=0;
  if(!strcmp(apotype,"C1"))
    apotyp=0;
  else if(!strcmp(apotype,"C2"))
    apotyp=1;
  else
    report_error(NMT_ERROR_APO,"Unknown apodization type %s\n",apotype);

  int lenlist0=(int)(4*npix*(1-cos(1.2*aporad)));
  if(lenlist0 < 2)
    report_error(NMT_ERROR_APO,"Your apodization scale is too small for this pixel size\n");
  if(1.2*aporad>M_PI)
    report_error(NMT_ERROR_APO,"Your apodization scale is too large\n");

  //Only pixels in these discs can have a masked pixel within aporad
  char *near_mask=get_discs(nside,mask_in,aporad);
  ring_info *rings=get_rings(nside,aporad);
  int *left=my_malloc(npix*sizeof(int)); //Nearest masked pixel to the left in this ring (or itself)
  int *right=my_malloc(npix*sizeof(int)); //Same, to the right

#pragma omp parallel
  {
    int ir,nr=4*nside-1;

#pragma omp for
    for(ir=1;ir<=nr;ir++) {
      int ii,last=-1,next=-1,n=rings[ir].npix;
      long ip0=rings[ir].ip0;
      for(ii=0;ii<n;ii++) {
	if(mask_in[ip0+ii]<=0) {
	  if(next<0) next=ii;
	  last=ii;
	}
      }
      //last and next are now the last and first ones in the ring (or -1 if there aren't any)
      for(ii=0;ii<n;ii++) {
	if(mask_in[ip0+ii]<=0) last=ii;
	left[ip0+ii]=last;
      }
      for(ii=n-1;ii>=0;ii--) {
	if(mask_in[ip0+ii]<=0) next=ii;
	right[ip0+ii]=next;
      }
    } //end omp for

#pragma omp for schedule(dynamic)
    for(ir=1;ir<=nr;ir++) {
      int ii;
      ring_info *r=&(rings[ir]);
      for(ii=0;ii<r->npix;ii++) {
	long ip=r->ip0+ii,ip_near=-1;
	double x2dist=x2_thr,phi=(ii+r->shift)*2*M_PI/r->npix;
	int dir;
	mask_out[ip]=mask_in[ip];
	if((mask_in[ip]<=0) || !near_mask[ip])
	  continue;

	//Go through all rings above and below until they're further than the nearest pixel found
	for(dir=-1;dir<=1;dir+=2) {
	  int jr;
	  for(jr=(dir<0) ? ir : ir+1;(jr>=r->ir_min) && (jr<=r->ir_max);jr+=dir) {
	    int iside,jj;
	    ring_info *q=&(rings[jr]);
	    double x2_ring=1-r->cth*q->cth-r->sth*q->sth;
	    if((jr!=ir) && (x2_ring>x2dist+1E-14))
	      break;
	    if(left[q->ip0]<0)
	      continue;
	    //Closest pixel to the left of phi
	    jj=wrap_int((int)floor(phi*q->npix/(2*M_PI)-q->shift),q->npix);
	    for(iside=0;iside<2;iside++) {
	      int kk=(iside==0) ? left[q->ip0+jj] : right[q->ip0+(jj+1)%q->npix];
	      double sdphi=sin(0.5*(phi-(kk+q->shift)*2*M_PI/q->npix));
	      double x2=x2_ring+2*r->sth*q->sth*sdphi*sdphi;
	      if(x2<x2dist) {
		x2dist=x2;
		ip_near=q->ip0+kk;
	      }
	    }
	  }
	}

	if(ip_near>=0) {
	  double v0[3],v1[3],f=0;
	  he_pix2vec_ring(nside,ip,v0);
	  he_pix2vec_ring(nside,ip_near,v1);
	  x2dist=1-v0[0]*v1[0]-v0[1]*v1[1]-v0[2]*v1[2];
	  if(x2dist>0) {
	    double xn=sqrt(x2dist*inv_x2_thr);
	    if(apotyp==0)
	      f=xn-sin(xn*2*M_PI)/(2*M_PI);
	    else
	      f=0.5*(1-cos(xn*M_PI));
	  }
	  mask_out[ip]*=f;
	}
      }
    } //end omp for
  } //end omp parallel

  free(near_mask);
  free(rings);
  free(left);
  free(right);
}

static void apodize_mask_smooth_binary(long nside,flouble *mask_in,flouble *mask_out,flouble aposize)
{
  long ip,npix=he_nside2npix(nside);
  double aporad=aposize*M_PI/180;

  int lenlist0=(int)(4*npix*(1-cos(2.5*aporad)));
  if(lenlist0 < 2)
    report_error(NMT_ERROR_APO,"Your apodization scale is too small for this pixel size\n");
  if(2.5*aporad>M_PI) {
    for(ip=0;ip<npix;ip++) {
      if(mask_in[ip]<=0)
	report_error(NMT_ERROR_APO,"Your apodization scale is too large\n");
    }
    //No masked pixels
    memcpy(mask_out,mask_in,npix*sizeof(flouble));
    return;
  }

  char *in_disc=get_discs(nside,mask_in,2.5*aporad);
#pragma omp parallel for
  for(ip=0;ip<npix;ip++)
    mask_out[ip]=in_disc[ip] ? 0 : mask_in[ip];
  free(in_disc);
}

void nmt_apodize_mask(long nside,flouble *mask_in,flouble *mask_out,flouble aposize,char *apotype)
{
  if(aposize<0)
    report_error(NMT_ERROR_APO,"Apodization scale must be a positive number\n");
  else if(aposize==0)
    memcpy(mask_out,mask_in,he_nside2npix(nside)*sizeof(flouble));
  else {
    if((!strcmp(apotype,"C1")) || (!strcmp(apotype,"C2")))
      apodize_mask_CX(nside,mask_in,mask_out,aposize,apotype);
    else if(!strcmp(apotype,"Smooth"))
      apodize_mask_smooth_binary(nside,mask_in,mask_out,aposize);
    else
      report_error(NMT_ERROR_APO,"Unknown apodization type %s. Allowed: \"Smooth\", \"C1\", \"C2\"\n",apotype);
  }
}
