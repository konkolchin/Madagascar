/* HIP port of Mewefd3d_gpu_p2p.cu. Halo exchanges stay hipMemcpyDefault. */
/* 3D elastic time-domain FD modeling with GPU (For use in single node with one or more GPUs)*/
// REV 9104

/*
  Authors: Robin M. Weiss and Jeffrey Shragge

  Use of this code is freely avaiable. In publications, please reference the paper: 
  Weiss and Shragge, "Solving 3D Anisotropic Elastic Wave Equations on Parallel 
  GPU Devices", GEOPHYSICS. http://software.seg.org/2012/0063

  This code is a GPU-enabled version of the ewefd3d module from the Madagascar
  software package (see: http://www.reproducibility.org).  It implements a 3D
  Finite-Difference Time Domain solver for the elastice wave equation with 
  2nd- and 8th- order temporal and spatial accuracy, respectively.  Computation
  is distributed across an arbitrary number of GPU devices in a single compute node.  
  For more information, see (Weiss and Shragge, "Solving 3D Anisotropic Elastic Wave 
  Equations on Parallel GPU Devices", GEOPHYSICS. http://software.seg.org/2012/0063)
*/

/*
  Copyright (C) 2012 University of Western Australia
  
  This program is free software; you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation; either version 2 of the License, or
  (at your option) any later version.
  
  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.
  
  You should have received a copy of the GNU General Public License
  along with this program; if not, write to the Free Software
  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
*/




#include <hip/hip_runtime.h>

extern "C" {
#include <rsf.h>
}

#include "fdutil.c"
#include "ewefd3d_kernels.cu"

#define MIN(x, y) (((x) < (y)) ? (x) : (y))
#define NOP 4 /* derivative operator half-size */

// checks the current GPU device for an error flag and prints to stderr
static void sf_check_gpu_error (const char *msg) {
    hipError_t err = hipGetLastError ();
     if (hipSuccess != err)
        sf_error ("HIP error: %s: %s", msg, hipGetErrorString (err));
}


// entry point
int main(int argc, char* argv[]) {
	
    bool verb,fsrf,snap,ssou,dabc,interp;
    int  jsnap,ntsnap,jdata;

    /* I/O files */
    sf_file Fwav=NULL; /* wavelet   */
    sf_file Fsou=NULL; /* sources   */
    sf_file Frec=NULL; /* receivers */
    sf_file Fccc=NULL; /* velocity  */
    sf_file Fden=NULL; /* density   */
    sf_file Fdat=NULL; /* data      */
    sf_file Fwfl=NULL; /* wavefield */

    /* cube axes */
    sf_axis at,ax,ay,az;
    sf_axis as,ar,ac;

    int     nt,nz,nx,ny,ns,nr,nc,nb;
    int     it,iz,ix,iy;
    float   dt,dz,dx,dy,idz,idx,idy;

    /* FDM structure */
    fdm3d    fdm=NULL;

    /* I/O arrays */
    float***ww=NULL;           /* wavelet   */
    pt3d   *ss=NULL;           /* sources   */
    pt3d   *rr=NULL;           /* receivers */


    /*------------------------------------------------------------*/
	// used for writing wavefield to file, only needed if snap=y
	float ***uox, ***uoy, ***uoz;
	float *h_uox, *h_uoy, *h_uoz;


    /*------------------------------------------------------------*/
    /* linear interpolation weights/indices */
    lint3d cs,cr;

    /* Gaussian bell */
    int nbell;
    
    /* wavefield cut params */
    sf_axis   acz=NULL,acx=NULL,acy=NULL;
    int       nqz,nqx,nqy;
    float     oqz,oqx,oqy;
    float     dqz,dqx,dqy;
    float     ***uc=NULL;

	/* init RSF */
    sf_init(argc,argv);


	/*------------------------------------------------------------*/
	/* init GPU */
	int ngpu;
	if (! sf_getint("ngpu", &ngpu)) ngpu = 1;	/* how many local GPUs to use */
	sf_warning("using %d GPUs", ngpu);
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		hipDeviceSetCacheConfig(hipFuncCachePreferL1);
	}
	
	
	/*------------------------------------------------------------*/
    /* execution flags */
    if(! sf_getbool("verb",&verb)) verb=false; /* verbosity flag */
    if(! sf_getbool("snap",&snap)) snap=false; /* wavefield snapshots flag */
    if(! sf_getbool("free",&fsrf)) fsrf=false; /* free surface flag */
    if(! sf_getbool("ssou",&ssou)) ssou=false; /* stress source */
    if(! sf_getbool("dabc",&dabc)) dabc=false; /* absorbing BC */
	if(! sf_getbool("interp",&interp)) interp=true; /* perform linear interpolation on receiver data */


    /*------------------------------------------------------------*/
    /* I/O files */
    Fwav = sf_input ("in"); /* wavelet   */
    Fccc = sf_input ("ccc"); /* stiffness */
    Fden = sf_input ("den"); /* density   */
    Fsou = sf_input ("sou"); /* sources   */
    Frec = sf_input ("rec"); /* receivers */
    Fwfl = sf_output("wfl"); /* wavefield */
    Fdat = sf_output("out"); /* data      */


    /*------------------------------------------------------------*/
    /* axes */
    at = sf_iaxa(Fwav,3); sf_setlabel(at,"t"); if(verb) sf_raxa(at); /* time */
    az = sf_iaxa(Fccc,1); sf_setlabel(az,"z"); if(verb) sf_raxa(az); /* depth */
    ax = sf_iaxa(Fccc,2); sf_setlabel(ax,"x"); if(verb) sf_raxa(ax); /* space x */
    ay = sf_iaxa(Fccc,3); sf_setlabel(ay,"y"); if(verb) sf_raxa(ay); /* space y */

    as = sf_iaxa(Fsou,2); sf_setlabel(as,"s"); if(verb) sf_raxa(as); /* sources */
    ar = sf_iaxa(Frec,2); sf_setlabel(ar,"r"); if(verb) sf_raxa(ar); /* receivers */

    nt = sf_n(at); dt = sf_d(at);
    nz = sf_n(az); dz = sf_d(az);
    nx = sf_n(ax); dx = sf_d(ax);
    ny = sf_n(ay); dy = sf_d(ay);

    ns = sf_n(as);
    nr = sf_n(ar);

	
	/*------------------------------------------------------------*/
    /* other execution parameters */
    if(! sf_getint("nbell",&nbell)) nbell=5;  /* bell size */
    if(verb) sf_warning("nbell=%d",nbell);
    if(! sf_getint("jdata",&jdata)) jdata=1;  /* extract receiver data every jdata time steps */
    if(snap) {  
		if(! sf_getint("jsnap",&jsnap)) jsnap=nt;  /* save wavefield every jsnap time steps */
    }


	/*------------------------------------------------------------*/
    /* expand domain for FD operators and ABC */
    if( !sf_getint("nb",&nb) || nb<NOP) nb=NOP;

	fdm=fdutil3d_init(verb,fsrf,az,ax,ay,nb,1);
	
	sf_setn(az,fdm->nzpad); sf_seto(az,fdm->ozpad); if(verb) sf_raxa(az);
    sf_setn(ax,fdm->nxpad); sf_seto(ax,fdm->oxpad); if(verb) sf_raxa(ax);
    sf_setn(ay,fdm->nypad); sf_seto(ay,fdm->oypad); if(verb) sf_raxa(ay);
	
	
	/*------------------------------------------------------------*/
    /* compute sub-domain dimmensions (domain decomposition) */

	int nyinterior = (fdm->nypad / ngpu); 	// size of sub-domains in y-dimension EXCLUDING any ghost cells from adjacent GPUs
	
	int *nylocal = (int*)malloc(ngpu*sizeof(int));	// size of sub-domains in y-dimension INCLUDING any ghost cells from adjacent GPUs
	
	// all interior nodes need 8 additional ghost slices (4 on each side of the y axis)
	for (int g = 0; g < ngpu; g++){
		nylocal[g] = nyinterior + 8;
	}
	
	// exterior nodes only require 4 additional ghost slices
	if (ngpu >= 2){
		nylocal[0] = nyinterior + 4;
		nylocal[ngpu-1] = nyinterior + 4;
	}
	
	// if using 1 GPU, this GPU holds the entire domain
	if (ngpu == 1){
		nylocal[0] = fdm->nypad;
	}
	
	// check that dimmeionsons are ok for FD kernels
	if ((fdm->nzpad - 8) % 24 != 0){
		sf_error("nz + 2*nb - 8 is not a multiple of 24");
	}
	if ((fdm->nxpad - 8) % 24 != 0){
		sf_error("nx + 2*nb - 8 is not a multiple of 24");
	}
	if ((fdm->nypad % ngpu) != 0){
		sf_error("You are using %d GPUs.\n(ny + 2*nb) must me a multiple of %d\nChange model dimensions or select a different number of GPUs", ngpu, ngpu);
	}


	/*------------------------------------------------------------*/
    /* setup bell for source injection smoothing */
	if (nbell * 2 + 1 > 32){
		sf_error("nbell must be <= 15\n");
	}
	
	float *h_bell;
	h_bell = (float*)malloc((2*nbell+1)*(2*nbell+1)*(2*nbell+1)*sizeof(float));
	
	float s = 0.5*nbell;
    for (iy=-nbell;iy<=nbell;iy++) {
		for (ix=-nbell;ix<=nbell;ix++) {
	    	for(iz=-nbell;iz<=nbell;iz++) {
				h_bell[(iy + nbell) * (2*nbell+1) * (2*nbell+1) + (iz + nbell) * (2*nbell+1) + (ix + nbell)] = exp(-(iz*iz+ix*ix+iy*iy)/s);
	    	}
		}    
    }

	// copy bell coeficients to the GPUs
	float **d_bell = (float**)malloc(ngpu*sizeof(float*));
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		hipMalloc(&d_bell[g], (2*nbell+1)*(2*nbell+1)*(2*nbell+1)*sizeof(float));
		sf_check_gpu_error("hipMalloc d_bell");
		hipMemcpy(d_bell[g], h_bell, (2*nbell+1)*(2*nbell+1)*(2*nbell+1)*sizeof(float), hipMemcpyDefault);
		sf_check_gpu_error("copy d_bell to device");
	}
	
	/*------------------------------------------------------------*/
	
	/*------------------------------------------------------------*/
	/* 3D vector components */
    nc=3;
	ac=sf_maxa(nc  ,0,1);
	/*------------------------------------------------------------*/
	

    /*------------------------------------------------------------*/
     /* setup output data files and arrays */
    sf_oaxa(Fdat,ar,1);
    sf_oaxa(Fdat,ac,2);

    sf_setn(at,nt/jdata);
    sf_setd(at,dt*jdata);
    sf_oaxa(Fdat,at,3);

    if(snap) {
	
		// Used to accumulate wavefield data from other GPUs
		uoz=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
		uox=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
		uoy=sf_floatalloc3(fdm->nzpad,fdm->nxpad,fdm->nypad);
		h_uoz = (float*)malloc(nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		h_uox = (float*)malloc(nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		h_uoy = (float*)malloc(nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		
		nqz=sf_n(az);
		nqx=sf_n(ax);
		nqy=sf_n(ay);

		oqz=sf_o(az);
		oqx=sf_o(ax);
		oqy=sf_o(ay);

		dqz=sf_d(az);
		dqx=sf_d(ax);
		dqy=sf_d(ay);

		acz = sf_maxa(nqz,oqz,dqz); sf_raxa(acz);
		acx = sf_maxa(nqx,oqx,dqx); sf_raxa(acx);
		acy = sf_maxa(nqy,oqy,dqy); sf_raxa(acy);

		uc=sf_floatalloc3(sf_n(acz),sf_n(acx),sf_n(acy));

		ntsnap=0;
		for(it=0; it<nt; it++) {
		    if(it%jsnap==0) ntsnap++;
		}
		sf_setn(at,  ntsnap);
		sf_setd(at,dt*jsnap);
		if(verb) sf_raxa(at);

		sf_oaxa(Fwfl,acz,1);
		sf_oaxa(Fwfl,acx,2);
		sf_oaxa(Fwfl,acy,3);
		sf_oaxa(Fwfl,ac, 4);
		sf_oaxa(Fwfl,at, 5);
    }
    /*------------------------------------------------------------*/
	
	
	/*------------------------------------------------------------*/
    /* read source wavelet(s) and copy to each GPU (into d_ww) */
    ww=sf_floatalloc3(ns,nc,nt); 
    sf_floatread(ww[0][0],nt*nc*ns,Fwav);
	
	float *h_ww;
	h_ww = (float*)malloc(ns*nc*nt*sizeof(float));
	for (int t = 0; t < nt; t++){
		for (int c = 0; c < nc; c++){
			for (int s = 0; s < ns; s++){
				h_ww[t * nc * ns + c * ns + s]=ww[t][c][s];
			}
		}
	}
	
	float **d_ww = (float**)malloc(ngpu*sizeof(float*));
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		hipMalloc(&d_ww[g], ns*nc*nt*sizeof(float));
		sf_check_gpu_error("hipMalloc source wavelet to device");
		hipMemcpy(d_ww[g], h_ww, ns*nc*nt*sizeof(float), hipMemcpyDefault);
		sf_check_gpu_error("copy source wavelet to device");
	}
	
    /*------------------------------------------------------------*/

	
    /*------------------------------------------------------------*/
	/* data array */
	float *h_dd = (float*)malloc(nr * nc * sizeof(float));
	float *h_dd_combined = (float*)malloc(nr * nc * sizeof(float));
	
	float **d_dd = (float**)malloc(ngpu*sizeof(float*));
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		hipMalloc(&d_dd[g], nr*nc*sizeof(float));
		sf_check_gpu_error("allocate data arrays");
	}
    /*------------------------------------------------------------*/
	
	
	/*------------------------------------------------------------*/
    /* setup source/receiver coordinates */
    ss = (pt3d*) sf_alloc(ns,sizeof(*ss)); 
    rr = (pt3d*) sf_alloc(nr,sizeof(*rr)); 

    pt3dread1(Fsou,ss,ns,3); /* read (x,y,z) coordinates */
    pt3dread1(Frec,rr,nr,3); /* read (x,y,z) coordinates */
    
	/* calculate 3d linear interpolation coefficients for source locations and copy to each GPU*/
    cs = lint3d_make(ns,ss,fdm);
	float **d_Sw000 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Sw001 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Sw010 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Sw011 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Sw100 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Sw101 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Sw110 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Sw111 = (float**)malloc(ngpu*sizeof(float*));
	
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		hipMalloc(&d_Sw000[g], ns * sizeof(float));
		hipMalloc(&d_Sw001[g], ns * sizeof(float));
		hipMalloc(&d_Sw010[g], ns * sizeof(float));
		hipMalloc(&d_Sw011[g], ns * sizeof(float));
		hipMalloc(&d_Sw100[g], ns * sizeof(float));
		hipMalloc(&d_Sw101[g], ns * sizeof(float));
		hipMalloc(&d_Sw110[g], ns * sizeof(float));
		hipMalloc(&d_Sw111[g], ns * sizeof(float));
		sf_check_gpu_error("hipMalloc source interpolation coeficients to device");
		hipMemcpy(d_Sw000[g], cs->w000, ns * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_Sw001[g], cs->w001, ns * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_Sw010[g], cs->w010, ns * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_Sw011[g], cs->w011, ns * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_Sw100[g], cs->w100, ns * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_Sw101[g], cs->w101, ns * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_Sw110[g], cs->w110, ns * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_Sw111[g], cs->w111, ns * sizeof(float), hipMemcpyDefault);
		sf_check_gpu_error("copy source interpolation coeficients to device");
		
	}
	
	// z, x, and y coordinates of each source
	int **d_Sjz = (int**)malloc(ngpu*sizeof(int*));
	int **d_Sjx = (int**)malloc(ngpu*sizeof(int*));
	int **d_Sjy = (int**)malloc(ngpu*sizeof(int*));
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		hipMalloc(&d_Sjz[g], ns * sizeof(int));
		hipMalloc(&d_Sjx[g], ns * sizeof(int));
		hipMalloc(&d_Sjy[g], ns * sizeof(int));
		sf_check_gpu_error("hipMalloc source coords to device");
		hipMemcpy(d_Sjz[g], cs->jz, ns * sizeof(int), hipMemcpyDefault);
		hipMemcpy(d_Sjx[g], cs->jx, ns * sizeof(int), hipMemcpyDefault);
		hipMemcpy(d_Sjy[g], cs->jy, ns * sizeof(int), hipMemcpyDefault);	
		sf_check_gpu_error("copy source coords to device");
	}
	
	
	/* calculate 3d linear interpolation coefficients for receiver locations and copy to each GPU*/
	cr = lint3d_make(nr,rr,fdm);
	float **d_Rw000 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Rw001 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Rw010 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Rw011 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Rw100 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Rw101 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Rw110 = (float**)malloc(ngpu*sizeof(float*));
	float **d_Rw111 = (float**)malloc(ngpu*sizeof(float*));
	if (interp){
		for (int g = 0; g < ngpu; g++){
			hipSetDevice(g);
			hipMalloc(&d_Rw000[g], nr * sizeof(float));
			hipMalloc(&d_Rw001[g], nr * sizeof(float));
			hipMalloc(&d_Rw010[g], nr * sizeof(float));
			hipMalloc(&d_Rw011[g], nr * sizeof(float));
			hipMalloc(&d_Rw100[g], nr * sizeof(float));
			hipMalloc(&d_Rw101[g], nr * sizeof(float));
			hipMalloc(&d_Rw110[g], nr * sizeof(float));
			hipMalloc(&d_Rw111[g], nr * sizeof(float));
			sf_check_gpu_error("hipMalloc receiver interpolation coefficients to device");
			hipMemcpy(d_Rw000[g], cr->w000, nr * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_Rw001[g], cr->w001, nr * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_Rw010[g], cr->w010, nr * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_Rw011[g], cr->w011, nr * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_Rw100[g], cr->w100, nr * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_Rw101[g], cr->w101, nr * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_Rw110[g], cr->w110, nr * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_Rw111[g], cr->w111, nr * sizeof(float), hipMemcpyDefault);
			sf_check_gpu_error("copy receiver interpolation coefficients to device");
			
		}
	}

	// z, x, and y coordinates of each receiver
	int **d_Rjz = (int**)malloc(ngpu*sizeof(int*));
	int **d_Rjx = (int**)malloc(ngpu*sizeof(int*));
	int **d_Rjy = (int**)malloc(ngpu*sizeof(int*));
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		hipMalloc(&d_Rjz[g], nr * sizeof(int));
		hipMalloc(&d_Rjx[g], nr * sizeof(int));
		hipMalloc(&d_Rjy[g], nr * sizeof(int));
		sf_check_gpu_error("hipMalloc receiver coords to device");
		hipMemcpy(d_Rjz[g], cr->jz, nr * sizeof(int), hipMemcpyDefault);
		hipMemcpy(d_Rjx[g], cr->jx, nr * sizeof(int), hipMemcpyDefault);
		hipMemcpy(d_Rjy[g], cr->jy, nr * sizeof(int), hipMemcpyDefault);	
		sf_check_gpu_error("copy receiver coords to device");
	}
	
	/*------------------------------------------------------------*/
	
	
	/*------------------------------------------------------------*/	
    /* setup FD coefficients */
    idz = 1/dz;
    idx = 1/dx;
    idy = 1/dy;
	/*------------------------------------------------------------*/


	/*------------------------------------------------------------*/ 
	/* read in model density and stiffness arrays */
	float **d_ro = (float**)malloc(ngpu*sizeof(float*));
	float **d_c11 = (float**)malloc(ngpu*sizeof(float*));
	float **d_c22 = (float**)malloc(ngpu*sizeof(float*));
	float **d_c33 = (float**)malloc(ngpu*sizeof(float*));
	float **d_c44 = (float**)malloc(ngpu*sizeof(float*));
	float **d_c55 = (float**)malloc(ngpu*sizeof(float*));
	float **d_c66 = (float**)malloc(ngpu*sizeof(float*));
	float **d_c12 = (float**)malloc(ngpu*sizeof(float*));
	float **d_c13 = (float**)malloc(ngpu*sizeof(float*));
	float **d_c23 = (float**)malloc(ngpu*sizeof(float*));
	
    float *tt1 = (float*)malloc(nz*nx*ny*sizeof(float));

    /* input density */
    float *h_ro = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float));
    sf_floatread(tt1,nz*nx*ny,Fden);     expand_cpu(tt1, h_ro, fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);

    /* input stiffness */
    float *h_c11 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float));
    float *h_c22 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float)); 
    float *h_c33 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float)); 
    float *h_c44 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float)); 
    float *h_c55 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float)); 
    float *h_c66 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float)); 
    float *h_c12 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float)); 
    float *h_c13 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float)); 
    float *h_c23 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float));
    sf_floatread(tt1,nz*nx*ny,Fccc);    expand_cpu(tt1,h_c11,fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);
    sf_floatread(tt1,nz*nx*ny,Fccc);    expand_cpu(tt1,h_c22,fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);    
    sf_floatread(tt1,nz*nx*ny,Fccc);    expand_cpu(tt1,h_c33,fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);    
    sf_floatread(tt1,nz*nx*ny,Fccc);    expand_cpu(tt1,h_c44,fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);
    sf_floatread(tt1,nz*nx*ny,Fccc);    expand_cpu(tt1,h_c55,fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);    
    sf_floatread(tt1,nz*nx*ny,Fccc);    expand_cpu(tt1,h_c66,fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);
    sf_floatread(tt1,nz*nx*ny,Fccc);    expand_cpu(tt1,h_c12,fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);
    sf_floatread(tt1,nz*nx*ny,Fccc);    expand_cpu(tt1,h_c13,fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);
    sf_floatread(tt1,nz*nx*ny,Fccc);    expand_cpu(tt1,h_c23,fdm->nb, nx, fdm->nxpad, ny, fdm->nypad, nz, fdm->nzpad);
    free(tt1);

	// allocate density and stiffness sub-domain arrays on each GPU and copy the data
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		hipMalloc(&d_ro[g] , nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_c11[g], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_c22[g], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_c33[g], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_c44[g], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_c55[g], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_c66[g], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_c12[g], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_c13[g], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_c23[g], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float));
		sf_check_gpu_error("hipMalloc density and stiffness to device");
		
		hipMemcpy(d_ro[g] , h_ro  + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_c11[g], h_c11 + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_c22[g], h_c22 + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_c33[g], h_c33 + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_c44[g], h_c44 + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_c55[g], h_c55 + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_c66[g], h_c66 + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_c12[g], h_c12 + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_c13[g], h_c13 + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		hipMemcpy(d_c23[g], h_c23 + g * nyinterior * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		sf_check_gpu_error("copy density and stiffness to device");
			
	}
	
	
	/*------------------------------------------------------------*/
	/* Boundary condition setup */
	float **d_bzl_s = (float**)malloc(ngpu*sizeof(float*));
	float **d_bzh_s = (float**)malloc(ngpu*sizeof(float*));
	float **d_bxl_s = (float**)malloc(ngpu*sizeof(float*));
	float **d_bxh_s = (float**)malloc(ngpu*sizeof(float*));
	float **d_byl_s = (float**)malloc(ngpu*sizeof(float*));
	float **d_byh_s = (float**)malloc(ngpu*sizeof(float*));
	
	float *h_bzl_s, *h_bzh_s;
	float *h_bxl_s, *h_bxh_s;
	float *h_byl_s, *h_byh_s;
	
	float spo;
	if(dabc) {
		
		/* one-way abc setup   */
		float d;
		float *vs1 = (float*)malloc(fdm->nzpad * fdm->nxpad * fdm->nypad * sizeof(float));
		
		for (iy = 0; iy < fdm->nypad; iy++) {
		    for (ix = 0; ix < fdm->nxpad; ix++) {
				for (iz = 0; iz < fdm->nzpad; iz++) {
					vs1[iy * fdm->nzpad * fdm->nxpad + iz * fdm->nxpad + ix] = sqrt(h_c55[iy * fdm->nxpad * fdm->nzpad + iz * fdm->nxpad + ix] / h_ro[iy * fdm->nxpad * fdm->nzpad + iz * fdm->nxpad + ix]);
				}
		    }
		}
		
		h_bzl_s = (float*)malloc(fdm->nxpad * nyinterior * sizeof(float));
		h_bzh_s = (float*)malloc(fdm->nxpad * nyinterior * sizeof(float));
		for (int g = 0; g < ngpu; g++){
			hipSetDevice(g);
			for (int ix = 0; ix < fdm->nxpad; ix++){
				for (int iy = 0; iy < nyinterior; iy++){
					d = vs1[(g * nyinterior + iy) * fdm->nzpad * fdm->nxpad + NOP * fdm->nxpad + ix] * dt/fdm->dz;
					h_bzl_s[iy * fdm->nxpad + ix] = (1-d)/(1+d);
				    d = vs1[(g * nyinterior + iy) * fdm->nzpad * fdm->nxpad + (fdm->nzpad-NOP-1) * fdm->nxpad + ix] * dt/fdm->dz;
				 	h_bzh_s[iy * fdm->nxpad + ix] = (1-d)/(1+d);
				}
			}
			
			hipMalloc(&d_bzl_s[g], fdm->nxpad * nyinterior * sizeof(float));
			hipMalloc(&d_bzh_s[g], fdm->nxpad * nyinterior * sizeof(float));
			hipMemcpy(d_bzl_s[g], h_bzl_s, fdm->nxpad * nyinterior * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_bzh_s[g], h_bzh_s, fdm->nxpad * nyinterior * sizeof(float), hipMemcpyDefault);
		}
		
		
		h_bxl_s = (float*)malloc(fdm->nzpad * nyinterior * sizeof(float));
		h_bxh_s = (float*)malloc(fdm->nzpad * nyinterior * sizeof(float));
		for (int g = 0; g < ngpu; g++){
			hipSetDevice(g);
			for (int iz = 0; iz < fdm->nzpad; iz++){
				for (int iy = 0; iy < nyinterior; iy++){
					d = vs1[(g * nyinterior + iy) * fdm->nzpad * fdm->nxpad + iz * fdm->nxpad + NOP] *dt/fdm->dx;
					h_bxl_s[iy * fdm->nzpad + iz] = (1-d)/(1+d);
				    d = vs1[(g * nyinterior + iy) * fdm->nzpad * fdm->nxpad + iz * fdm->nxpad + (fdm->nxpad-NOP-1)] *dt/fdm->dx;
				 	h_bxh_s[iy * fdm->nzpad + iz] = (1-d)/(1+d);
				}
			}
			hipMalloc(&d_bxl_s[g], fdm->nzpad * nyinterior * sizeof(float));
			hipMalloc(&d_bxh_s[g], fdm->nzpad * nyinterior * sizeof(float));
			hipMemcpy(d_bxl_s[g], h_bxl_s, fdm->nzpad * nyinterior * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_bxh_s[g], h_bxh_s, fdm->nzpad * nyinterior * sizeof(float), hipMemcpyDefault);
		}
		
		
		h_byl_s = (float*)malloc(fdm->nzpad * fdm->nxpad * sizeof(float));
		h_byh_s = (float*)malloc(fdm->nzpad * fdm->nxpad * sizeof(float));
		for (int ix = 0; ix < fdm->nxpad; ix++){
			for (int iz = 0; iz < fdm->nzpad; iz++){
				d = vs1[NOP * fdm->nzpad * fdm->nxpad + iz * fdm->nxpad + ix] *dt/fdm->dy;
				h_byl_s[ix * fdm->nzpad + iz] = (1-d)/(1+d);
				d = vs1[(fdm->nypad-NOP-1) * fdm->nzpad * fdm->nxpad + iz * fdm->nxpad + ix] *dt/fdm->dy;
				h_byh_s[ix * fdm->nzpad + iz] = (1-d)/(1+d);
			}
		}
		hipSetDevice(0);
		hipMalloc(&d_byl_s[0], fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemcpy(d_byl_s[0], h_byl_s, fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		
		hipSetDevice(ngpu-1);
		hipMalloc(&d_byh_s[ngpu-1], fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemcpy(d_byh_s[ngpu-1], h_byh_s, fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
		
		sf_check_gpu_error("set up ABC coefficients");
		
		/* sponge set up */
		// sponge coefficients are calculated inside the sponge kernel on GPU based on spo
		spo = (sqrt(2.0) * 4.0f * nb);
		
		free(h_bzl_s); free(h_bzh_s);
		free(h_bxl_s); free(h_bxh_s);
		free(h_byl_s); free(h_byh_s);
		free(vs1);
    }
	/*------------------------------------------------------------*/
	
	
	
	/*------------------------------------------------------------*/
    /* displacement: um = U @ t-1; uo = U @ t; up = U @ t+1 */
	float **d_umx = (float **)malloc(ngpu*sizeof(float*));
	float **d_uox = (float **)malloc(ngpu*sizeof(float*));
	float **d_upx = (float **)malloc(ngpu*sizeof(float*));
	float **d_uax = (float **)malloc(ngpu*sizeof(float*));
	float **d_utx = (float **)malloc(ngpu*sizeof(float*));

	float **d_umy = (float **)malloc(ngpu*sizeof(float*));
	float **d_uoy = (float **)malloc(ngpu*sizeof(float*));
	float **d_upy = (float **)malloc(ngpu*sizeof(float*));
	float **d_uay = (float **)malloc(ngpu*sizeof(float*));
	float **d_uty = (float **)malloc(ngpu*sizeof(float*));

	float **d_umz = (float **)malloc(ngpu*sizeof(float*));
	float **d_uoz = (float **)malloc(ngpu*sizeof(float*));
	float **d_upz = (float **)malloc(ngpu*sizeof(float*));
	float **d_uaz = (float **)malloc(ngpu*sizeof(float*));
	float **d_utz = (float **)malloc(ngpu*sizeof(float*));
	
	float **d_tzz = (float **)malloc(ngpu*sizeof(float*));
	float **d_txx = (float **)malloc(ngpu*sizeof(float*));
	float **d_tyy = (float **)malloc(ngpu*sizeof(float*));
	float **d_txy = (float **)malloc(ngpu*sizeof(float*));
	float **d_tyz = (float **)malloc(ngpu*sizeof(float*));
	float **d_tzx = (float **)malloc(ngpu*sizeof(float*));

	// allocate and initialize displacement, accel, and stress/strain arrasys to 0 on each GPU
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		
		hipMalloc(&d_umx[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_uox[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_upx[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));	
		hipMalloc(&d_uax[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		
		hipMalloc(&d_umy[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_uoy[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_upy[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));	
		hipMalloc(&d_uay[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		
		hipMalloc(&d_umz[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_uoz[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_upz[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));	
		hipMalloc(&d_uaz[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		
		hipMalloc(&d_tzz[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_tyy[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_txx[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_txy[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_tyz[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMalloc(&d_tzx[g], nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		
		sf_check_gpu_error("allocate grid arrays");
		
		
		hipMemset(d_umx[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_uox[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_upx[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_uax[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		
		hipMemset(d_umy[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_uoy[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_upy[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_uay[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		
		hipMemset(d_umz[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_uoz[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_upz[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_uaz[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		
		hipMemset(d_tzz[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_tyy[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_txx[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_txy[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_tyz[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		hipMemset(d_tzx[g], 0, nylocal[g] * fdm->nzpad * fdm->nxpad * sizeof(float));
		
		sf_check_gpu_error("initialize grid arrays");
	}
	
	
	/*------------------------------------------------------------*/
    /* precompute 1/ro * dt^2 									  */	
	/*------------------------------------------------------------*/
	for (int g = 0; g < ngpu; g++){
		hipSetDevice(g);
		dim3 dimGrid1(ceil(fdm->nxpad/8.0f),ceil(fdm->nzpad/8.0f),ceil(nyinterior/8.0f));
		dim3 dimBlock1(8,8,8);
		computeRo<<<dimGrid1, dimBlock1>>>(d_ro[g], dt, fdm->nxpad, fdm->nzpad, nyinterior);
	}
	sf_check_gpu_error("computeRo Kernel");
	
	
	/*------------------------------------------------------------*/
    /* 
     *  MAIN LOOP
     */
    /*------------------------------------------------------------*/
    if(verb) fprintf(stderr,"\n");
    for (it=0; it<nt; it++) {
		if(verb) fprintf(stderr,"\b\b\b\b\b%d",it);
		
		/*------------------------------------------------------------*/
		/* from displacement to strain                                */
		/*		- Compute strains from displacements as in equation 1 */
		/*			- Step #1	(Steps denoted are as in Figure 2)	  */
 		/*------------------------------------------------------------*/
		for (int g = 0; g < ngpu; g++){
			hipSetDevice(g);
			dim3 dimGrid2((fdm->nxpad-2*NOP)/24.0f, (fdm->nzpad-2*NOP)/24.0f);
			dim3 dimBlock2(24,24,1);
			dispToStrain<<<dimGrid2, dimBlock2, 32*32*3*sizeof(float)>>>(fdm->nxpad, nylocal[g], fdm->nzpad, d_uox[g], d_uoy[g], d_uoz[g], d_txx[g], d_tyy[g], d_tzz[g], d_txy[g], d_tyz[g], d_tzx[g], idx, idy, idz);
		}
		sf_check_gpu_error("dispToStrain Kernel");
		
		/*------------------------------------------------------------*/
		/* from strain to stress                                      */
		/*		- Compute stress from strain as in equation 2		  */
		/*			- Step #2										  */
		/*------------------------------------------------------------*/
		for (int g = 0; g < ngpu; g++){
			hipSetDevice(g);
			dim3 dimGrid3(ceil(fdm->nxpad/192.0f), fdm->nzpad, nyinterior);
			dim3 dimBlock3(192,1,1);
			strainToStress<<<dimGrid3, dimBlock3>>>(g, fdm->nxpad, fdm->nzpad, nyinterior, d_c11[g], d_c12[g], d_c13[g], d_c22[g], d_c23[g], d_c33[g], d_c44[g], d_c55[g], d_c66[g], d_txx[g], d_tyy[g], d_tzz[g], d_txy[g], d_tyz[g], d_tzx[g]);
		}
		sf_check_gpu_error("strainToStress Kernel");
		
			
		/*------------------------------------------------------------*/
		/* free surface                                               */
		/*		- sets the z-component of stress tensor along the	  */
		/*			free surface boundary to 0						  */
		/*			- Step #3										  */
		/*------------------------------------------------------------*/
		if(fsrf) {
			for (int g = 0; g < ngpu; g++){
				hipSetDevice(g);
				dim3 dimGrid4(ceil(fdm->nxpad/8.0f), ceil(fdm->nb/8.0f), ceil(nyinterior/8.0f));
				dim3 dimBlock4(8,8,8);
				freeSurf<<<dimGrid4, dimBlock4>>>(g, fdm->nxpad, nyinterior, fdm->nzpad, fdm->nb, d_tzz[g], d_tyz[g], d_tzx[g]);
			}
			sf_check_gpu_error("freeSurf Kernel");
		}
		
		
		/*------------------------------------------------------------*/
		/* inject stress source                                       */
		/*		- Step #4											  */
		/*------------------------------------------------------------*/
		if(ssou) {
			for (int g = 0; g < ngpu; g++){
				hipSetDevice(g);
				dim3 dimGrid5(ns, 1, 1);
				dim3 dimBlock5(2 * nbell + 1, 2 * nbell + 1, 1);
				lint3d_bell_gpu<<<dimGrid5, dimBlock5>>>(g, it, nc, ns, 0, nbell, fdm->nxpad, nyinterior, fdm->nzpad, d_tzz[g], d_bell[g], d_Sjx[g], d_Sjz[g], d_Sjy[g], d_ww[g], d_Sw000[g], d_Sw001[g], d_Sw010[g], d_Sw011[g], d_Sw100[g], d_Sw101[g], d_Sw110[g], d_Sw111[g]);
				lint3d_bell_gpu<<<dimGrid5, dimBlock5>>>(g, it, nc, ns, 1, nbell, fdm->nxpad, nyinterior, fdm->nzpad, d_txx[g], d_bell[g], d_Sjx[g], d_Sjz[g], d_Sjy[g], d_ww[g], d_Sw000[g], d_Sw001[g], d_Sw010[g], d_Sw011[g], d_Sw100[g], d_Sw101[g], d_Sw110[g], d_Sw111[g]);
				lint3d_bell_gpu<<<dimGrid5, dimBlock5>>>(g, it, nc, ns, 2, nbell, fdm->nxpad, nyinterior, fdm->nzpad, d_tyy[g], d_bell[g], d_Sjx[g], d_Sjz[g], d_Sjy[g], d_ww[g], d_Sw000[g], d_Sw001[g], d_Sw010[g], d_Sw011[g], d_Sw100[g], d_Sw101[g], d_Sw110[g], d_Sw111[g]);	
			}
			sf_check_gpu_error("lint3d_bell_gpu Kernel");
		}
		
		
		/*------------------------------------------------------------*/
		/* exchange halo regions of d_t arrays between GPUs           */
		/*------------------------------------------------------------*/		
		if (ngpu > 1){ // using multiple GPUs, must exchange halo regions between neighboring GPUs
			
			// high halo region of d_t arrays on GPU 0 to GPU 1
			hipMemcpy(d_tzz[1], d_tzz[0] + (fdm->nxpad * fdm->nzpad * (nyinterior - 4)), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_tyy[1], d_tyy[0] + (fdm->nxpad * fdm->nzpad * (nyinterior - 4)), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_txx[1], d_txx[0] + (fdm->nxpad * fdm->nzpad * (nyinterior - 4)), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_txy[1], d_txy[0] + (fdm->nxpad * fdm->nzpad * (nyinterior - 4)), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_tyz[1], d_tyz[0] + (fdm->nxpad * fdm->nzpad * (nyinterior - 4)), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_tzx[1], d_tzx[0] + (fdm->nxpad * fdm->nzpad * (nyinterior - 4)), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			
			// exchange halo regions of d_t arrays between all internal GPUs
			for (int g = 1; g < ngpu-1; g++){
				// high halo region of GPU g to low halo region of GPU g+1
				hipMemcpy(d_tzz[g+1], d_tzz[g] + (fdm->nxpad * fdm->nzpad * nyinterior), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_tyy[g+1], d_tyy[g] + (fdm->nxpad * fdm->nzpad * nyinterior), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_txx[g+1], d_txx[g] + (fdm->nxpad * fdm->nzpad * nyinterior), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_txy[g+1], d_txy[g] + (fdm->nxpad * fdm->nzpad * nyinterior), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_tyz[g+1], d_tyz[g] + (fdm->nxpad * fdm->nzpad * nyinterior), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_tzx[g+1], d_tzx[g] + (fdm->nxpad * fdm->nzpad * nyinterior), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				
				// low halo region of GPU g to high halo region of GPU g-1
				hipMemcpy(d_tzz[g-1] + (fdm->nxpad * fdm->nzpad * (nylocal[g-1] - 4)), d_tzz[g] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_tyy[g-1] + (fdm->nxpad * fdm->nzpad * (nylocal[g-1] - 4)), d_tyy[g] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_txx[g-1] + (fdm->nxpad * fdm->nzpad * (nylocal[g-1] - 4)), d_txx[g] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_txy[g-1] + (fdm->nxpad * fdm->nzpad * (nylocal[g-1] - 4)), d_txy[g] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_tyz[g-1] + (fdm->nxpad * fdm->nzpad * (nylocal[g-1] - 4)), d_tyz[g] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_tzx[g-1] + (fdm->nxpad * fdm->nzpad * (nylocal[g-1] - 4)), d_tzx[g] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			}
			
			// low halo region of d_t arrays on GPU (ngpu-1) to GPU (ngpu-2)
			hipMemcpy(d_tzz[ngpu-2] + (fdm->nxpad * fdm->nzpad * (nylocal[ngpu-2] - 4)), d_tzz[ngpu-1] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_tyy[ngpu-2] + (fdm->nxpad * fdm->nzpad * (nylocal[ngpu-2] - 4)), d_tyy[ngpu-1] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_txx[ngpu-2] + (fdm->nxpad * fdm->nzpad * (nylocal[ngpu-2] - 4)), d_txx[ngpu-1] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_txy[ngpu-2] + (fdm->nxpad * fdm->nzpad * (nylocal[ngpu-2] - 4)), d_txy[ngpu-1] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_tyz[ngpu-2] + (fdm->nxpad * fdm->nzpad * (nylocal[ngpu-2] - 4)), d_tyz[ngpu-1] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_tzx[ngpu-2] + (fdm->nxpad * fdm->nzpad * (nylocal[ngpu-2] - 4)), d_tzx[ngpu-1] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			
		}
		
		
		/*------------------------------------------------------------*/
		/* from stress to acceleration  (first term in RHS of eq. 3)  */
		/*		- Step #5											  */
		/*------------------------------------------------------------*/
		for (int g = 0; g < ngpu; g++){
			hipSetDevice(g);
			dim3 dimGrid6((fdm->nxpad-2*NOP)/24.0f, (fdm->nzpad-2*NOP)/24.0f);
			dim3 dimBlock6(24,24,1);
			stressToAccel<<<dimGrid6, dimBlock6, 32*32*5*sizeof(float)>>>(fdm->nxpad, fdm->nzpad, nylocal[g], idx, idy, idz, d_txx[g], d_tyy[g], d_tzz[g], d_txy[g], d_tzx[g], d_tyz[g], d_uax[g], d_uay[g], d_uaz[g]);
		}
		sf_check_gpu_error("stressToAccel Kernel");
	
	
		/*------------------------------------------------------------*/
		/* inject acceleration source  (second term in RHS of eq. 3)  */
		/*		- Step #6											  */
		/*------------------------------------------------------------*/
		if(!ssou) {
			for (int g = 0; g < ngpu; g++){
				hipSetDevice(g);
				dim3 dimGrid7(ns, 1, 1);
				dim3 dimBlock7(2 * nbell + 1, 2 * nbell + 1, 1);
				lint3d_bell_gpu<<<dimGrid7, dimBlock7>>>(g, it, nc, ns, 0, nbell, fdm->nxpad, nyinterior, fdm->nzpad, d_uaz[g], d_bell[g], d_Sjx[g], d_Sjz[g], d_Sjy[g], d_ww[g], d_Sw000[g], d_Sw001[g], d_Sw010[g], d_Sw011[g], d_Sw100[g], d_Sw101[g], d_Sw110[g], d_Sw111[g]);
				lint3d_bell_gpu<<<dimGrid7, dimBlock7>>>(g, it, nc, ns, 1, nbell, fdm->nxpad, nyinterior, fdm->nzpad, d_uax[g], d_bell[g], d_Sjx[g], d_Sjz[g], d_Sjy[g], d_ww[g], d_Sw000[g], d_Sw001[g], d_Sw010[g], d_Sw011[g], d_Sw100[g], d_Sw101[g], d_Sw110[g], d_Sw111[g]);
				lint3d_bell_gpu<<<dimGrid7, dimBlock7>>>(g, it, nc, ns, 2, nbell, fdm->nxpad, nyinterior, fdm->nzpad, d_uay[g], d_bell[g], d_Sjx[g], d_Sjz[g], d_Sjy[g], d_ww[g], d_Sw000[g], d_Sw001[g], d_Sw010[g], d_Sw011[g], d_Sw100[g], d_Sw101[g], d_Sw110[g], d_Sw111[g]);	
			}

			sf_check_gpu_error("lint3d_bell_gpu Kernel");
		}
		
		
		/*------------------------------------------------------------*/
		/* step forward in time                                       */
		/*		- Compute forward time step based on acceleration	  */
		/*			- Step #7										  */
		/*------------------------------------------------------------*/
		for (int g = 0; g < ngpu; g++){
			hipSetDevice(g);
			dim3 dimGrid8(ceil(fdm->nxpad/192.0f), fdm->nzpad, nyinterior);
			dim3 dimBlock8(192,1,1);
			stepTime<<<dimGrid8, dimBlock8>>>(g, fdm->nxpad, nyinterior, fdm->nzpad, d_ro[g], d_uox[g], d_umx[g], d_uax[g], d_upx[g], d_uoy[g], d_umy[g], d_uay[g], d_upy[g], d_uoz[g], d_umz[g], d_uaz[g], d_upz[g]);
		}
		sf_check_gpu_error("stepTime Kernel");
		
	
		/* circulate wavefield arrays */
		for (int g = 0; g < ngpu; g++){
			d_utz[g]=d_umz[g]; d_uty[g]=d_umy[g]; d_utx[g]=d_umx[g];
			d_umz[g]=d_uoz[g]; d_umy[g]=d_uoy[g]; d_umx[g]=d_uox[g];
			d_uoz[g]=d_upz[g]; d_uoy[g]=d_upy[g]; d_uox[g]=d_upx[g];
			d_upz[g]=d_utz[g]; d_upy[g]=d_uty[g]; d_upx[g]=d_utx[g];
		}
		

		/*------------------------------------------------------------*/
		/* apply boundary conditions                                  */
		/*		- Step #8											  */
		/*------------------------------------------------------------*/
		if(dabc) {
			/*---------------------------------------------------------------*/
			/* apply One-way Absorbing BC as in (Clayton and Enquist, 1977)  */
			/*---------------------------------------------------------------*/
			for (int g = 0; g < ngpu; g++){
				hipSetDevice(g);
				dim3 dimGrid_abc_XY(ceil(fdm->nxpad/32.0f),ceil(nyinterior/32.0f),2);
				dim3 dimBlock_abc_XY(32,32,1);
				abcone3d_apply_XY<<<dimGrid_abc_XY,dimBlock_abc_XY>>>(g, fdm->nxpad, nyinterior, fdm->nzpad, d_uox[g], d_umx[g], d_bzl_s[g], d_bzh_s[g]);
				abcone3d_apply_XY<<<dimGrid_abc_XY,dimBlock_abc_XY>>>(g, fdm->nxpad, nyinterior, fdm->nzpad, d_uoy[g], d_umy[g], d_bzl_s[g], d_bzh_s[g]);
				abcone3d_apply_XY<<<dimGrid_abc_XY,dimBlock_abc_XY>>>(g, fdm->nxpad, nyinterior, fdm->nzpad, d_uoz[g], d_umz[g], d_bzl_s[g], d_bzh_s[g]);
				
				dim3 dimGrid_abc_ZY(2, ceil(nyinterior/32.0f), ceil(fdm->nzpad/32.0f));
				dim3 dimBlock_abc_ZY(1,32,32);
				abcone3d_apply_ZY<<<dimGrid_abc_ZY,dimBlock_abc_ZY>>>(g, fdm->nxpad, nyinterior, fdm->nzpad, d_uox[g], d_umx[g], d_bxl_s[g], d_bxh_s[g]);
				abcone3d_apply_ZY<<<dimGrid_abc_ZY,dimBlock_abc_ZY>>>(g, fdm->nxpad, nyinterior, fdm->nzpad, d_uoy[g], d_umy[g], d_bxl_s[g], d_bxh_s[g]);
				abcone3d_apply_ZY<<<dimGrid_abc_ZY,dimBlock_abc_ZY>>>(g, fdm->nxpad, nyinterior, fdm->nzpad, d_uoz[g], d_umz[g], d_bxl_s[g], d_bxh_s[g]);
			}
			
			hipSetDevice(0);
			dim3 dimGrid_abc_XZ(ceil(fdm->nxpad/32.0f),1,ceil(fdm->nzpad/32.0f));
			dim3 dimBlock_abc_XZ(32,1,32);
			abcone3d_apply_XZ_low<<<dimGrid_abc_XZ,dimBlock_abc_XZ>>>(fdm->nxpad, fdm->nzpad, d_uox[0], d_umx[0], d_byl_s[0]);
			abcone3d_apply_XZ_low<<<dimGrid_abc_XZ,dimBlock_abc_XZ>>>(fdm->nxpad, fdm->nzpad, d_uoy[0], d_umy[0], d_byl_s[0]);
			abcone3d_apply_XZ_low<<<dimGrid_abc_XZ,dimBlock_abc_XZ>>>(fdm->nxpad, fdm->nzpad, d_uoz[0], d_umz[0], d_byl_s[0]);
			
			hipSetDevice(ngpu-1);
			abcone3d_apply_XZ_high<<<dimGrid_abc_XZ,dimBlock_abc_XZ>>>(fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, d_uox[ngpu-1], d_umx[ngpu-1], d_byh_s[ngpu-1]);
			abcone3d_apply_XZ_high<<<dimGrid_abc_XZ,dimBlock_abc_XZ>>>(fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, d_uoy[ngpu-1], d_umy[ngpu-1], d_byh_s[ngpu-1]);
			abcone3d_apply_XZ_high<<<dimGrid_abc_XZ,dimBlock_abc_XZ>>>(fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, d_uoz[ngpu-1], d_umz[ngpu-1], d_byh_s[ngpu-1]);


			/*---------------------------------------------------------------*/
			/* apply Sponge BC as in (Cerjan, et al., 1985)                  */
			/*---------------------------------------------------------------*/
			for (int g = 0; g < ngpu; g++){
				hipSetDevice(g);
				dim3 dimGrid_spng_XY(ceil(fdm->nxpad/192.0f),nyinterior,1);
				dim3 dimBlock_spng_XY(192,1,1);                                            
				sponge3d_apply_XY<<<dimGrid_spng_XY,dimBlock_spng_XY>>>(g, d_umz[g], fdm->nxpad, nyinterior, fdm->nzpad, nb);
				sponge3d_apply_XY<<<dimGrid_spng_XY,dimBlock_spng_XY>>>(g, d_uoz[g], fdm->nxpad, nyinterior, fdm->nzpad, nb);
				sponge3d_apply_XY<<<dimGrid_spng_XY,dimBlock_spng_XY>>>(g, d_upz[g], fdm->nxpad, nyinterior, fdm->nzpad, nb);
			
				sponge3d_apply_XY<<<dimGrid_spng_XY,dimBlock_spng_XY>>>(g, d_umx[g], fdm->nxpad, nyinterior, fdm->nzpad, nb);
				sponge3d_apply_XY<<<dimGrid_spng_XY,dimBlock_spng_XY>>>(g, d_uox[g], fdm->nxpad, nyinterior, fdm->nzpad, nb);
				sponge3d_apply_XY<<<dimGrid_spng_XY,dimBlock_spng_XY>>>(g, d_upx[g], fdm->nxpad, nyinterior, fdm->nzpad, nb);
			
				sponge3d_apply_XY<<<dimGrid_spng_XY,dimBlock_spng_XY>>>(g, d_umy[g], fdm->nxpad, nyinterior, fdm->nzpad, nb);
				sponge3d_apply_XY<<<dimGrid_spng_XY,dimBlock_spng_XY>>>(g, d_uoy[g], fdm->nxpad, nyinterior, fdm->nzpad, nb);
				sponge3d_apply_XY<<<dimGrid_spng_XY,dimBlock_spng_XY>>>(g, d_upy[g], fdm->nxpad, nyinterior, fdm->nzpad, nb);
			
			
				dim3 dimGrid_spng_ZY(ceil(nb/8.0f),ceil(fdm->nzpad/8.0f),ceil(nyinterior/8.0f));
				dim3 dimBlock_spng_ZY(8,8,8);
				sponge3d_apply_ZY<<<dimGrid_spng_ZY,dimBlock_spng_ZY>>>(g, d_umz[g], fdm->nxpad, nyinterior, fdm->nzpad, nb, nx, spo);
				sponge3d_apply_ZY<<<dimGrid_spng_ZY,dimBlock_spng_ZY>>>(g, d_uoz[g], fdm->nxpad, nyinterior, fdm->nzpad, nb, nx, spo);
				sponge3d_apply_ZY<<<dimGrid_spng_ZY,dimBlock_spng_ZY>>>(g, d_upz[g], fdm->nxpad, nyinterior, fdm->nzpad, nb, nx, spo);
			
				sponge3d_apply_ZY<<<dimGrid_spng_ZY,dimBlock_spng_ZY>>>(g, d_umx[g], fdm->nxpad, nyinterior, fdm->nzpad, nb, nx, spo);
				sponge3d_apply_ZY<<<dimGrid_spng_ZY,dimBlock_spng_ZY>>>(g, d_uox[g], fdm->nxpad, nyinterior, fdm->nzpad, nb, nx, spo);
				sponge3d_apply_ZY<<<dimGrid_spng_ZY,dimBlock_spng_ZY>>>(g, d_upx[g], fdm->nxpad, nyinterior, fdm->nzpad, nb, nx, spo);
			
				sponge3d_apply_ZY<<<dimGrid_spng_ZY,dimBlock_spng_ZY>>>(g, d_umy[g], fdm->nxpad, nyinterior, fdm->nzpad, nb, nx, spo);
				sponge3d_apply_ZY<<<dimGrid_spng_ZY,dimBlock_spng_ZY>>>(g, d_uoy[g], fdm->nxpad, nyinterior, fdm->nzpad, nb, nx, spo);
				sponge3d_apply_ZY<<<dimGrid_spng_ZY,dimBlock_spng_ZY>>>(g, d_upy[g], fdm->nxpad, nyinterior, fdm->nzpad, nb, nx, spo);
			}
			
			
			hipSetDevice(0);
			dim3 dimGrid_spng_XZ(ceil(fdm->nxpad/192.0f),1,fdm->nzpad);
			dim3 dimBlock_spng_XZ(192,1,1);
			sponge3d_apply_XZ_low<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_umz[0], fdm->nxpad, fdm->nzpad, nb);
			sponge3d_apply_XZ_low<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_uoz[0], fdm->nxpad, fdm->nzpad, nb);
			sponge3d_apply_XZ_low<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_upz[0], fdm->nxpad, fdm->nzpad, nb);
			
			sponge3d_apply_XZ_low<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_umx[0], fdm->nxpad, fdm->nzpad, nb);
			sponge3d_apply_XZ_low<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_uox[0], fdm->nxpad, fdm->nzpad, nb);
			sponge3d_apply_XZ_low<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_upx[0], fdm->nxpad, fdm->nzpad, nb);
			
			sponge3d_apply_XZ_low<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_umy[0], fdm->nxpad, fdm->nzpad, nb);
			sponge3d_apply_XZ_low<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_uoy[0], fdm->nxpad, fdm->nzpad, nb);
			sponge3d_apply_XZ_low<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_upy[0], fdm->nxpad, fdm->nzpad, nb);
			
			hipSetDevice(ngpu-1);
			sponge3d_apply_XZ_high<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_umz[ngpu-1], fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, nb);
			sponge3d_apply_XZ_high<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_uoz[ngpu-1], fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, nb);
			sponge3d_apply_XZ_high<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_upz[ngpu-1], fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, nb);
			
			sponge3d_apply_XZ_high<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_umx[ngpu-1], fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, nb);
			sponge3d_apply_XZ_high<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_uox[ngpu-1], fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, nb);
			sponge3d_apply_XZ_high<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_upx[ngpu-1], fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, nb);
			
			sponge3d_apply_XZ_high<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_umy[ngpu-1], fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, nb);
			sponge3d_apply_XZ_high<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_uoy[ngpu-1], fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, nb);
			sponge3d_apply_XZ_high<<<dimGrid_spng_XZ,dimBlock_spng_XZ>>>(d_upy[ngpu-1], fdm->nxpad, nylocal[ngpu-1], fdm->nzpad, nb);

			sf_check_gpu_error("Boundary Condition Kernels");			
		}
		
		
		/*------------------------------------------------------------*/
		/* exchange halo regions of d_uo arrays between GPUs          */
		/*------------------------------------------------------------*/
		if (ngpu > 1){
			
			// high halo region of d_uo arrays on GPU 0 to GPU 1
			hipMemcpy(d_uox[1], d_uox[0] + (fdm->nxpad * fdm->nzpad * (nyinterior - 4)), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_uoy[1], d_uoy[0] + (fdm->nxpad * fdm->nzpad * (nyinterior - 4)), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_uoz[1], d_uoz[0] + (fdm->nxpad * fdm->nzpad * (nyinterior - 4)), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			
			// exchange halo regions of d_uo arrays between all internal GPUs
			for (int g = 1; g < ngpu-1; g++){
				// high halo region of d_uo arrays on GPU g to low halo region on GPU g+1
				hipMemcpy(d_uox[g+1], d_uox[g] + (fdm->nxpad * fdm->nzpad * nyinterior), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_uoy[g+1], d_uoy[g] + (fdm->nxpad * fdm->nzpad * nyinterior), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_uoz[g+1], d_uoz[g] + (fdm->nxpad * fdm->nzpad * nyinterior), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				
				// low halo region of d_uo arrays on GPU g to high halo region on GPU g-1
				hipMemcpy(d_uox[g-1] + (fdm->nxpad * fdm->nzpad * (nylocal[g-1] - 4)), d_uox[g] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_uoy[g-1] + (fdm->nxpad * fdm->nzpad * (nylocal[g-1] - 4)), d_uoy[g] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(d_uoz[g-1] + (fdm->nxpad * fdm->nzpad * (nylocal[g-1] - 4)), d_uoz[g] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			}
			
			// low halo region of d_uo arrays on GPU (ngpu-1) to GPU (ngpu-2)
			hipMemcpy(d_uox[ngpu-2] + (fdm->nxpad * fdm->nzpad * (nylocal[ngpu-2] - 4)), d_uox[ngpu-1] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_uoy[ngpu-2] + (fdm->nxpad * fdm->nzpad * (nylocal[ngpu-2] - 4)), d_uoy[ngpu-1] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(d_uoz[ngpu-2] + (fdm->nxpad * fdm->nzpad * (nylocal[ngpu-2] - 4)), d_uoz[ngpu-1] + (4 * fdm->nxpad * fdm->nzpad), 4 * fdm->nxpad * fdm->nzpad * sizeof(float), hipMemcpyDefault);
			
		}
			
		
		/*------------------------------------------------------------*/
		/* cut wavefield and save 									  */
		/*		- Step #9											  */
		/*------------------------------------------------------------*/
		if(snap && it%jsnap==0) {
			
			// write GPU 0's portion of the wavefield into output arrays
			hipMemcpy(h_uox, d_uox[0], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(h_uoy, d_uoy[0], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
			hipMemcpy(h_uoz, d_uoz[0], nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
			for (int y = 0; y < nyinterior; y++){
				for (int z = 0; z < fdm->nzpad; z++){
					for (int x = 0; x < fdm->nxpad; x++){
						uox[y][x][z] = h_uox[y * fdm->nzpad * fdm->nxpad + z * fdm->nxpad + x];
						uoy[y][x][z] = h_uoy[y * fdm->nzpad * fdm->nxpad + z * fdm->nxpad + x];
						uoz[y][x][z] = h_uoz[y * fdm->nzpad * fdm->nxpad + z * fdm->nxpad + x];
					}
				}
			}
			

			// write other GPU's portions of wavefield data into output arrays
			for (int g = 1; g < ngpu; g++){
				hipMemcpy(h_uox, d_uox[g] + 4 * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(h_uoy, d_uoy[g] + 4 * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
				hipMemcpy(h_uoz, d_uoz[g] + 4 * fdm->nzpad * fdm->nxpad, nyinterior * fdm->nzpad * fdm->nxpad * sizeof(float), hipMemcpyDefault);
				
				for (int y = 0; y < nyinterior; y++){
					for (int z = 0; z < fdm->nzpad; z++){
						for (int x = 0; x < fdm->nxpad; x++){
							uox[g * nyinterior + y][x][z] = h_uox[y * fdm->nzpad * fdm->nxpad + z * fdm->nxpad + x];
							uoy[g * nyinterior + y][x][z] = h_uoy[y * fdm->nzpad * fdm->nxpad + z * fdm->nxpad + x];
							uoz[g * nyinterior + y][x][z] = h_uoz[y * fdm->nzpad * fdm->nxpad + z * fdm->nxpad + x];
						}
					}
				}
			}

			// Write wavefield arrays to output file
			cut3d(uoz,uc,fdm,acz,acx,acy);
			sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);

			cut3d(uox,uc,fdm,acz,acx,acy);
			sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);

			cut3d(uoy,uc,fdm,acz,acx,acy);
			sf_floatwrite(uc[0][0],sf_n(acx)*sf_n(acy)*sf_n(acz),Fwfl);

		}
		
		/*------------------------------------------------------------*/
		/* extract receiver data									  */
		/*------------------------------------------------------------*/
		if(it%jdata==0) {
			if (interp){	// use interpolation
				for (int g = 0; g < ngpu; g++){
					hipSetDevice(g);
					hipMemset(d_dd[g], 0, nr*nc*sizeof(float));
					dim3 dimGrid_extract(MIN(nr,ceil(nr/1024.0f)), 1, 1);
					dim3 dimBlock_extract(MIN(nr, 1024), 1, 1);
					lint3d_extract_gpu<<<dimGrid_extract, dimBlock_extract>>>(g, d_dd[g], nr, fdm->nxpad, nyinterior, fdm->nzpad, d_uoz[g], d_uox[g], d_uoy[g], d_Rjz[g], d_Rjx[g], d_Rjy[g], d_Rw000[g], d_Rw001[g], d_Rw010[g], d_Rw011[g], d_Rw100[g], d_Rw101[g], d_Rw110[g], d_Rw111[g]);
				}
				sf_check_gpu_error("lint3d_extract kernel");
			}
			else {		// no interpolation
				for (int g = 0; g < ngpu; g++){
					hipSetDevice(g);
					hipMemset(d_dd[g], 0, nr*nc*sizeof(float));
					dim3 dimGrid_extract(MIN(nr,ceil(nr/1024.0f)), 1, 1);
					dim3 dimBlock_extract(MIN(nr, 1024), 1, 1);
					extract_gpu<<<dimGrid_extract, dimBlock_extract>>>(g, d_dd[g], nr, fdm->nxpad, nyinterior, fdm->nzpad, d_uoz[g], d_uox[g], d_uoy[g], d_Rjz[g], d_Rjx[g], d_Rjy[g]);
				}
				sf_check_gpu_error("extract_gpu kernel");
		
			}
			
			// copy GPU 0's receiver data into h_dd_combined
			hipMemcpy(h_dd_combined, d_dd[0], nr * nc * sizeof(float), hipMemcpyDefault);
			
			// add all other GPU's recever data to h_dd_combined
			for (int g = 1; g < ngpu; g++){
				hipMemcpy(h_dd, d_dd[g], nr * nc * sizeof(float), hipMemcpyDefault);
				for (int i = 0; i < nr * nc; i++){
					h_dd_combined[i] += h_dd[i];
				}
			}
			
			// write receiver data to output file
			sf_floatwrite(h_dd_combined, nr*nc, Fdat);
		}
		
		
	}	// END MAIN LOOP
	
	
	/*------------------------------------------------------------*/
    /* deallocate host arrays */

	free(**ww); free(*ww); free(ww); free(h_ww);
	free(h_dd); free(h_dd_combined);
	free(ss); free(rr);
	free(h_bell);
	free(h_ro);
	free(h_c11); free(h_c22); free(h_c33); free(h_c44); free(h_c55); free(h_c66); free(h_c12); free(h_c13); free(h_c23);
	
	if (snap){
		free(h_uoz); free(h_uox); free(h_uoy);
		free(**uc);  free(*uc);  free(uc);
		free(**uoz); free(*uoz); free(uoz);
	    free(**uox); free(*uox); free(uox);
	    free(**uoy); free(*uoy); free(uoy);
	}
	
	
	/*------------------------------------------------------------*/
    /* deallocate GPU arrays */

	for (int g = 0; g < ngpu; g++){
	
		hipFree(&d_ww[g]);
		hipFree(&d_dd[g]);
		hipFree(&d_bell[g]);
	
		hipFree(&d_ro[g]);
		hipFree(&d_c11[g]);
		hipFree(&d_c22[g]);
		hipFree(&d_c33[g]);
		hipFree(&d_c44[g]);
		hipFree(&d_c55[g]);
		hipFree(&d_c66[g]);
		hipFree(&d_c12[g]);
		hipFree(&d_c13[g]);
		hipFree(&d_c23[g]);
	
		if (dabc){
			hipFree(&d_bzl_s[g]);
			hipFree(&d_bzh_s[g]);
			hipFree(&d_bxl_s[g]);
			hipFree(&d_bxh_s[g]);
			hipFree(&d_byl_s[0]);
			hipFree(&d_byh_s[ngpu-1]);
		}
	
		hipFree(&d_umx[g]); hipFree(&d_umy[g]); hipFree(&d_umz[g]);
		hipFree(&d_uox[g]); hipFree(&d_uoy[g]); hipFree(&d_uoz[g]);
		hipFree(&d_upx[g]); hipFree(&d_upy[g]); hipFree(&d_upz[g]);
		hipFree(&d_uax[g]); hipFree(&d_uay[g]); hipFree(&d_uaz[g]);
	
		hipFree(&d_tzz[g]); hipFree(&d_tyy[g]); hipFree(&d_txx[g]); 
		hipFree(&d_txy[g]); hipFree(&d_tyz[g]); hipFree(&d_tzx[g]);
	
		hipFree(&d_Sjz[g]);
		hipFree(&d_Sjx[g]);
		hipFree(&d_Sjy[g]);
		hipFree(&d_Sw000[g]);
		hipFree(&d_Sw001[g]);
		hipFree(&d_Sw010[g]);
		hipFree(&d_Sw011[g]);
		hipFree(&d_Sw100[g]);
		hipFree(&d_Sw101[g]);
		hipFree(&d_Sw110[g]);
		hipFree(&d_Sw111[g]);
	
		hipFree(&d_Rjz[g]);
		hipFree(&d_Rjx[g]);
		hipFree(&d_Rjy[g]);
		if (interp){
			hipFree(&d_Rw000[g]);
			hipFree(&d_Rw001[g]);
			hipFree(&d_Rw010[g]);
			hipFree(&d_Rw011[g]);
			hipFree(&d_Rw100[g]);
			hipFree(&d_Rw101[g]);
			hipFree(&d_Rw110[g]);
			hipFree(&d_Rw111[g]);
		}
	}
	
	
	sf_close();
	exit(0);
	
}
	
	
	
