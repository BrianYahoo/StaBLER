// Each block follows a single trajectory without altering its dynamics. K is transposed.
// The two additional peak variables record bounds at every integration step, including burn-in.
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <math.h>

__device__ double response(double mu, double a, double b, double d) {
    const double z = d * (a * mu - b);
    if (fabs(z)<1.e-4) return (1. + z*(.5+z/12.))/d;
    if (z < -35.) return -z*exp(z)/(d*(-expm1(z)));
    return z/(d*(-expm1(-z)));
}

__global__ void __launch_bounds__(1024) trajectories(
    const double* kt, const double* wei, const double* wie, const double* mu,
    const double* si, const double* sigma, const double* omega,
    int n, int trials, int frames, int warmup, int stride, double dt,
    unsigned long long seed, int parts, int common, double s0, double* bold,
    double* diag) {
    extern __shared__ double deviations[];
    const int j = threadIdx.x, track = blockIdx.x, fit = track/trials;
    const bool active = j<n;
    const int index = fit*n + j;
    const unsigned long long stream = common ? track % trials : track;
    kt += (long long)fit*n*n;
    sigma += fit*2*n;
    double e=0, i=0, x=0, f=0, v=0, q=0;
    double peak=0, peak_i=0, peak_z=0;
    int outside=0;
    curandStatePhilox4_32_10_t rng;
    if (active) curand_init(seed,stream*n+j,0,&rng);
    const double sd=sqrt(dt/parts);
    const double beta=1.+.66*log(.66)/.34;
    for (int step=1; step<=warmup+frames*stride; ++step) {
        if (active) deviations[j]=e;
        __syncthreads();
        if (active) {
            double input=0;
            for (int k=0;k<n;++k) input=fma(kt[k*n+j],deviations[k],input);
            const double de=input-wie[index]*i, di=wei[index]*e-i;
            const double fe=-(s0+e)*10.0+.641*(1.0-s0-e)*response(mu[index]+de,310,125,.16);
            const double fi=-(si[index]+i)*100.0+response(.7*.382+wei[index]*s0-si[index]+di,615,177,.087);
            double ne=0, ni=0;
            for (int k=0;k<parts;++k) {
                double2 w=curand_normal2_double(&rng);
                ne+=w.x; ni+=w.y;
            }
            // Simultaneous Euler updates, with linearized vascular dynamics.
            double dx=e-.65*x-.41*f;
            double dv=(f-v/.32)/.98, dq=(beta*f-q+(.32-1)*v/.32)/.98;
            f+=dt*x; x+=dt*dx; v+=dt*dv; q+=dt*dq;
            e+=dt*fe+sd*sigma[j]*ne; i+=dt*fi+sd*sigma[n+j]*ni;
            peak=fmax(peak,fabs(e));
            peak_i=fmax(peak_i,fabs(i));
            peak_z=fmax(peak_z,fabs(e-omega[index]*i));
            if (!(s0+e>0 && s0+e<1 && si[index]+i>0 && si[index]+i<1 && f>-1 && v>-1 && q>-1))
                outside=1;
            if (step>warmup && (step-warmup)%stride==0) {
                int frame=(step-warmup)/stride-1;
                bold[((long long)track*frames+frame)*n+j]=.02*(-3.72*q+.527*(v-q)/(1+v)-.53*v);
            }
        }
        __syncthreads();
    }
    if (active) {
        long long out=((long long)track*n+j)*6;
        diag[out]=e; diag[out+1]=i;
        diag[out+2]=peak; diag[out+3]=outside;
        diag[out+4]=peak_i; diag[out+5]=peak_z;
    }
}

extern "C" int run_ensemble(const double* kt, const double* wei, const double* wie,
    const double* mu, const double* si, const double* sigma, const double* omega,
    int n, int models, int trials, int frames, int warmup, int stride, double dt,
    unsigned long long seed, int parts, int common, double s0, double* bold, double* diag) {
    trajectories<<<models*trials,((n+31)/32)*32,n*sizeof(double)>>>(
        kt,wei,wie,mu,si,sigma,omega,n,trials,frames,warmup,stride,dt,seed,parts,
        common,s0,bold,diag);
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) return (int)status;
    return (int)cudaDeviceSynchronize();
}
