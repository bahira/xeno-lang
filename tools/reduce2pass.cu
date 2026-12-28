#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cmath>
#include <ctime>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e) { printf("CUDA %s @ %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_sum(float v, float* s) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (!lane) s[wid] = v;
    __syncthreads();
    v = (threadIdx.x < ((blockDim.x + 31) >> 5)) ? s[threadIdx.x] : 0.f;
    if (!wid) v = warp_sum(v);
    return v;
}
__global__ void reduce_1block(const float* x, long n, float* out) {
    __shared__ float s[32];
    float acc = 0;
    for (long i = threadIdx.x; i < n; i += blockDim.x) acc += x[i];
    acc = block_sum(acc, s);
    if (!threadIdx.x) *out = acc;
}
__global__ void reduce_pass1(const float* x, long n, float* partial) {
    __shared__ float s[32];
    float acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; n > 0 && i < (size_t)n; i += (size_t)gridDim.x * blockDim.x) acc += x[i];
    acc = block_sum(acc, s);
    if (!threadIdx.x) partial[blockIdx.x] = acc;
}
__global__ void reduce_pass2(const float* partial, int nb, float* out) {
    __shared__ float s[32];
    float acc = 0;
    for (int i = threadIdx.x; i < nb; i += blockDim.x) acc += partial[i];
    acc = block_sum(acc, s);
    if (!threadIdx.x) *out = acc;
}
static double now() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
int main() {
    const long sizes[] = {1L << 20, 1L << 24, 1L << 26};
    for (int si = 0; si < 3; si++) {
        long n = sizes[si];
        float *x, *d; x = (float*)malloc(n * sizeof(float));
        for (long i = 0; i < n; i++) x[i] = (float)((i * 2654435761u) % 1000) / 1000.f - 0.5f;
        CK(cudaMalloc(&d, n * sizeof(float)));
        CK(cudaMemcpy(d, x, n * sizeof(float), cudaMemcpyHostToDevice));
        double ref = 0; for (long i = 0; i < n; i++) ref += (double)x[i];
        const int blocks = 1024, threads = 256;
        float *partial, *out; CK(cudaMalloc(&partial, blocks * sizeof(float))); CK(cudaMalloc(&out, sizeof(float)));
        float h1, h2;
        double best1 = 1e9, best2 = 1e9;
        for (int r = 0; r < 10; r++) {
            double t0 = now(); reduce_1block<<<1, threads>>>(d, n, out); CK(cudaDeviceSynchronize()); best1 = fmin(best1, now() - t0);
            t0 = now();
            reduce_pass1<<<blocks, threads>>>(d, n, partial);
            reduce_pass2<<<1, threads>>>(partial, blocks, out);
            CK(cudaDeviceSynchronize()); best2 = fmin(best2, now() - t0);
        }
        reduce_1block<<<1, threads>>>(d, n, out); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h1, out, 4, cudaMemcpyDeviceToHost));
        reduce_pass1<<<blocks, threads>>>(d, n, partial); reduce_pass2<<<1, threads>>>(partial, blocks, out); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(&h2, out, 4, cudaMemcpyDeviceToHost));
        double gb = n * 4.0 / 1e9;
        printf("n=%9ld  1block %8.3f ms (%6.1f GB/s) err %.3e | 2pass %8.3f ms (%6.1f GB/s) err %.3e | speedup %.2fx\n",
               n, best1 * 1e3, gb / best1, fabs((h1 - ref) / ref), best2 * 1e3, gb / best2, fabs((h2 - ref) / ref), best1 / best2);
        cudaFree(d); cudaFree(partial); cudaFree(out); free(x);
    }
    return 0;
}
