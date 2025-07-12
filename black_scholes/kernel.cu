#include <math.h>

__device__ float cndGPU(float d) {
    const float A1 = 0.31938153f, A2 = -0.356563782f, A3 = 1.781477937f;
    const float A4 = -1.821255978f, A5 = 1.330274429f;
    const float RSQRT2PI = 0.39894228040143267793994605993438f;

    float K = 1.0f / (1.0f + 0.2316419f * fabsf(d));
    float cnd = RSQRT2PI * expf(-0.5f * d * d) * (K * (A1 + K * (A2 + K * (A3 + K * (A4 + K * A5)))));
    return (d > 0) ? 1.0f - cnd : cnd;
}

__global__ void blackScholes(float* d_Call, float* d_Put, float* d_S, float* d_X, float* d_T, float R, float V, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < N) {
        float S = d_S[i], X = d_X[i], T = d_T[i];
        float sqrtT = sqrtf(T);
        float d1 = (logf(S / X) + (R + 0.5f * V * V) * T) / (V * sqrtT);
        float d2 = d1 - V * sqrtT;
        float CNDD1 = cndGPU(d1);
        float CNDD2 = cndGPU(d2);

        float expRT = expf(-R * T);
        d_Call[i] = S * CNDD1 - X * expRT * CNDD2;
        d_Put[i] = X * expRT * (1.0f - CNDD2) - S * (1.0f - CNDD1);
    }
}
