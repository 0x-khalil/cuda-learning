__global__ void sobelFilter(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        // Sobel kernels
        int Gx = (-1 * input[(y - 1) * width + (x - 1)]) + (1 * input[(y - 1) * width + (x + 1)]) +
                 (-2 * input[(y) * width + (x - 1)])   + (2 * input[(y) * width + (x + 1)]) +
                 (-1 * input[(y + 1) * width + (x - 1)]) + (1 * input[(y + 1) * width + (x + 1)]);

        int Gy = (-1 * input[(y - 1) * width + (x - 1)]) + (-2 * input[(y - 1) * width + (x)]) + (-1 * input[(y - 1) * width + (x + 1)]) +
                 (1 * input[(y + 1) * width + (x - 1)])  + (2 * input[(y + 1) * width + (x)])  + (1 * input[(y + 1) * width + (x + 1)]);

        float magnitude = sqrtf((float)(Gx * Gx + Gy * Gy));
        output[y * width + x] = (magnitude > 255) ? 255 : (unsigned char)magnitude;
    }
}
