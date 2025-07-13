__global__ void medianFilter(unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        unsigned char window[9];
        int k = 0;

        // Fill the local window
        for (int i = -1; i <= 1; i++) {
            for (int j = -1; j <= 1; j++) {
                window[k++] = input[(y + i) * width + (x + j)];
            }
        }

        // bubble sort
        for (int i = 0; i < 9; i++) {
            for (int j = i + 1; j < 9; j++) {
                if (window[i] > window[j]) {
                    unsigned char tmp = window[i];
                    window[i] = window[j];
                    window[j] = tmp;
                }
            }
        }
        // The median
        output[y * width + x] = window[4];
    }
}
