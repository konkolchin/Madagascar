/* Named peer subgate. Does not rewrite halo copies onto the host. */
#include <hip/hip_runtime.h>
#include <stdio.h>

int main(void)
{
    int ndev = 0;
    hipGetDeviceCount(&ndev);
    printf("ndev=%d\n", ndev);
    if (ndev < 2) {
        printf("PEER_SUBGATE=not_passed reason=fewer_than_2_devices\n");
        return 2;
    }
    int can01 = 0, can10 = 0;
    hipDeviceCanAccessPeer(&can01, 0, 1);
    hipDeviceCanAccessPeer(&can10, 1, 0);
    printf("can_0_to_1=%d can_1_to_0=%d\n", can01, can10);
    if (!can01 || !can10) {
        printf("PEER_SUBGATE=not_passed reason=hipDeviceCanAccessPeer\n");
        return 2;
    }
    hipSetDevice(0);
    float *src = NULL;
    hipMalloc(&src, 256 * sizeof(float));
    hipMemset(src, 0, 256 * sizeof(float));
    hipSetDevice(1);
    float *dst = NULL;
    hipMalloc(&dst, 256 * sizeof(float));
    hipError_t err = hipMemcpy(dst, src, 256 * sizeof(float), hipMemcpyDefault);
    hipFree(dst);
    hipSetDevice(0);
    hipFree(src);
    if (err != hipSuccess) {
        printf("PEER_SUBGATE=not_passed reason=%s\n", hipGetErrorString(err));
        return 2;
    }
    printf("PEER_SUBGATE=passed\n");
    return 0;
}
