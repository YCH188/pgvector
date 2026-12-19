/*
 * CPU implementation used when the NVCC compiler is not available.
 */

#include "distancegpu.h"

bool
distance_gpu_available(void)
{
	return false;
}

void
distance_gpu_set_batch_size(int size)
{
	/* no-op: GPU not built */
}

const DistanceGpuDevice *
distance_gpu_device(void)
{
	return NULL;
}

bool
distance_gpu_configure(int dim, int numCenters, size_t elemSize)
{
	return false;
}

bool
distance_gpu_float_terms(const float *samples, int numSamples,
						  const float *centers, int numCenters,
						  int dim, DistanceGpuMetric metric,
						  float *a2, float *b2, float *ab)
{
	return false;
}

bool
distance_gpu_half_terms(const unsigned short *samples, int numSamples,
						const unsigned short *centers, int numCenters,
						int dim, DistanceGpuMetric metric,
						float *a2, float *b2, float *ab)
{
	return false;
}

bool
distance_gpu_float_argmin(const float *samples, int numSamples,
						  const float *centers, int numCenters,
						  int dim, DistanceGpuMetric metric,
						  int *closest, float *distances)
{
	return false;
}

bool
distance_gpu_half_argmin(const unsigned short *samples, int numSamples,
						 const unsigned short *centers, int numCenters,
						 int dim, DistanceGpuMetric metric,
						 int *closest, float *distances)
{
	return false;
}

int
distance_gpu_device_count(void)
{
	return 0;
}

void
distance_gpu_set_device(int device)
{
	/* no-op: GPU not built */
}

void
distance_gpu_set_concurrency(int n)
{
	/* no-op: GPU not built */
}
