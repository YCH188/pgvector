#ifndef DISTANCE_GPU_H
#define DISTANCE_GPU_H

#include <stdbool.h>
#include <stddef.h>

typedef struct DistanceGpuDevice
{
	int			device;				/* selected device id */
	char		name[256];			/* device name */
	int			major;				/* compute capability major */
	int			minor;				/* compute capability minor */
	size_t		totalMem;			/* total global memory in bytes */
	int			multiProcessorCount;/* SM count */
	int			batchSize;			/* vectors per batch, set by distance_gpu_configure */
	bool		configured;			/* whether distance_gpu_configure has run */
}			DistanceGpuDevice;

typedef enum DistanceGpuMetric
{
	DISTANCE_GPU_L2 = 0,
	DISTANCE_GPU_NEG_IP = 1,		/* -(a . b)                       (assign only) */
	DISTANCE_GPU_ANGULAR = 2		/* acos(a . b) / pi, unit vectors (k-means only) */
}			DistanceGpuMetric;

#ifdef __cplusplus
extern "C" {
#endif

bool		distance_gpu_available(void);
void		distance_gpu_set_batch_size(int size);
int			distance_gpu_device_count(void);
void		distance_gpu_set_device(int device);
void		distance_gpu_set_concurrency(int n);
const DistanceGpuDevice *distance_gpu_device(void);
bool		distance_gpu_configure(int dim, int numCenters, size_t elemSize);
bool		distance_gpu_float_terms(const float *samples, int numSamples,
							const float *centers, int numCenters,
							int dim, DistanceGpuMetric metric,
							float *a2, float *b2, float *ab);
bool		distance_gpu_half_terms(const unsigned short *samples, int numSamples,
							const unsigned short *centers, int numCenters,
							int dim, DistanceGpuMetric metric,
							float *a2, float *b2, float *ab);
bool		distance_gpu_float_argmin(const float *samples, int numSamples,
						  const float *centers, int numCenters,
						  int dim, DistanceGpuMetric metric,
						  int *closest, float *distances);
bool		distance_gpu_half_argmin(const unsigned short *samples, int numSamples,
							const unsigned short *centers, int numCenters,
							int dim, DistanceGpuMetric metric,
							int *closest, float *distances);

/*
 * Fused k-means iteration path. The Elkan lower bound matrix, closest
 * assignments and upper bounds stay device-resident across iterations,
 * so the full numSamples x numCenters distance matrix never crosses the
 * bus: only (closest, upper, changes) — 8 bytes per sample per
 * iteration — is downloaded.
 *
 * distance_gpu_kmeans_bind must be called once with the initial bounds
 * (from the host k-means bootstrap) before the first iteration; the
 * iteration call then runs GEMM plus the fused argmin kernel per batch,
 * and also scatter-adds the per-center sums and counts (host Step 4's
 * accumulation) while the sample matrix is in VRAM — downloaded
 * afterwards with distance_gpu_kmeans_getcenters.
 * distance_gpu_kmeans_newcenters applies the Elkan bound update for the
 * moved centers (host steps 5 and 6) on the device. On any failure the
 * caller pulls the still-valid state back with the sync calls and
 * continues on the CPU. distance_gpu_kmeans_release frees the
 * device-resident state once k-means finishes.
 */
bool		distance_gpu_kmeans_bind(const float *lowerBound,
							const int *closestCenters,
							const float *upperBound,
							int numSamples, int numCenters, int dim);
bool		distance_gpu_kmeans_float_iteration(const float *samples, int numSamples,
								const float *centers, int numCenters,
								int dim, DistanceGpuMetric metric);
bool		distance_gpu_kmeans_half_iteration(const unsigned short *samples, int numSamples,
								const unsigned short *centers, int numCenters,
								int dim, DistanceGpuMetric metric);
bool		distance_gpu_kmeans_newcenters(const float *newcdist,
								int numCenters, int numSamples);
bool		distance_gpu_kmeans_getcenters(float *agg, int *centerCounts,
								int numCenters, int dim);
bool		distance_gpu_kmeans_sync(int *closestCenters, float *upperBound,
							int *changes, int numSamples);
bool		distance_gpu_kmeans_sync_bounds(float *lowerBound, int numSamples,
								int numCenters);
void		distance_gpu_kmeans_release(void);

/*
 * k-means++ seeding support (L2, vector type): the sample matrix and its
 * squared norms are bound once, then one round per chosen center uploads
 * only that center row and downloads the squared distances of all samples
 * to it (the weights for the D^2 weighted selection). Falls back to the
 * host InitCenters loop if any call fails.
 */
bool		distance_gpu_kmeans_kpp_bind(const float *samples, int numSamples,
							int dim);
bool		distance_gpu_kmeans_kpp_round(const float *center, int dim,
							int numSamples, float *sqDist);
void		distance_gpu_kmeans_kpp_release(void);

#ifdef __cplusplus
}
#endif

#endif
