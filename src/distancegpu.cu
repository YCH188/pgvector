/*
 * The GPU computes only the matrix operations:
 *   a^2: ||samples[i]||^2  via a warp-shuffle squared-norm kernel (L2 only)
 *   b^2: ||centers[j]||^2 via the same kernel                  (L2 only)
 *   a*b: samples x centers^T  via cublasSgemm (FP32 path) or, for halfvec,
 *        cublasGemmEx with CUDA_R_16F operands, a CUBLAS_COMPUTE_32F
 *        accumulator and an FP32 output (FP16 tensor core path)
 *
 * The k-means iteration path additionally keeps the Elkan bounds
 * device-resident and fuses the argmin into a kernel (see
 * kmeans_iter_kernel), so the full distance matrix never crosses the
 * bus.
 */

#include "distancegpu.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <float.h>
#include <stdio.h>
#include <string.h>

#define WARP_SIZE 32
#define WARPS_PER_BLOCK 8

static DistanceGpuDevice cached_device;
static cublasHandle_t cublas_handle = NULL;

static bool initialized = false;
static bool available = false;
static int requested_batch_size = 4096;
static int requested_device = -1;		/* -1 = pick the largest-memory device */
static int requested_concurrency = 1;	/* processes sharing a device */

/*
 * Minimum batch size the GPU will serve. Each GPU call pays a fixed
 * overhead (a dozen kernel launches, H2D/D2H transfers and stream
 * synchronization) regardless of the row count, so a batch below this
 * is faster on the CPU and the callers fall back to their CPU paths.
 *
 * The floor follows the requested batch size but is capped at the
 * default of 4096: a user who lowered ivfflat.gpu_batch_size gets the
 * smaller floor, while the default (or a raised value) keeps 4096, so
 * memory-constrained builds fall back to the CPU instead of crawling
 * on tiny GPU batches.
 */
static int
min_gpu_batch(void)
{
	return requested_batch_size < 4096 ? requested_batch_size : 4096;
}

/*
 * Per-format GEMM work buffers (the sample / center matrices and their
 * products), instantiated for float (vector) and __half (halfvec).
 *
 * The sample and center matrices keep the native format: halfvec stays
 * half end to end (halved upload traffic and device buffers, FP16 tensor
 * core GEMM), vector stays FP32. The GEMM output matrix, the squared
 * norms and the argmin results are always FP32 (halfvec dot products can
 * exceed the half range 65504 for real-world magnitudes, and the norm /
 * argmin kernels accumulate in FP32, matching what the CPU halfvec
 * distance procs compute).
 *
 * Allocated on first use, grown when a larger batch / center count /
 * dimension is requested, and kept across calls so that per-batch
 * cudaMalloc/cudaFree (which synchronize the device) are avoided.
 */
template <typename T>
struct WorkBuffers
{
	T		 *centers;			/* maxCenters x dim */
	float  *centerSq;			/* maxCenters (b^2, FP32) */
	T		 *samples;			/* maxBatch x dim */
	float  *sampleSq;			/* maxBatch (a^2, FP32) */
	float  *ab;					/* maxBatch x maxCenters (FP32) */
	int	 	dim;
	int	 	maxCenters;
	int	 	maxBatch;
};

static WorkBuffers<float> g_bufF;
static WorkBuffers<__half> g_bufH;

/*
 * Double-buffered argmin outputs, pinned host slots and streams, shared
 * by the FP32 and FP16 (GEMM) argmin paths: the outputs are always
 * (int, float) pairs regardless of the operand format.
 */
static int   *dbuf_argminIdx[2] = {NULL, NULL};	/* 2 slots x maxBatch */
static float *dbuf_argminDist[2] = {NULL, NULL};/* 2 slots x maxBatch */
static int    slot_maxBatch = 0;

/* Pinned host memory for overlapped result download (2 slots) */
static int   *hbuf_argminIdx[2] = {NULL, NULL};
static float *hbuf_argminDist[2] = {NULL, NULL};

/* Two-stream pipeline for the argmin path */
static cudaStream_t work_streams[2] = {NULL, NULL};
static cudaEvent_t batch_done[2] = {NULL, NULL};

template <typename T>
static void
free_gemm_buffers(WorkBuffers<T> &buf)
{
	cudaFree(buf.centers);
	buf.centers = NULL;
	cudaFree(buf.centerSq);
	buf.centerSq = NULL;
	cudaFree(buf.samples);
	buf.samples = NULL;
	cudaFree(buf.sampleSq);
	buf.sampleSq = NULL;
	cudaFree(buf.ab);
	buf.ab = NULL;
	buf.dim = 0;
	buf.maxCenters = 0;
	buf.maxBatch = 0;
}

static void
free_argmin_slots(void)
{
	for (int s = 0; s < 2; s++)
	{
		cudaFree(dbuf_argminIdx[s]);
		dbuf_argminIdx[s] = NULL;
		cudaFree(dbuf_argminDist[s]);
		dbuf_argminDist[s] = NULL;
		cudaFreeHost(hbuf_argminIdx[s]);
		hbuf_argminIdx[s] = NULL;
		cudaFreeHost(hbuf_argminDist[s]);
		hbuf_argminDist[s] = NULL;
	}
	slot_maxBatch = 0;
}

/*
 * Persistent k-means state: the Elkan lower bound matrix, closest
 * assignments, upper bounds and the per-iteration change counter stay
 * device-resident across the k-means iterations, so the full
 * numSamples x numCenters distance matrix never crosses the bus. The
 * state is grown (never shrinks) between builds and released by
 * distance_gpu_kmeans_release once k-means finishes, since the bound
 * matrix can be large (numSamples x numCenters floats). If a build is
 * interrupted by an error the state simply stays allocated and is reused
 * (or regrown) by the next build.
 */
static float *km_lower = NULL;		/* numSamples x numCenters */
static int   *km_closest = NULL;	/* numSamples */
static float *km_upper = NULL;		/* numSamples */
static int   *km_changes = NULL;	/* 1 */
static float *km_newcdist = NULL;	/* numCenters (step 5 upload) */
static float *km_agg = NULL;		/* numCenters x dim (step 4 sums) */
static int   *km_counts = NULL;	/* numCenters (step 4 counts) */
static int    km_maxSamples = 0;
static int    km_maxCenters = 0;
static int    km_maxDim = 0;

static void
free_kmeans_state(void)
{
	cudaFree(km_lower);
	km_lower = NULL;
	cudaFree(km_closest);
	km_closest = NULL;
	cudaFree(km_upper);
	km_upper = NULL;
	cudaFree(km_changes);
	km_changes = NULL;
	cudaFree(km_newcdist);
	km_newcdist = NULL;
	cudaFree(km_agg);
	km_agg = NULL;
	cudaFree(km_counts);
	km_counts = NULL;
	km_maxSamples = 0;
	km_maxCenters = 0;
	km_maxDim = 0;
}

/*
 * Ensure the k-means state can hold numSamples x numCenters with
 * numCenters x dim accumulator rows. Grown on demand (never shrinks); an
 * allocation failure returns false and the caller falls back to the CPU
 * path.
 */
static bool
ensure_kmeans_state(int numSamples, int numCenters, int dim)
{
	int			newSamples;
	int			newCenters;
	int			newDim;

	if (numSamples <= km_maxSamples && numCenters <= km_maxCenters
		&& dim <= km_maxDim && km_lower != NULL)
		return true;

	newSamples = numSamples > km_maxSamples ? numSamples : km_maxSamples;
	newCenters = numCenters > km_maxCenters ? numCenters : km_maxCenters;
	newDim = dim > km_maxDim ? dim : km_maxDim;

	/* Every buffer scales with its axes, so growth is a full realloc */
	free_kmeans_state();

	if (cudaMalloc((void **) &km_lower,
				   (size_t) newSamples * newCenters * sizeof(float)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &km_closest,
				   (size_t) newSamples * sizeof(int)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &km_upper,
				   (size_t) newSamples * sizeof(float)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &km_changes, sizeof(int)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &km_newcdist,
				   (size_t) newCenters * sizeof(float)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &km_agg,
				   (size_t) newCenters * newDim * sizeof(float)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &km_counts,
				   (size_t) newCenters * sizeof(int)) != cudaSuccess)
		goto fail;

	km_maxSamples = newSamples;
	km_maxCenters = newCenters;
	km_maxDim = newDim;
	return true;

fail:
	cudaGetLastError();
	free_kmeans_state();
	return false;
}

static void
free_work_buffers(void)
{
	free_gemm_buffers(g_bufF);
	free_gemm_buffers(g_bufH);
	free_argmin_slots();
}

static void free_kpp_state(void);

static void
cleanup_state(void)
{
	free_work_buffers();
	free_kmeans_state();
	free_kpp_state();
	for (int s = 0; s < 2; s++)
	{
		if (work_streams[s] != NULL)
		{
			cudaStreamDestroy(work_streams[s]);
			work_streams[s] = NULL;
		}
		if (batch_done[s] != NULL)
		{
			cudaEventDestroy(batch_done[s]);
			batch_done[s] = NULL;
		}
	}
	if (cublas_handle != NULL)
	{
		cublasDestroy_v2(cublas_handle);
		cublas_handle = NULL;
	}
	memset(&cached_device, 0, sizeof(cached_device));
	cached_device.configured = false;
	initialized = false;
	available = false;
}

/*
 * Initialize the device once: enumerate all devices and pick the one
 * with the most total memory (ties broken by compute capability).
 * Cache its properties and create a cuBLAS handle on it.
 */
static bool
init_device(void)
{
	int			count = 0;
	int			best = -1;
	size_t		bestMem = 0;
	int			bestCC = -1;
	bool		requestedSeen = false;

	if (initialized)
		return available;

	initialized = true;
	available = false;

	if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
	{
		cudaGetLastError();
		return false;
	}

	for (int i = 0; i < count; i++)
	{
		cudaDeviceProp prop;

		if (cudaGetDeviceProperties(&prop, i) != cudaSuccess)
			continue;

		int			cc = prop.major * 100 + prop.minor;

		if (prop.totalGlobalMem > bestMem ||
			(prop.totalGlobalMem == bestMem && cc > bestCC))
		{
			best = i;
			bestMem = prop.totalGlobalMem;
			bestCC = cc;
		}

		if (i == requested_device)
			requestedSeen = true;
	}

	if (best < 0)
		return false;

	/*
	 * Honor a per-process device selection (set by ivfbuild.c: the build
	 * leader uses device 0 and parallel workers round-robin across the
	 * device count). Out-of-range values fall back to the automatic
	 * largest-memory choice computed above.
	 */
	if (requestedSeen)
		best = requested_device;

	if (cudaSetDevice(best) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	if (cudaFree(0) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	{
		cudaDeviceProp prop;

		if (cudaGetDeviceProperties(&prop, best) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}

		cached_device.device = best;

		/*
		 * cudaDeviceProp::name is char[256] in the CUDA headers (names
		 * longer than that are truncated by CUDA itself), and
		 * cached_device.name is the same size, so the copy cannot
		 * overflow. snprintf still guarantees NUL termination even if
		 * the CUDA field size ever changes.
		 */
		snprintf(cached_device.name, sizeof(cached_device.name), "%s",
				 prop.name);
		cached_device.major = prop.major;
		cached_device.minor = prop.minor;
		cached_device.totalMem = prop.totalGlobalMem;
		cached_device.multiProcessorCount = prop.multiProcessorCount;
	}

	if (cublasCreate_v2(&cublas_handle) != CUBLAS_STATUS_SUCCESS)
	{
		cleanup_state();
		return false;
	}

	available = true;
	return true;
}

extern "C" bool
distance_gpu_available(void)
{
	return init_device();
}

extern "C" void
distance_gpu_set_batch_size(int size)
{
	/* GUC range is 1..65536; guard against out-of-range callers */
	if (size > 0)
		requested_batch_size = size;
}

extern "C" int
distance_gpu_device_count(void)
{
	int			count = 0;

	if (cudaGetDeviceCount(&count) != cudaSuccess)
	{
		cudaGetLastError();
		return 0;
	}

	return count > 0 ? count : 0;
}

extern "C" void
distance_gpu_set_device(int device)
{
	requested_device = device;
}

extern "C" void
distance_gpu_set_concurrency(int n)
{
	requested_concurrency = n > 0 ? n : 1;
}

extern "C" const DistanceGpuDevice *
distance_gpu_device(void)
{
	if (!init_device())
		return NULL;

	return &cached_device;
}

/*
 * Device memory needed by a batch of the given size: the sample and
 * center matrices ((batch + numCenters) rows of dim elements), the GEMM
 * output matrix (batch x numCenters floats, always FP32), and the two
 * squared-norm vectors. elemBytes is the per-element size of the sample /
 * center matrices (float for the FP32 path, half for the FP16 path).
 */
static size_t
batch_memory_needed(int batch, int numCenters, int dim, int elemBytes)
{
	return (size_t) batch * dim * elemBytes
		+ (size_t) numCenters * dim * elemBytes
		+ (size_t) batch * numCenters * sizeof(float)
		+ ((size_t) batch + (size_t) numCenters) * sizeof(float);
}

/*
 * Pre-compute the per-batch vector count from dim and numCenters,
 * using the device's total memory (stable across calls) rather than
 * the currently free memory, so the configured batch size is also
 * stable. The distance calls read the cached size and only cap it at
 * the per-call sample count; if an allocation no longer fits at
 * runtime, ensure_gemm_buffers fails and the caller falls back to the
 * CPU.
 */
extern "C" bool
distance_gpu_configure(int dim, int numCenters, size_t elemSize)
{
	size_t		budget;
	size_t		estBudget;
	size_t		need;
	int			batch;
	int			elemBytes;

	if (!init_device())
		return false;

	if (dim <= 0 || numCenters <= 0)
		return false;

	/* Map the element size to the GEMM path: float or IEEE half bits */
	if (elemSize == sizeof(float))
		elemBytes = (int) sizeof(float);
	else if (elemSize == sizeof(__half))
		elemBytes = (int) sizeof(__half);
	else
		return false;

	budget = cached_device.totalMem / (4 * (size_t) requested_concurrency);

	/*
	 * Cap the budget at what the requested batch actually needs, so a
	 * large card does not keep device buffers larger than the build
	 * itself requires. The estimate scales with the vector dimension
	 * and the list count: ivfflat indexes up to 2000 dimensions for
	 * vector (8 KB per float row) and 4000 for halfvec, far beyond the
	 * flat 1024-byte per-vector estimate this replaces, which starved
	 * high-dimensional / many-list builds.
	 */
	estBudget = batch_memory_needed(requested_batch_size, numCenters,
									dim, elemBytes);
	if (estBudget < budget)
		budget = estBudget;

	batch = requested_batch_size;

	for (;;)
	{
		need = batch_memory_needed(batch, numCenters, dim, elemBytes);

		if (need <= budget)
			break;

		/*
		 * Do not shrink below the minimum batch: a smaller batch is
		 * not worth the fixed per-call GPU overhead, so refuse to
		 * configure and let the caller fall back to the CPU.
		 */
		if (batch <= min_gpu_batch())
		{
			cached_device.batchSize = 0;
			cached_device.configured = false;
			return false;
		}

		batch /= 2;
	}

	cached_device.batchSize = batch;
	cached_device.configured = true;
	return true;
}

/*
 * Double-buffered (idx, dist) outputs, pinned host slots and streams
 * shared by the FP32 and FP16 argmin paths (the outputs are format-
 * independent), for the L2 and negative inner product metrics.
 */
static bool
ensure_argmin_slots(int batch)
{
	int			newBatch;

	if (batch <= slot_maxBatch && dbuf_argminIdx[0] != NULL
		&& work_streams[0] != NULL)
		return true;

	newBatch = batch > slot_maxBatch ? batch : slot_maxBatch;
	free_argmin_slots();

	for (int s = 0; s < 2; s++)
	{
		if (cudaMalloc((void **) &dbuf_argminIdx[s],
					   (size_t) newBatch * sizeof(int)) != cudaSuccess)
			goto fail;
		if (cudaMalloc((void **) &dbuf_argminDist[s],
					   (size_t) newBatch * sizeof(float)) != cudaSuccess)
			goto fail;
		if (cudaMallocHost((void **) &hbuf_argminIdx[s],
						   (size_t) newBatch * sizeof(int)) != cudaSuccess)
			goto fail;
		if (cudaMallocHost((void **) &hbuf_argminDist[s],
						   (size_t) newBatch * sizeof(float)) != cudaSuccess)
			goto fail;
	}
	slot_maxBatch = newBatch;

	/* Streams and events are created once and reused */
	if (work_streams[0] == NULL)
	{
		for (int s = 0; s < 2; s++)
		{
			if (cudaStreamCreate(&work_streams[s]) != cudaSuccess)
				goto fail;
			if (cudaEventCreate(&batch_done[s]) != cudaSuccess)
				goto fail;
		}
	}

	return true;

fail:
	cudaGetLastError();
	free_argmin_slots();
	return false;
}

/*
 * Ensure the GEMM buffers of one format can hold batch / numCenters /
 * dim. Grows (never shrinks) each axis; a dimension change forces a full
 * reallocation since every buffer depends on it. The argmin output slots
 * and streams are shared between formats.
 */
template <typename T>
static bool
ensure_gemm_buffers(WorkBuffers<T> &buf, int batch, int numCenters, int dim)
{
	int			newBatch;
	int			newCenters;

	if (!ensure_argmin_slots(batch))
		return false;

	if (buf.dim == dim && numCenters <= buf.maxCenters && batch <= buf.maxBatch
		&& buf.centers != NULL)
		return true;

	newBatch = batch > buf.maxBatch ? batch : buf.maxBatch;
	newCenters = numCenters > buf.maxCenters ? numCenters : buf.maxCenters;

	free_gemm_buffers(buf);

	if (cudaMalloc((void **) &buf.centers,
				   (size_t) newCenters * dim * sizeof(T)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &buf.centerSq,
				   (size_t) newCenters * sizeof(float)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &buf.samples,
				   (size_t) newBatch * dim * sizeof(T)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &buf.sampleSq,
				   (size_t) newBatch * sizeof(float)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &buf.ab,
				   (size_t) newBatch * newCenters * sizeof(float)) != cudaSuccess)
		goto fail;

	buf.dim = dim;
	buf.maxBatch = newBatch;
	buf.maxCenters = newCenters;
	return true;

fail:
	cudaGetLastError();
	free_gemm_buffers(buf);
	return false;
}

/*
 * Format-specific element access and GEMM flavor.
 *
 * float  keeps cublasSgemm_v2 (a dedicated FP32 kernel, not the GemmEx
 *         dispatch layer).
 * __half uses cublasGemmEx with CUDA_R_16F operands and a
 *         CUBLAS_COMPUTE_32F accumulator: the tensor cores multiply the
 *         half inputs with an FP32 accumulator, and the output matrix
 *         stays FP32.
 */
__device__ __forceinline__ static float
to_float(float x)
{
	return x;
}

__device__ __forceinline__ static float
to_float(__half x)
{
	return __half2float(x);
}

template <typename T>
struct FormatTraits
{
	/*
	 * Compute C_col(m x n) = op(B^T)^T x A^T (see the GEMM layout comment
	 * in terms_impl), where A / B are format-typed device matrices and C
	 * is always FP32.
	 */
	static cublasStatus_t gemm(cublasHandle_t handle,
							   cublasOperation_t transa, cublasOperation_t transb,
							   int m, int n, int k,
							   const float *alpha,
							   const T *a, int lda,
							   const T *b, int ldb,
							   const float *beta,
							   float *c, int ldc);
};
template <>

struct FormatTraits<float>
{
	static cublasStatus_t gemm(cublasHandle_t handle,
							   cublasOperation_t transa, cublasOperation_t transb,
							   int m, int n, int k,
							   const float *alpha,
							   const float *a, int lda,
							   const float *b, int ldb,
							   const float *beta,
							   float *c, int ldc)
	{
		return cublasSgemm_v2(handle, transa, transb, m, n, k,
							  alpha, a, lda, b, ldb, beta, c, ldc);
	}
};

template <>
struct FormatTraits<__half>
{
	static cublasStatus_t gemm(cublasHandle_t handle,
							   cublasOperation_t transa, cublasOperation_t transb,
							   int m, int n, int k,
							   const float *alpha,
							   const __half *a, int lda,
							   const __half *b, int ldb,
							   const float *beta,
							   float *c, int ldc)
	{
		return cublasGemmEx(handle, transa, transb, m, n, k,
							alpha,
							a, CUDA_R_16F, lda,
							b, CUDA_R_16F, ldb,
							beta,
							c, CUDA_R_32F, ldc,
							CUBLAS_COMPUTE_32F,
							CUBLAS_GEMM_DEFAULT);
	}
};

template <typename T>
__global__ static void
squared_norms_kernel(const T * __restrict__ x, int n, int dim, float *out)
{
	int			global = blockIdx.x * blockDim.x + threadIdx.x;
	int			warp = global / WARP_SIZE;
	int			lane = threadIdx.x & (WARP_SIZE - 1);

	if (warp >= n)
		return;

	const T	*v = x + (size_t) warp * dim;
	float		sum = 0.0f;

	for (int k = lane; k < dim; k += WARP_SIZE)
	{
		float		xk = to_float(v[k]);

		sum += xk * xk;
	}

	for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
		sum += __shfl_down_sync(0xffffffff, sum, off);

	if (lane == 0)
		out[warp] = sum;
}

/*
 * Fused argmin over the GEMM output (faiss runL2SelectMin style):
 * one warp per sample row. Adds a^2[i] + b^2[j] to the -2ab value in a
 * single pass and selects the minimum, so the full distance matrix never
 * crosses the bus — only (index, distance) per sample does.
 *
 * The GEMM output is always FP32 (regardless of the operand format), so
 * this kernel is shared by the FP32 and FP16 paths.
 */
__global__ static void
l2_argmin_kernel(const float * __restrict__ ab,	/* -2ab, row-major M x N */
				 const float * __restrict__ a2,
				 const float * __restrict__ b2,
				 int * __restrict__ outIdx,
				 float * __restrict__ outDist,
				 int M, int N)
{
	int			global = blockIdx.x * blockDim.x + threadIdx.x;
	int			warp = global / WARP_SIZE;
	int			lane = threadIdx.x & (WARP_SIZE - 1);

	if (warp >= M)
		return;

	const float *row = ab + (size_t) warp * N;
	float		best = FLT_MAX;
	int			bestIdx = 0;

	for (int j = lane; j < N; j += WARP_SIZE)
	{
		float		d = a2[warp] + b2[j] + row[j];

		if (d < best)
		{
			best = d;
			bestIdx = j;
		}
	}

	for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
	{
		float		ov = __shfl_down_sync(0xffffffff, best, off);
		int			oi = __shfl_down_sync(0xffffffff, bestIdx, off);

		if (ov < best)
		{
			best = ov;
			bestIdx = oi;
		}
	}

	if (lane == 0)
	{
		/* Guard against small negative values from rounding */
		if (best < 0.0f)
			best = 0.0f;

		outIdx[warp] = bestIdx;
		outDist[warp] = best;
	}
}

/*
 * Argmin for the negative inner product metric.
 *
 * The GEMM already wrote -(a.b) (alpha = -1), so the row values are the
 * assign distances themselves: no norm terms, and no clamping since the
 * distance may legitimately be negative. One warp per sample row.
 */
__global__ static void
ip_argmin_kernel(const float * __restrict__ ab,	/* -ab, row-major M x N */
				 int * __restrict__ outIdx,
				 float * __restrict__ outDist,
				 int M, int N)
{
	int			global = blockIdx.x * blockDim.x + threadIdx.x;
	int			warp = global / WARP_SIZE;
	int			lane = threadIdx.x & (WARP_SIZE - 1);

	if (warp >= M)
		return;

	const float *row = ab + (size_t) warp * N;
	float		best = FLT_MAX;
	int			bestIdx = 0;

	for (int j = lane; j < N; j += WARP_SIZE)
	{
		float		d = row[j];

		if (d < best)
		{
			best = d;
			bestIdx = j;
		}
	}

	for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
	{
		float		ov = __shfl_down_sync(0xffffffff, best, off);
		int			oi = __shfl_down_sync(0xffffffff, bestIdx, off);

		if (ov < best)
		{
			best = ov;
			bestIdx = oi;
		}
	}

	if (lane == 0)
	{
		outIdx[warp] = bestIdx;
		outDist[warp] = best;
	}
}

/*
 * Fused k-means iteration kernel: one warp per sample row. Computes the
 * exact distance to every center — the Elkan lower bound row — entirely
 * in device memory, writes it into the device-resident lower bound
 * matrix, and reduces the row argmin, so the full distance matrix never
 * crosses the bus: only the closest index and the upper bound (8 bytes
 * per sample) plus a change counter are downloaded per iteration.
 *
 * L2: d = sqrt(max(0, a^2 + b^2 - 2ab)); the GEMM wrote +ab (alpha = 1).
 * ANGULAR: d = acos(clamp(ab)) / pi on unit vectors (a2 / b2 unused).
 * The formulas match the host loop they replaced exactly, so the CPU
 * fallback consumes identical bounds.
 */
__global__ static void
kmeans_iter_kernel(const float * __restrict__ ab,		/* +ab, row-major cur x N */
				   const float * __restrict__ a2,		/* device, cur (L2 only) */
				   const float * __restrict__ b2,		/* device, N (L2 only) */
				   float * __restrict__ lower,		/* numSamples x N, row = rowOffset + warp */
				   int * __restrict__ closest,		/* numSamples */
				   float * __restrict__ upper,		/* numSamples */
				   int * __restrict__ changes,		/* 1 */
				   int rowOffset, int M, int N, int metric)
{
	int			global = blockIdx.x * blockDim.x + threadIdx.x;
	int			warp = global / WARP_SIZE;
	int			lane = threadIdx.x & (WARP_SIZE - 1);

	if (warp >= M)
		return;

	int			j = rowOffset + warp;
	const float *row = ab + (size_t) warp * N;
	float	   *lbRow = lower + (size_t) j * N;
	float		best = FLT_MAX;
	int			bestIdx = 0;

	for (int k = lane; k < N; k += WARP_SIZE)
	{
		float		d;

		if (metric == DISTANCE_GPU_ANGULAR)
		{
			float		dot = row[k];

			/* Prevent NaN with acos with loss of precision */
			if (dot > 1.0f)
				dot = 1.0f;
			else if (dot < -1.0f)
				dot = -1.0f;

			d = acosf(dot) * 0.318309886f;
		}
		else
		{
			float		sq = a2[warp] + b2[k] - 2.0f * row[k];

			/* Guard against small negative values from rounding */
			if (sq < 0.0f)
				sq = 0.0f;

			/* Elkan uses the L2 distance (not squared) */
			d = sqrtf(sq);
		}

		lbRow[k] = d;

		if (d < best)
		{
			best = d;
			bestIdx = k;
		}
	}

	for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
	{
		float		ov = __shfl_down_sync(0xffffffff, best, off);
		int			oi = __shfl_down_sync(0xffffffff, bestIdx, off);

		if (ov < best)
		{
			best = ov;
			bestIdx = oi;
		}
	}

	if (lane == 0)
	{
		if (bestIdx != closest[j])
			atomicAdd(changes, 1);

		closest[j] = bestIdx;
		upper[j] = best;
	}
}

/*
 * Elkan bound maintenance for the moved centers (host steps 5 and 6) as
 * one elementwise pass over the device-resident bound matrix:
 * lower[j][k] = max(0, lower[j][k] - newcdist[k]), and on the k == 0
 * thread of each row, upper[j] += newcdist[closest[j]].
 */
__global__ static void
kmeans_bound_kernel(float * __restrict__ lower,
				   float * __restrict__ upper,
				   const int * __restrict__ closest,
				   const float * __restrict__ newcdist,	/* device, N */
				   int numCenters, unsigned long long total)
{
	unsigned long long	idx = (unsigned long long) blockIdx.x * blockDim.x
							+ threadIdx.x;

	if (idx >= total)
		return;

	int			j = (int) (idx / numCenters);
	int			k = (int) (idx % numCenters);
	float		v = lower[idx] - newcdist[k];

	if (v < 0.0f)
		v = 0.0f;

	lower[idx] = v;

	if (k == 0)
		upper[j] += newcdist[closest[j]];
}

/*
 * Per-batch scatter-add for the new-center accumulation (host Step 4):
 * thread (j, d) over the batch's samples x dimensions adds the sample
 * value into the accumulator row of its (just computed) closest center,
 * with float atomicAdd serializing concurrent hits on the same
 * accumulator element, and the d == 0 thread of each row bumping that
 * center's count. The sums differ from the host loop only in float
 * rounding (atomic order), which k-means tolerates. The sample matrix is
 * still in VRAM from the iteration's GEMM, so this adds no bus traffic.
 */
template <typename T>
__global__ static void
kmeans_accum_kernel(const T * __restrict__ samples,		/* row-major cur x dim */
					const int * __restrict__ closest,	/* numSamples (global rows) */
					float * __restrict__ agg,			/* numCenters x dim */
					int * __restrict__ counts,			/* numCenters */
					int rowOffset, int M, int dim)
{
	unsigned long long	tid = (unsigned long long) blockIdx.x * blockDim.x
								+ threadIdx.x;
	unsigned long long	total = (unsigned long long) M * dim;

	if (tid >= total)
		return;

	int			j = (int) (tid / dim);
	int			d = (int) (tid - (unsigned long long) j * dim);
	int			c = closest[rowOffset + j];

	atomicAdd(&agg[(size_t) c * dim + d], to_float(samples[(size_t) j * dim + d]));

	if (d == 0)
		atomicAdd(&counts[c], 1);
}

/*
 * Full distance-matrix terms for the k-means metrics, generic over the
 * element format (float for vector, __half for halfvec).
 *
 * L2: alpha = 1 GEMM plus the two squared-norm kernels; the caller
 * assembles a2 + b2 - 2ab. ANGULAR: alpha = 1 GEMM only, since samples
 * and centers are unit vectors (their norms are 1) and the caller derives
 * acos(ab) / pi from the raw dot products. Other metrics have no terms
 * path and return false.
 *
 * For the half format the native half bits go end to end (halved upload
 * traffic and device buffers) and the GEMM runs on the FP16 tensor
 * cores; the output terms a2 / b2 / ab stay float: half products are
 * exact in the FP32 accumulator, so this is numerically equivalent to
 * expanding half to float first — which is also what the CPU halfvec
 * distance procs do.
 */
template <typename T>
static bool
terms_impl(WorkBuffers<T> &buf,
		   const T *samples, int numSamples,
		   const T *centers, int numCenters,
		   int dim, DistanceGpuMetric metric,
		   float *a2, float *b2, float *ab)
{
	int			batch;
	bool		ok = false;
	bool		needNorms = (metric == DISTANCE_GPU_L2);
	float		alpha = 1.0f;
	float		beta = 0.0f;

	if (metric != DISTANCE_GPU_L2 && metric != DISTANCE_GPU_ANGULAR)
		return false;

	/*
	 * The batch size was computed once by distance_gpu_configure, which
	 * also validated dim / numCenters and initialized the device before
	 * setting the configured flag. Cap it at this call's sample count;
	 * a capped batch below the minimum is not worth the fixed GPU
	 * per-call overhead, so return failure and let the caller use the
	 * CPU. A buffer that no longer fits at runtime fails inside
	 * ensure_gemm_buffers and falls back the same way.
	 */
	if (!cached_device.configured || cached_device.batchSize <= 0)
		return false;

	batch = cached_device.batchSize;
	if (batch > numSamples)
		batch = numSamples;

	if (batch < min_gpu_batch())
		return false;

	if (!ensure_gemm_buffers(buf, batch, numCenters, dim))
		return false;

	/* This path uses the default stream */
	cublasSetStream(cublas_handle, NULL);

	if (cudaMemcpy(buf.centers, centers,
				   (size_t) numCenters * dim * sizeof(T),
				   cudaMemcpyHostToDevice) != cudaSuccess)
		goto cleanup;

	/* b^2 (computed once for all centers, L2 only) */
	if (needNorms)
	{
		squared_norms_kernel<T><<<(numCenters + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
			WARPS_PER_BLOCK * WARP_SIZE>>>(buf.centers, numCenters, dim, buf.centerSq);
		if (cudaGetLastError() != cudaSuccess)
			goto cleanup;
		if (cudaMemcpy(b2, buf.centerSq, (size_t) numCenters * sizeof(float),
					   cudaMemcpyDeviceToHost) != cudaSuccess)
			goto cleanup;
	}

	for (int start = 0; start < numSamples; start += batch)
	{
		int			cur = numSamples - start < batch ? numSamples - start : batch;
		cublasStatus_t st;

		if (cudaMemcpy(buf.samples, samples + (size_t) start * dim,
					   (size_t) cur * dim * sizeof(T),
					   cudaMemcpyHostToDevice) != cudaSuccess)
			goto cleanup;

		/* a^2 for this batch (L2 only) */
		if (needNorms)
		{
			squared_norms_kernel<T><<<(cur + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
				WARPS_PER_BLOCK * WARP_SIZE>>>(buf.samples, cur, dim, buf.sampleSq);
			if (cudaGetLastError() != cudaSuccess)
				goto cleanup;
			if (cudaMemcpy(a2 + start, buf.sampleSq, (size_t) cur * sizeof(float),
						   cudaMemcpyDeviceToHost) != cudaSuccess)
				goto cleanup;
		}

		/*
		 * a*b for this batch via the format's GEMM flavor.
		 *
		 * Row-major A (cur x dim) and B (numCenters x dim) are column-major
		 * A^T (dim x cur) and B^T (dim x numCenters) to cuBLAS. We want
		 * row-major C (cur x numCenters) = A x B^T, which is column-major
		 * C^T (numCenters x cur):
		 *
		 *   C_col(numCenters x cur) = op(B^T)^T x A^T
		 *   = gemm(OP_T, OP_N, numCenters, cur, dim, ...)
		 *
		 * with lda = ldb = dim and ldc = numCenters. For the half format
		 * the row-major (cur x numCenters) ab matrix lands in buf.ab as
		 * FP32, so the caller-side Elkan logic needs no changes.
		 */
		st = FormatTraits<T>::gemm(cublas_handle,
								   CUBLAS_OP_T, CUBLAS_OP_N,
								   numCenters, cur, dim,
								   &alpha,
								   buf.centers, dim,
								   buf.samples, dim,
								   &beta,
								   buf.ab, numCenters);
		if (st != CUBLAS_STATUS_SUCCESS)
			goto cleanup;

		if (cudaMemcpy(ab + (size_t) start * numCenters, buf.ab,
					   (size_t) cur * numCenters * sizeof(float),
					   cudaMemcpyDeviceToHost) != cudaSuccess)
			goto cleanup;
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
		goto cleanup;

	ok = true;

cleanup:
	if (!ok)
		cudaGetLastError();		/* clear error state */
	return ok;
}

/*
 * One full k-means iteration on the device, generic over the element
 * format (float for vector, __half for halfvec).
 *
 * Uploads the centers and each sample batch, runs the terms GEMM
 * (alpha = 1, so ab holds +a.b) and the fused kmeans_iter_kernel, which
 * writes the exact distances into the device-resident lower bound
 * matrix and reduces the row argmin. A kmeans_accum_kernel pass per
 * batch then scatter-adds the samples into the per-center accumulator
 * rows (host Step 4's sums and counts) while the sample matrix is still
 * in VRAM. The norms, the ab matrix and the accumulators stay in VRAM
 * — only the per-sample (closest, upper, changes) results are
 * downloaded afterwards by distance_gpu_kmeans_sync, and the per-center
 * sums and counts by distance_gpu_kmeans_getcenters.
 *
 * Correctness invariant for the CPU fallback: on return the
 * device-resident lower bound matrix always holds valid lower bounds
 * for the current centers. Rows already processed by this call hold
 * exact distances; rows not yet processed still hold the (decremented)
 * values from the previous iteration, which are valid for the current
 * centers because they have not moved yet (step 7 runs after this
 * call). A mid-call failure therefore leaves the state consistent.
 */
template <typename T>
static bool
kmeans_iter_impl(WorkBuffers<T> &buf,
				 const T *samples, int numSamples,
				 const T *centers, int numCenters,
				 int dim, DistanceGpuMetric metric)
{
	int			batch;
	bool		ok = false;
	bool		needNorms = (metric == DISTANCE_GPU_L2);
	float		alpha = 1.0f;
	float		beta = 0.0f;

	if (metric != DISTANCE_GPU_L2 && metric != DISTANCE_GPU_ANGULAR)
		return false;

	/*
	 * Same preflight as terms_impl: the batch size comes from
	 * distance_gpu_configure, capped at this call's sample count, with
	 * the same minimum floor. Buffer growth that no longer fits at
	 * runtime fails inside the ensure calls and falls back the same way.
	 */
	if (!cached_device.configured || cached_device.batchSize <= 0)
		return false;

	batch = cached_device.batchSize;
	if (batch > numSamples)
		batch = numSamples;

	if (batch < min_gpu_batch())
		return false;

	if (!ensure_gemm_buffers(buf, batch, numCenters, dim))
		return false;

	if (!ensure_kmeans_state(numSamples, numCenters, dim))
		return false;

	/* This path uses the default stream (the k-means state is shared) */
	cublasSetStream(cublas_handle, NULL);

	/* Reset this iteration's change counter and center accumulators */
	if (cudaMemset(km_changes, 0, sizeof(int)) != cudaSuccess)
		goto cleanup;
	if (cudaMemset(km_agg, 0, (size_t) numCenters * dim * sizeof(float)) != cudaSuccess)
		goto cleanup;
	if (cudaMemset(km_counts, 0, (size_t) numCenters * sizeof(int)) != cudaSuccess)
		goto cleanup;

	if (cudaMemcpy(buf.centers, centers,
				   (size_t) numCenters * dim * sizeof(T),
				   cudaMemcpyHostToDevice) != cudaSuccess)
		goto cleanup;

	/* b^2 computed once for all centers and kept on the device (L2 only) */
	if (needNorms)
	{
		squared_norms_kernel<T><<<(numCenters + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
			WARPS_PER_BLOCK * WARP_SIZE>>>(buf.centers, numCenters, dim, buf.centerSq);
		if (cudaGetLastError() != cudaSuccess)
			goto cleanup;
	}

	for (int start = 0; start < numSamples; start += batch)
	{
		int			cur = numSamples - start < batch ? numSamples - start : batch;
		cublasStatus_t st;

		if (cudaMemcpy(buf.samples, samples + (size_t) start * dim,
					   (size_t) cur * dim * sizeof(T),
					   cudaMemcpyHostToDevice) != cudaSuccess)
			goto cleanup;

		/* a^2 for this batch, kept on the device (L2 only) */
		if (needNorms)
		{
			squared_norms_kernel<T><<<(cur + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
				WARPS_PER_BLOCK * WARP_SIZE>>>(buf.samples, cur, dim, buf.sampleSq);
			if (cudaGetLastError() != cudaSuccess)
				goto cleanup;
		}

		/*
		 * a*b for this batch via the format's GEMM flavor, with the same
		 * layout as in terms_impl: the row-major (cur x numCenters) ab
		 * matrix lands in buf.ab as FP32, but unlike terms_impl it is
		 * consumed in place by the fused kernel and never downloaded.
		 */
		st = FormatTraits<T>::gemm(cublas_handle,
								   CUBLAS_OP_T, CUBLAS_OP_N,
								   numCenters, cur, dim,
								   &alpha,
								   buf.centers, dim,
								   buf.samples, dim,
								   &beta,
								   buf.ab, numCenters);
		if (st != CUBLAS_STATUS_SUCCESS)
			goto cleanup;

		kmeans_iter_kernel<<<(cur + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
			WARPS_PER_BLOCK * WARP_SIZE>>>
			(buf.ab,
			 needNorms ? buf.sampleSq : NULL,
			 needNorms ? buf.centerSq : NULL,
			 km_lower, km_closest, km_upper, km_changes,
			 start, cur, numCenters, (int) metric);
		if (cudaGetLastError() != cudaSuccess)
			goto cleanup;

		/*
		 * Scatter-add this batch's samples into the per-center
		 * accumulator rows (host Step 4's sums and counts), while the
		 * sample matrix is still in VRAM from the GEMM.
		 */
		{
			unsigned long long	total = (unsigned long long) cur * dim;
			int			blocks = (int) ((total + 255) / 256);

			kmeans_accum_kernel<T><<<blocks, 256>>>
				(buf.samples, km_closest, km_agg, km_counts,
				 start, cur, dim);
			if (cudaGetLastError() != cudaSuccess)
				goto cleanup;
		}
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
		goto cleanup;

	ok = true;

cleanup:
	if (!ok)
	{
		cudaDeviceSynchronize();
		cudaGetLastError();		/* clear error state */
	}
	return ok;
}

extern "C" bool
distance_gpu_float_terms(const float *samples, int numSamples,
						 const float *centers, int numCenters,
						 int dim, DistanceGpuMetric metric,
						 float *a2, float *b2, float *ab)
{
	return terms_impl(g_bufF, samples, numSamples, centers, numCenters,
					  dim, metric, a2, b2, ab);
}

extern "C" bool
distance_gpu_half_terms(const unsigned short *samples, int numSamples,
						const unsigned short *centers, int numCenters,
						int dim, DistanceGpuMetric metric,
						float *a2, float *b2, float *ab)
{
	return terms_impl(g_bufH, (const __half *) samples, numSamples,
					  (const __half *) centers, numCenters,
					  dim, metric, a2, b2, ab);
}

/*
 * Shared argmin implementation for both metrics, generic over the
 * element format (float for vector, __half for halfvec).
 *
 * L2 uses alpha = -2 and adds a^2 / b^2 in l2_argmin_kernel; NEG_IP uses
 * alpha = -1 so the GEMM output is already the assign distance and the
 * squared-norm kernels are skipped entirely.
 *
 * For the half format the native half bits go end to end and the GEMM
 * runs via cublasGemmEx with CUDA_R_16F operands and CUBLAS_COMPUTE_32F:
 * the tensor cores multiply the half inputs with an FP32 accumulator.
 * Since a half product is exactly representable in float and the CPU
 * halfvec procs also expand half to float, this is numerically equivalent
 * to the FP32 path (including the CPU fallback). The GEMM output stays
 * FP32: halfvec L2 dot products can exceed the half range 65504 for
 * real-world magnitudes, so a CUDA_R_16F output matrix would overflow to
 * inf; FP32 costs a little bandwidth on a buffer that never binds the
 * batch budget, and lets the argmin kernels below be shared with the
 * FP32 path unchanged.
 */
template <typename T>
static bool
argmin_impl(WorkBuffers<T> &buf,
			const T *samples, int numSamples,
			const T *centers, int numCenters,
			int dim, DistanceGpuMetric metric,
			int *closest, float *distances)
{
	int			batch;
	bool		ok = false;
	bool		needNorms = (metric == DISTANCE_GPU_L2);
	float		alpha = needNorms ? -2.0f : -1.0f;
	float		beta = 0.0f;

	if (metric != DISTANCE_GPU_L2 && metric != DISTANCE_GPU_NEG_IP)
		return false;

	if (closest == NULL)
		return false;

	/*
	 * Same as terms_impl: the batch size comes from distance_gpu_configure
	 * (which validated dim / numCenters and initialized the device),
	 * capped at this call's sample count, with the same minimum floor.
	 * A buffer that no longer fits at runtime fails inside
	 * ensure_gemm_buffers and the caller falls back per batch.
	 */
	if (!cached_device.configured || cached_device.batchSize <= 0)
		return false;

	batch = cached_device.batchSize;
	if (batch > numSamples)
		batch = numSamples;

	if (batch < min_gpu_batch())
		return false;

	if (!ensure_gemm_buffers(buf, batch, numCenters, dim))
		return false;

	/*
	 * Upload centers and compute b^2 once on stream 0. The first batch also
	 * runs on stream 0 so it is ordered after this upload; later batches
	 * wait the previous batch's done event, which transitively orders them
	 * after the center upload too.
	 */
	if (cudaMemcpyAsync(buf.centers, centers,
						(size_t) numCenters * dim * sizeof(T),
						cudaMemcpyHostToDevice, work_streams[0]) != cudaSuccess)
		goto cleanup;

	if (needNorms)
	{
		squared_norms_kernel<T><<<(numCenters + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
			WARPS_PER_BLOCK * WARP_SIZE, 0, work_streams[0]>>>
			(buf.centers, numCenters, dim, buf.centerSq);
		if (cudaGetLastError() != cudaSuccess)
			goto cleanup;
	}

	for (int start = 0, b = 0; start < numSamples; start += batch, b++)
	{
		int			cur = numSamples - start < batch ? numSamples - start : batch;
		cudaStream_t stream = work_streams[b % 2];
		cublasStatus_t st;

		/*
		 * Wait for the previous batch's compute to finish before reusing
		 * the shared sample / ab / a^2 buffers. The done event is recorded
		 * before the previous batch's download, so that download still
		 * overlaps this batch's compute.
		 */
		if (b > 0
			&& cudaStreamWaitEvent(stream, batch_done[(b - 1) % 2]) != cudaSuccess)
			goto cleanup;

		if (cudaMemcpyAsync(buf.samples, samples + (size_t) start * dim,
							(size_t) cur * dim * sizeof(T),
							cudaMemcpyHostToDevice, stream) != cudaSuccess)
			goto cleanup;

		/* a^2 for this batch (L2 only), half in / FP32 out */
		if (needNorms)
		{
			squared_norms_kernel<T><<<(cur + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
				WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>
				(buf.samples, cur, dim, buf.sampleSq);
			if (cudaGetLastError() != cudaSuccess)
				goto cleanup;
		}

		/*
		 * GEMM for this batch, with the same layout as in terms_impl.
		 * alpha = -2 for L2 (the argmin kernel then adds a^2 + b^2);
		 * alpha = -1 for negative inner product (the GEMM output is
		 * already the assign distance).
		 */
		cublasSetStream(cublas_handle, stream);
		st = FormatTraits<T>::gemm(cublas_handle,
								   CUBLAS_OP_T, CUBLAS_OP_N,
								   numCenters, cur, dim,
								   &alpha,
								   buf.centers, dim,
								   buf.samples, dim,
								   &beta,
								   buf.ab, numCenters);
		if (st != CUBLAS_STATUS_SUCCESS)
			goto cleanup;

		/*
		 * Fused argmin into this batch's slot of the double-buffered
		 * output: L2 adds the norm terms, NEG_IP selects directly. The
		 * GEMM output is FP32, so the kernels are shared with the FP32
		 * path.
		 */
		if (needNorms)
			l2_argmin_kernel<<<(cur + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
				WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>
				(buf.ab, buf.sampleSq, buf.centerSq,
				 dbuf_argminIdx[b % 2], dbuf_argminDist[b % 2],
				 cur, numCenters);
		else
			ip_argmin_kernel<<<(cur + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK,
				WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>
				(buf.ab, dbuf_argminIdx[b % 2], dbuf_argminDist[b % 2],
				 cur, numCenters);
		if (cudaGetLastError() != cudaSuccess)
			goto cleanup;

		/* Mark the shared buffers free for the next batch */
		if (cudaEventRecord(batch_done[b % 2], stream) != cudaSuccess)
			goto cleanup;

		/* Overlapped download into pinned memory */
		if (cudaMemcpyAsync(hbuf_argminIdx[b % 2], dbuf_argminIdx[b % 2],
							(size_t) cur * sizeof(int),
							cudaMemcpyDeviceToHost, stream) != cudaSuccess)
			goto cleanup;
		if (distances != NULL
			&& cudaMemcpyAsync(hbuf_argminDist[b % 2], dbuf_argminDist[b % 2],
							   (size_t) cur * sizeof(float),
							   cudaMemcpyDeviceToHost, stream) != cudaSuccess)
			goto cleanup;
	}

	/* Wait for all compute and downloads */
	if (cudaStreamSynchronize(work_streams[0]) != cudaSuccess)
		goto cleanup;
	if (cudaStreamSynchronize(work_streams[1]) != cudaSuccess)
		goto cleanup;

	/* Collect the per-batch results from the pinned slots */
	for (int start = 0, b = 0; start < numSamples; start += batch, b++)
	{
		int			cur = numSamples - start < batch ? numSamples - start : batch;

		memcpy(closest + start, hbuf_argminIdx[b % 2], (size_t) cur * sizeof(int));
		if (distances != NULL)
			memcpy(distances + start, hbuf_argminDist[b % 2],
				   (size_t) cur * sizeof(float));
	}

	ok = true;

cleanup:
	if (!ok)
	{
		/* Drain the pipeline before returning the buffers to the pool */
		cudaStreamSynchronize(work_streams[0]);
		cudaStreamSynchronize(work_streams[1]);
		cudaGetLastError();
	}
	return ok;
}

extern "C" bool
distance_gpu_float_argmin(const float *samples, int numSamples,
						  const float *centers, int numCenters,
						  int dim, DistanceGpuMetric metric,
						  int *closest, float *distances)
{
	if (metric != DISTANCE_GPU_L2 && metric != DISTANCE_GPU_NEG_IP)
		return false;

	return argmin_impl(g_bufF, samples, numSamples, centers, numCenters,
					   dim, metric, closest, distances);
}

extern "C" bool
distance_gpu_half_argmin(const unsigned short *samples, int numSamples,
						 const unsigned short *centers, int numCenters,
						 int dim, DistanceGpuMetric metric,
						 int *closest, float *distances)
{
	return argmin_impl(g_bufH, (const __half *) samples, numSamples,
					   (const __half *) centers, numCenters,
					   dim, metric, closest, distances);
}

/*
 * Bind the initial k-means state (computed by the host bootstrap) into
 * the device-resident buffers. After this call the host copies are no
 * longer maintained while the GPU path runs; on failure the state is
 * pulled back with distance_gpu_kmeans_sync_bounds. The dimension must
 * match the iterations that follow (it sizes the accumulator rows).
 */
extern "C" bool
distance_gpu_kmeans_bind(const float *lowerBound, const int *closestCenters,
						 const float *upperBound, int numSamples, int numCenters,
						 int dim)
{
	if (!ensure_kmeans_state(numSamples, numCenters, dim))
		return false;

	if (cudaMemcpy(km_lower, lowerBound,
				   (size_t) numSamples * numCenters * sizeof(float),
				   cudaMemcpyHostToDevice) != cudaSuccess)
		goto fail;
	if (cudaMemcpy(km_closest, closestCenters,
				   (size_t) numSamples * sizeof(int),
				   cudaMemcpyHostToDevice) != cudaSuccess)
		goto fail;
	if (cudaMemcpy(km_upper, upperBound,
				   (size_t) numSamples * sizeof(float),
				   cudaMemcpyHostToDevice) != cudaSuccess)
		goto fail;

	return true;

fail:
	cudaGetLastError();
	return false;
}

extern "C" bool
distance_gpu_kmeans_float_iteration(const float *samples, int numSamples,
								const float *centers, int numCenters,
								int dim, DistanceGpuMetric metric)
{
	return kmeans_iter_impl(g_bufF, samples, numSamples, centers, numCenters,
							dim, metric);
}

extern "C" bool
distance_gpu_kmeans_half_iteration(const unsigned short *samples, int numSamples,
								const unsigned short *centers, int numCenters,
								int dim, DistanceGpuMetric metric)
{
	return kmeans_iter_impl(g_bufH, (const __half *) samples, numSamples,
							(const __half *) centers, numCenters,
							dim, metric);
}

/*
 * Apply the Elkan bound update for the moved centers (host steps 5 and
 * 6) on the device, as one elementwise pass over the bound matrix.
 */
extern "C" bool
distance_gpu_kmeans_newcenters(const float *newcdist,
								int numCenters, int numSamples)
{
	unsigned long long	total = (unsigned long long) numSamples * numCenters;
	int			blocks = (int) ((total + 255) / 256);

	if (km_lower == NULL || km_upper == NULL || km_newcdist == NULL)
		return false;

	if (cudaMemcpy(km_newcdist, newcdist,
				   (size_t) numCenters * sizeof(float),
				   cudaMemcpyHostToDevice) != cudaSuccess)
		goto fail;

	kmeans_bound_kernel<<<blocks, 256>>>
		(km_lower, km_upper, km_closest, km_newcdist,
		 numCenters, total);
	if (cudaGetLastError() != cudaSuccess)
		goto fail;

	if (cudaDeviceSynchronize() != cudaSuccess)
		goto fail;

	return true;

fail:
	cudaGetLastError();
	return false;
}

/*
 * Download this iteration's results: the closest index and upper bound
 * per sample plus the change counter (8 bytes per sample). The lower
 * bound matrix stays in VRAM.
 */
extern "C" bool
distance_gpu_kmeans_sync(int *closestCenters, float *upperBound,
						 int *changes, int numSamples)
{
	if (km_closest == NULL || km_upper == NULL || km_changes == NULL)
		return false;

	if (cudaMemcpy(closestCenters, km_closest,
				   (size_t) numSamples * sizeof(int),
				   cudaMemcpyDeviceToHost) != cudaSuccess)
		goto fail;
	if (cudaMemcpy(upperBound, km_upper,
				   (size_t) numSamples * sizeof(float),
				   cudaMemcpyDeviceToHost) != cudaSuccess)
		goto fail;
	if (cudaMemcpy(changes, km_changes, sizeof(int),
				   cudaMemcpyDeviceToHost) != cudaSuccess)
		goto fail;

	return true;

fail:
	cudaGetLastError();
	return false;
}

/*
 * Pull the device-resident lower bound matrix back to the host, used
 * only when the GPU path fails and the CPU path must continue with
 * valid bounds.
 */
extern "C" bool
distance_gpu_kmeans_sync_bounds(float *lowerBound, int numSamples,
								int numCenters)
{
	if (km_lower == NULL)
		return false;

	if (cudaMemcpy(lowerBound, km_lower,
				   (size_t) numSamples * numCenters * sizeof(float),
				   cudaMemcpyDeviceToHost) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	return true;
}

extern "C" void
distance_gpu_kmeans_release(void)
{
	free_kmeans_state();
}

/*
 * Download the per-center sums and counts accumulated by the iteration
 * calls (host Step 4's input): numCenters x dim floats plus numCenters
 * ints — small enough that a synchronous copy is fine.
 */
extern "C" bool
distance_gpu_kmeans_getcenters(float *agg, int *centerCounts,
							   int numCenters, int dim)
{
	if (km_agg == NULL || km_counts == NULL)
		return false;

	if (cudaMemcpy(agg, km_agg,
				   (size_t) numCenters * dim * sizeof(float),
				   cudaMemcpyDeviceToHost) != cudaSuccess)
		goto fail;
	if (cudaMemcpy(centerCounts, km_counts,
				   (size_t) numCenters * sizeof(int),
				   cudaMemcpyDeviceToHost) != cudaSuccess)
		goto fail;

	return true;

fail:
	cudaGetLastError();
	return false;
}

/* ------------------------------------------------------------------ */
/* k-means++ seeding support                                           */
/* ------------------------------------------------------------------ */

/*
 * The k-means++ seeding picks one center per round and needs the squared
 * distance of every sample to that single new center for the weighted
 * selection. Uploading the sample matrix per round would cost numCenters
 * full uploads, so the matrix (and its squared norms) is bound once and
 * each round crosses the bus with one center row only.
 */
static float *kpp_samples = NULL;	/* numSamples x dim */
static float *kpp_a2 = NULL;		/* numSamples */
static float *kpp_sq = NULL;		/* numSamples */
static float *kpp_center = NULL;	/* dim */
static int    kpp_numSamples = 0;
static int    kpp_dim = 0;

static void
free_kpp_state(void)
{
	cudaFree(kpp_samples);
	kpp_samples = NULL;
	cudaFree(kpp_a2);
	kpp_a2 = NULL;
	cudaFree(kpp_sq);
	kpp_sq = NULL;
	cudaFree(kpp_center);
	kpp_center = NULL;
	kpp_numSamples = 0;
	kpp_dim = 0;
}

/*
 * Squared distance of every sample to one center: one warp per sample,
 * warp-shuffle dot product, then ||x||^2 + ||c||^2 - 2 x.c clamped at 0.
 */
__global__ void kpp_kernel(const float *samples, const float *center,
							const float *a2, float b2, float *sq,
							int numSamples, int dim)
{
	int			warp = (int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
	int			lane = threadIdx.x & 31;

	if (warp >= numSamples)
		return;

	const float *x = samples + (size_t) warp * dim;
	float		acc = 0.0f;

	for (int d = lane; d < dim; d += 32)
		acc += x[d] * center[d];

	for (int off = 16; off > 0; off >>= 1)
		acc += __shfl_down_sync(0xffffffffu, acc, off);

	if (lane == 0)
	{
		float		v = a2[warp] + b2 - 2.0f * acc;

		sq[warp] = v > 0.0f ? v : 0.0f;
	}
}

/*
 * Bind the sample matrix and its squared norms for the seeding rounds.
 */
extern "C" bool
distance_gpu_kmeans_kpp_bind(const float *samples, int numSamples, int dim)
{
	float	   *a2;
	size_t		matSize = (size_t) numSamples * dim * sizeof(float);

	free_kpp_state();

	if (cudaMalloc((void **) &kpp_samples, matSize) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &kpp_a2,
				   (size_t) numSamples * sizeof(float)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &kpp_sq,
				   (size_t) numSamples * sizeof(float)) != cudaSuccess)
		goto fail;
	if (cudaMalloc((void **) &kpp_center,
				   (size_t) dim * sizeof(float)) != cudaSuccess)
		goto fail;

	if (cudaMemcpy(kpp_samples, samples, matSize,
				   cudaMemcpyHostToDevice) != cudaSuccess)
		goto fail;

	/* Host-side squared norms: numSamples x dim, one pass */
	a2 = (float *) malloc((size_t) numSamples * sizeof(float));
	for (int j = 0; j < numSamples; j++)
	{
		const float *x = samples + (size_t) j * dim;
		float		norm = 0.0f;

		for (int d = 0; d < dim; d++)
			norm += x[d] * x[d];
		a2[j] = norm;
	}
	if (cudaMemcpy(kpp_a2, a2, (size_t) numSamples * sizeof(float),
				   cudaMemcpyHostToDevice) != cudaSuccess)
	{
		free(a2);
		goto fail;
	}
	free(a2);

	kpp_numSamples = numSamples;
	kpp_dim = dim;
	return true;

fail:
	cudaGetLastError();
	free_kpp_state();
	return false;
}

/*
 * One seeding round: upload the center row (with its squared norm),
 * compute the squared distances of all samples to it, and download them
 * for the weighted selection.
 */
extern "C" bool
distance_gpu_kmeans_kpp_round(const float *center, int dim,
							  int numSamples, float *sqDist)
{
	float		b2 = 0.0f;
	int			warps = WARPS_PER_BLOCK;

	if (kpp_samples == NULL || dim != kpp_dim || numSamples != kpp_numSamples)
		return false;

	if (cudaMemcpy(kpp_center, center, (size_t) dim * sizeof(float),
				   cudaMemcpyHostToDevice) != cudaSuccess)
		goto fail;

	for (int d = 0; d < dim; d++)
		b2 += center[d] * center[d];

	kpp_kernel<<<(numSamples + warps - 1) / warps, warps * 32>>>
		(kpp_samples, kpp_center, kpp_a2, b2, kpp_sq, numSamples, dim);

	if (cudaGetLastError() != cudaSuccess)
		goto fail;
	if (cudaDeviceSynchronize() != cudaSuccess)
		goto fail;

	if (cudaMemcpy(sqDist, kpp_sq, (size_t) numSamples * sizeof(float),
				   cudaMemcpyDeviceToHost) != cudaSuccess)
		goto fail;

	return true;

fail:
	cudaGetLastError();
	return false;
}

extern "C" void
distance_gpu_kmeans_kpp_release(void)
{
	free_kpp_state();
}
