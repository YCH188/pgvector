#include "postgres.h"

#include <float.h>
#include <limits.h>
#include <math.h>

#include "access/genam.h"
#include "access/tupdesc.h"
#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "halfvec.h"
#include "ivfflat.h"
#include "miscadmin.h"
#include "utils/memutils.h"
#include "utils/relcache.h"

#if PG_VERSION_NUM >= 160000
#include "varatt.h"
#endif

/*
 * Initialize with kmeans++
 *
 * https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf
 */
static void
InitCenters(Relation index, VectorArray samples, VectorArray centers, float *lowerBound)
{
	FmgrInfo   *procinfo;
	Oid			collation;
	float	   *weight = palloc_array_checked(float, samples->length);
	int			numCenters = centers->maxlen;
	int			numSamples = samples->length;

	procinfo = index_getprocinfo(index, 1, IVFFLAT_KMEANS_DISTANCE_PROC);
	collation = index->rd_indcollation[0];

	/* Choose an initial center uniformly at random */
	VectorArraySet(centers, 0, VectorArrayGet(samples, RandomInt() % samples->length));
	centers->length++;

	for (int i = 0; i < numSamples; i++)
		weight[i] = FLT_MAX;

	for (int i = 0; i < numCenters; i++)
	{
		int			j;
		double		sum;
		double		choice;

		CHECK_FOR_INTERRUPTS();

		sum = 0.0;

		for (j = 0; j < numSamples; j++)
		{
			Datum		vec = PointerGetDatum(VectorArrayGet(samples, j));
			double		distance;

			/* Only need to compute distance for new center */
			/* TODO Use triangle inequality to reduce distance calculations */
			distance = DatumGetFloat8(FunctionCall2Coll(procinfo, collation, vec, PointerGetDatum(VectorArrayGet(centers, i))));

			/* Set lower bound */
			lowerBound[(Size) j * numCenters + i] = distance;

			/* Use distance squared for weighted probability distribution */
			distance *= distance;

			if (distance < weight[j])
				weight[j] = distance;

			sum += weight[j];
		}

		/* Only compute lower bound on last iteration */
		if (i + 1 == numCenters)
			break;

		/* Choose new center using weighted probability distribution. */
		choice = sum * RandomDouble();
		for (j = 0; j < numSamples - 1; j++)
		{
			choice -= weight[j];
			if (choice <= 0)
				break;
		}

		VectorArraySet(centers, i + 1, VectorArrayGet(samples, j));
		centers->length++;
	}

	pfree(weight);
}

/*
 * k-means++ weighted selection with the distance rounds on the GPU.
 *
 * The sample matrix (and its squared norms) is bound once; each round
 * then uploads only the newly chosen center row and downloads the
 * squared distances of all samples to it — the D^2 weights for the
 * selection. Consumes the same amount of randomness as the host
 * InitCenters, and picks identical centers up to floating point.
 *
 * Unlike InitCenters this does NOT fill lowerBound: the first fused GPU
 * iteration recomputes exact bounds for the whole matrix anyway, so the
 * caller binds a zeroed host state instead. Returns false on any CUDA
 * failure so the caller can redo the selection on the host.
 */
static bool
InitCentersGpu(VectorArray samples, VectorArray centers,
			   Pointer sampleMat, int dimensions)
{
	int			numCenters = centers->maxlen;
	int			numSamples = samples->length;
	float	   *weight = palloc_array_checked(float, numSamples);
	float	   *sq = palloc_array_checked(float, numSamples);
	float	   *centerRow = palloc_array_checked(float, dimensions);
	bool		ok = true;

	/* Choose an initial center uniformly at random */
	VectorArraySet(centers, 0, VectorArrayGet(samples, RandomInt() % samples->length));
	centers->length++;

	for (int i = 0; i < numSamples; i++)
		weight[i] = FLT_MAX;

	if (!distance_gpu_kmeans_kpp_bind((const float *) sampleMat, numSamples,
									  dimensions))
	{
		pfree(weight);
		pfree(sq);
		pfree(centerRow);
		return false;
	}

	for (int i = 0; i < numCenters; i++)
	{
		int			j;
		double		sum = 0.0;
		double		choice;

		CHECK_FOR_INTERRUPTS();

		memcpy(centerRow, ((Vector *) VectorArrayGet(centers, i))->x,
			   (Size) dimensions * sizeof(float));

		if (!distance_gpu_kmeans_kpp_round(centerRow, dimensions,
										   numSamples, sq))
		{
			ok = false;
			break;
		}

		for (j = 0; j < numSamples; j++)
		{
			/* Squared L2 distance — exactly the D^2 weight */
			if (sq[j] < weight[j])
				weight[j] = sq[j];

			sum += weight[j];
		}

		/* Last center needs no selection */
		if (i + 1 == numCenters)
			break;

		/* Choose new center using weighted probability distribution */
		choice = sum * RandomDouble();
		for (j = 0; j < numSamples - 1; j++)
		{
			choice -= weight[j];
			if (choice <= 0)
				break;
		}

		VectorArraySet(centers, i + 1, VectorArrayGet(samples, j));
		centers->length++;
	}

	distance_gpu_kmeans_kpp_release();

	pfree(weight);
	pfree(sq);
	pfree(centerRow);

	return ok;
}

/*
 * Fill the lower bound matrix with the exact distances to the current
 * centers (the host-side k-means bootstrap). Only used by the CPU path
 * and by GPU fallbacks that need to re-establish the host state.
 */
static void
FillLowerBound(Relation index, VectorArray samples, VectorArray centers,
			   float *lowerBound)
{
	FmgrInfo   *procinfo = index_getprocinfo(index, 1, IVFFLAT_KMEANS_DISTANCE_PROC);
	Oid			collation = index->rd_indcollation[0];
	int			numCenters = centers->length;
	int			numSamples = samples->length;

	for (int j = 0; j < numSamples; j++)
	{
		Datum		vec = PointerGetDatum(VectorArrayGet(samples, j));

		for (int k = 0; k < numCenters; k++)
			lowerBound[(Size) j * numCenters + k] =
				DatumGetFloat8(FunctionCall2Coll(procinfo, collation, vec,
												 PointerGetDatum(VectorArrayGet(centers, k))));
	}
}

/*
 * Assign each sample to its closest initial center and set the upper
 * bounds from the filled lower bound matrix.
 */
static void
AssignClosestInitial(float *lowerBound, float *upperBound,
					 int *closestCenters, int numSamples, int numCenters)
{
	for (int j = 0; j < numSamples; j++)
	{
		float		minDistance = FLT_MAX;
		int			closestCenter = 0;
		float	   *lbRow = lowerBound + (Size) j * numCenters;

		for (int k = 0; k < numCenters; k++)
		{
			if (lbRow[k] < minDistance)
			{
				minDistance = lbRow[k];
				closestCenter = k;
			}
		}

		upperBound[j] = minDistance;
		closestCenters[j] = closestCenter;
	}
}

/*
 * Norm centers
 */
static void
NormCenters(const IvfflatTypeInfo * typeInfo, Oid collation, VectorArray centers)
{
	MemoryContext normCtx = AllocSetContextCreate(CurrentMemoryContext,
												  "Ivfflat norm temporary context",
												  ALLOCSET_DEFAULT_SIZES);

	IvfflatNormVectors(typeInfo, collation, centers, normCtx);
	MemoryContextDelete(normCtx);
}

/*
 * Quick approach if we have no data
 */
static void
RandomCenters(Relation index, VectorArray centers, const IvfflatTypeInfo * typeInfo)
{
	int			dimensions = centers->dim;
	FmgrInfo   *normprocinfo = IvfflatOptionalProcInfo(index, IVFFLAT_KMEANS_NORM_PROC);
	Oid			collation = index->rd_indcollation[0];
	float	   *x = palloc_array_checked(float, dimensions);

	/* Fill with random data */
	while (centers->length < centers->maxlen)
	{
		Pointer		center = VectorArrayGet(centers, centers->length);

		for (int i = 0; i < dimensions; i++)
			x[i] = (float) RandomDouble();

		typeInfo->updateCenter(center, dimensions, x);

		centers->length++;
	}

	if (normprocinfo != NULL)
		NormCenters(typeInfo, collation, centers);
}

#ifdef IVFFLAT_MEMORY
/*
 * Show memory usage
 */
static void
ShowMemoryUsage(MemoryContext context, Size estimatedSize)
{
	elog(INFO, "total memory: %zu MB",
		 MemoryContextMemAllocated(context, true) / (1024 * 1024));
	elog(INFO, "estimated memory: %zu MB", estimatedSize / (1024 * 1024));
}
#endif

/*
 * Sum centers
 */
static void
SumCenters(VectorArray samples, float *agg, int *closestCenters, const IvfflatTypeInfo * typeInfo)
{
	for (int i = 0; i < samples->length; i++)
	{
		float	   *x = agg + ((Size) closestCenters[i] * samples->dim);

		typeInfo->sumCenter(VectorArrayGet(samples, i), samples->dim, x);
	}
}

/*
 * Update centers
 */
static void
UpdateCenters(float *agg, VectorArray centers, const IvfflatTypeInfo * typeInfo)
{
	for (int i = 0; i < centers->length; i++)
	{
		float	   *x = agg + ((Size) i * centers->dim);

		typeInfo->updateCenter(VectorArrayGet(centers, i), centers->dim, x);
	}
}

/*
 * Compute new centers from the accumulated sums and counts: divide the
 * sums by the counts, fill empty centers with random values, store the
 * new centers, and normalize them if needed.
 */
static void
UpdateCentersFromAgg(float *agg, VectorArray newCenters, int *centerCounts, FmgrInfo *normprocinfo, Oid collation, const IvfflatTypeInfo * typeInfo)
{
	int			dimensions = newCenters->dim;
	int			numCenters = newCenters->length;

	/* Divide sum by count */
	for (int i = 0; i < numCenters; i++)
	{
		float	   *x = agg + ((Size) i * dimensions);

		if (centerCounts[i] > 0)
		{
			/* Double avoids overflow, but requires more memory */
			/* TODO Update bounds */
			for (int j = 0; j < dimensions; j++)
			{
				if (isinf(x[j]))
					x[j] = x[j] > 0 ? FLT_MAX : -FLT_MAX;
			}

			for (int j = 0; j < dimensions; j++)
				x[j] /= centerCounts[i];
		}
		else
		{
			/* TODO Handle empty centers properly */
			for (int j = 0; j < dimensions; j++)
				x[j] = RandomDouble();
		}
	}

	/* Set new centers */
	UpdateCenters(agg, newCenters, typeInfo);

	/* Normalize if needed */
	if (normprocinfo != NULL)
		NormCenters(typeInfo, collation, newCenters);
}

/*
 * Compute new centers
 */
static void
ComputeNewCenters(VectorArray samples, float *agg, VectorArray newCenters, int *centerCounts, int *closestCenters, FmgrInfo *normprocinfo, Oid collation, const IvfflatTypeInfo * typeInfo)
{
	int			dimensions = newCenters->dim;
	int			numCenters = newCenters->length;
	int			numSamples = samples->length;

	/* Reset sum and count */
	for (int i = 0; i < numCenters; i++)
	{
		float	   *x = agg + ((Size) i * dimensions);

		for (int j = 0; j < dimensions; j++)
			x[j] = 0.0;

		centerCounts[i] = 0;
	}

	/* Increment sum of closest center */
	SumCenters(samples, agg, closestCenters, typeInfo);

	/* Increment count of closest center */
	for (int i = 0; i < numSamples; i++)
		centerCounts[closestCenters[i]] += 1;

	UpdateCentersFromAgg(agg, newCenters, centerCounts, normprocinfo, collation, typeInfo);
}

/*
 * Update assignments with a fused GPU k-means iteration.
 *
 * The centers are staged into the host matrix and the whole iteration
 * then runs on the device (see distancegpu.cu): GEMM, the exact
 * distances written into the device-resident lower bound matrix, and the
 * argmin reduction — so the full numSamples x numCenters distance
 * matrix never crosses the bus. Only the closest index and the upper
 * bound (8 bytes per sample) plus the change counter are downloaded.
 *
 * For L2, d(x, c) = sqrt(a^2 + b^2 - 2ab); for the angular k-means
 * distance (ip / cosine) samples and centers are unit vectors, so the
 * raw GEMM output is cos(angle) and the distance is acos(ab) / pi,
 * matching vector_spherical_distance. Both metrics satisfy the
 * triangle inequality, so the Elkan bound updates performed by the
 * caller stay valid for either path.
 *
 * Returns false on CUDA failure so the caller can pull the still-valid
 * device state back to the host arrays and continue with the CPU path.
 */
static bool
GpuAssignIteration(VectorArray samples, VectorArray centers,
				   Size elemSize, Pointer sampleMat, Pointer centerMat,
				   DistanceGpuMetric metric,
				   float *upperBound, int *closestCenters, int *changes)
{
	int			numSamples = samples->length;
	int			numCenters = centers->length;
	int			dimensions = centers->dim;
	bool		ok;

	/*
	 * Refresh the center matrix in the storage format of the indexed
	 * type: float32 for vector, native half bits for halfvec (FP16
	 * tensor core). Samples were staged once by the caller.
	 */
	if (elemSize == sizeof(half))
	{
		unsigned short *halfCenterMat = (unsigned short *) centerMat;

		for (int i = 0; i < numCenters; i++)
			memcpy(halfCenterMat + (Size) i * dimensions,
				   ((HalfVector *) VectorArrayGet(centers, i))->x,
				   (Size) dimensions * sizeof(unsigned short));

		ok = distance_gpu_kmeans_half_iteration((const unsigned short *) sampleMat, numSamples,
												halfCenterMat, numCenters,
												dimensions, metric);
	}
	else
	{
		float	   *floatCenterMat = (float *) centerMat;

		for (int i = 0; i < numCenters; i++)
			memcpy(floatCenterMat + (Size) i * dimensions,
				   ((Vector *) VectorArrayGet(centers, i))->x,
				   (Size) dimensions * sizeof(float));

		ok = distance_gpu_kmeans_float_iteration((const float *) sampleMat, numSamples,
												 floatCenterMat, numCenters,
												 dimensions, metric);
	}

	if (!ok)
		return false;

	/* Download the per-sample results (the bounds stay in VRAM) */
	return distance_gpu_kmeans_sync(closestCenters, upperBound, changes,
									numSamples);
}

/*
 * Use Elkan for performance. This requires distance function to satisfy triangle inequality.
 *
 * We use L2 distance for L2 (not L2 squared like index scan)
 * and angular distance for inner product and cosine distance
 *
 * https://www.aaai.org/Papers/ICML/2003/ICML03-022.pdf
 */
static void
ElkanKmeans(Relation index, VectorArray samples, VectorArray centers, const IvfflatTypeInfo * typeInfo, Size memoryUsed)
{
	FmgrInfo   *procinfo;
	FmgrInfo   *normprocinfo;
	Oid			collation;
	int			dimensions = centers->dim;
	int			numCenters = centers->maxlen;
	int			numSamples = samples->length;
	VectorArray newCenters;
	float	   *agg;
	int		   *centerCounts;
	int		   *closestCenters;
	float	   *lowerBound;
	float	   *upperBound;
	float	   *s;
	float	   *halfcdist;
	float	   *newcdist;
	Pointer		sampleMat = NULL;
	Pointer		centerMat = NULL;

	/*
	 * Decide here (rather than via an argument) whether to use the GPU
	 * distance computation, so the opclass + device check lives next to
	 * the code that actually consumes it.
	 */
	bool		useGpu = IvfflatUseGpu(index);

	/*
	 * Per-element size of the GPU staging matrices, following the indexed
	 * type: sizeof(float) for vector, sizeof(half) for halfvec (FP16
	 * tensor core path, native half bits). The Elkan bounds always stay
	 * in float.
	 */
	Size		elemSize = typeInfo->elemSize;

	/*
	 * K-means distance metric for the GPU path: L2 for l2_ops, angular for
	 * ip / cosine (whose samples and centers are normalized to unit
	 * length). Resolved from the norm proc below.
	 */
	DistanceGpuMetric gpuMetric = DISTANCE_GPU_L2;

	/*
	 * gpuSeeded: the k-means++ selection ran on the GPU, so the host
	 * lowerBound / bounds were NOT filled (the first fused iteration
	 * computes them exactly on the device). gpuStateValid: the
	 * device-resident state holds real (non-zero-initialized) values,
	 * set after the first successful fused iteration.
	 */
	bool		gpuSeeded = false;
	bool		gpuStateValid = false;

	/* Calculate allocation sizes */
	Size		newCentersSize = VECTOR_ARRAY_SIZE(numCenters, centers->itemsize);
	Size		aggSize = mul_size(sizeof(float), mul_size(numCenters, dimensions));
	Size		centerCountsSize = mul_size(sizeof(int), numCenters);
	Size		closestCentersSize = mul_size(sizeof(int), numSamples);
	Size		lowerBoundSize = mul_size(sizeof(float), mul_size(numSamples, numCenters));
	Size		upperBoundSize = mul_size(sizeof(float), numSamples);
	Size		sSize = mul_size(sizeof(float), numCenters);
	Size		halfcdistSize = mul_size(sizeof(float), mul_size(numCenters, numCenters));
	Size		newcdistSize = mul_size(sizeof(float), numCenters);

	/* Calculate total size */
	Size		totalSize = memoryUsed;

	/* Additional host memory for CPU <-> GPU interaction */
	Size		gpuMem = 0;

	if (useGpu)
	{
		gpuMem = mul_size(mul_size(numSamples, dimensions), elemSize);
		gpuMem = add_size(gpuMem, mul_size(mul_size(numCenters, dimensions), elemSize));
		gpuMem = add_size(gpuMem, mul_size(sizeof(float), numSamples));
		gpuMem = add_size(gpuMem, mul_size(sizeof(float), numCenters));
		gpuMem = add_size(gpuMem, lowerBoundSize);
	}

	totalSize = add_size(totalSize, newCentersSize);
	totalSize = add_size(totalSize, aggSize);
	totalSize = add_size(totalSize, centerCountsSize);
	totalSize = add_size(totalSize, closestCentersSize);
	totalSize = add_size(totalSize, lowerBoundSize);
	totalSize = add_size(totalSize, upperBoundSize);
	totalSize = add_size(totalSize, sSize);
	totalSize = add_size(totalSize, halfcdistSize);
	totalSize = add_size(totalSize, newcdistSize);

	/* Check memory requirements, including CPU <-> GPU interaction memory */
	IvfflatCheckMemoryUsage(totalSize, gpuMem);

	/* Ensure indexing does not overflow */
	if (numCenters > INT_MAX / numCenters)
		elog(ERROR, "Indexing overflow detected. Please report a bug.");

	/* Set support functions */
	procinfo = index_getprocinfo(index, 1, IVFFLAT_KMEANS_DISTANCE_PROC);
	normprocinfo = IvfflatOptionalProcInfo(index, IVFFLAT_KMEANS_NORM_PROC);
	collation = index->rd_indcollation[0];

	/*
	 * The norm proc is registered exactly by the ip / cosine opclasses,
	 * whose k-means runs on normalized (unit-length) vectors and uses the
	 * angular distance.
	 */
	if (normprocinfo != NULL)
		gpuMetric = DISTANCE_GPU_ANGULAR;

	/* Allocate space */
	/* Use float instead of double to save memory */
	agg = palloc(aggSize);
	centerCounts = palloc(centerCountsSize);
	closestCenters = palloc(closestCentersSize);
	lowerBound = palloc_extended(lowerBoundSize, MCXT_ALLOC_HUGE);
	upperBound = palloc(upperBoundSize);
	s = palloc(sSize);
	halfcdist = palloc_extended(halfcdistSize, MCXT_ALLOC_HUGE);
	newcdist = palloc(newcdistSize);

	/* Allocate GPU staging matrices */
	if (useGpu)
	{
		Size		sampleMatSize = mul_size(mul_size(numSamples, dimensions), elemSize);
		Size		centerMatSize = mul_size(mul_size(numCenters, dimensions), elemSize);

		/*
		 * Pre-compute the batch size once for this build (dim and
		 * numCenters are stable across iterations), so it is not
		 * recomputed on every k-means iteration call. If it cannot
		 * fit, fall back to the CPU path before allocating anything.
		 * The staging element size follows the indexed type (float32
		 * for vector, native half bits for halfvec).
		 */
		if (!distance_gpu_configure(dimensions, numCenters, elemSize))
			useGpu = false;
		else
		{
			sampleMat = palloc_extended(sampleMatSize, MCXT_ALLOC_HUGE);
			centerMat = palloc(centerMatSize);

			/*
			 * Copy samples to a contiguous matrix in the storage format
			 * of the indexed type. Centers are refreshed on every
			 * iteration by GpuAssignIteration.
			 */
			if (elemSize == sizeof(half))
			{
				unsigned short *halfMat = (unsigned short *) sampleMat;

				for (int i = 0; i < numSamples; i++)
					memcpy(halfMat + (Size) i * dimensions,
						   ((HalfVector *) VectorArrayGet(samples, i))->x,
						   (Size) dimensions * sizeof(unsigned short));
			}
			else
			{
				float	   *floatMat = (float *) sampleMat;

				for (int i = 0; i < numSamples; i++)
					memcpy(floatMat + (Size) i * dimensions,
						   ((Vector *) VectorArrayGet(samples, i))->x,
						   (Size) dimensions * sizeof(float));
			}
		}
	}

	/* Initialize new centers */
	newCenters = VectorArrayInit(numCenters, dimensions, centers->itemsize);
	newCenters->length = numCenters;

#ifdef IVFFLAT_MEMORY
	ShowMemoryUsage(MemoryContextGetParent(CurrentMemoryContext), totalSize);
#endif

	/*
	 * Pick initial centers. On the GPU path (L2 metric, vector type) the
	 * k-means++ weighted selection runs its distance rounds on the GPU
	 * (one center row per round). This skips the host lowerBound fill:
	 * the first fused iteration recomputes exact bounds for the whole
	 * matrix anyway, so the host state is zeroed before the bind (a zero
	 * lower bound is a valid weak bound). Any failure falls back to the
	 * host InitCenters, which fills lowerBound.
	 */
	gpuSeeded = useGpu && gpuMetric == DISTANCE_GPU_L2
		&& elemSize == sizeof(float) && sampleMat != NULL;

	if (gpuSeeded)
	{
		if (!InitCentersGpu(samples, centers, sampleMat, dimensions))
		{
			/* Redo the whole selection on the host */
			gpuSeeded = false;
			centers->length = 0;
		}
	}

	if (!gpuSeeded)
		InitCenters(index, samples, centers, lowerBound);

	/*
	 * Assign each x to its closest initial center c(x) = argmin d(x,c).
	 * Skipped on the seeded GPU path — the fused iteration 0 computes
	 * exact bounds and assignments on the device.
	 */
	if (!gpuSeeded)
	{
		for (int j = 0; j < numSamples; j++)
		{
			float		minDistance = FLT_MAX;
			int			closestCenter = 0;

			/* Find closest center */
			for (int k = 0; k < numCenters; k++)
			{
				/* TODO Use Lemma 1 in k-means++ initialization */
				float		distance = lowerBound[(Size) j * numCenters + k];

				if (distance < minDistance)
				{
					minDistance = distance;
					closestCenter = k;
				}
			}

			upperBound[j] = minDistance;
			closestCenters[j] = closestCenter;
		}
	}
	else
	{
		memset(lowerBound, 0, lowerBoundSize);
		memset(upperBound, 0, upperBoundSize);
		memset(closestCenters, 0, closestCentersSize);
	}

	/*
	 * Bind the initial bounds into the device-resident k-means state.
	 * From here on the GPU path maintains lowerBound, upperBound and
	 * closestCenters in VRAM and only downloads the per-sample results;
	 * on any failure the (still valid) state is pulled back to the host
	 * arrays and the CPU path takes over. If the bind itself fails, the
	 * host state is untouched and the CPU path runs from it directly.
	 */
	if (useGpu)
	{
		if (!distance_gpu_kmeans_bind(lowerBound, closestCenters, upperBound,
									  numSamples, numCenters, dimensions))
		{
			useGpu = false;
			ereport(DEBUG1, (errmsg("ivfflat k-means GPU bind failed; using CPU")));

			/*
			 * After the GPU seeding the host bounds were never filled,
			 * so the CPU path needs its exact bootstrap here.
			 */
			if (gpuSeeded)
			{
				FillLowerBound(index, samples, centers, lowerBound);
				AssignClosestInitial(lowerBound, upperBound, closestCenters,
									  numSamples, numCenters);
				gpuSeeded = false;
			}
		}
	}

	/* Give 500 iterations to converge */
	for (int iteration = 0; iteration < 500; iteration++)
	{
		int			changes = 0;
		bool		gpuSucceeded = false;

		/* Can take a while, so ensure we can interrupt */
		CHECK_FOR_INTERRUPTS();

		if (useGpu)
		{
			if (GpuAssignIteration(samples, centers, elemSize, sampleMat,
								   centerMat, gpuMetric,
								   upperBound, closestCenters, &changes))
			{
				gpuSucceeded = true;
				gpuStateValid = true;
			}
			else
			{
				/*
				 * CUDA failure: pull the still-valid device state back to
				 * the host arrays (the download of the change counter is
				 * best effort — the CPU path recomputes the count) and
				 * fall back to the CPU path.
				 */
				int			discardChanges = 0;

				distance_gpu_kmeans_sync(closestCenters, upperBound,
										 &discardChanges, numSamples);
				distance_gpu_kmeans_sync_bounds(lowerBound, numSamples,
												 numCenters);

				/*
				 * If the very first iteration failed, the device state
				 * was still the zero-initialized one: a zero upper bound
				 * would wrongly skip every sample in the CPU Step 2, so
				 * rebuild the exact host bootstrap instead.
				 */
				if (!gpuStateValid && gpuSeeded)
				{
					FillLowerBound(index, samples, centers, lowerBound);
					AssignClosestInitial(lowerBound, upperBound, closestCenters,
										  numSamples, numCenters);
					gpuSeeded = false;
				}

				useGpu = false;
				ereport(DEBUG1, (errmsg("ivfflat k-means GPU distance computation failed; using CPU")));
			}
		}

		/*
		 * With the GPU path, all distances were computed exactly and the
		 * assignments and upper bounds were downloaded; the lower bound
		 * matrix is maintained in VRAM and only synced back on failure.
		 * Otherwise run the original Elkan steps.
		 */
		if (!gpuSucceeded)
		{
			bool		rjreset;

			/* Step 1: For all centers, compute distance */
			for (int j = 0; j < numCenters; j++)
			{
				Datum		vec = PointerGetDatum(VectorArrayGet(centers, j));

				for (int k = j + 1; k < numCenters; k++)
				{
					float		distance = 0.5 * DatumGetFloat8(FunctionCall2Coll(procinfo, collation, vec, PointerGetDatum(VectorArrayGet(centers, k))));

					halfcdist[(Size) j * numCenters + k] = distance;
					halfcdist[(Size) k * numCenters + j] = distance;
				}
			}

			/* For all centers c, compute s(c) */
			for (int j = 0; j < numCenters; j++)
			{
				float		minDistance = FLT_MAX;

				for (int k = 0; k < numCenters; k++)
				{
					float		distance;

					if (j == k)
						continue;

					distance = halfcdist[(Size) j * numCenters + k];
					if (distance < minDistance)
						minDistance = distance;
				}

				s[j] = minDistance;
			}

			rjreset = iteration != 0;

			for (int j = 0; j < numSamples; j++)
			{
				bool		rj;

				/* Step 2: Identify all points x such that u(x) <= s(c(x)) */
				if (upperBound[j] <= s[closestCenters[j]])
					continue;

				rj = rjreset;

				for (int k = 0; k < numCenters; k++)
				{
					Datum		vec;
					float		dxcx;

					/* Step 3: For all remaining points x and centers c */
					if (k == closestCenters[j])
						continue;

					if (upperBound[j] <= lowerBound[(Size) j * numCenters + k])
						continue;

					if (upperBound[j] <= halfcdist[(Size) closestCenters[j] * numCenters + k])
						continue;

					vec = PointerGetDatum(VectorArrayGet(samples, j));

					/* Step 3a */
					if (rj)
					{
						dxcx = DatumGetFloat8(FunctionCall2Coll(procinfo, collation, vec, PointerGetDatum(VectorArrayGet(centers, closestCenters[j]))));

						/* d(x,c(x)) computed, which is a form of d(x,c) */
						lowerBound[(Size) j * numCenters + closestCenters[j]] = dxcx;
						upperBound[j] = dxcx;

						rj = false;
					}
					else
						dxcx = upperBound[j];

					/* Step 3b */
					if (dxcx > lowerBound[(Size) j * numCenters + k] || dxcx > halfcdist[(Size) closestCenters[j] * numCenters + k])
					{
						float		dxc = DatumGetFloat8(FunctionCall2Coll(procinfo, collation, vec, PointerGetDatum(VectorArrayGet(centers, k))));

						/* d(x,c) calculated */
						lowerBound[(Size) j * numCenters + k] = dxc;

						if (dxc < dxcx)
						{
							closestCenters[j] = k;

							/* c(x) changed */
							upperBound[j] = dxc;

							changes++;
						}
					}
				}
			}
		}

		/*
		 * Step 4: For each center c, let m(c) be mean of all points
		 * assigned. With the GPU path the sums and counts were
		 * accumulated in VRAM by the iteration (scatter-add per batch) —
		 * download them and run the small per-center post-processing on
		 * the host. On failure the host accumulates from the downloaded
		 * assignments instead.
		 */
		if (useGpu)
		{
			if (distance_gpu_kmeans_getcenters(agg, centerCounts, numCenters,
											   dimensions))
				UpdateCentersFromAgg(agg, newCenters, centerCounts, normprocinfo,
									 collation, typeInfo);
			else
			{
				/*
				 * The assignments and upper bounds were already
				 * downloaded by the iteration; only the lower bound
				 * matrix needs pulling back before the CPU path takes
				 * over (and the host accumulation below runs).
				 */
				distance_gpu_kmeans_sync_bounds(lowerBound, numSamples,
												 numCenters);
				useGpu = false;
				ereport(DEBUG1, (errmsg("ivfflat k-means GPU center accumulation failed; using CPU")));
			}
		}

		if (!useGpu)
			ComputeNewCenters(samples, agg, newCenters, centerCounts, closestCenters, normprocinfo, collation, typeInfo);

		/* Step 5 */
		for (int j = 0; j < numCenters; j++)
			newcdist[j] = DatumGetFloat8(FunctionCall2Coll(procinfo, collation, PointerGetDatum(VectorArrayGet(centers, j)), PointerGetDatum(VectorArrayGet(newCenters, j))));

		/*
		 * With the GPU path the bounds live in VRAM: apply steps 5 and 6
		 * on the device as one elementwise pass over the bound matrix.
		 * On failure pull the (still valid) state back to the host and
		 * run the host updates on it, so the CPU path stays valid from
		 * the next iteration on.
		 */
		if (useGpu)
		{
			if (!distance_gpu_kmeans_newcenters(newcdist, numCenters, numSamples))
			{
				int			discardChanges = 0;

				distance_gpu_kmeans_sync(closestCenters, upperBound,
										 &discardChanges, numSamples);
				distance_gpu_kmeans_sync_bounds(lowerBound, numSamples,
												 numCenters);
				useGpu = false;
				ereport(DEBUG1, (errmsg("ivfflat k-means GPU bound update failed; using CPU")));
			}
		}

		if (!useGpu)
		{
			for (int j = 0; j < numSamples; j++)
			{
				for (int k = 0; k < numCenters; k++)
				{
					float		distance = lowerBound[(Size) j * numCenters + k] - newcdist[k];

					if (distance < 0)
						distance = 0;

					lowerBound[(Size) j * numCenters + k] = distance;
				}
			}

			/* Step 6 */
			/* We reset r(x) before Step 3 in the next iteration */
			for (int j = 0; j < numSamples; j++)
				upperBound[j] += newcdist[closestCenters[j]];
		}

		/* Step 7 */
		for (int j = 0; j < numCenters; j++)
			VectorArraySet(centers, j, VectorArrayGet(newCenters, j));

		if (changes == 0 && iteration != 0)
			break;
	}

	/*
	 * Release the device-resident k-means state (the bound matrix can be
	 * numSamples x numCenters floats, so it should not sit idle in VRAM
	 * between builds).
	 */
	distance_gpu_kmeans_release();
}

/*
 * Ensure no NaN or infinite values
 */
static void
CheckElements(VectorArray centers, const IvfflatTypeInfo * typeInfo)
{
	float	   *scratch = palloc_array_checked(float, centers->dim);

	for (int i = 0; i < centers->length; i++)
	{
		for (int j = 0; j < centers->dim; j++)
			scratch[j] = 0;

		/* /fp:fast may not propagate NaN with MSVC, but that's alright */
		typeInfo->sumCenter(VectorArrayGet(centers, i), centers->dim, scratch);

		for (int j = 0; j < centers->dim; j++)
		{
			if (isnan(scratch[j]))
				elog(ERROR, "NaN detected. Please report a bug.");

			if (isinf(scratch[j]))
				elog(ERROR, "Infinite value detected. Please report a bug.");
		}
	}
}

/*
 * Ensure no zero vectors for cosine distance
 */
static void
CheckNorms(VectorArray centers, Relation index)
{
	/* Check NORM_PROC instead of KMEANS_NORM_PROC */
	FmgrInfo   *normprocinfo = IvfflatOptionalProcInfo(index, IVFFLAT_NORM_PROC);
	Oid			collation = index->rd_indcollation[0];

	if (normprocinfo == NULL)
		return;

	for (int i = 0; i < centers->length; i++)
	{
		double		norm = DatumGetFloat8(FunctionCall1Coll(normprocinfo, collation, PointerGetDatum(VectorArrayGet(centers, i))));

		if (norm == 0)
			elog(ERROR, "Zero norm detected. Please report a bug.");
	}
}

/*
 * Detect issues with centers
 */
static void
CheckCenters(Relation index, VectorArray centers, const IvfflatTypeInfo * typeInfo)
{
	if (centers->length != centers->maxlen)
		elog(ERROR, "Not enough centers. Please report a bug.");

	CheckElements(centers, typeInfo);
	CheckNorms(centers, index);
}

/*
 * Perform naive k-means centering
 * We use spherical k-means for inner product and cosine
 */
void
IvfflatKmeans(Relation index, VectorArray samples, VectorArray centers, const IvfflatTypeInfo * typeInfo, Size memoryUsed)
{
	MemoryContext kmeansCtx = AllocSetContextCreate(CurrentMemoryContext,
													"Ivfflat kmeans temporary context",
													ALLOCSET_DEFAULT_SIZES);
	MemoryContext oldCtx = MemoryContextSwitchTo(kmeansCtx);

	if (samples->length == 0)
		RandomCenters(index, centers, typeInfo);
	else
		ElkanKmeans(index, samples, centers, typeInfo, memoryUsed);

	CheckCenters(index, centers, typeInfo);

	MemoryContextSwitchTo(oldCtx);
	MemoryContextDelete(kmeansCtx);
}
