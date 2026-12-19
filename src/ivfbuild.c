#include "postgres.h"

#include <float.h>

#include "access/genam.h"
#include "access/generic_xlog.h"
#include "access/itup.h"
#include "access/relscan.h"
#include "access/table.h"
#include "access/tableam.h"
#include "access/tupdesc.h"
#include "access/parallel.h"
#include "access/xact.h"
#include "access/xloginsert.h"
#include "catalog/index.h"
#include "catalog/pg_operator_d.h"
#include "catalog/pg_type_d.h"
#include "commands/progress.h"
#include "fmgr.h"
#include "halfutils.h"
#include "ivfflat.h"
#include "miscadmin.h"
#include "nodes/execnodes.h"
#include "optimizer/optimizer.h"
#include "storage/bufmgr.h"
#include "storage/buffile.h"
#include "storage/condition_variable.h"
#include "tcop/tcopprot.h"
#include "utils/backend_progress.h"
#include "utils/backend_status.h"
#include "utils/memutils.h"
#include "utils/rel.h"
#include "utils/sampling.h"
#include "utils/snapmgr.h"
#include "utils/tuplesort.h"
#include "utils/wait_event.h"

#if PG_VERSION_NUM >= 160000
#include "varatt.h"
#endif

#define PARALLEL_KEY_IVFFLAT_SHARED		UINT64CONST(0xA000000000000001)
#define PARALLEL_KEY_TUPLESORT			UINT64CONST(0xA000000000000002)
#define PARALLEL_KEY_IVFFLAT_CENTERS	UINT64CONST(0xA000000000000003)
#define PARALLEL_KEY_QUERY_TEXT			UINT64CONST(0xA000000000000004)

/*
 * Add sample
 */
static void
AddSample(Datum *values, IvfflatBuildState * buildstate)
{
	VectorArray samples = buildstate->samples;
	int			targsamples = samples->maxlen;

	/* Detoast once for all calls */
	Datum		value = PointerGetDatum(PG_DETOAST_DATUM(values[0]));

	/* Check dimensions match index */
	IvfflatCheckDim(buildstate->dimensions, buildstate->typeInfo, buildstate->collation, value);

	/*
	 * Check with KMEANS_NORM_PROC that the value can be normalized since
	 * spherical distance function expects unit vectors
	 */
	if (buildstate->kmeansnormprocinfo != NULL)
	{
		if (!IvfflatCheckNorm(buildstate->kmeansnormprocinfo, buildstate->collation, value))
			return;
	}

	if (samples->length < targsamples)
	{
		VectorArraySet(samples, samples->length, DatumGetPointer(value));
		samples->length++;
	}
	else
	{
		if (buildstate->rowstoskip < 0)
			buildstate->rowstoskip = reservoir_get_next_S(&buildstate->rstate, buildstate->samplerows, targsamples);

		if (buildstate->rowstoskip <= 0)
		{
			int			k = (int) (targsamples * sampler_random_fract(&buildstate->rstate.randstate));

			Assert(k >= 0 && k < targsamples);
			VectorArraySet(samples, k, DatumGetPointer(value));
		}

		buildstate->rowstoskip -= 1;
	}

	/* Increment after reservoir_get_next_S */
	buildstate->samplerows += 1;
}

/*
 * Callback for sampling
 */
static void
SampleCallback(Relation index, ItemPointer tid, Datum *values,
			   bool *isnull, bool tupleIsAlive, void *state)
{
	IvfflatBuildState *buildstate = (IvfflatBuildState *) state;
	MemoryContext oldCtx;

	/* Skip nulls */
	if (isnull[0])
		return;

	/* Skip blocks outside the sampled set (sequential-scan sampling) */
	if (buildstate->sampleBlockMap != NULL
		&& !buildstate->sampleBlockMap[ItemPointerGetBlockNumberNoCheck(tid)])
		return;

	/* Use memory context since detoast can allocate */
	oldCtx = MemoryContextSwitchTo(buildstate->tmpCtx);

	/* Add sample */
	AddSample(values, buildstate);

	/* Reset memory context */
	MemoryContextSwitchTo(oldCtx);
	MemoryContextReset(buildstate->tmpCtx);
}

/*
 * Sample rows with same logic as ANALYZE
 *
 * The sampled block set is decided by BlockSampler (identical to a
 * per-block scan loop), but instead of setting up a fresh
 * table_index_build_range_scan per block, the set is materialized into a
 * block map and the heap is read with one sequential range scan whose
 * callback skips the unsampled blocks. Rows are visited in physical
 * order instead of the sampler's random order, which can change the
 * reservoir draw slightly — k-means is approximate, so this is fine.
 */
static void
SampleRows(IvfflatBuildState * buildstate)
{
	int			targsamples = buildstate->samples->maxlen;
	BlockNumber totalblocks = RelationGetNumberOfBlocks(buildstate->heap);
	char	   *blockMap = palloc0(totalblocks);

	buildstate->samplerows = 0;
	buildstate->rowstoskip = -1;

	BlockSampler_Init(&buildstate->bs, totalblocks, targsamples, RandomInt());
	reservoir_init_selection_state(&buildstate->rstate, targsamples);

	/* Materialize the sampled block set */
	while (BlockSampler_HasMore(&buildstate->bs))
	{
		BlockNumber targblock = BlockSampler_Next(&buildstate->bs);

		blockMap[targblock] = 1;
	}

	buildstate->sampleBlockMap = blockMap;

	/* One sequential scan; SampleCallback filters by the block map */
	table_index_build_range_scan(buildstate->heap, buildstate->index, buildstate->indexInfo,
								 false, false, false, 0, totalblocks, SampleCallback, (void *) buildstate, NULL);

	buildstate->sampleBlockMap = NULL;
	pfree(blockMap);

	/* Normalize if needed */
	if (buildstate->kmeansnormprocinfo != NULL)
		IvfflatNormVectors(buildstate->typeInfo, buildstate->collation, buildstate->samples, buildstate->tmpCtx);
}

/*
 * Check whether GPU batch assignment can be used for this build.
 */
static bool
CanUseGpuAssign(IvfflatBuildState * buildstate)
{
	int			deviceCount;

	/*
	 * Returning false here avoids initializing CUDA.
	 */
	if (buildstate->heap == NULL)
		return false;

	deviceCount = distance_gpu_device_count();
	if (deviceCount <= 0)
		return false;

	if (IsParallelWorker())
		distance_gpu_set_device((ParallelWorkerNumber + 1) % deviceCount);
	else
		distance_gpu_set_device(0);

	if (IsParallelWorker())
		distance_gpu_set_concurrency(max_parallel_maintenance_workers + 1);

	if (!IvfflatUseGpu(buildstate->index))
		return false;

	return true;
}

/*
 * Additional host memory for CPU <-> GPU interaction in batch assignment:
 * staging batch buffers and the center matrix. The staging matrices hold
 * native half bits for halfvec (FP16 path) and float32 for vector, so the
 * per-element size follows the indexed type. Counts toward
 * maintenance_work_mem via IvfflatCheckMemoryUsage.
 */
static Size
GpuAssignMemory(IvfflatBuildState * buildstate)
{
	Size		size;
	Size		elemSize = buildstate->typeInfo->elemSize;

	if (!buildstate->gpuAssign)
		return 0;

	/*
	 * The values themselves are not buffered (they are rebuilt from the
	 * staging matrix at flush time), so the batch buffers are the staging
	 * matrix, the TIDs and the per-row (center, distance) results.
	 */
	size = mul_size(ivfflat_gpu_batch_size, sizeof(ItemPointerData));
	size = add_size(size, mul_size(sizeof(int), ivfflat_gpu_batch_size));
	size = add_size(size, mul_size(sizeof(float), ivfflat_gpu_batch_size));
	size = add_size(size, mul_size(mul_size(ivfflat_gpu_batch_size, buildstate->dimensions), elemSize));
	size = add_size(size, mul_size(mul_size(buildstate->lists, buildstate->dimensions), elemSize));

	return size;
}

/*
 * Copy one index value into the staging matrix consumed by the GPU.
 *
 * Both supported formats are pure memcpy's: vector is already float32,
 * and halfvec keeps its native IEEE half bits end to end for the FP16
 * tensor core path (cublasGemmEx consumes CUDA_R_16F operands directly,
 * so nothing is expanded on the host).
 */
static void
CopyToSampleMatrix(Pointer src, Pointer dst, int dimensions,
				  Size elemSize)
{
	if (elemSize == sizeof(half))
		memcpy(dst, ((HalfVector *) src)->x,
			   (Size) dimensions * elemSize);
	else
		memcpy(dst, ((Vector *) src)->x,
			   (Size) dimensions * elemSize);
}

/*
 * Copy one index value into its slot of the batch staging matrix,
 * dispatching to the half or float buffer by the indexed type.
 */
static void
CopySampleToBatch(IvfflatBuildState * buildstate, int slot, Pointer value)
{
	int			dimensions = buildstate->dimensions;
	Size		elemSize = buildstate->typeInfo->elemSize;
	Pointer		dst;

	if (elemSize == sizeof(half))
		dst = (Pointer) (buildstate->batchHalfs + (Size) slot * dimensions);
	else
		dst = (Pointer) (buildstate->batchFloats + (Size) slot * dimensions);

	CopyToSampleMatrix(value, dst, dimensions, elemSize);
}

/*
 * Rebuild a varlena vector datum from one row of the batch staging matrix.
 *
 * The staging matrix already holds the (detoasted, normalized) elements of
 * every buffered row, and the varlena header is uniform across the batch
 * (AddTupleToSort checks the dimensions of every value before buffering),
 * so the original datum is rebuilt losslessly here instead of keeping a
 * full per-row copy alive until the flush. The result is allocated in the
 * current context; tuplesort_puttupleslot copies its input, and the CPU
 * fallback below consumes it within the same call, so it only has to
 * survive this callback.
 */
static Pointer
BuildVectorFromRow(IvfflatBuildState * buildstate, int slot)
{
	int			dimensions = buildstate->dimensions;

	if (buildstate->typeInfo->elemSize == sizeof(half))
	{
		HalfVector *vec = (HalfVector *) palloc(buildstate->itemsize);

		SET_VARSIZE(vec, (int) buildstate->itemsize);
		vec->dim = dimensions;
		vec->unused = 0;
		memcpy(vec->x, buildstate->batchHalfs + (Size) slot * dimensions,
			   (Size) dimensions * sizeof(uint16));

		return (Pointer) vec;
	}
	else
	{
		Vector	   *vec = (Vector *) palloc(buildstate->itemsize);

		SET_VARSIZE(vec, (int) buildstate->itemsize);
		vec->dim = dimensions;
		vec->unused = 0;
		memcpy(vec->x, buildstate->batchFloats + (Size) slot * dimensions,
			   (Size) dimensions * sizeof(float));

		return (Pointer) vec;
	}
}

/*
 * Run the GPU argmin for the buffered batch.
 *
 * Dispatches to the FP16 tensor core path (distance_gpu_half_argmin, native
 * half bits) or the FP32 path (distance_gpu_float_argmin) by the indexed type.
 * Returns false on any CUDA failure so the caller falls back to the CPU
 * distance computation.
 */
static bool
GpuAssignBatch(IvfflatBuildState * buildstate)
{
	int			batchCount = buildstate->batchCount;
	int			numCenters = buildstate->centers->length;
	int			dimensions = buildstate->dimensions;

	/*
	 * The assign metric is a property of the opclass, not just the type
	 * (l2_ops assigns by squared L2; ip / cosine by negative inner
	 * product). The opclasses register KMEANS_NORM_PROC for the spherical
	 * k-means exactly when their assign proc is negative_inner_product,
	 * and InitBuildState already caches that proc as kmeansnormprocinfo,
	 * so the metric is derived from it here with no lookup. cosine is
	 * covered by the same kernel because AddTupleToSort normalizes every
	 * value before it is copied into the batch, so cosine vectors arrive
	 * as unit vectors and negative inner product is then equivalent to
	 * cosine distance (argmin is invariant to the +1 offset between the
	 * two); centers are normalized likewise by NormCenters.
	 */
	DistanceGpuMetric metric = buildstate->kmeansnormprocinfo != NULL
		? DISTANCE_GPU_NEG_IP : DISTANCE_GPU_L2;

	if (buildstate->typeInfo->elemSize == sizeof(half))
		return distance_gpu_half_argmin(buildstate->batchHalfs, batchCount,
										buildstate->centerHalfs, numCenters,
										dimensions, metric,
										buildstate->batchClosest,
										buildstate->batchDist);

	return distance_gpu_float_argmin(buildstate->batchFloats, batchCount,
								buildstate->centerFloats, numCenters,
								dimensions, metric,
								buildstate->batchClosest,
								buildstate->batchDist);
}

/*
 * Load centers into the contiguous staging matrix consumed by the GPU:
 * native half bits for halfvec, float values for vector.
 */
static void
LoadCenterMatrix(IvfflatBuildState * buildstate)
{
	int			dimensions = buildstate->dimensions;
	Size		elemSize = buildstate->typeInfo->elemSize;

	for (int i = 0; i < buildstate->centers->length; i++)
	{
		Pointer		v = VectorArrayGet(buildstate->centers, i);
		Pointer		dst;

		if (elemSize == sizeof(half))
			dst = (Pointer) (buildstate->centerHalfs + (Size) i * dimensions);
		else
			dst = (Pointer) (buildstate->centerFloats + (Size) i * dimensions);

		CopyToSampleMatrix(v, dst, dimensions, elemSize);
	}
}

/* --------------------------------------------------------------------
 * Bucket spool: a list-partitioned replacement for the tuplesort on
 * serial GPU builds.
 *
 * The tuplesort orders entries only by the list id, and within-list order
 * is irrelevant for IVF (each list's entry pages are filled
 * independently), so a comparison sort is unnecessary work. Entries are
 * appended straight from the GPU assignment batches into per-partition
 * buckets — fixed-size records of list id, tid and the raw vector
 * elements — with overflow to one temp file per partition under the same
 * maintenance_work_mem budget the tuplesort used. The load phase then
 * reads each partition back, counting-sorts it by list id and writes the
 * entry pages directly from the sorted entries.
 * --------------------------------------------------------------------
 */
#define IVFFLAT_SPOOL_PARTS 16	/* power of two; partition = list & mask */
#define SPOOL_ENTRY_HDR (sizeof(int32) + sizeof(ItemPointerData))

typedef struct IvfflatSpoolPart
{
	BufFile    *file;			/* overflow file, created on demand */
	char	   *buf;			/* in-memory entries */
	Size		used;			/* bytes used in buf */
	Size		cap;			/* current buf capacity */
	Size		maxCap;			/* grow limit: the partition budget */
	uint64		fileBytes;		/* total bytes appended to file */
}			IvfflatSpoolPart;

typedef struct IvfflatBucketSpool
{
	int			entrySize;		/* fixed: header + tid + elements */
	Size		elemBytes;		/* dimensions x elemSize */
	MemoryContext ctx;			/* long-lived: survives the per-callback
								 * context resets during assignment */
	IvfflatSpoolPart parts[IVFFLAT_SPOOL_PARTS];
}			IvfflatBucketSpool;

/*
 * Flush one partition's in-memory entries to its overflow file. The
 * BufFile (and the entry buffers) must live in the spool context, not
 * the callback's temporary context that gets reset per row.
 */
static void
SpoolFlushPart(IvfflatBucketSpool *spool, IvfflatSpoolPart *part)
{
	if (part->used == 0)
		return;

	if (part->file == NULL)
	{
		MemoryContext oldCtx = MemoryContextSwitchTo(spool->ctx);

		part->file = BufFileCreateTemp(false);
		MemoryContextSwitchTo(oldCtx);
	}

	BufFileWrite(part->file, part->buf, part->used);
	part->fileBytes += part->used;
	part->used = 0;
}

/*
 * Create the spool. The budget is maintenance_work_mem, matching the
 * memory the tuplesort would have used for the same entries (the sort
 * was not accounted to IvfflatCheckMemoryUsage either).
 */
static IvfflatBucketSpool *
SpoolCreate(IvfflatBuildState * buildstate)
{
	IvfflatBucketSpool *spool;
	Size		elemBytes = mul_size(buildstate->dimensions,
								   buildstate->typeInfo->elemSize);
	Size		budget = (Size) maintenance_work_mem * 1024L / IVFFLAT_SPOOL_PARTS;
	MemoryContext oldCtx;

	/*
	 * Entries are appended from the scan callback, which resets its own
	 * temporary context per row: allocate the spool (and grow its
	 * partition buffers) in a context that survives those resets.
	 */
	oldCtx = MemoryContextSwitchTo(AllocSetContextCreate(CurrentMemoryContext,
														  "Ivfflat spool context",
														  ALLOCSET_DEFAULT_SIZES));

	spool = (IvfflatBucketSpool *) palloc(sizeof(IvfflatBucketSpool));
	spool->entrySize = SPOOL_ENTRY_HDR + elemBytes;
	spool->elemBytes = elemBytes;
	spool->ctx = CurrentMemoryContext;

	/* Keep room for at least two entries even with a tiny work_mem */
	if (budget < 2 * (Size) spool->entrySize)
		budget = 2 * (Size) spool->entrySize;

	for (int p = 0; p < IVFFLAT_SPOOL_PARTS; p++)
	{
		spool->parts[p].file = NULL;
		spool->parts[p].buf = NULL;
		spool->parts[p].used = 0;
		spool->parts[p].cap = 0;
		spool->parts[p].maxCap = budget;
		spool->parts[p].fileBytes = 0;
	}

	MemoryContextSwitchTo(oldCtx);

	return spool;
}

/*
 * Append one entry to its list's partition, flushing to the overflow
 * file when the partition buffer is full.
 */
static void
SpoolAppend(IvfflatBuildState * buildstate, int list, ItemPointer tid,
			Pointer elems)
{
	IvfflatBucketSpool *spool = buildstate->spool;
	IvfflatSpoolPart *part = &spool->parts[list & (IVFFLAT_SPOOL_PARTS - 1)];
	int			entrySize = spool->entrySize;

	while (part->used + (Size) entrySize > part->cap && part->cap < part->maxCap)
	{
		Size		newcap = part->cap ? part->cap * 2 : 64 * 1024;
		MemoryContext oldCtx;

		if (newcap > part->maxCap)
			newcap = part->maxCap;

		/* Allocate in the spool context (survives callback resets) */
		oldCtx = MemoryContextSwitchTo(spool->ctx);
		if (part->buf != NULL)
			part->buf = repalloc(part->buf, newcap);
		else
			part->buf = (char *) palloc(newcap);
		MemoryContextSwitchTo(oldCtx);
		part->cap = newcap;
	}

	if (part->used + (Size) entrySize > part->cap)
		SpoolFlushPart(spool, part);

	memcpy(part->buf + part->used, &list, sizeof(int32));
	memcpy(part->buf + part->used + sizeof(int32), tid,
		   sizeof(ItemPointerData));
	memcpy(part->buf + part->used + SPOOL_ENTRY_HDR, elems, spool->elemBytes);
	part->used += entrySize;
}

/*
 * Free the spool (all partitions must have been loaded already; any
 * unflushed state is discarded).
 */
static void
SpoolFree(IvfflatBucketSpool *spool)
{
	if (spool == NULL)
		return;

	/* Closes any leftover overflow files */
	for (int p = 0; p < IVFFLAT_SPOOL_PARTS; p++)
	{
		if (spool->parts[p].file != NULL)
			BufFileClose(spool->parts[p].file);
	}

	MemoryContextDelete(spool->ctx);
}

/*
 * Load the entry pages directly from the spool: for each partition, read
 * it back whole (spilled file plus in-memory tail), counting-sort the
 * entries by list id and fill each list's pages from its entries. This
 * replaces tuplesort_performsort + InsertTuples for serial GPU builds.
 */
static void
LoadFromSpool(IvfflatBuildState * buildstate, ForkNumber forkNum)
{
	Relation	index = buildstate->index;
	IvfflatBucketSpool *spool = buildstate->spool;
	TupleDesc	tupdesc = buildstate->tupdesc;
	int			lists = buildstate->lists;
	int			dimensions = buildstate->dimensions;
	Size		elemSize = buildstate->typeInfo->elemSize;
	int			entrySize = spool->entrySize;
	bool		isHalf = elemSize == sizeof(half);
	int64		inserted = 0;
	int64	   *counts = palloc0_array_checked(int64, lists);
	int64	   *starts = palloc_array_checked(int64, lists);

	pgstat_progress_update_param(PROGRESS_CREATEIDX_SUBPHASE,
								 PROGRESS_IVFFLAT_PHASE_LOAD);
	pgstat_progress_update_param(PROGRESS_CREATEIDX_TUPLES_TOTAL,
								 buildstate->indtuples);

	for (int p = 0; p < IVFFLAT_SPOOL_PARTS; p++)
	{
		IvfflatSpoolPart *part = &spool->parts[p];
		char	   *data;
		Size		totalBytes;
		int64		nentries;
		int64	   *pos;
		Pointer	   *ptrs;

		/* Gather the partition: spilled file first, memory tail last */
		totalBytes = part->used + (Size) part->fileBytes;

		if (part->file != NULL)
		{
			data = (char *) palloc_extended(totalBytes, MCXT_ALLOC_HUGE);
			BufFileSeek(part->file, 0, 0, SEEK_SET);
			BufFileReadExact(part->file, data, (size_t) part->fileBytes);
			if (part->used > 0)
				memcpy(data + part->fileBytes, part->buf, part->used);
			BufFileClose(part->file);
			part->file = NULL;
		}
		else
			data = part->buf;

		nentries = totalBytes / entrySize;

		/* Counting sort by list id */
		memset(counts, 0, sizeof(int64) * lists);
		for (int64 e = 0; e < nentries; e++)
		{
			int32		list;

			memcpy(&list, data + (Size) e * entrySize, sizeof(int32));
			counts[list]++;
		}

		{
			int64		off = 0;

			for (int i = 0; i < lists; i++)
			{
				starts[i] = off;
				off += counts[i];
			}
		}

		pos = palloc_array_checked(int64, lists);
		memcpy(pos, starts, sizeof(int64) * lists);
		ptrs = nentries > 0
			? (Pointer *) palloc_extended((Size) nentries * sizeof(Pointer),
										  MCXT_ALLOC_HUGE)
			: NULL;

		for (int64 e = 0; e < nentries; e++)
		{
			int32		list;

			memcpy(&list, data + (Size) e * entrySize, sizeof(int32));
			ptrs[pos[list]++] = data + (Size) e * entrySize;
		}
		pfree(pos);

		/* Serve the lists that hash to this partition, in increasing order */
		for (int i = p; i < lists; i += IVFFLAT_SPOOL_PARTS)
		{
			Buffer		buf;
			Page		page;
			GenericXLogState *state;
			BlockNumber	startPage;
			BlockNumber	insertPage;

			/* Can take a while, so ensure we can interrupt */
			/* Needs to be called when no buffer locks are held */
			CHECK_FOR_INTERRUPTS();

			buf = IvfflatNewBuffer(index, forkNum);
			IvfflatInitRegisterPage(index, &buf, &page, &state);

			startPage = BufferGetBlockNumber(buf);

			/* Get all entries for the list */
			for (int64 e = starts[i]; e < starts[i] + counts[i]; e++)
			{
				Pointer		entry = ptrs[e];
				ItemPointerData tid;
				Pointer		vec;
				Datum		value;
				bool		isnull = false;
				IndexTuple	itup;
				Size		itemsz;

				/* Rebuild the varlena vector from the raw elements */
				if (isHalf)
				{
					HalfVector *hv = (HalfVector *) palloc(buildstate->itemsize);

					SET_VARSIZE(hv, (int) buildstate->itemsize);
					hv->dim = dimensions;
					hv->unused = 0;
					memcpy(hv->x, entry + SPOOL_ENTRY_HDR,
						   (Size) dimensions * sizeof(uint16));
					vec = (Pointer) hv;
				}
				else
				{
					Vector	   *v = (Vector *) palloc(buildstate->itemsize);

					SET_VARSIZE(v, (int) buildstate->itemsize);
					v->dim = dimensions;
					v->unused = 0;
					memcpy(v->x, entry + SPOOL_ENTRY_HDR,
						   (Size) dimensions * sizeof(float));
					vec = (Pointer) v;
				}

				memcpy(&tid, entry + sizeof(int32),
					   sizeof(ItemPointerData));

				/* Form the index tuple */
				value = PointerGetDatum(vec);
				itup = index_form_tuple(tupdesc, &value, &isnull);
				itup->t_tid = tid;

			/* Check for free space */
			itemsz = MAXALIGN(IndexTupleSize(itup));
			if (PageGetFreeSpace(page) < itemsz)
				IvfflatAppendPage(index, &buf, &page, &state, forkNum);

			/* Add the item */
			if (PageAddItem(page, (Item) itup, itemsz,
							InvalidOffsetNumber, false, false) == InvalidOffsetNumber)
				elog(ERROR, "failed to add index item to \"%s\"",
					 RelationGetRelationName(index));

			pfree(itup);
			pfree(vec);

			pgstat_progress_update_param(PROGRESS_CREATEIDX_TUPLES_DONE,
										 ++inserted);
		}

		insertPage = BufferGetBlockNumber(buf);

		IvfflatCommitBuffer(buf, state);

		/* Set the start and insert pages */
		IvfflatUpdateList(index, buildstate->listInfo[i],
						  insertPage, InvalidBlockNumber, startPage, forkNum);
	}

		if (ptrs != NULL)
			pfree(ptrs);
		if (data != part->buf)
			pfree(data);
	}

	pfree(counts);
	pfree(starts);
}

/*
 * Flush the GPU assignment batch.
 *
 * Computes the assign distances between all buffered vectors and all
 * centers on the GPU (squared L2 via a^2 - 2ab + b^2, or negative inner
 * product directly from the GEMM), selects the closest center per sample,
 * then rebuilds the buffered values from the staging matrix rows and adds
 * them to the sort. Falls back to the CPU distance computation if the GPU
 * call fails.
 */
static void
FlushBatch(IvfflatBuildState * buildstate)
{
	VectorArray centers = buildstate->centers;
	TupleTableSlot *slot = buildstate->slot;
	int			numCenters = centers->length;
	int			batchCount = buildstate->batchCount;
	bool		gpuSucceeded = false;

	if (batchCount == 0)
		return;

	/*
	 * GPU argmin. vector runs the FP32 GEMM path; halfvec keeps its native
	 * half bits and runs the FP16 tensor core path (cublasGemmEx, FP32
	 * accumulate). Both compute -2ab for L2 (a fused kernel then adds
	 * the norms and selects the minimum) or -ab for negative inner
	 * product (the fused kernel only selects), and only (index, distance)
	 * pairs cross the bus instead of the full distance matrix.
	 */
	gpuSucceeded = GpuAssignBatch(buildstate);

	if (!gpuSucceeded)
		ereport(DEBUG1, (errmsg("ivfflat GPU batch assignment failed; using CPU")));

	/*
	 * Spool mode (serial GPU builds): append the entries directly to
	 * their list buckets — the raw elements and the tid are already in
	 * the staging buffers, and the list comes from the GPU argmin (or
	 * the CPU fallback below). No slot tuples, no sort.
	 */
	if (buildstate->spool != NULL)
	{
		int			dimensions = buildstate->dimensions;

		for (int i = 0; i < batchCount; i++)
		{
			Pointer		elems;
			int			closestCenter;
			double		minDistance = 0;

			if (buildstate->typeInfo->elemSize == sizeof(half))
				elems = (Pointer) (buildstate->batchHalfs + (Size) i * dimensions);
			else
				elems = (Pointer) (buildstate->batchFloats + (Size) i * dimensions);

			if (gpuSucceeded)
				closestCenter = buildstate->batchClosest[i];
			else
			{
				/* CPU fallback: original per-center distance computation */
				Pointer		vec = BuildVectorFromRow(buildstate, i);

				minDistance = DBL_MAX;
				closestCenter = 0;

				for (int k = 0; k < numCenters; k++)
				{
					double		distance = DatumGetFloat8(FunctionCall2Coll(buildstate->procinfo, buildstate->collation, PointerGetDatum(vec), PointerGetDatum(VectorArrayGet(centers, k))));

					if (distance < minDistance)
					{
						minDistance = distance;
						closestCenter = k;
					}
				}

				pfree(vec);
			}

#ifdef IVFFLAT_KMEANS_DEBUG
			buildstate->inertia += gpuSucceeded ? buildstate->batchDist[i] : minDistance;
			buildstate->listSums[closestCenter] += gpuSucceeded ? buildstate->batchDist[i] : minDistance;
			buildstate->listCounts[closestCenter]++;
#endif

			SpoolAppend(buildstate, closestCenter, &buildstate->batchTids[i],
						elems);
			buildstate->indtuples++;
		}

		buildstate->batchCount = 0;
		return;
	}

	/*
	 * Rebuild the index value from the staging matrix row: the sort tuple
	 * needs the full datum, but only the bare elements were buffered.
	 */
	for (int i = 0; i < batchCount; i++)
	{
		Pointer		vec = BuildVectorFromRow(buildstate, i);
		double		minDistance;
		int			closestCenter;

		if (gpuSucceeded)
		{
			closestCenter = buildstate->batchClosest[i];
			minDistance = buildstate->batchDist[i];
		}
		else
		{
			/* CPU fallback: original per-center distance computation */
			minDistance = DBL_MAX;
			closestCenter = 0;

			for (int k = 0; k < numCenters; k++)
			{
				double		distance = DatumGetFloat8(FunctionCall2Coll(buildstate->procinfo, buildstate->collation, PointerGetDatum(vec), PointerGetDatum(VectorArrayGet(centers, k))));

				if (distance < minDistance)
				{
					minDistance = distance;
					closestCenter = k;
				}
			}
		}

#ifdef IVFFLAT_KMEANS_DEBUG
		buildstate->inertia += minDistance;
		buildstate->listSums[closestCenter] += minDistance;
		buildstate->listCounts[closestCenter]++;
#endif

		/* Create a virtual tuple */
		ExecClearTuple(slot);
		slot->tts_values[0] = Int32GetDatum(closestCenter);
		slot->tts_isnull[0] = false;
		slot->tts_values[1] = PointerGetDatum(&buildstate->batchTids[i]);
		slot->tts_isnull[1] = false;
		slot->tts_values[2] = PointerGetDatum(vec);
		slot->tts_isnull[2] = false;
		ExecStoreVirtualTuple(slot);

		tuplesort_puttupleslot(buildstate->sortstate, slot);

		buildstate->indtuples++;
	}

	buildstate->batchCount = 0;
}

/*
 * Add tuple to sort
 */
static void
AddTupleToSort(ItemPointer tid, Datum *values, IvfflatBuildState * buildstate)
{
	double		distance;
	double		minDistance = DBL_MAX;
	int			closestCenter = 0;
	VectorArray centers = buildstate->centers;
	TupleTableSlot *slot = buildstate->slot;

	/* Detoast once for all calls */
	Datum		value = PointerGetDatum(PG_DETOAST_DATUM(values[0]));

	/* Normalize if needed */
	if (buildstate->normprocinfo != NULL)
	{
		if (!IvfflatCheckNorm(buildstate->normprocinfo, buildstate->collation, value))
			return;

		value = IvfflatNormValue(buildstate->typeInfo, buildstate->collation, value);
	}

	/* Check dimensions match index */
	IvfflatCheckDim(buildstate->dimensions, buildstate->typeInfo, buildstate->collation, value);

	/* Buffer the tuple and compute distances on the GPU in batches */
	if (buildstate->gpuAssign)
	{
		int			i = buildstate->batchCount;

		/*
		 * Only the bare element matrix and the TID need to survive until
		 * the flush (the temporary context is reset after each callback,
		 * so the elements are copied out here). The full datum is rebuilt
		 * from the matrix row in FlushBatch, so no per-row copy is kept.
		 */
		CopySampleToBatch(buildstate, i, DatumGetPointer(value));
		buildstate->batchTids[i] = *tid;
		buildstate->batchCount++;

		if (buildstate->batchCount >= ivfflat_gpu_batch_size)
			FlushBatch(buildstate);

		return;
	}

	/* Find the list that minimizes the distance */
	for (int i = 0; i < centers->length; i++)
	{
		distance = DatumGetFloat8(FunctionCall2Coll(buildstate->procinfo, buildstate->collation, value, PointerGetDatum(VectorArrayGet(centers, i))));

		if (distance < minDistance)
		{
			minDistance = distance;
			closestCenter = i;
		}
	}

#ifdef IVFFLAT_KMEANS_DEBUG
	buildstate->inertia += minDistance;
	buildstate->listSums[closestCenter] += minDistance;
	buildstate->listCounts[closestCenter]++;
#endif

	/* Create a virtual tuple */
	ExecClearTuple(slot);
	slot->tts_values[0] = Int32GetDatum(closestCenter);
	slot->tts_isnull[0] = false;
	slot->tts_values[1] = PointerGetDatum(tid);
	slot->tts_isnull[1] = false;
	slot->tts_values[2] = value;
	slot->tts_isnull[2] = false;
	ExecStoreVirtualTuple(slot);

	/*
	 * Add tuple to sort
	 *
	 * tuplesort_puttupleslot comment: Input data is always copied; the caller
	 * need not save it.
	 */
	tuplesort_puttupleslot(buildstate->sortstate, slot);

	buildstate->indtuples++;
}

/*
 * Callback for table_index_build_scan
 */
static void
BuildCallback(Relation index, ItemPointer tid, Datum *values,
			  bool *isnull, bool tupleIsAlive, void *state)
{
	IvfflatBuildState *buildstate = (IvfflatBuildState *) state;
	MemoryContext oldCtx;

	/* Skip nulls */
	if (isnull[0])
		return;

	/* Use memory context since detoast can allocate */
	oldCtx = MemoryContextSwitchTo(buildstate->tmpCtx);

	/* Add tuple to sort */
	AddTupleToSort(tid, values, buildstate);

	/* Reset memory context */
	MemoryContextSwitchTo(oldCtx);
	MemoryContextReset(buildstate->tmpCtx);
}

/*
 * Get index tuple from sort state
 */
static inline void
GetNextTuple(Tuplesortstate *sortstate, TupleDesc tupdesc, TupleTableSlot *slot, IndexTuple *itup, int *list)
{
	if (tuplesort_gettupleslot(sortstate, true, false, slot, NULL))
	{
		Datum		value;
		bool		isnull;

		*list = DatumGetInt32(slot_getattr(slot, 1, &isnull));
		value = slot_getattr(slot, 3, &isnull);

		/* Form the index tuple */
		*itup = index_form_tuple(tupdesc, &value, &isnull);
		(*itup)->t_tid = *((ItemPointer) DatumGetPointer(slot_getattr(slot, 2, &isnull)));
	}
	else
		*list = -1;
}

/*
 * Create initial entry pages
 */
static void
InsertTuples(Relation index, IvfflatBuildState * buildstate, ForkNumber forkNum)
{
	int			list;
	IndexTuple	itup = NULL;	/* silence compiler warning */
	int64		inserted = 0;

	TupleTableSlot *slot = MakeSingleTupleTableSlot(buildstate->sortdesc, &TTSOpsMinimalTuple);
	TupleDesc	tupdesc = buildstate->tupdesc;

	pgstat_progress_update_param(PROGRESS_CREATEIDX_SUBPHASE, PROGRESS_IVFFLAT_PHASE_LOAD);

	pgstat_progress_update_param(PROGRESS_CREATEIDX_TUPLES_TOTAL, buildstate->indtuples);

	GetNextTuple(buildstate->sortstate, tupdesc, slot, &itup, &list);

	for (int i = 0; i < buildstate->centers->length; i++)
	{
		Buffer		buf;
		Page		page;
		GenericXLogState *state;
		BlockNumber startPage;
		BlockNumber insertPage;

		/* Can take a while, so ensure we can interrupt */
		/* Needs to be called when no buffer locks are held */
		CHECK_FOR_INTERRUPTS();

		buf = IvfflatNewBuffer(index, forkNum);
		IvfflatInitRegisterPage(index, &buf, &page, &state);

		startPage = BufferGetBlockNumber(buf);

		/* Get all tuples for list */
		while (list == i)
		{
			/* Check for free space */
			Size		itemsz = MAXALIGN(IndexTupleSize(itup));

			if (PageGetFreeSpace(page) < itemsz)
				IvfflatAppendPage(index, &buf, &page, &state, forkNum);

			/* Add the item */
			if (PageAddItem(page, (Item) itup, itemsz, InvalidOffsetNumber, false, false) == InvalidOffsetNumber)
				elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));

			pfree(itup);

			pgstat_progress_update_param(PROGRESS_CREATEIDX_TUPLES_DONE, ++inserted);

			GetNextTuple(buildstate->sortstate, tupdesc, slot, &itup, &list);
		}

		insertPage = BufferGetBlockNumber(buf);

		IvfflatCommitBuffer(buf, state);

		/* Set the start and insert pages */
		IvfflatUpdateList(index, buildstate->listInfo[i], insertPage, InvalidBlockNumber, startPage, forkNum);
	}
}

/*
 * Initialize the build state
 */
static void
InitBuildState(IvfflatBuildState * buildstate, Relation heap, Relation index, IndexInfo *indexInfo)
{
	buildstate->heap = heap;
	buildstate->index = index;
	buildstate->indexInfo = indexInfo;
	buildstate->typeInfo = IvfflatGetTypeInfo(index);
	buildstate->tupdesc = RelationGetDescr(index);

	buildstate->lists = IvfflatGetLists(index);
	buildstate->dimensions = TupleDescAttr(index->rd_att, 0)->atttypmod;

	/* Disallow varbit since require fixed dimensions */
	if (TupleDescAttr(index->rd_att, 0)->atttypid == VARBITOID)
		ereport(ERROR,
				(errcode(ERRCODE_FEATURE_NOT_SUPPORTED),
				 errmsg("type not supported for ivfflat index")));

	/* Require column to have dimensions to be indexed */
	if (buildstate->dimensions < 0)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("column does not have dimensions")));

	if (buildstate->dimensions > buildstate->typeInfo->maxDimensions)
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("column cannot have more than %d dimensions for ivfflat index", buildstate->typeInfo->maxDimensions)));

	buildstate->reltuples = 0;
	buildstate->indtuples = 0;

	/* Get support functions */
	buildstate->procinfo = index_getprocinfo(index, 1, IVFFLAT_DISTANCE_PROC);
	buildstate->normprocinfo = IvfflatOptionalProcInfo(index, IVFFLAT_NORM_PROC);
	buildstate->kmeansnormprocinfo = IvfflatOptionalProcInfo(index, IVFFLAT_KMEANS_NORM_PROC);
	buildstate->collation = index->rd_indcollation[0];

	/* Require more than one dimension for spherical k-means */
	if (buildstate->kmeansnormprocinfo != NULL && buildstate->dimensions == 1)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("dimensions must be greater than one for this opclass")));

	/* Create tuple description for sorting */
	buildstate->sortdesc = CreateTemplateTupleDesc(3);
	TupleDescInitEntry(buildstate->sortdesc, (AttrNumber) 1, "list", INT4OID, -1, 0);
	TupleDescInitEntry(buildstate->sortdesc, (AttrNumber) 2, "tid", TIDOID, -1, 0);
	TupleDescInitEntry(buildstate->sortdesc, (AttrNumber) 3, "vector", TupleDescAttr(buildstate->tupdesc, 0)->atttypid, -1, 0);
#if PG_VERSION_NUM >= 190000
	TupleDescFinalize(buildstate->sortdesc);
#endif

	buildstate->slot = MakeSingleTupleTableSlot(buildstate->sortdesc, &TTSOpsVirtual);

	buildstate->memoryUsed = 0;
	buildstate->itemsize = buildstate->typeInfo->itemSize(buildstate->dimensions);

	/* Decide whether batch assignment uses the GPU distance computation */
	buildstate->gpuAssign = CanUseGpuAssign(buildstate);
	buildstate->batchCount = 0;
	buildstate->spool = NULL;
	buildstate->sampleBlockMap = NULL;

	/*
	 * Pre-compute the batch size once for this build (dimensions and lists
	 * are stable for the whole build; the element size selects the GEMM
	 * path and the per-element size of the sample / center matrices). If
	 * it cannot fit, fall back to the CPU path before allocating any
	 * interaction buffers.
	 */
	if (buildstate->gpuAssign &&
		!distance_gpu_configure(buildstate->dimensions, buildstate->lists,
								buildstate->typeInfo->elemSize))
		buildstate->gpuAssign = false;

	buildstate->memoryUsed = add_size(buildstate->memoryUsed, VECTOR_ARRAY_SIZE(buildstate->lists, buildstate->itemsize));

	/* Check memory requirements, including CPU <-> GPU interaction memory */
	IvfflatCheckMemoryUsage(buildstate->memoryUsed, GpuAssignMemory(buildstate));

	buildstate->centers = VectorArrayInit(buildstate->lists, buildstate->dimensions, buildstate->itemsize);

	/* Allocate CPU <-> GPU interaction buffers */
	if (buildstate->gpuAssign)
	{
		buildstate->batchTids = palloc(mul_size(ivfflat_gpu_batch_size, sizeof(ItemPointerData)));
		buildstate->batchClosest = palloc(mul_size(sizeof(int), ivfflat_gpu_batch_size));
		buildstate->batchDist = palloc(mul_size(sizeof(float), ivfflat_gpu_batch_size));

		/*
		 * Staging matrices hold native half bits for halfvec (FP16 tensor
		 * core path) and float32 for vector (FP32 path).
		 */
		if (buildstate->typeInfo->elemSize == sizeof(half))
		{
			buildstate->batchHalfs = palloc(mul_size(mul_size(ivfflat_gpu_batch_size, buildstate->dimensions), sizeof(uint16)));
			buildstate->centerHalfs = palloc(mul_size(mul_size(buildstate->lists, buildstate->dimensions), sizeof(uint16)));
		}
		else
		{
			buildstate->batchFloats = palloc(mul_size(mul_size(ivfflat_gpu_batch_size, buildstate->dimensions), sizeof(float)));
			buildstate->centerFloats = palloc(mul_size(mul_size(buildstate->lists, buildstate->dimensions), sizeof(float)));
		}
	}

	/* TODO Move allocation to page creation */
	buildstate->listInfo = palloc_array_checked(ListInfo, buildstate->lists);

	buildstate->tmpCtx = AllocSetContextCreate(CurrentMemoryContext,
											   "Ivfflat build temporary context",
											   ALLOCSET_DEFAULT_SIZES);

#ifdef IVFFLAT_KMEANS_DEBUG
	buildstate->inertia = 0;
	buildstate->listSums = palloc0_array_checked(double, buildstate->lists);
	buildstate->listCounts = palloc0_array_checked(int, buildstate->lists);
#endif

	buildstate->ivfleader = NULL;
}

/*
 * Free resources
 */
static void
FreeBuildState(IvfflatBuildState * buildstate)
{
	VectorArrayFree(buildstate->centers);
	pfree(buildstate->listInfo);

	/* Bucket spool (normally freed after LoadFromSpool already) */
	if (buildstate->spool != NULL)
	{
		SpoolFree(buildstate->spool);
		buildstate->spool = NULL;
	}

	if (buildstate->gpuAssign)
	{
		pfree(buildstate->batchTids);
		pfree(buildstate->batchClosest);
		pfree(buildstate->batchDist);
		if (buildstate->typeInfo->elemSize == sizeof(half))
		{
			pfree(buildstate->batchHalfs);
			pfree(buildstate->centerHalfs);
		}
		else
		{
			pfree(buildstate->batchFloats);
			pfree(buildstate->centerFloats);
		}
	}

#ifdef IVFFLAT_KMEANS_DEBUG
	pfree(buildstate->listSums);
	pfree(buildstate->listCounts);
#endif

	MemoryContextDelete(buildstate->tmpCtx);
}

/*
 * Compute centers
 */
static void
ComputeCenters(IvfflatBuildState * buildstate)
{
	int			numSamples;

	pgstat_progress_update_param(PROGRESS_CREATEIDX_SUBPHASE, PROGRESS_IVFFLAT_PHASE_KMEANS);

	/* Skip samples for unlogged table */
	if (buildstate->heap == NULL)
		numSamples = 1;
	else
	{
		int64		maxTuples = (int64) RelationGetNumberOfBlocks(buildstate->heap) * MaxHeapTuplesPerPage;

		/* Target 50 samples per list, with at least 10000 samples */
		/* The number of samples has a large effect on index build time */
		numSamples = buildstate->lists * 50;
		if (numSamples < 10000)
			numSamples = 10000;

		/* Save memory since will not have more than max tuples */
		numSamples = Max(Min(numSamples, maxTuples), 1);
	}

	/* Sample rows */
	buildstate->memoryUsed = add_size(buildstate->memoryUsed, VECTOR_ARRAY_SIZE(numSamples, buildstate->itemsize));
	IvfflatCheckMemoryUsage(buildstate->memoryUsed, GpuAssignMemory(buildstate));
	buildstate->samples = VectorArrayInit(numSamples, buildstate->dimensions, buildstate->itemsize);
	if (buildstate->heap != NULL)
	{
		IvfflatBench("sample rows", SampleRows(buildstate));

		if (buildstate->samples->length < buildstate->lists)
		{
			ereport(NOTICE,
					(errmsg("ivfflat index created with little data"),
					 errdetail("This will cause low recall."),
					 errhint("Drop the index until the table has more data.")));
		}
	}

	/* Calculate centers */
	IvfflatBench("k-means", IvfflatKmeans(buildstate->index, buildstate->samples, buildstate->centers, buildstate->typeInfo, buildstate->memoryUsed));

	/* Free samples before we allocate more memory */
	VectorArrayFree(buildstate->samples);
}

/*
 * Create the metapage
 */
static void
CreateMetaPage(Relation index, int dimensions, int lists, ForkNumber forkNum)
{
	Buffer		buf;
	Page		page;
	GenericXLogState *state;
	IvfflatMetaPage metap;

	buf = IvfflatNewBuffer(index, forkNum);
	IvfflatInitRegisterPage(index, &buf, &page, &state);

	/* Set metapage data */
	metap = IvfflatPageGetMeta(page);
	metap->magicNumber = IVFFLAT_MAGIC_NUMBER;
	metap->version = IVFFLAT_VERSION;
	metap->dimensions = dimensions;
	metap->lists = lists;
	((PageHeader) page)->pd_lower =
		((char *) metap + sizeof(IvfflatMetaPageData)) - (char *) page;

	IvfflatCommitBuffer(buf, state);
}

/*
 * Create list pages
 */
static void
CreateListPages(Relation index, VectorArray centers, int lists,
				ForkNumber forkNum, ListInfo * *listInfo)
{
	Buffer		buf;
	Page		page;
	GenericXLogState *state;
	Size		listSize;
	IvfflatList list;

	listSize = MAXALIGN(IVFFLAT_LIST_SIZE(centers->itemsize));
	list = palloc0(listSize);

	buf = IvfflatNewBuffer(index, forkNum);
	IvfflatInitRegisterPage(index, &buf, &page, &state);

	for (int i = 0; i < lists; i++)
	{
		OffsetNumber offno;

		/* Zero memory for each list */
		memset(list, 0, listSize);

		/* Load list */
		list->startPage = InvalidBlockNumber;
		list->insertPage = InvalidBlockNumber;
		memcpy(&list->center, VectorArrayGet(centers, i), VARSIZE_ANY(VectorArrayGet(centers, i)));

		/* Ensure free space */
		if (PageGetFreeSpace(page) < listSize)
			IvfflatAppendPage(index, &buf, &page, &state, forkNum);

		/* Add the item */
		offno = PageAddItem(page, (Item) list, listSize, InvalidOffsetNumber, false, false);
		if (offno == InvalidOffsetNumber)
			elog(ERROR, "failed to add index item to \"%s\"", RelationGetRelationName(index));

		/* Save location info */
		(*listInfo)[i].blkno = BufferGetBlockNumber(buf);
		(*listInfo)[i].offno = offno;
	}

	IvfflatCommitBuffer(buf, state);

	pfree(list);
}

#ifdef IVFFLAT_KMEANS_DEBUG
/*
 * Print k-means metrics
 */
static void
PrintKmeansMetrics(IvfflatBuildState * buildstate)
{
	elog(INFO, "inertia: %.3e", buildstate->inertia);

	/* Calculate Davies-Bouldin index */
	if (buildstate->lists > 1 && !buildstate->ivfleader)
	{
		double		db = 0.0;

		/* Calculate average distance */
		for (int i = 0; i < buildstate->lists; i++)
		{
			if (buildstate->listCounts[i] > 0)
				buildstate->listSums[i] /= buildstate->listCounts[i];
		}

		for (int i = 0; i < buildstate->lists; i++)
		{
			double		max = 0.0;
			double		distance;

			for (int j = 0; j < buildstate->lists; j++)
			{
				if (j == i)
					continue;

				distance = DatumGetFloat8(FunctionCall2Coll(buildstate->procinfo, buildstate->collation, PointerGetDatum(VectorArrayGet(buildstate->centers, i)), PointerGetDatum(VectorArrayGet(buildstate->centers, j))));
				distance = (buildstate->listSums[i] + buildstate->listSums[j]) / distance;

				if (distance > max)
					max = distance;
			}
			db += max;
		}
		db /= buildstate->lists;
		elog(INFO, "davies-bouldin: %.3f", db);
	}
}
#endif

/*
 * Initialize build sort state
 */
static Tuplesortstate *
InitBuildSortState(TupleDesc tupdesc, int memory, SortCoordinate coordinate)
{
	AttrNumber	attNums[] = {1};
	Oid			sortOperators[] = {Int4LessOperator};
	Oid			sortCollations[] = {InvalidOid};
	bool		nullsFirstFlags[] = {false};

	return tuplesort_begin_heap(tupdesc, 1, attNums, sortOperators, sortCollations, nullsFirstFlags, memory, coordinate, false);
}

/*
 * Within leader, wait for end of heap scan
 */
static double
ParallelHeapScan(IvfflatBuildState * buildstate)
{
	IvfflatShared *ivfshared = buildstate->ivfleader->ivfshared;
	int			nparticipanttuplesorts;
	double		reltuples;

	nparticipanttuplesorts = buildstate->ivfleader->nparticipanttuplesorts;
	for (;;)
	{
		SpinLockAcquire(&ivfshared->mutex);
		if (ivfshared->nparticipantsdone == nparticipanttuplesorts)
		{
			buildstate->indtuples = ivfshared->indtuples;
			reltuples = ivfshared->reltuples;
#ifdef IVFFLAT_KMEANS_DEBUG
			buildstate->inertia = ivfshared->inertia;
#endif
			SpinLockRelease(&ivfshared->mutex);
			break;
		}
		SpinLockRelease(&ivfshared->mutex);

		ConditionVariableSleep(&ivfshared->workersdonecv,
							   WAIT_EVENT_PARALLEL_CREATE_INDEX_SCAN);
	}

	ConditionVariableCancelSleep();

	return reltuples;
}

/*
 * Perform a worker's portion of a parallel sort
 */
static void
IvfflatParallelScanAndSort(IvfflatSpool * ivfspool, IvfflatShared * ivfshared, Sharedsort *sharedsort, char *ivfcenters, int sortmem, bool progress)
{
	SortCoordinate coordinate;
	IvfflatBuildState buildstate;
	TableScanDesc scan;
	double		reltuples;
	IndexInfo  *indexInfo;

	/* Initialize local tuplesort coordination state */
	coordinate = palloc0_object(SortCoordinateData);
	coordinate->isWorker = true;
	coordinate->nParticipants = -1;
	coordinate->sharedsort = sharedsort;

	/* Join parallel scan */
	indexInfo = BuildIndexInfo(ivfspool->index);
	indexInfo->ii_Concurrent = ivfshared->isconcurrent;
	InitBuildState(&buildstate, ivfspool->heap, ivfspool->index, indexInfo);
	memcpy(buildstate.centers->items, ivfcenters, mul_size(buildstate.centers->itemsize, buildstate.centers->maxlen));
	buildstate.centers->length = buildstate.centers->maxlen;
	ivfspool->sortstate = InitBuildSortState(buildstate.sortdesc, sortmem, coordinate);
	buildstate.sortstate = ivfspool->sortstate;
	if (buildstate.gpuAssign)
		LoadCenterMatrix(&buildstate);
	scan = table_beginscan_parallel(ivfspool->heap,
									ParallelTableScanFromIvfflatShared(ivfshared)
#if PG_VERSION_NUM >= 190000
									,SO_NONE
#endif
		);
	reltuples = table_index_build_scan(ivfspool->heap, ivfspool->index, indexInfo,
									   true, progress, BuildCallback,
									   (void *) &buildstate, scan);

	/* Flush any tuples buffered for GPU batch assignment */
	if (buildstate.gpuAssign)
		FlushBatch(&buildstate);

	/* Execute this worker's part of the sort */
	tuplesort_performsort(ivfspool->sortstate);

	/* Record statistics */
	SpinLockAcquire(&ivfshared->mutex);
	ivfshared->nparticipantsdone++;
	ivfshared->reltuples += reltuples;
	ivfshared->indtuples += buildstate.indtuples;
#ifdef IVFFLAT_KMEANS_DEBUG
	ivfshared->inertia += buildstate.inertia;
#endif
	SpinLockRelease(&ivfshared->mutex);

	/* Log statistics */
	if (progress)
		ereport(DEBUG1, (errmsg("leader processed " INT64_FORMAT " tuples", (int64) reltuples)));
	else
		ereport(DEBUG1, (errmsg("worker processed " INT64_FORMAT " tuples", (int64) reltuples)));

	/* Notify leader */
	ConditionVariableSignal(&ivfshared->workersdonecv);

	/* We can end tuplesorts immediately */
	tuplesort_end(ivfspool->sortstate);

	FreeBuildState(&buildstate);
}

/*
 * Perform work within a launched parallel process
 */
void
IvfflatParallelBuildMain(dsm_segment *seg, shm_toc *toc)
{
	char	   *sharedquery;
	IvfflatSpool *ivfspool;
	IvfflatShared *ivfshared;
	Sharedsort *sharedsort;
	char	   *ivfcenters;
	Relation	heapRel;
	Relation	indexRel;
	LOCKMODE	heapLockmode;
	LOCKMODE	indexLockmode;
	int			sortmem;

	/* Set debug_query_string for individual workers first */
	sharedquery = shm_toc_lookup(toc, PARALLEL_KEY_QUERY_TEXT, true);
	debug_query_string = sharedquery;

	/* Report the query string from leader */
	pgstat_report_activity(STATE_RUNNING, debug_query_string);

	/* Look up shared state */
	ivfshared = shm_toc_lookup(toc, PARALLEL_KEY_IVFFLAT_SHARED, false);

	/* Open relations using lock modes known to be obtained by index.c */
	if (!ivfshared->isconcurrent)
	{
		heapLockmode = ShareLock;
		indexLockmode = AccessExclusiveLock;
	}
	else
	{
		heapLockmode = ShareUpdateExclusiveLock;
		indexLockmode = RowExclusiveLock;
	}

	/* Open relations within worker */
	heapRel = table_open(ivfshared->heaprelid, heapLockmode);
	indexRel = index_open(ivfshared->indexrelid, indexLockmode);

	/* Initialize worker's own spool */
	ivfspool = palloc0_object(IvfflatSpool);
	ivfspool->heap = heapRel;
	ivfspool->index = indexRel;

	/* Look up shared state private to tuplesort.c */
	sharedsort = shm_toc_lookup(toc, PARALLEL_KEY_TUPLESORT, false);
	tuplesort_attach_shared(sharedsort, seg);

	ivfcenters = shm_toc_lookup(toc, PARALLEL_KEY_IVFFLAT_CENTERS, false);

	/* Perform sorting */
	sortmem = maintenance_work_mem / ivfshared->scantuplesortstates;
	IvfflatParallelScanAndSort(ivfspool, ivfshared, sharedsort, ivfcenters, sortmem, false);

	/* Close relations within worker */
	index_close(indexRel, indexLockmode);
	table_close(heapRel, heapLockmode);
}

/*
 * End parallel build
 */
static void
IvfflatEndParallel(IvfflatLeader * ivfleader)
{
	/* Shutdown worker processes */
	WaitForParallelWorkersToFinish(ivfleader->pcxt);

	/* Free last reference to MVCC snapshot, if one was used */
	if (IsMVCCSnapshot(ivfleader->snapshot))
		UnregisterSnapshot(ivfleader->snapshot);
	DestroyParallelContext(ivfleader->pcxt);
	ExitParallelMode();
}

/*
 * Return size of shared memory required for parallel index build
 */
static Size
ParallelEstimateShared(Relation heap, Snapshot snapshot)
{
	return add_size(BUFFERALIGN(sizeof(IvfflatShared)), table_parallelscan_estimate(heap, snapshot));
}

/*
 * Within leader, participate as a parallel worker
 */
static void
IvfflatLeaderParticipateAsWorker(IvfflatBuildState * buildstate)
{
	IvfflatLeader *ivfleader = buildstate->ivfleader;
	IvfflatSpool *leaderworker;
	int			sortmem;

	/* Allocate memory and initialize private spool */
	leaderworker = palloc0_object(IvfflatSpool);
	leaderworker->heap = buildstate->heap;
	leaderworker->index = buildstate->index;

	/* Perform work common to all participants */
	sortmem = maintenance_work_mem / ivfleader->nparticipanttuplesorts;
	IvfflatParallelScanAndSort(leaderworker, ivfleader->ivfshared,
							   ivfleader->sharedsort, ivfleader->ivfcenters,
							   sortmem, true);
}

/*
 * Begin parallel build
 */
static void
IvfflatBeginParallel(IvfflatBuildState * buildstate, bool isconcurrent, int request)
{
	ParallelContext *pcxt;
	int			scantuplesortstates;
	Snapshot	snapshot;
	Size		estivfshared;
	Size		estsort;
	Size		estcenters;
	IvfflatShared *ivfshared;
	Sharedsort *sharedsort;
	char	   *ivfcenters;
	IvfflatLeader *ivfleader = palloc0_object(IvfflatLeader);
	bool		leaderparticipates = true;
	Size		querylen;

#ifdef DISABLE_LEADER_PARTICIPATION
	leaderparticipates = false;
#endif

	/* Enter parallel mode and create context */
	EnterParallelMode();
	Assert(request > 0);
	pcxt = CreateParallelContext("vector", "IvfflatParallelBuildMain", request);

	scantuplesortstates = leaderparticipates ? request + 1 : request;

	/* Get snapshot for table scan */
	if (!isconcurrent)
		snapshot = SnapshotAny;
	else
		snapshot = RegisterSnapshot(GetTransactionSnapshot());

	/* Estimate size of workspaces */
	estivfshared = ParallelEstimateShared(buildstate->heap, snapshot);
	shm_toc_estimate_chunk(&pcxt->estimator, estivfshared);
	estsort = tuplesort_estimate_shared(scantuplesortstates);
	shm_toc_estimate_chunk(&pcxt->estimator, estsort);
	estcenters = mul_size(buildstate->centers->itemsize, buildstate->centers->maxlen);
	shm_toc_estimate_chunk(&pcxt->estimator, estcenters);
	shm_toc_estimate_keys(&pcxt->estimator, 3);

	/* Finally, estimate PARALLEL_KEY_QUERY_TEXT space */
	if (debug_query_string)
	{
		querylen = strlen(debug_query_string);
		shm_toc_estimate_chunk(&pcxt->estimator, querylen + 1);
		shm_toc_estimate_keys(&pcxt->estimator, 1);
	}
	else
		querylen = 0;			/* keep compiler quiet */

	/* Everyone's had a chance to ask for space, so now create the DSM */
	InitializeParallelDSM(pcxt);

	/* If no DSM segment was available, back out (do serial build) */
	if (pcxt->seg == NULL)
	{
		if (IsMVCCSnapshot(snapshot))
			UnregisterSnapshot(snapshot);
		DestroyParallelContext(pcxt);
		ExitParallelMode();
		return;
	}

	/* Store shared build state, for which we reserved space */
	ivfshared = (IvfflatShared *) shm_toc_allocate(pcxt->toc, estivfshared);
	/* Initialize immutable state */
	ivfshared->heaprelid = RelationGetRelid(buildstate->heap);
	ivfshared->indexrelid = RelationGetRelid(buildstate->index);
	ivfshared->isconcurrent = isconcurrent;
	ivfshared->scantuplesortstates = scantuplesortstates;
	ConditionVariableInit(&ivfshared->workersdonecv);
	SpinLockInit(&ivfshared->mutex);
	/* Initialize mutable state */
	ivfshared->nparticipantsdone = 0;
	ivfshared->reltuples = 0;
	ivfshared->indtuples = 0;
#ifdef IVFFLAT_KMEANS_DEBUG
	ivfshared->inertia = 0;
#endif
	table_parallelscan_initialize(buildstate->heap,
								  ParallelTableScanFromIvfflatShared(ivfshared),
								  snapshot);

	/* Store shared tuplesort-private state, for which we reserved space */
	sharedsort = (Sharedsort *) shm_toc_allocate(pcxt->toc, estsort);
	tuplesort_initialize_shared(sharedsort, scantuplesortstates,
								pcxt->seg);

	ivfcenters = shm_toc_allocate(pcxt->toc, estcenters);
	memcpy(ivfcenters, buildstate->centers->items, estcenters);

	shm_toc_insert(pcxt->toc, PARALLEL_KEY_IVFFLAT_SHARED, ivfshared);
	shm_toc_insert(pcxt->toc, PARALLEL_KEY_TUPLESORT, sharedsort);
	shm_toc_insert(pcxt->toc, PARALLEL_KEY_IVFFLAT_CENTERS, ivfcenters);

	/* Store query string for workers */
	if (debug_query_string)
	{
		char	   *sharedquery;

		sharedquery = (char *) shm_toc_allocate(pcxt->toc, querylen + 1);
		memcpy(sharedquery, debug_query_string, querylen + 1);
		shm_toc_insert(pcxt->toc, PARALLEL_KEY_QUERY_TEXT, sharedquery);
	}

	/* Launch workers, saving status for leader/caller */
	LaunchParallelWorkers(pcxt);
	ivfleader->pcxt = pcxt;
	ivfleader->nparticipanttuplesorts = pcxt->nworkers_launched;
	if (leaderparticipates)
		ivfleader->nparticipanttuplesorts++;
	ivfleader->ivfshared = ivfshared;
	ivfleader->sharedsort = sharedsort;
	ivfleader->snapshot = snapshot;
	ivfleader->ivfcenters = ivfcenters;

	/* If no workers were successfully launched, back out (do serial build) */
	if (pcxt->nworkers_launched == 0)
	{
		IvfflatEndParallel(ivfleader);
		return;
	}

	/* Log participants */
	ereport(DEBUG1, (errmsg("using %d parallel workers", pcxt->nworkers_launched)));

	/* Save leader state now that it's clear build will be parallel */
	buildstate->ivfleader = ivfleader;

	/* Join heap scan ourselves */
	if (leaderparticipates)
		IvfflatLeaderParticipateAsWorker(buildstate);

	/* Wait for all launched workers */
	WaitForParallelWorkersToAttach(pcxt);
}

/*
 * Scan table for tuples to index
 */
static void
AssignTuples(IvfflatBuildState * buildstate)
{
	int			parallel_workers = 0;
	SortCoordinate coordinate = NULL;

	pgstat_progress_update_param(PROGRESS_CREATEIDX_SUBPHASE, PROGRESS_IVFFLAT_PHASE_ASSIGN);

	/* Calculate parallel workers */
	if (buildstate->heap != NULL)
		parallel_workers = plan_create_index_workers(RelationGetRelid(buildstate->heap), RelationGetRelid(buildstate->index));

	/*
	 * With a single GPU, a serial build is faster: the workers each drive
	 * their own CUDA context and the parallel shared merge sort, while the
	 * serial path keeps the GPU batches on one context and loads the entry
	 * pages directly from the bucket spool. Only parallelize GPU builds
	 * when multiple devices can share the batch assignment.
	 */
	if (buildstate->gpuAssign && distance_gpu_device_count() <= 1)
		parallel_workers = 0;

	/* Attempt to launch parallel worker scan when required */
	if (parallel_workers > 0)
		IvfflatBeginParallel(buildstate, buildstate->indexInfo->ii_Concurrent, parallel_workers);

	/* Set up coordination state if at least one worker launched */
	if (buildstate->ivfleader)
	{
		coordinate = palloc0_object(SortCoordinateData);
		coordinate->isWorker = false;
		coordinate->nParticipants = buildstate->ivfleader->nparticipanttuplesorts;
		coordinate->sharedsort = buildstate->ivfleader->sharedsort;
	}

	/*
	 * Serial GPU builds spool the entries into list buckets instead of a
	 * tuplesort (parallel builds keep the shared merge sort; non-GPU
	 * serial builds keep the original sort).
	 */
	if (coordinate == NULL && buildstate->gpuAssign && buildstate->heap != NULL)
		buildstate->spool = SpoolCreate(buildstate);
	else
		buildstate->sortstate = InitBuildSortState(buildstate->sortdesc, maintenance_work_mem, coordinate);

	/* Add tuples to sort */
	if (buildstate->heap != NULL)
	{
		if (buildstate->gpuAssign)
			LoadCenterMatrix(buildstate);

		if (buildstate->ivfleader)
			buildstate->reltuples = ParallelHeapScan(buildstate);
		else
			buildstate->reltuples = table_index_build_scan(buildstate->heap, buildstate->index, buildstate->indexInfo,
														   true, true, BuildCallback, (void *) buildstate, NULL);

		/* Flush any tuples buffered for GPU batch assignment */
		if (buildstate->gpuAssign)
			FlushBatch(buildstate);

#ifdef IVFFLAT_KMEANS_DEBUG
		PrintKmeansMetrics(buildstate);
#endif
	}
}

/*
 * Create entry pages
 */
static void
CreateEntryPages(IvfflatBuildState * buildstate, ForkNumber forkNum)
{
	/* Assign */
	IvfflatBench("assign tuples", AssignTuples(buildstate));

	if (buildstate->spool != NULL)
	{
		/* Load entry pages directly from the bucket spool */
		IvfflatBench("load tuples", LoadFromSpool(buildstate, forkNum));

		SpoolFree(buildstate->spool);
		buildstate->spool = NULL;
	}
	else
	{
		/* Sort */
		IvfflatBench("sort tuples", tuplesort_performsort(buildstate->sortstate));

		/* Load */
		IvfflatBench("load tuples", InsertTuples(buildstate->index, buildstate, forkNum));

		/* End sort */
		tuplesort_end(buildstate->sortstate);
	}

	/* End parallel build */
	if (buildstate->ivfleader)
		IvfflatEndParallel(buildstate->ivfleader);
}

/*
 * Build the index
 */
static void
BuildIndex(Relation heap, Relation index, IndexInfo *indexInfo,
		   IvfflatBuildState * buildstate, ForkNumber forkNum)
{
	InitBuildState(buildstate, heap, index, indexInfo);

	ComputeCenters(buildstate);

	/* Create pages */
	CreateMetaPage(index, buildstate->dimensions, buildstate->lists, forkNum);
	CreateListPages(index, buildstate->centers, buildstate->lists, forkNum, &buildstate->listInfo);
	CreateEntryPages(buildstate, forkNum);

	/* Write WAL for initialization fork since GenericXLog functions do not */
	if (forkNum == INIT_FORKNUM)
		log_newpage_range(index, forkNum, 0, RelationGetNumberOfBlocksInFork(index, forkNum), true);

	FreeBuildState(buildstate);
}

/*
 * Build the index for a logged table
 */
IndexBuildResult *
ivfflatbuild(Relation heap, Relation index, IndexInfo *indexInfo)
{
	IndexBuildResult *result;
	IvfflatBuildState buildstate;

#ifdef IVFFLAT_BENCH
	SeedRandom(42);
#endif

	BuildIndex(heap, index, indexInfo, &buildstate, MAIN_FORKNUM);

	result = palloc_object(IndexBuildResult);
	result->heap_tuples = buildstate.reltuples;
	result->index_tuples = buildstate.indtuples;

	return result;
}

/*
 * Build the index for an unlogged table
 */
void
ivfflatbuildempty(Relation index)
{
	IndexInfo  *indexInfo = BuildIndexInfo(index);
	IvfflatBuildState buildstate;

	BuildIndex(NULL, index, indexInfo, &buildstate, INIT_FORKNUM);
}
