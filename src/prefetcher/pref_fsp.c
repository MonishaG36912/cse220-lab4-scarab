/* Fractional-Stride PC prefetcher (FSP)
 *
 * A PC-indexed stride prefetcher for the CSE220 prefetching championship.
 *
 * The prefetcher interface only exposes line-aligned addresses, so a load whose
 * byte stride is not a multiple of 64B (e.g. gcc_r_3's +40B, mcf_r's +72B and
 * -216B structure walks) produces an unstable sequence of line deltas
 * (+1,+1,+2,+1,... or -3,-4,-3,-3,...). A conventional PC-stride prefetcher keeps
 * retraining on such loads. FSP instead learns the *average* line delta per
 * access as a fixed-point number (1/16-line resolution, EMA with alpha = 1/4) and
 * accepts an observed delta as "on stride" when it is within one line (+12.5%) of
 * the estimate. Sub-line strides average below one line per access, so FSP
 * walks consecutive lines for them; super-line strides are followed by stepping a
 * fixed-point frontier, so only the lines that will actually be touched are
 * fetched.
 *
 * Per entry: a prefetch frontier that runs LOOKAHEAD accesses (clamped to
 * [MIN_DIST, MAX_DIST] lines) ahead of the PC's current position, advanced at most
 * DEGREE lines per trigger. Training uses every demand access the attached cache
 * level sees: miss, hit and first hit on a prefetched line (otherwise training
 * would stop exactly when the prefetches start to work). Entries are allocated
 * on misses / prefetch hits only, so loads that always hit do not thrash the table.
 *
 * Per-PC accuracy filter (pref_fsp_acc_filter, on in the final design): each entry
 * counts its issued prefetches and the PC's first demand hits on prefetched lines;
 * every 64 issues, a PC below pref_fsp_acc_thresh % accuracy is throttled to one
 * prefetch per trigger at the minimum distance, then both counters are halved.
 *
 * Experimental options, off in the final design (they did not help, see the Part C
 * report): pref_fsp_adapt_la (grow the lookahead on late prefetches) and
 * pref_fsp_lowacc_mode 1/2 (demote low-accuracy prefetches to the MLC / drop them).
 *
 * Storage (default 64 sets x 4 ways = 256 entries), per entry:
 *   valid 1 + tag 16 + last_line 46 + stride 16 + conf 3 + front_valid 1
 *   + front 50 + last_pf 46 + lru 2 + issued 7 + useful 6 + lowacc 1 = 195 bits
 *   => 256 * 195 bits = 6.1 KB per instance (the experimental options would add
 *   la 6 + calm 6 + samp 3 = 15 bits/entry, 0.5 KB).
 */

#include "prefetcher/pref_fsp.h"

#include "globals/assert.h"
#include "globals/global_defs.h"
#include "globals/global_types.h"
#include "globals/global_vars.h"
#include "globals/utils.h"

#include "debug/debug.param.h"
#include "debug/debug_macros.h"
#include "debug/debug_print.h"

#include "core.param.h"
#include "general.param.h"
#include "memory/memory.param.h"
#include "prefetcher/pref.param.h"
#include "prefetcher/pref_fsp.param.h"

#include "prefetcher/pref_common.h"

#include "statistics.h"

#define FSP_FRAC 4 /* fixed-point fraction bits */
#define FSP_ONE (1 << FSP_FRAC)
#define FSP_CONF_MAX 7

static Pref_Fsp* fsp_dcache = NULL; /* trained by L1D accesses */
static Pref_Fsp* fsp_umlc = NULL;   /* trained by MLC accesses */

static Pref_Fsp* fsp_new(HWP* hwp, Pref_Train_Level lvl) {
  Pref_Fsp* p = (Pref_Fsp*)calloc(NUM_CORES, sizeof(Pref_Fsp));
  for (uns i = 0; i < NUM_CORES; i++) {
    p[i].hwp_info = hwp->hwp_info;
    p[i].type = pref_hwp_instance_dest(hwp, lvl);
    p[i].table = (Fsp_Entry*)calloc(PREF_FSP_SETS * PREF_FSP_WAYS, sizeof(Fsp_Entry));
  }
  return p;
}

void pref_fsp_init(HWP* hwp) {
  if (!pref_hwp_enabled(hwp))
    return;
  hwp->hwp_info->enabled = TRUE;
  ASSERTM(0, PREF_FSP_WAYS <= 4, "pref_fsp_ways must be <= 4 (2-bit LRU)\n");
  if (pref_hwp_instance_enabled(hwp, PREF_TRAIN_LEVEL_DCACHE))
    fsp_dcache = fsp_new(hwp, PREF_TRAIN_LEVEL_DCACHE);
  if (pref_hwp_instance_enabled(hwp, PREF_TRAIN_LEVEL_UMLC))
    fsp_umlc = fsp_new(hwp, PREF_TRAIN_LEVEL_UMLC);
}

static inline uns fsp_set(Addr pc) {
  return (uns)((pc ^ (pc >> 7) ^ (pc >> 17)) % PREF_FSP_SETS);
}

static inline uns16 fsp_tag(Addr pc) {
  return (uns16)((pc >> 2) ^ (pc >> 18) ^ (pc >> 34));
}

static void fsp_touch(Fsp_Entry* set, uns way) {
  for (uns w = 0; w < PREF_FSP_WAYS; w++)
    if (set[w].valid && set[w].lru < set[way].lru)
      set[w].lru++;
  set[way].lru = 0;
}

static Fsp_Entry* fsp_lookup(Pref_Fsp* p, Addr pc, Flag alloc, Flag* new_entry) {
  Fsp_Entry* set = &p->table[fsp_set(pc) * PREF_FSP_WAYS];
  uns16 tag = fsp_tag(pc);
  *new_entry = FALSE;
  for (uns w = 0; w < PREF_FSP_WAYS; w++) {
    if (set[w].valid && set[w].tag == tag) {
      fsp_touch(set, w);
      return &set[w];
    }
  }
  if (!alloc)
    return NULL;
  uns victim = 0;
  for (uns w = 0; w < PREF_FSP_WAYS; w++) {
    if (!set[w].valid) {
      victim = w;
      break;
    }
    if (set[w].lru > set[victim].lru)
      victim = w;
  }
  memset(&set[victim], 0, sizeof(Fsp_Entry));
  set[victim].valid = TRUE;
  set[victim].tag = tag;
  set[victim].lru = PREF_FSP_WAYS - 1;
  fsp_touch(set, victim);
  *new_entry = TRUE;
  return &set[victim];
}

typedef enum { FSP_HIT, FSP_MISS, FSP_PREF_HIT } Fsp_Access;

static void fsp_train(Pref_Fsp* p, uns8 proc_id, Addr line_addr, Addr pc, Fsp_Access kind) {
  if (!p || pc == 0)
    return;
  Addr line = line_addr >> LOG2(DCACHE_LINE_SIZE);
  Flag new_entry;
  Fsp_Entry* e = fsp_lookup(p, pc, kind != FSP_HIT || PREF_FSP_ALLOC_ON_HIT, &new_entry);
  if (!e)
    return;
  if (new_entry) {
    e->last_line = line;
    e->la = PREF_FSP_LOOKAHEAD;
    return;
  }

  int64 delta = (int64)line - (int64)e->last_line;

  /* feedback, using the state left by the previous access */
  if (PREF_FSP_ACC_FILTER && kind == FSP_PREF_HIT && e->useful < 63)
    e->useful++;
  if (PREF_FSP_ADAPT_LA && e->front_valid && e->stride) {
    int64 sdir = e->stride > 0 ? 1 : -1;
    int64 pos = ((int64)line << FSP_FRAC) + FSP_ONE / 2;
    /* a demand miss on a line between the previous position and the frontier was
       already prefetched by this PC: the prefetch is late (still in flight) */
    if (kind == FSP_MISS && delta * sdir > 0 && (e->front - pos) * sdir > 0 && !e->lowacc) {
      e->la = MIN2(e->la + MAX2(e->la / 2, 1), PREF_FSP_MAX_LA);
      e->calm = 0;
    } else if (++e->calm >= 64) {
      e->calm = 0;
      if (e->la > PREF_FSP_LOOKAHEAD)
        e->la = MAX2(e->la - MAX2(e->la / 4, 1), PREF_FSP_LOOKAHEAD);
    }
  }
  e->last_line = line;

  if (delta > (int64)PREF_FSP_MAX_DELTA || delta < -(int64)PREF_FSP_MAX_DELTA) {
    /* discontinuity (e.g. loop restart): lose confidence, do not pollute the EMA */
    if (e->conf)
      e->conf--;
    if (e->conf == 0) {
      e->stride = 0;
      e->front_valid = FALSE;
    }
    return;
  }

  int32 dfp = (int32)(delta * FSP_ONE);
  int32 err = dfp - e->stride;
  int32 abs_err = err < 0 ? -err : err;
  int32 abs_stride = e->stride < 0 ? -e->stride : e->stride;
  if (abs_err <= FSP_ONE + abs_stride / 8) {
    if (e->conf < FSP_CONF_MAX)
      e->conf++;
    e->stride += err / 4;
  } else if (e->conf) {
    e->conf--;
  } else {
    e->stride = dfp;
    e->front_valid = FALSE;
  }

  abs_stride = e->stride < 0 ? -e->stride : e->stride;
  if (e->conf < PREF_FSP_CONF_THRESH || abs_stride < (int32)PREF_FSP_MIN_STRIDE)
    return;

  /* issue: keep the frontier `dist` ahead of the current position */
  int64 dir = e->stride > 0 ? 1 : -1;
  int64 step = abs_stride < FSP_ONE ? FSP_ONE : abs_stride;
  uns la = PREF_FSP_ADAPT_LA ? e->la : PREF_FSP_LOOKAHEAD;
  uns degree = PREF_FSP_DEGREE;
  Flag lowacc = PREF_FSP_ACC_FILTER && e->lowacc;
  if (lowacc && PREF_FSP_LOWACC_MODE == 0) {
    la = 0; /* throttled PC: one prefetch per trigger at the minimum distance */
    degree = 1;
  }
  int64 dist = (int64)abs_stride * la;
  if (dist < (int64)PREF_FSP_MIN_DIST * FSP_ONE)
    dist = (int64)PREF_FSP_MIN_DIST * FSP_ONE;
  if (dist > (int64)PREF_FSP_MAX_DIST * FSP_ONE)
    dist = (int64)PREF_FSP_MAX_DIST * FSP_ONE;
  int64 cur = ((int64)line << FSP_FRAC) + FSP_ONE / 2;

  if (!e->front_valid || (e->front - cur) * dir <= 0 || (e->front - cur) * dir > dist + step) {
    e->front = cur + dir * step;
    e->front_valid = TRUE;
  }

  for (uns n = 0; n < degree && (e->front - cur) * dir <= dist;) {
    Addr pl = (Addr)(e->front >> FSP_FRAC);
    if (pl != e->last_pf && pl != line) {
      HWP_Type dest = p->type;
      /* low-accuracy PC (modes 1/2): only every 8th prefetch goes to this level, as a
         probe that keeps the accuracy estimate alive; the rest are demoted to the MLC
         (mode 1) or dropped (mode 2) so they cannot pollute the DCACHE */
      Flag probe = TRUE;
      if (lowacc && PREF_FSP_LOWACC_MODE && p->type == PREF_TO_DCACHE)
        probe = (++e->samp & 7) == 0;
      if (!probe && PREF_FSP_LOWACC_MODE == 2) {
        e->last_pf = pl;
        n++;
        e->front += dir * step;
        continue;
      }
      if (!probe)
        dest = PREF_TO_UMLC;
      if (!pref_addto_dest_req_queue(proc_id, dest, pl, p->hwp_info->id))
        break; /* queue full: retry on the next trigger */
      e->last_pf = pl;
      n++;
      if (probe && PREF_FSP_ACC_FILTER && ++e->issued >= 64) {
        /* close the accuracy window, then halve so history decays */
        e->lowacc = (uns)e->useful * 100 < (uns)e->issued * PREF_FSP_ACC_THRESH;
        e->issued >>= 1;
        e->useful >>= 1;
      }
    }
    e->front += dir * step;
  }
}

/* L1D hooks (the dl0 dispatcher carries no proc_id) */
void pref_fsp_dl0_miss(Addr line_addr, Addr load_pc) {
  fsp_train(fsp_dcache, 0, line_addr, load_pc, FSP_MISS);
}
void pref_fsp_dl0_hit(Addr line_addr, Addr load_pc) {
  fsp_train(fsp_dcache, 0, line_addr, load_pc, FSP_HIT);
}
void pref_fsp_dl0_pref_hit(Addr line_addr, Addr load_pc) {
  fsp_train(fsp_dcache, 0, line_addr, load_pc, FSP_PREF_HIT);
}

/* MLC hooks */
void pref_fsp_umlc_miss(uns8 proc_id, Addr line_addr, Addr load_pc, uns32 global_hist) {
  if (fsp_umlc)
    fsp_train(&fsp_umlc[proc_id], proc_id, line_addr, load_pc, FSP_MISS);
}
void pref_fsp_umlc_hit(uns8 proc_id, Addr line_addr, Addr load_pc, uns32 global_hist) {
  if (fsp_umlc)
    fsp_train(&fsp_umlc[proc_id], proc_id, line_addr, load_pc, FSP_HIT);
}
void pref_fsp_umlc_pref_hit(uns8 proc_id, Addr line_addr, Addr load_pc, uns32 global_hist) {
  if (fsp_umlc)
    fsp_train(&fsp_umlc[proc_id], proc_id, line_addr, load_pc, FSP_PREF_HIT);
}
