#ifndef __PREF_FSP_H__
#define __PREF_FSP_H__

#include "pref_common.h"

/* Fractional-Stride PC prefetcher (FSP). One table entry per load PC. */
typedef struct Fsp_Entry_struct {
  Flag valid;
  uns16 tag;         // 16-bit PC tag
  Addr last_line;    // last line index touched by this PC
  int16 stride;      // average line delta per access, 1/16-line fixed point
  uns8 conf;         // 3-bit saturating confidence
  Flag front_valid;  // prefetch frontier valid
  int64 front;       // prefetch frontier, 1/16-line fixed point (line index << 4)
  Addr last_pf;      // last line prefetched (no duplicate issue)
  uns8 lru;          // 2-bit LRU age within the set
  /* feedback state (Part C) */
  uns8 la;           // 6-bit per-PC lookahead in accesses, grown on late prefetches
  uns8 calm;         // 6-bit accesses since the last late prefetch
  uns8 issued;       // 7-bit prefetches issued in the current accuracy window
  uns8 useful;       // 6-bit first demand hits on prefetched lines in the window
  Flag lowacc;       // the last window's accuracy was below the threshold
  uns8 samp;         // 3-bit probe counter for low-accuracy PCs
} Fsp_Entry;

typedef struct Pref_Fsp_struct {
  HWP_Info* hwp_info;
  HWP_Type type;  // destination
  Fsp_Entry* table;
} Pref_Fsp;

void pref_fsp_init(HWP* hwp);
void pref_fsp_dl0_miss(Addr line_addr, Addr load_pc);
void pref_fsp_dl0_hit(Addr line_addr, Addr load_pc);
void pref_fsp_dl0_pref_hit(Addr line_addr, Addr load_pc);
void pref_fsp_umlc_miss(uns8 proc_id, Addr line_addr, Addr load_pc, uns32 global_hist);
void pref_fsp_umlc_hit(uns8 proc_id, Addr line_addr, Addr load_pc, uns32 global_hist);
void pref_fsp_umlc_pref_hit(uns8 proc_id, Addr line_addr, Addr load_pc, uns32 global_hist);

#endif
