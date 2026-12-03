// C API for PP-DocLayoutV3 / V4 ggml inference.
#ifndef PPDOCLAYOUT_H
#define PPDOCLAYOUT_H

#include <stdint.h>

#if defined(_WIN32)
#  if defined(PPDL_BUILD)
#    define PPDL_API __declspec(dllexport)
#  else
#    define PPDL_API __declspec(dllimport)
#  endif
#else
#  define PPDL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define PPDL_IMG_SIZE   800  /* fixed input resolution (square)         */
#define PPDL_NUM_DETS   300  /* max rows in every result                */
#define PPDL_DET_FIELDS 7    /* V3: label,score,x1,y1,x2,y2,order        */
#define PPDL_V4_DET_FIELDS 11 /* V4: label,score,x1,y1,x2,y2,x3,y3,x4,y4,order */
#define PPDL_MASK_HW    200  /* per-detection mask is 200x200 (V3 only) */

#define PPDL_BACKEND_CPU  0
#define PPDL_BACKEND_CUDA 1

typedef struct ppdl_ctx ppdl_ctx;

/* Pointers stay valid until the next ppdl_infer or ppdl_free on the same ctx. */
typedef struct {
    const float   * dets;      /* rows of `det_fields` floats
                                  V3: [label,score,x1,y1,x2,y2,order], V3 order is
                                      score-descending top-300
                                  V4: [label,score,x1,y1,x2,y2,x3,y3,x4,y4,order],
                                      V4 rows are filtered and sorted by read order */
    int32_t         num_dets;  /* number of valid rows (<= PPDL_NUM_DETS) */
    const int32_t * masks;     /* V3 only; NULL for V4 */
    double          infer_ms;  /* graph compute + postprocess time */
    double          graph_ms;  /* graph compute only */
    int32_t         version;   /* 3 or 4 */
    int32_t         det_fields;/* PPDL_DET_FIELDS or PPDL_V4_DET_FIELDS */
    const float   * warp;      /* V4 only: [angle, confidence, shear, kx, ky] */
} ppdl_result;

/* Load model and build the compute graph. Returns NULL on failure
   (details on stderr). backend: PPDL_BACKEND_CPU or PPDL_BACKEND_CUDA. */
PPDL_API ppdl_ctx * ppdl_init(const char * model_path, int backend);

/* Same, with intermediate-tensor dumping enabled (see ppdl_dump). */
PPDL_API ppdl_ctx * ppdl_init_ex(const char * model_path, int backend, int enable_dumps);

/* Run inference. image_chw: float32 CHW 3x800x800, RGB, /255-normalized.
   ori_h/ori_w: original image size for box coordinate restore.
   Returns 0 on success. */
PPDL_API int ppdl_infer(ppdl_ctx * ctx, const float * image_chw,
                        int ori_h, int ori_w, ppdl_result * result);

/* Same as ppdl_infer, with a score threshold used by the V4 postprocess
   (V3 ignores it and keeps its historical behaviour). */
PPDL_API int ppdl_infer_ex(ppdl_ctx * ctx, const float * image_chw,
                           int ori_h, int ori_w, float score_threshold,
                           ppdl_result * result);

/* Write intermediate tensors of the last infer to dir (requires
   ppdl_init_ex with enable_dumps). Returns 0 on success. */
PPDL_API int ppdl_dump(ppdl_ctx * ctx, const char * dir);

/* Write raw graph outputs of the last infer with path prefix:
   <pfx>logits.bin (300x25 f32), <pfx>boxes.bin (300x4 sigmoid cxcywh f32),
   <pfx>order.bin (300x300 f32, [j + 300*i] = k_i . q_j), <pfx>sel.bin (300 i32,
   flat q*25+c indices chosen by postprocess, rank order). Returns 0 on success. */
PPDL_API int ppdl_dump_raw(ppdl_ctx * ctx, const char * pfx);

PPDL_API void ppdl_free(ppdl_ctx * ctx);

#ifdef __cplusplus
}
#endif

#endif /* PPDOCLAYOUT_H */
