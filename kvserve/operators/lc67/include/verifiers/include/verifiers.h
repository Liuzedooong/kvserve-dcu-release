#ifndef LC_VERIFIER_H
#define LC_VERIFIER_H

enum LC_VERIFIER {NUL_VERIFIER, v_LOSSLESS, v_MAXABSREL_f32, v_MAXABSREL_f64, v_MAXABS_f32, v_MAXABS_f64, v_MAXNOA_f32, v_MAXNOA_f64, v_MAXREL_f32, v_MAXREL_f64, v_MSE_f32, v_MSE_f64, v_PASS, v_PSNR_f32, v_PSNR_f64};

#include "verifiers/LOSSLESS.h"
#include "verifiers/MAXABSREL_f32.h"
#include "verifiers/MAXABSREL_f64.h"
#include "verifiers/MAXABS_f32.h"
#include "verifiers/MAXABS_f64.h"
#include "verifiers/MAXNOA_f32.h"
#include "verifiers/MAXNOA_f64.h"
#include "verifiers/MAXREL_f32.h"
#include "verifiers/MAXREL_f64.h"
#include "verifiers/MSE_f32.h"
#include "verifiers/MSE_f64.h"
#include "verifiers/PASS.h"
#include "verifiers/PSNR_f32.h"
#include "verifiers/PSNR_f64.h"

#endif
