/**
  ******************************************************************************
  * @file    wake_word_quant.c
  * @author  AST Embedded Analytics Research Platform
  * @date    2026-01-23T03:19:34+0100
  * @brief   AI Tool Automatic Code Generator for Embedded NN computing
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  ******************************************************************************
  */


#include "wake_word_quant.h"
#include "wake_word_quant_data.h"

#include "ai_platform.h"
#include "ai_platform_interface.h"
#include "ai_math_helpers.h"

#include "core_common.h"
#include "core_convert.h"

#include "layers.h"



#undef AI_NET_OBJ_INSTANCE
#define AI_NET_OBJ_INSTANCE g_wake_word_quant
 
#undef AI_WAKE_WORD_QUANT_MODEL_SIGNATURE
#define AI_WAKE_WORD_QUANT_MODEL_SIGNATURE     "0xb3980951cee8f9c57c3e7ebaa1734a2f"

#ifndef AI_TOOLS_REVISION_ID
#define AI_TOOLS_REVISION_ID     ""
#endif

#undef AI_TOOLS_DATE_TIME
#define AI_TOOLS_DATE_TIME   "2026-01-23T03:19:34+0100"

#undef AI_TOOLS_COMPILE_TIME
#define AI_TOOLS_COMPILE_TIME    __DATE__ " " __TIME__

#undef AI_WAKE_WORD_QUANT_N_BATCHES
#define AI_WAKE_WORD_QUANT_N_BATCHES         (1)

static ai_ptr g_wake_word_quant_activations_map[1] = AI_C_ARRAY_INIT;
static ai_ptr g_wake_word_quant_weights_map[1] = AI_C_ARRAY_INIT;



/**  Array declarations section  **********************************************/
/* Array#0 */
AI_ARRAY_OBJ_DECLARE(
  serving_default_input_10_output_array, AI_ARRAY_FORMAT_S8|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 640, AI_STATIC)

/* Array#1 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_pad_before_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 680, AI_STATIC)

/* Array#2 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1024, AI_STATIC)

/* Array#3 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_2_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1024, AI_STATIC)

/* Array#4 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_3_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1024, AI_STATIC)

/* Array#5 */
AI_ARRAY_OBJ_DECLARE(
  pool_6_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 512, AI_STATIC)

/* Array#6 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_9_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 512, AI_STATIC)

/* Array#7 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_10_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1024, AI_STATIC)

/* Array#8 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_11_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1024, AI_STATIC)

/* Array#9 */
AI_ARRAY_OBJ_DECLARE(
  eltwise_12_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1024, AI_STATIC)

/* Array#10 */
AI_ARRAY_OBJ_DECLARE(
  pool_15_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 512, AI_STATIC)

/* Array#11 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_18_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 512, AI_STATIC)

/* Array#12 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_19_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 256, AI_STATIC)

/* Array#13 */
AI_ARRAY_OBJ_DECLARE(
  pool_21_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#14 */
AI_ARRAY_OBJ_DECLARE(
  gemm_22_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#15 */
AI_ARRAY_OBJ_DECLARE(
  gemm_23_output_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 3, AI_STATIC)

/* Array#16 */
AI_ARRAY_OBJ_DECLARE(
  nl_24_output_array, AI_ARRAY_FORMAT_S8|AI_FMT_FLAG_IS_IO,
  NULL, NULL, 3, AI_STATIC)

/* Array#17 */
AI_ARRAY_OBJ_DECLARE(
  sequential_batch_normalization_batchnorm_mul_4D_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#18 */
AI_ARRAY_OBJ_DECLARE(
  sequential_batch_normalization_batchnorm_sub_4D_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 32, AI_STATIC)

/* Array#19 */
AI_ARRAY_OBJ_DECLARE(
  sequential_batch_normalization_1_batchnorm_mul_4D_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#20 */
AI_ARRAY_OBJ_DECLARE(
  sequential_batch_normalization_1_batchnorm_sub_4D_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 64, AI_STATIC)

/* Array#21 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1920, AI_STATIC)

/* Array#22 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#23 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_9_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 96, AI_STATIC)

/* Array#24 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_9_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#25 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_10_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#26 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_10_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 64, AI_STATIC)

/* Array#27 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_18_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 192, AI_STATIC)

/* Array#28 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_18_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 64, AI_STATIC)

/* Array#29 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_19_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 2048, AI_STATIC)

/* Array#30 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_19_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#31 */
AI_ARRAY_OBJ_DECLARE(
  gemm_22_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1024, AI_STATIC)

/* Array#32 */
AI_ARRAY_OBJ_DECLARE(
  gemm_22_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 32, AI_STATIC)

/* Array#33 */
AI_ARRAY_OBJ_DECLARE(
  gemm_23_weights_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 96, AI_STATIC)

/* Array#34 */
AI_ARRAY_OBJ_DECLARE(
  gemm_23_bias_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 3, AI_STATIC)

/* Array#35 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_1_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 4528, AI_STATIC)

/* Array#36 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_9_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 609, AI_STATIC)

/* Array#37 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_10_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 768, AI_STATIC)

/* Array#38 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_18_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 1217, AI_STATIC)

/* Array#39 */
AI_ARRAY_OBJ_DECLARE(
  conv2d_19_scratch0_array, AI_ARRAY_FORMAT_S8,
  NULL, NULL, 576, AI_STATIC)

/* Array#40 */
AI_ARRAY_OBJ_DECLARE(
  gemm_22_scratch0_array, AI_ARRAY_FORMAT_S16,
  NULL, NULL, 32, AI_STATIC)

/* Array#41 */
AI_ARRAY_OBJ_DECLARE(
  gemm_23_scratch0_array, AI_ARRAY_FORMAT_S16,
  NULL, NULL, 32, AI_STATIC)

/* Array#42 */
AI_ARRAY_OBJ_DECLARE(
  nl_24_scratch0_array, AI_ARRAY_FORMAT_S32,
  NULL, NULL, 124, AI_STATIC)

/**  Array metadata declarations section  *************************************/
/* Int quant #0 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_10_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005730264820158482f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #1 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_10_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.002718930598348379f, 0.0031276498921215534f, 0.0024830603506416082f, 0.002179441973567009f, 0.0027577094733715057f, 0.00240781856700778f, 0.002139834687113762f, 0.002250121207907796f, 0.002105164108797908f, 0.002251364989206195f, 0.0019946631509810686f, 0.0022284931037575006f, 0.0015677243936806917f, 0.0025122847873717546f, 0.00247097946703434f, 0.0031971295829862356f, 0.0024365242570638657f, 0.0029452256858348846f, 0.0026299410965293646f, 0.0025059231556952f, 0.002666813088580966f, 0.002377013908699155f, 0.00209209811873734f, 0.00288200075738132f, 0.0025035489816218615f, 0.0023249248042702675f, 0.0026334815192967653f, 0.003242496168240905f, 0.0028367519844323397f, 0.0023453349713236094f, 0.0029018667992204428f, 0.002481170231476426f, 0.0022781454026699066f, 0.002550995908677578f, 0.0027603134512901306f, 0.0023934845812618732f, 0.0019228796008974314f, 0.0026583101134747267f, 0.0026374743320047855f, 0.0026787847746163607f, 0.003541443031281233f, 0.00301422574557364f, 0.0025302604772150517f, 0.0023938517551869154f, 0.0034065404906868935f, 0.0025895037688314915f, 0.0023722255136817694f, 0.0022034775465726852f, 0.002681364305317402f, 0.003033152548596263f, 0.0031262729316949844f, 0.0023645798210054636f, 0.0026912407483905554f, 0.002742820419371128f, 0.0024914375972002745f, 0.0022279296535998583f, 0.0027171841356903315f, 0.002282610861584544f, 0.002555929822847247f, 0.002436916111037135f, 0.0025211856700479984f, 0.002275588922202587f, 0.00275244377553463f, 0.0034528099931776524f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #2 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_18_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.05916830152273178f),
    AI_PACK_INTQ_ZP(5)))

/* Int quant #3 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_18_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 64,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0017453260952606797f, 0.0017816940089687705f, 0.0007667392492294312f, 0.0021310446318238974f, 0.0016928331460803747f, 0.00225070770829916f, 0.002444326411932707f, 0.0012659180210903287f, 0.0019057508325204253f, 0.0017451695166528225f, 0.00161457946524024f, 0.0012242398224771023f, 0.001346383709460497f, 0.002736426657065749f, 0.002685877960175276f, 0.0022886167280375957f, 0.0012683639070019126f, 0.002476175781339407f, 0.001944859279319644f, 0.0024229297414422035f, 0.0017567770555615425f, 0.004044660832732916f, 0.0028757203835994005f, 0.0016335354885086417f, 0.0013090891297906637f, 0.0017720225732773542f, 0.0012310848105698824f, 0.0020797604229301214f, 0.0027374487835913897f, 0.0019801603630185127f, 0.0016961952205747366f, 0.0012720797676593065f, 0.001468343660235405f, 0.0014523385325446725f, 0.0024448756594210863f, 0.0016338677378371358f, 0.0021094956900924444f, 0.0027960441075265408f, 0.0013467823155224323f, 0.0025922798085957766f, 0.0011685789795592427f, 0.0023369882255792618f, 0.0016341296723112464f, 0.0017190368380397558f, 0.0027280952781438828f, 0.002212798222899437f, 0.0020322275813668966f, 0.0018654344603419304f, 0.001197767211124301f, 0.00260051223449409f, 0.002015935955569148f, 0.0021542594768106937f, 0.0011505278525874019f, 0.0018611460691317916f, 0.0016511976718902588f, 0.002324793953448534f, 0.0020832903683185577f, 0.002437440212816f, 0.0019403190817683935f, 0.001763481879606843f, 0.0017928042216226459f, 0.002262147841975093f, 0.0016962727531790733f, 0.003044635057449341f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #4 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_19_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.043460242450237274f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #5 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_19_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 32,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.002468419959768653f, 0.0033466569148004055f, 0.0030809815507382154f, 0.003167778952047229f, 0.0025763169396668673f, 0.002802512375637889f, 0.003278466872870922f, 0.002576535800471902f, 0.0028172375168651342f, 0.0028254606295377016f, 0.003049134975299239f, 0.003320475574582815f, 0.002718638628721237f, 0.0025513828732073307f, 0.0037347101606428623f, 0.0035790540277957916f, 0.003613156732171774f, 0.003142470493912697f, 0.00321075227111578f, 0.0033116808626800776f, 0.0031390523072332144f, 0.002968842862173915f, 0.0025753905065357685f, 0.0024033058434724808f, 0.0031560880597680807f, 0.003187156282365322f, 0.002687538741156459f, 0.0032781464979052544f, 0.0027517997659742832f, 0.004030562471598387f, 0.0038756360299885273f, 0.003412676975131035f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #6 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_1_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.007939367555081844f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #7 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_1_pad_before_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03594882786273956f),
    AI_PACK_INTQ_ZP(46)))

/* Int quant #8 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_1_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 32,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.0019231883343309164f, 0.0024188884999603033f, 0.002853678772225976f, 0.001998357707634568f, 0.001999360043555498f, 0.0017128702020272613f, 0.0017112852074205875f, 0.0023143950384110212f, 0.0024070199579000473f, 0.002157161943614483f, 0.0027349030133336782f, 0.0022435744758695364f, 0.002299126936122775f, 0.0018160475883632898f, 0.0023303250782191753f, 0.0031702970154583454f, 0.0024590895045548677f, 0.003389127552509308f, 0.0017428253777325153f, 0.0018194495933130383f, 0.0022278777323663235f, 0.0022644647397100925f, 0.0018613182473927736f, 0.0016733532538637519f, 0.002375776180997491f, 0.0021357706282287836f, 0.0019489717669785023f, 0.0024983815383166075f, 0.002515022177249193f, 0.0016465672524645925f, 0.002190245781093836f, 0.0024457951076328754f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #9 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_9_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.030473219230771065f),
    AI_PACK_INTQ_ZP(3)))

/* Int quant #10 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(conv2d_9_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 32,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00176446873228997f, 0.0024134365376085043f, 0.001684008282609284f, 0.0016149415168911219f, 0.001134894322603941f, 0.0011236255522817373f, 0.0009536547004245222f, 0.0018638308392837644f, 0.0018261456862092018f, 0.0017155059613287449f, 0.002488972619175911f, 0.0022143651731312275f, 0.0014807515544816852f, 0.0013612075708806515f, 0.0013535514008253813f, 0.0013753166422247887f, 0.001528734341263771f, 0.0020662511233240366f, 0.0013354065595194697f, 0.0006042950553819537f, 0.00175273057539016f, 0.0017785615054890513f, 0.0021492771338671446f, 0.002807116834446788f, 0.0013688593171536922f, 0.001674537779763341f, 0.002032788470387459f, 0.0020745880901813507f, 0.00208671553991735f, 0.0018254159949719906f, 0.0014444238040596247f, 0.0024153904523700476f),
    AI_PACK_INTQ_ZP(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)))

/* Int quant #11 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_11_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.10199706256389618f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #12 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_12_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.10570834577083588f),
    AI_PACK_INTQ_ZP(-116)))

/* Int quant #13 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_2_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.06949305534362793f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #14 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(eltwise_3_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.08248542249202728f),
    AI_PACK_INTQ_ZP(-89)))

/* Int quant #15 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_22_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03659243509173393f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #16 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_22_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00423808116465807f),
    AI_PACK_INTQ_ZP(0)))

/* Int quant #17 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_23_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.1284855306148529f),
    AI_PACK_INTQ_ZP(8)))

/* Int quant #18 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(gemm_23_weights_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.005034740548580885f),
    AI_PACK_INTQ_ZP(0)))

/* Int quant #19 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(nl_24_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.00390625f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #20 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(pool_15_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.10570834577083588f),
    AI_PACK_INTQ_ZP(-116)))

/* Int quant #21 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(pool_21_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.016406690701842308f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #22 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(pool_6_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.08248542249202728f),
    AI_PACK_INTQ_ZP(-89)))

/* Int quant #23 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(sequential_batch_normalization_1_batchnorm_mul_4D_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.09140283614397049f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #24 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(sequential_batch_normalization_1_batchnorm_sub_4D_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.004804237745702267f),
    AI_PACK_INTQ_ZP(127)))

/* Int quant #25 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(sequential_batch_normalization_batchnorm_mul_4D_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.11811705678701401f),
    AI_PACK_INTQ_ZP(-128)))

/* Int quant #26 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(sequential_batch_normalization_batchnorm_sub_4D_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.012992358766496181f),
    AI_PACK_INTQ_ZP(119)))

/* Int quant #27 */
AI_INTQ_INFO_LIST_OBJ_DECLARE(serving_default_input_10_output_array_intq, AI_STATIC_CONST,
  AI_BUFFER_META_FLAG_SCALE_FLOAT|AI_BUFFER_META_FLAG_ZEROPOINT_S8, 1,
  AI_PACK_INTQ_INFO(
    AI_PACK_INTQ_SCALE(0.03594882786273956f),
    AI_PACK_INTQ_ZP(46)))

/**  Tensor declarations section  *********************************************/
/* Tensor #0 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_10_bias, AI_STATIC,
  0, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &conv2d_10_bias_array, NULL)

/* Tensor #1 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_10_output, AI_STATIC,
  1, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 16, 1), AI_STRIDE_INIT(4, 1, 1, 64, 1024),
  1, &conv2d_10_output_array, &conv2d_10_output_array_intq)

/* Tensor #2 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_10_scratch0, AI_STATIC,
  2, 0x0,
  AI_SHAPE_INIT(4, 1, 768, 1, 1), AI_STRIDE_INIT(4, 1, 1, 768, 768),
  1, &conv2d_10_scratch0_array, NULL)

/* Tensor #3 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_10_weights, AI_STATIC,
  3, 0x1,
  AI_SHAPE_INIT(4, 32, 1, 1, 64), AI_STRIDE_INIT(4, 1, 32, 2048, 2048),
  1, &conv2d_10_weights_array, &conv2d_10_weights_array_intq)

/* Tensor #4 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_18_bias, AI_STATIC,
  4, 0x0,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 4, 4, 256, 256),
  1, &conv2d_18_bias_array, NULL)

/* Tensor #5 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_18_output, AI_STATIC,
  5, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 8, 1), AI_STRIDE_INIT(4, 1, 1, 64, 512),
  1, &conv2d_18_output_array, &conv2d_18_output_array_intq)

/* Tensor #6 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_18_scratch0, AI_STATIC,
  6, 0x0,
  AI_SHAPE_INIT(4, 1, 1217, 1, 1), AI_STRIDE_INIT(4, 1, 1, 1217, 1217),
  1, &conv2d_18_scratch0_array, NULL)

/* Tensor #7 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_18_weights, AI_STATIC,
  7, 0x1,
  AI_SHAPE_INIT(4, 64, 3, 1, 1), AI_STRIDE_INIT(4, 1, 64, 64, 192),
  1, &conv2d_18_weights_array, &conv2d_18_weights_array_intq)

/* Tensor #8 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_19_bias, AI_STATIC,
  8, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &conv2d_19_bias_array, NULL)

/* Tensor #9 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_19_output, AI_STATIC,
  9, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 8, 1), AI_STRIDE_INIT(4, 1, 1, 32, 256),
  1, &conv2d_19_output_array, &conv2d_19_output_array_intq)

/* Tensor #10 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_19_output0, AI_STATIC,
  10, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 8), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &conv2d_19_output_array, &conv2d_19_output_array_intq)

/* Tensor #11 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_19_scratch0, AI_STATIC,
  11, 0x0,
  AI_SHAPE_INIT(4, 1, 576, 1, 1), AI_STRIDE_INIT(4, 1, 1, 576, 576),
  1, &conv2d_19_scratch0_array, NULL)

/* Tensor #12 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_19_weights, AI_STATIC,
  12, 0x1,
  AI_SHAPE_INIT(4, 64, 1, 1, 32), AI_STRIDE_INIT(4, 1, 64, 2048, 2048),
  1, &conv2d_19_weights_array, &conv2d_19_weights_array_intq)

/* Tensor #13 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_bias, AI_STATIC,
  13, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &conv2d_1_bias_array, NULL)

/* Tensor #14 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_output, AI_STATIC,
  14, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 32, 1), AI_STRIDE_INIT(4, 1, 1, 32, 1024),
  1, &conv2d_1_output_array, &conv2d_1_output_array_intq)

/* Tensor #15 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_pad_before_output, AI_STATIC,
  15, 0x1,
  AI_SHAPE_INIT(4, 1, 20, 34, 1), AI_STRIDE_INIT(4, 1, 1, 20, 680),
  1, &conv2d_1_pad_before_output_array, &conv2d_1_pad_before_output_array_intq)

/* Tensor #16 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_scratch0, AI_STATIC,
  16, 0x0,
  AI_SHAPE_INIT(4, 1, 4528, 1, 1), AI_STRIDE_INIT(4, 1, 1, 4528, 4528),
  1, &conv2d_1_scratch0_array, NULL)

/* Tensor #17 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_1_weights, AI_STATIC,
  17, 0x1,
  AI_SHAPE_INIT(4, 20, 3, 1, 32), AI_STRIDE_INIT(4, 1, 20, 640, 1920),
  1, &conv2d_1_weights_array, &conv2d_1_weights_array_intq)

/* Tensor #18 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_9_bias, AI_STATIC,
  18, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &conv2d_9_bias_array, NULL)

/* Tensor #19 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_9_output, AI_STATIC,
  19, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 16, 1), AI_STRIDE_INIT(4, 1, 1, 32, 512),
  1, &conv2d_9_output_array, &conv2d_9_output_array_intq)

/* Tensor #20 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_9_scratch0, AI_STATIC,
  20, 0x0,
  AI_SHAPE_INIT(4, 1, 609, 1, 1), AI_STRIDE_INIT(4, 1, 1, 609, 609),
  1, &conv2d_9_scratch0_array, NULL)

/* Tensor #21 */
AI_TENSOR_OBJ_DECLARE(
  conv2d_9_weights, AI_STATIC,
  21, 0x1,
  AI_SHAPE_INIT(4, 32, 3, 1, 1), AI_STRIDE_INIT(4, 1, 32, 32, 96),
  1, &conv2d_9_weights_array, &conv2d_9_weights_array_intq)

/* Tensor #22 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_11_output, AI_STATIC,
  22, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 16, 1), AI_STRIDE_INIT(4, 1, 1, 64, 1024),
  1, &eltwise_11_output_array, &eltwise_11_output_array_intq)

/* Tensor #23 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_12_output, AI_STATIC,
  23, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 16, 1), AI_STRIDE_INIT(4, 1, 1, 64, 1024),
  1, &eltwise_12_output_array, &eltwise_12_output_array_intq)

/* Tensor #24 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_12_output0, AI_STATIC,
  24, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 16), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &eltwise_12_output_array, &eltwise_12_output_array_intq)

/* Tensor #25 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_2_output, AI_STATIC,
  25, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 32, 1), AI_STRIDE_INIT(4, 1, 1, 32, 1024),
  1, &eltwise_2_output_array, &eltwise_2_output_array_intq)

/* Tensor #26 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_3_output, AI_STATIC,
  26, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 32, 1), AI_STRIDE_INIT(4, 1, 1, 32, 1024),
  1, &eltwise_3_output_array, &eltwise_3_output_array_intq)

/* Tensor #27 */
AI_TENSOR_OBJ_DECLARE(
  eltwise_3_output0, AI_STATIC,
  27, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 32), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &eltwise_3_output_array, &eltwise_3_output_array_intq)

/* Tensor #28 */
AI_TENSOR_OBJ_DECLARE(
  gemm_22_bias, AI_STATIC,
  28, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 4, 4, 128, 128),
  1, &gemm_22_bias_array, NULL)

/* Tensor #29 */
AI_TENSOR_OBJ_DECLARE(
  gemm_22_output, AI_STATIC,
  29, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &gemm_22_output_array, &gemm_22_output_array_intq)

/* Tensor #30 */
AI_TENSOR_OBJ_DECLARE(
  gemm_22_scratch0, AI_STATIC,
  30, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 2, 2, 64, 64),
  1, &gemm_22_scratch0_array, NULL)

/* Tensor #31 */
AI_TENSOR_OBJ_DECLARE(
  gemm_22_weights, AI_STATIC,
  31, 0x1,
  AI_SHAPE_INIT(4, 32, 32, 1, 1), AI_STRIDE_INIT(4, 1, 32, 1024, 1024),
  1, &gemm_22_weights_array, &gemm_22_weights_array_intq)

/* Tensor #32 */
AI_TENSOR_OBJ_DECLARE(
  gemm_23_bias, AI_STATIC,
  32, 0x0,
  AI_SHAPE_INIT(4, 1, 3, 1, 1), AI_STRIDE_INIT(4, 4, 4, 12, 12),
  1, &gemm_23_bias_array, NULL)

/* Tensor #33 */
AI_TENSOR_OBJ_DECLARE(
  gemm_23_output, AI_STATIC,
  33, 0x1,
  AI_SHAPE_INIT(4, 1, 3, 1, 1), AI_STRIDE_INIT(4, 1, 1, 3, 3),
  1, &gemm_23_output_array, &gemm_23_output_array_intq)

/* Tensor #34 */
AI_TENSOR_OBJ_DECLARE(
  gemm_23_scratch0, AI_STATIC,
  34, 0x0,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 2, 2, 64, 64),
  1, &gemm_23_scratch0_array, NULL)

/* Tensor #35 */
AI_TENSOR_OBJ_DECLARE(
  gemm_23_weights, AI_STATIC,
  35, 0x1,
  AI_SHAPE_INIT(4, 32, 3, 1, 1), AI_STRIDE_INIT(4, 1, 32, 96, 96),
  1, &gemm_23_weights_array, &gemm_23_weights_array_intq)

/* Tensor #36 */
AI_TENSOR_OBJ_DECLARE(
  nl_24_output, AI_STATIC,
  36, 0x1,
  AI_SHAPE_INIT(4, 1, 3, 1, 1), AI_STRIDE_INIT(4, 1, 1, 3, 3),
  1, &nl_24_output_array, &nl_24_output_array_intq)

/* Tensor #37 */
AI_TENSOR_OBJ_DECLARE(
  nl_24_scratch0, AI_STATIC,
  37, 0x0,
  AI_SHAPE_INIT(4, 1, 124, 1, 1), AI_STRIDE_INIT(4, 4, 4, 496, 496),
  1, &nl_24_scratch0_array, NULL)

/* Tensor #38 */
AI_TENSOR_OBJ_DECLARE(
  pool_15_output, AI_STATIC,
  38, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 8), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &pool_15_output_array, &pool_15_output_array_intq)

/* Tensor #39 */
AI_TENSOR_OBJ_DECLARE(
  pool_15_output0, AI_STATIC,
  39, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 8, 1), AI_STRIDE_INIT(4, 1, 1, 64, 512),
  1, &pool_15_output_array, &pool_15_output_array_intq)

/* Tensor #40 */
AI_TENSOR_OBJ_DECLARE(
  pool_21_output, AI_STATIC,
  40, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &pool_21_output_array, &pool_21_output_array_intq)

/* Tensor #41 */
AI_TENSOR_OBJ_DECLARE(
  pool_6_output, AI_STATIC,
  41, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 16), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &pool_6_output_array, &pool_6_output_array_intq)

/* Tensor #42 */
AI_TENSOR_OBJ_DECLARE(
  pool_6_output0, AI_STATIC,
  42, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 16, 1), AI_STRIDE_INIT(4, 1, 1, 32, 512),
  1, &pool_6_output_array, &pool_6_output_array_intq)

/* Tensor #43 */
AI_TENSOR_OBJ_DECLARE(
  sequential_batch_normalization_1_batchnorm_mul_4D, AI_STATIC,
  43, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &sequential_batch_normalization_1_batchnorm_mul_4D_array, &sequential_batch_normalization_1_batchnorm_mul_4D_array_intq)

/* Tensor #44 */
AI_TENSOR_OBJ_DECLARE(
  sequential_batch_normalization_1_batchnorm_sub_4D, AI_STATIC,
  44, 0x1,
  AI_SHAPE_INIT(4, 1, 64, 1, 1), AI_STRIDE_INIT(4, 1, 1, 64, 64),
  1, &sequential_batch_normalization_1_batchnorm_sub_4D_array, &sequential_batch_normalization_1_batchnorm_sub_4D_array_intq)

/* Tensor #45 */
AI_TENSOR_OBJ_DECLARE(
  sequential_batch_normalization_batchnorm_mul_4D, AI_STATIC,
  45, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &sequential_batch_normalization_batchnorm_mul_4D_array, &sequential_batch_normalization_batchnorm_mul_4D_array_intq)

/* Tensor #46 */
AI_TENSOR_OBJ_DECLARE(
  sequential_batch_normalization_batchnorm_sub_4D, AI_STATIC,
  46, 0x1,
  AI_SHAPE_INIT(4, 1, 32, 1, 1), AI_STRIDE_INIT(4, 1, 1, 32, 32),
  1, &sequential_batch_normalization_batchnorm_sub_4D_array, &sequential_batch_normalization_batchnorm_sub_4D_array_intq)

/* Tensor #47 */
AI_TENSOR_OBJ_DECLARE(
  serving_default_input_10_output, AI_STATIC,
  47, 0x1,
  AI_SHAPE_INIT(4, 1, 20, 1, 32), AI_STRIDE_INIT(4, 1, 1, 20, 20),
  1, &serving_default_input_10_output_array, &serving_default_input_10_output_array_intq)

/* Tensor #48 */
AI_TENSOR_OBJ_DECLARE(
  serving_default_input_10_output0, AI_STATIC,
  48, 0x1,
  AI_SHAPE_INIT(4, 1, 20, 32, 1), AI_STRIDE_INIT(4, 1, 1, 20, 640),
  1, &serving_default_input_10_output_array, &serving_default_input_10_output_array_intq)



/**  Layer declarations section  **********************************************/



AI_STATIC_CONST ai_i32 nl_24_nl_params_data[] = { 1103682304, 24, -124 };
AI_ARRAY_OBJ_DECLARE(
    nl_24_nl_params, AI_ARRAY_FORMAT_S32,
    nl_24_nl_params_data, nl_24_nl_params_data, 3, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  nl_24_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_23_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_24_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &nl_24_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  nl_24_layer, 24,
  SM_TYPE, 0x0, NULL,
  sm, forward_sm_integer,
  &nl_24_chain,
  NULL, &nl_24_layer, AI_STATIC, 
  .nl_params = &nl_24_nl_params, 
  .axis = AI_SHAPE_CHANNEL, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_23_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_22_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_23_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_23_weights, &gemm_23_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_23_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_23_layer, 23,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense_integer_SSSA,
  &gemm_23_chain,
  NULL, &nl_24_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  gemm_22_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &pool_21_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_22_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &gemm_22_weights, &gemm_22_bias),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &gemm_22_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  gemm_22_layer, 22,
  DENSE_TYPE, 0x0, NULL,
  dense, forward_dense_integer_SSSA,
  &gemm_22_chain,
  NULL, &gemm_23_layer, AI_STATIC, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  pool_21_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_19_output0),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &pool_21_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  pool_21_layer, 21,
  POOL_TYPE, 0x0, NULL,
  pool, forward_ap_integer_INT8,
  &pool_21_chain,
  NULL, &gemm_22_layer, AI_STATIC, 
  .pool_size = AI_SHAPE_2D_INIT(1, 8), 
  .pool_stride = AI_SHAPE_2D_INIT(1, 8), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_19_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_18_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_19_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_19_weights, &conv2d_19_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_19_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_19_layer, 19,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_19_chain,
  NULL, &pool_21_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_18_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &pool_15_output0),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_18_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_18_weights, &conv2d_18_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_18_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_18_layer, 18,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_sssa8_ch,
  &conv2d_18_chain,
  NULL, &conv2d_19_layer, AI_STATIC, 
  .groups = 64, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 1, 0, 1), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  pool_15_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_12_output0),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &pool_15_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  pool_15_layer, 15,
  POOL_TYPE, 0x0, NULL,
  pool, forward_mp_integer_INT8,
  &pool_15_chain,
  NULL, &conv2d_18_layer, AI_STATIC, 
  .pool_size = AI_SHAPE_2D_INIT(1, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(1, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_12_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_11_output, &sequential_batch_normalization_1_batchnorm_sub_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_12_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_12_layer, 12,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_12_chain,
  NULL, &pool_15_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_11_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_10_output, &sequential_batch_normalization_1_batchnorm_mul_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_11_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_11_layer, 11,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_11_chain,
  NULL, &eltwise_12_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_10_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_9_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_10_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_10_weights, &conv2d_10_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_10_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_10_layer, 10,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_pw_sssa8_ch,
  &conv2d_10_chain,
  NULL, &eltwise_11_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_9_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &pool_6_output0),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_9_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_9_weights, &conv2d_9_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_9_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_9_layer, 9,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_dw_sssa8_ch,
  &conv2d_9_chain,
  NULL, &conv2d_10_layer, AI_STATIC, 
  .groups = 32, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 1, 0, 1), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_SAME, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  pool_6_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_3_output0),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &pool_6_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  pool_6_layer, 6,
  POOL_TYPE, 0x0, NULL,
  pool, forward_mp_integer_INT8,
  &pool_6_chain,
  NULL, &conv2d_9_layer, AI_STATIC, 
  .pool_size = AI_SHAPE_2D_INIT(1, 2), 
  .pool_stride = AI_SHAPE_2D_INIT(1, 2), 
  .pool_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_3_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &eltwise_2_output, &sequential_batch_normalization_batchnorm_sub_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_3_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_3_layer, 3,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_3_chain,
  NULL, &pool_6_layer, AI_STATIC, 
  .operation = ai_sum_f32, 
  .buffer_operation = ai_sum_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  eltwise_2_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 2, &conv2d_1_output, &sequential_batch_normalization_batchnorm_mul_4D),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &eltwise_2_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  eltwise_2_layer, 2,
  ELTWISE_INTEGER_TYPE, 0x0, NULL,
  eltwise_integer, forward_eltwise_integer_INT8,
  &eltwise_2_chain,
  NULL, &eltwise_3_layer, AI_STATIC, 
  .operation = ai_mul_f32, 
  .buffer_operation = ai_mul_buffer_INT8, 
)

AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_1_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_1_pad_before_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_1_output),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 3, &conv2d_1_weights, &conv2d_1_bias, NULL),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_1_scratch0)
)

AI_LAYER_OBJ_DECLARE(
  conv2d_1_layer, 1,
  CONV2D_TYPE, 0x0, NULL,
  conv2d, forward_conv2d_deep_sssa8_ch,
  &conv2d_1_chain,
  NULL, &eltwise_2_layer, AI_STATIC, 
  .groups = 1, 
  .filter_stride = AI_SHAPE_2D_INIT(1, 1), 
  .dilation = AI_SHAPE_2D_INIT(1, 1), 
  .filter_pad = AI_SHAPE_INIT(4, 0, 0, 0, 0), 
  .in_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
  .out_ch_format = AI_LAYER_FORMAT_CHANNEL_LAST_VALID, 
)


AI_STATIC_CONST ai_i8 conv2d_1_pad_before_value_data[] = { 46 };
AI_ARRAY_OBJ_DECLARE(
    conv2d_1_pad_before_value, AI_ARRAY_FORMAT_S8,
    conv2d_1_pad_before_value_data, conv2d_1_pad_before_value_data, 1, AI_STATIC_CONST)
AI_TENSOR_CHAIN_OBJ_DECLARE(
  conv2d_1_pad_before_chain, AI_STATIC_CONST, 4,
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &serving_default_input_10_output0),
  AI_TENSOR_LIST_OBJ_INIT(AI_FLAG_NONE, 1, &conv2d_1_pad_before_output),
  AI_TENSOR_LIST_OBJ_EMPTY,
  AI_TENSOR_LIST_OBJ_EMPTY
)

AI_LAYER_OBJ_DECLARE(
  conv2d_1_pad_before_layer, 1,
  PAD_TYPE, 0x0, NULL,
  pad, forward_pad,
  &conv2d_1_pad_before_chain,
  NULL, &conv2d_1_layer, AI_STATIC, 
  .value = &conv2d_1_pad_before_value, 
  .mode = AI_PAD_CONSTANT, 
  .pads = AI_SHAPE_INIT(4, 0, 1, 0, 1), 
)


#if (AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 8652, 1, 1),
    8652, NULL, NULL),
  AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
    AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 6232, 1, 1),
    6232, NULL, NULL),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_WAKE_WORD_QUANT_IN_NUM, &serving_default_input_10_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_WAKE_WORD_QUANT_OUT_NUM, &nl_24_output),
  &conv2d_1_pad_before_layer, 0x79afa814, NULL)

#else

AI_NETWORK_OBJ_DECLARE(
  AI_NET_OBJ_INSTANCE, AI_STATIC,
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 8652, 1, 1),
      8652, NULL, NULL)
  ),
  AI_BUFFER_ARRAY_OBJ_INIT_STATIC(
  	AI_FLAG_NONE, 1,
    AI_BUFFER_INIT(AI_FLAG_NONE,  AI_BUFFER_FORMAT_U8,
      AI_BUFFER_SHAPE_INIT(AI_SHAPE_BCWH, 4, 1, 6232, 1, 1),
      6232, NULL, NULL)
  ),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_WAKE_WORD_QUANT_IN_NUM, &serving_default_input_10_output),
  AI_TENSOR_LIST_IO_OBJ_INIT(AI_FLAG_NONE, AI_WAKE_WORD_QUANT_OUT_NUM, &nl_24_output),
  &conv2d_1_pad_before_layer, 0x79afa814, NULL)

#endif	/*(AI_TOOLS_API_VERSION < AI_TOOLS_API_VERSION_1_5)*/



/******************************************************************************/
AI_DECLARE_STATIC
ai_bool wake_word_quant_configure_activations(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_activations_map(g_wake_word_quant_activations_map, 1, params)) {
    /* Updating activations (byte) offsets */
    
    serving_default_input_10_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 40);
    serving_default_input_10_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 40);
    conv2d_1_pad_before_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    conv2d_1_pad_before_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    conv2d_1_scratch0_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 680);
    conv2d_1_scratch0_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 680);
    conv2d_1_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 5208);
    conv2d_1_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 5208);
    eltwise_2_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    eltwise_2_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    eltwise_3_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 1024);
    eltwise_3_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 1024);
    pool_6_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    pool_6_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    conv2d_9_scratch0_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 512);
    conv2d_9_scratch0_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 512);
    conv2d_9_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 1124);
    conv2d_9_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 1124);
    conv2d_10_scratch0_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    conv2d_10_scratch0_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    conv2d_10_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 1636);
    conv2d_10_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 1636);
    eltwise_11_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    eltwise_11_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    eltwise_12_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 1024);
    eltwise_12_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 1024);
    pool_15_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    pool_15_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    conv2d_18_scratch0_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 512);
    conv2d_18_scratch0_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 512);
    conv2d_18_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 1732);
    conv2d_18_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 1732);
    conv2d_19_scratch0_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    conv2d_19_scratch0_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    conv2d_19_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 576);
    conv2d_19_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 576);
    pool_21_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    pool_21_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    gemm_22_scratch0_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 32);
    gemm_22_scratch0_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 32);
    gemm_22_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 96);
    gemm_22_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 96);
    gemm_23_scratch0_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    gemm_23_scratch0_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    gemm_23_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 64);
    gemm_23_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 64);
    nl_24_scratch0_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 68);
    nl_24_scratch0_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 68);
    nl_24_output_array.data = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    nl_24_output_array.data_start = AI_PTR(g_wake_word_quant_activations_map[0] + 0);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_ACTIVATIONS);
  return false;
}




/******************************************************************************/
AI_DECLARE_STATIC
ai_bool wake_word_quant_configure_weights(
  ai_network* net_ctx, const ai_network_params* params)
{
  AI_ASSERT(net_ctx)

  if (ai_platform_get_weights_map(g_wake_word_quant_weights_map, 1, params)) {
    /* Updating weights (byte) offsets */
    
    sequential_batch_normalization_batchnorm_mul_4D_array.format |= AI_FMT_FLAG_CONST;
    sequential_batch_normalization_batchnorm_mul_4D_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 0);
    sequential_batch_normalization_batchnorm_mul_4D_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 0);
    sequential_batch_normalization_batchnorm_sub_4D_array.format |= AI_FMT_FLAG_CONST;
    sequential_batch_normalization_batchnorm_sub_4D_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 32);
    sequential_batch_normalization_batchnorm_sub_4D_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 32);
    sequential_batch_normalization_1_batchnorm_mul_4D_array.format |= AI_FMT_FLAG_CONST;
    sequential_batch_normalization_1_batchnorm_mul_4D_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 64);
    sequential_batch_normalization_1_batchnorm_mul_4D_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 64);
    sequential_batch_normalization_1_batchnorm_sub_4D_array.format |= AI_FMT_FLAG_CONST;
    sequential_batch_normalization_1_batchnorm_sub_4D_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 128);
    sequential_batch_normalization_1_batchnorm_sub_4D_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 128);
    conv2d_1_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_1_weights_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 192);
    conv2d_1_weights_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 192);
    conv2d_1_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_1_bias_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 2112);
    conv2d_1_bias_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 2112);
    conv2d_9_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_9_weights_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 2240);
    conv2d_9_weights_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 2240);
    conv2d_9_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_9_bias_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 2336);
    conv2d_9_bias_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 2336);
    conv2d_10_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_10_weights_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 2464);
    conv2d_10_weights_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 2464);
    conv2d_10_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_10_bias_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 4512);
    conv2d_10_bias_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 4512);
    conv2d_18_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_18_weights_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 4768);
    conv2d_18_weights_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 4768);
    conv2d_18_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_18_bias_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 4960);
    conv2d_18_bias_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 4960);
    conv2d_19_weights_array.format |= AI_FMT_FLAG_CONST;
    conv2d_19_weights_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 5216);
    conv2d_19_weights_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 5216);
    conv2d_19_bias_array.format |= AI_FMT_FLAG_CONST;
    conv2d_19_bias_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 7264);
    conv2d_19_bias_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 7264);
    gemm_22_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_22_weights_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 7392);
    gemm_22_weights_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 7392);
    gemm_22_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_22_bias_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 8416);
    gemm_22_bias_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 8416);
    gemm_23_weights_array.format |= AI_FMT_FLAG_CONST;
    gemm_23_weights_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 8544);
    gemm_23_weights_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 8544);
    gemm_23_bias_array.format |= AI_FMT_FLAG_CONST;
    gemm_23_bias_array.data = AI_PTR(g_wake_word_quant_weights_map[0] + 8640);
    gemm_23_bias_array.data_start = AI_PTR(g_wake_word_quant_weights_map[0] + 8640);
    return true;
  }
  AI_ERROR_TRAP(net_ctx, INIT_FAILED, NETWORK_WEIGHTS);
  return false;
}


/**  PUBLIC APIs SECTION  *****************************************************/



AI_DEPRECATED
AI_API_ENTRY
ai_bool ai_wake_word_quant_get_info(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_WAKE_WORD_QUANT_MODEL_NAME,
      .model_signature   = AI_WAKE_WORD_QUANT_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 121488,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .params            = AI_STRUCT_INIT,
      .activations       = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0x79afa814,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}



AI_API_ENTRY
ai_bool ai_wake_word_quant_get_report(
  ai_handle network, ai_network_report* report)
{
  ai_network* net_ctx = AI_NETWORK_ACQUIRE_CTX(network);

  if (report && net_ctx)
  {
    ai_network_report r = {
      .model_name        = AI_WAKE_WORD_QUANT_MODEL_NAME,
      .model_signature   = AI_WAKE_WORD_QUANT_MODEL_SIGNATURE,
      .model_datetime    = AI_TOOLS_DATE_TIME,
      
      .compile_datetime  = AI_TOOLS_COMPILE_TIME,
      
      .runtime_revision  = ai_platform_runtime_get_revision(),
      .runtime_version   = ai_platform_runtime_get_version(),

      .tool_revision     = AI_TOOLS_REVISION_ID,
      .tool_version      = {AI_TOOLS_VERSION_MAJOR, AI_TOOLS_VERSION_MINOR,
                            AI_TOOLS_VERSION_MICRO, 0x0},
      .tool_api_version  = AI_STRUCT_INIT,

      .api_version            = ai_platform_api_get_version(),
      .interface_api_version  = ai_platform_interface_api_get_version(),
      
      .n_macc            = 121488,
      .n_inputs          = 0,
      .inputs            = NULL,
      .n_outputs         = 0,
      .outputs           = NULL,
      .map_signature     = AI_MAGIC_SIGNATURE,
      .map_weights       = AI_STRUCT_INIT,
      .map_activations   = AI_STRUCT_INIT,
      .n_nodes           = 0,
      .signature         = 0x79afa814,
    };

    if (!ai_platform_api_get_network_report(network, &r)) return false;

    *report = r;
    return true;
  }
  return false;
}


AI_API_ENTRY
ai_error ai_wake_word_quant_get_error(ai_handle network)
{
  return ai_platform_network_get_error(network);
}


AI_API_ENTRY
ai_error ai_wake_word_quant_create(
  ai_handle* network, const ai_buffer* network_config)
{
  return ai_platform_network_create(
    network, network_config, 
    AI_CONTEXT_OBJ(&AI_NET_OBJ_INSTANCE),
    AI_TOOLS_API_VERSION_MAJOR, AI_TOOLS_API_VERSION_MINOR, AI_TOOLS_API_VERSION_MICRO);
}


AI_API_ENTRY
ai_error ai_wake_word_quant_create_and_init(
  ai_handle* network, const ai_handle activations[], const ai_handle weights[])
{
  ai_error err;
  ai_network_params params;

  err = ai_wake_word_quant_create(network, AI_WAKE_WORD_QUANT_DATA_CONFIG);
  if (err.type != AI_ERROR_NONE) {
    return err;
  }
  
  if (ai_wake_word_quant_data_params_get(&params) != true) {
    err = ai_wake_word_quant_get_error(*network);
    return err;
  }
#if defined(AI_WAKE_WORD_QUANT_DATA_ACTIVATIONS_COUNT)
  /* set the addresses of the activations buffers */
  for (ai_u16 idx=0; activations && idx<params.map_activations.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_activations, idx, activations[idx]);
  }
#endif
#if defined(AI_WAKE_WORD_QUANT_DATA_WEIGHTS_COUNT)
  /* set the addresses of the weight buffers */
  for (ai_u16 idx=0; weights && idx<params.map_weights.size; idx++) {
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_weights, idx, weights[idx]);
  }
#endif
  if (ai_wake_word_quant_init(*network, &params) != true) {
    err = ai_wake_word_quant_get_error(*network);
  }
  return err;
}


AI_API_ENTRY
ai_buffer* ai_wake_word_quant_inputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_inputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_buffer* ai_wake_word_quant_outputs_get(ai_handle network, ai_u16 *n_buffer)
{
  if (network == AI_HANDLE_NULL) {
    network = (ai_handle)&AI_NET_OBJ_INSTANCE;
    AI_NETWORK_OBJ(network)->magic = AI_MAGIC_CONTEXT_TOKEN;
  }
  return ai_platform_outputs_get(network, n_buffer);
}


AI_API_ENTRY
ai_handle ai_wake_word_quant_destroy(ai_handle network)
{
  return ai_platform_network_destroy(network);
}


AI_API_ENTRY
ai_bool ai_wake_word_quant_init(
  ai_handle network, const ai_network_params* params)
{
  ai_network* net_ctx = AI_NETWORK_OBJ(ai_platform_network_init(network, params));
  ai_bool ok = true;

  if (!net_ctx) return false;
  ok &= wake_word_quant_configure_weights(net_ctx, params);
  ok &= wake_word_quant_configure_activations(net_ctx, params);

  ok &= ai_platform_network_post_init(network);

  return ok;
}


AI_API_ENTRY
ai_i32 ai_wake_word_quant_run(
  ai_handle network, const ai_buffer* input, ai_buffer* output)
{
  return ai_platform_network_process(network, input, output);
}


AI_API_ENTRY
ai_i32 ai_wake_word_quant_forward(ai_handle network, const ai_buffer* input)
{
  return ai_platform_network_process(network, input, NULL);
}



#undef AI_WAKE_WORD_QUANT_MODEL_SIGNATURE
#undef AI_NET_OBJ_INSTANCE
#undef AI_TOOLS_DATE_TIME
#undef AI_TOOLS_COMPILE_TIME

