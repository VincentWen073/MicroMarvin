/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : MicroMarvin - Bit-Exact KWS & Voice Assistant Firmware
  * @author         : [Your Name]
  * @date           : 2026-01-22
  * @version        : 1.0.0
  * @description    : This firmware implements a complete offline voice assistant on STM32F4.
  *                   Key Features:
  *                   - Real-time Audio Processing (I2S DMA + CMSIS-DSP MFCC)
  *                   - Bit-Exact AI Inference (Aligned with Python training pipeline)
  *                   - Non-blocking UI (OLED DMA + I2C Interrupts)
  *                   - Hierarchical State Machine (Wake Word -> Command -> Action)
  *
  * @attention
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"
#include "app_x-cube-ai.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <stdio.h>
#include <inttypes.h>
#include "cmsis_compiler.h"
#include "ssd1306.h"
#include "ssd1306_fonts.h"
#include "smile_icon.h"
#include "app_x-cube-ai.h"
#include "arm_math.h"
#include "transform_functions.h"
#include "mfcc_params.h"
#include "bme280_driver.h"

#include "ai_platform.h"
#include "wake_word_quant.h"
#include "kws_quant.h"
#include "wake_word_quant_data_params.h"
#include "kws_quant_data_params.h"

#include <sys/stat.h>
#include <stdlib.h>
#include <errno.h>
#include <stdio.h>
#include <signal.h>
#include <time.h>
#include <sys/time.h>
#include <sys/times.h>

/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */
typedef enum {
    STATE_WAIT_FOR_WAKE_WORD,     // Idle: Monitoring audio for "Marvin"
    STATE_LISTENING_FOR_COMMAND,  // Active: Waiting for "On", "Stop", "Forward"...
    STATE_SHOWSCREEN,             // UI Mode: Displaying Time/Env Data
} AppState_t;

/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
#define ARM_MATH_CM4

/* --- Audio Pipeline Configuration --- */
#define SAMPLE_RATE         16000
#define FRAME_LEN           512   // 32ms window
#define AUDIO_TIME_SEC      1     // Input length for AI
#define NUM_CHANNELS        2     // I2S Stereo (We use Left only)
#define NUM_BUFFERS         2     // Double Buffering
#define SAMPLES_PER_DMA_TRANSFER FRAME_LEN * NUM_CHANNELS
#define AUDIO_BUFFER_SIZE FRAME_LEN * NUM_BUFFERS * NUM_CHANNELS
#define AUDIO_BUFFER_FRAMES 32    // 32 frames = 1 second

/* --- AI Inference Config --- */
#define N_MELS      20
#define N_MFCC      20
#define INFERENCE_HOP_SIZE 8	  // Run inference every 8 frames (256ms)

/* --- Wake Word Model Quantization Params (Updated 2026-01-20) --- */
// Values MUST match 'wake_word_quant_data_params.h'
#define WW_MEAN  (-1.2116f)
#define WW_STD   (9.1562f)
#define WW_IN_SCALE     0.035948828f
#define WW_IN_ZP        46
#define WW_OUT_SCALE    0.003906250f
#define WW_OUT_ZP       -128

/* --- Command KWS Model Quantization Params --- */
#define KWS_MEAN  (-1.3977f)
#define KWS_STD   (9.6316f)
#define KWS_IN_SCALE    0.035356231f
#define KWS_IN_ZP       49
#define KWS_OUT_SCALE   0.003906250f
#define KWS_OUT_ZP      -128

/* --- Hardware Addresses --- */
#define BME280_I2C_ADDR (0x76 << 1)
#define BME280_ID_REG   0xD0

/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */

/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
CRC_HandleTypeDef hcrc;

I2C_HandleTypeDef hi2c1;
DMA_HandleTypeDef hdma_i2c1_tx;

I2S_HandleTypeDef hi2s2;
DMA_HandleTypeDef hdma_spi2_rx;

RTC_HandleTypeDef hrtc;

UART_HandleTypeDef huart2;

/* USER CODE BEGIN PV */
/* --- Audio Buffers --- */
// Ring Buffer storing 1 second of MFCC features
float32_t mfcc_features[AUDIO_BUFFER_FRAMES][N_MELS];
// Raw PCM DMA Buffer (Double Buffered)
uint16_t dma_buffer[AUDIO_BUFFER_SIZE];
// Temporary buffer for MFCC calculation (FFT, Log, etc.)
float32_t mfcc_temp[512 + 2];

/* --- AI Model Handles & Memory --- */
// Activation Buffers (Internal RAM for AI layers)
AI_ALIGNED(4) uint8_t wake_word_activations[AI_WAKE_WORD_QUANT_DATA_ACTIVATIONS_SIZE];
AI_ALIGNED(4) uint8_t kws_activations[AI_KWS_QUANT_DATA_ACTIVATIONS_SIZE];

AI_ALIGNED(4) ai_i8 wake_word_in_data[AI_WAKE_WORD_QUANT_IN_1_SIZE];
AI_ALIGNED(4) ai_i8 kws_in_data[AI_KWS_QUANT_IN_1_SIZE];

ai_handle wake_word_handle = AI_HANDLE_NULL;
ai_handle kws_cmd_handle = AI_HANDLE_NULL;

ai_buffer* ai_input_ww = NULL;
ai_buffer* ai_output_ww = NULL;

ai_buffer* ai_input_kws = NULL;
ai_buffer* ai_output_kws = NULL;

/* --- System State Flags --- */
volatile bool half_transfer_complete = 0;
volatile bool full_transfer_complete = 0;
volatile bool oled_need_refresh = 0;

/* --- State Machine Variables --- */
volatile int frames_count = 0;
volatile int feature_buffer_head = 0;
volatile AppState_t current_state = STATE_WAIT_FOR_WAKE_WORD;
volatile int8_t current_page = 0; // 0 for time, 1 for date, 2 for Temperature and Humidity

/* --- RTC & Timers --- */
RTC_TimeTypeDef sTime;
RTC_DateTypeDef sDate;
char time_buf[20];
char date_buf[20];

uint32_t last_bme_time = 0;
uint32_t last_ui_time = 0;
uint32_t last_oled_time = 0;
uint32_t last_command_time = 0;
uint32_t last_wait_time = 0;


int16_t ss1306_interval = 100;

/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_DMA_Init(void);
static void MX_CRC_Init(void);
static void MX_I2S2_Init(void);
static void MX_USART2_UART_Init(void);
static void MX_I2C1_Init(void);
static void MX_RTC_Init(void);
/* USER CODE BEGIN PFP */

/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
int _close(int file) {
    return -1;
}

int _fstat(int file, struct stat *st) {
    st->st_mode = S_IFCHR;
    return 0;
}

int _isatty(int file) {
    return 1;
}

int _lseek(int file, int ptr, int dir) {
    return 0;
}

int _read(int file, char *ptr, int len) {
    return 0;
}

/**
  * @brief  Prepares data for AI Inference (Z-Score Normalization + Quantization)
  * @param  ai_input_buf: Pointer to AI input buffer
  * @param  mean, std: Normalization stats
  * @param  scale, zero_point: Quantization parameters
  */
void prepare_ai_input(ai_buffer* ai_input_buf, float mean, float std, float scale, int8_t zero_point) {

    int8_t* in_data = (int8_t*)ai_input_buf->data;

	// Unroll Ring Buffer: Oldest frame -> Newest frame
    for (int t = 0; t < AUDIO_BUFFER_FRAMES; t++) {
    	// feature_buffer_head points to the NEXT slot (oldest data in current context)
        int ring_idx = (feature_buffer_head + t) % AUDIO_BUFFER_FRAMES;

        for (int f = 0; f < N_MELS; f++) {
            float val = mfcc_features[ring_idx][f];

			// 1. Normalize
            val = (val - mean) / std;
	
			// 2. Quantize (Float -> Int8)
            float q_val = (val / scale) + (float)zero_point;

			// 3. Clamp
            if (q_val > 127.0f) q_val = 127.0f;
            if (q_val < -128.0f) q_val = -128.0f;

            in_data[t * N_MELS + f] = (int8_t)q_val;
        }
    }

}

arm_mfcc_instance_f32 mfcc_inst;

/**
  * @brief  Initializes the ARM CMSIS-DSP MFCC instance
  * @note   Must match the parameters used in Python 'preprocess_*.py'
  */
arm_status mfcc_setup() {
    arm_status status = arm_mfcc_init_f32(
        &mfcc_inst,
        512,            // fftLen
        20,             // nbMelFilters
        20,             // nbDctOutputs
        dct_matrix_20,  // DCT Matrix (from header)
        filter_pos,		// Sparse Filter Pos (from header)
        filter_len,		// Sparse Filter Len (from header)
		mel_filterbank471,	// Sparse Weights (from header)
        hanning_window_512	// Window function
    );
    return status;
}

/* --- DMA Callbacks --- */
void HAL_I2S_RxHalfCpltCallback(I2S_HandleTypeDef *hi2s) {
	half_transfer_complete = 1;

}
void HAL_I2S_RxCpltCallback(I2S_HandleTypeDef *hi2s) {
	full_transfer_complete = 1;
}

void HAL_I2C_MemRxCpltCallback(I2C_HandleTypeDef *hi2c) {
    if (hi2c->Instance == I2C1) {
    	BME280_Compensate();
    	oled_need_refresh = 1;
    	oled_is_busy = 0;
    }
}

// OLED DMA Write Complete
void HAL_I2C_MemTxCpltCallback(I2C_HandleTypeDef *hi2c) {
    if (hi2c->Instance == I2C1) {
        oled_is_busy = 0;
		HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_RESET);
    }
}

void HAL_I2C_ErrorCallback(I2C_HandleTypeDef *hi2c) {
    if (hi2c->Instance == I2C1) {
        oled_is_busy = 0;
    }
}

void Update_Calendar_Data(void) {
    HAL_RTC_GetTime(&hrtc, &sTime, RTC_FORMAT_BIN);
    HAL_RTC_GetDate(&hrtc, &sDate, RTC_FORMAT_BIN);

    sprintf(time_buf, "%02d:%02d:%02d", sTime.Hours, sTime.Minutes, sTime.Seconds);
    sprintf(date_buf, "20%02d-%02d-%02d", sDate.Year, sDate.Month, sDate.Date);
}

/**
  * @brief  Renders UI content into RAM buffer (does not send to screen)
  */
void set_up_screen_display(){
	oled_need_refresh = 1;
	if (current_state == STATE_WAIT_FOR_WAKE_WORD) {
		ssd1306_Fill(Black);
	} else if (current_state == STATE_LISTENING_FOR_COMMAND) {
		ssd1306_Fill(Black);
		ssd1306_DrawBitmap(40, 8, icon_smile_48x48, 48, 48, White);
	} else if (current_state == STATE_SHOWSCREEN){
		ssd1306_Fill(Black);
		ssd1306_Line(5, 60, 0, 57, White);
		ssd1306_Line(0, 57, 5, 54, White);
		ssd1306_Line(122, 60, 127, 57, White);
		ssd1306_Line(127, 57, 122, 54, White);
		if(current_page == 0){  // Time Page
			ssd1306_SetCursor(20, 23);
			ssd1306_WriteString(time_buf, Font_11x18, White);
		} else if (current_page == 1){  // Date Page
			ssd1306_SetCursor(9, 23);
			ssd1306_WriteString(date_buf, Font_11x18, White);
		} else {  // Temperature and Humidity
		    char str[10];

		    ssd1306_SetCursor(5, 5);
		    ssd1306_WriteString("Temp", Font_7x10, White);

		    sprintf(str, "%.1f C", bme_temp);
		    ssd1306_SetCursor(45, 2);
		    ssd1306_WriteString(str, Font_11x18, White);

		    ssd1306_Line(0, 31, 127, 31, White);

		    ssd1306_SetCursor(5, 42);
		    ssd1306_WriteString("Humi", Font_7x10, White);

		    sprintf(str, "%.0f %%", bme_hum);
		    ssd1306_SetCursor(45, 38);
		    ssd1306_WriteString(str, Font_11x18, White);

		    ssd1306_DrawCircle(96, 4, 2, White);
		}
	}

}
/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{

  /* USER CODE BEGIN 1 */

  /* USER CODE END 1 */

  /* MCU Configuration--------------------------------------------------------*/

  /* Reset of all peripherals, Initializes the Flash interface and the Systick. */
  HAL_Init();

  /* USER CODE BEGIN Init */

  /* USER CODE END Init */

  /* Configure the system clock */
  SystemClock_Config();

  /* USER CODE BEGIN SysInit */

  /* USER CODE END SysInit */

  /* Initialize all configured peripherals */
  MX_GPIO_Init();
  MX_DMA_Init();
  MX_CRC_Init();
  MX_I2S2_Init();
  MX_USART2_UART_Init();
  MX_I2C1_Init();
  MX_RTC_Init();
  MX_X_CUBE_AI_Init();
  /* USER CODE BEGIN 2 */

  printf("=================Starting System ================\r\n");

  /* --- 1. AI Models Initialization --- */
  printf("Initializing AI models (Static Mode)...\r\n");
  
	// Initialize Wake Word Model
	ai_handle ww_act_addr[] = { wake_word_activations };

	ai_error err = ai_wake_word_quant_create_and_init(&wake_word_handle, ww_act_addr, NULL);

	if (err.type != AI_ERROR_NONE) {
		printf("Wake Word Error: Type=%d, Code=%d\r\n", err.type, err.code);
		Error_Handler();
	} else {
		printf("Wake Word Initialized! (Size: %d bytes)\r\n", AI_WAKE_WORD_QUANT_DATA_ACTIVATIONS_SIZE);
	}

	// Initialize KWS Command Model
	ai_handle kws_act_addr[] = { kws_activations };

	err = ai_kws_quant_create_and_init(&kws_cmd_handle, kws_act_addr, NULL);

	if (err.type != AI_ERROR_NONE) {
		printf("KWS Command Error: Type=%d, Code=%d\r\n", err.type, err.code);
		Error_Handler();
	} else {
		printf("KWS Command Initialized! (Size: %d bytes)\r\n", AI_KWS_QUANT_DATA_ACTIVATIONS_SIZE);
	}

	// Get Handles and Bind Input Buffers
	ai_input_ww = ai_wake_word_quant_inputs_get(wake_word_handle, NULL);
	ai_output_ww = ai_wake_word_quant_outputs_get(wake_word_handle, NULL);


	ai_input_kws = ai_kws_quant_inputs_get(kws_cmd_handle, NULL);
	ai_output_kws = ai_kws_quant_outputs_get(kws_cmd_handle, NULL);


	ai_input_ww[0].data = AI_HANDLE_PTR(wake_word_in_data);
	ai_input_kws[0].data = AI_HANDLE_PTR(kws_in_data);

	/* --- 2. Hardware Initialization --- */
	mfcc_setup();

	// I2C Devices
	printf("Scanning I2C Devices...\r\n");
	for (uint16_t i = 1; i < 128; i++) {
	  if (HAL_I2C_IsDeviceReady(&hi2c1, (uint16_t)(i << 1), 3, 5) == HAL_OK) {
		  printf("I2C device found at address 0x%02X\r\n", i);
	  }
	}
	printf("Initializing BME280 Sensor...\r\n");
	HAL_StatusTypeDef status = BME280_Init(&hi2c1);
	if (status == HAL_OK) {
		printf("BME280 Sensor Start OK!\r\n");
	} else {
		printf("BME280 Sensor Failed! Error Code: %d\r\n", status);
		// HAL_ERROR=1, HAL_BUSY=2, HAL_TIMEOUT=3
	}


	printf("Initializing OLED Screen...\r\n");
	ssd1306_Init();
	ssd1306_UpdateScreen_DMA();

	printf("Starting I2S Microphone...\r\n");
	status = HAL_I2S_Receive_DMA(&hi2s2, dma_buffer, AUDIO_BUFFER_SIZE);
	if (status == HAL_OK) {
		printf("I2S Start OK!\r\n");
	} else {
		printf("I2S Failed! Error Code: %d\r\n", status);
		// HAL_ERROR=1, HAL_BUSY=2, HAL_TIMEOUT=3
	}
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
	while (1)
	{
    /* USER CODE END WHILE */

  MX_X_CUBE_AI_Process();
    /* USER CODE BEGIN 3 */
    
    	// --- Task 1: UI & RTC Update (Non-blocking) ---
  	  	if (HAL_GetTick() - last_ui_time > 200) {
          last_ui_time = HAL_GetTick();
          Update_Calendar_Data();
  	  	}
  	  	
  	  	// --- Task 2: Sensor Polling (Non-blocking I2C) ---
		if (HAL_GetTick() - last_bme_time > 1000) {
			if (oled_is_busy == 0 && HAL_I2C_GetState(&hi2c1) == HAL_I2C_STATE_READY) {
				BME280_ReadRaw_IT(&hi2c1);
				last_bme_time = HAL_GetTick();
			}
		}

		// --- Task 3: OLED Refresh (DMA) ---
		if (oled_need_refresh || HAL_GetTick() - last_oled_time > ss1306_interval) {
			HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_SET);
			set_up_screen_display();
		    ssd1306_UpdateScreen_DMA();
		    last_oled_time = HAL_GetTick();
		    oled_need_refresh = 0;
		}

		// --- Task 4: Audio Processing (Highest Priority) ---
		uint16_t *p_audio_chunk = NULL;
		
		// Check Double Buffering Flags
		if (half_transfer_complete && full_transfer_complete)
		{
			HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_SET);
	        half_transfer_complete = 0;
	        full_transfer_complete = 0;
		}
	    if (half_transfer_complete) {
	        p_audio_chunk = &dma_buffer[0];
	        half_transfer_complete = 0;
	    } else if (full_transfer_complete) {
	        p_audio_chunk = &dma_buffer[AUDIO_BUFFER_SIZE / 2];
	        full_transfer_complete = 0;
	    }

	    if (p_audio_chunk != NULL) {
	    	float32_t input_buffer[512];
	    	
	    	// Convert PCM to Float
	    	for (int i = 0; i < 512; i++) {
				int16_t raw_sample = (int16_t)p_audio_chunk[i * 2];

                int32_t amplified = raw_sample * 8;
            	if (amplified > 32767) amplified = 32767;
            	if (amplified < -32768) amplified = -32768;
            	
            	// Normalize to [-1.0, 1.0] for MFCC
				input_buffer[i] = (float32_t)amplified / 32768.0f;
			}
			
			// Calculate MFCC (Official ARM function)
			// Note: This function modifies input_buffer in-place
	    	arm_mfcc_f32(&mfcc_inst, input_buffer, mfcc_features[feature_buffer_head], mfcc_temp, 0);

			// Advance Ring Buffer
	    	feature_buffer_head = (feature_buffer_head + 1) % AUDIO_BUFFER_FRAMES;
	    	frames_count++;
	    }
	    
	    // --- Task 5: AI Inference ---
		if (frames_count >= INFERENCE_HOP_SIZE) {

			frames_count -= INFERENCE_HOP_SIZE;

			// State A: STATE_WAIT_FOR_WAKE_WORD
			if (current_state == STATE_WAIT_FOR_WAKE_WORD) {


				prepare_ai_input(ai_input_ww, WW_MEAN, WW_STD, WW_IN_SCALE, WW_IN_ZP);

				ai_wake_word_quant_run(wake_word_handle, ai_input_ww, ai_output_ww);

				int8_t *out_data = (int8_t *)ai_output_ww->data;

				float prob_marvin = (out_data[0] - WW_OUT_ZP) * WW_OUT_SCALE;

				if (prob_marvin > 0.8f && (HAL_GetTick() - last_command_time > 1000)) {
					last_command_time = HAL_GetTick();
					current_state = STATE_LISTENING_FOR_COMMAND;
					last_wait_time = HAL_GetTick();
					set_up_screen_display();
					memset(mfcc_features, 0, sizeof(mfcc_features));
					frames_count = 0;
				}
			/* === State: Listening for Commands === */
			} else if (current_state == STATE_LISTENING_FOR_COMMAND) {
				
				// Timeout Check (5s)
				if (HAL_GetTick() - last_wait_time > 5000){
					current_state = STATE_WAIT_FOR_WAKE_WORD;
					set_up_screen_display();
				}

				prepare_ai_input(ai_input_kws, KWS_MEAN, KWS_STD, KWS_IN_SCALE, KWS_IN_ZP);

				ai_kws_quant_run(kws_cmd_handle, ai_input_kws, ai_output_kws);

				int8_t *out_data = (int8_t *)ai_output_kws->data;


				int max_idx = 0;
				int8_t max_val = -128;
				float kw_prob[6];
				for(int i=0; i<1; i++) {
					if(out_data[i] > max_val) {
						max_val = out_data[i];
						max_idx = i;
					}

				}
				for(int i=0;i<6;i++)
				{
					kw_prob[i] = (out_data[i] - KWS_OUT_ZP) * KWS_OUT_SCALE* 100;
				}
				printf("on: %.2f%% | stop: %.2f%% | unknown: %.2f%% | silence: %.2f%%\r\n",
						kw_prob[0], kw_prob[1], kw_prob[4], kw_prob[5]);
				float prob = (max_val - KWS_OUT_ZP) * KWS_OUT_SCALE;
				if (prob > 0.8f && (HAL_GetTick() - last_command_time > 1000)) {
					last_command_time = HAL_GetTick();
					if (max_idx == 0) { // On
						current_state = STATE_SHOWSCREEN;
						set_up_screen_display();
						printf("Command: ON\r\n");
					} else if (max_idx == 1) { // Stop
						current_state = STATE_WAIT_FOR_WAKE_WORD;
						set_up_screen_display();
						printf("Command: Stop\r\n");
					}
					memset(mfcc_features, 0, sizeof(mfcc_features));
					frames_count = 0;
				}
			
			/* === State: Show Screen (Navigable) === */
			} else if (current_state == STATE_SHOWSCREEN) {

					prepare_ai_input(ai_input_kws, KWS_MEAN, KWS_STD, KWS_IN_SCALE, KWS_IN_ZP);

					ai_kws_quant_run(kws_cmd_handle, ai_input_kws, ai_output_kws);

					int8_t *out_data = (int8_t *)ai_output_kws->data;

					int max_idx = 0;
					int8_t max_val = -128;
					float kw_prob[6];
					for(int i=1; i<4; i++) {
						if(out_data[i] > max_val) {
							max_val = out_data[i];
							max_idx = i;
						}
					}
					for(int i=0;i<6;i++)
					{
						kw_prob[i] = (out_data[i] - KWS_OUT_ZP) * KWS_OUT_SCALE* 100;
					}
					printf("on: %.2f%% | stop: %.2f%% | forward: %.2f%% | backward: %.2f%% | unknown: %.2f%% | silence: %.2f%%\r\n",
							kw_prob[0], kw_prob[1], kw_prob[2], kw_prob[3], kw_prob[4], kw_prob[5]);

					float prob = (max_val - KWS_OUT_ZP) * KWS_OUT_SCALE;
					if (prob > 0.8f && (HAL_GetTick() - last_command_time > 1000)) {
						last_command_time = HAL_GetTick();
						if (max_idx == 1) { // Stop
							current_state = STATE_WAIT_FOR_WAKE_WORD;
							set_up_screen_display();
							printf("Command: Stop\r\n");
						} else if (max_idx == 2) { // Forward
							printf("Command: Forward\r\n");
							current_page = (current_page + 1) % 3;
							set_up_screen_display();
						} else if (max_idx == 3) { // Forward
							printf("Command: Backward\r\n");
							current_page = (current_page + 2) % 3;
							set_up_screen_display();
						}
						memset(mfcc_features, 0, sizeof(mfcc_features));
						frames_count = 0;
					}
			  }
		}
	}
  /* USER CODE END 3 */
}

/**
  * @brief System Clock Configuration
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  /** Configure the main internal regulator output voltage
  */
  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  /** Initializes the RCC Oscillators according to the specified parameters
  * in the RCC_OscInitTypeDef structure.
  */
  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI|RCC_OSCILLATORTYPE_LSI;
  RCC_OscInitStruct.LSEState = RCC_LSE_ON;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.LSIState = RCC_LSI_ON;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 8;
  RCC_OscInitStruct.PLL.PLLN = 180;
  RCC_OscInitStruct.PLL.PLLP = 2;
  RCC_OscInitStruct.PLL.PLLQ = 2;
  RCC_OscInitStruct.PLL.PLLR = 2;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  /** Activate the Over-Drive mode
  */
  if (HAL_PWREx_EnableOverDrive() != HAL_OK)
  {
    Error_Handler();
  }

  /** Initializes the CPU, AHB and APB buses clocks
  */
  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK|RCC_CLOCKTYPE_SYSCLK
                              |RCC_CLOCKTYPE_PCLK1|RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV4;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV2;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_5) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief CRC Initialization Function
  * @param None
  * @retval None
  */
static void MX_CRC_Init(void)
{

  /* USER CODE BEGIN CRC_Init 0 */

  /* USER CODE END CRC_Init 0 */

  /* USER CODE BEGIN CRC_Init 1 */

  /* USER CODE END CRC_Init 1 */
  hcrc.Instance = CRC;
  if (HAL_CRC_Init(&hcrc) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN CRC_Init 2 */

  /* USER CODE END CRC_Init 2 */

}

/**
  * @brief I2C1 Initialization Function
  * @param None
  * @retval None
  */
static void MX_I2C1_Init(void)
{

  /* USER CODE BEGIN I2C1_Init 0 */

  /* USER CODE END I2C1_Init 0 */

  /* USER CODE BEGIN I2C1_Init 1 */

  /* USER CODE END I2C1_Init 1 */
  hi2c1.Instance = I2C1;
  hi2c1.Init.ClockSpeed = 400000;
  hi2c1.Init.DutyCycle = I2C_DUTYCYCLE_2;
  hi2c1.Init.OwnAddress1 = 0;
  hi2c1.Init.AddressingMode = I2C_ADDRESSINGMODE_7BIT;
  hi2c1.Init.DualAddressMode = I2C_DUALADDRESS_DISABLE;
  hi2c1.Init.OwnAddress2 = 0;
  hi2c1.Init.GeneralCallMode = I2C_GENERALCALL_DISABLE;
  hi2c1.Init.NoStretchMode = I2C_NOSTRETCH_DISABLE;
  if (HAL_I2C_Init(&hi2c1) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN I2C1_Init 2 */

  /* USER CODE END I2C1_Init 2 */

}

/**
  * @brief I2S2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_I2S2_Init(void)
{

  /* USER CODE BEGIN I2S2_Init 0 */

  /* USER CODE END I2S2_Init 0 */

  /* USER CODE BEGIN I2S2_Init 1 */

  /* USER CODE END I2S2_Init 1 */
  hi2s2.Instance = SPI2;
  hi2s2.Init.Mode = I2S_MODE_MASTER_RX;
  hi2s2.Init.Standard = I2S_STANDARD_PHILIPS;
  hi2s2.Init.DataFormat = I2S_DATAFORMAT_16B;
  hi2s2.Init.MCLKOutput = I2S_MCLKOUTPUT_DISABLE;
  hi2s2.Init.AudioFreq = I2S_AUDIOFREQ_16K;
  hi2s2.Init.CPOL = I2S_CPOL_LOW;
  hi2s2.Init.ClockSource = I2S_CLOCK_PLL;
  hi2s2.Init.FullDuplexMode = I2S_FULLDUPLEXMODE_DISABLE;
  if (HAL_I2S_Init(&hi2s2) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN I2S2_Init 2 */

  /* USER CODE END I2S2_Init 2 */

}

/**
  * @brief RTC Initialization Function
  * @param None
  * @retval None
  */
static void MX_RTC_Init(void)
{

  /* USER CODE BEGIN RTC_Init 0 */

  /* USER CODE END RTC_Init 0 */

  RTC_TimeTypeDef sTime = {0};
  RTC_DateTypeDef sDate = {0};

  /* USER CODE BEGIN RTC_Init 1 */

  /* USER CODE END RTC_Init 1 */

  /** Initialize RTC Only
  */
  hrtc.Instance = RTC;
  hrtc.Init.HourFormat = RTC_HOURFORMAT_24;
  hrtc.Init.AsynchPrediv = 127;
  hrtc.Init.SynchPrediv = 255;
  hrtc.Init.OutPut = RTC_OUTPUT_DISABLE;
  hrtc.Init.OutPutPolarity = RTC_OUTPUT_POLARITY_HIGH;
  hrtc.Init.OutPutType = RTC_OUTPUT_TYPE_OPENDRAIN;
  if (HAL_RTC_Init(&hrtc) != HAL_OK)
  {
    Error_Handler();
  }

  /* USER CODE BEGIN Check_RTC_BKUP */

  /* USER CODE END Check_RTC_BKUP */

  /** Initialize RTC and set the Time and Date
  */
  sTime.Hours = 10;
  sTime.Minutes = 16;
  sTime.Seconds = 0;
  sTime.DayLightSaving = RTC_DAYLIGHTSAVING_NONE;
  sTime.StoreOperation = RTC_STOREOPERATION_SET;
  if (HAL_RTC_SetTime(&hrtc, &sTime, RTC_FORMAT_BIN) != HAL_OK)
  {
    Error_Handler();
  }
  sDate.WeekDay = RTC_WEEKDAY_TUESDAY;
  sDate.Month = RTC_MONTH_JANUARY;
  sDate.Date = 20;
  sDate.Year = 26;

  if (HAL_RTC_SetDate(&hrtc, &sDate, RTC_FORMAT_BIN) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN RTC_Init 2 */

  /* USER CODE END RTC_Init 2 */

}

/**
  * @brief USART2 Initialization Function
  * @param None
  * @retval None
  */
static void MX_USART2_UART_Init(void)
{

  /* USER CODE BEGIN USART2_Init 0 */

  /* USER CODE END USART2_Init 0 */

  /* USER CODE BEGIN USART2_Init 1 */

  /* USER CODE END USART2_Init 1 */
  huart2.Instance = USART2;
  huart2.Init.BaudRate = 115200;
  huart2.Init.WordLength = UART_WORDLENGTH_8B;
  huart2.Init.StopBits = UART_STOPBITS_1;
  huart2.Init.Parity = UART_PARITY_NONE;
  huart2.Init.Mode = UART_MODE_TX_RX;
  huart2.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart2.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart2) != HAL_OK)
  {
    Error_Handler();
  }
  /* USER CODE BEGIN USART2_Init 2 */

  /* USER CODE END USART2_Init 2 */

}

/**
  * Enable DMA controller clock
  */
static void MX_DMA_Init(void)
{

  /* DMA controller clock enable */
  __HAL_RCC_DMA1_CLK_ENABLE();

  /* DMA interrupt init */
  /* DMA1_Stream3_IRQn interrupt configuration */
  HAL_NVIC_SetPriority(DMA1_Stream3_IRQn, 0, 0);
  HAL_NVIC_EnableIRQ(DMA1_Stream3_IRQn);
  /* DMA1_Stream6_IRQn interrupt configuration */
  HAL_NVIC_SetPriority(DMA1_Stream6_IRQn, 0, 0);
  HAL_NVIC_EnableIRQ(DMA1_Stream6_IRQn);

}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};
  /* USER CODE BEGIN MX_GPIO_Init_1 */

  /* USER CODE END MX_GPIO_Init_1 */

  /* GPIO Ports Clock Enable */
  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /*Configure GPIO pin Output Level */
  HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_RESET);

  /*Configure GPIO pin : B1_Pin */
  GPIO_InitStruct.Pin = B1_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_IT_FALLING;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  HAL_GPIO_Init(B1_GPIO_Port, &GPIO_InitStruct);

  /*Configure GPIO pin : LD2_Pin */
  GPIO_InitStruct.Pin = LD2_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(LD2_GPIO_Port, &GPIO_InitStruct);

  /* USER CODE BEGIN MX_GPIO_Init_2 */

  /* USER CODE END MX_GPIO_Init_2 */
}

/* USER CODE BEGIN 4 */
int _write(int file, char *ptr, int len)
{
  HAL_UART_Transmit(&huart2, (uint8_t *)ptr, len, 0xFFFF);
  return len;
}
/* USER CODE END 4 */

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  /* USER CODE BEGIN Error_Handler_Debug */
  /* User can add his own implementation to report the HAL error return state */
  __disable_irq();
  while (1)
  {
  }
  /* USER CODE END Error_Handler_Debug */
}

#ifdef  USE_FULL_ASSERT
/**
  * @brief  Reports the name of the source file and the source line number
  *         where the assert_param error has occurred.
  * @param  file: pointer to the source file name
  * @param  line: assert_param error line source number
  * @retval None
  */
void assert_failed(uint8_t *file, uint32_t line)
{
  /* USER CODE BEGIN 6 */
  /* User can add his own implementation to report the file name and line number,
     ex: printf("Wrong parameters value: file %s on line %d\r\n", file, line) */
  /* USER CODE END 6 */
}
#endif /* USE_FULL_ASSERT */
